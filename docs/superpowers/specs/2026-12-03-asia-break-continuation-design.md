# Asia Prior-Day Break **Continuation** — fixed 3×ATR(300) risk bracket — Design

**Status:** approved definition → spec written → implementation plan.
**Date:** 2026-12-03
**Instrument / feed:** XAUUSD M5 (naive HKT), the repo's standard `bars` frame
(`alpharesearch.data.prepare()` output: `session`, `trading_day`, `bar_from_end`, OHLC).
**Cost model:** COMEX MGC micro gold futures, `config.COST_ROUNDTURN = $0.38/oz`
(`$3.80/contract` round turn), re-checked at `config.COST_STRESS_MULT = 2`.

**Scope:** a single **path-aware event study** — the continuation mirror of
`2026-12-02-asia-breakout-fade-ema100-design.md`. It turns "trade *with* the Asia break of
the prior day's level, risking a fixed 3×ATR(300) for 2–3R" into a falsifiable claim with
matched controls. No live/paper execution, no position sizing, no parameter grid — the rule
is fully specified here. If nothing survives §6's bar, that null *is* the result, consistent
with the repo's standing finding that these session levels carry no exploitable edge net of
MGC cost.

---

## 1. The hypothesis (canonical)

> During the **Asia session**, when price **breaks the previous trading day's high or low**
> (a bar *closes* beyond it), the break **continues**. Trade *with* it: long the up-break,
> short the down-break, risking a fixed **1R = 3 × ATR(300)** for a **2R–3R** target.

Encoded as a deterministic, causal trade:

- **Up-break** (an Asia bar closes **above** the prior day's high) → **join long**.
- **Down-break** (an Asia bar closes **below** the prior day's low) → **join short**.
- **Risk (1R)** = `3 × ATR(300)` measured at the entry bar (Wilder ATR on M5).
- **Stop** = entry ∓ 1R. **Target** = entry ± `k·1R`, `k ∈ {2, 3}`.

This is the direction the §C–§G notebook analysis leaned (up-pokes *hold* ~76% of the time;
the fade legs were negative EV). This study converts that directional prior into a bracketed,
cost-net, control-gated backtest rather than a frequency claim.

## 2. Definitions (fixed, not searched)

| Knob              | Value                                                                                                                                                                                                                                                                                                                                                                        | Source / rationale                                                                                                                                                     |
|-------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Prior-day level   | `prev_high = groupby(trading_day).high.max().shift(1)`, `prev_low = …low.min().shift(1)`                                                                                                                                                                                                                                                                                     | Causal: only the *previous* trading day's extremes are visible. Reuses `add_prev_day_levels`.                                                                          |
| Asia window       | `bars["session"] == "asia"` (config `00:00–08:00 Europe/London`)                                                                                                                                                                                                                                                                                                             | Reuses the repo's session labelling, no re-derived clock.                                                                                                              |
| Trigger           | First Asia bar whose **close** pierces the level (strict `>` high / `<` low), **one per side per trading day**                                                                                                                                                                                                                                                               | Identical to the fade study's `find_breakouts`; a long and a short may co-exist the same day.                                                                          |
| Entry fill        | **`open[t+1]`** (next bar's open)                                                                                                                                                                                                                                                                                                                                            | Signal on bar t cannot execute on bar t; no lookahead.                                                                                                                 |
| Continuation side | long the up-break, short the down-break                                                                                                                                                                                                                                                                                                                                      | The continuation premise.                                                                                                                                              |
| Risk unit **1R**  | `3 × ATR(300)`, Wilder (`M.atr(bars, 300)`), frozen at the entry bar                                                                                                                                                                                                                                                                                                         | User's fixed-risk spec. ATR(300) ≈ 25h of M5 bars → a slow, wide volatility yardstick. **Computed on the continuous cross-day series**, never reset per `trading_day`. |
| Stop              | `fill ∓ 1R` (frozen at entry)                                                                                                                                                                                                                                                                                                                                                | Fixed bracket, **not** the breakout-bar extreme.                                                                                                                       |
| Target            | `fill ± k·1R`, `k ∈ {2, 3}`                                                                                                                                                                                                                                                                                                                                                  | User's 1:2–1:3 risk-reward.                                                                                                                                            |
| Exit priority     | **stop checked before target** on every bar                                                                                                                                                                                                                                                                                                                                  | Worst-case resolution, mirrors `order_backtest` discipline; a bar spanning both books the loss.                                                                        |
| Holding mode A    | **run-to-bracket**: hold across session *and* day boundaries until TP or SL; safety cap **1 trading day** (`BARS_PER_DAY = 276` bars) then market-close at that bar's close                                                                                                                                                                                                  | A 2–3R target of a 3×ATR(300) bracket rarely resolves intraday; this gives it room.                                                                                    |
| Holding mode B    | **flat-at-session-end**: force-close at the **last Asia bar** (the bar immediately before the first whose London clock ≥ 08:00) if neither leg touched                                                                                                                                                                                                                       | The intraday-only variant, for comparison.                                                                                                                             |
| Cost              | `config.COST_ROUNDTURN` per round turn; net EV in bps; re-checked at `2×`                                                                                                                                                                                                                                                                                                    | Repo MGC cost model.                                                                                                                                                   |
| Warm-up           | skip bars before `ATR(300)` is populated (`min_periods = 300`). **Load-bearing:** one trading day is only 276 bars < 300, so a per-day `ATR(300)` is identically NaN and Asia could never fire; on the continuous series it warms once at bar 300 (≈ 2025-01-03 07:55), so Asia entries are populated from the 2nd trading day (only day 1's ~60 Asia bars are warm-up NaN). | No trade on a NaN risk unit; guarantees Asia has data.                                                                                                                 |

## 3. Study object: the path-aware continuation trade

For each qualifying breakout bar `b` (per side, per day):

1. `side = +1` if up-break else `-1`.
2. Entry `fill = open[b+1]`; if `ATR(300)[b+1]` is NaN (warm-up), **no trade**. **Mode B**
   additionally requires `b+1` to still be an Asia bar and not inside the flat buffer
   (`bar_from_end < FLAT_BUFFER_BARS`), since it must be able to flat at the session end; **Mode A**
   has no such guard (it holds across the day boundary by design).
3. `risk = 3 · ATR(300)[b+1]` (frozen); `stop = fill − side·risk`; `target = fill + side·k·risk`.
4. Walk bars `j = b+1 …` per the holding mode (worst-case, **stop before target**):
   - long (`side=+1`): stop if `low[j] <= stop`; else target if `high[j] >= target`.
   - short (`side=-1`): stop if `high[j] >= stop`; else target if `low[j] <= target`.
   - **Mode A** stop conditions: also `flat_close` at the 276-bar cap or end of data.
   - **Mode B** stop conditions: `flat_close` at the last Asia bar of the day.
5. `cost = cps/fill + cps/exit_px` (per-side `cps = config.COST_PER_SIDE·cost_mult`, matching the
   fade study); `ret_net = side · ln(exit/fill) − cost`; `r_multiple = (side·(exit−fill) − 2·cps) / risk`.

The engine is a **dedicated walker inside the study script**, not a reuse of
`order_backtest.order_backtest()`: that engine freezes geometry and fills resting orders at a
level price, whereas this needs an **open[t+1]** market fill from a close-based trigger plus a
**fixed ATR(300) bracket** and a **multi-day walk** (mode A). The walk lives here, unit-tested
on its own, reusing `alpharesearch.evaluation` for the downstream statistics.

## 4. Report outputs (DataFrames, not prints — notebook renders the checker's objects)

Mirrors `asia_breakout_fade_study.py` / `ema250_regime_study.py`.

- **Variant grid table** (primary + sensitivity): for each of {A,B} × {2R,3R} →
  `n_trades`, `hit_rate` (target-vs-stop), `ev_net_bps` (mean `ret_net`), `avg_r_multiple`,
  `median_hold_bars`, `eod_or_flat_share` (how often the bracket failed to resolve and the time
  exit fired — the key diagnostic for the wide bracket).
- **Matched-control table**: headline continuation vs C1 fade vs C2 non-Asia placebo (all on the
  **primary** geometry A/2R so the comparison is like-for-like).
- **Walk-forward** EV sign-consistency over `evaluation.purged_walk_forward` folds.
- **Deflated Sharpe** of the per-trade net-return stream at the honest `config.TRIALS`.

## 5. Controls that decide it (no claim without them)

1. **C1 — Fade inversion (geometry-mirrored).** Same trigger, same `3×ATR(300)` stop and `2R`
   target, but trade the **opposite** side (short the up-break, long the down-break). The stop
   must be mirrored to the correct side of the entry, *not* merely the side flipped — a bare
   side-flip on continuation geometry leaves the stop on the profit side and instant-stops every
   trade, so the control would test nothing. If fading pays as well as joining, the *continuation*
   premise is unsupported even where raw EV > 0.
2. **C2 — Asia-specificity placebo.** Run the **identical** join/bracket/holding logic on
   **non-Asia** close-beyonds of the prior-day level. If London/NY continuations score
   comparably, the "Asia" qualifier carries no edge and the finding is a generic intraday
   breakout effect — reported as such.

Each control is a scored variant and increments `config.TRIALS`, so the Deflated Sharpe is
deflated against the honest attempt count.

## 6. Pre-registered verdict bar

To avoid cherry-picking among the 4 continuation combos, the **primary** variant is pre-registered
as **Mode A (run-to-bracket) at 2R**; the other three are reported as sensitivity. The hypothesis
is **supported** only if the **primary** continuation clears **ALL** of:

1. **Cost:** net EV > 0 under base cost **and** under `COST_STRESS_MULT = 2`.
2. **Continuation (C1):** continuation EV materially exceeds the geometry-mirrored **fade** EV
   (ideally the fade is ≤ 0).
3. **Asia-specificity (C2):** Asia continuation EV exceeds the non-Asia placebo EV.
4. **Walk-forward sign consistency:** the EV sign holds in ≥
   `config.STABILITY_MIN_SIGN_CONSISTENCY` (0.60) of purged folds.
5. **Deflated Sharpe:** exceeds **0.5** at the honest `n_trials` (primary + 3 sensitivity + C1 + C2 = 6)
   — aligned to the ICT/GBT/Fib verdict bar (the published continuation DSR of 0.72 clears it).

Any failed clause is recorded as a **null with the same transparency** (the §4 tables printed for
the failing cut). A pass is a *candidate*, not a strategy — no PnL productionising in scope.

## 7. Known caveats (surfaced, not hidden)

- **Wide bracket → time exits dominate.** A `3×ATR(300)` stop and `2–3R` target can exceed the
  prior day's own range, so under Mode B most trades will close on the session-end flat, not the
  bracket. `eod_or_flat_share` is reported precisely so the reader sees how much of any EV comes
  from the bracket vs from the time exit.
- **Drift confound.** This sample of gold trends up and poke-*high* is ~3× poke-*low*, so a
  long-up-break continuation may partly be beta to the uptrend rather than the level doing work.
  The per-side split (long vs short EV) and the C1 fade control are the guards; if only the long
  side pays, say so.
- **Autocorrelation.** Signals are one-per-side-per-day (≈ independent), but per-bar walk
  outcomes within a day are not; all headline statistics are at the **trade** level.

## 8. Code placement & interfaces

- **`scripts/asia_break_continuation_study.py`** (new) — the single owner. Public functions:
  - `load_frames() -> bars` and `add_prev_day_levels(bars) -> bars` — **imported from**
    `asia_breakout_fade_study` (or `asia_poke_london_sweep_study`), not re-implemented.
  - `add_atr300(bars) -> bars` — `atr300 = M.atr(bars, 300)`.
  - `find_breakouts(bars, session="asia") -> DataFrame` — reused from the fade study (identical
    trigger); imported, not duplicated.
  - `walk_continuation_trades(bars, breakouts, *, k, hold, direction="join", session="asia",
    cost_mult=1.0) -> DataFrame` — §3 walker. `hold ∈ {"run","session"}`, `k ∈ {2,3}`,
    `direction ∈ {"join","fade"}` (fade = geometry-mirrored C1), `session ∈ {"asia","nonasia"}`
    (C2). One code path produces the headline, both controls, and the sensitivity grid.
  - `summarize(trades, *, tag) -> dict` — §4 columns incl. `median_hold_bars`, `eod_or_flat_share`.
  - `fold_sign_consistency`, `deflated_strategy_sharpe` — reused from the fade study pattern.
  - `run(...) -> dict` — variant grid + C1 + C2 + walk-forward + DSR + §6 verdict; `_report()`
    prints them.
  - `main()` — argparse (`--cost-mult`, `--k`, `--hold`, `--direction`, `--session`).
- **No new module; no cache rebuild** — ATR(300) computed inline from `bars`.
- **Notebook rendering deferred to the plan phase**; §4 objects are DataFrames so a future **§H**
  in `notebooks/03_asia_poke_london_sweep.ipynb` can render them unchanged.

## 9. Tests (definition of done) — `tests/test_asia_break_continuation.py`

- `walk_continuation_trades` entry uses `open[t+1]`; a NaN `ATR(300)` at entry (warm-up) → no trade.
- **Stop before target**: on a bar spanning both stop and target the loss is booked (worst case).
- **Bracket geometry**: `stop = fill − side·3·ATR300`, `target = fill + side·k·3·ATR300` exactly.
- **Mode A** runs across the day boundary and caps at `BARS_PER_DAY` bars → `flat_close`;
  **Mode B** closes at the last Asia bar → `flat_close`.
- **C1 fade mirrors geometry**: the fade stop sits on the loss side of the fade entry (a fade
  long of a down-break stops *below*, not above) — assert no instant-stop-by-construction.
- **C2 non-Asia** produces trades only from non-Asia triggers.
- `run()` increments `config.TRIALS` by the number of distinct scored variants (primary + 3
  sensitivity + C1 + C2 = 6).

## 10. Out of scope (YAGNI)

No live/paper execution; no order-book realism beyond the worst-case fill assumption; no position
sizing or volatility targeting; no grid over ATR window / `k` / stop multiple beyond the
pre-registered {2,3} and {A,B} (any relaxation becomes a new logged variant, not a silent swap);
no HMM or `regime.py` gating; no capacity/crowding study; no PnL equity curve report.

## 11. Resolved decisions

1. **Strict break:** trigger requires `close > prev_high` / `close < prev_low` (strict); a bar
   closing exactly *on* the level is **not** a break.
2. **Headline basis:** the §6 bar is judged on the **pre-registered primary** (Mode A, 2R,
   combined long+short book); the other combos and per-side splits are reported for transparency
   but do not need to clear the bar independently.
3. **Risk unit:** `3 × ATR(300)` is frozen at the entry bar and is the *only* stop definition
   (the breakout-bar-extreme stop of the fade study is **not** used here).
4. **Holding modes:** both A (run-to-bracket) and B (flat-at-session-end) are built and scored;
   A is primary because the wide bracket needs room to resolve.
