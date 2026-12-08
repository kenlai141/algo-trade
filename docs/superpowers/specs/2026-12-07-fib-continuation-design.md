# Fibonacci Intraday-Asia Retracement Continuation — Design Spec

**Date:** 2026-12-07 · **Instrument:** XAUUSD M5 (naive HKT) · **Branch:** feat/rl-risk-shaping
**Study script:** `scripts/fib_continuation_study.py` (planned) · **Tests:** `tests/test_fib_continuation_study.py` (planned)

## 0. Framing and prior art

Hypothesis: **within a confirmed trend, an intraday Asia impulse that retraces into the
50–61.8% "golden pocket" of that impulse and then prints a resumption bar is a positive-expectancy
continuation entry**, net of MGC cost.

This is a *single-signal event study* in the same mould as the ICT liquidity-sweep and Asia
continuation studies: a deterministic, causal trigger; the repo's fixed 3×ATR risk bracket; matched
controls; purged walk-forward + Deflated Sharpe. It is deliberately **not** another learned model —
every learned study in this repo (GBT prior-level, PPO RL) went null, while the one supported result
(a hand-specified continuation trigger) is an event study. The Fibonacci retracement is the new
*trigger*; nothing else in the evaluation stack changes unless explicitly flagged.

Prior art this sits against:

- **The one supported edge** — prior-day-high break **continuation**, long side, carried overnight
  (notebook 03 §H, `scripts/asia_break_continuation_study.py`, EV ≈ +7 bps, DSR 0.72). Every other
  direction in the repo that assumed *revert/fade* was wrong-signed. This hypothesis is aligned with
  the surviving pattern (continue, not fade) and differs only in the trigger condition.
- **The standing nulls** — zone S/R, ICT liquidity pools, EMA250 displacement regime, GBT
  prior-level, PPO RL: a structural *level* carries no exploitable reaction net of MGC cost; the
  "reaction" was local-extreme conditioning. A Fibonacci level is exactly such a claim, so the prior
  against it is real and this study must clear the same honest bar the winners cleared.
- **The GBT lesson** (`docs/gbt-prior-level-results.md`) — a same-day-flat cap amputates a
  continuation edge whose P&L lives in the carry. This study keeps the day-end flat (see §7 caveat
  (a)) and therefore pre-registers that outcome as the likeliest failure mode, reported honestly.

## 1. Design decisions locked in brainstorming

| Knob                      | Value                                                                                                                                   | Why / consequence                                                                                                                                                                                                                     |
|---------------------------|-----------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Fibonacci range (impulse) | a **confirmed intraday Asia pivot pair** from `market_structure.swings(k=3)`                                                            | The grid forms on an Asia-session leg; the "trade" fires later in Asia once retrace+confirm complete, not at the open.                                                                                                                |
| Trend/vol references      | **previous-trading-day** `EMA250` and `ATR(300)`, mapped onto today's bars via `_daily_to_bars(...).shift(1)`                           | Non-null and fixed from the Asia open; a day never re-values its own references mid-session. Strictly causal.                                                                                                                         |
| Trend gate                | `adx ≥ ADX_gate` **AND** `close > ema250_ref` with `ema250_slope_ref > 0` (short = mirror); **`ADX_gate ∈ {20, 25, 30}`, primary = 25** | `ema250_slope_ref` is the **day-frozen** slope from §2, not the M5 `ema250_slope` feature. A pre-registered 3-value ADX grid, not a search: 20 (looser, more events) / 25 (primary) / 30 (tighter); every arm is a logged trial (§6). |
| Retrace depth             | pullback into `[0.50, 0.618]·R` (golden pocket)                                                                                         | Deep retrace = strongest continuation setup; the single defensible definition.                                                                                                                                                        |
| Entry trigger             | **touch-then-confirm**: first Asia bar closing back beyond the pullback's internal extreme, enter `open[t+1]`                           | Trades the resumption, not the falling knife — consistent with the repo's continue-not-fade evidence.                                                                                                                                 |
| Risk unit **1R**          | `3 × atr300_ref` (prior-day frozen)                                                                                                     | User decision; a documented §1 deviation from the universal "frozen at entry bar" ATR (see §7 caveat (c)).                                                                                                                            |
| Reward multiple           | `k ∈ {2, 3}`                                                                                                                            | Same reward axis as continuation/ICT.                                                                                                                                                                                                 |
| Exit priority             | **stop checked before target** (worst case)                                                                                             | Universal condition.                                                                                                                                                                                                                  |
| Time exit                 | **flat at trading-day end**; no entry inside `FLAT_BUFFER_BARS = 6`                                                                     | Repo same-day mandate; carries the GBT caveat (§7 (a)).                                                                                                                                                                               |
| Cost                      | `config.COST_PER_SIDE` per side, net EV in bps; re-checked at `config.COST_STRESS_MULT = 2×`                                            | Universal, unchanged.                                                                                                                                                                                                                 |

## 2. Reference construction (prior-day, non-null from the open)

Let `c = bars["close"]`. On the **continuous** M5 series (so warm-up is handled once, globally),
compute per-bar `ema250 = c.ewm(span=250, adjust=False).mean()` and `atr300 = MS.atr(bars, 300)`.
Then take each day's **last** value, shift by one trading day, and map back onto that day's bars —
the same pattern as `features.prev_hi` (`_daily_to_bars(df, gd["high"].max().shift(1))`):

```
day_last_ema = groupby(trading_day)[ema250].last()
ema250_ref   = _daily_to_bars(bars, day_last_ema.shift(1))      # constant across the session
day_last_atr = groupby(trading_day)[atr300].last()
atr300_ref   = _daily_to_bars(bars, day_last_atr.shift(1))      # constant across the session
```

Consequences, stated explicitly:
- The refs are built on the **continuous** series first and only *then* grouped/frozen by day.
  This is load-bearing, not tidiness: `ATR(300)` needs 300 bars but one trading day holds only
  276, so a per-`trading_day` computation would be identically NaN and Asia could never carry a
  risk unit. Computed continuously, ATR(300) warms once globally at bar 300 (≈ 2025-01-03 07:55).
- The **prior-day freeze costs an extra warm-up day** beyond the first: because day 1's own last
  ATR value is still NaN, day 2's `atr300_ref` is NaN too. So `ema250_ref` is NaN on the **first**
  trading day, `atr300_ref` on the **first two**, and `ema250_slope_ref` on the **first three** —
  *not* just the first day as a naive reading suggests. From the **3rd** trading day (`2025-01-06`)
  onward every Asia bar carries a finite `atr300_ref`, so no in-sample Asia signal is lost to warm-up.
- Because `atr300_ref` is a **day constant**, `1R` is identical for every entry taken that day; the
  bracket size does not drift with today's bars.
- `ema250_slope` for the gate is the reference's own trend, computed as
  `(day_last_ema − day_last_ema.shift(1)) / atr300_ref` (a per-day quantity), **not** the repo's
  12-bar M5 `ema250_slope` feature; the gate asks "was the daily EMA rising into today", consistent
  with a day-frozen reference.
- The ADX gate reuses `features`-style causal ADX (`MS.adx` on completed hourly bars, `shift(1)`),
  which is non-null early in the session. The cutoff is a pre-registered grid `ADX_GRID = {20, 25,
  30}` with `PRIMARY_ADX = 25`; the other two arms are logged sensitivity, never a post-hoc search.
  ADX is a *gate only* (not a risk input), so the grid changes which setups qualify, not the bracket.

## 3. The Fibonacci setup (all causal, as-of-t)

For each trading day, restricted to bars with `bars["session"] == "asia"`:

1. **Impulse leg.** From `MS.swings(df, k=3)`, take the most recent **confirmed** pivot pair whose
   two pivots both fall inside today's Asia session. A pivot is usable only at `pivot_index + k`
   (leak-free as-of-t), so the leg and its grid are fixed **before** price can interact with them.
   - up-impulse (confirmed swing low → later confirmed swing high) → candidate **long**;
   - down-impulse (confirmed swing high → later confirmed swing low) → candidate **short**.
   - Impulse range `R = swing_hi − swing_lo` (both prices from the confirmed pivots).
2. **Trend gate** (§1): long requires `adx ≥ ADX_gate AND close > ema250_ref AND ema250_slope_ref > 0`
   (all three day-frozen per §2; `ADX_gate ∈ {20, 25, 30}`, primary 25); short the mirror. Evaluated
   on the confirm bar. The gate is re-evaluated per ADX arm, so each threshold is a distinct event set.
3. **Retrace into the pocket.** After the impulse's second pivot, price must trade back into
   `[0.50·R, 0.618·R]` measured from the impulse's terminal extreme (for a long: the retracement low
   touches below `swing_hi − 0.50·R` but holds above `swing_hi − 0.618·R − tol`; `tol` = a small ATR
   fraction, pre-registered, so "into the pocket" is well defined).
4. **Confirm bar.** The first Asia bar **after** the pocket touch that closes back beyond the
   pullback's internal extreme (for a long: closes above the low of the retrace leg), proving the
   pullback is reversing rather than extending. One event per impulse per side.
5. **Entry** at `open[t+1]` of the confirm bar `t`. If `atr300_ref` is NaN, or the entry bar is
   outside the Asia session, or `bar_from_end < FLAT_BUFFER_BARS`, skip.

Because the impulse must both **form and retrace and confirm inside Asia**, a leg that only completes
after the session is not a signal — this is the mechanism behind the low event count in §7(b).

## 4. Trade resolution (universal bracket)

Mirrors `asia_break_continuation_study.walk_continuation_trades` exactly, with `risk` taken from
`atr300_ref` instead of the entry-bar ATR:

- `fill = open[t+1]`; `risk = 3 × atr300_ref` (frozen, day-constant);
  `stop = fill − side·risk`; `target = fill + side·k·risk`.
- Walk bars `j = entry … day_end` (**stop checked before target**; a bar spanning both books the
  loss; a gap through the stop fills at `min(stop, open[j])` for a long, `max(stop, open[j])` short).
- Unresolved bracket → **flat at the trading-day close** → `exit_reason = "flat_close"`.
- `gross = side·ln(exit/fill)`; `cost = cps/fill + cps/exit_px` (`cps = COST_PER_SIDE·cost_mult`);
  `ret_net = gross − cost`; `r_multiple = (side·(exit−fill) − 2·cps) / risk`.
- Trades do not overlap: the walker is busy until the live position exits.

## 5. Report outputs (DataFrames, not prints)

- **Stage 1 — frequency & mechanism:** count of qualifying setups (per side, per day), and the raw
  follow-through base rate `P(hit target before stop | setup)` vs a matched non-event base rate.
  This is the **testability gate**: if setups `< 20` (Deflated-Sharpe floor) the study reports
  "insufficient events to test" and does **not** loosen the grid to manufacture trades.
- **Variant grid:** `adx ∈ {20, 25, 30}` × {k=2, k=3} × {long, short, both} → `n_trades`,
  `ev_net_bps`, `hit_rate`, `avg_r_multiple`, `median_hold_bars`, `flat_share` (headline diagnostic
  for §7(a)). The **primary cell is `adx=25, k=2, both`**; every other arm is reported as sensitivity
  and independently increments `config.TRIALS` (§6).
- **Matched-control table:** primary vs C1 inversion vs C2 placebo (primary geometry `adx=25, k=2`).
- **Walk-forward** EV sign-consistency (`evaluation.purged_walk_forward`).
- **Deflated Sharpe** of the per-trade net-return stream at honest accumulated `config.TRIALS`.

## 6. Controls and validation battery (pre-registered)

1. Net EV > 0 on the primary cell at 1× cost.
2. Net EV > 0 at `config.COST_STRESS_MULT` (2×) cost.
3. Purged walk-forward **fold EV sign consistency ≥ 0.60**.
4. **Deflated Sharpe > 0.5** at the honest `config.TRIALS`.
5. **C1 mode-inversion:** same trigger, geometry-mirrored **fade** of the confirm; the continuation
   side must beat it (guards against the GBT's backwards-sign failure).
6. **C2 base-rate placebo:** EV of a matched non-event Asia bar passing the same trend gate but with
   no pocket-retrace; the setup must beat the unconditional same-session bar.
7. **No-lookahead:** an entry decided at bar `t` is unchanged when every bar after `t` is mutated.

Every scored cell (each ADX arm, each k, each control) increments `config.TRIALS`; nothing is tuned
out-of-sample. The verdict is judged on the **single pre-registered primary** (`adx=25, k=2, both`);
the 20/30 arms are deflation-counted sensitivity, not alternate shots at a pass, so a claim of support
cannot be manufactured by picking whichever ADX cutoff looks best after the fact.
A clean null is an acceptable, publishable outcome; the verdict is *derived* from these numbers and
never typed into the report.

## 7. Known caveats (surfaced, not hidden)

- **(a) Day-end flat is the GBT's killer.** A 3×ATR bracket rarely resolves inside one Asia-initiated
  session, so `flat_close` will dominate and `flat_share` is reported as a headline. Expect the same
  mechanism that made the GBT continuation hunt go null; a null here is the honest, likely outcome.
- **(b) Tight AND-chain → too few events.** Confirmed Asia impulse + pocket retrace + confirm + ADX
  gate + EMA250 gate, all inside Asia, will thin the sample. Stage 1 (§5) is a hard testability gate;
  failing it is reported as "insufficient events", not patched.
- **(c) Risk-unit deviation from §1 universal.** `1R` uses the **prior-day-frozen** ATR(300)
  (a day constant), not the entry-bar ATR the continuation/ICT studies use, so absolute EV and
  R-multiples are **not directly comparable** across studies. This is a deliberate, documented
  deviation driven by the "references from the previous trading day" requirement.
- **(d) Drift confound.** Long-side continuation in an up-trending gold sample may partly be beta to
  the trend, not the Fibonacci level doing work; the per-side split and C1 fade control are the
  guards. If only the long side pays, say so.

## 8. Code placement & interfaces

- **`scripts/fib_continuation_study.py`** (new) — single owner. Public functions:
  - `load_frames() -> bars` — reuse `asia_breakout_fade_study.load_frames`.
  - `add_prior_day_refs(bars) -> bars` — adds `ema250_ref`, `atr300_ref`, `ema250_slope_ref` via
    `_daily_to_bars(...).shift(1)` (§2).
  - `asia_impulses(bars, k=3) -> DataFrame` — confirmed in-Asia pivot pairs + `R` + direction.
  - `find_fib_events(bars, impulses) -> DataFrame` — §3 steps 2–4, returns `confirm_i`, `side`, `R`.
  - `walk_fib_trades(bars, events, *, k, cost_mult=1.0, invert=False) -> DataFrame` — §4 bracket.
  - `placebo_events(bars, events) -> DataFrame` — C2 matched non-event bars.
  - `summarize`, `fold_sign_consistency`, `deflated_strategy_sharpe` — reuse from
    `asia_break_continuation_study` / `asia_breakout_fade_study` where signatures match; new logic
    only for the Fib-specific pieces.
  - `run(...) -> dict` — Stage-1 frequency + variant grid + C1 + C2 + walk-forward + DSR + §6
    verdict; `_report()` prints the checker's DataFrames.
- **`tests/test_fib_continuation_study.py`** (new) — pure-function tests: prior-day refs are non-null
  from day 3+ (`atr300_ref`) / day 4+ (`ema250_slope_ref`) — see §2 warm-up accounting — and constant
  within a day; impulse uses only *confirmed* pivots (no pivot within `k` of
  its bar); pocket geometry `0.50–0.618·R`; stop-before-target; entry `open[t+1]`; day-end flat;
  C1 mirrors geometry; `run()` increments `config.TRIALS`; no-lookahead under future mutation.
- **`notebooks/09_fib_continuation.ipynb`** via a `nb_build_fib.py` builder — rendered report
  (later step, after the runner passes).
- **No cache rebuild** — ATR/EMA/swings/ADX are all inline from `bars`/`features` primitives.

## 9. Out of scope (YAGNI)

No live/paper execution; no order-book realism beyond worst-case fills; no position sizing or
volatility targeting; no grid over the pocket band, ATR window, or stop multiple beyond the
pre-registered {50–61.8%}, {300}, {2,3}, and no ADX cutoff beyond the pre-registered {20, 25, 30}
(any further value is a new logged variant, not a silent swap); no HMM/regime gating; no Fib *extensions* as targets (exit stays the universal
bracket); no combining Fib with the other repo signals into one book (that is a separate study).

## 10. Reproduce (target)

```powershell
.venv/Scripts/python.exe scripts/fib_continuation_study.py
# 2x cost stress:
.venv/Scripts/python.exe scripts/fib_continuation_study.py --cost-mult 2
# tests:
.venv/Scripts/python.exe -m pytest tests/test_fib_continuation_study.py -v
```

## 11. Decisions resolved in brainstorming

1. Anchor = **intraday Asia confirmed pivot pair** (grid forms during Asia; trade fires later in the
   session, not at the open).
2. `EMA250` and `ATR(300)` = **previous-trading-day** values, non-null from the Asia open *once
   warmed* (see §2: `atr300_ref` needs the first two days, so it is Asia-complete from the 3rd day).
3. Prior-day ATR(300) drives **both** the trend/vol gate and the `1R` risk unit (documented §7(c)
   deviation from the universal entry-bar ATR).
4. Trend gate = **ADX ≥ ADX_gate AND EMA250 side/slope**, with `ADX_gate` a pre-registered grid
   {20, 25, 30} (primary 25); the two non-primary arms are logged sensitivity trials.
5. Retrace = **golden pocket 50–61.8%**.
6. Trigger = **touch-then-confirm**, enter `open[t+1]`.
7. Holding = **flat at trading-day end** (user choice over overnight run; §7(a) caveat logged).
