# Asia Prior-Day Breakout Fade → EMA100 — Design

**Status:** approved definition, awaiting spec review → then implementation plan.
**Date:** 2026-12-02
**Instrument / feed:** XAUUSD M5 (naive HKT), the repo's standard `bars` frame
(`alpharesearch.data.prepare()` output: `session`, `trading_day`, `bar_from_end`, OHLC).
**Scope:** a single **path-aware event study** that turns one trader's sentence into a
falsifiable claim with matched controls. No live/paper execution, no position sizing, no
parameter grid search — the rule is fully specified by the hypothesis. If nothing survives
§6's bar, that null *is* the result, exactly as the zone S/R study
(`2026-12-01-zone-support-resistance-design.md`) and the EMA250 displacement study
(`2026-12-01-ema250-regime-design.md`) reported their nulls.

---

## 1. The hypothesis (canonical)

> During the **Asia session**, when price **breaks the previous trading day's high or low**
> (a bar *closes* beyond it), that break is **faded** and the move **reverses toward a
> 100-period EMA** of the M5 close.

Encoded as a deterministic, causal trade:

- **Up-break** (an Asia bar closes **above** the prior day's high) → **fade short**.
- **Down-break** (an Asia bar closes **below** the prior day's low) → **fade long**.
- **Target**: the trade is closed when price first **touches the M5 EMA100** (the reversal
  payoff the sentence predicts).
- **Stop**: at the **breakout bar's extreme** (the structural invalidation of the fade).

Everything below makes that claim computable and, per the repo's standing rule, gates every
positive result behind a **matched control**. EMA250 (the original phrasing) is **dropped**
by explicit decision — EMA100 is the sole exit anchor, used as neither a filter nor a
secondary target.

## 2. Definitions (fixed, not searched)

| Knob            | Value                                                                                                                                                                                                                                       | Source / rationale                                                                       |
|-----------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|------------------------------------------------------------------------------------------|
| Prior-day level | `prev_high = groupby(trading_day).high.max().shift(1)`, likewise `prev_low = …low.min().shift(1)`                                                                                                                                           | Causal: only the *previous* trading day's extremes are visible.                          |
| Asia window     | `bars["session"] == "asia"` (config `00:00–08:00 Europe/London` ≈ 08:00–16:00 HKT)                                                                                                                                                          | Reuses the repo's session labelling, no re-derived clock.                                |
| Trigger         | First Asia bar whose **close** pierces the level (strict `>` high / `<` low), **one per side per trading day**                                                                                                                              | "close beyond" + user's "first break per side" choice.                                   |
| Entry fill      | **`open[t+1]`** (next bar's open)                                                                                                                                                                                                           | Signal on bar t cannot execute on bar t; matches `make_labels` convention. No lookahead. |
| Fade direction  | short the up-break, long the down-break                                                                                                                                                                                                     | The reversal premise.                                                                    |
| Target          | **dynamic M5 EMA100**: `close.ewm(span=100, adjust=False).mean()`, touched on the current bar                                                                                                                                               | "hold until price touches the 100EMA"; the line moves every bar.                         |
| Stop            | **breakout bar's extreme**: up-break → that bar's `high`; down-break → that bar's `low`                                                                                                                                                     | User's "beyond the breakout bar's extreme" choice.                                       |
| Same-day flat   | no new entry / forced exit inside `config.FLAT_BUFFER_BARS` (6 bars = 30m) of day end; hard flat at `bar_from_end == 0`                                                                                                                     | Reuses `config` intraday rule. Asia sits mid-day so this rarely bites.                   |
| Cost            | `config.COST_ROUNDTURN` per round turn; net EV in bps, re-checked at `config.COST_STRESS_MULT = 2`                                                                                                                                          | Repo cost model.                                                                         |
| Warm-up         | EMA100 = `close.ewm(span=100, adjust=False).mean()` on the **continuous cross-day** series — `adjust=False` is non-null from bar 0 (no `min_periods` starvation), and it must not be reset per day or the anchor restarts at each Asia open | No trade on a NaN / freshly-restarted anchor.                                            |

## 3. Study object: the path-aware fade trade

For each qualifying breakout bar `b` (per side, per day):

1. `side = -1` if up-break else `+1`.
2. Entry `fill = open[b+1]`; if `b+1` crosses the day boundary or is inside the flat window, **no trade**.
3. `stop` = breakout bar extreme (frozen at `b`).
4. Walk bars `j = b+1 … ` day end (worst-case, **stop checked before target**, mirroring
   `order_backtest`'s resolution discipline):
   - long (`side=+1`): stop if `low[j] <= stop`; else target if `high[j] >= EMA100[j]`.
   - short (`side=-1`): stop if `high[j] >= stop`; else target if `low[j] <= EMA100[j]`.
   - forced `flat_close` inside the buffer / at `bar_from_end == 0`.
   - **Instant-resolve**: if on the entry bar the price already sits at/below EMA100 (for a
     short-entry that broke up), the target condition is met on that bar and the trade closes
     immediately; record it (and its distance-to-EMA100 at entry) — do **not** silently drop it.
5. `ret_net = side · ln(exit/fill) − COST_ROUNDTURN/price`; book `r_multiple` against the frozen stop risk.

The engine is a **dedicated walker inside the study script**, not a reuse of
`order_backtest.order_backtest()`: that engine freezes geometry at entry and fills at a
resting-order *level price*, whereas this design needs (a) a **dynamic** EMA100 target that
recomputes every bar and (b) an **open[t+1]** market fill driven by a close-based trigger.
Forcing either into the shared, RL/order-tested module would fight its frozen-geometry
invariant; the walk logic instead lives here, unit-tested on its own, and reuses
`alpharesearch.evaluation` for the downstream statistics.

## 4. Report outputs (DataFrames, not prints — notebook renders the checker's objects)

Mirrors `ema250_regime_study.py` / `sr_spotcheck.py`.

- **Headline table** (per side, and combined): `n_trades`, `hit_rate` (target-vs-stop),
  `ev_net_bps` (mean `ret_net`), `avg_r_multiple`, **`ema100_reach_rate`** (share of trades
  closed on the target, the mechanism statistic), **`mean_dist_to_ema100_at_entry`** (ATR units
  — guards against the trivially-near-anchor sample described in §7).
- **Walk-forward** EV sign-consistency over `evaluation.purged_walk_forward` folds.
- **Deflated Sharpe** of the combined per-bar PnL stream at the honest `config.TRIALS`.

## 5. Controls that decide it (no claim without them)

Every positive result in this repo ships with a matched placebo; the verdict is meaningless
without these two:

1. **C1 — Asia-specificity placebo.** Run the *identical* fade/EMA100/stop logic in the
   **non-Asia** sessions. If London/NY fades score comparably, the "Asia" qualifier carries
   no edge and the finding is a generic intraday mean-reversion — reported as such, not as an
   Asia effect.
2. **C2 — Direction inversion.** **Join** the breakout instead of fading it (long the
   up-break, short the down-break), same exits. If joining pays as well as fading, the
   *reversal* premise is unsupported even where raw EV > 0.

Each control is a scored variant and increments `config.TRIALS`, so the Deflated Sharpe is
deflated against the honest attempt count.

## 6. Pre-registered verdict bar

The hypothesis is **supported** only if the combined fade clears **ALL** of:

1. **Cost:** net EV > 0 under base cost **and** under `COST_STRESS_MULT = 2`.
2. **Asia-specificity (C1):** Asia EV materially exceeds the non-Asia placebo EV.
3. **Reversal (C2):** fade EV exceeds the join-the-break inversion EV (ideally the inversion
   is ≤ 0).
4. **Walk-forward sign consistency:** the EV sign holds in ≥
   `config.STABILITY_MIN_SIGN_CONSISTENCY` (0.60) of purged folds.
5. **Deflated Sharpe:** exceeds **0.5** at the honest `n_trials` (aligned to the
   continuation/ICT/GBT/Fib verdict bar).

Any failed clause is recorded as a **null with the same transparency** (the §4 tables printed
for the failing cut). A pass is a *candidate*, not a strategy — no PnL productionising in
scope.

## 7. Known caveat (surfaced, not hidden)

EMA100 ≈ 100 M5 closes ≈ 8.3h, but the Asia session itself is ~8h. On a **shallow** break,
price may already sit within a hair of EMA100 at entry, so the target resolves instantly and
the "reversal to EMA100" is untested rather than confirmed. The design mitigates this by
(a) reporting `mean_dist_to_ema100_at_entry` and `ema100_reach_rate`, and (b) the
instant-resolve rule that books such trades honestly instead of dropping them. If the sample
that genuinely *tests* the target (entry meaningfully away from EMA100) is small, that is a
**result to report**, not a defect to engineer away.

## 8. Code placement & interfaces

- **`scripts/asia_breakout_fade_study.py`** (new) — the single owner. Public functions:
  - `load_frames() -> (bars,)` — `alpharesearch.data.prepare()` (or read `bars.parquet`).
  - `add_prev_day_levels(bars) -> bars` — `prev_high`/`prev_low` columns (§2). Unit-tested causal.
  - `add_ema100(bars) -> bars` — `ema100 = close.ewm(span=100, adjust=False).mean()`.
  - `find_asia_breakouts(bars) -> DataFrame` — one first-per-side-per-day trigger with the
    breakout-bar extreme.
  - `walk_fade_trades(bars, breakouts, *, direction∈{fade,join}, session∈{asia,nonasia}) -> DataFrame`
    — §3 walker; `direction`/`session` args produce the §5 controls from the same code path.
  - `run(...) -> dict[str, DataFrame]` — headline + C1 + C2 + walk-forward + DSR; `_report()`
    prints them.
  - `main()` — argparse (`--cost-mult`, `--session`, `--direction`), runs the study.
- **No new module; no cache rebuild** — EMA100 computed inline from `bars`.
- **Notebook rendering deferred to the plan phase** (as with the EMA250 spec); §4 objects are
  DataFrames precisely so a future `notebooks/03_…` can render them unchanged.

## 9. Tests (definition of done) — `tests/test_asia_breakout_fade.py`

- `add_prev_day_levels` is **causal**: mutating a later trading day's OHLC leaves earlier
  `prev_high`/`prev_low` unchanged; a day's own extremes never appear in its own levels.
- `find_asia_breakouts`: only `session == "asia"` bars trigger; strictly **first per side per
  day** (a second same-side break that day is ignored); close must be strictly beyond level.
- `walk_fade_trades`: entry uses `open[t+1]`; on a bar spanning both stop and target the
  **stop is booked first** (worst case); a long whose entry bar already reaches EMA100 resolves
  instantly; a breakout inside the flat window (or whose `t+1` crosses the day) produces **no
  trade**; NaN EMA100 (warm-up) produces no trade.
- `direction="join"` is the exact sign flip of `direction="fade"` on the same triggers.
- `run()` increments `config.TRIALS` by the number of distinct scored variants (headline, C1, C2).

## 10. Out of scope (YAGNI)

No live/paper execution; no order-book realism beyond the existing worst-case fill assumption;
no position sizing or volatility targeting; no `K`/horizon/EMA-span grid (the rule is fixed by
the hypothesis — any relaxation becomes a new logged variant, not a silent swap); no HMM or
`regime.py` gating; no capacity/crowding study; no PnL equity report.

## 11. Resolved decisions

1. **Strict break:** trigger requires `close > prev_high` / `close < prev_low` (strict). A bar
   closing exactly *on* the level is **not** a break.
2. **Verdict basis:** the §6 bar is judged on the **combined long+short book** (plus both
   controls). Per-side tables are still reported in §4 for transparency, but neither side must
   clear the bar independently.
