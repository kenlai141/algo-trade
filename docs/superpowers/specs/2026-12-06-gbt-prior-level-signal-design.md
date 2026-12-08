# GBT Prior-Level Signal Baseline — Design Spec

**Date:** 2026-12-06 · **Instrument:** XAUUSD M5 (naive HKT) · **Branch:** feat/rl-risk-shaping
**Study script:** `scripts/gbt_signal_study.py` · **Tests:** `tests/test_features.py` (six new feature tests), `tests/test_gbt_signal_study.py`

## 0. Framing and prior art

Hypothesis: **prior highs and lows are decision-relevant levels**, and the interaction between
a level being taken and its surrounding context (compression, session, range width) carries
expected value that no single feature expresses on its own.

This is deliberately a *model* study, not another single-feature IC screen. Every prior study in
this repo scored one hypothesis at a time; the tree model's entire reason to exist here is that it
can express **"yesterday's high was just taken AND the range was compressed AND it is London"** as
a single split. The one *supported* finding in the repo — prior-day-high break **continuation**
(notebook 03 §H, EV ≈ +7 bps, DSR 0.72, median hold ≈ 30 bars) — is precisely that AND-structure,
so the hypothesis has evidence behind it rather than enthusiasm.

Two honest gaps this study must close first:

1. **The previous trading day's high/low are not registered features.** They exist only inside
   study scripts (`asia_breakout_fade_study.add_prev_day_levels`). `breakout_dist_h` is a *rolling
   288-bar* extreme that slides continuously — a different object from yesterday's session ceiling.
   The model currently cannot see the level the supported finding traded. → §2 adds it.
2. **M5 bars are kept, per the mandate.** Only the *label horizon* moves. The per-bar-to-60-minute
   window that the statistical line rejected (`docs/` NO-GO at $0.38/oz) never reached the multi-bar
   hold where the surviving edge lives; 30m/60m/120m do.

Bar size, instrument, cost surface and the purged walk-forward protocol are unchanged.

## 1. Definitions (fixed, not searched)

> **Universal risk condition.** The risk unit `1R = 3 × ATR(300)` (Wilder, `M.atr(bars, 300)`)
> frozen at the entry bar — together with the cost model (`config.COST_PER_SIDE`, log-space bps),
> **stop-checked-before-target** worst-case resolution, and **forced flat at the trading-day end** —
> is the repo-wide standard for every hypothesis study. This study adopts it unchanged *and*
> opts into the per-trade bracket explicitly, because `evaluation.backtest` is a position-path
> engine with no stop and would otherwise not be comparable to the continuation/ICT results.
> A new study may only change the *trigger* and the reward multiple `k`, never the risk unit.
>
> **Warm-up invariant (Asia must have data).** `ATR(300)`/`ATR(14)` and the `dist_ema_250_atr` /
> `ema250_slope` features are built on the **continuous cross-day** M5 series, never reset per
> `trading_day`. A trading day is only 276 M5 bars < 300, so a per-day `ATR(300)` is identically NaN
> and an EMA250 restarted per day is not a 250-bar trend reference; continuously `ATR(300)` warms once
> at bar 300 (≈ 2025-01-03 07:55) and `ewm(span=250, adjust=False)` is non-null from bar 0, so Asia
> bars carry valid indicators from day 2 (only day 1's ~60 Asia bars are ATR warm-up NaN). NOTE: these
> EMA250 columns are only on disk after `build_cache.py --force` — the pre-rebuild
> `features_stationary.parquet` omits them (see §5), so an Asia entry read off the stale cache would
> silently lose the trend-distance axis.

| Knob             | Value                                                                                                                                   | Source / rationale                                                                |
|------------------|-----------------------------------------------------------------------------------------------------------------------------------------|-----------------------------------------------------------------------------------|
| Levels           | previous **trading day** high = `groupby(trading_day).high.max().shift(1)`, low = `...min().shift(1)`, mapped back onto that day's bars | A day sees the day *before* it, never its own or a future extreme.                |
| Risk unit **1R** | `3 × ATR(300)` frozen at the **entry bar**                                                                                              | Universal condition; `add_atr300` reused from the continuation study.             |
| Stop             | `entry ∓ 1R` (long → `entry − 1R`, short → `entry + 1R`)                                                                                | **New in this study** — for cross-hypothesis comparability of EV and R-multiples. |
| Target           | `entry ± k · 1R`, `k ∈ {2, 3}`                                                                                                          | Same reward axis as the continuation and ICT studies.                             |
| Exit priority    | **stop checked before target** on every bar (worst case); a bar spanning both books the loss                                            | Universal condition, mirrors `walk_continuation_trades`.                          |
| Entry            | `open[t+1]` of the bar whose close decided the signal                                                                                   | `entry_shift >= 1` discipline (`evaluation.backtest` rejects less).               |
| Time exit        | bracket unresolved by the day's last bar → **flat at that close**; no entry inside `FLAT_BUFFER_BARS = 6` of day end                    | Same-day mandate.                                                                 |
| Cost             | `config.COST_PER_SIDE` per side, net EV in bps; re-checked at `config.COST_STRESS_MULT = 2×`                                            | Universal, unchanged.                                                             |
| Warm-up          | skip any bar where `ATR(300)` or `ATR(14)` is NaN                                                                                       | Never trade on an undefined risk unit.                                            |

Because the bracket *resolves* the trade, **hysteresis and the bracket are mutually exclusive**
exits. This study therefore uses the bracket as the exit and drops the hysteresis band; the
`signals.hysteresis_band_dual` path stays only in the no-stop position-path diagnostic.

## 2. Feature additions (eight: six levels + two velocities, in the `structure` / `momentum` families)

Registered in `alpharesearch/features.py` `SPECS` (single source of truth; `FAMILY` and
`FEATURE_SPECS` derive from it) and built in `_structure` / `_momentum`. All are ATR-normalised or
bounded so they can pass the stationarity gate, and all are shift/`cummax`-based so the central leak
tests (`test_no_future_information`, truncation-reproducibility) cover them for free.

### 2a. The levels

| Feature                    | Formula (causal)                                                                                                                                                                       | Sign convention                                                                                                                       |
|----------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| `dist_prev_high_atr`       | `(prev_high − close) / ATR14`                                                                                                                                                          | `> 0` price below yesterday's high (room left); `<= 0` level taken                                                                    |
| `dist_prev_low_atr`        | `(close − prev_low) / ATR14`                                                                                                                                                           | `> 0` price above yesterday's low; `<= 0` level taken                                                                                 |
| `broke_prev_high_today`    | `1.0` once the **running** intraday `cummax(high)` has exceeded `prev_high`, else `0.0`                                                                                                | latching, one-way within a day                                                                                                        |
| `broke_prev_low_today`     | `1.0` once the running intraday `cummin(low)` has broken below `prev_low`, else `0.0`                                                                                                  | latching, one-way within a day                                                                                                        |
| `prev_high_break_progress` | within-day progress since the first take-out: `0` before it, `(bar_of_day − break_bar + 1) / bars_in_day` after, so the column is defined on every bar of every day with a prior level | freshness of the break (re-encoded 2026-12-07: the raw bar-age was NaN on ~60% of bars and failed the stationarity gate's NaN budget) |
| `prev_range_atr`           | `(prev_high − prev_low) / ATR14`                                                                                                                                                       | yesterday's width: the regime context, not a trigger                                                                                  |

`prev_range_atr` and the two `dist_prev_*` features have a **day-constant numerator** and a
live per-bar denominator — so the ratio varies intraday *only* through ATR14. That is the property
their test asserts (same shape as the existing `dist_to_year_high` day-constancy test).

### 2b. The velocities — why they are not optional

A gradient-boosted tree consumes **one row per bar** and cannot difference a series itself: "the
indicator changed over a period" only exists if it is pre-computed as a column. The levels above
say *where* a level is; they cannot say that price is **closing on it** versus **drifting into it
over hours**, which is a different trade. Two velocity columns are therefore added, and no more:

| Feature                | Formula (causal)                                                                                       | Family    | Note                                                                                                    |
|------------------------|--------------------------------------------------------------------------------------------------------|-----------|---------------------------------------------------------------------------------------------------------|
| `dist_prev_high_delta` | `dist_prev_high_atr[t] − dist_prev_high_atr[t−6]`, **NaN unless bar `t−6` is in the same trading day** | structure | 30-min speed of approach to yesterday's ceiling; `> 0` = distance growing = falling away from the level |
| `rsi_14_delta`         | `rsi_14[t] − rsi_14[t−12]`                                                                             | momentum  | 1-hour change of RSI; with price it makes **divergence** (new high, weaker RSI) representable at all    |

The same-day mask on `dist_prev_high_delta` is load-bearing, not tidiness: `prev_high` **resets at
the day boundary**, so an unmasked 6-bar difference taken in the first half hour of a session would
measure the level switching overnight rather than any price movement. `rsi_14_delta` needs no mask —
RSI is one continuous recursion across days, so its lookback crosses the boundary harmlessly.

Neither may be a re-encoding of its own level. `rsi_14` and `rsi_reversion` already sit in the
registry at correlation exactly **−1.0** (a documented duplicate), so the velocity columns carry an
explicit non-redundancy assertion (`|corr(delta, level)| < 0.95`) to stop that pattern spreading.

Deferred to a follow-up, deliberately **not** in this batch: session-scoped levels
(`dist_asia_high_atr` / `dist_asia_low_atr`). They are a different conditioning object (intraday
session, not prior day) and bundling them would make an importance ranking ambiguous.

## 3. Model

`sklearn.ensemble.HistGradientBoostingRegressor` (installed; no new dependency), defaults plus
`early_stopping` against a tail slice of the *train window only*. Regressor rather than classifier so
the score is in return units and drops into the existing cost-hurdle logic.

- **X:** the full stationary feature frame. Note that prior highs/lows are *not* the only levels
  the model sees: `rsi_14` (Wilder RSI(14) − 50), `rsi_reversion`, `dist_ema_250_atr`
  (`(close − EMA250)/ATR14`) and `ema250_slope` are already registered and already survive the
  stationarity gate, so the momentum and trend-distance axes need no new work. Column count depends
  on the cache state — `SPECS` declares 103, but a stale `features.parquet` may carry fewer (see §5).
  Eight new columns (§2a + §2b) land on top of whatever the rebuild produces.
  Change-over-time is otherwise already partly covered — `ema250_slope`, `roc_accel` (a second
  derivative), `rv_ratio`, `vol_percentile_20d`, `ar_innov_z_*`, `bars_since_swing_*` — but *not*
  for RSI and *not* for any level, which is the gap §2b fills.
- **y:** `label_{h}` = forward open→open log return over `h ∈ {30m, 60m, 120m}` bars, M5 grid.
- **Score:** the out-of-fold prediction, cross-sectionally z-scored on the train window only.
- **Trigger:** enter long where the score rises above a train-calibrated upper hurdle, short below
  the lower hurdle — `signals.curve_threshold` does exactly this against the cost hurdle, fitted
  with `calib_end =` last training bar so the traded segment is never seen.

## 4. Validation battery (pre-registered gates)

Every scored cell (horizon × k × hurdle-grid point) increments `config.TRIALS`. Nothing below is
tuned on out-of-sample data.

1. Net EV > 0 on the primary cell, at 1× cost.
2. Net EV > 0 at `config.COST_STRESS_MULT` (2×) cost.
3. Purged walk-forward **fold EV sign consistency ≥ `config.STABILITY_MIN_SIGN_CONSISTENCY` (0.60)**.
4. **Deflated Sharpe > 0.5** at the honest accumulated `n_trials`.
5. **Mode-inversion control:** trade the same geometry against the model's sign; the real side must beat it.
6. **Shuffled-label null:** retrain the identical model on permuted targets. If *that* trades as well,
   what looked like signal is leakage or luck — this is the study's single most important control.
7. **No-lookahead:** an entry decided at bar `t` must be unchanged when all bars after `t` are mutated.
8. **EMA250 confirmatory control (trend filter).** `dist_ema_250_atr` and `ema250_slope` now
   **ship in the current cache**: after `build_cache.py --force` both are registered in `SPECS`
   (111 columns) and both survive the stationarity gate, so they are already present in the model's
   `X`. The §1 warm-up caveat is therefore satisfied and the control can no longer *add* them to a
   set that lacked them — it runs as an **ablation** via `scripts/gbt_signal_study.py --ema250-confirm`:
   fit the primary battery three ways (full `X`; `X` minus both EMA250 columns; `X` minus
   `dist_ema_250_atr` alone) and flag a *setup flip* when a reward cell's net-EV sign, or the
   overall `supported` verdict, changes versus full `X`. Outcome (logged in
   [`docs/gbt-prior-level-results.md`](../../gbt-prior-level-results.md)): **no setup flips** —
   removing the trend-filter columns leaves the trade book byte-identical, so `dist_ema_250_atr`
   is not decisive. Method caveat: `run()` increments the shared `config.TRIALS` on every scored
   variant, so the three in-process configs report a monotonically shrinking DSR purely from
   trial-count inflation, *not* from any change in the trades — read the trade identity, not the
   DSR delta, as the evidence.

A clean null is an acceptable, publishable outcome; the verdict is *derived* from these numbers and
never typed into the report.

## 5. Files

| Path                                        | Role                                                                                               |
|---------------------------------------------|----------------------------------------------------------------------------------------------------|
| `alpharesearch/features.py`                 | SPECS entries + `_structure` builder for the six levels                                            |
| `tests/test_features.py`                    | six feature tests + registry-membership assertion (written first)                                  |
| `scripts/gbt_signal_study.py`               | owns all scoring: per-fold model fit → out-of-fold score → bracket trades → gates → verdict dict   |
| `tests/test_gbt_signal_study.py`            | pure-function tests: fold disjointness, bracket geometry, shuffled-null dominance (loaded by path) |
| `notebooks/08_gbt_prior_level_signal.ipynb` | rendered report via `nb_build_gbt.py` + `build_gbt_notebook.py` — built & executed on the 2026-12-08 cache |

Cache note: **`scripts/build_cache.py --force` (≈425 s) is mandatory before this study runs off
parquet, independent of the six new features.** Audited at spec time, `SPECS` declared 103 columns
while `data_cache/features.parquet` carried 98 of them — the six `ar_phi_*`/`ar_innov_z_*` columns
were declared but absent, i.e. the cache was stale against the registry — plus a non-registry
`datetime` column that a naive `X = df.all_columns()` would silently feed to the model. The study
must therefore select columns from `SPECS` (intersected with what survived the stationarity gate),
never take the parquet frame wholesale. The same rebuild is what lands the six new prior-level
columns; a stationarity-gate drop of one of them is a possible *outcome*, not a build failure — and
must be reported, not hidden. While iterating, the study may recompute features in-memory from
cached bars and skip the rebuild entirely.

**Status (2026-12-08):** the `--force` rebuild has since been run, so `features_stationary.parquet`
now carries the full `SPECS` frame including the EMA250 columns (`dist_ema_250_atr`/`ema250_slope`,
both surviving the stationarity gate); the notebook above and `docs/gbt-prior-level-results.md` are
rendered from that rebuilt cache.
