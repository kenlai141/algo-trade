# EMA250 Displacement-Regime Hypothesis — Design

**Status:** approved definition, awaiting spec review → then implementation plan.
**Date:** 2026-12-01
**Amendment (2026-12-16):** the cost/EV definitions in §4–§7 were updated after
`data.make_labels` switched to ATR-unit dollar differences (docs/data_model.md §5) —
matching the re-executed study script and `notebooks/07_ema250_displacement_regime.ipynb`.
The rest of the text is the original approved design.
**Instrument / feed:** XAUUSD M5 (naive HKT), the repo's standard `bars` frame.
**Scope:** adds two EMA250 features to the *tested* feature pipeline and defines the
single two-stage experiment that decides whether the displacement-regime edge is real.
This is a **feature + conditional-EV/IC study only** — no PnL backtest, no order engine,
no live execution. If nothing survives §5's bar, that null *is* the result, exactly as the
zone S/R study (`2026-12-01-zone-support-resistance-design.md`) reported its nulls.

---

## 1. The hypothesis (canonical)

> Anchor on a **250-period EMA of the M5 close** (≈ one trading day of prices). Measure how
> far price has **displaced** from it, in ATR units. When price is **close** to the EMA, **follow
> the trend** (trade with the sign of the EMA250 slope). When price has **stretched too far** from
> the EMA, **fade it** (trade back toward the EMA). Entries are looked for during a session-open
> window; the best entry time-of-day and holding horizon are *discovered by an exhaustive, fully
> logged search*, not assumed — the initial guess (≈8–9am HKT) is reported explicitly but is one
> candidate among many.

The whole claim reduces to a **shape**: the conditional expected forward return, binned by
*signed* distance-from-EMA250, must trace an **N / tent through the origin** — long-pays in the
far-below tail, short-pays in the far-above tail, and a sign flip back toward the trend through
the middle. Everything below makes that shape computable, searchable, and falsifiable.

Deliberately **fixed by prior conversation** (not re-litigated here):
- EMA250 is computed on the **M5 close series** (`span=250`, `adjust=False`), not a daily chart.
- "Open at about 8–9am" means **HKT wall clock**, and is a **search axis**, not a preset gate.
- Distance is **ATR-normalised** with a **fixed absolute ATR cut** (`K`), not a percentile.
- Trend leg follows the **sign of the EMA250 slope**; reversion leg trades **against `dist`**.
- Horizon and entry time are searched **jointly** (`tod × horizon`), each config counted as a trial.

## 2. New features (into `alpharesearch/features.py`)

Two declared columns, added to `SPECS` (family, formula) and produced by the existing family
builders. Both use `adjust=False` EWM so the central truncation/mutation leak tests hold exactly.

| Name               | Family           | Formula                          | Builder           |
|--------------------|------------------|----------------------------------|-------------------|
| `dist_ema_250_atr` | `mean_reversion` | `(close - EMA250) / ATR14`       | `_mean_reversion` |
| `ema250_slope`     | `trend`          | `(EMA250 - EMA250[-12]) / ATR14` | `_trend`          |

`EMA250 = close.ewm(span=250, adjust=False).mean()`; `ATR14 = MS.atr(df, 14).replace(0.0, np.nan)`.

Properties that the tests must lock in:
- **Causal / no lookahead.** EWM (`adjust=False`) is a pure forward recursion; `shift(12)` is
  backward. `test_no_future_information` (mutate tail ×1.5) and
  `test_features_use_only_the_past_of_a_truncated_sample` (build on `bars[:cut]`) both pass.
- **Finite after warm-up.** At `iloc[3000:]` both are populated (span=250 half-life ≈ 173 bars).
- **No inf.** division by a `replace(0, np.nan)` ATR, never a raw zero.
- **Non-constant, non-duplicate.** Distinct from `dist_ema_20_atr`, `ema_ratio_50`, `hma_dist`.

Because `build_cache.py`'s `TRACKED` list carries none of these knobs, adding features requires a
plain cache rebuild (`build_cache.py --force`) to refresh `features.parquet`; no config-stale
signal is triggered.

## 3. Study object: the idealized displacement-regime position

Given a near/far cut `K` (ATR units) and, per bar `t`, `dist[t] = dist_ema_250_atr[t]`,
`slope[t] = ema250_slope[t]`:

```
pos(t) =  +1   if |dist| <  K  and slope > 0      # near, trend up    -> long
          -1   if |dist| <  K  and slope < 0      # near, trend down  -> short
          -1   if dist >=  K                      # far above         -> fade short
          +1   if dist <= -K                      # far below         -> fade long
           0   warm-up / NaN inputs / |slope| ~ 0 near-side tie-break
```

The **far** leg never needs the slope (it is defined purely by fading the displacement); the
**near** leg needs the slope to pick the direction. This is the hard prior from §1, encoded as a
deterministic function; §4 tests whether the *data* agrees with it rather than assuming it pays.

## 4. Stage 1 — mechanism diagnostic (no thresholds committed)

For each **time-of-day bucket × horizon**, evaluate the conditional behaviour of forward return
given signed `dist`, using the existing `signals.conditional_ev`:

- **Primary (interpretable) view:** bin `dist` into fixed ATR bands
  `{≤ -3, -3..-2, -2..-1, -1..0, 0..1, 1..2, 2..3, ≥ 3}` and report, per band, mean
  `label_h` (bps = 1e4 × the ATR-unit label, not price bps) and hit-rate. The signature of a
  live hypothesis is a **monotone sign flip**
  across the tails vs the middle: `EV[dist ≤ -K] > 0`, `EV[dist ≥ +K] < 0` (fade), *and*
  `sign(EV)` in the near bands following `sign(dist)` (trend).
- **Robustness view:** `signals.conditional_ev(dist_ema_250_atr, label_h, cost)` (50 bins,
  percentile-based, scale-drift-immune) at each tod bucket, printed so the shape is visible
  even where the fixed bands are too coarse.

tod bucket = trading-day **hour** (`bars["hour"]`, HKT). Horizons = `config.HORIZONS`
(5m/10m/15m/30m/60m). Stage 1 is descriptive: it establishes *whether the N-shape exists at all*
and roughly *where in the day*, before any position is constructed. If the shape is absent
everywhere, Stage 2 is still run (to record the null) but is expected to fail the bar.

## 5. Stage 2 — pre-registered dual-mode position test

- **Metric per config:** net expected value of the §3 position at a horizon, restricted to bars
  whose entry tod falls in window `W`:
  `EV_net = mean( pos(t) · label_h(t) − COST_ROUNDTURN / label_scale(t) )` over `t ∈ W`, with
  `label_scale = MS.atr(df, config.LABEL_ATR_N).shift(1)` (`data.label_scale`): the label is an ATR-unit
  $ difference, so the dollar round-turn is converted through the label's own normaliser — the
  same `make_signal(scale=...)` convention, never the price divide (which understates the
  hurdle ~1000x — the sample-median price/ATR — against ATR-unit labels). The label already
  enforces same-day-flat (crossing exits are NaN), and `label` entry is `open[t+1]`, so no
  signal earns its own bar.
- **Bounded, fully-logged search grid:**
  - `W` = every trading-day hour-of-entry (plus the explicit **8–9am HKT** cell reported by name)
  - `h ∈ {5m, 10m, 15m, 30m, 60m}`
  - `K ∈ {1.0, 1.5, 2.0, 2.5, 3.0}` ATR (headline `K = 2.0`)
  Every distinct scored configuration increments `config.TRIALS` so the Deflated Sharpe is
  computed against the honest number of attempts, not one.
- **Pre-registered verdict bar** — a winning cell must clear **ALL** of:
  1. **Cost:** net EV > round-turn cost (and re-checked under `COST_STRESS_MULT = 2`).
  2. **Placebo (day-rotation):** `evaluation.placebo_ic` on `pos · sign-carrying score` — real
     result sits outside the whole-day-rotation null at the 5% level.
  3. **Walk-forward sign consistency:** `evaluation.purged_walk_forward` folds retain the same
     EV sign in ≥ `config.STABILITY_MIN_SIGN_CONSISTENCY` of them.
  4. **Deflated Sharpe:** `evaluation.deflated_sharpe` is positive at the honest `n_trials`.

- **Two controls that actually decide it** (every claim in this repo ships with a matched
  placebo; the verdict is meaningless without them):
  1. **Mode-inversion control** — the *same* construction with the rule **flipped**: trend-follow
     when *far*, fade when *near*. If the inverted version scores as well as the hypothesis, then
     the near/far *assignment* is not the edge (something generic — e.g. a net directional tilt —
     is), and the hypothesis is called unsupported even if raw EV is positive.
  2. **Trend-beta decomposition** — `evaluation.trend_beta_decomposition` on the strategy's
     per-bar return stream. Gold rose ≈ 113% in this sample; a net-long book earns that drift for
     free, so the residual (alpha after removing beta) is the number that counts, not headline Sharpe.

A cell that passes §5 is reported as a *candidate* with its `tod / h / K`, net EV, paired t,
placebo percentile, fold-consistency, and beta-adjusted alpha — **and** both control rows printed
beside it. A cell that fails any clause is recorded as a null with the same transparency.

## 6. Code placement & interfaces

- **`alpharesearch/features.py`** — the two `SPECS` entries + computation in `_trend` /
  `_mean_reversion` (§2). No new module.
- **`scripts/ema250_regime_study.py`** — the single owner of the analysis, mirroring the
  `sr_spotcheck.py` convention (returns DataFrames, not just prints, so the notebook renders the
  same objects the checker used). Public functions:
  - `load_frames() -> (bars, feats, labels)` — reads `bars/features/labels.parquet` from cache.
  - `dual_mode_position(dist, slope, K) -> pd.Series` — the §3 constructor (unit-tested).
  - `ev_by_distance_band(bars, feats, labels, ...) -> pd.DataFrame` — Stage 1 fixed-band table.
  - `conditional_ev_curves(bars, feats, labels, ...) -> pd.DataFrame` — Stage 1 percentile view.
  - `position_ev_grid(bars, feats, labels, Ks, hours) -> pd.DataFrame` — Stage 2 grid, one row per
    `(W, h, K)`, incrementing `config.TRIALS`.
  - `inversion_control(...)` and `beta_decomposition(...)` — §5 controls.
  - `main()` with `--force-rebuild`-style argparse, prints the verdict tables; `--days`/`--seed`
    for a fast spot sample if desired.
- **`scripts/build_ema250_notebook.py` + an `ema250_cells()` builder** — renders the returned
  tables into a **new** `notebooks/03_ema250_regime_verification.ipynb`, reusing
  `nb_lib.setup_cells()` so the import surface and cache-verify gate are byte-identical to
  notebooks 01/02. **Deferred to the plan phase** (the user asked to start with the features +
  study script); the spec reserves the location so it cannot drift later.
- **Tests** — extend `tests/test_features.py` with the two feature assertions (§7); add
  `tests/test_ema250_study.py` for the position constructor and control wiring.

## 7. Parameters (defaults, all overridable)

| Knob             | Default                                                          | Meaning                                         |
|------------------|------------------------------------------------------------------|-------------------------------------------------|
| `ema_span`       | 250                                                              | EWM span on the M5 close (≈ 1 trading day)      |
| `slope_lookback` | 12 bars (1h)                                                     | differencing window for `ema250_slope`          |
| near/far cut `K` | 2.0 ATR (sweep 1–3)                                              | absolute `                                      |dist|` split, in ATR units           |
| atr_n            | 14                                                               | Wilder ATR for normalisation                    |
| tod bucket       | trading-day hour                                                 | HKT `bars["hour"]`; 8–9 HKT reported explicitly |
| horizons         | `config.HORIZONS`                                                | 5m/10m/15m/30m/60m                              |
| cost             | `COST_ROUNDTURN/label_scale(t)` ≈ 1000 bps/round-turn (ATR-unit) | + a 2× stress run                               |
| sign consistency | `STABILITY_MIN_SIGN_CONSISTENCY` (0.60)                          | walk-forward fold agreement                     |

## 8. Out of scope (YAGNI)

No PnL / equity curve / ATR-stop order backtest (explicitly declined); no per-fold re-tuning of
`K` beyond the logged grid; no HMM or `regime.py` gating of this signal; no capacity/crowding
study; no live or paper execution. The notebook builder is deferred to the plan phase but does not
change the study's conclusions. The trend-direction is fixed to `ema250_slope` sign; if the user
later wants `sign(dist)` or short-momentum as alternative near-leg directions, each becomes an
additional logged family of trials, not a silent swap.

## 9. Tests (definition of done)

`tests/test_features.py` (additions):
- `dist_ema_250_atr` and `ema250_slope` are in `SPECS`, produced by `build_features`, and covered
  by the existing central leak tests (`test_no_future_information`, truncation-reproducibility).
- `test_ema250_distance_sign`: where `close > EMA250` the distance is positive (spot check).
- `test_ema250_slope_matches_manual`: `ema250_slope` equals
  `(e250 - e250.shift(12)) / atr` recomputed independently on a small frame.

`tests/test_ema250_study.py` (new):
- `dual_mode_position` returns `{-1, 0, +1}`; near-side uses slope sign; far-side ignores slope
  and uses `-sign(dist)`; a `|dist|` exactly at `K` is classified "far"; NaN inputs → 0.
- Position constructor is **causal**: changing future `dist`/`slope` does not alter `pos(t)`.
- Grid function increments `config.TRIALS` by exactly the number of distinct configs scored.

## 10. Open questions for your review

1. **Near-side tie-break:** when `|dist| < K` and the slope is effectively flat, default to `pos=0`
   (stand aside). Confirm, or force the far-style fade instead.
2. **Grid size / trial honesty:** `hours(~24) × 5 horizons × 5 K ≈ 600` configs. Confirm we log all
   of them into `config.TRIALS` (conservative Deflated Sharpe) rather than only the headline `K`.
3. **Deliverable boundary now:** features + study script (this turn), notebook builder next. OK, or
   want `notebooks/03` in the same pass?
