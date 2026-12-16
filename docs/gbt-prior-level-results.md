# GBT Prior-Level Signal Baseline — Negative Finding (2026-12-07)

**Status:** Accepted null result (numbers refreshed 2026-12-16, see revision note below). A
gradient-boosted tree trained on the full stationary feature
frame — including the eight new prior-high/prior-low level and velocity columns — carries **no
positive expected value separable from noise** on XAUUSD M5 net of MGC cost under the universal
3×ATR(300) bracket. The primary/k2 edge (+0.39 bps) does not beat its own shuffled-label null
(+0.49 bps) — the decisive failure. Unlike the original run, the mode-inversion control no longer
*out-signs* it (−1.13 bps against the real book's +0.39): the learned direction is not backwards,
it simply fails to separate from a retrain on permuted targets.

> **2026-12-16 revision.** Production labels moved to ATR units
> (`data.make_labels`: $ difference ÷ shifted ATR(14)), and this study's hurdle calibration had
> been netting a *price*-converted cost round turn ($/price) against those ATR-unit labels — a
> ~1000× understatement at the sample median (the $/ATR vs $/price divide is price/ATR itself).
> `book()` now nets `COST_ROUNDTURN / label_scale(bars)` when calibrating the `curve_threshold`
> hurdle (bracket-trade EV itself stays log-return price P&L, $/oz → bps as before), and the
> shuffled null permutes only finite ATR-unit targets, preserving the label warm-up NaN mask.
> Verdict unchanged (`supported = False`); the *shape* of the failure changed — see Results.

Design: [gbt-prior-level-signal-design.md](superpowers/specs/2026-12-06-gbt-prior-level-signal-design.md) ·
Runner: [`scripts/gbt_signal_study.py`](../scripts/gbt_signal_study.py) ·
Tests: [`tests/test_gbt_signal_study.py`](../tests/test_gbt_signal_study.py)

The hypothesis (§0: prior levels are decision-relevant and their interaction with context —
compression, session, range width — carries EV no single feature expresses) and the exact trade
definition (score crosses a train-calibrated hurdle → enter `open[t+1]`, frozen 1R = 3×ATR(300),
target k·R, stop checked before target, flat at the trading-day end) live in §0–§4 of the spec and
are implemented verbatim in the runner — not restated here.

## Setup

| Item       | Value                                                                                                                                                                          |
|------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Data       | `data_cache/bars.parquet` — 132,671 bars, 491 trading days, XAUUSD M5 (naive HKT)                                                                                              |
| Model      | `HistGradientBoostingRegressor`, fixed hyperparameters (no search), `early_stopping` on a tail slice of the **train** window only                                              |
| X          | 110 stationarity-kept registry columns (`SPECS` declares 111; `or_width_atr` gated out). Selected from `SPECS ∩ kept`, never the parquet frame wholesale (`datetime` excluded) |
| y          | `label_60m` = forward open→$-difference over 12 M5 bars in **ATR units** (÷ shifted `ATR(14)`, `data.make_labels`), same-day truncated; `LABEL_HORIZONS = {30m, 60m, 120m}`  |
| Score      | out-of-fold prediction, z-scored on the **train** window only                                                                                                                  |
| Trigger    | long above / short below a `signals.curve_threshold` hurdle fitted with `calib_end =` last training bar (traded segment never seen)                                            |
| Risk       | 1R = `3 × ATR(300)` frozen at entry (identical to the continuation/ICT studies)                                                                                                |
| Exit       | target = `entry ± k·R`, k ∈ {2, 3}; stop = `entry ∓ 1R`; **stop checked before target**; flat at day end; no entry within `FLAT_BUFFER_BARS = 6`                               |
| Cost       | `COST_PER_SIDE` = $0.19/oz per side; net EV in bps of price (log space, bracket P&L); hurdle calibration nets $/ATR (`COST_ROUNDTURN / label_scale`); re-checked at `COST_STRESS_MULT = 2×` |
| Controls   | shuffled-label null (retrain on targets permuted over the finite ATR-unit values, NaN mask kept) · mode-inversion (mirror the side)                                             |
| Validation | 6-fold purged walk-forward EV sign-consistency (`STABILITY_MIN_SIGN_CONSISTENCY = 0.60`) + Deflated Sharpe (`> 0.5`) at `config.TRIALS = 2`                                    |

## Results (`scripts/gbt_signal_study.py`, refreshed 2026-12-16; raw dump `data_cache/_gbt_atr_unit_run.json`)

**Reward grid (primary = 60m, both sides, 1× cost):**

| Cut          | n     | EV net (bps) | target-reach | avg R   | median hold | flat share |
|--------------|-------|--------------|--------------|---------|-------------|------------|
| primary/k2   | 3,176 | **+0.39**    | 0.288        | −0.011  | 22          | 0.116      |
| primary/k3   | 2,349 | **−0.48**    | 0.181        | −0.032  | 27          | 0.161      |

**Matched controls (k=2):**

| Cut                      | n     | EV net (bps) | target-reach | avg R  | median hold |
|--------------------------|-------|--------------|--------------|--------|-------------|
| primary/k2 (real)        | 3,176 | +0.39        | 0.288        | −0.011 | 22          |
| inversion (C1)           | 3,224 | **−1.13**    | 0.282        | −0.033 | 21          |
| shuffled-label null (C2) | 3,146 | **+0.49**    | 0.287        | −0.004 | 21          |

Cost stress on the headline: **−0.55 bps** at 2× cost. Deflated-Sharpe detail: trade-Sharpe +0.0074,
**DSR 0.4597** at 2 honest trials; fold EV sign-consistency **0.5 over 6 folds**.

Per-side (transparency, not a gate): primary/k2/long = −0.46 bps (1,809), primary/k2/short = +1.51 bps (1,367).

**Verdict: `supported = False`** — failing clauses (each derived from the numbers above):

1. **Shuffled-label null (C2):** the real signal (+0.39 bps) does **not** beat retraining on permuted
   targets (+0.49 bps) — this study's most important control fails: no learned edge separates from
   noise. This alone is decisive; everything else is detail.
2. **Primary EV:** +0.39 bps at k=2 is inside the noise band above, and k=3 is negative (−0.48) —
   not robustly positive at either reward multiple.
3. **Cost stress:** −0.55 bps at 2× cost — even the k=2 number is not a thin edge cost could preserve.
4. **Deflated Sharpe:** 0.4597 (trade-Sharpe 0.0074) — under 0.5, and barely deflated at only 2
   trials, so this is a genuinely flat result, not a heavily-penalised one.
5. Fold EV sign-consistency 0.5 over 6 folds — under the 0.60 gate: the sign itself is a coin flip
   across windows.

(The mode-inversion clause now **passes**: the mirror book at −1.13 bps is worse than the real book
at +0.39 — the 2026-12-07 "backwards sign" finding was a units artefact, not a property of the data.)

## Interpretation

1. **The tree found nothing to express.** The one *supported* finding in the repo — prior-day-high
   break **continuation** (notebook 03 §H, EV ≈ +7 bps, DSR 0.72) — is exactly the AND-structure this
   model was built to rediscover. At 60m on the full frame it does not reappear: the level columns
   are diluted across 110 mostly-momentum/trend features already shown null elsewhere in the repo,
   and the day-end-capped bracket does not hold the continuation long enough to pay for the stop.
2. **A clean null, not a backwards signal.** With the hurdle cost netted in the label's own units,
   the real book beats its inversion (+0.39 vs −1.13 bps) but the shuffled-label book beats it right
   back (+0.49): the small k=2 tilt is a property of the bracket harness, present in the noise
   control too. The original run's "mildly backwards" framing was an artefact of the ~1000×
   understated cost hurdle distorting the calibrated threshold, not something the market was doing.
3. **No horizon/direction rescue.** k=3 loses, the long side loses, the stressed EV is negative and
   fold sign-consistency is 0.5. The short-side +1.51 bps (1,367 trades) sits inside the ±0.5 bps
   real-vs-null spread and is not a carve worth a new pre-registered trial — the whole battery is
   coherently null.
4. **Harness integrity.** Every guard matched prior studies and is covered by a test: strictly-causal
   prior-day levels, `open[t+1]` entry, stop-before-target worst case, day-end flat with buffer, folds
   that keep train strictly before test (purge + embargo), standardisation on train statistics only,
   a `curve_threshold` hurdle that never sees the traded segment, and a no-lookahead test that
   re-scores under future-bar mutation. The null is a finding, not a harness failure.

## Before retrying (if ever)

- **Feed the known event, don't rediscover it.** The continuation trigger is already a clean,
  supported signal; a focused model restricted to the eight level/velocity columns (plus that event
  flag) tests whether the tree adds anything *on top of* the one thing that works, instead of
  burying it in 110 columns. Each narrowing is a new pre-registered, logged trial.
- **Match the holding to the mechanism.** The surviving edge lived at a *longer* effective hold; here
  the bracket is capped at the trading-day end. A label/exit that gives the continuation room is a
  different hypothesis, not a poked sub-cell of this one.
- **Extend `k` only.** Under the universal 1R = 3×ATR(300) rule the stop is frozen and **not** a
  knob, so the only lever is a larger target multiple. The k-grid already shows the trend (k=3 is
  worse, not better), so this is unlikely to rescue — but it must be a logged trial, never tuning.

## Reproduce

```bash
.venv/bin/python -c "import sys; sys.path[:0]=['scripts','.']; \
import importlib.util as u; s=u.spec_from_file_location('gs','scripts/gbt_signal_study.py'); \
m=u.module_from_spec(s); s.loader.exec_module(m); print(m.run()['verdict'])"
# requires data_cache/*.parquet current with SPECS (see spec §5): scripts/build_cache.py --force
# tests:
.venv/bin/python -m pytest tests/test_gbt_signal_study.py -v
```
