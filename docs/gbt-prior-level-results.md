# GBT Prior-Level Signal Baseline — Negative Finding (2026-12-07)

**Status:** Accepted null result. A gradient-boosted tree trained on the full stationary feature
frame — including the eight new prior-high/prior-low level and velocity columns — carries **no
positive expected value** on XAUUSD M5 net of MGC cost under the universal 3×ATR(300) bracket. The
model does not beat its own shuffled-label null, and the mode-inversion control *out-signs* it: the
learned direction is not just absent, it is mildly backwards.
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
| y          | `label_60m` = forward open→open log return over 12 M5 bars, same-day truncated; `LABEL_HORIZONS = {30m, 60m, 120m}`                                                            |
| Score      | out-of-fold prediction, z-scored on the **train** window only                                                                                                                  |
| Trigger    | long above / short below a `signals.curve_threshold` hurdle fitted with `calib_end =` last training bar (traded segment never seen)                                            |
| Risk       | 1R = `3 × ATR(300)` frozen at entry (identical to the continuation/ICT studies)                                                                                                |
| Exit       | target = `entry ± k·R`, k ∈ {2, 3}; stop = `entry ∓ 1R`; **stop checked before target**; flat at day end; no entry within `FLAT_BUFFER_BARS = 6`                               |
| Cost       | `COST_PER_SIDE` = $0.19/oz per side; net EV in bps (log space); re-checked at `COST_STRESS_MULT = 2×`                                                                          |
| Controls   | shuffled-label null (retrain on permuted targets) · mode-inversion (mirror the side)                                                                                           |
| Validation | 6-fold purged walk-forward EV sign-consistency (`STABILITY_MIN_SIGN_CONSISTENCY = 0.60`) + Deflated Sharpe (`> 0.5`) at `config.TRIALS = 2`                                    |

## Results (`scripts/gbt_signal_study.py`)

**Reward grid (primary = 60m, both sides, 1× cost):**

| Cut          | n     | EV net (bps) | target-reach | avg R   | median hold | flat share |
|--------------|-------|--------------|--------------|---------|-------------|------------|
| primary/k2   | 2,952 | **−1.57**    | 0.272        | −0.059  | 21          | 0.115      |
| primary/k3   | 2,183 | **−2.01**    | 0.170        | −0.067  | 26          | 0.164      |

**Matched controls (k=2):**

| Cut                      | n     | EV net (bps) | target-reach | avg R  | median hold |
|--------------------------|-------|--------------|--------------|--------|-------------|
| primary/k2 (real)        | 2,952 | −1.57        | 0.272        | −0.059 | 21          |
| inversion (C1)           | 2,910 | **−0.93**    | 0.287        | −0.015 | 20          |
| shuffled-label null (C2) | 3,174 | **−2.22**    | 0.268        | −0.070 | 21          |

Cost stress on the headline: **−2.6 bps** at 2× cost. Deflated-Sharpe detail: trade-Sharpe −0.029,
**DSR 0.017** at 2 honest trials; fold EV sign-consistency **0.833 over 6 folds**.

*(All figures are the 2026-12-08 rebuilt-cache run — EMA250 columns now in `X` — identical to notebook
`08_gbt_prior_level_signal.ipynb`.)*

Per-side (transparency, not a gate): primary/k2/long = −2.08 bps (1,509), primary/k2/short = −1.03 bps (1,443).

**Verdict: `supported = False`** — failing clauses (each derived from the numbers above):

1. **Primary EV:** −1.57 bps at k=2, −2.01 bps at k=3 — not positive at either reward multiple.
2. **Cost stress:** −2.6 bps at 2× cost — the negative EV is not a thin edge cost could preserve.
3. **Deflated Sharpe:** 0.017 (trade-Sharpe −0.029) — under 0.5, and deflation is barely engaged at
   only 2 trials, so this is a genuinely flat result, not a heavily-penalised one.
4. **Mode-inversion (C1):** trading *against* the model (−0.93 bps) loses **less** than trading with
   it (−1.57 bps) — the learned sign is backwards, not merely weak.
5. **Shuffled-label null (C2):** the real signal (−1.57 bps) does beat retraining on permuted targets
   (−2.22 bps) by ~0.65 bps — but **both books are deeply negative**, so "beating the null" only means
   being less wrong than noise, not holding a positive edge.
6. Fold EV sign-consistency (0.833 over 6 folds) nominally clears 0.60 — but only as agreement on a
   **negative** number across folds; the model is reliably wrong, not intermittently right.

### EMA250 confirmatory control (`--ema250-confirm`) — logged 2026-12-08

The `dist_ema_250_atr` / `ema250_slope` trend-filter columns now **ship in the rebuilt cache**
(`build_cache.py --force`, 2026-12-08): both are in `SPECS` (111) and both survive the stationarity
gate, so they are already in the model's `X`. The control therefore runs as an ablation — fit the
primary battery on full `X`, on `X` minus both EMA250 columns, and on `X` minus `dist_ema_250_atr`
alone — and flags a *setup flip* when a reward cell's net-EV sign changes versus full `X`.

| Config (`--ema250-confirm`, 60m, 1× cost) | k | n     | EV net (bps) | flip vs baseline |
|-------------------------------------------|---|-------|--------------|------------------|
| with_all (baseline, EMA250 in `X`)        | 2 | 2,952 | **−1.57**    | —                |
| with_all                                  | 3 | 2,183 | **−2.01**    | —                |
| without both EMA250 columns               | 2 | 2,952 | −1.57        | same             |
| without both EMA250 columns               | 3 | 2,183 | −2.01        | same             |
| without `dist_ema_250_atr` only           | 2 | 2,952 | −1.57        | same             |
| without `dist_ema_250_atr` only           | 3 | 2,183 | −2.01        | same             |

**Verdict: no setup flips.** Removing the trend-filter columns leaves the trade book byte-identical
(same `n`, same EV to the cent), so `dist_ema_250_atr` contributes nothing to the calibrated-bracket
decisions — it is **not decisive**. The baseline is itself already null (EV < 0 at both k,
`supported = False`), so there is no positive edge for the filter to overturn. Reproduce:
`.venv/Scripts/python.exe scripts/gbt_signal_study.py --ema250-confirm`.

Two notes: (1) the headline grid and controls above are that same 2026-12-08 rebuilt-cache run, so the
`with_all` figures here match the headline exactly (−1.57 / −2.01 bps, n 2,952 / 2,183); the earlier
2026-12-07 pre-rebuild run differed in the last decimals because the feature frame shifted. (2) The
control reports DSR 0.017 / 0.004 / 0.002 across the three configs; that spread is a `config.TRIALS`
inflation artifact from three sequential `run()` calls in one process, **not** a change in the
(trade-identical) books — see spec §4.8.

## Interpretation

1. **The tree found nothing to express.** The one *supported* finding in the repo — prior-day-high
   break **continuation** (notebook 03 §H, EV ≈ +7 bps, DSR 0.72) — is exactly the AND-structure this
   model was built to rediscover. At 60m on the full frame it does not reappear: the level columns
   are diluted across 110 mostly-momentum/trend features already shown null elsewhere in the repo,
   and the day-end-capped bracket does not hold the continuation long enough to pay for the stop.
2. **It is worse than a coin flip, not a near-miss.** The decisive C1 inversion control fails
   *backwards* — trading against the model (−0.93 bps) beats trading with it (−1.57 bps); the C2
   shuffled book is more negative still (−2.22 bps), so the real signal only "beats" noise by being
   less wrong. This is not a real edge trimmed to zero by cost; it is the absence of one, with a
   slight negative tilt the model confidently fitted to sample noise.
3. **No horizon/direction rescue.** Both k (2 and 3) lose, both sides lose, and the stressed and
   undeflated EVs point the same way. Nothing here is a directional carve waiting for the right
   filter — the whole battery is coherently null.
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
