# Entry-Time Regression — Design Spec (H10, H11, H12, gbt, ema250)

**Date:** 2026-12-08 · **Instrument:** XAUUSD M5 (naive HKT) · **Branch:** feat/rl-risk-shaping
**Harness script:** `scripts/entry_timing_regression.py` (planned) · **Tests:** `tests/test_entry_timing_regression.py` (planned)
**Covers five setups:** H10 (efficiency-ratio regime), H11 (prior-day-range break), H12 (session see-saw), gbt (prior-level break), ema250 displacement (dual-mode position).

## 0. Framing and prior art

Hypothesis: **for a given intraday setup, the *timing* of the entry is itself predictable, and the
best entry moment tends to be one where local volatility is relatively small** (enter into
compression, ahead of expansion). We test this as a **supervised regression** where the target is
the *best entry time* of the day for that setup, learned from features available at setup time only.

This is deliberately a **new experiment type**, not another hand-specified bracket variant. It
sits alongside — and does **not** replace — each study's existing verdict: the reward axis is
**reward-only (no stop)**, so every number here bounds *upside* and none of it is a tradeable P&L.
Two facts from prior art must be said out loud up front:

- **Every learned study in this repo went null** — GBT prior-level, PPO RL — while the one supported
  result (Asia continuation, an event study) is hand-specified. A learned entry-timing model is
  therefore a *long shot*; a null is the honest expected outcome and a valid publishable result.
- **`argmax` over a near-random-walk day is largely "where the day's extreme happened"** — a label
  with weak predictable signal by construction. The experiment's value is (i) the ceiling diagnostic
  (how much upside a perfectly-timed low-vol entry *could* capture) and (ii) whether *any* of that
  ceiling is reachable by a leak-free rule. We pre-register the null, not a win.

## 1. Design decisions locked in brainstorming

| Knob                | Value                                                                                                          | Why / consequence |
|---------------------|----------------------------------------------------------------------------------------------------------------|-------------------|
| Target definition   | **uniform `1R = 3 × ATR(300)`** overlay on all five setups                                                     | Makes the five directly comparable and consistent with the repo bracket; single source of risk scale. |
| Reward basis        | **reward-only, no stop** (max favorable excursion to day-end)                                                  | Isolates attainable upside; explicitly not a strategy (§7c). |
| What is learned     | the **entry time** (bars after the setup) as a **continuous regression label**                                 | User decision: entry timing is the ML target, not the direction (direction stays from each setup's rule). |
| Label objective     | `best_entry = argmax_e [ MFE_R(e) − λ · volpct(e) ]`                                                           | Bakes "low volatility at entry" into the target via a penalty, so the ceiling is a *low-vol* ceiling. |
| Volatility measure  | `volpct` = trailing percentile rank of `ATR(14)` over `VOLPCT_WINDOW = 300` bars, **trailing-only**            | Observable at the bar (leak-safe); "relatively small" = low percentile. |
| λ (vol penalty)     | pre-registered grid **`{0.0, 0.5, 1.0}` R-units, primary `0.5`**                                               | λ=0 ablation isolates the pure-upside argmax; other arms are logged sensitivity, not a search. |
| Entry window        | setup bar **+1 → trading-day close − `FLAT_BUFFER_BARS` (6)**                                                  | Respects the same-day-flat mandate; no entry in the flat buffer. |
| Risk unit source    | entry-bar `3 × ATR(300)[e]`                                                                                     | Sized at the (variable) entry; a documented §7(f) deviation from fib's day-frozen ATR. |
| Reward multiples    | reported at **`k ∈ {2, 3}`** (target-reach), same axis as the bracket studies                                  | Connects this experiment back to the `2R/3R` language of gbt/fib/continuation. |
| Model class         | **Ridge** and **HistGradientBoosting** (scikit-learn), one fit per walk-forward fold                           | Start simple; no new heavy deps; both counted as trials. |
| Validation          | event-day-disjoint expanding walk-forward (`_event_folds`), `N_FOLDS = 6`, `MIN_TRAIN_DAYS`, purge/embargo measured in **days** (default 0) | Purpose-built splitter: `evaluation.purged_walk_forward`'s ≥1000-train / ≥200-test **BAR** floor never fires on sparse per-event rows, so we split on the event `trading_day` directly (day-disjointness is the leak guard here — labels never cross a day, features are causal). |
| Cost                | `config.COST_PER_SIDE` per side, net bps; stress `config.COST_STRESS_MULT = 2×`                                | Universal, unchanged. |
| DSR gate            | `evaluation.deflated_sharpe` of per-trade net return stream at honest accumulated `config.TRIALS`              | Universal. |

## 2. Entry-time label construction (the target)

For each event row `(day, setup_i, side)` produced by a setup adapter (§4):

1. Candidate entry bars `e = setup_i + 1 … day_end − FLAT_BUFFER_BARS`. If empty, **drop the event**
   (no window, no label).
2. For each `e`: `fill = open[e]`; `risk = 3 × ATR300[e]`; the **reward-only MFE in R units**
   ```
   MFE_R(e) = max( 0,  max_{j = e … day_end}  ( side>0 ? high[j]-fill : fill-low[j] ) / risk )
   ```
   (no stop is ever applied — this is pure upside excursion to the day close).
3. Objective `J(e) = MFE_R(e) − λ · volpct[e]`.
4. `best_entry = argmax_e J(e)`; **tie-break earliest bar** (a later bar reaching the same high
   loses to the earliest — the offset is what we regress; mitigates the degenerate flat/monotone
   case, §7b).
5. Label `best_offset = best_entry − setup_i` (continuous integer ≥ 0, reported as a float).
   Also retain `oracle_mfe_r = MFE_R(best_entry)` and `oracle_volpct = volpct[best_entry]` for the
   ceiling comparator and the label diagnostics.

`volpct` and `ATR300` are computed **once on the continuous series** (`MS.atr(bars, 300)`,
`MS.atr(bars, 14)` → rolling percentile of the last 300 values), then indexed — never recomputed
per day, so warm-up is global and the percentile is strictly trailing.

## 3. Features, model, validation

- **Feature matrix `X`** (one row per event) uses **only bars `≤ setup_i`**:
  - the existing stationary features from `alpharesearch.features.build_features(bars)` read at row
    `setup_i` (`dist_ema_250_atr`, `ema250_slope`, `efficiency_ratio_288`, session/range features, …);
  - plus entry-context: `volpct[setup_i]`, `hour`, session one-hot, `bars_from_open`, `side`, and a
    scalar setup strength (breakout distance / |dist| / pocket depth, per adapter).
  - **Leak guarantee:** `X` must be bit-identical when any bar after `setup_i` is mutated (§5 test 1).
- **Target `y`** = `best_offset` (§2). Ex-post by construction; that is fine — the label uses future
  data, the *features* do not.
- **Model + folds:** split by `trading_day` with the event-day walk-forward (`_event_folds`,
  `config.N_FOLDS` folds, `config.MIN_TRAIN_DAYS` seed window, optional `purge`/`embargo` in days).
  This replaces `evaluation.purged_walk_forward` for this study because that helper's BAR-count floor
  never fires on sparse event rows; disjointness is enforced on event **days**, which is the atomic
  unit here (labels never cross a day, features are causal). Fit Ridge and
  HistGradientBoosting on the train days, predict on the held-out test days. No test-day event appears in
  training.
- **Accuracy metrics:** MAE and Spearman correlation of predicted vs oracle `best_offset`, per fold
  and pooled. Reported for every (study × λ × model) — each increments `config.TRIALS`.

## 4. Setup adapters (one event producer per study)

Each adapter returns `DataFrame[day, setup_i, side, strength]`; the harness is otherwise identical.

| Setup | Source of the discrete event | Direction | Maturity |
|-------|------------------------------|-----------|----------|
| **gbt** | `scripts/gbt_signal_study.py` decision events (`decision_i, side`) | from the break policy | mature |
| **H11** | break events from `scripts/asia_breakout_fade_study.py` `find_breakout` (`day, brk_i, side`) | continuation sign | mature |
| **ema250** | bar where `ema250_regime_study.dual_mode_position(dist, slope, K=2.0)` first turns non-zero (collapse consecutive non-zero runs to their first bar) | position sign | mature |
| **H10** | bar where `features.efficiency_ratio_288` **crosses up through** `ER_HI` (pre-registered, e.g. the trailing 0.70 quantile) **and** `volpct < 0.40`; one event per crossing run | `sign(c − c.shift(12))` (short-horizon trend) | **NEW rule — §7(d)** |
| **H12** | first NY bar of a day flagged by `market_structure.session_seesaw` reversal; side = the seesaw continuation direction | from the seesaw rule | **NEW rule — §7(d)** |

**Adapter dedup (shared, non-negotiable):** collapse overlapping events to the first bar in each run
(`best_offset` would be undefined under overlap); enforce **one event per side per day** for the
discrete-break setups; drop events with an empty entry window; NaN `ATR300`/`volpct` at `setup_i`
→ drop. H10/H12 invent a discrete setup where none exists today — this is the largest definitional
risk in the whole study and is called out, not hidden.

## 5. Report outputs (DataFrames, not prints) and validation battery

Per study, `run(study, lam) -> dict` returns:

- **label diagnostics** — distribution of `best_offset`, corr(`best_offset`, `volpct_at_best`)
  (does the ideal entry really land on low-vol bars?), and the offset-vs-day-shape degeneracy check;
- **model metrics** — MAE, Spearman corr, per fold (Ridge + HGB);
- **comparator table** — for each of {**predicted**, **fixed-naive** (`setup_i+1`), **oracle**
  (`best_entry`), **random** (seeded placebo)}: `n`, `mean_MFE_R`, `reach_2R`, `reach_3R`,
  `ev_net_bps` (reward-only exit = first touch of `k·R`, else day-end close, net of cost), `mean_entry_volpct`;
- **verdict** — derived, never typed.

**Pre-registered gates for `supported = True` (all of 1–5 must hold):**
1. predicted-timing OOS `ev_net_bps` > fixed-naive **and** > random;
2. predicted OOS `ev_net_bps` > 0 at 1× and 2× cost;
3. **`Deflated Sharpe > 0.5`** of the predicted per-trade net stream at honest `config.TRIALS`;
4. purged walk-forward **fold EV sign consistency ≥ 0.60**;
5. predicted `mean_entry_volpct` < random (the model actually learned low-vol timing).

**Invariants (must always hold, else the run is invalid — not scored gates):**
- **no-lookahead:** features `≤ setup_i`; mutating all bars after `setup_i` leaves `X` unchanged;
- **purge/embargo hold:** no test trading-day overlaps train;
- **controls reported:** the **λ=0 ablation** and a **random-entry placebo** always appear as controls.

A clean null (model ≈ fixed ≈ random, or DSR ≤ 0.5) is an acceptable, publishable outcome.

## 6. Code placement & interfaces

- **`scripts/entry_timing_regression.py`** (new, single owner of the harness):
  - `add_entry_volpct(bars) -> bars` — adds `atr300`, `atr14`, `volpct` (trailing percentile, §2).
  - `ADAPTERS: dict[str, Callable[[bars], DataFrame[day,setup_i,side,strength]]]` — registry; each
    imports its producer from the owning study module (cross-file reuse, no re-implementation).
  - `label_best_entry(bars, events, *, lam) -> events + [best_offset, oracle_mfe_r, oracle_volpct]` (§2).
  - `build_matrix(bars, feats, events) -> (X, y, trading_day)` (§3).
  - `walk_forward_models(X, y, trading_day) -> predictions + fold metrics` (§3).
  - `comparators(bars, events, preds, *, k_grid=(2.0, 3.0), cost_mult=1.0) -> DataFrame` (§5).
  - `run(study, lam=0.5, cost_mult=1.0) -> dict` and `_report(res)`.
- **`tests/test_entry_timing_regression.py`** (new) — `volpct` trailing-only & in [0,1]; `label_best_entry`
  argmax/tie-break/day-end-cap correctness on a synthetic bar; empty-window drop; overlapping-run
  collapse; features unchanged under post-`setup_i` mutation; purge/embargo disjointness; `run()`
  increments `config.TRIALS`; a synthetic day with a known low-vol spike recovers the right
  `best_entry` and predicted ≈ oracle.
- **`notebooks/10_entry_timing_regression.ipynb`** via `scripts/nb_build_entry_timing.py` +
  `scripts/build_entry_timing_notebook.py` (later step, after the runner passes).
- **`docs/entry-timing-regression-results.md`** — results doc (later step).
- **No cache rebuild** — `ATR`, `volpct`, and the EMA250/efficiency features are derived inline from
  `bars` / `features.build_features`.

## 7. Known caveats (surfaced, not hidden)

- **(a) The label may be near-unpredictable.** `argmax` of a day's excursion is dominated by where
  the day's extreme formed; for near-MW gold, out-of-sample MAE ≈ the trivial (predict-the-mean)
  forecast is the likeliest result. The ceiling diagnostic still stands even if timing is unlearnable.
- **(b) Degenerate argmax.** When `MFE_R` is monotone over the window (a clean run to the target),
  `argmax` pins to the last bar; the earliest-bar tie-break + the offset distribution check expose
  this rather than hide it.
- **(c) Reward-only ≠ tradeable.** No stop is applied anywhere, so comparators are upside envelopes,
  not P&L. They must never be quoted as an edge; the bracket studies hold that role.
- **(d) H10/H12 adapters invent a discrete setup** where today there is a feature / a descriptive
  statistic. If the crossing rule is arbitrary, those two results are uninterpretable — the thresholds
  are pre-registered (single quantile + one-run-per-day) and reported separately from the three mature
  setups, never pooled with them.
- **(e) Trial inflation.** 5 studies × 3 λ × 2 models → `config.TRIALS` grows fast; DSR must count
  every arm, and no study/model/λ may be cherry-picked after the fact as "the" result.
- **(f) Risk-unit deviation.** `1R` uses the **entry-bar** `ATR(300)[e]`, not fib's day-frozen ref,
  so absolute `R` values are **not** directly comparable to the fib/continuation tables (documented).

## 8. Out of scope (YAGNI)

No RL/policy-gradient (that is `alpharesearch/rl`); no combined multi-setup book; no position sizing
or vol targeting; no stop-loss in this experiment (reward-only by definition); no λ / ER threshold /
`VOLPCT_WINDOW` values beyond the pre-registered grids; no hold past day-end; no feature engineering
beyond the existing set + the listed context columns; no live/paper execution.

## 9. Reproduce (target)

```powershell
.venv/Scripts/python.exe scripts/entry_timing_regression.py --study gbt --lam 0.5
# all five, primary lambda:
.venv/Scripts/python.exe scripts/entry_timing_regression.py --all
# tests:
.venv/Scripts/python.exe -m pytest tests/test_entry_timing_regression.py -v
```

## 10. Decisions resolved in brainstorming

1. Target = **uniform `3 × ATR(300)` overlay** on all five (not native per-study units).
2. Reward = **reward-only, no stop** (upside ceiling, day-end cap).
3. ML role = **entry time is the regression target** (direction stays from each setup's rule).
4. Label = **penalty form `argmax [MFE_R − λ·volpct]`**, λ grid {0, 0.5, 1.0} primary 0.5.
5. Scope = **one shared harness** parameterized per setup (adapters), not five bespoke studies.
6. Verdict stays gated by the universal DSR > 0.5 + fold-consistency ≥ 0.60; H10/H12 flagged as
   new-setup-definition adapters, reported apart from the three mature ones.
