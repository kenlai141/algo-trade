# Entry-Time Regression — Pre-Registered Null (2026-12-08)

**Status:** **NULL as pre-registered.** A supervised regression on the *best low-vol entry time* of a
day carries no robust, learnable timing signal across the five setups. **Two setups abstain** (H10,
ema250 produce < 20 events on continuous real data — a §5 testability outcome, reported as-is, not a
bug), **two are clean nulls** (gbt, H12), and **one (H11) nominally clears the gates but is fragile on
five independent axes** (§Interpretation) and must be read as a follow-up hypothesis, not an edge.

**Update (2026-12-08, second machine):** even that fragility overstates H11. Re-executing the whole
notebook on the `requirements.txt`-pinned macOS env returns **`supported = False` for H11** (predicted
7.45 bps, fold-sign 0.333) while every deterministic number in the run is unchanged. The published
`True` is environment-specific — see §Reproducibility across machines. Treat all three scored setups
as nulls.

This is a **reward-only (NO stop)** experiment: every number bounds *upside* and **none of it is a
tradeable P&L** (spec §7c). Design: [entry-timing-regression-design.md](superpowers/specs/2026-12-08-entry-timing-regression-design.md) ·
Plan: [2026-12-08-entry-timing-regression.md](superpowers/plans/2026-12-08-entry-timing-regression.md) ·
Runner: [`scripts/entry_timing_regression.py`](../scripts/entry_timing_regression.py) ·
Tests: [`tests/test_entry_timing_regression.py`](../tests/test_entry_timing_regression.py) ·
Notebook: [`notebooks/10_entry_timing_regression.ipynb`](../notebooks/10_entry_timing_regression.ipynb)

The target definition (`argmax_e [ reward-only MFE_R(e) − λ·volpct(e) ]`, 1R = 3×ATR(300), day-end
capped), the leak-safe feature matrix, the purged walk-forward (Ridge + HistGradientBoosting averaged),
and the five pre-registered `supported` gates live in spec §1–§5 and are implemented verbatim in the
runner — **not restated here**. All figures below are read from the executed notebook's own DataFrames
(rebuilt cache 2026-12-08: 132,671 bars, 491 trading days; cost $0.19/oz per side, $0.38/oz round-turn).

## Setup

| Item        | Value                                                                                                                           |
|-------------|---------------------------------------------------------------------------------------------------------------------------------|
| Data        | `data_cache/bars.parquet` — 132,671 bars, 491 trading days, XAUUSD M5 (naive HKT)                                               |
| Target      | `best_offset` = `argmax_e [MFE_R(e) − λ·volpct(e)]`, day-end capped, **no stop** (spec §2)                                      |
| λ           | **primary `0.5`**; grid {0, 0.5, 1.0} (λ=0 ablation is the always-on control, spec §5)                                          |
| Vol measure | `volpct` = trailing percentile rank of ATR(14) over 300 bars, strictly trailing (leak-safe)                                     |
| Adapters    | **mature:** gbt (any-session level break), H11 (Asia break continuation), ema250 (EMA250 dual-mode run-heads)                   |
|             | **new-rule (§7d, reported apart):** H10 (ER₂₈₈ crosses ER_HI at low vol), H12 (Asia→NY see-saw fade)                            |
| Features    | registry columns read **at the setup bar only** + entry context (`volpct`, hour, bars_from_open, side, strength) — no lookahead |
| Model       | Ridge + HistGradientBoosting, one fit per fold, averaged OOS; each head is a trial (spec §3, §7e)                               |
| Validation  | 6-fold event-day-disjoint purged walk-forward; EV sign-consistency ≥ 0.60 + Deflated Sharpe > 0.5 at honest `config.TRIALS`     |
| Exit        | reward-only: first touch of k·R (k = 2 primary) else day-end close, net of cost, in bps                                         |

## Headline verdict (all five, λ = 0.5, reward-only — NOT P&L)

| Setup   | Maturity | `supported` | predicted EV (bps) | fixed | random | fold-sign | DSR   | n_trials | events |
|---------|----------|-------------|--------------------|-------|--------|-----------|-------|----------|--------|
| **H11** | mature   | **True** ⚠  | **12.47**          | 10.49 | 6.50   | 0.833     | 0.928 | 4        | 237    |
| gbt     | mature   | False       | 4.23               | 2.65  | −0.94  | 0.5       | 0.354 | 10       | 451    |
| H12     | new-rule | False       | −2.93              | −2.84 | −1.20  | 0.5       | 0.008 | 7        | 482    |
| ema250  | mature   | — abstain   | —                  | —     | —      | —         | —     | —        | **0**  |
| H10     | new-rule | — abstain   | —                  | —     | —      | —         | —     | —        | **0**  |

⚠ H11 clears all five gates but is **fragile** — see Interpretation, and note it does **not** clear them
on a second machine (§Reproducibility across machines). `n_trials` is the accumulated
`config.TRIALS` when each study was scored (DSR-deflated) in the `--all` run order (H10 +1 → H11 +3 →
H12 +3 → gbt +3 → ema250 +1 = 11 total); the two abstained studies fit no models, so they carry no DSR
(`—`) and add only their label arm to the counter.

## Reproducibility across machines (added 2026-12-08)

Re-executing [`notebooks/10_entry_timing_regression.ipynb`](../notebooks/10_entry_timing_regression.ipynb)
start to finish on a second machine moved **only the fitted arm**, and that was enough to flip H11:

|                                               | publishing run (Windows) | pinned env (macOS)          |
|-----------------------------------------------|--------------------------|-----------------------------|
| H11 `supported`                               | **True**                 | **False**                   |
| H11 predicted EV / fold-sign                  | 12.47 bps / 0.833        | 7.45 bps / 0.333            |
| gbt predicted EV / fold-sign                  | 4.23 bps / 0.5           | 2.42 bps / 0.333            |
| H12 predicted EV                              | −2.93 bps                | −2.61 bps                   |
| fixed / oracle rows, event counts, `n_scored` | —                        | **identical to 3 decimals** |

What stayed invariant: 132,671 bars / 491 days, the event sets (451 / 237 / 483 / 1 / 0), fold
membership, `n_scored` (351 / 146 / 392), and the `fixed_naive` and `oracle` rows — H11's offset-1
`reach_2R` 0.599 and `mean_MFE_R` 3.117 match exactly. What moved: the Ridge + HistGradientBoosting
predictions (H11 out-of-sample MAE 51.96 → 53.06, Spearman −0.056 → −0.071). Two passes in one process
agree to the last digit, and agree again with `OMP_NUM_THREADS=1`, so this is **not** thread
nondeterminism. It is last-bit float drift in the model arm — different BLAS builds behind the two
caches (this machine's numpy links Apple Accelerate) — landing on a gate H11 clears by ~2 bps with an
out-of-sample correlation of −0.06.

**Consequence:** do not quote H11's `supported = True` as the repo's first learned edge. A verdict whose
margin is smaller than the arithmetic of the machine is not a result. The gbt and H12 nulls hold on both
machines; the abstentions are rule-level and machine-independent.

## Per-study comparators (the four rows are the whole result)

`ev_net_bps` = reward-only exit EV (first touch of 2R else day-end close, net of cost). A learned edge
requires **predicted clearly above BOTH fixed and random**, at a **lower `mean_entry_volpct`**.
The `predicted` row is walked on the **same event population** as fixed/oracle/random: events that
carry no out-of-sample forecast (the walk-forward burn-in days) are entered at the fixed offset 1, so
the row is a *conservative* model-plus-fixed blend (n = `n_events`, e.g. H11 237 vs `n_scored` 146) —
never an inflated subset. This pulls predicted toward fixed, making the gate harder, not easier.

### H11 — Asia break continuation (mature) — the lone gate-clear (on the publishing machine only)

label: n_events 237, mean/median best_offset 56.23/51, **corr(offset, volpct) 0.26**, mean oracle MFE 4.375 R ·
model: n_scored 146, MAE 51.96, **Spearman −0.056**, 6 folds, 0 model fails

| comparator  | n   | mean_MFE_R | reach_2R | reach_3R | ev_net_bps | mean_entry_volpct |
|-------------|-----|------------|----------|----------|------------|-------------------|
| predicted   | 237 | 2.824      | 0.586    | 0.392    | **12.47**  | 0.558             |
| fixed_naive | 237 | 3.117      | 0.599    | 0.430    | 10.49      | 0.627             |
| oracle      | 237 | 4.375      | 0.882    | 0.692    | 54.82      | 0.603             |
| random      | 232 | 1.841      | 0.353    | 0.207    | 6.50       | 0.561             |

### gbt — prior-level break, any session (mature) — null

label: n_events 451, mean/median best_offset 46.76/23, corr −0.09, mean oracle MFE 3.925 R ·
model: n_scored 351, MAE 71.77, Spearman 0.155, 6 folds, 0 model fails

| comparator  | n   | mean_MFE_R | reach_2R | reach_3R | ev_net_bps | mean_entry_volpct |
|-------------|-----|------------|----------|----------|------------|-------------------|
| predicted   | 435 | 2.428      | 0.457    | 0.313    | 4.23       | 0.601             |
| fixed_naive | 450 | 2.830      | 0.529    | 0.367    | 2.65       | 0.669             |
| oracle      | 451 | 3.925      | 0.780    | 0.565    | 47.42      | 0.663             |
| random      | 429 | 1.492      | 0.238    | 0.145    | −0.94      | 0.588             |

gbt's DSR (0.354) fails the 0.5 gate; its fold sign is a coin flip (0.5). A clean null.

### H12 — Asia→NY see-saw fade (new-rule §7d) — null

label: n_events 482, mean/median best_offset 18.17/11.5, corr −0.109, mean oracle MFE 2.892 R ·
model: n_scored 392, MAE 18.48, Spearman 0.052, 6 folds, 0 model fails

| comparator  | n   | mean_MFE_R | reach_2R | reach_3R | ev_net_bps | mean_entry_volpct |
|-------------|-----|------------|----------|----------|------------|-------------------|
| predicted   | 479 | 1.660      | 0.288    | 0.136    | −2.93      | 0.82              |
| fixed_naive | 482 | 2.042      | 0.378    | 0.207    | −2.84      | 0.735             |
| oracle      | 482 | 2.892      | 0.670    | 0.346    | 42.27      | 0.76              |
| random      | 450 | 0.994      | 0.142    | 0.071    | −1.20      | 0.592             |

All three no-ceiling arms are **negative** EV (the fade itself loses upside to cost); predicted does not
beat fixed or random and even enters at HIGHER volpct (0.82 > 0.592). DSR 0.008. A clean, unambiguous null.

### H10 & ema250 — abstained (0 events) — §5 testability, reported as-is

Both adapters produce **0 events** on continuous real data, so `run()` returns
`{"supported": False, "reason": "insufficient events (<20)"}`. This is structural, not a labelling bug:

- **H10** requires `efficiency_ratio_288` to *cross up through* ER_HI = 0.5 **while** `volpct < 0.40`.
  On this sample the two conditions essentially never coincide (a fresh trend-onset crossing while
  volatility is still in the bottom 40th percentile). `ER_HI = 0.5` was the fixed pre-registered
  choice (spec §4 names a trailing quantile only as an illustrative example); the thresholds were
  **not tuned** to manufacture ≥ 20 events.
- **ema250** keys off the *run-head* of `dual_mode_position` (the first bar the position turns non-zero).
  On a continuous series that position rarely returns to exactly 0 between signals, so run-heads are
  near-absent (raw count ≈ 1). Reported as-is per Task 10 / spec §5.

## Entry-time bins, and why a touch rate is not a win rate (notebook §H)

Notebook §H re-cuts the **deterministic** part of this study — the same engine, no feature matrix, no
model, no fold split, no seed, so it reproduces on either machine — on a stricter yardstick: an entry
slot scores only if the path **touches +2R before the trading day closes**, and the day-end close's
return of a miss is thrown away instead of being averaged into EV. All legal entry bars of every event:
gbt 451 events → 79,716 slots, H11 237 → 47,876, H12 483 → 43,386. The offset-1 slice of the sweep
reproduces each study's `fixed_naive` row exactly (0.529 / 0.599 / 0.378 `reach_2R`), which is the gate
proving the section measures the same thing as §B–§F.

| setup | pooled +2R touch | best entry hour (HKT) | same cut, restricted to ≥ 150 bars of day left      |
|-------|------------------|-----------------------|-----------------------------------------------------|
| gbt   | 31.9%            | 55.4% (08:00)         | **flat** 48.9–55.4%; only 16:00 exits ±2.4σ (−3.0σ) |
| H11   | 34.7%            | 65.1% (10:00)         | monotone decline 65.1% → 51.1% (+5.3σ → −4.2σ)      |
| H12   | 14.3%            | 39.3% (20:00)         | — (no slot has that much runway)                    |

Two things to read carefully. First, the raw hour profile is mostly a countdown: 1R = 3×ATR(300) is a
large move and the trading day ends 05:55 HKT, so a 03:00 entry has ~17 bars of life and an 08:00 entry
~240 — holding the runway equal removes most of the "profile". What is left for **gbt is flat**: there
is no entry hour to learn, the same null the ML arm found but reached without a model. For **H11** the
equal-runway profile is a clean decline with the hour (early Asia breaks continue better), which is
*breadth of the window*, not a clock edge an offset chooser can bank. **H12** either reaches 2R within
about an hour of the NY-open fade (39.3%) or never (15.8% by 23:00, 1.7% by 04:00).

Second, and the point anyone reading a 55% hit rate should not miss: a **+2R touch is not a win rate**.
Same events, same entries, one barrier added (−1R stop, ties resolved against the trade — a simplified
first-passage walk, not [`alpharesearch/order_backtest.py`](../alpharesearch/order_backtest.py)):

| setup | +2R touch, no stop | win rate **with** the stop | stopped out | EV                | touches that pass through the stop first |
|-------|--------------------|----------------------------|-------------|-------------------|------------------------------------------|
| gbt   | 52.9%              | **35.8%**                  | 58.7%       | +0.11R (+4.0 bps) | 77 of 238 (32.4%)                        |
| H11   | 59.9%              | **40.1%**                  | 58.2%       | +0.19R (+6.5 bps) | 47 of 142 (33.1%)                        |
| H12   | 37.8%              | **27.8%**                  | 64.5%       | −0.09R (−4.2 bps) | 48 of 182 (26.4%)                        |

About a third of the touches reach +2R only *through* the stop, so the reward-only envelope in §B–§F is
inflated by paths with no right to survive: H11's 10.5 bps reward-only becomes ~6.5 bps bracketed. With
`EV_R = p(2−c) − (1−p)(1+c) = 3p − 1 − c`, break-even is `(1+c)/3` ≈ **34.6%**, not 50% — H11 clears it
by ~5 points, gbt by ~1, H12 does not clear it. These bracketed levels are consistent with the stop-aware
studies (notebooks 03–09), which stay the authoritative P&L statements; nothing here changes them, and
this experiment's subject remains *timing*, not whether a setup pays.

## λ = 0 ablation (the always-on control, spec §5) — H11

`.venv/Scripts/python.exe scripts/entry_timing_regression.py --study h11 --lam 0.0` (standalone run, so
`n_trials = 3`): predicted 12.13 bps > fixed 10.49 > random 6.50, fold-sign 0.667, **DSR 0.9378**,
`supported = True`. Dropping the vol penalty barely moves H11 — the (thin) EV edge is **not** coming from
the low-vol term. This is exactly the fragility the §7a caveat predicts. (These are the publishing-run
figures; the λ=0 ablation has not been re-fitted on the macOS env, and the §Reproducibility finding says
expect the same fitted-arm sensitivity there.)

## Interpretation — why the null holds even though H11 "passed"

H11 is the repo's first `supported = True` from a *learned* model on the machine that produced it, but
five independent signals say treat it as a hypothesis for a follow-up bracketed test, not an edge:

1. **The model did not learn timing (§7a, decisive).** Out-of-sample Spearman is **−0.056** and predicted
   `reach_2R` (0.586) is actually *below* fixed (0.599) — a stream whose offset predictions are essentially
   uncorrelated with the label. The +2 bps EV gap over fixed is therefore **not** explained by better
   timing; it is what the argmax-of-a-near-random-walk-day label (§7a) produces when a non-informative
   forecast happens to land marginally favourably. `corr(offset, volpct) = 0.26` shows the low-vol label
   has weak predictable structure by construction.
2. **Reward-only ≠ tradeable (§7c).** These are upside envelopes with no stop. Even the oracle row (54.82
   bps) is an unattainable ceiling, not a P&L. No statement here is actionable until a bracketed
   (stop-aware) backtest — the role notebooks 03–09 already fill — confirms it.
3. **The vol gate is razor-thin.** Gate 5 (predicted enters *lower* vol than random) passes by **0.003**
   (0.558 vs 0.561) — indistinguishable from noise, so "enter into compression" is not actually evidenced.
4. **DSR is deflation-accounting sensitive (§7e).** H11's DSR (0.928) deflates at `n_trials = 4` (its count
   in `--all` order); the standalone λ=0 run gives 0.938 at `n_trials = 3`. Across the full battery
   (5 studies × 3 λ × 2 models) a stricter pre-registered deflator erodes this. It is not robust to the
   trial-accounting choice.
5. **It is not portable (decisive, added last).** The identical notebook re-executed on the pinned macOS
   env returns `supported = False` — fold-sign 0.333, predicted 7.45 bps — with every deterministic row
   unchanged (§Reproducibility across machines). The margin H11 clears by is smaller than the float
   drift between BLAS builds, so the pass cannot be treated as a finding.

**Bottom line: consistent with every prior learned study in this repo (GBT prior-level, PPO RL) going
null.** The hand-specified Asia continuation remains the one supported *bracketed* edge; this experiment
adds no learned entry-timing edge on top of it. H10/ema250 further show their discrete rules are not
testable as event producers on continuous data (a §7d definitional risk surfaced, not hidden).

## Before retrying (if ever)

- **Bracket it or drop it.** Re-test H11's timing as an *entry offset inside the stop-aware continuation
  backtest* (native 1R, real exits). Reward-only support is not a go. Notebook §H.2 is the cheap first
  pass at this and already shrinks the envelope (H11 10.5 → ~6.5 bps once a −1R stop is added), so the
  burden is now on the order-level test to show the timing survives, not on the envelope to promise it.
- **Fix the H10/ema250 event definitions** before scoring them — either a rule that actually fires on
  continuous data or a documented carve-out. Do not tune thresholds to manufacture ≥ 20 events (§5).
- **Purge/embargo the WF folds** (`purge`/`embargo` default 0 here) if any slow feature could straddle a
  day boundary; the disjointness is on event *days*, not bars.

## Reproduce

```powershell
.venv/Scripts/python.exe scripts/entry_timing_regression.py --all          # five reports, primary λ
.venv/Scripts/python.exe scripts/entry_timing_regression.py --study h11 --lam 0.0   # λ=0 ablation control
.venv/Scripts/python.exe -m pytest tests/test_entry_timing_regression.py -v         # 24 tests
# regenerate + execute the notebook:
.venv/Scripts/python.exe scripts/build_entry_timing_notebook.py --execute
```

On macOS/Linux the same commands are `.venv/bin/python ...` (the notebook assembler resolves `ROOT` one
level up, so run it from the repo root). Full execution takes ~8 minutes on this cache; only sections
B–G (the fitted arm) can differ from the numbers published above — see §Reproducibility across machines —
and section §H is deterministic and reproduces exactly.
