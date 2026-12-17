# Higher-Timeframe Key Levels — Reverse-Then-Sweep — Negative Finding (2026-12-17)

**Status:** Accepted null result. The claim that XAUUSD *reverses the first touch of a
higher-timeframe key level and sweeps the liquidity later* is **inverted** in the data: at a 3–5×
HTF level the modal path is **sweep-first** (price pushes through the pool 64–79% of the time) and
the bounce comes **after**. And neither direction is tradeable — both `join-the-sweep` and
`fade-the-reclaim` carry negative expected value net of MGC cost, no better than a day-shifted
placebo or a mirrored-geometry control.
Runner (ordering): [`scripts/htf_level_seq_study.py`](../scripts/htf_level_seq_study.py) ·
Runner (trade): [`scripts/htf_sweep_trade_study.py`](../scripts/htf_sweep_trade_study.py) ·
Frames: [`scripts/make_htf_frames.py`](../scripts/make_htf_frames.py) ·
Tests: [`tests/test_htf_level_seq_study.py`](../tests/test_htf_level_seq_study.py),
[`tests/test_htf_sweep_trade_study.py`](../tests/test_htf_sweep_trade_study.py)

This supersedes the touch-bar framing in
[`counter_color_study.py`](../scripts/counter_color_study.py), whose "sweep" was the touching
1-minute bar's own extreme — a tick, not liquidity. Here the level and its stop cluster live on a
**higher timeframe that is a 3–5× multiple of the execution frame** (M1 → M5, M5 → M15), which is
the honest way to pose the hypothesis.

## Setup — ordering (`scripts/htf_level_seq_study.py`)

| Item        | Value                                                                                                            |
|-------------|------------------------------------------------------------------------------------------------------------------|
| Data        | `XAUUSD_M5_HKT.csv` (132,671 bars, 491 days) exec → `15min` levels (×3); `data/XAUUSD_M1_HKT.csv` (74,005, 55d) exec → `5min` levels (×5) |
| Level kinds | `htf-bar` = previous **completed** HTF candle high/low; `htf-pivot` = most recent **confirmed** HTF swing (`market_structure.swings`, k=3) |
| Causality   | mapped onto exec bars via `index.floor(rule)`; a forming candle's extreme is never used (first candle NaN)       |
| Event       | first exec bar inside each HTF candle to reach the standing HTF level from the correct side (one per candle/side) |
| Reverse     | a counter-move of `≥ 0.5 × ATR(14)` (exec) away from the touch close                                             |
| Sweep       | a push **through the HTF level** by `+ 0.1 × ATR` (the stop cluster), *not* the touch bar's own high/low          |
| Ordering    | first-passage over the next `look` exec bars → `rev->swp` / `swp->rev` / `rev only` / `swp only` / `neither`      |
| Control     | a plain exec-frame fresh 20-bar high/low (repo's standing conditioning benchmark)                                |

## Ordering results

`rev->swp` is the hypothesis (bounce, then run the pool); `swp->rev` is the realised modal path;
`rev-first%` = `rev->swp` + `rev only` = how often the fade is paid before any liquidity run.

**M5 exec → M15 levels (×3), look = 24 bars:**

| path                | n     | rev->swp | swp->rev | rev only | swp only | rev-first% |
|---------------------|-------|----------|----------|----------|----------|------------|
| control R (new high)| 17066 | 25.1     | 49.9     | 11.5     | 13.4     | **36.7**   |
| control S (new low) | 14664 | 26.0     | 49.7     | 13.7     | 10.6     | **39.7**   |
| R  htf-bar          | 21816 | 15.5     | 64.0     | 6.5      | 13.9     | **22.1**   |
| S  htf-bar          | 20938 | 16.1     | 64.0     | 7.6      | 12.4     | **23.6**   |
| R  htf-pivot        | 11362 | 6.3      | 76.3     | 2.9      | 14.5     | **9.2**    |
| S  htf-pivot        | 9579  | 7.4      | 77.1     | 3.5      | 12.0     | **10.9**   |

**M1 exec → M5 levels (×5), look = 25 bars** is the same shape: htf-bar `rev-first%` 21–24%
(`swp->rev` 64–66%), htf-pivot 9–11% (`swp->rev` 77–79%), controls 38–39%.

Reading:

1. **The order is backwards from the hypothesis.** `swp->rev` (take the level first, counter-move
   second) dominates at **64–79%**; the pure `rev->swp` sequence is the minority at **6–16%**.
2. **The HTF level is *more* continuation-biased than a random new extreme.** Level `rev-first%`
   (9–24%) sits **below** the exec new-extreme control (36–40%) — conditioning on "3–5× key level"
   makes a fade-first outcome *less* likely, not more. The confirmed HTF swing (pivot) is the most
   continuation-prone of all (~10%).
3. **The support/resistance tilt is gold's drift, not the level.** Support touches fade a little more
   than resistance, but the control shows the identical tilt (S 39.7 vs R 36.7) — reproducible on a
   random new low.

## Setup — trade (`scripts/htf_sweep_trade_study.py`)

Two strategies on the ordering just measured, both on the repo-standard bracket grammar
(identical to [`level_continuation_study.py`](../scripts/level_continuation_study.py)):

| Item     | Value                                                                                          |
|----------|------------------------------------------------------------------------------------------------|
| JOIN     | enter `open[t+1]` in the **break** direction once a bar pushes through the HTF level by `0.15×ATR`; stop = sweep bar's opposite extreme |
| RECLAIM  | wait for the first bar to **close back inside** the level within 12 bars, enter `open[t+1]` **against** the sweep; stop = the sweep extreme |
| Risk     | R = \|fill − stop\|; kill if R > 3×ATR(14); target = `fill ± k·R`, k ∈ {2 primary, 3 sensitivity}; **stop before target**; same-day flat inside `FLAT_BUFFER_BARS = 6` |
| Cost     | `COST_PER_SIDE` = $0.19/oz both sides (bps, log space); stressed at `COST_STRESS_MULT = 2×`     |
| Controls | P = day-shifted placebo (same bar-of-day next trading day) · F = mirrored-geometry opposite leg · 6-fold purged walk-forward EV sign-consistency (`≥ 0.60`) · Deflated Sharpe (`> 0.5`) at honest in-process `config.TRIALS` |

## Trade results

| exec → level | strategy | kind       | trades | EV (bps) | 2× cost | placebo | mirror | folds | DSR | supported |
|--------------|----------|------------|--------|----------|---------|---------|--------|-------|-----|-----------|
| M5 → M15 (×3)| join     | htf-bar    | 10536  | −1.11    | −2.11   | −1.15   | −1.33  | 1.0   | 0.000 | **False** |
| M5 → M15 (×3)| reclaim  | htf-bar    | 12295  | −0.90    | −1.90   | −1.00   | −1.27  | 1.0   | 0.000 | **False** |
| M5 → M15 (×3)| join     | htf-pivot  | 5769   | −0.74    | −1.76   | −0.94   | −1.47  | 1.0   | 0.000 | **False** |
| M5 → M15 (×3)| reclaim  | htf-pivot  | 2939   | −0.71    | −1.72   | −0.94   | −1.71  | 0.5   | 0.000 | **False** |
| M1 → M5 (×5) | join     | htf-bar    | 4236   | −1.13    | −2.04   | −1.03   | −0.90  | n/a¹  | 0.000 | **False** |
| M1 → M5 (×5) | reclaim  | htf-bar    | 4674   | −0.74    | −1.65   | −0.93   | −1.13  | n/a¹  | 0.000 | **False** |
| M1 → M5 (×5) | join     | htf-pivot  | 2153   | −1.05    | −1.96   | −0.94   | −0.87  | n/a¹  | 0.000 | **False** |
| M1 → M5 (×5) | reclaim  | htf-pivot  | 1073   | −0.57    | −1.48   | −0.77   | −1.17  | n/a¹  | 0.000 | **False** |

¹ M1 window (55 days) < `MIN_TRAIN_DAYS = 90` → purged walk-forward cannot build folds; reported as a
failed gate, not a pass.

**Verdict: `supported = False` for all eight cells.** Failing clauses:

1. **Every EV is negative** (−0.57 to −1.13 bps) — not positive at 1× cost.
2. **Cost stress** — all the more negative at 2× (−1.48 to −2.11 bps); no robustness.
3. **Placebo** — the strategy EV does not beat the day-shifted placebo's by a meaningful margin
   (event − placebo ranges −0.10 to +0.23 bps, i.e. inside cost noise); the level adds nothing.
4. **Deflated Sharpe ≈ 0** across the board — no multiple-comparison defence rescues the null.

## Interpretation

1. **The narrative is real but inverted.** Roughly a third of HTF touches *do* make a counter-move
   before going through the level — but the **break comes first** two-to-three times out of three,
   and a non-level bar sequences the same way. The bounce traders see is the **post-sweep** leg, not
   a pre-sweep fade.
2. **Why the fade-the-first-touch entry dies.** A "bounce off the HTF level, stop just beyond it" is
   stopped by that leading sweep **64–79%** of the time — the `swp->rev` bucket is precisely the stop
   being taken before the reversal pays.
3. **Why the join doesn't rescue it either.** Riding the dominant sweep direction is the *correct*
   read of the ordering, but entry lag (fill at `open[t+1]`, one bar after the break is confirmed)
   plus the $0.38 round-turn absorbs the whole continuation signal: −0.7 to −1.1 bps.
4. **Reclaim consistently beats join by ~0.2–0.4 bps** (e.g. M5 htf-bar −0.90 vs −1.11), confirming a
   small residual mean-reversion *after* the pool is cleared — but not enough to clear cost. This is
   the same ordering the ICT sweep→reclaim→fade study found sub-cost at the M5 level; the HTF
   reframing does not change the sign.
5. **Harness integrity.** Every guard matched the sibling studies: causal HTF levels (completed
   candle / confirmed swing only), sweep measured *through the pool*, `open[t+1]` entry lag,
   stop-before-target worst case, same-day flat, deterministic day-shift placebo, geometry-mirrored
   opposite leg, purged walk-forward, honest in-process `config.TRIALS`. The null is a finding.

## Before retrying (if ever)

- **Drawn HTF levels are still untestable.** `annotations/drawn_levels.csv` currently yields n=2/1
  events; the hand-drawn level set needs many more marked weeks before it can carry a verdict.
- **Condition the sweep, don't re-slice it.** Any residual lives in *which* sweeps (session/killzone
  timing, sweep magnitude in ATR, HTF trend alignment from `regime.py`). Each is a new
  pre-registered, logged trial — not a poked sub-cell of this null.
- **The slow-reversal hint.** The reclaim > join ordering suggests the reversal (when it comes) is
  slow; a longer target multiple or an ATR-scaled wait for the reclaim is a pure grid extension
  logged as new trials, not a trailing/wider stop.

## Reproduce

```bash
# HTF frames from the 2-year M5 root (M15/H1/H4/D1):
.venv/Scripts/python.exe scripts/make_htf_frames.py
# ordering (reverse-then-sweep) at the 3-5x ladder:
.venv/Scripts/python.exe scripts/htf_level_seq_study.py --path XAUUSD_M5_HKT.csv --level-rule 15min --seq-look 24
.venv/Scripts/python.exe scripts/htf_level_seq_study.py --path data/XAUUSD_M1_HKT.csv --level-rule 5min --seq-look 25
# join-sweep / fade-reclaim trade gates:
.venv/Scripts/python.exe scripts/htf_sweep_trade_study.py --path XAUUSD_M5_HKT.csv --level-rule 15min
.venv/Scripts/python.exe scripts/htf_sweep_trade_study.py --path data/XAUUSD_M1_HKT.csv --level-rule 5min
# tests:
.venv/Scripts/python.exe -m pytest tests/test_htf_level_seq_study.py tests/test_htf_sweep_trade_study.py -v
```
