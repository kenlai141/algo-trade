# Coil-Breakout Confluence — Pre-Registered ABSTAIN (2026-12-09)

**Status:** **ABSTAIN — insufficient sample, and this cache cannot supply more.** Every substantive
gate passed and the one that failed is the power floor: the treated book holds 12 trades against a
pre-registered minimum of 40. **This is deliberately not recorded as a null result.** A null says
the effect is absent; an abstain says the experiment could not have told us either way. Collapsing
the two is how a repo accumulates fake negatives.

Runner: [`scripts/box_break_study.py`](../scripts/box_break_study.py) ·
Tests: [`tests/test_box_break_study.py`](../tests/test_box_break_study.py) ·
Box primitives and the chart that draws them: [`scripts/week_levels_plot.py`](../scripts/week_levels_plot.py)

There is no separate spec for this study: the hypothesis, the group definitions, the gates and the
power floor are pre-registered in the runner's module docstring, written before any group EV was
computed. That docstring is the design record.

## The idea, in one line

The only level event in this repo that pays is the first close beyond yesterday's extreme
(+6.38 bps one hour forward, t = 2.85, **+3.41 bps excess** over a control that is also standing at
yesterday's level — `market_structure.prior_day_range`, this cache). The chart showed those breaks
arriving two ways: out of a sideways coil, or in open air. If the coil matters, breaks out of a
*tested* coil edge should beat the plain break.

Two mechanism parts, measured separately: a live box whose edge sits at the level (confluence), and
that edge having actually been visited (testing).

## Setup

| Item       | Value |
|------------|-------|
| Data       | `data_cache/bars.parquet` — 132,671 bars, 491 trading days (2025-01-02 → 2026-11-14, ≈ 1.95 y) |
| Event      | `asia_breakout_fade_study.find_breakouts(session="all")` — first close strictly beyond each prior-day level, per side, per day: 250 up-breaks, 201 down-breaks, 451 total |
| Box        | the chart's own primitives, **imported not reimplemented**: ≥ 36 bars contained inside 0.35 × the trailing 20-day median day range, Kaufman efficiency ≤ 0.15 |
| Box state  | read as of bar **t−1** — the run price was still inside one bar before the break. Fully causal, no look-ahead (see §Causality) |
| Edge test  | separate visits within 0.1 × box width of an edge (`week_levels_plot.edge_tests`) |
| Confluence | facing edge within 0.5 × ATR(300) of the prior-day level (primary) |
| Tested     | ≥ 3 separate visits to that edge (primary) |
| Risk       | universal condition: 1R = 3 × ATR(300) frozen at entry, stop 1R, **stop checked before target**, flat at trading-day end, k = 2 primary / k = 3 sensitivity |
| Cost       | `COST_PER_SIDE` = $0.19/oz, net EV in log-space bps, re-checked at 2× |
| Scoring    | delegated to `asia_break_continuation_study.walk_continuation_trades` — only the trigger varies, as the risk rule requires |

## Primary result (as pre-registered, nothing tuned)

| group | n | EV net | hit | avg R | k=3 | fade | 2× cost |
|---|---|---|---|---|---|---|---|
| `tested_coil` — treated | **12** | **+25.80 bps** | 0.500 | 0.457 | +12.94 | −4.68 | +24.70 |
| `untested_edge` — placebo (box at level, ≤ 2 visits) | 15 | +4.27 | 0.400 | 0.164 | −7.32 | +9.10 | +3.27 |
| `box_covers_level` (box extreme already past the level) | 23 | +6.96 | 0.435 | 0.258 | +4.44 | −4.02 | +5.90 |
| `box_elsewhere` (in a box, edge nowhere near the level) | 20 | +18.84 | 0.500 | 0.465 | +30.27 | −11.05 | +17.86 |
| `no_box` — **the plain break, control** | 380 | +3.13 | 0.368 | 0.069 | +2.27 | −4.93 | +2.14 |

Gates: `beats_plain_break` PASS · `positive_net` PASS · `survives_2x_cost` PASS ·
`placebo_fails` PASS · **`enough_sample` FAIL (12 < 40)**. Welch t on net return, treated vs
control: **1.26**.

## Why widening does not rescue it

A live box existed one bar before just **70 of 451** breaks. That is the ceiling, and every cut
below it is a way of trading mechanism for sample:

| cut | n | EV net |
|---|---|---|
| ceiling: any live box, no level condition | 70 | +13.01 |
| **pre-registered** 0 ≤ gap ≤ 0.5 ATR, tests ≥ 3 | 12 | +25.80 |
| \|gap\| ≤ 0.5, tests ≥ 3 (post-hoc, artifact merged) | 17 | +23.73 |
| \|gap\| ≤ 0.5, **tests ≥ 2** | 34 | **+7.06** |
| \|gap\| ≤ 1.0, tests ≥ 3 | 19 | +22.23 |
| \|gap\| ≤ 1.5, tests ≥ 3 | 22 | +15.22 |
| control: no live box at t−1 | 380 | +3.13 |

The `tests ≥ 2` row is the informative one: relaxing "tested" from three visits to two **doubles the
sample and evaporates the effect** (+23.7 → +7.1 bps, hit rate 0.53 → 0.38, i.e. indistinguishable
from the plain break). Whatever is going on lives specifically in the ≥ 3-visit subset, which is
exactly where the observations are not.

Sample arithmetic, stated plainly: at 12 treated events per 491 trading days, reaching the n = 40
floor at the pre-registered cut needs ≈ 1,637 trading days — about **4.5 further years** of M5
history beyond what the cache holds (the 17-event version, ≈ 2.6 more years). This is not a tuning
problem.

## Fragility of the 17-trade version

The pre-registered split put a box edge *exactly at* the level (gap = 0, because the day's high so
far was itself the prior-day high) in the treated group, and an edge a hair *past* it (gap < 0) in
`box_covers_level`. Those are the same object, so merging them via |gap| is a fix to an artifact
rather than a mechanism change — but it is done **after** seeing the primary, so it is labelled
post-hoc and cannot be quoted as a verdict. On it:

- treated EV +23.73 bps (n = 17) vs control +3.13 bps (n = 380)
- leave-one-out treated EV ranges **+14.76 to +27.60 bps** — one observation moves the estimate ~9 bps
- the single best trade contributes +167.3 bps; drop it and EV is still **+14.76 bps**, above the
  control — so the pattern is not one lucky fill
- one-sided permutation p (treated > control, 20,000 shuffles) = **0.070**

Suggestive, not significant — and with the window and test cut chosen after the primary was seen,
p ≈ 0.07 is roughly what a null looks like when it behaves.

## Causality

`box_at` reads bars `p … t−1` only: the run's extremes, its visit counts and its efficiency are all
history at the moment of the break. `band_ref` is `shift(1)` so a day never measures itself —
without it, the day's own unfinished range would let that day's drift qualify as a box. This is
pinned by tests rather than asserted here:

- `test_band_ref_uses_previous_days_only` — push the current day's high to 130 (its own range goes
  from 2.4 USD to nearly 30) and its own band still reads 3.5
- `test_run_starts_truncation_leaves_the_past_unchanged` — plus a non-vacuity assertion that runs
  really do span bars
- `test_box_at_ignores_the_future_and_uses_the_past` — a future spike changes nothing **and** a past
  bar does; without the second half the first would pass for a function that reads nothing at all
- `test_classify_is_causal_end_to_end` — truncating everything after the break bar cannot relabel it

One deliberate difference from the chart: `week_levels_plot.sideways_spans` reports a span only once
it has *ended*, and a break bar is by definition the bar that ends it, so the chart's object cannot
label a breakout. Hence the bar-by-bar state here, sharing the chart's thresholds and `edge_tests`.

## Relation to what the repo already knows

- The **mechanism** half — does a tested edge behave differently from a first-tested one — has a
  well-powered answer already, from the zone S/R study (`sr_spotcheck.zone_control`, notebook 02 §D):
  second-and-later touches of the same level rejected *harder* than first touches, paired t = 36.5
  (the sign opposite to "a level gets spent"), but the size was 0.75 bps against a 0.94 bps round
  turn. Right direction, no money.
- The **confluence** framing is what this study tested and what this cache cannot resolve.
- Note the sign convention that bit during development: `find_breakouts` stores the **fade** side, so
  an up-break carries `side = −1` and `walk_continuation_trades(direction="join")` flips it to a
  long. `test_classify_labels_events_not_trades_and_adds_nothing` and
  `test_scored_bracket_uses_the_universal_risk_unit` pin both halves.

## Reproduce

```bash
.venv/bin/python scripts/box_break_study.py                    # primary + gates + ceiling + fragility
.venv/bin/python scripts/box_break_study.py --window-atr 1.0   # re-cut the confluence window
.venv/bin/python scripts/box_break_study.py --test-min 2       # re-cut "tested"
.venv/bin/python -m pytest tests/test_box_break_study.py -q    # 13 tests
```

## What would settle it

More history, or drop the level condition and score box departures directly (thousands of events) —
but that population is the zone study's, and its answer is already on file at 0.75 bps. So the
honest recommendation is **not to spend more design effort here**: the coil question is either
underpowered by construction or already answered below cost.
