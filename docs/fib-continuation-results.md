# Fibonacci Intraday-Asia Retracement Continuation — Negative Finding (2026-12-07)

**Status:** Accepted null result. A Fibonacci "golden pocket" (50–61.8%) retracement continuation of
a confirmed intraday Asia impulse — trend-gated on prior-day ADX/EMA250 and resolved under the
universal 3×ATR(300) bracket — carries **no robust positive expected value** on XAUUSD M5 net of MGC
cost. The primary cell's EV (+0.85 bps) is inside the cost wedge (it goes **negative** at 2×), is not
stable across the pre-registered ADX grid, and the C1 mode-inversion book actually *out-earns* the
real book — so the pocket timing adds nothing beyond a plain trend-gated Asia long, and even that is
~zero.
Design: [fib-continuation-design.md](superpowers/specs/2026-12-07-fib-continuation-design.md) ·
Plan: [fib-continuation.md](superpowers/plans/2026-12-07-fib-continuation.md) ·
Runner: [`scripts/fib_continuation_study.py`](../scripts/fib_continuation_study.py) ·
Tests: [`tests/test_fib_continuation_study.py`](../tests/test_fib_continuation_study.py)

The hypothesis (§1: after a confirmed Asia impulse, a resumption out of the 50–61.8% pocket, only in
an ADX- and EMA250-confirmed trend, carries continuation EV) and the exact trade definition (touch
the pocket → resumption bar with `close` beyond the deepest retrace bar → enter `open[t+1]`, frozen
1R = 3×prior-day ATR(300), target k·R, stop checked before target, flat at the trading-day end) live
in §1–§5 of the spec and are implemented verbatim in the runner — not restated here.

## Setup

| Item       | Value                                                                                                                          |
|------------|--------------------------------------------------------------------------------------------------------------------------------|
| Data       | `data_cache/bars.parquet` — 132,671 bars, 491 trading days, XAUUSD M5 (naive HKT)                                              |
| Anchor     | Confirmed in-Asia pivot pairs from `market_structure.swings(k=3)` — 4,153 impulse legs across the sample                       |
| Retracement| Golden pocket 50–61.8% of the impulse `R`; deep bound widened by `POCKET_TOL_ATR = 0.10 × atr300_ref`; blow-through invalidates |
| Trigger    | Touch-then-confirm — the first bar strictly *after* the deepest retrace bar whose `close` clears that bar's extreme            |
| Refs       | `ema250_ref`, `atr300_ref`, `ema250_slope_ref` = **previous** trading day's values (day-constant, non-null from the Asia open *once warmed* — `ema250_ref` from day 2, `atr300_ref` from day 3, `ema250_slope_ref` from day 4, since the prior-day freeze costs a day on top of `ATR(300)`'s continuous 300-bar warm-up; see spec §2); `adx_14_h1` = causal hourly ADX (`shift(1)`) |
| Trend gate | `adx ≥ ADX_gate` **and** close on the EMA250 side **and** slope sign agrees; `ADX_GRID = {20, 25, 30}`, primary **25**         |
| Risk       | 1R = `3 × atr300_ref` (prior-day, day-constant — the §7(c) documented deviation from the entry-bar ATR used elsewhere)         |
| Exit       | target = `entry ± k·R`, k ∈ {2, 3}; stop = `entry ∓ 1R`; **stop checked before target**; flat at day end; no entry inside `FLAT_BUFFER_BARS = 6` |
| Cost       | `COST_PER_SIDE` = $0.19/oz per side; net EV in bps (log space); re-checked at `COST_STRESS_MULT = 2×`                          |
| Controls   | C1 mode-inversion (mirror the side) · C2 deterministic base-rate placebo (fresh sample of trend-gated non-event bars)          |
| Validation | 6-fold purged walk-forward EV sign-consistency (`STABILITY_MIN_SIGN_CONSISTENCY = 0.60`) + Deflated Sharpe (`> 0.5`) at `config.TRIALS = 8` (6 grid cells + C1 + C2) |

## Results (`scripts/fib_continuation_study.py`)

**Stage-1 frequency / testability** — every ADX arm clears the ≥20-trade Deflated-Sharpe floor, so
the null is a real edge verdict, not an insufficient-sample abstention:

| ADX gate | impulses | events | testable |
|----------|----------|--------|----------|
| 20       | 4,153    | 150    | ✓        |
| 25       | 4,153    | 110    | ✓ (primary) |
| 30       | 4,153    | 73     | ✓        |

**Variant grid (ADX × k, 1× cost, both sides):**

| Cell       | n   | EV net (bps) | hit-rate | avg R   | median hold | flat share |
|------------|-----|--------------|----------|---------|-------------|------------|
| adx20/k2   | 125 | **−1.64**    | 0.368    | 0.074   | 35.0        | 0.008      |
| adx20/k3   | 124 | −0.16        | 0.266    | 0.110   | 42.5        | 0.056      |
| adx25/k2   | 94  | **+0.85**    | 0.394    | 0.152   | 31.5        | 0.011      |
| adx25/k3   | 93  | +2.21        | 0.280    | 0.163   | 46.0        | 0.054      |
| adx30/k2   | 62  | **−3.12**    | 0.371    | 0.078   | 27.0        | 0.000      |
| adx30/k3   | 61  | **−2.31**    | 0.262    | 0.068   | 37.0        | 0.033      |

**Matched controls (primary geometry adx=25/k=2):**

| Cut           | n   | EV net (bps) | hit-rate | avg R   | median hold |
|---------------|-----|--------------|----------|---------|-------------|
| primary       | 94  | +0.85        | 0.394    | 0.152   | 31.5        |
| inversion (C1)| 96  | **+1.01**    | 0.312    | −0.071  | 22.0        |
| placebo (C2)  | 91  | **−3.84**    | 0.352    | 0.060   | 25.0        |

Cost stress on the primary: **−0.14 bps** at 2× cost. Deflated-Sharpe detail: trade-Sharpe 0.0168,
**DSR 0.0973** at 8 honest trials. Fold EV sign-consistency **0.667 over 6 folds**.

**Verdict: `supported = False`** — failing clauses (each derived from the numbers above):

1. **Cost stress:** the primary's thin +0.85 bps turns **−0.14 bps** at 2× cost — the whole "edge"
   fits inside the round-turn wedge; it is not a real edge cost could preserve.
2. **Deflated Sharpe:** 0.0973 (trade-Sharpe 0.0168) — far under 0.5, and this is after only 8
   trials, so deflation is barely engaged: a genuinely flat number, not a heavily-penalised one.
3. **Not stable across the ADX grid:** only the primary k=3 cell (+2.21) looks healthy; the two
   tightest-gate arms (adx30) lose (−3.12, −2.31) and adx20/k2 loses (−1.64). There is no monotone
   trend suggesting a real signal — the positive cells are scattered inside a null.
4. **Mode-inversion (C1) fails *backwards*:** trading *against* the confirmed resumption (+1.01 bps)
   earns **more** than trading with it (+0.85 bps). The gate's directional read is not just absent,
   it carries a slight negative tilt.
5. **Placebo (C2) is the only control the primary beats** (0.85 vs −3.84), i.e. a trend-gated Asia
   *event* beats a generic trend-gated Asia bar — but the absolute numbers are all ~zero, so this
   separation buys nothing after cost.
6. Fold EV sign-consistency (0.667) nominally clears 0.60 — but it only measures agreement on a
   near-zero mean that flips sign across the grid; consistency on noise is not evidence of edge.

## Interpretation

1. **Structural retracement levels do not carry the edge.** This is the repo's third test of a
   price-*level* claim (after S/R extraction and the GBT prior-level baseline) and it lands where the
   others did: the reversal/continuation is conditioning on a local extreme, not a magic Fibonacci
   ratio. The one *supported* finding remains the pure price-action **prior-day-high break
   continuation** (notebook 03 §H, long, overnight) — a different mechanism, and this study could not
   reproduce its edge by re-anchoring on an intraday pocket.
2. **The day-end cap amputates continuation again (§7(a)).** `flat_share` is small here (≤0.056)
   because the tight pocket stop resolves trades long before the close — but the same forced-flat
   mandate that gutted the GBT book also denies this setup the multi-bar run a genuine Fibonacci
   continuation needs. What survives is a same-day scalping skew, not the hypothesised swing.
3. **The pass was a lookahead artifact, caught in review.** A first implementation gated on
   `ema250_slope_ref` computed from the day's *own* closing EMA, and the study reported
   `supported = True`. Fixing the reference to strictly prior-day (commit `5d5be85`, with a
   regression test that thrashes a day's late bars and asserts its slope is unchanged) flips the
   verdict to null. The edge never existed — it was the trend gate reading its own future.
4. **Harness integrity.** Every guard is covered by a test: strictly-causal prior-day refs, the
   retracement scan starting at `end_i + SWING_K` so the extreme pivot is confirmed before use,
   `open[t+1]` entry, stop-before-target worst case, day-end flat with buffer, a deterministic
   non-permutation placebo, honest per-cell `config.TRIALS`, and a no-lookahead re-score under
   future-bar mutation. The null is a finding, not a harness failure.

## Before retrying (if ever)

- **Match the hold to the mechanism.** If Fibonacci continuation is real it lives beyond the trading
  day; a study that carries the position overnight (as the supported §H edge does) is a *different*
  hypothesis, not a poked sub-cell of this day-end-flat one — and it loses the same-day mandate that
  makes the current harness clean.
- **Test the ratio against the raw extreme.** The decisive control is not the placebo, it is a
  retrace-to-*any*-depth arm at the same ADX/EMA gate: if the 50–61.8% band does not beat a plain
  shallow pullback, the "golden pocket" is decorative. Each such arm is a new logged trial.
- **Do not loosen the grid to rescue it.** `ADX_GRID`, `POCKET_LO/HI`, `SWING_K` and
  `RISK_ATR_MULT` are pre-registered; the scattered sign across the current grid is exactly what a
  null looks like. Any further arm must be a counted trial, never tuning toward a pass.

## Reproduce

```bash
# requires the current bars cache: scripts/build_cache.py (see docs/data_model.md)
.venv/Scripts/python.exe scripts/fib_continuation_study.py
# tests:
.venv/Scripts/python.exe -m pytest tests/test_fib_continuation_study.py -v
```
