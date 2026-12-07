# ICT Liquidity-Sweep Reversal — Negative Finding (2026-12-04)

**Status:** Accepted null result. Fading a sweep-and-reclaim (false break) of an equal-high/low
liquidity pool does **not** clear the two-stage bar on XAUUSD M5 net of MGC cost: the reversal is
not statistically distinct from the base rate (Stage 1) and the fade carries no positive
expected value (Stage 2).
Design: [ict-liquidity-sweep-design.md](superpowers/specs/2026-12-04-ict-liquidity-sweep-design.md) ·
Plan: [ict-liquidity-sweep.md](superpowers/plans/2026-12-04-ict-liquidity-sweep.md) ·
Runner: [`scripts/ict_liquidity_sweep_study.py`](../scripts/ict_liquidity_sweep_study.py)

The hypothesis and the exact trade definition (fade a bar that pierces a confirmed swing-pivot pool
then reclaims back inside within two bars, enter `open[t+2]`, frozen 1R = 3×ATR(300), target k·R,
stop checked before target, flat at the trading-day end) live in §1–§2 of the spec and are
implemented verbatim in the runner — not restated here.

## Setup

| Item       | Value                                                                                                                                                                                   |
|------------|-----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Data       | `data_cache/bars.parquet` — 132,671 bars, 491 trading days, XAUUSD M5 (naive HKT)                                                                                                       |
| Pools      | ≥ 2 same-side **confirmed** pivots (`market_structure.swings`, k=3) within `τ = 0.25·ATR(14)`, within one day (276 bars)                                                                |
| Level      | high pool = cluster **max** (resistance); low pool = cluster **min** (support); strictly causal (pivot confirmed by sweep bar)                                                          |
| Sweep      | `high[t] > pool_high` (or `low[t] < pool_low`), strict pierce                                                                                                                           |
| Reclaim    | `close[t+1]` back **inside** the level (false break); a second close beyond = the continuation case, not a sweep                                                                        |
| Entry      | `open[t+2]`, fade the sweep (high pool → short, low pool → long); one event per side per (rounded level, day)                                                                           |
| Risk       | 1R = `3 × ATR(300)` frozen at entry (identical to the continuation study)                                                                                                               |
| Exit       | target = `entry ± k·R`, k ∈ {2, 3}; stop = `entry ∓ 1R`; **stop checked before target** (worst case); flat at day end                                                                   |
| Cost       | `COST_PER_SIDE` = $0.19/oz; net EV in bps (log space); re-checked at `COST_STRESS_MULT = 2×`                                                                                            |
| Stage 1    | first-touch `P(+1R before −1R)` on events vs a **deterministic matched-control** base rate (same-day, non-event, no standing pool); gate `p_event > p_base` **and** one-sided `z ≥ 2.0` |
| Controls   | C1 mode-inversion (join the sweep, mirrored geometry) · C2 base-rate placebo book                                                                                                       |
| Validation | 6-fold purged walk-forward EV sign-consistency (`≥ 0.60`) + Deflated Sharpe (`> 0.5`) at honest `config.TRIALS = 4`                                                                     |

## Results (`scripts/ict_liquidity_sweep_study.py`)

**Stage 1 — mechanism:** event reversal rate **0.5234** (n=1152) vs base rate **0.4991** (n=12830),
`z = 1.58` → **not significant** (gate needs z ≥ 2.0). The sweep *leans* toward reversing but is not
distinguishable from an unconditional same-day bar.

**Stage 2 — grid (primary = fade, k=2, both sides, 1× cost):**

| Cut               | n    | EV net (bps) | target-reach | avg R | median hold |
|-------------------|------|--------------|--------------|-------|-------------|
| fade/k2 (primary) | 1304 | **−0.03**    | 0.266        | 0.010 | 28          |
| fade/k3           | 1304 | +0.93        | 0.176        | 0.036 | 35          |

**Matched controls (geometry k=2):**

| Cut                    | n     | EV net (bps) | target-reach | avg R  | median hold |
|------------------------|-------|--------------|--------------|--------|-------------|
| fade/k2 (primary)      | 1304  | −0.03        | 0.266        | 0.010  | 28          |
| join/k2 (C1 inversion) | 1304  | **−1.31**    | 0.256        | −0.059 | 27          |
| base-rate book (C2)    | 14654 | **−0.45**    | 0.259        | −0.019 | 28          |

Per-side (transparency, not a gate): primary/long = −0.62 bps (653), primary/short = +0.57 bps (651).

**Verdict: `supported = False`** — failing clauses (each derived from the numbers above):

1. **Stage 1:** reversal rate 0.523 vs base 0.499, `z = 1.58` — mechanism not significant.
2. **Primary EV:** −0.03 bps at 1× cost — not positive (essentially flat).
3. **Cost stress:** −1.03 bps at 2× cost — the ~zero EV is not robust to cost.
4. **Walk-forward:** fold EV sign-consistency 0.50 over 6 folds (< 0.60) — unstable across folds.
5. **Deflated Sharpe:** 0.141 at 4 honest trials (trade-Sharpe −0.0006) — well under 0.5.

Notably, **C1 and C2 both *passed***: the fade (−0.03 bps) *out-signs* both the continuation join
(−1.31 bps) and the base-rate book (−0.45 bps). So the *direction* is not contradicted the way the
Asia-fade study's was — the sweep does lean the reversal way — but the edge is far too small to be
positive net of cost, statistically significant, or stable across folds.

## Interpretation

1. **The false break is weakly real but untradeable.** Stage 1 shows a mild reversal lean (52% vs
   50%), and the fade beats the join control — unlike the prior Asia/prior-day studies where the
   break clearly *continued*. But a ~+2 pt probability edge and a −0.03 bps EV are inside cost noise;
   the effect does not survive the $0.38/round-turn MGC cost, let alone 2× stress.
2. **No session/level magic.** "ICT liquidity pool" per this causal swing-cluster proxy carries no
   exploitable reversal edge on gold M5 — consistent with the repo's standing nulls (zone S/R, EMA250
   displacement regime, per-bar RL) that structural levels add nothing net of cost.
3. **Harness integrity.** Every guard matched prior studies: causal pool construction (confirmed
   pivots only), strict pierce + reclaim, `open[t+2]` entry, stop-before-target worst case, day-end
   flat, a **deterministic** (not Monte-Carlo) base-rate control, purged walk-forward, and honest
   `config.TRIALS = 4`. The null is a finding, not a harness failure.

## Before retrying (if ever)

- **Condition the sweep.** A raw sweep is ~coin-flip; any residual edge likely lives in *which*
  sweeps (killzone timing, sweep magnitude in ATR, higher-timeframe trend alignment). Each is a new
  pre-registered, logged trial — not a poked sub-cell of this one.
- **Extend the reward multiple.** k=3 (+0.93 bps) beats k=2 (−0.03) — the reversal is slow, so the
  fixed 1R stop is cutting winners early. Under the universal 1R = 3×ATR(300) risk rule the stop is
  frozen and **not** a knob, so the only lever is a larger target multiple `k` (e.g. k ∈ {4, 5}) to
  give the move room. That is a pure `k`-grid extension, logged as new trials — not a wider/trailing
  stop.
- **Short-only lean.** Both the positive EV cells (fade/k3, primary/short +0.57) skew short — worth a
  separate directional hypothesis, not a post-hoc carve of this null.

## Reproduce

```bash
.venv/bin/python scripts/ict_liquidity_sweep_study.py
# 2x cost stress on the headline:
.venv/bin/python scripts/ict_liquidity_sweep_study.py --cost-mult 2
# tests:
.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -v
```
