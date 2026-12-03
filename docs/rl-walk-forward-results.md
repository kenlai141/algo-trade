# RL Agent Walk-Forward Results — Negative Finding (2026-12-01 · MGC re-run 2026-12-02)

**Status:** Accepted null result. The PPO agent does not beat the flat baseline
out-of-sample on XAUUSD M5 at the MGC cost surface ($1.90/side). Design: [rl-agent-design.md](superpowers/specs/2026-12-01-rl-agent-design.md) ·
Plan: [rl-agent.md](superpowers/plans/2026-12-01-rl-agent.md) ·
Runner: [`scripts/run_walk_forward_rl.py`](../scripts/run_walk_forward_rl.py)

> **Cost-surface note (2026-12-02).** Re-run under the **reconciled COMEX MGC** surface
> ($1.90/side = commission + exchange + NFA + 1-tick slippage, $3.80 round-turn; contract
> physics imported from [`config.py`](../alpharesearch/config.py) §0.4). This **supersedes**
> the original 2026-12-01 GC run ($15/side, 100 oz, $10/tick, 3-tick spread).
> **Units changed:** because `REWARD_SCALE_USD = TICK_VALUE` is now **$1** (was $10), the
> `total_pnl` / `oos_max_dd` columns below are **net USD on one MGC lot (10 oz)** and are
> *not* comparable to the old GC-tick-unit figures. `oos_sharpe` is scale-invariant and
> directly comparable. Conclusion unchanged: the agent loses to doing nothing — slightly
> *more* so, since per-side friction rose from 1.5 to 1.9 tick-units.

## Setup

| Item       | Value                                                                                                                                                        |
|------------|--------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Data       | `data_cache/` — 132,671 bars, 491 trading days, 94 stationarized features + 5 state extras (position, bars_held, bars_left, sin/cos time-of-day; obs dim 99) |
| Agent      | PPO (SB3), MlpPolicy [128, 64], γ=0.999, min-hold 6 bars, flat buffer 6 bars                                                                                 |
| Cost       | $1.90/side, $3.80 round-turn (COMEX MGC: 10 oz, tick $0.10/oz = $1/tick; comm+exchange+NFA+1-tick slippage; imported from `config.py` §0.4)                  |
| Validation | 6-fold purged walk-forward (`evaluation.purged_walk_forward`, same purge/embargo as rule-based pipeline)                                                     |
| Budget     | 200k timesteps/fold (~1,000 fps effective, CPU, 23.1 min total) — below the spec's 2M default                                                                |
| Baseline   | `run_signal_baseline`: best train-window-IC feature → `signals.make_signal` → `evaluation.backtest`                                                          |

## Results (deterministic eval on each OOS window)

| Fold | OOS window        | RL Sharpe | Baseline Sharpe | RL P&L (USD, 1 MGC lot) | Trades | Avg hold | Win rate |
|------|-------------------|-----------|-----------------|-------------------------|--------|----------|----------|
| 0    | 2025-05 → 2025-08 | −5.45     | 0.0             | −4,286                  | 1,815  | 10.0     | 48.9%    |
| 1    | 2025-08 → 2025-11 | −3.00     | 0.0             | −4,546                  | 3,078  | 5.8      | 49.3%    |
| 2    | 2025-11 → 2026-02 | −2.51     | 0.0             | −4,230                  | 1,128  | 16.0     | 46.1%    |
| 3    | 2026-02 → 2026-05 | −0.42     | 0.0             | −434                    | 494    | 35.1     | 51.5%    |
| 4    | 2026-05 → 2026-08 | −2.20     | 0.0             | −5,175                  | 2,375  | 7.6      | 51.2%    |
| 5    | 2026-08 → 2026-11 | −2.97     | 0.0             | −4,498                  | 2,183  | 8.8      | 48.8%    |

RL beats baseline in **0/6 folds**. Mean OOS Sharpe **−2.76** vs baseline **0.00**.
Total OOS net ≈ **−$23.2K** on one MGC lot over 11,073 position changes — ≈ $21K of that is
just the $1.90/side friction, the remainder gross (noise) losses.

Artifacts (gitignored, rebuild via the runner): `data_cache/rl_wf_mgc.{parquet,csv,json}`,
training log `data_cache/_rl_wf_mgc.log`. (The prior GC run's `rl_wf_200k.*` artifacts are
separate and now superseded.)

## Interpretation

1. **The baseline is flat.** The strongest train-window IC feature never cleared the
   $1.90/side (MGC) hurdle OOS in any fold — consistent with the rule-based research line
   (cost ≈ 0.10× a 5-min bar sigma; viability is edge-vs-cost, and no per-bar edge survived).
2. **The agent lost to doing nothing.** With no exploitable structure, each trade only
   paid the commission+fees+slippage stack. Fold 3 — the least-bad fold — is simply the one
   where the policy traded least (494 trades, 35-bar holds): the cost-dominated-noise signature.
3. **Training had not converged**, and shows no sign of heading somewhere better:
   in-sample `ep_rew_mean` stayed ≈ −$100 to −$230/episode (≈ the daily round-turn friction)
   at the end of every fold, policy entropy stayed near −1.08 nats (≈ uniform over 3 actions),
   and `explained_variance ≈ 0` (per-bar dollar returns were not predictable from the state).
4. **Conclusion:** on 491 days of XAUUSD M5 with realistic intraday costs, neither the
   rule-based band nor a PPO-per-bar policy extracts an OOS edge. The null is a finding,
   not a failure of the harness — every leakage guard (purged WF, causal features,
   train-only calibration seams) was held to the same standard as the rest of the project.

## Before retrying (if ever)

- Full 2M-step/fold budget (~1.5 h) to give PPO a fair shot — but entropy and
  explained-variance trends above suggest low prior of success.
- Cheaper MDP: larger `MIN_HOLD_BARS`, non-zero commission, or bar aggregation (M15/M30)
  to shrink the cost-per-decision relative to signal.
- Different target: RL on top of *order placement* (stop/target geometry, exit timing)
  where path-dependence gives the agent something a static band cannot express.

## Reproduce

```powershell
# current MGC cost surface (the results table above):
.venv/Scripts/python.exe scripts/run_walk_forward_rl.py --timesteps 200000 --out-stem data_cache/rl_wf_mgc
# full spec budget:
.venv/Scripts/python.exe scripts/run_walk_forward_rl.py --out-stem data_cache/rl_wf_full
```
