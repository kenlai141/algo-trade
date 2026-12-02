# RL Agent Walk-Forward Results — Negative Finding (2026-12-01)

**Status:** Accepted null result. The PPO agent does not beat the flat baseline
out-of-sample on XAUUSD M5 at $15/side. Design: [rl-agent-design.md](superpowers/specs/2026-12-01-rl-agent-design.md) ·
Plan: [rl-agent.md](superpowers/plans/2026-12-01-rl-agent.md) ·
Runner: [`scripts/run_walk_forward_rl.py`](../scripts/run_walk_forward_rl.py)

> **Cost-surface note (2026-12-02).** This run was executed under the **superseded GC
> contract model** ($15/side, 100 oz, $10/tick, 3-tick spread) and its figures are left
> unchanged as the record of that experiment. `alpharesearch/rl/config.py` has since been
> **reconciled to COMEX MGC** (10 oz, $1/tick) with the cost stack imported from
> [`config.py`](../alpharesearch/config.py) §0.4 — $1.90/side, $3.80 round-turn. The
> reconciliation only moves the per-side friction from 1.5 to 1.9 tick-units (the
> price-driven reward is contract-size-invariant), so the qualitative negative finding is
> unaffected — it would hold marginally *stronger* under the slightly dearer MGC surface.
> Re-run the runner if a numbers-current-on-MGC table is needed.

## Setup

| Item | Value |
|---|---|
| Data | `data_cache/` — 132,671 bars, 491 trading days, 91 stationarized features + cyclic time-of-day (obs dim 96) |
| Agent | PPO (SB3), MlpPolicy [128, 64], γ=0.999, min-hold 6 bars, flat buffer 6 bars |
| Cost | $15/side spread (GC contract model, 1 oz→$10/tick, 3-tick spread) |
| Validation | 6-fold purged walk-forward (`evaluation.purged_walk_forward`, same purge/embargo as rule-based pipeline) |
| Budget | 200k timesteps/fold (~1,100 fps, CPU, 20.7 min total) — below the spec's 2M default |
| Baseline | `run_signal_baseline`: best train-window-IC feature → `signals.make_signal` → `evaluation.backtest` |

## Results (deterministic eval on each OOS window)

| Fold | OOS window | RL Sharpe | Baseline Sharpe | RL P&L (USD) | Trades | Avg hold | Win rate |
|---|---|---|---|---|---|---|---|
| 0 | 2025-05 → 2025-08 | −3.51 | 0.0 | −46,637 | 2,301 | 7.9 | 47.5% |
| 1 | 2025-08 → 2025-11 | −1.46 | 0.0 | −23,953 | 2,819 | 6.3 | 50.9% |
| 2 | 2025-11 → 2026-02 | −0.79 | 0.0 | −31,184 | 1,381 | 13.0 | 49.9% |
| 3 | 2026-02 → 2026-05 | −0.47 | 0.0 | −17,341 | 471 | 36.8 | 50.5% |
| 4 | 2026-05 → 2026-08 | −2.53 | 0.0 | −64,134 | 901 | 20.1 | 47.0% |
| 5 | 2026-08 → 2026-11 | −3.45 | 0.0 | −82,724 | 1,878 | 10.3 | 45.2% |

RL beats baseline in **0/6 folds**. Mean OOS Sharpe **−2.04** vs baseline **0.00**.
Total OOS loss ≈ **−$266K** on 1 contract (~$146K of it pure spread cost over ~9,750 trades).

Artifacts (gitignored, rebuild via the runner): `data_cache/rl_wf_200k.{parquet,csv,json}`,
training log `data_cache/_rl_wf_200k.log`.

## Interpretation

1. **The baseline is flat.** The strongest train-window IC feature never cleared the
   $15/side hurdle OOS in any fold — consistent with the rule-based research line
   (cost ≈ 0.11× a 5-min bar sigma; viability is edge-vs-cost, and no per-bar edge survived).
2. **The agent lost to doing nothing.** With no exploitable structure, each trade only
   paid spread. Fold 3 — the least-bad fold — is simply the one where the policy traded
   least (471 trades, 37-bar holds): the cost-dominated-noise signature.
3. **Training had not converged**, and shows no sign of heading somewhere better:
   in-sample `ep_rew_mean` was still ≈ −$700 to −$1,000/episode at the end of every fold,
   policy entropy stayed near −1.05 nats (≈ uniform over 3 actions), and
   `explained_variance ≈ 0` (per-bar dollar returns were not predictable from the state).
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
.venv/Scripts/python.exe scripts/run_walk_forward_rl.py --timesteps 200000 --out-stem data_cache/rl_wf_200k
# full spec budget:
.venv/Scripts/python.exe scripts/run_walk_forward_rl.py --out-stem data_cache/rl_wf_full
```
