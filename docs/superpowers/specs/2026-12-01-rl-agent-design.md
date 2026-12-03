# Reinforcement Learning Signal Agent — Design Spec

**Date:** 2026-12-01
**Status:** Implemented and evaluated — **negative OOS result** (see
[walk-forward results](../../rl-walk-forward-results.md): RL loses to the flat baseline in 0/6 folds)
**Scope:** Add a PPO-based RL agent that learns a per-bar `{short, flat, long}` trading
policy directly from the existing 90+ causal feature state, replacing the rule-based
threshold+hysteresis pipeline. The agent operates under a futures-contract P&L model with
a minimum-hold constraint, trained and evaluated inside the existing purged walk-forward
framework.

---

## 1. Problem and motivation

The current signal pipeline ([`signals.make_signal()`](../../alpharesearch/signals.py))
maps one (or a weighted combination of) features → z-score → calibrated threshold →
hysteresis band → position ∈ {−1, 0, +1}. This is **linear in the rank of a single feature**
— it cannot represent interactions (e.g. "go long only when RSI is oversold *and* the
session is London AM *and* volatility is contracting").

Reinforcement learning (RL) can learn non-linear, state-conditional policies. The existing
infrastructure already provides every ingredient an RL environment needs:

| Ingredient                                       | Source                             |
|--------------------------------------------------|------------------------------------|
| Feature state (90+ dims, causal, stationarized)  | `features_stationary.parquet`      |
| Price bar sequence (OHLCV, trading_day grouping) | `bars.parquet`                     |
| Cost model (spread per side)                     | `config.COST_PER_SIDE`             |
| Walk-forward validation with purge/embargo       | `evaluation.purged_walk_forward()` |
| Regime labels (optional state augmentation)      | `regimes.parquet`                  |

The reward is a **futures-contract P&L** (linear in price change × contract size) rather
than a log return, because the tradable instrument is a fixed-size contract, not a
continuous weight on notional.

## 2. Locked decisions

1. **Algorithm:** PPO (Proximal Policy Optimization), discrete action, via
   `stable-baselines3`. Chosen over DQN/PPO variants for stability on continuous-state
   problems with moderate action spaces and proven support for action masking.
2. **Decision cadence:** Per-bar. The agent sees the state at bar `t` and outputs a
   position target. The **minimum-hold constraint** (Section 5.2) limits effective
   decision frequency.
3. **Position cap:** Exactly **1 contract** (or −1 short, or 0 flat). No sizing.
4. **P&L model:** Futures-style linear: `n[t] × Δprice[t] × CONTRACT_SIZE`. Not log-return.
5. **Initial equity:** 0. Can go negative. Reward is raw dollar P&L per bar (no equity
   normalization).
6. **Cost:** Spread is **always non-zero** (the realistic round-turn). Commission and
   slippage are **optional** (default zero, set via config).
7. **Episode:** One trading day (≈276 bars). Forced flat at EOD.
8. **Deliverable:** Library module + environment + training/eval scripts + tests. Notebook
   wiring is a separate follow-up task.

## 3. Architecture

New module **`alpharesearch/rl/`** (subpackage, not a single file), because the RL pipeline
has multiple distinct concerns (env, training, eval, config) and a monolithic file would
exceed the project's style ceiling (~500 lines per module).

```
alpharesearch/rl/
├── __init__.py
├── config.py           # RL-specific constants (extends parent config)
├── env.py              # FuturesTradingEnv (gymnasium.Env)
├── train.py            # PPO training loop, checkpoint management
├── evaluate.py         # Walk-forward evaluation, metrics, comparison
└── features.py         # State builder: maps feature frame → observation vector
```

### 3.1 Dependencies (new)

```
gymnasium==1.1.0
stable-baselines3==2.6.0
torch==2.6.0            # SB3 backend (CPU version sufficient for this model size)
```

Added to `requirements.txt`. No GPU required — the MLP policy is small (≤256 hidden units).

### 3.2 Integration points

- **State builder** imports `features.SPECS` and reads `features_stationary.parquet` from
  `data_cache/` (same contract as existing notebook sections).
- **Walk-forward orchestrator** in `evaluate.py` calls `evaluation.purged_walk_forward()`
  to produce fold boundaries, then trains/evaluates the RL agent inside each fold.
- **Baseline comparison:** `evaluate.py` also runs the existing `signals.make_signal()` +
  `evaluation.backtest()` on the same OOS segments and reports both Sharpe values side by
  side.

## 4. Configuration

All RL constants live in `alpharesearch/rl/config.py`, not inline:

```python
"""RL agent configuration. Every decision hyperparameter lives here."""
from __future__ import annotations
from pathlib import Path
import alpharesearch.config as parent

# ---------------------------------------------------------------- contract model
# COMEX MGC micro gold futures (10 oz, tick $0.10/oz = $1/tick). Contract physics and
# the per-side cost stack are imported from the parent config (§0.4 of the alpha-research
# plan) so the RL and statistical cost surfaces cannot drift apart. The old CFD-style
# SPREAD_TICKS/COMMISSION_LOT/SLIPPAGE_TICKS knobs are gone: for a futures contract the
# friction is commission + exchange/NFA fees + slippage-to-cross, itemised once in the
# parent and folded into COST_PER_SIDE.
CONTRACT_SIZE   = parent.CONTRACT_OZ             # 10 oz per MGC contract
TICK_SIZE       = parent.TICK_USD_PER_OZ         # $0.10/oz minimum increment
TICK_VALUE      = parent.TICK_VALUE_USD          # $1.00 per contract per tick
COST_PER_SIDE   = parent.COST_PER_SIDE_CONTRACT  # $1.90/side (comm + exch + NFA + 1-tick slip)

def round_turn_cost() -> float:
    """Total USD to open and close one MGC contract position ($3.80)."""
    return parent.COST_ROUNDTURN_CONTRACT

# ---------------------------------------------------------------- environment
MAX_POSITION    = 1            # always ±1 or 0
MIN_HOLD_BARS   = 6            # minimum bars before position change is allowed
FLAT_BUFFER     = parent.FLAT_BUFFER_BARS   # 6 bars before day-end: forced flat
BARS_PER_DAY    = parent.BARS_PER_DAY       # 276

# ------------------------------------------------------- risk & reward shaping
REWARD_SCALE_USD    = TICK_VALUE  # fixed contract scale: 1 reward unit = 1 tick ($1)
TRADE_STOP_ATR      = 2.5         # adverse excursion from entry → forced exit
ATR_WINDOW          = 14          # Wilder ATR lookback (bars)
UNREAL_PENALTY_COEF = 0.15        # per-bar penalty on cumulative negative unrealized P&L

# ---------------------------------------------------------------- MDP / discount
GAMMA           = 0.999        # high discount → agent values full-trade P&L
GAE_LAMBDA      = 0.95         # advantage estimation smoothing

# ---------------------------------------------------------------- PPO hyperparams
POLICY_NET      = [128, 64]    # hidden layer sizes for the MLP policy/value
LEARNING_RATE   = 3e-4
N_STEPS         = 2048         # rollout buffer per update (bars collected)
BATCH_SIZE      = 256
N_EPOCHS        = 10           # optimization epochs per rollout
CLIP_RANGE      = 0.2
ENTROPY_BONUS   = 0.01         # small exploration incentive
VF_COEF         = 0.5          # value function loss weight
MAX_GRAD_NORM   = 0.5
TOTAL_TIMESTEPS = 2_000_000    # total env steps across all episodes
SEED            = 42

# ---------------------------------------------------------------- state space
FEATURE_SOURCE  = "features_stationary"  # parquet artifact name
STATE_COLS: list[str] | None = None      # None = use all; list = subset
ADD_POSITION    = True                   # append current n ∈ {-1,0,+1} to state
ADD_BARS_HELD   = True                   # append normalized bars_since_entry
ADD_BARS_LEFT   = True                   # append normalized bars_to_day_end
ADD_TIME_OF_DAY = True                   # append cyclic sin/cos of wall-clock time (intraday seasonality)
TIME_CYCLE_SECONDS = 86400               # full cycle = 24h of naive HKT wall-clock

# ---------------------------------------------------------------- training protocol
N_FOLDS         = parent.N_FOLDS         # 6 walk-forward folds
CHECKPOINT_DIR  = Path(parent.CACHE_DIR) / "rl_checkpoints"
```

## 5. Environment Specification

### 5.1 Class interface

```python
class FuturesTradingEnv(gymnasium.Env):
    """
    One episode = one trading day.
    State: (features, position, bars_held, bars_left, time-of-day)
    Action: Discrete(3) → {short, flat, long}
    Reward: linear futures P&L minus round-turn cost on position changes
    """

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        bars: pd.DataFrame,
        features: pd.DataFrame,
        trading_days: list,       # sorted list of trading_day to iterate
        cost_per_side: float = rl_config.COST_PER_SIDE,
        min_hold: int = rl_config.MIN_HOLD_BARS,
        flat_buffer: int = rl_config.FLAT_BUFFER,
    ): ...

    def reset(self, *, seed=None, options=None) -> tuple[np.ndarray, dict]:
        """Advance to next trading day, reset position to 0, return initial obs."""
        ...

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        """Execute one bar transition. Returns (obs, reward, terminated, truncated, info)."""
        ...
```

### 5.2 Action masking (minimum-hold constraint)

PPO in SB3 does not natively support action masking for `MlpPolicy`. Two options:

**Chosen: Post-hoc invalidation.** The agent proposes an action; if the action would
change position and `bars_held < MIN_HOLD_BARS`, the environment **rejects it** and
treats it as HOLD (no position change, no cost). The transition still returns the
reward from the held position's P&L. The agent learns implicitly that early-exit
attempts are futile.

```python
def step(self, action: int):
    target_n = ACTION_MAP[action]   # {-1, 0, +1}
    # --- min-hold gate ---
    if target_n != self.n and self.bars_held < self.min_hold:
        target_n = self.n   # rejected, stay in position
    # --- EOD/flat-buffer gate ---
    if self.bars_left < self.flat_buffer:
        target_n = 0
    ...
```

This is simpler than a masked-policy custom network and requires no SB3 subclassing.
Trade-off: the gradient still flows through the masked action's log-prob, which slightly
dilutes the policy signal. Acceptable given the small action space (3).

### 5.3 Reward computation (per bar)

```python
def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
    target_n = self._resolve_action(action)
    delta    = abs(target_n - self.n)

    # Price change: bar t close → bar t+1 close (the mark-to-market period
    # while position n was held). Note: position is from *before* this step.
    d_price  = self.close[self.t + 1] - self.close[self.t]
    gross    = self.n * d_price * CONTRACT_SIZE

    # Cost: charged on entry AND exit (delta > 0 means a position change)
    # A change from +1 → -1 counts as 2 sides.
    trade_cost = delta * self.cost_per_side

    # Fixed contract scale (NOT a rolling z-score of P&L): 1 reward unit = 1 tick
    reward = (gross - trade_cost) / REWARD_SCALE_USD - unreal_penalty
    self.equity += reward

    # State transition
    if target_n != self.n:
        self.n = target_n
        self.bars_held = 0
    else:
        self.bars_held += 1

    self.t += 1
    terminated = self.t >= self.day_end
    ...
```

### 5.4 Observation (state vector)

| Block       | Dims            | Source                                                              |
|-------------|-----------------|---------------------------------------------------------------------|
| Features    | 90+ (or subset) | `features_stationary.parquet`, row at bar `t`                       |
| Position    | 1               | `self.n` ∈ {−1, 0, +1} as float                                     |
| Bars held   | 1               | `self.bars_held / BARS_PER_DAY` (normalized)                        |
| Bars left   | 1               | `self.bars_left / BARS_PER_DAY` (normalized)                        |
| Time of day | 2               | `sin/cos(2π · seconds_of_day / 86400)` from the bar's HKT timestamp |

Total obs dimensionality: ~96. The cyclic time-of-day pair lets the agent learn
intraday seasonality (session opens, liquidity pockets) and stays continuous across
the day boundary. NaN handling: filled with 0 (consistent with existing
pipeline's `fillna(0)` before z-scoring). The feature block uses the **stationarized**
frame, already z-scored causal — no further normalization needed for the MLP.

### 5.5 Episode termination

- Natural: `self.t >= self.day_end` → `terminated = True`
- Forced flat: during the last `FLAT_BUFFER` bars, `target_n` is overridden to 0. The
  agent's last valid decision is at bar `day_end - FLAT_BUFFER`.
- Risk exit: a 2.5×ATR adverse excursion stops the trade intra-bar (see §5.6).
- No phantom entry: on the final bar (`t + 1 >= day_end`) an action cannot (re)open a
  position — a fresh entry or reversal is downgraded to flat, so no entry cost is charged
  for a position that could never be marked or exited. This holds even when FLAT_BUFFER=0.

### 5.6 Risk exits and reward units (rev. 2026-12-01)

Motivation: the first walk-forward run had `value_loss ≈ 1e5`, `explained_variance ≈ 0`
and a uniform policy — raw-USD rewards buried the decision signal under price noise.
Three changes, all configurable:

1. **2.5×ATR per-trade stop.** On entry (decision bar `t`, fill at `close[t+1]`) the env
   anchors `stop = entry ∓ TRADE_STOP_ATR × ATR[t]` (Wilder ATR(14), causal, computed
   globally so day slices need no warm-up). Each bar the live stop is tested against the
   next bar's intrabar path: a long stops if `low[t+1] ≤ stop`, filled at
   `min(open[t+1], stop)` — gap-through fills at the worse open. A stop exit **overrides
   min-hold** (it is a risk rule, like the EOD flat), costs one side, and defers the
   agent's action to the next bar (no same-bar re-entry).
2. **Fixed reward scale instead of rolling normalization.** Rewards are USD P&L divided
   by the constant `REWARD_SCALE_USD = TICK_VALUE` ($1 = 1 tick on 1 MGC contract). A
   constant divisor keeps the MDP Markov (a rolling σ would leak a time-varying, non-
   state transformation into the value function) and puts typical bar rewards at O(1–10).
3. **Asymmetric adverse-excursion penalty.** Each bar a trade is live:
   `penalty = UNREAL_PENALTY_COEF × max(0, −unrealized_units)` where
   `unrealized = n × (close[t+1] − entry) × CONTRACT_SIZE / REWARD_SCALE_USD` is the
   **cumulative** unrealized P&L of the current trade. Favourable excursion and flat
   bars accrue nothing, so the agent is pushed toward trades whose MAE stays small —
   it dies harder on losers than it lives on winners. A force-stopped trade is no
   exception: the stop bar accrues the penalty too, measured at the exit **fill** (the
   true adverse low/high, since `close[t+1]` may have recovered back above the stop), so
   the deepest excursion — the one that ends the trade — is never the bar that escapes it.

   Magnitude: the coefficient is set so the penalty actually shapes behaviour rather
   than being a rounding error against per-bar P&L. A trade bleeding linearly from entry
   to its 2.5×ATR stop accrues roughly `coef × A × H / 2` penalty units over `H` bars
   (`A` = adverse at the stop, in units). With `UNREAL_PENALTY_COEF = 0.15` and a typical
   M5 gold loser reaching the stop over ~10–15 bars, that sums to about one extra copy of
   the stop loss — a losing trade is penalised roughly as hard again as its realised P&L,
   while a winner never pays it. The earlier `0.02` was ~7× too small: even at the stop it
   added <1 unit/bar, dwarfed by the $1.90 entry cost and $10–30 of bar P&L noise.

Note: the penalty and stop are deliberate objective changes (risk-shaped preferences),
not unbiased P&L accounting. `evaluate_agent` still reports gross USD P&L components in
`info` for post-hoc accounting; Sharpe of the shaped reward is the training-quality
metric, and the rule-based baseline comparison is unchanged.

## 6. State Builder

```python
# alpharesearch/rl/features.py
def build_state(
    features: pd.DataFrame,
    position: int,
    bars_held: int,
    bars_left: int,
    timestamp: pd.Timestamp | None = None,
) -> np.ndarray:
    """Concatenate feature row + agent-state scalars into observation vector.

    Args:
        features: one row (bar t) from features_stationary, already NaN-filled.
        position: -1 / 0 / +1
        bars_held: bars since last position change (0 if flat)
        bars_left: bars remaining in trading day
        timestamp: bar wall-clock timestamp (naive HKT); required when
            ADD_TIME_OF_DAY is on (raises ValueError otherwise omitted)

    Returns:
        1-D float64 array of shape (n_features + n_extras,)
    """
    feat_vec = features.to_numpy(dtype=np.float64)  # 90+ dims
    extras = [position, bars_held / BARS_PER_DAY, bars_left / BARS_PER_DAY]
    # Cyclic time-of-day encoding for intraday seasonality
    tod = timestamp.hour * 3600 + timestamp.minute * 60 + timestamp.second
    theta = 2 * np.pi * tod / TIME_CYCLE_SECONDS
    extras += [np.sin(theta), np.cos(theta)]
    return np.concatenate([feat_vec, np.asarray(extras, dtype=np.float64)])
```

## 7. Training Protocol

### 7.1 Single-fold training

```python
# alpharesearch/rl/train.py
def train_agent(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    train_days: list,
    val_days: list | None = None,
    *,
    total_timesteps: int = rl_config.TOTAL_TIMESTEPS,
    seed: int = rl_config.SEED,
    checkpoint_dir: Path = rl_config.CHECKPOINT_DIR,
) -> PPO:
    """Train a PPO agent on the given trading days.

    If val_days is provided, evaluates Sharpe on a holdout every N_ROLLOUTS
    and early-stops if validation Sharpe drops below zero for 5 consecutive
    evaluations.
    """
    env = Monitor(
        FuturesTradingEnv(bars, features, train_days, ...)
    )
    model = PPO(
        "MlpPolicy",
        env,
        gamma=rl_config.GAMMA,
        learning_rate=rl_config.LEARNING_RATE,
        n_steps=rl_config.N_STEPS,
        batch_size=rl_config.BATCH_SIZE,
        n_epochs=rl_config.N_EPOCHS,
        clip_range=rl_config.CLIP_RANGE,
        ent_coef=rl_config.ENTROPY_BONUS,
        vf_coef=rl_config.VF_COEF,
        max_grad_norm=rl_config.MAX_GRAD_NORM,
        seed=seed,
        verbose=1,
    )
    model.learn(total_timesteps=total_timesteps, progress_bar=True)
    model.save(checkpoint_dir / "ppo_fold")
    return model
```

### 7.2 Walk-forward orchestration

```python
# alpharesearch/rl/evaluate.py
def walk_forward_rl(
    bars: pd.DataFrame,
    features: pd.DataFrame,
    n_folds: int = rl_config.N_FOLDS,
    **train_kwargs,
) -> pd.DataFrame:
    """Train + evaluate one agent per fold using existing purge/embargo.

    Yields a DataFrame indexed by fold with columns:
        train_sharpe, oos_sharpe, oos_max_dd, n_trades, avg_hold_bars,
        baseline_sharpe  (from signals.make_signal + evaluation.backtest)
    """
    folds = evaluation.purged_walk_forward(...)  # reuse existing logic
    results = []
    for i, fold in enumerate(folds):
        model = train_agent(bars, features, fold.train_days, ...)
        oos_metrics = evaluate_agent(model, bars, features, fold.test_days)
        baseline = run_signal_baseline(bars, features, fold)
        results.append({**oos_metrics, **baseline})
    return pd.DataFrame(results)
```

### 7.3 Early stopping

During training, every `N_STEPS * 5` updates:
1. Evaluate the current policy greedily (deterministic=True) on the validation days.
2. Compute **net-of-cost Sharpe** from the per-bar P&L series.
3. If Sharpe < 0 for 5 consecutive checks, stop training.
4. Report the Deflated Sharpe against `config.TRIALS` (incremented per architecture/hyper
   parameter config scored, same discipline as the rule-based pipeline).

### 7.4 Regularization

| Technique         | Setting                           | Rationale                                               |
|-------------------|-----------------------------------|---------------------------------------------------------|
| Gradient clipping | `max_grad_norm=0.5`               | Prevent reward-scale spikes from destabilizing          |
| Entropy bonus     | `0.01`                            | Encourages exploration early, not enough to cause churn |
| Policy network    | [128, 64]                         | Small net = limited memorization capacity               |
| Weight init       | PyTorch default (Kaiming uniform) | Standard, no exotic init                                |
| Training data     | Per-fold (no look-ahead)          | Walk-forward is the primary regularizer                 |

## 8. Evaluation Metrics

Reported per OOS fold and aggregated across folds:

| Metric                  | Definition                                                  |
|-------------------------|-------------------------------------------------------------|
| **Net Sharpe**          | `mean(reward) / std(reward) × sqrt(BARS_PER_YEAR)`          |
| **Max drawdown**        | Peak-to-trough of cumulative equity (starts at 0)           |
| **Total trades**        | Count of position changes (including to/from flat)          |
| **Avg hold bars**       | Mean bars per non-flat position                             |
| **Win rate**            | % of trades with `ret_net > 0`                              |
| **PnL distribution**    | Skew, kurtosis of per-trade P&L (USD)                       |
| **Baseline comparison** | Same metrics from `signals.make_signal()` + `backtest()`    |
| **Deflated Sharpe**     | Against total RL + rule-based trial count (`config.TRIALS`) |

## 9. Leakage Guards

1. **Feature causality:** Already enforced by `features.build_features()` tests. The RL
   state uses `features_stationary.parquet` — no new feature computation.
2. **Walk-forward purge/embargo:** Handled by `evaluation.purged_walk_forward()`. The agent
   never trains on bars whose labels overlap the test window.
3. **Training-set normalization:** The stationarized features are already produced via
   causal rolling z-score (`ZSCORE_WINDOW=1380`). No full-sample scaler is fitted.
4. **No future-bar leakage in reward:** `reward[t]` uses `close[t+1] - close[t]` — the same
   `entry_shift=1` convention as `evaluation.backtest()`.
5. **Episode boundary:** Day-end flat rule prevents cross-day information. Each episode
   resets state, position, equity contribution.

## 10. Test Plan — `tests/test_rl.py`

### A. Environment correctness

1. `test_action_maps_to_position` — verify Discrete(3) → {-1, 0, +1} mapping.
2. `test_min_hold_blocks_early_exit` — enter long at bar 0, try exit at bar 3 (<
   MIN_HOLD_BARS=6), position stays +1.
3. `test_min_hold_allows_after_n_bars` — exit at bar 6+ succeeds.
4. `test_flat_buffer_forces_exit` — bar `day_end - FLAT_BUFFER` → position forced to 0.
5. `test_reward_gross_matches_formula` — hand-computed `n × Δprice × CONTRACT_SIZE − cost` equals env
   reward.
6. `test_cost_charged_on_change_only` — same action → same position → cost = 0.
7. `test_sign_flip_costs_two_sides` — +1 → -1 → `delta=2`, cost = 2 × per_side.
8. `test_equity_starts_at_zero` — first reset, equity = 0.
9. `test_episode_terminates_at_day_end` — after 276 steps, `terminated = True`.

### B. State builder

10. `test_obs_shape` — obs is `(n_features + 5,)` float64 (3 scalars + sin/cos time).
11. `test_no_future_in_obs` — mutating bars after `t` does not change obs at `t`.
12. time-of-day tests — noon/midnight encoding, 23:55↔00:00 cyclic continuity,
    env obs carries the bar's timestamp, missing timestamp raises.

### C. Training smoke

12. `test_train_1000_steps` — 3 trading days, 1000 PPO steps, no crash, model saved.
13. `test_deterministic_seed` — two runs with same seed produce same policy weights.

### D. Walk-forward integration

14. `test_walk_forward_runs_all_folds` — with a reduced dataset and `total_timesteps=100`,
    the WF loop completes and returns a DataFrame with N_FOLDS rows.

### E. Economic sanity (anti-noise)

15. `test_random_policy_loses_about_cost` — a policy that outputs random uniform actions,
    total P&L ≈ −(n_trades × round_turn_cost) ± noise. No edge should emerge from noise.

## 11. File Inventory

| File                           | Action                                                  |
|--------------------------------|---------------------------------------------------------|
| `alpharesearch/rl/__init__.py` | **Create** — package init, re-export env/train/evaluate |
| `alpharesearch/rl/config.py`   | **Create** — constants above                            |
| `alpharesearch/rl/env.py`      | **Create** — `FuturesTradingEnv`                        |
| `alpharesearch/rl/features.py` | **Create** — `build_state()`                            |
| `alpharesearch/rl/train.py`    | **Create** — `train_agent()`                            |
| `alpharesearch/rl/evaluate.py` | **Create** — `walk_forward_rl()`, metrics               |
| `tests/test_rl.py`             | **Create** — all tests above                            |
| `alpharesearch/__init__.py`    | **Edit** — add `rl` to `__all__`                        |
| `requirements.txt`             | **Edit** — add gymnasium, stable-baselines3, torch      |

## 12. Out of Scope

- Notebook section wiring (separate follow-up; notebook is generated from
  `scripts/nb_build_part*.py`).
- Continuous position / position sizing (max is 1 contract, binary).
- Multi-instrument or cross-asset RL.
- Recurrent policy (LSTM-based). The MLP suffices for 94-dim state with the min-hold
  constraint. RNN variants are a natural extension if MLP underperforms.
- Sim-to-real (paper/live execution). The agent is evaluated purely on historical replay.
- Trailing stops, partial fills, OCO — the RL agent does not interact with the
  `order_backtest` engine; it operates on bar-close-to-bar-close P&L only.

## 13. Future Extensions (documented, not built)

1. **Regime-conditional ensemble** (Approach C): train one agent per HMM state, route at
   inference via `regime.py`.
2. **Order-backtest integration:** extend the action space to `{enter_long_with_stop, …}`
   so the RL agent outputs (direction, stop_atr, target_atr) tuples scored by
   `order_backtest()`.
3. **Replay augmentation:** random temporal crops, noise injection on features, to
   increase effective dataset size beyond 480 episodes.
4. **Curriculum:** start with 60-min bars (fewer decisions, stronger per-decision signal),
   progressively reduce to 15-min → 5-min.
