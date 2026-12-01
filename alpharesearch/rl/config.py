"""RL agent configuration. Every decision hyperparameter lives here (no magic numbers inline)."""
from __future__ import annotations

from pathlib import Path

import alpharesearch.config as parent

# ---------------------------------------------------------------- contract model
CONTRACT_SIZE   = 100          # oz per contract (GC standard)
TICK_SIZE       = 0.10         # USD/oz minimum increment
TICK_VALUE      = TICK_SIZE * CONTRACT_SIZE   # $10 per tick
SPREAD_TICKS    = 3            # round-turn spread in ticks (half per side)
COST_PER_SIDE   = (SPREAD_TICKS / 2) * TICK_VALUE   # $15 per side, always active
COMMISSION_LOT  = 0.0          # optional: USD per contract per side (0 = disabled)
SLIPPAGE_TICKS  = 0            # optional: adverse ticks per trade (0 = disabled)


def round_turn_cost() -> float:
    """Total cost to open and close one contract position."""
    side = COST_PER_SIDE + COMMISSION_LOT + SLIPPAGE_TICKS * TICK_VALUE
    return 2 * side


# ---------------------------------------------------------------- environment
MAX_POSITION    = 1            # always ±1 or 0
MIN_HOLD_BARS   = 6            # minimum bars before position change is allowed
FLAT_BUFFER     = parent.FLAT_BUFFER_BARS   # 6 bars before day-end: forced flat
BARS_PER_DAY    = parent.BARS_PER_DAY       # 276

# ------------------------------------------------------- risk & reward shaping
# Fixed contract scale instead of rolling z-scoring of raw P&L: rewards are expressed
# in tick-units of the contract (1 tick on 1 contract = $10). A constant divisor keeps
# the MDP Markov and the value function O(1); raw USD rewards gave value_loss ~1e5
# and explained_variance ~0 in the first walk-forward run.
REWARD_SCALE_USD    = TICK_VALUE            # $10 reward unit = 1 tick on 1 contract
TRADE_STOP_ATR      = 2.5    # exit a trade when adverse excursion from entry hits 2.5×ATR
ATR_WINDOW          = 14     # Wilder ATR lookback (bars), same convention as features
UNREAL_PENALTY_COEF = 0.02   # asymmetric per-bar penalty: coef × max(0, −unrealized units)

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
