"""RL agent configuration. Every decision hyperparameter lives here (no magic numbers inline)."""
from __future__ import annotations

from pathlib import Path

import alpharesearch.config as parent

# ---------------------------------------------------------------- contract model
# Tradable instrument: COMEX MGC micro gold futures (10 oz, tick $0.10/oz = $1/tick).
# Contract physics AND the per-side cost stack are imported from the parent config
# (§0.4 of the alpha-research plan) so the RL and statistical cost surfaces cannot
# drift apart again. The old CFD-style `SPREAD_TICKS`/`COMMISSION_LOT`/`SLIPPAGE_TICKS`
# knobs are gone: for a futures contract the friction is commission + exchange/NFA
# fees + slippage-to-cross, all itemised once in the parent and folded into
# COST_PER_SIDE below.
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
# Fixed contract scale instead of rolling z-scoring of raw P&L: rewards are expressed
# in tick-units of the contract (1 tick on 1 MGC contract = $1). A constant divisor keeps
# the MDP Markov and the value function O(1); raw USD rewards gave value_loss ~1e5
# and explained_variance ~0 in the first walk-forward run.
REWARD_SCALE_USD    = TICK_VALUE            # $1 reward unit = 1 tick on 1 MGC contract
TRADE_STOP_ATR      = 2.5    # exit a trade when adverse excursion from entry hits 2.5×ATR
ATR_WINDOW          = 14     # Wilder ATR lookback (bars), same convention as features
UNREAL_PENALTY_COEF = 0.15   # asymmetric per-bar penalty: coef × max(0, −unrealized units)
# Sized so the penalty shapes behaviour, not a rounding error: a loser bleeding to its
# 2.5×ATR stop over ~10–15 bars accrues ~coef × A × H / 2 ≈ one extra copy of the stop, so
# losers die roughly as hard again as their realised P&L while winners never pay it. The
# prior 0.02 was ~7× too small (added <1 unit/bar, dwarfed by the $1.90 entry cost).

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
