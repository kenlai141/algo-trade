"""ICT liquidity-sweep reversal — two-stage, control-gated event study (XAUUSD M5).

Spec: docs/superpowers/specs/2026-12-04-ict-liquidity-sweep-design.md
Plan: docs/superpowers/plans/2026-12-04-ict-liquidity-sweep.md

Fade a sweep-and-reclaim of an equal-high/low liquidity pool: a bar pierces a
swing-pivot pool then the next bar closes back inside (false break / stop hunt);
enter the fade at open[t+2] with a frozen 1R = 3xATR(300), target k*R (k in {2,3}),
stop checked before target, flat at the trading-day end. Stage 1 compares the
first-touch reversal rate to a deterministic matched-control base rate; Stage 2 gates
the net-EV grid behind inversion + placebo + walk-forward + Deflated Sharpe.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alpharesearch import config                       # noqa: E402
from alpharesearch import market_structure as M        # noqa: E402
from asia_breakout_fade_study import (                 # noqa: E402
    load_frames, fold_sign_consistency, deflated_strategy_sharpe,
)
from asia_break_continuation_study import add_atr300   # noqa: E402

PIVOT_K = 3
TAU_ATR = 0.25
CLUSTER_LOOKBACK = 276
ATR_N_TOL = 14
ATR_N_RISK = 300
RISK_ATR_MULT = 3.0
K_GRID = (2.0, 3.0)


def prep(bars: pd.DataFrame) -> pd.DataFrame:
    """Attach the risk ATR(300); tolerance ATR(14) is computed inside find_pools."""
    return add_atr300(bars, n=ATR_N_RISK)


def _day_last_index(bars: pd.DataFrame) -> np.ndarray:
    """Positional index of the last bar of each bar's own trading_day."""
    day = bars["trading_day"].to_numpy()
    n = len(bars)
    last: dict = {}
    for i in range(n):
        last[day[i]] = i
    return np.array([last[day[i]] for i in range(n)], dtype=np.int64)


def find_pools(bars, **kw): raise NotImplementedError
def find_sweeps(bars, *a): raise NotImplementedError
def walk_sweep_trades(bars, *a, **kw): raise NotImplementedError
def contest_hit(bars, *a, **kw): raise NotImplementedError
def control_entries(bars, *a, **kw): raise NotImplementedError
def stage1(bars, *a, **kw): raise NotImplementedError
def run(bars=None, cost_mult=1.0): raise NotImplementedError
