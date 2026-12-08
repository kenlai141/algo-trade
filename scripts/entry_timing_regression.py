"""Entry-time regression (XAUUSD M5): learn the best low-vol entry time per setup.

Spec: docs/superpowers/specs/2026-12-08-entry-timing-regression-design.md
Plan: docs/superpowers/plans/2026-12-08-entry-timing-regression.md

One shared harness parameterized by five setups (H10/H11/H12/gbt/ema250). The regression
TARGET is the best entry offset (bars after the setup), labelled ex-post as
argmax_e [reward-only MFE_R(e) - lam*volpct(e)] with 1R = 3*ATR(300), day-end capped.
Reward-only means NO stop anywhere: every number bounds upside and is NOT a tradeable P&L.

Mirrors scripts/asia_break_continuation_study.py / gbt_signal_study.py: returns DataFrames
(not just prints) so a generated notebook renders the exact objects this checker used. Reuses
the repo's event producers, feature matrix, purged walk-forward and DSR/fold helpers.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alpharesearch import config                          # noqa: E402
from alpharesearch import features as F                    # noqa: E402
from alpharesearch import market_structure as M           # noqa: E402
from alpharesearch import evaluation as E                  # noqa: E402
from asia_break_continuation_study import (               # noqa: E402
    add_atr300, fold_sign_consistency, deflated_strategy_sharpe)
from asia_breakout_fade_study import (                     # noqa: E402
    load_frames, add_prev_day_levels, add_ema100, find_breakouts)
from gbt_signal_study import _feature_matrix, _day_end_index  # noqa: E402
from ema250_regime_study import dual_mode_position          # noqa: E402

# ---- universal constants (spec §1) --------------------------------------------
ATR_N = 300
RISK_ATR_MULT = 3.0
VOLPCT_WINDOW = 300
VOLPCT_FAST_ATR = 14
LAM_GRID = (0.0, 0.5, 1.0)
PRIMARY_LAM = 0.5
K_GRID = (2.0, 3.0)
PRIMARY_K = 2.0
ER_HI = 0.5                 # H10 pre-registered efficiency-ratio crossing (fixed, not tuned)
H10_VOL_MAX = 0.40          # H10 low-vol condition
STUDIES = ("h10", "h11", "h12", "gbt", "ema250")


# --------------------------------------------------------------------- volpct
def add_entry_volpct(bars: pd.DataFrame, *, fast: int = VOLPCT_FAST_ATR,
                     win: int = VOLPCT_WINDOW) -> pd.DataFrame:
    """Add atr300 (risk unit), and `volpct` = the TRAILING percentile rank of the fast ATR
    within its own last `win` values (pandas rolling.rank, pct=True). High volpct = expansion,
    low volpct = compression. Strictly trailing -> no future bar leaks into a bar's own
    percentile; the first win-1 values are NaN (warm-up)."""
    out = bars.copy()
    if "atr300" not in out.columns:
        out["atr300"] = M.atr(out, ATR_N)
    atrf = M.atr(out, fast)
    out["volpct"] = atrf.rolling(win, min_periods=win).rank(pct=True)
    return out
