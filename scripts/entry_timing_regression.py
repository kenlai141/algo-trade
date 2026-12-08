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


# --------------------------------------------------------------- entry-time label
def _suffix_extremes(high, low, day_end):
    """Running max of `high` and running min of `low` over the slice [0..day_end], so reward-only
    MFE from an entry e is O(1): the most favourable point reached at or after e (no stop)."""
    n = day_end + 1
    smax_h = np.empty(n)
    smin_l = np.empty(n)
    mx = -np.inf
    mn = np.inf
    for j in range(day_end, -1, -1):
        if high[j] > mx:
            mx = high[j]
        if low[j] < mn:
            mn = low[j]
        smax_h[j] = mx
        smin_l[j] = mn
    return smax_h, smin_l


def label_best_entry(bars, events, *, lam, atr_col="atr300", vol_col="volpct"):
    """Add best_offset / oracle_mfe_r / oracle_volpct / best_entry per event (spec §2).

    Candidate entries e = setup_i+1 .. day_end with bar_from_end[e] >= FLAT_BUFFER_BARS and finite
    atr/vol/open. Reward-only MFE (in 1R = 3*atr[e] units) = (suffix_max_high[e]-open[e])/risk
    (long) or (open[e]-suffix_min_low[e])/risk (short), floored at 0. Objective J(e) =
    MFE_R(e) - lam*volpct[e]. best_entry = argmax J, ties broken EARLIEST then lower volpct.
    Empty candidate set -> event dropped."""
    o = bars["open"].to_numpy(float)
    h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float)
    atr = bars[atr_col].to_numpy(float)
    vol = bars[vol_col].to_numpy(float)
    bfe = bars["bar_from_end"].to_numpy()
    dend = _day_end_index(bars)
    rows = []
    for r in events.itertuples():
        si = int(r.setup_i)
        side = float(r.side)
        de = int(dend[si])
        smax_h, smin_l = _suffix_extremes(h, l, de)
        best = None  # (entry, J, mfe, vol)
        for e in range(si + 1, de + 1):
            if bfe[e] < config.FLAT_BUFFER_BARS:
                continue
            if not (np.isfinite(atr[e]) and np.isfinite(vol[e]) and np.isfinite(o[e])):
                continue
            risk = RISK_ATR_MULT * atr[e]
            if risk <= 0:
                continue
            raw = (smax_h[e] - o[e]) if side > 0 else (o[e] - smin_l[e])
            mfe = max(0.0, raw / risk)
            J = mfe - lam * vol[e]
            if best is None or J > best[1] + 1e-12 or (
                    abs(J - best[1]) <= 1e-12 and (e < best[0] or
                    (e == best[0] and vol[e] < best[3]))):
                best = (e, J, mfe, vol[e])
        if best is None:
            continue
        e, J, mfe, v = best
        rows.append({"day": r.day, "setup_i": si, "side": side,
                     "strength": getattr(r, "strength", np.nan), "best_entry": e,
                     "best_offset": float(e - si), "oracle_mfe_r": mfe, "oracle_volpct": v})
    return pd.DataFrame(rows, columns=["day", "setup_i", "side", "strength", "best_entry",
                                       "best_offset", "oracle_mfe_r", "oracle_volpct"])
