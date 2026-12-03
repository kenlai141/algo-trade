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


def find_pools(bars, *, k=PIVOT_K, tau_atr=TAU_ATR, atr_n=ATR_N_TOL,
               lookback=CLUSTER_LOOKBACK):
    """Per-bar standing equal-high / equal-low liquidity pools from confirmed swings.
    A pool is the last two same-side pivots (by pivot index) that are (a) confirmed by
    bar t (pivot_index + k <= t), (b) within `lookback` bars of t, and (c) within
    `tau_atr * ATR(atr_n)` of each other. Level = max (highs, resistance) / min (lows,
    support). Strictly causal: only pivots whose confirmation bar is <= t are visible.
    Returns (pool_high, pool_low) float arrays, NaN where no pool stands."""
    import bisect
    n = len(bars)
    sw = M.swings(bars, k)
    h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float)
    a = M.atr(bars, atr_n).to_numpy(float)
    mh = sw["swing_high_mark"].to_numpy(float)
    ml = sw["swing_low_mark"].to_numpy(float)

    def arrays(mark, prices):
        idx = np.nonzero(mark == 1.0)[0]                 # pivot bars (marks are NaN in trailing k)
        return idx.astype(np.int64), prices[idx]

    idx_h, px_h = arrays(mh, h)
    idx_l, px_l = arrays(ml, l)
    pool_high = np.full(n, np.nan)
    pool_low = np.full(n, np.nan)

    def scan(idx, px, pool, extreme):
        for t in range(n):
            at = a[t]
            if not np.isfinite(at) or at <= 0:
                continue
            hi = bisect.bisect_right(idx, t - k)         # pivots confirmed by t
            lo = bisect.bisect_left(idx, t - lookback)   # pivots still in the window
            if hi - lo < 2:
                continue
            w = px[lo:hi]                                # oldest -> newest confirmed, fresh
            if abs(w[-1] - w[-2]) <= tau_atr * at:
                pool[t] = extreme(w[-1], w[-2])

    scan(idx_h, px_h, pool_high, max)
    scan(idx_l, px_l, pool_low, min)
    return pool_high, pool_low


def find_sweeps(bars, pool_high, pool_low):
    """Sweep-and-reclaim events. High pool: high[t] > pool_high[t] AND close[t+1] <
    pool_high[t] -> fade SHORT (side=-1). Low pool mirrors -> fade LONG (side=+1).
    Entry at open[t+2]; require t+2 in the same trading day and outside FLAT_BUFFER_BARS.
    One event per side per (rounded pool level, day): the first only. Strict pierce.
    Columns: day, sweep_i, confirm_i, entry_i, side, pool_level."""
    n = len(bars)
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    day = bars["trading_day"].to_numpy()
    bfe = bars["bar_from_end"].to_numpy()
    rows, seen = [], set()
    for t in range(1, n - 2):
        ok_entry = (day[t + 2] == day[t]) and (bfe[t + 2] >= config.FLAT_BUFFER_BARS)
        if not ok_entry:
            continue
        ph = pool_high[t]
        if np.isfinite(ph) and h[t] > ph and c[t + 1] < ph:
            key = (day[t], "h", round(float(ph), 1))
            if key not in seen:
                seen.add(key)
                rows.append({"day": day[t], "sweep_i": t, "confirm_i": t + 1,
                             "entry_i": t + 2, "side": -1.0, "pool_level": float(ph)})
        pl = pool_low[t]
        if np.isfinite(pl) and l[t] < pl and c[t + 1] > pl:
            key = (day[t], "l", round(float(pl), 1))
            if key not in seen:
                seen.add(key)
                rows.append({"day": day[t], "sweep_i": t, "confirm_i": t + 1,
                             "entry_i": t + 2, "side": 1.0, "pool_level": float(pl)})
    cols = ["day", "sweep_i", "confirm_i", "entry_i", "side", "pool_level"]
    return pd.DataFrame(rows, columns=cols)
def walk_sweep_trades(bars, events, *, k, direction="fade", cost_mult=1.0):
    """Resolve each event to one fixed-bracket round trip. Entry at open[entry_i];
    1R = RISK_ATR_MULT * ATR(300) frozen at the entry bar; stop = fill - side*R;
    target = fill + side*k*R; stop checked before target each bar (worst case); flat at
    the entry bar's trading-day end. direction 'join' mirrors side (C1 inversion); the
    bracket is symmetric so no separate stop branch is needed. Returns one row per trade."""
    if direction not in ("fade", "join"):
        raise ValueError("direction must be 'fade' or 'join'")
    n = len(bars)
    o, h, l, c = (bars[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    atr = bars["atr300"].to_numpy(float)
    bfe = bars["bar_from_end"].to_numpy()
    cps = config.COST_PER_SIDE * cost_mult
    day_last = _day_last_index(bars)

    trades = []
    for r in events.itertuples():
        ei = int(r.entry_i)
        orig_side = float(r.side)
        side = orig_side if direction == "fade" else -orig_side
        if ei >= n or not np.isfinite(atr[ei]) or bfe[ei] < config.FLAT_BUFFER_BARS:
            continue
        fill = o[ei]
        risk = RISK_ATR_MULT * atr[ei]
        if not np.isfinite(fill) or fill <= 0 or not np.isfinite(risk) or risk <= 0:
            continue
        stop = fill - side * risk
        target = fill + side * k * risk
        hi = min(int(day_last[ei]), n - 1)
        exit_i = exit_px = reason = None
        for j in range(ei, hi + 1):
            if side > 0:
                if l[j] <= stop:
                    exit_i, exit_px, reason = j, min(stop, o[j]), "stop"
                elif h[j] >= target:
                    exit_i, exit_px, reason = j, target, "target"
            else:
                if h[j] >= stop:
                    exit_i, exit_px, reason = j, max(stop, o[j]), "stop"
                elif l[j] <= target:
                    exit_i, exit_px, reason = j, target, "target"
            if exit_i is not None:
                break
        if exit_i is None:
            exit_i, exit_px, reason = hi, c[hi], "flat_close"
        gross = side * float(np.log(exit_px / fill))
        cost = cps / fill + cps / exit_px
        r_mult = (side * (exit_px - fill) - 2 * cps) / risk
        trades.append({"entry_i": ei, "side": orig_side, "trade_side": side,
                       "entry_px": fill, "stop_px": stop, "target_px": target,
                       "exit_i": exit_i, "exit_px": float(exit_px), "exit_reason": reason,
                       "hold_bars": exit_i - ei, "ret_net": gross - cost, "r_multiple": r_mult})
    cols = ["entry_i", "side", "trade_side", "entry_px", "stop_px", "target_px",
            "exit_i", "exit_px", "exit_reason", "hold_bars", "ret_net", "r_multiple"]
    return pd.DataFrame(trades, columns=cols)
def contest_hit(bars, *a, **kw): raise NotImplementedError
def control_entries(bars, *a, **kw): raise NotImplementedError
def stage1(bars, *a, **kw): raise NotImplementedError
def run(bars=None, cost_mult=1.0): raise NotImplementedError
