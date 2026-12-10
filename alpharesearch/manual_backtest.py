"""Manual bar-replay backtest: a discretionary decision state machine + trade stats.

Pure logic for scripts/manual_backtest_app.py. No Bokeh import, so every rule below is
unit-testable without a server. Spec:
docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md

The one invariant: a session may read bars from its start up to the cursor and nothing
beyond, and every fill is close[cursor]. That is what makes a manual replay honest.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import aggregate
from .evaluation import max_drawdown


class MalformedTradesError(ValueError):
    """The trades CSV cannot be trusted; callers must not overwrite it."""


def resolve_timeframe(bars: pd.DataFrame, tf: str) -> pd.DataFrame:
    rule = config.MANUAL_TIMEFRAMES[tf]
    return bars if rule is None else aggregate(bars, rule)


def resolve_start(bars: pd.DataFrame, start) -> int:
    """Positional index of the first bar at/after `start` (naive HKT wall clock)."""
    ts = pd.to_datetime(start)                       # raises ValueError on junk input
    if len(bars) == 0:
        raise ValueError("no bars to start from")
    if ts < bars.index[0] or ts > bars.index[-1]:
        raise ValueError(f"{ts} is outside the data range "
                         f"[{bars.index[0]}, {bars.index[-1]}]")
    i = int(bars.index.searchsorted(ts, side="left"))
    return min(i, len(bars) - 1)


TRADE_COLUMNS = ["session_id", "cost_per_side", "entry_ts", "exit_ts", "side",
                 "entry_px", "exit_px", "bars_held", "exit_reason",
                 "ret_gross", "cost", "ret_net", "pnl_price", "pnl_usd_1lot"]


def _make_trade(session_id, cost_per_side, side, entry_i, exit_i, bars, reason):
    """One closed round trip. Mirrors order_backtest.record's return/cost definitions."""
    entry_px = float(bars["close"].iloc[entry_i])
    exit_px = float(bars["close"].iloc[exit_i])
    ret_gross = side * float(np.log(exit_px / entry_px))
    cost = cost_per_side / entry_px + cost_per_side / exit_px
    pnl_price = side * (exit_px - entry_px)
    pnl_usd = pnl_price * config.CONTRACT_OZ - 2 * cost_per_side * config.CONTRACT_OZ
    return {"session_id": session_id, "cost_per_side": cost_per_side,
            "entry_ts": bars.index[entry_i], "exit_ts": bars.index[exit_i],
            "side": int(side), "entry_px": entry_px, "exit_px": exit_px,
            "bars_held": int(exit_i - entry_i), "exit_reason": reason,
            "ret_gross": ret_gross, "cost": cost, "ret_net": ret_gross - cost,
            "pnl_price": pnl_price, "pnl_usd_1lot": pnl_usd}


def summarize(trades) -> dict:
    """Session statistics over CLOSED trades, in the same log-return space as the studies."""
    t = pd.DataFrame(list(trades))
    if t.empty:
        return {"n_trades": 0, "win_rate": float("nan"), "net_bps": 0.0,
                "avg_trade_net_bps": float("nan"), "avg_win_bps": float("nan"),
                "avg_loss_bps": float("nan"), "profit_factor": float("nan"),
                "max_drawdown": 0.0, "total_usd_1lot": 0.0}
    net = t["ret_net"].to_numpy(float)
    wins, losses = net[net > 0], net[net <= 0]
    dd, _, _ = max_drawdown(pd.Series(np.cumsum(net))) if len(net) >= 2 else (0.0, None, None)
    bps = lambda a: float(np.mean(a) * 1e4) if a.size else float("nan")
    if losses.size == 0:
        pf = float("nan")
    else:
        pf = float(wins.sum()) / abs(float(losses.sum()))
    return {"n_trades": int(len(net)), "win_rate": float((net > 0).mean()),
            "net_bps": float(net.sum() * 1e4), "avg_trade_net_bps": bps(net),
            "avg_win_bps": bps(wins), "avg_loss_bps": bps(losses),
            "profit_factor": pf, "max_drawdown": float(dd),
            "total_usd_1lot": float(t["pnl_usd_1lot"].sum())}
