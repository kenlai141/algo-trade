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
