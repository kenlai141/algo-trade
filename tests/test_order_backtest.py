"""Path-aware order backtester: fill resolution, causality, contract, economic sanity.

The engine is judged by whether it refuses to manufacture an edge: a bar spanning stop and
target must resolve to the stop, a gap through a level must fill at the open (worse), and
random entries on a flat book must net to about the round-turn cost, not to profit.
"""
import numpy as np
import pandas as pd
import pytest

from alpharesearch import config
from alpharesearch.order_backtest import order_backtest


def mk_bars(rows, day=0):
    """rows: list of (o,h,l,c). Returns a bars frame on a single trading day with a
    bar_from_end countdown and a constant ATR (1.0) so geometry is exact."""
    idx = pd.date_range("2025-01-06 06:00", periods=len(rows), freq="5min")
    arr = np.asarray(rows, dtype=float)
    df = pd.DataFrame(arr, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 0.0
    df["trading_day"] = pd.Timestamp("2025-01-06") if day == 0 else day
    df["bar_from_end"] = np.arange(len(rows) - 1, -1, -1)
    df["atr"] = 1.0
    return df


def entries_for(bars, signals, levels):
    e = pd.DataFrame(index=bars.index)
    e["signal"] = np.asarray(signals, dtype=float)
    e["level"] = np.asarray(levels, dtype=float)
    return e


def test_rejects_conflicting_target_specs():
    bars = mk_bars([(100, 101, 99, 100)])
    e = entries_for(bars, [1], [100.5])
    with pytest.raises(ValueError, match="exactly one"):
        order_backtest(bars, e, target_atr=2.0, target_price=200.0)


def test_rejects_misaligned_entries():
    bars = mk_bars([(100, 101, 99, 100), (100, 101, 99, 100)])
    e = entries_for(bars.iloc[1:], [1], [100.5])   # wrong index (missing first bar)
    with pytest.raises(ValueError):
        order_backtest(bars, e)
