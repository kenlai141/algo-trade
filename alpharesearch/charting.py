"""Shared Bokeh candle helpers. Pure: turns an OHLC frame into glyph columns.

Extracted from scripts/level_annotator_app.py so the level annotator and the manual
backtest app render candles identically (docs/superpowers/specs/
2026-12-10-manual-backtest-replay-design.md). No Bokeh import here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UP, DOWN = "#26a69a", "#ef5350"


def candle_data(week: pd.DataFrame) -> dict:
    """OHLC in the column layout the body (quad) and wick (segment) glyphs expect."""
    t = week.index.to_numpy()
    op, hi, lo, cl = (week[c].to_numpy() for c in ("open", "high", "low", "close"))
    return {"left": t, "right": t + np.timedelta64(5 * 60 * 10**6, "ns"),
            "top": np.maximum(op, cl), "bottom": np.minimum(op, cl),
            "hi": hi, "lo": lo,
            "color": np.where(cl >= op, UP, DOWN),
            "stamp": [ts.strftime("%Y-%m-%d %H:%M") for ts in week.index],
            "open": op, "high": hi, "low": lo, "close": cl}
