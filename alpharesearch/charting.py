"""Shared Bokeh candle helpers. Pure: turns an OHLC frame into glyph columns.

Extracted from scripts/level_annotator_app.py so the level annotator and the manual
backtest app render candles identically (docs/superpowers/specs/
2026-12-10-manual-backtest-replay-design.md). No Bokeh import here.

Bars can be laid out at their clock times or one unit apart (`pos=`). The trading charts
use positions: the market sits still for weekends and the daily break, and on a datetime
axis about a third of the pixels go to drawing that nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UP, DOWN = "#26a69a", "#ef5350"
LABEL_PX = 96             # the widest label `bar_ticks` prints: "Thu 05/06 08:00" at 11px


def min_label_gap(n_bars: int, plot_px: int) -> int:
    """How many bars a label needs to be printed without colliding with its neighbour.

    A label is a fixed width in pixels and the window is `n_bars` wide in `plot_px` pixels,
    so the room a label wants is a share of the window - which is why the same label fits
    comfortably across a week of 1,400 bars and overlaps badly across 30.
    """
    return max(1, int(np.ceil(LABEL_PX * int(n_bars) / max(int(plot_px), 1))))


def candle_data(week: pd.DataFrame, pos=None) -> dict:
    """OHLC in the column layout the body (quad) and wick (segment) glyphs expect.

    Without `pos` a bar sits at its own timestamp and is five minutes wide. With it - an
    array of x positions, normally `arange(warm_i, cursor + 1)` or just `arange(n)` - every
    bar is one unit wide, so gaps cost no space and a 15m/1h/1d grid is drawn at the width
    it really occupies instead of as a 5-minute sliver. `stamp` keeps the wall-clock time
    either way, which is what the hover and the axis labels read, and `center` is the middle
    of the slot, which is where the wick belongs.
    """
    op, hi, lo, cl = (week[c].to_numpy() for c in ("open", "high", "low", "close"))
    if pos is None:
        left = week.index.to_numpy()
        half = np.timedelta64(int(2.5 * 60 * 10**6), "ns")
        center, right = left + half, left + 2 * half
    else:
        left = np.asarray(pos, dtype=float)
        center, right = left + 0.5, left + 1.0
    return {"left": left, "right": right, "center": center,
            "top": np.maximum(op, cl), "bottom": np.minimum(op, cl),
            "hi": hi, "lo": lo,
            "color": np.where(cl >= op, UP, DOWN),
            "stamp": [ts.strftime("%Y-%m-%d %H:%M") for ts in week.index],
            "open": op, "high": hi, "low": lo, "close": cl}


def bar_ticks(index: pd.DatetimeIndex, *, start: int = 0, max_labels: int = 12,
              min_gap: int = 1):
    """Where a bar-index axis should tick, and what each tick should say.

    Returns (positions, {position: label}). Positions are absolute, to match the `pos` given
    to `candle_data`, so a slice that starts at bar 300 is labelled at 300.

    Adaptive to what is on screen: three or more trading days tick once per day ("Thu 03/07");
    otherwise the bars that begin an hour ("07:00", plus the date where a day starts); and a
    view zoomed past that falls back to a fixed stride. A tick always sits on a bar that
    exists - no time is invented for a moment the market did not trade.

    `min_gap` is the width of one label in bars (see `min_label_gap`) and does the typing:
    ticks closer than that are dropped, so are days too short to be worth naming (under half
    the label room, which catches the one or two Saturday bars that sit right in front of
    Monday's open and would otherwise print over it) and ones whose label would hang off the
    edge of the canvas. `max_labels` then thins what is left, and at least one label always
    survives.
    """
    n = len(index)
    if n == 0:
        return [], {}

    def openings(times):
        moved = np.asarray(times[1:] != times[:-1]) if n > 1 else np.empty(0, bool)
        return [int(i) for i in np.flatnonzero(np.r_[True, moved])]

    def select(cand, sizes=None):
        if sizes is not None:
            # A session too short to be worth naming is not a tick - but the floor is about the
            # session, not the label. `min_gap` is how much room a label needs, and the spacing
            # pass below is what keeps labels apart; asking a session to be a whole label wide
            # starves the axis, because on a narrow canvas a 24-bar day never clears 33 bars and
            # every day in view goes at once, leaving the fallback to print a single date.
            floor = max(2, min_gap // 2)
            cand = [i for i, size in zip(cand, sizes) if size >= floor]
        spaced = []
        for i in cand:
            if not spaced or i - spaced[-1] >= min_gap:
                spaced.append(i)
        edge = min_gap // 2
        inside = [i for i in spaced if edge <= i <= n - 1 - edge] or [n // 2]
        return inside[::max(1, int(np.ceil(len(inside) / max_labels)))]

    days = index.normalize()
    day_start = openings(days)
    if len(day_start) >= 3:                        # several sessions wide: name the days
        sizes = np.diff(np.r_[day_start, n])
        sel = select(day_start, sizes)
        return ([start + i for i in sel],
                {start + i: index[i].strftime("%a %d/%m") for i in sel})

    hour_start = openings(index.floor("h"))
    sel = select(hour_start)
    if len(sel) >= 4:                              # a day or two wide: name the hours
        labels = {}
        for i in sel:
            new_day = i == 0 or days[i] != days[i - 1]
            labels[start + i] = index[i].strftime("%a %d/%m %H:%M" if new_day else "%H:%M")
        return [start + i for i in sel], labels

    sel = select(list(range(n)))                   # zoomed into one hour: every few bars
    return ([start + i for i in sel],
            {start + i: index[i].strftime("%H:%M") for i in sel})
