"""Asia prior-day breakout fade -> EMA100 path-aware event study (XAUUSD M5).

Spec: docs/superpowers/specs/2026-12-02-asia-breakout-fade-ema100-design.md

Hypothesis: during the Asia session, the first bar to CLOSE beyond the previous trading
day's high/low reverses toward a 100-period EMA of the M5 close. We fade that break
(short the up-break, long the down-break), enter at open[t+1], target the dynamic EMA100
touch, stop at the breakout bar's extreme, hold same-day-flat. Gated behind two matched
controls (non-Asia placebo C1, join-vs-fade inversion C2) per the repo's standing rule.

Returns DataFrames (not just prints) so a notebook renders the exact objects this checker
used; mirrors scripts/ema250_regime_study.py. This module owns the walker and controls; the
reusable statistics live in alpharesearch.evaluation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpharesearch import config  # noqa: E402
from alpharesearch import data as D  # noqa: E402
from alpharesearch import evaluation as E  # noqa: E402
from alpharesearch import market_structure as M  # noqa: E402

EMA_SPAN = 100


def load_frames() -> pd.DataFrame:
    """The prepared bars frame (OHLC + trading_day + session + bar ordinals), read from
    cache when present else rebuilt. Deterministic and covered by the data leak tests."""
    p = Path(config.CACHE_DIR)
    if (p / "bars.parquet").exists():
        bars = pd.read_parquet(p / "bars.parquet").set_index("datetime").sort_index()
    else:
        bars = D.prepare()
    return bars


def add_prev_day_levels(bars: pd.DataFrame) -> pd.DataFrame:
    """Attach the *previous* trading day's high/low to every bar via groupby-shift. Causal:
    a day only ever sees the day before it, never its own or any future extreme."""
    out = bars.copy()
    g = out.groupby("trading_day", sort=True)
    # per-day extremes shifted by one day, then mapped back onto every bar of that day
    dh = g["high"].max().shift(1)
    dl = g["low"].min().shift(1)
    out["prev_high"] = out["trading_day"].map(dh)
    out["prev_low"] = out["trading_day"].map(dl)
    return out


def add_ema100(bars: pd.DataFrame, span: int = EMA_SPAN) -> pd.DataFrame:
    """M5 EMA of the close, span=100, adjust=False (a pure forward recursion -> causal)."""
    out = bars.copy()
    out["ema100"] = out["close"].ewm(span=span, adjust=False).mean()
    return out
