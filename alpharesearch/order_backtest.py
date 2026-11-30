"""Path-aware order-based intraday backtest (stop/limit entries, stops, targets).

Distinct from evaluation.backtest(), which is vectorized on close-to-close returns and
cannot express a level-triggered order or an intra-bar stop/target resolution. This engine
walks bars once and resolves fills under a deliberate WORST-CASE rule: when a bar spans
both the stop and the target the stop is assumed hit first, and a gap through a level fills
at the bar open rather than the level price. Results are a lower bound on viability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from . import market_structure as M
from .evaluation import _align, sharpe, max_drawdown, turnover_per_day


def order_backtest(bars, entries, *, stop_atr=None, stop_price=None,
                   target_atr=None, target_price=None, rr_target=None,
                   max_hold_bars=None, cost_per_side=config.COST_PER_SIDE,
                   flat_buffer=config.FLAT_BUFFER_BARS, allow_short=False,
                   atr=None):
    """Backtest level-triggered orders. Returns {'trades','path','stats'}."""
    idx = bars.index
    # ---- geometry resolution (defaults live in config, not the signature) ----
    if stop_price is None and stop_atr is None:
        stop_atr = config.ORDER_STOP_ATR
    n_tgt = sum(x is not None for x in (target_atr, target_price, rr_target))
    if n_tgt > 1:
        raise ValueError("pass exactly one of target_atr / target_price / rr_target")
    if n_tgt == 0:
        target_atr = config.ORDER_TARGET_ATR
    if max_hold_bars is None:
        max_hold_bars = config.ORDER_MAX_HOLD_BARS

    # ---- index integrity: a misaligned frame must raise, not flatten the book ----
    _align("open", bars["open"], idx)          # validates bars are on their own index
    _align("entries.signal", entries["signal"], idx)
    _align("entries.level", entries["level"], idx)
    raise NotImplementedError  # engine filled in Task 2
