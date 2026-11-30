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


def _resolve_geometry(side, fill, a, stop_atr, stop_price,
                      target_atr, target_price, rr_target):
    """Stop/target price and initial risk R for a position filled at `fill`.

    The ATR `a` is the entry bar's value only: the risk width is frozen at entry and never
    recomputed on later bars, so the trade cannot be resized by information it didn't have.
    """
    if stop_price is not None:
        stop = float(stop_price)
    else:
        stop = fill - side * float(stop_atr) * a
    risk = abs(fill - stop)
    if target_price is not None:
        target = float(target_price)
    elif rr_target is not None:
        target = fill + side * float(rr_target) * risk
    else:
        target = fill + side * float(target_atr) * a
    return stop, target, risk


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
    if stop_price is not None and stop_atr is not None:
        raise ValueError("pass exactly one of stop_atr / stop_price")
    n_tgt = sum(x is not None for x in (target_atr, target_price, rr_target))
    if n_tgt > 1:
        raise ValueError("pass exactly one of target_atr / target_price / rr_target")
    if n_tgt == 0:
        target_atr = config.ORDER_TARGET_ATR
    if max_hold_bars is None:
        max_hold_bars = config.ORDER_MAX_HOLD_BARS

    # ---- index integrity: a misaligned frame must raise, not flatten the book ----
    sig = _align("entries.signal", entries["signal"], idx).fillna(0).to_numpy(float)
    lvl = _align("entries.level", entries["level"], idx).to_numpy(float)
    o = _align("open", bars["open"], idx).to_numpy(float)
    h = _align("high", bars["high"], idx).to_numpy(float)
    l = _align("low", bars["low"], idx).to_numpy(float)
    c = _align("close", bars["close"], idx).to_numpy(float)
    bfe = _align("bar_from_end", bars["bar_from_end"], idx).to_numpy()
    td = _align("trading_day", bars["trading_day"], idx)
    if atr is None:
        # honor a caller-provided ATR column (tests pin it to a constant so geometry is
        # exact and free of the 14-bar Wilder warm-up); otherwise compute a causal ATR
        atr = bars["atr"] if "atr" in bars.columns else M.atr(bars)
    a = _align("atr", atr, idx).to_numpy(float)

    n = len(idx)
    trades = []
    pos = np.zeros(n)
    pnl_g = np.zeros(n)
    cost_arr = np.zeros(n)

    def record(pp, j, exit_px, reason):
        side, entry, ei, risk = pp["side"], pp["entry"], pp["entry_i"], pp["risk"]
        exit_px = float(exit_px)
        gross = side * float(np.log(exit_px / entry))
        cost = cost_per_side / entry + cost_per_side / exit_px
        r_mult = (side * (exit_px - entry) - 2 * cost_per_side) / risk if risk > 0 else np.nan
        trades.append({"entry_ts": idx[ei], "exit_ts": idx[j], "side": side,
                       "entry_px": entry, "exit_px": exit_px, "bars_held": j - ei + 1,
                       "exit_reason": reason, "ret_gross": gross, "cost": cost,
                       "ret_net": gross - cost, "r_multiple": r_mult})
        # mark-to-market attribution that telescopes to the trade's fill-price gross, so
        # summing the path over a trade reproduces the trade table exactly
        if j > ei:
            pnl_g[ei] += side * float(np.log(c[ei] / entry))
            for k in range(ei + 1, j):
                pnl_g[k] += side * float(np.log(c[k] / c[k - 1]))
            pnl_g[j] += side * float(np.log(exit_px / c[j - 1]))
        else:
            pnl_g[ei] += gross
        cost_arr[ei] += cost_per_side / entry
        cost_arr[j] += cost_per_side / exit_px
        pos[ei:j + 1] = side

    open_pos = None
    for i in range(n):
        if open_pos is not None:
            pp = open_pos
            side = pp["side"]
            exit_px = None
            reason = None
            if side > 0:
                if l[i] <= pp["stop"]:
                    exit_px, reason = min(pp["stop"], o[i]), "stop"   # gap-through fills at open
                elif h[i] >= pp["target"]:
                    exit_px, reason = pp["target"], "target"
            else:
                if h[i] >= pp["stop"]:
                    exit_px, reason = max(pp["stop"], o[i]), "stop"
                elif l[i] <= pp["target"]:
                    exit_px, reason = pp["target"], "target"
            if exit_px is None:
                bars_held = i - pp["entry_i"] + 1   # inclusive of the entry bar
                if bfe[i] < flat_buffer:
                    exit_px, reason = c[i], "flat_close"
                elif bars_held >= max_hold_bars:
                    exit_px, reason = c[i], "time"
                elif bfe[i] == 0:
                    exit_px, reason = c[i], "eod"
            if exit_px is not None:
                record(pp, i, exit_px, reason)
                open_pos = None
                continue
            pos[i] = side
            continue

        s = sig[i]
        if s == 0 or np.isnan(lvl[i]) or np.isnan(a[i]):
            continue
        if s < 0 and not allow_short:
            continue
        # No new entry inside the flat window, and never on the session's closing bar.
        # config documents FLAT_BUFFER as a no-new-entries rule, so an order there is
        # skipped rather than traded into a phantom same-bar round trip. The bfe==0 floor
        # is separate: it holds even when flat_buffer==0, so a fresh order can never open a
        # position that would be carried past the day boundary (the flat-at-close mandate).
        if bfe[i] < flat_buffer or bfe[i] == 0:
            continue
        side = 1.0 if s > 0 else -1.0
        level = lvl[i]
        filled = (h[i] >= level) if side > 0 else (l[i] <= level)
        if not filled:
            continue
        entry_px = max(level, o[i]) if side > 0 else min(level, o[i])
        stop, target, risk = _resolve_geometry(side, entry_px, a[i],
                                               stop_atr, stop_price,
                                               target_atr, target_price, rr_target)
        pp = {"side": side, "entry": entry_px, "stop": stop, "target": target,
              "risk": risk, "entry_i": i}
        # same-bar worst-case resolution on the entry bar: the stop is checked before the
        # target, so a bar that both triggers and stops out books the loss, not the upside
        if side > 0:
            if l[i] <= stop:
                record(pp, i, stop, "stop"); continue
            if h[i] >= target:
                record(pp, i, target, "target"); continue
        else:
            if h[i] >= stop:
                record(pp, i, stop, "stop"); continue
            if l[i] <= target:
                record(pp, i, target, "target"); continue
        open_pos = pp
        pos[i] = side

    if open_pos is not None:               # trailing flush: never cross the sample end
        record(open_pos, n - 1, c[n - 1], "eod")

    path = pd.DataFrame(index=idx)
    path["pos"] = pos
    path["ret"] = np.log(pd.Series(c, index=idx)).diff().fillna(0.0)
    path["pnl_gross"] = pnl_g
    path["cost"] = cost_arr
    path["pnl_net"] = pnl_g - cost_arr
    path["equity_net"] = path["pnl_net"].cumsum()
    path["is_trade"] = (pos != 0).astype(float)
    path["turnover"] = np.abs(np.diff(pos, prepend=0.0))

    tdf = pd.DataFrame(trades)
    net = path["pnl_net"]
    win = float((tdf["ret_net"] > 0).mean()) if len(tdf) else np.nan
    dd, _, _ = max_drawdown(path["equity_net"])
    stats = {
        "n_trades": int(len(tdf)),
        "win_rate": round(win, 3),
        "avg_trade_net_bps": round(float(tdf["ret_net"].mean() * 1e4), 2) if len(tdf) else np.nan,
        "avg_r_multiple": round(float(tdf["r_multiple"].mean()), 3) if len(tdf) else np.nan,
        "net_sharpe": round(sharpe(net, config.SHARPE_ANNUAL_BARS), 2),
        "max_drawdown": round(float(dd), 4),
        "turnover_per_day": round(turnover_per_day(path["pos"], td), 2),
    }
    return {"trades": tdf, "path": path, "stats": stats}
