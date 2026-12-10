"""Manual backtest replay: candlestick bar-replayer you trade by click.

Launch:  .venv/bin/bokeh serve scripts/manual_backtest_app.py --show
Design:  docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md

The ReplaySession is the single source of truth. Every action mutates it, writes
trades.csv + session.json, then re-renders the whole view from it, so the screen can never
disagree with the disk.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import (Button, ColumnDataSource, DataRange1d, Div, HoverTool,
                          FixedTicker, Select, Span, TextInput)
from bokeh.plotting import figure

from alpharesearch import config
from alpharesearch.charting import bar_ticks, candle_data, min_label_gap, UP, DOWN
from alpharesearch.data import load_bars
from alpharesearch.manual_backtest import (MalformedTradesError, ReplaySession,
                                           load_session, load_trades,
                                           replace_session_trades, save_session)

TRADE_COLOR = "#e8b339"
EXIT_COLOR = "#555555"
X_PAD, Y_PAD = 0.02, 0.06


def build_app(bars, trades_path, session_path):
    """Create the document contents. Returns (layout, ctx); the tests poke ctx.

    The axis is in bar units, so it cannot print a clock time of its own: `FixedTicker`
    holds the ticks `_fit` picks and `major_label_overrides` says what each one is called.
    """
    fig = figure(x_range=DataRange1d(range_padding=X_PAD),
                 y_range=DataRange1d(range_padding=Y_PAD),
                 width=1180, height=560, output_backend="webgl")
    fig.xaxis[0].ticker = FixedTicker(ticks=[])
    fig.xaxis[0].major_label_overrides = {}
    bar_src = ColumnDataSource(data=candle_data(bars.iloc[:0], pos=np.arange(0)))
    bodies = fig.quad(left="left", right="right", top="top", bottom="bottom",
                      fill_color="color", line_color="color", source=bar_src, name="bodies")
    fig.segment(x0="center", y0="lo", x1="center", y1="hi", line_color="color",
                source=bar_src, name="wicks")
    fig.add_tools(HoverTool(renderers=[bodies], mode="vline", tooltips=[
        ("time", "@stamp"), ("open", "@open{0.000}"), ("high", "@high{0.000}"),
        ("low", "@low{0.000}"), ("close", "@close{0.000}")]))
    cursor = Span(dimension="height", location=None, line_color="#777",
                  line_width=1, line_dash="dotted", visible=False)
    fig.renderers.append(cursor)
    marker_src = ColumnDataSource(data={"x": [], "y": [], "marker": [], "color": []})
    fig.scatter(x="x", y="y", marker="marker", size=13, source=marker_src,
                line_color="color", fill_color="color", fill_alpha=0.9, name="markers")
    seg_src = ColumnDataSource(data={"x0": [], "x1": [], "y0": [], "y1": [], "color": []})
    fig.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=seg_src,
                line_color="color", line_width=2, name="trades")

    eq = figure(x_axis_type="datetime", width=1180, height=170,
                y_range=DataRange1d(range_padding=0.1), title="Trade equity (net, log)")
    eq_src = ColumnDataSource(data={"t": [], "equity": []})
    eq.line("t", "equity", source=eq_src, line_color="#5b8def", line_width=2)
    eq.scatter("t", "equity", source=eq_src, size=4, color="#5b8def")

    start_in = TextInput(title="Start (HKT)", value="", width=210,
                         placeholder="2025-03-03 08:00")
    tf_sel = Select(title="Timeframe", value="5m", options=list(config.MANUAL_TIMEFRAMES), width=90)
    cost_in = TextInput(title="Cost / side ($/oz)", value=f"{config.MANUAL_COST_DEFAULT}", width=140)
    load_btn = Button(label="Load / Start", button_type="success")
    step_btn = Button(label="Step \u25b6", button_type="primary")
    long_btn = Button(label="Long", button_type="success")
    short_btn = Button(label="Short", button_type="danger")
    flat_btn = Button(label="Flat", button_type="default")
    undo_btn = Button(label="Undo")
    stop_btn = Button(label="Stop session", button_type="warning")

    title = Div(text="<h3 style='margin:0'>Manual backtest replay</h3>", sizing_mode="stretch_width")
    bar_div, pos_div, stats_div, status = (Div(text="", sizing_mode="stretch_width") for _ in range(4))

    ctx = {"bars": bars, "session": None, "trades_path": str(trades_path),
           "session_path": str(session_path), "fig": fig, "cursor": cursor,
           "bar_src": bar_src, "marker_src": marker_src, "seg_src": seg_src,
           "eq_src": eq_src, "start_in": start_in, "tf_sel": tf_sel, "cost_in": cost_in,
           "buttons": {"load": load_btn, "step": step_btn, "long": long_btn,
                       "short": short_btn, "flat": flat_btn, "undo": undo_btn,
                       "stop": stop_btn},
           "bar_div": bar_div, "pos_div": pos_div, "stats_div": stats_div, "status": status}

    load_btn.on_click(lambda ev: _start(ctx))
    step_btn.on_click(lambda ev: _call(ctx, lambda s: s.step()))
    for name in ("long", "short", "flat"):
        ctx["buttons"][name].on_click(lambda ev, a=name: _call(ctx, lambda s: s.decide(a)))
    undo_btn.on_click(lambda ev: _call(ctx, lambda s: s.undo()))
    stop_btn.on_click(lambda ev: _call(ctx, lambda s: s.stop("session_end")))
    # Zooming or panning by hand changes which bars are on screen, and with them the labels.
    fig.x_range.on_change("start", lambda attr, old, new: _label_axis(ctx))
    fig.x_range.on_change("end", lambda attr, old, new: _label_axis(ctx))

    layout = column(title,
                    row(start_in, tf_sel, cost_in, load_btn),
                    row(step_btn, long_btn, short_btn, flat_btn, undo_btn, stop_btn),
                    fig, row(bar_div, pos_div, stats_div), status, eq,
                    sizing_mode="stretch_width")
    _set_enabled(ctx)
    _render(ctx)
    return layout, ctx


def _note(ctx, text):
    ctx["status"].text = f"<span style='color:#888'>{text}</span>"


def _start(ctx):
    old = ctx["session"]
    if old is not None and not old.ended:
        old.stop("session_end")            # don't silently drop an open position on restart
        _persist(ctx)
    try:
        cost = float(ctx["cost_in"].value or config.MANUAL_COST_DEFAULT)
    except ValueError:
        _note(ctx, "cost / side must be a number")
        return
    if not ctx["start_in"].value.strip():
        _note(ctx, "enter a start date, e.g. 2025-03-03 08:00")
        return
    try:
        ctx["session"] = ReplaySession(ctx["bars"], ctx["start_in"].value.strip(),
                                       cost_per_side=cost, tf=ctx["tf_sel"].value)
    except ValueError as exc:
        _note(ctx, f"can't start: {exc}")
        return
    _note(ctx, f"session started at {ctx['session'].start_ts:%Y-%m-%d %H:%M} "
               f"&middot; {ctx['tf_sel'].value}")
    _persist(ctx)
    _set_enabled(ctx)
    _render(ctx)


def _call(ctx, fn):
    s = ctx["session"]
    if s is None or s.ended:
        return
    changed = bool(fn(s))
    _persist(ctx)
    _set_enabled(ctx)
    _render(ctx)
    if not changed and not s.ended:
        _note(ctx, "no change")


def _persist(ctx):
    s = ctx["session"]
    try:
        replace_session_trades(ctx["trades_path"], s.session_id, s.trades)
        save_session(s, ctx["session_path"])
    except MalformedTradesError as exc:
        _note(ctx, f"not saved - {exc}")   # keep replaying; never overwrite a damaged file


def _label_axis(ctx):
    """Name every axis tick with the time of the bar it sits on, for the slice in view.

    A bar-index axis has no clock of its own to print, and the ticks have to follow a zoom:
    labels picked for the fitted window would crowd together once the user pans into the
    warm-up, and a window narrower than they were picked for would show none at all.
    """
    s, xr = ctx["session"], ctx["fig"].x_range
    if s is None or xr.start is None or xr.end is None:
        return
    if not (np.isfinite(xr.start) and np.isfinite(xr.end)):
        return
    lo = max(int(np.floor(xr.start)), s.warm_i)
    hi = min(int(np.ceil(xr.end)), s.cursor + 1)
    if hi <= lo:
        return
    ticks, labels = bar_ticks(s.bars.index[lo:hi], start=lo,
                              min_gap=min_label_gap(hi - lo, ctx["fig"].width))
    ax = ctx["fig"].xaxis[0]
    ax.ticker.ticks = ticks
    ax.major_label_overrides = labels


def _fit(ctx, s):
    """Frame the last `MANUAL_LOOKBACK_BARS` of what is drawn, so the newest bar sits at the
    right edge. The warm-up beyond it stays on screen, reachable by panning left."""
    n = min(config.MANUAL_LOOKBACK_BARS, len(s.plotted))
    p1 = s.cursor + 1                    # right edge of the newest bar
    p0 = p1 - n                          # `n` bars wide, one unit each
    xr, yr = ctx["fig"].x_range, ctx["fig"].y_range
    xr.start, xr.end = p0 - n * X_PAD, p1 + n * X_PAD
    win = s.plotted.iloc[-n:]
    ylo, yhi = float(win["low"].min()), float(win["high"].max())
    ypad = max((yhi - ylo) * Y_PAD, 1e-6)
    yr.start, yr.end = ylo - ypad, yhi + ypad
    _label_axis(ctx)


def _pos(s, ts):
    """Centre of the bar at `ts`, in the axis's bar units. Trades only carry timestamps."""
    return float(s.bars.index.searchsorted(ts)) + 0.5


def _markers(ctx, s):
    xs, ys, mk, cols = [], [], [], []
    x0s, x1s, y0s, y1s, sc = [], [], [], [], []
    for t in s.trades:
        up = t["side"] > 0
        xs += [_pos(s, t["entry_ts"]), _pos(s, t["exit_ts"])]
        ys += [t["entry_px"], t["exit_px"]]
        mk += ["triangle" if up else "inverted_triangle", "cross"]
        cols += [UP if up else DOWN, EXIT_COLOR]
        x0s.append(_pos(s, t["entry_ts"])); x1s.append(_pos(s, t["exit_ts"]))
        y0s.append(t["entry_px"]); y1s.append(t["exit_px"])
        sc.append(UP if up else DOWN)
    if s.open is not None:
        up = s.open["side"] > 0
        xs.append(_pos(s, s.open["entry_ts"])); ys.append(s.open["entry_px"])
        mk.append("triangle" if up else "inverted_triangle"); cols.append(UP if up else DOWN)
        x0s.append(_pos(s, s.open["entry_ts"])); x1s.append(float(s.cursor) + 0.5)
        y0s.append(s.open["entry_px"]); y1s.append(s.close); sc.append(TRADE_COLOR)
    ctx["marker_src"].data = {"x": xs, "y": ys, "marker": mk, "color": cols}
    ctx["seg_src"].data = {"x0": x0s, "x1": x1s, "y0": y0s, "y1": y1s, "color": sc}


def _render(ctx):
    s = ctx["session"]
    if s is None:
        ctx["bar_src"].data = candle_data(ctx["bars"].iloc[:0], pos=np.arange(0))
        ctx["cursor"].visible = False
        for div in (ctx["bar_div"], ctx["pos_div"], ctx["stats_div"]):
            div.text = ""
        return
    vis = s.plotted        # drawn range: the warm-up before the start, plus every revealed bar
    ctx["bar_src"].data = candle_data(vis, pos=np.arange(s.warm_i, s.cursor + 1))
    ctx["cursor"].location = s.cursor + 0.5
    ctx["cursor"].visible = True
    _markers(ctx, s)
    run, ts, cum = 0.0, [], []
    for t in s.trades:
        run += t["ret_net"]; ts.append(t["exit_ts"]); cum.append(run)
    ctx["eq_src"].data = {"t": ts, "equity": cum}
    _fit(ctx, s)
    b = s.bars.iloc[s.cursor]
    ctx["bar_div"].text = (f"<b>Bar</b><br>{s.bars.index[s.cursor]:%Y-%m-%d %H:%M}<br>"
                           f"O {b['open']:.3f} H {b['high']:.3f} "
                           f"L {b['low']:.3f} C {b['close']:.3f}")
    if s.open is None:
        pos = "FLAT"
    else:
        pos = (f"<b>{'LONG' if s.open['side'] > 0 else 'SHORT'}</b> @ "
               f"{s.open['entry_px']:.3f}<br>floating {s.floating() * 1e4:+.1f} bps")
    ctx["pos_div"].text = f"<b>Position</b><br>{pos}"
    st = s.stats()
    wr = "—" if st["n_trades"] == 0 else f"{st['win_rate'] * 100:.1f}%"
    ctx["stats_div"].text = (
        f"<b>Stats</b><br>trades {st['n_trades']} &middot; win <b>{wr}</b><br>"
        f"net {st['net_bps']:+.1f} bps &middot; PF {_fmt(st['profit_factor'])}<br>"
        f"avg win {_fmt(st['avg_win_bps'])} / loss {_fmt(st['avg_loss_bps'])} bps<br>"
        f"max DD {st['max_drawdown']:.4f} &middot; ${st['total_usd_1lot']:+.2f}/lot")
    if s.ended:
        _note(ctx, "session ended")


def _fmt(v):
    return "—" if v != v else f"{v:.2f}"      # NaN -> em dash


def _set_enabled(ctx):
    s = ctx["session"]
    live = s is not None and not s.ended
    for name in ("step", "long", "short", "flat", "undo", "stop"):
        ctx["buttons"][name].disabled = not live


def init(doc, bars=None, trades_path=None, session_path=None):
    """Build the app onto `doc`. Returns ctx. Resumes an unfinished session if present."""
    bars = load_bars() if bars is None else bars
    trades_path = config.MANUAL_TRADES_PATH if trades_path is None else trades_path
    session_path = config.MANUAL_SESSION_PATH if session_path is None else session_path
    doc.title = "Manual backtest replay"
    layout, ctx = build_app(bars, trades_path, session_path)
    doc.add_root(layout)
    state = load_session(session_path)
    if state and not state.get("ended") and state.get("session_id"):
        trades = load_trades(trades_path)
        mine = trades[trades["session_id"] == state["session_id"]]
        ctx["session"] = ReplaySession.restore(bars, state, mine.to_dict("records"))
        _note(ctx, f"resumed session {state['session_id']} at cursor {state['cursor']}")
        _set_enabled(ctx)
        _render(ctx)
    return ctx


# `bokeh serve` gives the document a session context; a plain import (the tests) does
# not. Without this guard, importing the module would read the 6 MB price CSV.
_doc = curdoc()
if _doc.session_context is not None:
    init(_doc)
