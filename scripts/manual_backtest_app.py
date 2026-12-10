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
                          FixedTicker, Range1d, Select, Span, TextInput)
from bokeh.plotting import figure

from alpharesearch import config, indicators as ind
from alpharesearch.charting import bar_ticks, candle_data, min_label_gap, UP, DOWN
from alpharesearch.data import load_bars
from alpharesearch.manual_backtest import (MalformedTradesError, ReplaySession,
                                           load_session, load_trades,
                                           replace_session_trades, save_session)

TRADE_COLOR = "#e8b339"
EXIT_COLOR = "#555555"
X_PAD, Y_PAD = 0.02, 0.06
PRICE_H, PANE_H, PRICE_MIN_H = 560, 150, 280


def build_app(bars, trades_path, session_path, indicators_path):
    """Create the document contents. Returns (layout, ctx); the tests poke ctx.

    The axis is in bar units, so it cannot print a clock time of its own: `FixedTicker`
    holds the ticks `_fit` picks and `major_label_overrides` says what each one is called.
    """
    fig = figure(x_range=DataRange1d(range_padding=X_PAD),
                 y_range=DataRange1d(range_padding=Y_PAD),
                 width=1180, height=PRICE_H, output_backend="webgl")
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

    # One x_range object shared with the price chart: the curve, the panes and the candles pan
    # and zoom together with no callback. The y range stays its own, so the whole run's
    # high-water mark is still readable however tightly the price chart is zoomed.
    #
    # No tools and no toolbar, because the shared range makes every gesture here a gesture on
    # the price chart: a wheel over the curve would zoom the candles and a Reset would re-frame
    # the session. Its x axis is hidden but keeps the price chart's ticker, so the grid lines
    # fall on the labelled bars instead of round numbers of its own choosing.
    eq = figure(x_range=fig.x_range, width=1180, height=170, tools=[], toolbar_location=None,
                y_range=DataRange1d(range_padding=0.1), title="Cumulative net return (bps)")
    eq.xaxis[0].visible = False
    eq.xaxis[0].ticker = fig.xaxis[0].ticker
    eq_src = ColumnDataSource(data={"x": [], "equity": []})
    eq.line("x", "equity", source=eq_src, line_color="#5b8def", line_width=2)
    eq.scatter("x", "equity", source=eq_src, size=4, color="#5b8def")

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

    # Indicators: the settings list is the truth, renderers are derived from it.
    # An empty registry is a state and not a crash: the page still has to open with nothing to
    # add, because the registry is meant to be edited and this line used to index into it.
    options = [i.label for i in ind.listing()]
    ind_sel = Select(title="Indicator", value=options[0] if options else "",
                     options=options, width=140)
    ind_add = Button(label="Add", button_type="primary")
    ind_param_box = column(sizing_mode="stretch_width")   # param inputs for the Add row
    ind_list_box = column(sizing_mode="stretch_width")    # one row per active indicator
    ind_pane_box = column(sizing_mode="stretch_width")    # pane figures, stacked downward

    ctx = {"bars": bars, "session": None, "trades_path": str(trades_path),
           "session_path": str(session_path), "fig": fig, "cursor": cursor,
           "bar_src": bar_src, "marker_src": marker_src, "seg_src": seg_src,
           "eq": eq, "eq_src": eq_src, "start_in": start_in, "tf_sel": tf_sel, "cost_in": cost_in,
           "ind_sel": ind_sel, "ind_add": ind_add, "ind_inputs": {},
           "ind_param_box": ind_param_box, "ind_list_box": ind_list_box,
           "pane_box": ind_pane_box, "indicators": [],
           "indicators_path": str(indicators_path),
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
    ind_sel.on_change("value", lambda attr, old, new: _sync_ind_param_inputs(ctx))
    ind_add.on_click(lambda ev: _add_indicator(ctx))
    _sync_ind_param_inputs(ctx)
    ind_add.disabled = not options
    # Zooming or panning by hand changes which bars are on screen, and with them the labels.
    fig.x_range.on_change("start", lambda attr, old, new: _label_axis(ctx))
    fig.x_range.on_change("end", lambda attr, old, new: _label_axis(ctx))
    # A label's room is measured against the canvas, and `sizing_mode="stretch_width"` replaces
    # the nominal width with the one the browser measured, so a resize changes the answer too.
    fig.on_change("width", lambda attr, old, new: _label_axis(ctx))

    layout = column(title,
                    row(start_in, tf_sel, cost_in, load_btn),
                    row(step_btn, long_btn, short_btn, flat_btn, undo_btn, stop_btn),
                    row(ind_sel, ind_param_box, ind_add), ind_list_box,
                    fig, ind_pane_box, row(bar_div, pos_div, stats_div), status, eq,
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


def _ind_by_label(label):
    return next(i for i in ind.listing() if i.label == label)


def _sync_ind_param_inputs(ctx):
    """Rebuild the Add-row inputs from the selected indicator's own params.

    This is the seam that lets a three-parameter indicator appear later without the app
    knowing it exists: the row is generated from the registry, not written out.
    """
    if not ctx["ind_sel"].options:
        ctx["ind_inputs"] = {}
        ctx["ind_param_box"].children = []
        return
    spec = _ind_by_label(ctx["ind_sel"].value)
    ctx["ind_inputs"] = {p.name: TextInput(title=p.label, value=f"{p.default:g}", width=90)
                         for p in spec.params}
    ctx["ind_param_box"].children = list(ctx["ind_inputs"].values())


def _raw_params(ctx):
    return {name: box.value for name, box in ctx["ind_inputs"].items()}


def _draw_indicators(ctx):
    """Push current values into the existing sources. Never creates or destroys anything."""
    s = ctx["session"]
    for item in ctx["indicators"]:
        if s is None:
            item["src"].data = {"x": np.arange(0), **{n: [] for n in item["names"]}}
            continue
        item["src"].data = ind.render_frame(
            s.bars, ind.get(item["id"]), item["params"], s.warm_i, s.cursor)


def _add_indicator(ctx):
    if not ctx["ind_sel"].options:
        _note(ctx, "no indicators registered")
        return
    spec = _ind_by_label(ctx["ind_sel"].value)
    try:
        params = ind.parse_params(spec, _raw_params(ctx))
    except ValueError as exc:
        _note(ctx, f"{spec.label}: {exc}")
        return
    ctx["indicators"].append({"id": spec.id, "params": params})
    _sync_indicators(ctx)


def _overlay(ctx, spec, item):
    """One line per declared series, all on the price chart, in the instance's block of colours.

    `item["colours"]` is allocated once in `_sync_indicators`, one palette entry per line drawn
    before it: a two-series instance takes two, so the instance behind it starts after them
    instead of starting on the second one, and the row's swatch shows the same list.
    """
    src = ColumnDataSource(data={"x": np.arange(0)})
    item["names"] = spec.series
    item["src"] = src
    for j, name in enumerate(spec.series):
        ctx["fig"].line(x="x", y=name, source=src, name="indicator",
                        line_color=item["colours"][j],
                        line_width=1.6)
    return src


def _pane(ctx, spec, item):
    """A pane-type indicator gets its own figure, stacked under the price chart.

    `x_range` is the price chart's object, not a copy, so a pan or a zoom moves the candles,
    every pane and the equity curve together with no callback to keep them in step.

    A declared `y_range` becomes a fixed `Range1d`: an oscillator read against whatever happens
    to be in view is not the same measurement. `guides` are the levels that give that scale its
    meaning, and they go under the line. The x axis is switched off because the price chart
    already prints the time of every bar these panes are aligned to - and it keeps the price
    chart's ticker rather than its own, so the grid lines stand on those same bars instead of
    drawing a second, unrelated set of them. No tools either: the range object is shared, so a
    wheel or a Reset on a pane is a wheel or a Reset on the candles, reached from a toolbar the
    price chart already has.
    """
    y_range = (Range1d(*spec.y_range) if spec.y_range
               else DataRange1d(range_padding=Y_PAD))
    pane = figure(x_range=ctx["fig"].x_range, y_range=y_range, tools=[], toolbar_location=None,
                  width=1180, height=PANE_H, output_backend="webgl")
    pane.xaxis[0].visible = False
    pane.xaxis[0].ticker = ctx["fig"].xaxis[0].ticker
    for level in spec.guides:
        pane.renderers.append(Span(dimension="width", location=float(level),
                                   line_color="#888888", line_width=1,
                                   line_dash="dashed", name="guide"))
    src = ColumnDataSource(data={"x": np.arange(0)})
    item["names"] = spec.series
    item["src"] = src
    item["pane"] = pane
    for j, name in enumerate(spec.series):
        pane.line(x="x", y=name, source=src, name="indicator",
                  line_color=item["colours"][j], line_width=1.6)
    return pane


def _resize(ctx):
    """Give each pane height out of the price chart, but never past the floor: a long stack
    should make the page scroll, not turn the candles into a sliver."""
    ctx["fig"].height = max(PRICE_MIN_H,
                            PRICE_H - PANE_H * len(ctx["pane_box"].children))


def _ind_tag(spec, item):
    vals = " ".join(f"{item['params'][p.name]:g}" for p in spec.params)
    return f"<b>{spec.label}</b> {vals}"


def _indicator_rows(ctx):
    """One row per instance: colour, name, one box per parameter, a remove button.

    The boxes are generated from the registry, exactly like the Add row, which is what lets a
    three-parameter indicator arrive later with no change here. A retune refreshes only the
    label Div rather than rebuilding the row, so the box under the user's caret survives.
    """
    rows = []
    for item in ctx["indicators"]:
        spec = ind.get(item["id"])
        item["tag_div"] = Div(text=_ind_tag(spec, item), width=140)
        item["inputs"] = {}
        for p in spec.params:
            box = TextInput(title=p.label, value=f"{item['params'][p.name]:g}", width=90)
            box.on_change("value", lambda attr, old, new, it=item: _retune(ctx, it))
            item["inputs"][p.name] = box
        remove = Button(label="\u00d7", width=44)
        remove.on_click(lambda ev, it=item: _remove_indicator(ctx, it))
        swatch = Div(text="".join(f'<span style="background:{c};padding:0 9px">&nbsp;</span>'
                                  for c in item["colours"]), width=32)
        rows.append(row(swatch, item["tag_div"], *item["inputs"].values(), remove))
    ctx["ind_list_box"].children = rows


def _retune(ctx, item):
    """Re-read one row. Values only: the renderer keeps its place, its colour and the zoom."""
    spec = ind.get(item["id"])
    try:
        params = ind.parse_params(spec, {n: b.value for n, b in item["inputs"].items()})
    except ValueError as exc:
        _note(ctx, f"{spec.label}: {exc}")
        return
    item["params"] = params
    item["tag_div"].text = _ind_tag(spec, item)
    _draw_indicators(ctx)
    _persist_indicators(ctx)


def _remove_indicator(ctx, item):
    """Drop this instance and rebuild the rest, because each one's colours are the block of the
    palette left after the instances above it."""
    ctx["indicators"] = [i for i in ctx["indicators"] if i is not item]
    _sync_indicators(ctx)


def _restore_indicators(ctx):
    """Rebuild the saved list at load, and write nothing.

    A damaged preference file must not stand between the user and a replay, so the worst case is
    "no indicators" plus a line saying so - the `session.json` rule with a note added. Reading is
    not editing: an entry the app cannot use stays in the file until the next structural change,
    so loading cannot destroy a setup the user meant to fix by hand. Order survives because it is
    both the draw order and the colour order.
    """
    try:
        raw = ind.load_settings(ctx["indicators_path"])
    except ind.MalformedIndicatorsError as exc:
        _note(ctx, f"indicators.json could not be read ({exc}) &middot; starting with none")
        return
    kept, dropped = ind.prune(raw)
    for stale in dropped:
        _note(ctx, f"indicators.json: no such indicator {stale!r} &middot; skipped")
    out = []
    for item in kept:
        try:
            spec = ind.get(item["id"])
            out.append({"id": spec.id, "params": ind.parse_params(spec, item["params"])})
        except ValueError as exc:
            _note(ctx, f"indicators.json: {exc} &middot; skipped")
    ctx["indicators"] = out
    ctx["ind_expected"] = _indicator_text(ctx)      # the text a later save is checked against
    _sync_indicators(ctx, persist=False)


def _indicator_text(ctx):
    """The file exactly as it stands now, which is what a compare-and-swap has to predict. None
    when there is nothing usable to compare against - a file that will not decode is no more of a
    baseline than a missing one is, and saying so is what lets the next edit save."""
    try:
        return Path(ctx["indicators_path"]).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None


def _persist_indicators(ctx):
    """Write the settings list - ids and parameters, never values. A failed write is a note,
    not a stop: what is on screen is still correct and the replay must carry on.

    Any other window on this checkout shares the file, so the write names the text this window
    last saw. If it no longer matches, the other window set up something we have never seen, and
    ours does not silently overwrite it. The refusal is not final: their file becomes our
    baseline, so the next change here saves.
    """
    items = [{"id": i["id"], "params": i["params"]} for i in ctx["indicators"]]
    text = ind.settings_payload(items)
    try:
        if ind.save_settings(items, ctx["indicators_path"], expected=ctx.get("ind_expected")):
            ctx["ind_expected"] = text
            return
        ctx["ind_expected"] = _indicator_text(ctx)
        _note(ctx, "indicators.json changed in another window &middot; this change was not saved")
    except OSError as exc:
        _note(ctx, f"indicators not saved - {exc}")


def _sync_indicators(ctx, persist=True):
    """Rebuild renderers and panes from the settings list, then redraw.

    Structural changes only: add, remove, load. A `step` goes through `_draw_indicators` and
    never comes here. Old lines are found by name, so a rebuild cannot stack a second copy of
    itself, and the cursor Span, candles and trade glyphs are left where they are. Panes are
    cheaper to replace than to reconcile: the whole box is rebuilt from the list.
    """
    fig = ctx["fig"]
    for renderer in [r for r in fig.renderers if getattr(r, "name", "") == "indicator"]:
        fig.renderers.remove(renderer)
    ctx["pane_box"].children = []
    offset = 0
    for item in ctx["indicators"]:
        spec = ind.get(item["id"])
        item["colours"] = [ind.PALETTE[(offset + j) % len(ind.PALETTE)]
                           for j in range(len(spec.series))]
        if spec.kind == "overlay":
            _overlay(ctx, spec, item)
        else:
            ctx["pane_box"].children.append(_pane(ctx, spec, item))
        offset += len(spec.series)
    _indicator_rows(ctx)
    _resize(ctx)
    _draw_indicators(ctx)
    if persist:
        _persist_indicators(ctx)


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
        ctx["eq_src"].data = {"x": [], "equity": []}
        for div in (ctx["bar_div"], ctx["pos_div"], ctx["stats_div"]):
            div.text = ""
        return
    vis = s.plotted        # drawn range: the warm-up before the start, plus every revealed bar
    ctx["bar_src"].data = candle_data(vis, pos=np.arange(s.warm_i, s.cursor + 1))
    ctx["cursor"].location = s.cursor + 0.5
    ctx["cursor"].visible = True
    _markers(ctx, s)
    _draw_indicators(ctx)
    run, xs, cum = 0.0, [], []
    for t in s.trades:
        run += t["ret_net"] * 1e4
        xs.append(_pos(s, t["exit_ts"])); cum.append(run)
    ctx["eq_src"].data = {"x": xs, "equity": cum}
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


def init(doc, bars=None, trades_path=None, session_path=None, indicators_path=None):
    """Build the app onto `doc`. Returns ctx. Resumes an unfinished session if present."""
    bars = load_bars() if bars is None else bars
    trades_path = config.MANUAL_TRADES_PATH if trades_path is None else trades_path
    session_path = config.MANUAL_SESSION_PATH if session_path is None else session_path
    indicators_path = (config.MANUAL_INDICATORS_PATH
                       if indicators_path is None else indicators_path)
    doc.title = "Manual backtest replay"
    layout, ctx = build_app(bars, trades_path, session_path, indicators_path)
    doc.add_root(layout)
    _restore_indicators(ctx)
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
