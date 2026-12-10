"""Interactive level annotator: weekly XAUUSD candles you draw price lines on.

Launch:  .venv/bin/bokeh serve scripts/level_annotator_app.py --show
Design:  docs/superpowers/specs/2026-12-07-level-annotator-design.md

The CSV store is the source of truth. Every gesture writes it and then re-renders from
it (`_sync`), so what is on screen can never disagree with what a later study reads.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from bokeh.events import Pan, PanEnd, PanStart, Tap
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import (BoxZoomTool, Button, ColumnDataSource, DataRange1d, Div,
                          FixedTicker, HoverTool, Label, PanTool, ResetTool, WheelZoomTool)
from bokeh.plotting import figure

from alpharesearch import config
from alpharesearch.annotation import (append_level, delete_level, enumerate_weeks,
                                      levels_for_week, next_week, update_level,
                                      validate_price)
from alpharesearch.data import load_bars
from alpharesearch.charting import bar_ticks, candle_data, min_label_gap, UP, DOWN

LINE_COLOR = "#e8b339"
NAN = float("nan")
POOL_MIN = 12             # pre-made line renderers, so drawing a level feels instant
X_PAD, Y_PAD = 0.01, 0.05   # margin kept around a week, as a fraction of its own span

# Why the move gesture is built on pan events rather than on Bokeh's `LineEditTool`: that
# tool drags the vertices of its `intersection_renderer` and expects those points to live
# in the *same* source as the line, which for several levels means NaN-separated segments -
# and a NaN break wrecks a renderer's bounds, so hit testing finds nothing and no level can
# be grabbed (both facts verified in the browser). Reading the pointer ourselves costs a
# little code, and in exchange a level is its own clean two-point source.


def build_app(bars, weeks, levels_path, queue_path, rng=None):
    """Create the document contents and return (layout, ctx).

    Bars are laid out one unit apart, so the ~19 hours between trading days and the weekend
    take no room: a week is 1,400 candles wide rather than 1,400 candles plus a third of
    empty canvas. The axis therefore counts bars, and `_label_axis` names each tick with the
    clock time of the bar it landed on.
    """
    rng = np.random.default_rng() if rng is None else rng
    fig = figure(x_range=DataRange1d(range_padding=X_PAD),
                 y_range=DataRange1d(range_padding=Y_PAD),
                 width=1180, height=620,
                 tools=[PanTool(), WheelZoomTool(), BoxZoomTool(), ResetTool()],
                 output_backend="webgl")          # ~1,400 candles per week
    fig.xaxis[0].ticker = FixedTicker(ticks=[])
    fig.xaxis[0].major_label_overrides = {}
    # Look the tools up by type rather than unpacking fig.tools: figure() may expand or
    # reorder the list it is handed.
    pan = next(t for t in fig.tools if isinstance(t, PanTool))
    wheel = next(t for t in fig.tools if isinstance(t, WheelZoomTool))
    box = next(t for t in fig.tools if isinstance(t, BoxZoomTool))
    reset = next(t for t in fig.tools if isinstance(t, ResetTool))

    bar_src = ColumnDataSource(data=candle_data(bars.iloc[:0], pos=np.arange(0)))
    bodies = fig.quad(left="left", right="right", top="top", bottom="bottom",
                      fill_color="color", line_color="color", source=bar_src,
                      name="bodies")
    fig.segment(x0="center", y0="lo", x1="center", y1="hi", line_color="color",
                source=bar_src, name="wicks")
    fig.add_tools(HoverTool(renderers=[bodies], mode="vline", tooltips=[
        ("time", "@stamp"), ("open", "@open{0.000}"), ("high", "@high{0.000}"),
        ("low", "@low{0.000}"), ("close", "@close{0.000}")]))

    # Handles are cosmetic: two dots marking the ends of each level, shown in Move mode so
    # it is obvious what the pointer has taken hold of.
    handle_src = ColumnDataSource(data={"x": [], "y": []})
    handles = fig.scatter(x="x", y="y", source=handle_src, size=8, marker="circle",
                          line_color=LINE_COLOR, fill_alpha=0.0, visible=False,
                          name="handles")

    ctx = {"bars": bars, "weeks": weeks, "levels_path": str(levels_path),
           "queue_path": str(queue_path), "rng": rng, "fig": fig,
           "bar_src": bar_src, "handle_src": handle_src, "handles": handles,
           "line_srcs": [], "line_renderers": [], "labels": [], "prices": [],
           "tools": {"pan": pan, "wheel": wheel, "box": box, "reset": reset},
           "mode": "add", "syncing": False, "grabbed": None, "monday": None,
           "week_start": None, "week_end": None, "week_index": None, "x0": None, "x1": None,
           "lo": NAN, "hi": NAN}

    for _ in range(POOL_MIN):
        _add_slot(ctx)

    title = Div(text="", sizing_mode="stretch_width")
    info = Div(text="", sizing_mode="stretch_width")
    status = Div(text="", sizing_mode="stretch_width")
    buttons = {}
    for mode, label in (("add", "Add line"), ("move", "Move line"),
                        ("delete", "Delete line")):
        b = Button(label=label, name=mode)
        b.on_click(lambda ev, m=mode: _set_mode(ctx, m))
        buttons[mode] = b
    rnd = Button(label="Random week")
    rnd.on_click(lambda ev: _random_week(ctx))

    fig.on_event(Tap, lambda ev: _on_tap(ctx, ev))
    # A drag is three events: press (which level?), move (preview it), release (save it).
    fig.on_event(PanStart, lambda ev: _on_pan(ctx, "start", ev))
    fig.on_event(Pan, lambda ev: _on_pan(ctx, "move", ev))
    fig.on_event(PanEnd, lambda ev: _on_pan(ctx, "end", ev))
    # Zooming or panning changes which bars are on screen, and with them the labels.
    ctx["fig"].x_range.on_change("start", lambda attr, old, new: _label_axis(ctx))
    ctx["fig"].x_range.on_change("end", lambda attr, old, new: _label_axis(ctx))
    ctx["title"], ctx["info"], ctx["status"] = title, info, status
    ctx["mode_buttons"] = buttons
    ctx["random_button"] = rnd
    layout = column(title, row(*buttons.values()), fig,
                    column(rnd, info, status), sizing_mode="stretch_width")
    _set_mode(ctx, "add")
    return layout, ctx


def _add_slot(ctx):
    """One more (line source, line renderer, price label) triple in the pool."""
    src = ColumnDataSource(data={"x": [], "y": []})
    renderer = ctx["fig"].line(x="x", y="y", source=src, color=LINE_COLOR,
                               line_width=2, visible=False,
                               name=f"level{len(ctx['line_srcs'])}")
    label = Label(x=NAN, y=NAN, text="", x_units="data", y_units="data",
                  text_color=LINE_COLOR, text_font_size="11px",
                  text_align="right")   # anchored at the week's right edge, drawn inward
    label.visible = False
    ctx["fig"].add_layout(label)
    ctx["line_srcs"].append(src)
    ctx["line_renderers"].append(renderer)
    ctx["labels"].append(label)


def _ensure_slots(ctx, k):
    """Grow the renderer pool to at least `k` levels."""
    while len(ctx["line_srcs"]) < k:
        _add_slot(ctx)


def _set_mode(ctx, mode):
    """One gesture at a time: placing, dragging and panning all want the left button."""
    assert mode in ("add", "move", "delete"), mode
    ctx["mode"] = mode
    ctx["grabbed"] = None                # a half-finished drag must not leak into a mode
    # In Move mode the left button belongs to the level being dragged, so no tool may
    # claim the drag gesture - otherwise the chart would pan under the pointer.
    ctx["fig"].toolbar.active_drag = None if mode == "move" else ctx["tools"]["pan"]
    ctx["handles"].visible = mode == "move"
    for m, b in ctx["mode_buttons"].items():
        b.button_type = "primary" if m == mode else "default"
    _note(ctx, {"add": "click the chart to draw a level",
                "move": "drag a level up or down; release to save",
                "delete": "click a level to remove it"}[mode])


def _note(ctx, text):
    ctx["status"].text = f"<span style='color:#888'>{text}</span>"


def _sync(ctx):
    """Rebuild every on-screen line from the CSV."""
    rows = levels_for_week(ctx["levels_path"], ctx["week_start"])
    prices = [round(float(p), config.LEVEL_PRICE_DP) for p in rows["price"]]
    _ensure_slots(ctx, max(len(prices), POOL_MIN))
    ctx["syncing"] = True
    try:
        ctx["prices"] = prices
        for i, p in enumerate(prices):
            ctx["line_srcs"][i].data = {"x": [ctx["x0"], ctx["x1"]], "y": [p, p]}
            ctx["line_renderers"][i].visible = True
            ctx["labels"][i].x = ctx["x1"]
            ctx["labels"][i].y = p
            ctx["labels"][i].text = f"{p:.3f}"
            ctx["labels"][i].visible = True
        for j in range(len(prices), len(ctx["line_srcs"])):
            ctx["line_srcs"][j].data = {"x": [], "y": []}
            ctx["line_renderers"][j].visible = False
            ctx["labels"][j].visible = False
        ctx["handle_src"].data = {"x": [v for p in prices for v in (ctx["x0"], ctx["x1"])],
                                  "y": [v for p in prices for v in (p, p)]}
        ctx["info"].text = (f"<b>{len(prices)}</b> level(s) saved for this week "
                            f"&nbsp;&middot;&nbsp; written to "
                            f"<code>{Path(ctx['levels_path']).name}</code>")
    finally:
        ctx["syncing"] = False


def grab_tolerance(ctx):
    """How far, in price, a press may stray from a level and still take hold of it.

    A level is a two-pixel line, so the tolerance is chosen in pixels and converted with
    the week's own scale: `hi - lo` price units are spread over `fig.height` pixels.
    """
    return config.LEVEL_GRAB_TOL_PX * (ctx["hi"] - ctx["lo"]) / ctx["fig"].height


def _grab(ctx, price):
    """The level nearest to `price`, if one is close enough to be the one meant."""
    tol = grab_tolerance(ctx)
    near = [p for p in ctx["prices"] if abs(p - price) <= tol]
    return min(near, key=lambda p: abs(p - price)) if near else None


def _on_pan(ctx, kind, evt):
    """Move mode's drag: press names a level, move previews it, release saves it.

    Only the pointer's height matters - a level spans the whole week, so sideways motion
    must leave its ends alone. The CSV is touched once, on release.
    """
    if ctx["mode"] != "move" or ctx["syncing"] or ctx["monday"] is None:
        return
    if evt.y is None or not np.isfinite(evt.y):        # a press in the axis margins
        return
    price = round(float(evt.y), config.LEVEL_PRICE_DP)
    grabbed = ctx["grabbed"]
    if kind == "start":
        grabbed = ctx["grabbed"] = _grab(ctx, price)
        _note(ctx, f"dragging {grabbed:.3f}; release to save" if grabbed is not None
              else "no level there: press on top of one to drag it")
        return
    if grabbed is None:
        return
    if kind == "move":
        try:
            validate_price(price, ctx["lo"], ctx["hi"])
        except ValueError:
            return                             # off the printed range: leave the line be
        _preview(ctx, grabbed, price)
        return
    try:
        validate_price(price, ctx["lo"], ctx["hi"])
        if price != grabbed:
            update_level(ctx["levels_path"], ctx["week_start"], grabbed, price)
            _note(ctx, f"moved {grabbed:.3f} &rarr; {price:.3f}")
        else:
            _note(ctx, f"{grabbed:.3f} unchanged")
    except (ValueError, KeyError) as exc:
        _note(ctx, f"reverted: {exc}")
    finally:
        ctx["grabbed"] = None
        _sync(ctx)                             # restores the line even if the write failed


def _preview(ctx, grabbed, price):
    """Slide one level to `price` on screen, without touching the file."""
    i = ctx["prices"].index(grabbed)
    ctx["line_srcs"][i].data = {"x": [ctx["x0"], ctx["x1"]], "y": [price, price]}
    ctx["labels"][i].y = price
    ctx["labels"][i].text = f"{price:.3f}"
    ys = list(ctx["handle_src"].data["y"])
    ys[2 * i] = ys[2 * i + 1] = price
    ctx["handle_src"].data = {"x": list(ctx["handle_src"].data["x"]), "y": ys}


def _on_tap(ctx, evt):
    """One click: place a level in Add mode, remove the nearest one in Delete mode."""
    if ctx["syncing"] or ctx["monday"] is None or evt.y is None:
        return
    if not np.isfinite(evt.y):        # a tap in the axis margins has no price under it
        return
    price = round(float(evt.y), config.LEVEL_PRICE_DP)
    try:
        if ctx["mode"] == "add":
            validate_price(price, ctx["lo"], ctx["hi"])
            append_level(ctx["levels_path"], ctx["week_start"], ctx["week_end"], price)
            _note(ctx, f"drew {price:.3f}")
        elif ctx["mode"] == "delete":
            rows = levels_for_week(ctx["levels_path"], ctx["week_start"])
            if rows.empty:
                return
            gap = (rows["price"] - price).abs()
            tol = config.DELETE_TOL_PCT * (ctx["hi"] - ctx["lo"])
            if float(gap.min()) <= tol:
                hit = float(rows.loc[gap.idxmin(), "price"])
                delete_level(ctx["levels_path"], ctx["week_start"], hit)
                _note(ctx, f"deleted {hit:.3f}")
            else:
                _note(ctx, "click on top of a line to delete it")
    except ValueError as exc:
        _note(ctx, f"ignored: {exc}")
    _sync(ctx)


def _label_axis(ctx):
    """Name every axis tick with the time of the bar it sits on, for the slice in view.

    A bar-index axis has no clock of its own to print, and the ticks have to follow a zoom:
    five day labels picked for a whole week would crowd into a two-hour window, and a week
    seen through that same window would show nothing at all.
    """
    idx, xr = ctx["week_index"], ctx["fig"].x_range
    if idx is None or xr.start is None or xr.end is None:
        return
    if not (np.isfinite(xr.start) and np.isfinite(xr.end)):
        return
    lo = max(int(np.floor(xr.start)), 0)
    hi = min(int(np.ceil(xr.end)), len(idx))
    if hi <= lo:
        return
    ticks, labels = bar_ticks(idx[lo:hi], start=lo,
                              min_gap=min_label_gap(hi - lo, ctx["fig"].width))
    ax = ctx["fig"].xaxis[0]
    ax.ticker.ticks = ticks
    ax.major_label_overrides = labels


def _fit_view(ctx):
    """Frame the loaded week, with a margin, by naming the range outright.

    Leaving this to `DataRange1d` is the trap: it auto-ranges only until something
    assigns to `start`/`end`, and that includes assigning NaN - Bokeh's own source says
    an explicit assignment overrides auto-ranging "until the range is reset", which no
    server callback can do. Assigning NaN therefore left the domain [nan, nan] and the
    canvas rendered nothing at all, axis labels included.
    """
    xspan = (ctx["x1"] - ctx["x0"]) * X_PAD
    yspan = (ctx["hi"] - ctx["lo"]) * Y_PAD
    xr, yr = ctx["fig"].x_range, ctx["fig"].y_range
    xr.start, xr.end = ctx["x0"] - xspan, ctx["x1"] + xspan
    yr.start, yr.end = ctx["lo"] - yspan, ctx["hi"] + yspan


def _load_week(ctx, monday):
    """Point the chart at one calendar week and redraw its saved levels."""
    monday = pd.Timestamp(monday)
    week = ctx["bars"][(ctx["bars"].index >= monday)
                       & (ctx["bars"].index < monday + pd.Timedelta(days=7))]
    if week.empty:
        raise RuntimeError(f"week of {monday:%Y-%m-%d} has no bars")
    ctx["monday"] = monday
    ctx["week_start"], ctx["week_end"] = week.index.min(), week.index.max()
    ctx["week_index"] = week.index
    ctx["x0"], ctx["x1"] = 0, len(week)      # bar positions: the week is `len(week)` units wide
    ctx["lo"], ctx["hi"] = float(week["low"].min()), float(week["high"].max())
    ctx["bar_src"].data = candle_data(week, pos=np.arange(len(week)))
    _fit_view(ctx)                             # drop any zoom from the previous week
    _label_axis(ctx)
    ctx["title"].text = (f"<h3 style='margin:0'>Week of {monday:%Y-%m-%d}</h3>"
                         f"<span style='color:#777'>{len(week)} M5 bars "
                         f"&nbsp;&middot;&nbsp; {week.index.min():%a %H:%M} &rarr; "
                         f"{week.index.max():%a %H:%M}</span>")
    _sync(ctx)


def _random_week(ctx):
    nxt = next_week(ctx["queue_path"], ctx["weeks"], rng=ctx["rng"])
    _load_week(ctx, nxt["monday"])
    _note(ctx, f"jumped to the week of {pd.Timestamp(nxt['monday']):%Y-%m-%d}")


def init(doc, bars=None, weeks=None, levels_path=None, queue_path=None, rng=None):
    """Build the app onto `doc`. Returns ctx, which the tests poke."""
    bars = load_bars() if bars is None else bars
    weeks = enumerate_weeks(bars) if weeks is None else weeks
    if weeks.empty:
        raise RuntimeError("no complete Mon-Fri weeks in the data - nothing to annotate")
    levels_path = config.DRAWN_LEVELS_PATH if levels_path is None else levels_path
    queue_path = config.WEEK_QUEUE_PATH if queue_path is None else queue_path
    doc.title = "Level annotator"
    layout, ctx = build_app(bars, weeks, levels_path, queue_path, rng=rng)
    doc.add_root(layout)
    _load_week(ctx, next_week(queue_path, weeks, rng=ctx["rng"])["monday"])
    return ctx


# `bokeh serve` gives the document a session context; a plain import (the tests) does
# not. Without this guard, importing the module would read the 6 MB price CSV.
_doc = curdoc()
if _doc.session_context is not None:
    init(_doc)
