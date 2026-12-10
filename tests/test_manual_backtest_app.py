import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from bokeh.document import Document
from bokeh.models import DataRange1d
from bokeh.models.tickers import DatetimeTicker

from alpharesearch import config
from alpharesearch import indicators as IND
from alpharesearch import manual_backtest as mb
from tests.conftest import synth_week_bars, zigzag_bars

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location(
        "manual_backtest_app", str(ROOT / "scripts" / "manual_backtest_app.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ctx(tmp_path, app):
    bars = synth_week_bars("2025-03-03", n_days=5, n_bars=48, start_hour=0)
    doc = Document()
    out = app.init(doc, bars=bars, trades_path=tmp_path / "trades.csv",
                   session_path=tmp_path / "session.json",
                   indicators_path=tmp_path / "indicators.json")
    out["doc"] = doc
    return out


@pytest.fixture
def zig_ctx(tmp_path, app):
    """Bars that fall as well as rise.

    `synth_week_bars` is strictly rising, and Wilder RSI over a series with no down bars is
    NaN everywhere, so a pane test built on it would assert against an empty line.
    """
    doc = Document()
    out = app.init(doc, bars=zigzag_bars(240), trades_path=tmp_path / "trades.csv",
                   session_path=tmp_path / "session.json",
                   indicators_path=tmp_path / "indicators.json")
    out["doc"] = doc
    return out


def _add(app, ctx, label, **params):
    """Choose an indicator, type its parameters, press Add."""
    ctx["ind_sel"].value = label
    app._sync_ind_param_inputs(ctx)
    for name, value in params.items():
        ctx["ind_inputs"][name].value = str(value)
    app._add_indicator(ctx)


def _start_step(app, ctx, start, steps=20):
    """Start a session and reveal `steps` bars. (Task 5's class has its own `_live` for the
    rising fixture; this one takes the start date because the pane tests need `zig_ctx`'s.)"""
    ctx["start_in"].value = start
    app._start(ctx)
    # A start date outside the bars used to leave ctx["session"] as None and every assertion
    # below it still passing, because a pane and its tools exist before any replay does.
    assert ctx["session"] is not None, f"{start!r} never started a session: {ctx['status'].text}"
    app._call(ctx, lambda s: s.step(steps))
    assert ctx["session"].cursor > ctx["session"].warm_i
    return ctx["session"]


class TestBuild:
    def test_a_root_is_added_and_no_session_yet(self, ctx):
        assert len(ctx["doc"].roots) == 1
        assert ctx["session"] is None

    def test_action_buttons_start_disabled(self, ctx):
        for name in ("step", "long", "short", "flat", "undo", "stop"):
            assert ctx["buttons"][name].disabled is True

    def test_importing_the_module_does_not_load_the_csv(self, app):
        # the curdoc() guard means no session_context -> no init() -> no load_bars()
        assert app.curdoc().session_context is None


class TestStartAndReplay:
    def test_start_reveals_exactly_one_bar(self, ctx, app):
        ctx["start_in"].value = "2025-03-03 00:00"
        app._start(ctx)
        assert ctx["session"] is not None and ctx["session"].cursor == 0
        assert len(ctx["bar_src"].data["open"]) == 1
        for name in ("step", "long", "short", "flat", "stop"):
            assert ctx["buttons"][name].disabled is False

    def test_bad_start_leaves_no_session_and_says_why(self, ctx, app):
        ctx["start_in"].value = "2099-01-01"
        app._start(ctx)
        assert ctx["session"] is None
        assert "can't start" in ctx["status"].text

    def test_restarting_with_an_open_position_records_it(self, ctx, app):
        from alpharesearch import manual_backtest as mb
        ctx["start_in"].value = "2025-03-03 00:00"
        app._start(ctx)
        first_id = ctx["session"].session_id
        app._call(ctx, lambda s: s.decide("long"))      # leave a position open
        ctx["start_in"].value = "2025-03-04 00:00"
        app._start(ctx)                                  # start a fresh session
        assert ctx["session"].session_id != first_id
        saved = mb.load_trades(ctx["trades_path"])
        closed = saved[saved["session_id"] == first_id]
        assert len(closed) == 1 and closed["exit_reason"].iloc[0] == "session_end"

    def test_step_reveals_the_next_bar(self, ctx, app):
        ctx["start_in"].value = "2025-03-03 00:00"
        app._start(ctx)
        app._call(ctx, lambda s: s.step())
        assert len(ctx["bar_src"].data["open"]) == 2

    def test_load_draws_history_before_the_start(self, ctx, app, monkeypatch):
        # the fixture has 48 bars per day, so a start at 03-04 00:00 is bar 48 and has history
        monkeypatch.setattr(config, "MANUAL_WARMUP_BARS", 6)
        ctx["start_in"].value = "2025-03-04 00:00"
        app._start(ctx)
        assert ctx["session"].cursor == 48 and len(ctx["session"].visible) == 1
        assert len(ctx["bar_src"].data["open"]) == 6 + 1      # warm-up + the start bar
        app._call(ctx, lambda s: s.decide("long"))
        assert ctx["session"].open["entry_i"] == 48           # warm-up is not tradeable
        assert ctx["session"].open["entry_px"] == \
            ctx["session"].bars["close"].iloc[48]

    def test_the_view_frames_the_last_bars_not_the_whole_drawn_range(self, tmp_path, app):
        # 300 warm-up bars are drawn, but the fitted window is the last MANUAL_LOOKBACK_BARS,
        # so the chart never opens zoomed out over all of it
        bars = synth_week_bars("2025-03-03", n_days=5, n_bars=288, start_hour=0)
        ctx = app.init(Document(), bars=bars, trades_path=tmp_path / "trades.csv",
                       session_path=tmp_path / "session.json",
                       indicators_path=tmp_path / "indicators.json")
        ctx["start_in"].value = "2025-03-04 12:00"
        app._start(ctx)
        s = ctx["session"]
        assert len(ctx["bar_src"].data["open"]) == len(s.plotted) \
            == config.MANUAL_WARMUP_BARS + len(s.visible)
        xr = ctx["fig"].x_range
        bars_in_view = xr.end - xr.start
        assert config.MANUAL_LOOKBACK_BARS < bars_in_view <= config.MANUAL_LOOKBACK_BARS * 1.05

    def test_a_round_trip_draws_two_markers_and_persists_a_trade(self, ctx, app):
        ctx["start_in"].value = "2025-03-03 00:00"
        app._start(ctx)
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.step())
        app._call(ctx, lambda s: s.decide("flat"))
        assert len(ctx["marker_src"].data["x"]) == 2          # entry + exit
        from alpharesearch import manual_backtest as mb
        saved = mb.load_trades(ctx["trades_path"])
        assert len(saved) == 1 and saved["side"].iloc[0] == 1

    def test_stats_panel_shows_win_rate(self, ctx, app):
        ctx["start_in"].value = "2025-03-03 00:00"
        ctx["cost_in"].value = "0"          # isolate the win-rate display from the cost drag
        app._start(ctx)
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.step())
        app._call(ctx, lambda s: s.decide("flat"))           # a winner (rising close)
        assert "win" in ctx["stats_div"].text
        assert "100.0%" in ctx["stats_div"].text


class TestBarIndexAxis:
    """The chart is drawn at bar positions, so non-trading time takes no space.

    The fixture is 5 days x 48 bars with a ~20h gap between days, which is exactly the
    dead time a datetime axis spends pixels on.
    """

    @staticmethod
    def _live(ctx, app, start="2025-03-04 01:00"):
        ctx["start_in"].value = start
        app._start(ctx)
        return ctx["session"]

    def test_candles_are_one_unit_apart_across_the_day_gaps(self, ctx, app):
        s = self._live(ctx, app)
        left = np.asarray(ctx["bar_src"].data["left"])
        assert list(left) == list(range(s.warm_i, s.cursor + 1))
        assert int(np.diff(left).max()) == 1        # a 20h overnight gap costs one bar
        assert len(set(s.bars.index.normalize())) > 1   # the frame really does have gaps

    def test_the_cursor_rule_sits_on_the_cursor_bar(self, ctx, app):
        s = self._live(ctx, app)
        assert ctx["cursor"].location == s.cursor + 0.5

    def test_x_range_is_numeric_and_frames_the_lookback(self, ctx, app):
        s = self._live(ctx, app)
        xr = ctx["fig"].x_range
        assert isinstance(xr.start, (int, float)) and not isinstance(xr.start, pd.Timestamp)
        # the window is the last LOOKBACK of what is drawn, plus the app's own padding
        win = min(config.MANUAL_LOOKBACK_BARS, len(s.plotted))
        assert xr.end - xr.start == pytest.approx(win * (1 + 2 * app.X_PAD), rel=0.02)

    def test_the_axis_is_labelled_with_the_real_time_of_each_tick(self, ctx, app):
        s = self._live(ctx, app)
        ax = ctx["fig"].xaxis[0]
        labels = ax.major_label_overrides
        assert 0 < len(ax.ticker.ticks) <= 12
        assert set(ax.ticker.ticks) <= set(range(s.warm_i, s.cursor + 1))
        for t in ax.ticker.ticks:
            ts = s.bars.index[t]
            assert labels[t] in (ts.strftime("%H:%M"), ts.strftime("%a %d/%m %H:%M"),
                                 ts.strftime("%a %d/%m"))

    def test_a_step_relabels_the_axis_for_the_window_that_moved(self, ctx, app):
        # ticks are chosen from the fitted window, so sliding one bar must move them with it
        s = self._live(ctx, app)
        before = list(ctx["fig"].xaxis[0].ticker.ticks)
        app._call(ctx, lambda s: s.step(40))
        assert list(ctx["fig"].xaxis[0].ticker.ticks) != before
        assert max(ctx["fig"].xaxis[0].ticker.ticks) <= s.cursor

    def test_the_labels_have_room_to_breathe(self, ctx, app):
        """The app, not `bar_ticks`, decides how much room a label needs: only it knows the
        plot width and the window, and passing neither is what made dates print over each
        other in the browser. Rotated text was the same problem wearing a different face."""
        s = self._live(ctx, app)
        xr = ctx["fig"].x_range
        ax = ctx["fig"].xaxis[0]
        lo = max(int(np.floor(xr.start)), s.warm_i)
        hi = min(int(np.ceil(xr.end)), s.cursor + 1)
        gap = app.min_label_gap(hi - lo, ctx["fig"].width)
        ticks = sorted(ax.ticker.ticks)
        assert all(b - a >= gap for a, b in zip(ticks, ticks[1:]))
        assert ax.major_label_orientation in (0, "horizontal")

    def test_markers_and_the_open_trade_sit_on_their_bars(self, ctx, app):
        s = self._live(ctx, app)
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.step())
        app._call(ctx, lambda s: s.step())
        app._call(ctx, lambda s: s.decide("flat"))
        entry_i, exit_i = s.trades[0]["entry_ts"], s.trades[0]["exit_ts"]
        want = [int(s.bars.index.get_loc(entry_i)), int(s.bars.index.get_loc(exit_i))]
        assert [int(v) for v in ctx["marker_src"].data["x"]] == want
        assert [int(v) for v in ctx["seg_src"].data["x0"]] == [want[0]]
        assert [int(v) for v in ctx["seg_src"].data["x1"]] == [want[1]]


class TestIndicatorsOnChart:
    """EMA overlays and RSI panes. The chart is in bar units, so the one thing that has to be
    right is that an indicator line lands on the candle centres."""

    @staticmethod
    def _live(ctx, app, start="2025-03-04 01:00", steps=20):
        ctx["start_in"].value = start
        app._start(ctx)
        app._call(ctx, lambda s: s.step(steps))
        return ctx["session"]

    @staticmethod
    def _lines(ctx, app, fig=None):
        fig = ctx["fig"] if fig is None else fig
        return [r for r in fig.renderers if getattr(r, "name", "") == "indicator"]

    def test_adding_an_ema_draws_one_line_on_the_price_chart(self, ctx, app):
        s = self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "20"
        app._add_indicator(ctx)
        lines = self._lines(ctx, app)
        assert len(lines) == 1
        want = [i + 0.5 for i in range(s.warm_i, s.cursor + 1)]
        assert list(lines[0].data_source.data["x"]) == want
        assert len(lines[0].data_source.data["ema"]) == len(want)

    def test_the_overlay_line_tracks_the_cursor_as_bars_are_revealed(self, ctx, app):
        s = self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "20"
        app._add_indicator(ctx)
        n = len(self._lines(ctx, app)[0].data_source.data["x"])
        app._call(ctx, lambda s: s.step())
        assert len(self._lines(ctx, app)[0].data_source.data["x"]) == n + 1

    def test_two_emas_get_two_lines_and_two_colours(self, ctx, app):
        self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        for period in ("20", "200"):
            ctx["ind_inputs"]["period"].value = period
            app._add_indicator(ctx)
        lines = self._lines(ctx, app)
        assert len(lines) == 2
        assert len({l.glyph.line_color for l in lines}) == 2
        assert [i["params"]["period"] for i in ctx["indicators"]] == [20, 200]

    def test_a_step_updates_the_line_without_rebuilding_the_figure(self, ctx, app):
        self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "20"
        app._add_indicator(ctx)
        renderer = self._lines(ctx, app)[0]
        fig_before = ctx["fig"]
        app._call(ctx, lambda s: s.step())
        assert ctx["fig"] is fig_before
        assert self._lines(ctx, app)[0] is renderer      # same object, new data

    def test_a_bad_period_is_refused_with_a_message(self, ctx, app):
        self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "0"
        app._add_indicator(ctx)
        assert ctx["indicators"] == [] and self._lines(ctx, app) == []
        assert "period" in ctx["status"].text

    def test_the_line_never_extends_past_the_cursor(self, ctx, app):
        s = self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "20"
        app._add_indicator(ctx)
        assert max(self._lines(ctx, app)[0].data_source.data["x"]) == s.cursor + 0.5

    def test_the_controls_work_before_a_session_starts_and_draw_nothing(self, ctx, app):
        """Spec §10: setting up an indicator before the replay starts is allowed; inventing
        bars for it is not."""
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "20"
        app._add_indicator(ctx)
        assert ctx["session"] is None and [i["id"] for i in ctx["indicators"]] == ["ema"]
        drawn = self._lines(ctx, app)[0].data_source.data
        assert len(drawn["x"]) == 0 and len(drawn["ema"]) == 0

    def test_a_pane_indicator_gets_its_own_figure_under_the_chart(self, ctx, app):
        self._live(ctx, app)
        ctx["ind_sel"].value = "RSI"
        app._sync_ind_param_inputs(ctx)
        app._add_indicator(ctx)
        panes = list(ctx["pane_box"].children)
        assert len(panes) == 1
        assert panes[0].x_range is ctx["fig"].x_range      # one pan moves both, no callback
        assert self._lines(ctx, app) == []                 # and it is not on the price chart


class TestPaneGeometry:
    """A pane is not just a second chart: it has to say what it measures and stay in step."""

    def test_the_pane_prints_the_scale_the_indicator_declared(self, zig_ctx, app):
        """30 and 70 only mean anything on a fixed 0-100 axis, whatever is in view."""
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        pane = zig_ctx["pane_box"].children[0]
        assert (pane.y_range.start, pane.y_range.end) == (0, 100)

    def test_the_declared_reference_lines_are_drawn_on_the_pane(self, zig_ctx, app):
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        pane = zig_ctx["pane_box"].children[0]
        guides = [r for r in pane.renderers if getattr(r, "name", "") == "guide"]
        assert sorted(g.location for g in guides) == [30, 70]
        assert all(g.dimension == "width" for g in guides)   # horizontal

    def test_the_pane_shows_no_time_axis_of_its_own(self, zig_ctx, app):
        """Labels belong next to the candles. Repeating them per pane is what made the old
        stack unreadable, and it is why `_label_axis` needs no pane-aware branch at all."""
        s = _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        assert zig_ctx["pane_box"].children[0].xaxis[0].visible is False
        assert zig_ctx["fig"].xaxis[0].ticker.ticks          # the price chart still labels itself

    def test_the_price_chart_makes_room_for_each_pane_and_stops_at_the_floor(self, zig_ctx, app):
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        assert zig_ctx["fig"].height == app.PRICE_H
        _add(app, zig_ctx, "RSI", period=14)
        assert zig_ctx["fig"].height == app.PRICE_H - app.PANE_H
        for period in (7, 21, 5):
            _add(app, zig_ctx, "RSI", period=period)
        assert len(zig_ctx["pane_box"].children) == 4
        assert zig_ctx["fig"].height == app.PRICE_MIN_H
        assert all(p.height == app.PANE_H for p in zig_ctx["pane_box"].children)

    def test_panes_stack_downward_in_the_order_of_the_list(self, zig_ctx, app):
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        _add(app, zig_ctx, "EMA", period=20)
        _add(app, zig_ctx, "RSI", period=7)
        panes = list(zig_ctx["pane_box"].children)
        assert panes == [zig_ctx["indicators"][0]["pane"], zig_ctx["indicators"][2]["pane"]]

    def test_the_pane_line_lands_on_the_candles_and_carries_real_numbers(self, zig_ctx, app):
        s = _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        data = zig_ctx["indicators"][0]["src"].data
        assert list(data["x"]) == [i + 0.5 for i in range(s.warm_i, s.cursor + 1)]
        assert np.isnan(data["rsi"][:14]).all()          # not warmed up, and shown as such
        assert np.isfinite(data["rsi"][14:]).all()
        assert (data["rsi"][14:] > 0).all() and (data["rsi"][14:] < 100).all()

    def test_a_pane_without_a_declared_range_is_left_to_autoscale(self, zig_ctx, app):
        """The app reads the field instead of hard-coding RSI's scale, so the next pane-type
        indicator arrives without an app change."""
        from alpharesearch import indicators as IND
        IND.register(IND.Indicator(
            id="_auto", label="AutoPane", kind="pane",
            params=(IND.Param("period", "period", 5, 2, 100),),
            compute=lambda bars, period: {"line": bars["close"] * 0},
            series=("line",)))
        try:
            _start_step(app, zig_ctx, "2025-03-03 08:00")
            _add(app, zig_ctx, "AutoPane", period=5)
            pane = zig_ctx["pane_box"].children[-1]
            assert isinstance(pane.y_range, DataRange1d)
            assert [r for r in pane.renderers if getattr(r, "name", "") == "guide"] == []
        finally:
            IND.INDICATORS.pop("_auto", None)


class TestIndicatorRows:
    """Every active instance is editable and removable on its own, and the list survives."""

    @staticmethod
    def _lines(ctx):
        return [r for r in ctx["fig"].renderers if getattr(r, "name", "") == "indicator"]

    def test_each_instance_gets_a_row_that_names_it(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        _add(app, ctx, "EMA", period=200)
        assert len(ctx["ind_list_box"].children) == 2
        assert [i["tag_div"].text for i in ctx["indicators"]] == ["<b>EMA</b> 20",
                                                                  "<b>EMA</b> 200"]

    def test_editing_a_row_retunes_only_that_instance(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        _add(app, ctx, "EMA", period=200)
        first, second = ctx["indicators"]
        first["inputs"]["period"].value = "50"
        app._retune(ctx, first)
        s = ctx["session"]
        assert [i["params"]["period"] for i in ctx["indicators"]] == [50, 200]
        assert first["tag_div"].text == "<b>EMA</b> 50"
        want = IND.render_frame(s.bars, IND.get("ema"), {"period": 50}, s.warm_i, s.cursor)
        np.testing.assert_allclose(first["src"].data["ema"], want["ema"])
        other = IND.render_frame(s.bars, IND.get("ema"), {"period": 200}, s.warm_i, s.cursor)
        np.testing.assert_allclose(second["src"].data["ema"], other["ema"])

    def test_a_retune_does_not_rebuild_the_renderers(self, ctx, app):
        """The series names of an indicator do not change with its period, so there is nothing
        structural to rebuild and the user's zoom must survive the edit."""
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        renderer = self._lines(ctx)[0]
        xr = ctx["fig"].x_range
        window = (xr.start, xr.end)
        ctx["indicators"][0]["inputs"]["period"].value = "60"
        app._retune(ctx, ctx["indicators"][0])
        assert self._lines(ctx) == [renderer]
        assert (xr.start, xr.end) == window

    def test_a_bad_edit_is_refused_and_changes_nothing(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        item = ctx["indicators"][0]
        renderer = self._lines(ctx)[0]
        before = np.array(item["src"].data["ema"], dtype=float)
        item["inputs"]["period"].value = "0"
        app._retune(ctx, item)
        assert item["params"] == {"period": 20} and item["tag_div"].text == "<b>EMA</b> 20"
        np.testing.assert_array_equal(item["src"].data["ema"], before)
        assert self._lines(ctx) == [renderer]
        assert "period" in ctx["status"].text

    def test_removing_an_instance_takes_its_line_and_its_pane(self, zig_ctx, app):
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "EMA", period=20)
        _add(app, zig_ctx, "RSI", period=14)
        _add(app, zig_ctx, "EMA", period=200)
        app._remove_indicator(zig_ctx, zig_ctx["indicators"][1])
        assert [i["id"] for i in zig_ctx["indicators"]] == ["ema", "ema"]
        assert len(zig_ctx["pane_box"].children) == 0
        assert len(self._lines(zig_ctx)) == 2
        assert len({r.glyph.line_color for r in self._lines(zig_ctx)}) == 2   # re-indexed, not reused
        assert zig_ctx["fig"].height == app.PRICE_H                     # the room came back

    def test_removing_the_last_one_leaves_no_trace(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        app._remove_indicator(ctx, ctx["indicators"][0])
        assert self._lines(ctx) == [] and list(ctx["pane_box"].children) == []
        assert json.loads(Path(ctx["indicators_path"]).read_text()) == []

    def test_the_file_records_the_request_never_the_numbers(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        _add(app, ctx, "RSI", period=9)
        saved = json.loads(Path(ctx["indicators_path"]).read_text())
        assert saved == [{"id": "ema", "params": {"period": 20}},
                         {"id": "rsi", "params": {"period": 9}}]

    def test_a_pan_or_a_zoom_recomputes_nothing(self, ctx, app, monkeypatch):
        """The values depend on the cursor, not on the viewport: recomputing on every wheel
        notch is how a chart stutters. `render_frame` is the only place that computes."""
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        _add(app, ctx, "RSI", period=14)
        calls, real = [], IND.render_frame
        monkeypatch.setattr(IND, "render_frame",
                            lambda *a, **k: (calls.append(1), real(*a, **k))[1])
        xr = ctx["fig"].x_range
        xr.start, xr.end = xr.start + 12, xr.end + 12      # pan
        xr.start, xr.end = xr.start, xr.end - 6            # zoom
        assert calls == []
        app._call(ctx, lambda s: s.step())                 # one bar revealed
        assert len(calls) == 2                             # once per instance, not per gesture

    def test_choosing_an_indicator_rebuilds_the_inputs_from_the_registry(self, ctx, app):
        ctx["ind_sel"].value = "RSI"
        app._sync_ind_param_inputs(ctx)
        assert list(ctx["ind_inputs"]) == ["period"]
        assert ctx["ind_inputs"]["period"].value == "14"   # RSI's default, not EMA's


def _walk(layout):
    """Every model in a layout tree, so a test can ask whether a figure is still on the page."""
    yield layout
    for child in getattr(layout, "children", []):
        yield from _walk(child)


class TestEquityOnTheBarAxis:
    """The third thing that has to agree with the candles.

    A datetime axis put the curve on a scale whose neighbours are bar units: it slid off screen
    whenever the price chart was framed in bars, and a weekend stretched it for no reason.
    """

    def test_the_curve_shares_the_price_axis_object(self, ctx, app):
        assert ctx["eq"].x_range is ctx["fig"].x_range

    def test_nothing_about_it_is_a_clock_axis_anymore(self, ctx, app):
        assert not isinstance(ctx["eq"].xaxis[0].ticker, DatetimeTicker)
        assert ctx["eq"].xaxis[0].visible is False     # the price chart owns the time labels

    def test_its_points_sit_on_the_bar_of_each_exit(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.step(3))
        app._call(ctx, lambda s: s.decide("flat"))
        s = ctx["session"]
        assert list(ctx["eq_src"].data["x"]) == [app._pos(s, t["exit_ts"]) for t in s.trades]
        assert "t" not in ctx["eq_src"].data

    def test_it_no_longer_stretches_across_the_overnight_gap(self, ctx, app):
        """Two exits either side of the daily break: hours apart on the clock, one bar apart
        on the axis, which is the whole point of the change."""
        _start_step(app, ctx, "2025-03-04 01:00")
        s = ctx["session"]
        # Step to the last bar of the current trading day (the count follows the fixture, so
        # the exit really straddles a break), then reveal the first bar of the next day.
        cur_day = s.bars.index[s.cursor].normalize()
        last_of_day = max(i for i in range(s.cursor, len(s.bars))
                          if s.bars.index[i].normalize() == cur_day)
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.step(last_of_day - s.cursor))   # to the last bar of the day
        app._call(ctx, lambda s: s.decide("flat"))
        app._call(ctx, lambda s: s.step())              # the first bar of the next day
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.decide("flat"))
        s, data = ctx["session"], ctx["eq_src"].data
        t0, t1 = [t["exit_ts"] for t in s.trades]
        gap_bars = s.bars.index.get_loc(t1) - s.bars.index.get_loc(t0)
        assert (t1 - t0) > pd.Timedelta(hours=20) and gap_bars == 1
        assert data["x"][1] - data["x"][0] == pytest.approx(1)

    def test_an_unstarted_session_shows_no_curve(self, ctx, app):
        assert ctx["eq_src"].data == {"x": [], "equity": []}
        ctx["start_in"].value = "2025-03-04 01:00"
        app._start(ctx)
        assert list(ctx["eq_src"].data["x"]) == []

    def test_the_equity_figure_stays_in_the_page_below_the_panes(self, zig_ctx, app):
        """Adding a pane must not push the curve out of the layout."""
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        root = zig_ctx["doc"].roots[0]
        assert any(m is zig_ctx["eq"] for m in _walk(root))
        assert list(zig_ctx["eq_src"].data["x"]) == []   # the session has no closed trades yet

    def test_the_curve_ends_where_the_stats_say_the_run_finished(self, ctx, app):
        """One number, two places. The panel plots the cumulative net return the Stats div
        reports, so the last point of the curve is that figure rather than a scaled echo of it -
        which is what let the panel be labelled as something the code never computed."""
        ctx["start_in"].value = "2025-03-03 00:00"
        ctx["cost_in"].value = "0"
        app._start(ctx)
        for _ in range(3):
            app._call(ctx, lambda s: s.decide("long"))
            app._call(ctx, lambda s: s.step(2))
            app._call(ctx, lambda s: s.decide("flat"))
            app._call(ctx, lambda s: s.step())
        s = ctx["session"]
        assert len(s.trades) == 3
        assert ctx["eq_src"].data["equity"][-1] == pytest.approx(s.stats()["net_bps"])

    def test_the_title_promises_only_what_the_panel_does(self, ctx):
        """There was never a log scale: `figure` was built with the default linear one, and
        cumulative return falls below zero on a losing run, which a log axis cannot draw. The
        quantity is a return, not an account balance, and it is now said in the same bps the
        rest of the page uses."""
        title = ctx["eq"].title.text.lower()
        assert "log" not in title and "equity" not in title
        assert "return" in title and "bps" in title


class TestRestoreAndHonesty:
    """The setup comes back, and it changes nothing about the money."""

    @staticmethod
    def _fresh(app, tmp_path, bars, settings, name="a"):
        """A separate directory per run, so two apps in one test cannot share a trade file."""
        root = tmp_path / name
        root.mkdir()
        (root / "indicators.json").write_text(json.dumps(settings), encoding="utf-8")
        return app.init(Document(), bars=bars, trades_path=root / "trades.csv",
                        session_path=root / "session.json",
                        indicators_path=root / "indicators.json")

    @staticmethod
    def _play(app, ctx):
        ctx["start_in"].value = "2025-03-03 08:00"
        app._start(ctx)
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.step(5))
        app._call(ctx, lambda s: s.decide("short"))
        app._call(ctx, lambda s: s.step(5))
        app._call(ctx, lambda s: s.decide("flat"))
        app._call(ctx, lambda s: s.undo())
        app._call(ctx, lambda s: s.stop("session_end"))
        return mb.load_trades(ctx["trades_path"])

    def test_a_saved_setup_comes_back_on_the_next_load(self, tmp_path, app):
        settings = [{"id": "ema", "params": {"period": 20}},
                    {"id": "ema", "params": {"period": 200}},
                    {"id": "rsi", "params": {"period": 14}}]
        ctx = self._fresh(app, tmp_path, zigzag_bars(240), settings)
        assert [{"id": i["id"], "params": i["params"]} for i in ctx["indicators"]] == settings
        _start_step(app, ctx, "2025-03-03 08:00")
        lines = [r for r in ctx["fig"].renderers if getattr(r, "name", "") == "indicator"]
        assert len(lines) == 2 and len(ctx["pane_box"].children) == 1
        assert len(ctx["ind_list_box"].children) == 3

    def test_a_restored_instance_is_drawn_not_just_listed(self, tmp_path, app):
        ctx = self._fresh(app, tmp_path, zigzag_bars(240),
                          [{"id": "rsi", "params": {"period": 14}}])
        s = _start_step(app, ctx, "2025-03-03 08:00")
        data = ctx["indicators"][0]["src"].data
        assert list(data["x"]) == [i + 0.5 for i in range(s.warm_i, s.cursor + 1)]
        assert np.isfinite(data["rsi"][14:]).all()

    def test_a_malformed_file_starts_clean_and_is_left_alone(self, tmp_path, app):
        """A damaged preference file must not stop a replay, and reading it is not editing it."""
        root = tmp_path / "broken"
        root.mkdir()
        (root / "indicators.json").write_text("{not json", encoding="utf-8")
        ctx = app.init(Document(), bars=zigzag_bars(240), trades_path=root / "trades.csv",
                       session_path=root / "session.json",
                       indicators_path=root / "indicators.json")
        assert ctx["indicators"] == []
        assert "indicators.json" in ctx["status"].text
        assert (root / "indicators.json").read_text(encoding="utf-8") == "{not json"
        assert ctx["session"] is None                  # and the app is otherwise untouched

    def test_a_file_that_is_not_even_text_still_leaves_a_working_page(self, tmp_path, app):
        """`{not json` is readable and unintelligible; a stray encoding is neither. Both mean "this
        file cannot be used", both have to degrade to a note, and the next edit has to be able to
        save - otherwise one bad byte permanently costs the user their preferences file."""
        root = tmp_path / "binary"
        root.mkdir()
        (root / "indicators.json").write_bytes(b"\xff\xfenonsense")
        ctx = app.init(Document(), bars=zigzag_bars(240), trades_path=root / "trades.csv",
                       session_path=root / "session.json",
                       indicators_path=root / "indicators.json")
        assert ctx["indicators"] == [] and "indicators.json" in ctx["status"].text
        _start_step(app, ctx, "2025-03-03 08:00")
        _add(app, ctx, "EMA", period=20)
        assert json.loads((root / "indicators.json").read_text()) == \
            [{"id": "ema", "params": {"period": 20}}]

    def test_an_unknown_id_is_skipped_by_name_and_the_rest_survive(self, tmp_path, app):
        ctx = self._fresh(app, tmp_path, zigzag_bars(240),
                          [{"id": "ema", "params": {"period": 20}},
                           {"id": "macd", "params": {"fast": 12}}], name="stale")
        assert [i["id"] for i in ctx["indicators"]] == ["ema"]
        assert "macd" in ctx["status"].text
        saved = json.loads((tmp_path / "stale" / "indicators.json").read_text())
        assert [i["id"] for i in saved] == ["ema", "macd"]   # load writes nothing

    def test_an_out_of_range_period_in_the_file_is_skipped_with_a_note(self, tmp_path, app):
        ctx = self._fresh(app, tmp_path, zigzag_bars(240),
                          [{"id": "ema", "params": {"period": 99999}}], name="range")
        assert ctx["indicators"] == [] and "period" in ctx["status"].text

    def test_the_same_decisions_give_the_same_trades_with_indicators_on(self, tmp_path, app):
        """The spec's central promise, as data: overlays are reading aids. Two independent apps,
        the same bars, the same decisions, indicators on one side and off the other."""
        bars = zigzag_bars(240)
        settings = [{"id": "ema", "params": {"period": 20}},
                    {"id": "ema", "params": {"period": 200}},
                    {"id": "rsi", "params": {"period": 14}}]
        runs = {}
        for name, cfg in (("plain", []), ("shown", settings)):
            ctx = self._fresh(app, tmp_path, bars, cfg, name=name)
            runs[name] = self._play(app, ctx).drop(columns=["session_id"])
        assert runs["plain"].shape[0] == 2                    # the sequence really did trade
        assert runs["plain"].equals(runs["shown"])

    def test_touching_an_indicator_writes_no_trade_data(self, tmp_path, app):
        ctx = self._fresh(app, tmp_path, zigzag_bars(240), [], name="clean")
        _start_step(app, ctx, "2025-03-03 08:00")
        app._call(ctx, lambda s: s.decide("long"))
        before = (Path(ctx["trades_path"]).read_bytes(), Path(ctx["session_path"]).read_bytes())
        _add(app, ctx, "EMA", period=20)
        ctx["indicators"][0]["inputs"]["period"].value = "30"
        app._retune(ctx, ctx["indicators"][0])
        app._remove_indicator(ctx, ctx["indicators"][0])
        assert before == (Path(ctx["trades_path"]).read_bytes(),
                          Path(ctx["session_path"]).read_bytes())

    def test_a_stale_window_does_not_erase_another_ones_setup(self, tmp_path, app):
        """Two tabs, one file. The tab that has not seen the other's write is told rather than
        quietly winning, and it is not wedged afterwards: the collision becomes its new baseline,
        so the next change saves as usual."""
        ctx = self._fresh(app, tmp_path, zigzag_bars(240), [], name="twotabs")
        _start_step(app, ctx, "2025-03-03 08:00")
        _add(app, ctx, "EMA", period=20)
        other = [{"id": "rsi", "params": {"period": 14}}]
        app.ind.save_settings(other, ctx["indicators_path"])      # the second window writes
        # Typing in the row's box is the whole user action here, and calling `_retune` again
        # would be a second edit - which by design is allowed to save once the collision has
        # been adopted as this window's baseline.
        ctx["indicators"][0]["inputs"]["period"].value = "50"
        assert json.loads(Path(ctx["indicators_path"]).read_text()) == other
        assert "not saved" in ctx["status"].text
        assert ctx["indicators"][0]["params"]["period"] == 50     # the screen kept what we did
        _add(app, ctx, "EMA", period=8)
        saved = json.loads(Path(ctx["indicators_path"]).read_text())
        assert [i["id"] for i in saved] == ["ema", "ema"]        # and saving still works


class TestSharedChrome:
    """A pane is the same chart cut into pieces, so it must not grow its own controls.

    Every pane and the equity curve hold the price chart's `x_range` *object*. That is what makes
    them move together for free, and it is also what makes a default toolbar on them dangerous:
    a wheel over the RSI pane zooms the candles, and a Reset there re-frames the whole chart.
    Their gridlines came from their own tickers too, drawing vertical lines at round bar numbers
    that matched nothing labelled above them.
    """

    def test_a_pane_and_the_equity_curve_carry_no_tools(self, zig_ctx, app):
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI")
        assert list(zig_ctx["pane_box"].children[0].tools) == []
        assert list(zig_ctx["eq"].tools) == []

    def test_only_the_price_chart_offers_a_toolbar(self, zig_ctx, app):
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI")
        assert zig_ctx["pane_box"].children[0].toolbar_location is None
        assert zig_ctx["eq"].toolbar_location is None
        assert zig_ctx["fig"].toolbar_location == "right"      # one, where the candles are

    def test_the_price_chart_keeps_the_tools_the_panes_gave_up(self, zig_ctx, app):
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI")
        names = [type(t).__name__ for t in zig_ctx["fig"].tools]
        assert "WheelZoomTool" in names and "ResetTool" in names

    def test_a_panes_gridlines_land_on_the_labelled_bars(self, zig_ctx, app):
        """A `Grid` with no ticker of its own follows its axis's, so handing the pane the price
        chart's `FixedTicker` is what lines the two sets of vertical lines up."""
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI")
        ticker = zig_ctx["fig"].xaxis[0].ticker
        assert zig_ctx["pane_box"].children[0].xaxis[0].ticker is ticker
        assert zig_ctx["eq"].xaxis[0].ticker is ticker
        assert zig_ctx["pane_box"].children[0].xgrid[0].ticker is None   # so it follows the axis

    def test_a_narrower_canvas_re_labels_the_axis(self, ctx, app):
        """The label gap is computed from `fig.width`, and `sizing_mode="stretch_width"` replaces
        that with the width the browser measured. A resize therefore changes how many labels fit,
        which the axis only learns if something is watching for it: panning re-labels, resizing
        did not, and the chart kept the label set it was born with."""
        _start_step(app, ctx, "2025-03-04 01:00")
        wide = list(ctx["fig"].xaxis[0].ticker.ticks)
        assert wide
        ctx["fig"].width = 480
        assert list(ctx["fig"].xaxis[0].ticker.ticks) != wide


class TestInstanceColours:
    """Colour is allocated per line drawn, not per instance listed.

    The palette has six entries and one instance can draw several lines, so an instance's colours
    have to be a block of them: two MACDs would otherwise both start on the same colour, and the
    row's swatch - which showed the instance's position rather than its lines - would name only
    the first of the three colours its own pane is drawn in. Single-series indicators are
    unaffected, which is what the two-EMA test above already pins.
    """

    @pytest.fixture
    def pair_ctx(self, tmp_path, app):
        """A MACD-shaped overlay registered just long enough to be added twice."""
        IND.register(IND.Indicator(
            id="_pair", label="Pair", kind="overlay",
            params=(IND.Param("period", "period", 5, 1, 500),),
            compute=lambda bars, period: {"fast": IND.ema(bars["close"], period),
                                          "slow": IND.ema(bars["close"], period * 2)},
            series=("fast", "slow")))
        try:
            ctx = app.init(Document(), bars=zigzag_bars(240), trades_path=tmp_path / "t.csv",
                           session_path=tmp_path / "s.json",
                           indicators_path=tmp_path / "i.json")
            _start_step(app, ctx, "2025-03-03 08:00")
            yield ctx
        finally:
            IND.INDICATORS.pop("_pair", None)

    @staticmethod
    def _lines(ctx):
        return [r.glyph.line_color for r in ctx["fig"].renderers
                if getattr(r, "name", "") == "indicator"]

    def test_each_line_of_an_instance_takes_its_own_colour(self, pair_ctx, app):
        _add(app, pair_ctx, "Pair")
        assert self._lines(pair_ctx) == [IND.PALETTE[0], IND.PALETTE[1]]

    def test_two_instances_do_not_share_a_colour(self, pair_ctx, app):
        """The collision the old rule hid: with two lines each, instance 1 started where instance
        0 had only just finished, so both drew a PALETTE[1] line."""
        _add(app, pair_ctx, "Pair")
        _add(app, pair_ctx, "Pair", period=20)
        cols = self._lines(pair_ctx)
        assert cols == [IND.PALETTE[j] for j in range(4)]
        assert len(set(cols)) == 4

    def test_a_row_swatch_shows_every_colour_that_instance_draws(self, pair_ctx, app):
        _add(app, pair_ctx, "Pair")
        _add(app, pair_ctx, "Pair", period=20)
        rows = pair_ctx["ind_list_box"].children
        first, second = rows[0].children[0].text, rows[1].children[0].text
        assert IND.PALETTE[0] in first and IND.PALETTE[1] in first
        assert IND.PALETTE[2] not in first and IND.PALETTE[3] not in first
        assert IND.PALETTE[2] in second and IND.PALETTE[3] in second


class TestEmptyRegistry:
    """An app with nothing to add is a valid state, not a crash.

    `build_app` took the dropdown's first option by index, so removing the last registered
    indicator would have taken the whole page down - the one failure mode that this module's
    own extensibility makes reachable, since a registry is meant to be edited.
    """

    def test_nothing_to_add_leaves_the_controls_inert_and_the_replay_working(
            self, tmp_path, app, monkeypatch):
        monkeypatch.setattr(IND, "INDICATORS", {})
        ctx = app.init(Document(), bars=zigzag_bars(240), trades_path=tmp_path / "t.csv",
                       session_path=tmp_path / "s.json",
                       indicators_path=tmp_path / "i.json")
        assert ctx["ind_sel"].value == "" and ctx["ind_add"].disabled is True
        assert ctx["ind_param_box"].children == [] and ctx["ind_list_box"].children == []
        app._add_indicator(ctx)                       # the button is disabled, the path is not
        assert ctx["indicators"] == [] and "no indicators" in ctx["status"].text
        _start_step(app, ctx, "2025-03-03 08:00")     # the replay itself is untouched
        assert ctx["session"].cursor > 0 and ctx["pane_box"].children == []
