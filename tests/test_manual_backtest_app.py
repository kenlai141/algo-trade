import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from bokeh.document import Document

from alpharesearch import config
from tests.conftest import synth_week_bars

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
                   session_path=tmp_path / "session.json")
    out["doc"] = doc
    return out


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
                       session_path=tmp_path / "session.json")
        ctx["start_in"].value = "2025-03-04 12:00"
        app._start(ctx)
        s = ctx["session"]
        assert len(ctx["bar_src"].data["open"]) == len(s.plotted) \
            == config.MANUAL_WARMUP_BARS + len(s.visible)
        xr = ctx["fig"].x_range
        bars_in_view = (xr.end - xr.start) / pd.Timedelta(minutes=5)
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
