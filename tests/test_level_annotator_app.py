"""Smoke tests for the annotator app: wiring, mode switching and the draw/drag/delete
callbacks. These drive the callback functions directly with synthetic events, so they
catch Bokeh API drift and logic bugs without a browser. Drag *feel* is checked by hand
(Task 6 of the plan); nothing here proves the pixels.
"""
import importlib.util
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from bokeh.document import Document

from alpharesearch import annotation as an

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location(
        "level_annotator_app", str(ROOT / "scripts" / "level_annotator_app.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ctx(tmp_path, synth_week, app):
    """A live app over three synthetic weeks, with the first week loaded."""
    bars = pd.concat([synth_week("2025-03-03"), synth_week("2025-03-10"),
                      synth_week("2025-03-17")])
    doc = Document()
    out = app.init(doc, bars=bars, levels_path=tmp_path / "levels.csv",
                   queue_path=tmp_path / "queue.json", rng=np.random.default_rng(0))
    out["doc"] = doc
    return out


def click(ctx, app, price, mode):
    app._set_mode(ctx, mode)
    app._on_tap(ctx, types.SimpleNamespace(x=ctx["x0"], y=price))


def press(ctx, app, price, mode="move"):
    """Put the pointer down at `price`, which is where a drag begins in Move mode."""
    app._set_mode(ctx, mode)
    app._on_pan(ctx, "start", types.SimpleNamespace(x=ctx["x0"], y=price))


def move_to(ctx, app, price, x=None):
    app._on_pan(ctx, "move", types.SimpleNamespace(x=ctx["x0"] if x is None else x,
                                                   y=price))


def release(ctx, app, price, x=None):
    app._on_pan(ctx, "end", types.SimpleNamespace(x=ctx["x0"] if x is None else x,
                                                  y=price))


def drag(ctx, app, old_price, new_price):
    """One whole gesture: grab the level sitting at `old_price`, drag it, let go."""
    press(ctx, app, old_price)
    move_to(ctx, app, new_price)
    release(ctx, app, new_price)


def level_ys(ctx, i=0):
    return list(ctx["line_srcs"][i].data["y"])


def saved(ctx):
    return list(an.levels_for_week(ctx["levels_path"], ctx["week_start"])["price"])


class TestBuild:
    def test_root_is_added_and_a_week_is_loaded(self, ctx):
        assert len(ctx["doc"].roots) == 1
        assert ctx["monday"] in [pd.Timestamp("2025-03-03"), pd.Timestamp("2025-03-10"),
                                 pd.Timestamp("2025-03-17")]
        assert len(ctx["bar_src"].data["open"]) == 60        # 5 days x 12 bars

    def test_add_mode_is_the_default(self, ctx):
        assert ctx["mode"] == "add"
        assert ctx["fig"].toolbar.active_drag is ctx["tools"]["pan"]
        assert ctx["handles"].visible is False

    def test_no_lines_are_rendered_for_a_fresh_week(self, ctx):
        assert an.levels_for_week(ctx["levels_path"], ctx["week_start"]).empty
        assert ctx["prices"] == []

    def test_no_line_holds_a_nan_break(self, ctx, app):
        """A NaN segment break poisons a renderer's bounds, and Bokeh then hit-tests
        nothing at all on it, so each level keeps its own clean two-point source."""
        click(ctx, app, 100.0, "add")
        click(ctx, app, 101.0, "add")
        drawn = [src.data["y"] for src in ctx["line_srcs"] if len(src.data["y"])]
        assert drawn == [[100.0, 100.0], [101.0, 101.0]]
        assert all(np.isfinite(v) for ys in drawn for v in ys)


class TestModeSwitching:
    def test_move_mode_frees_the_left_button_for_the_level_drag(self, ctx, app):
        app._set_mode(ctx, "move")
        assert ctx["fig"].toolbar.active_drag is None
        assert ctx["handles"].visible is True

    def test_leaving_move_mode_gives_the_drag_back_to_pan(self, ctx, app):
        app._set_mode(ctx, "move")
        app._set_mode(ctx, "add")
        assert ctx["fig"].toolbar.active_drag is ctx["tools"]["pan"]
        assert ctx["handles"].visible is False


class TestAddAndDelete:
    def test_click_adds_one_level(self, ctx, app):
        click(ctx, app, 101.5, "add")
        assert list(an.levels_for_week(ctx["levels_path"], ctx["week_start"])["price"]) == [101.5]
        assert ctx["prices"] == [101.5]
        assert ctx["line_renderers"][0].visible is True

    def test_two_clicks_add_two_levels(self, ctx, app):
        click(ctx, app, 101.0, "add")
        click(ctx, app, 100.0, "add")
        assert ctx["prices"] == [100.0, 101.0]               # rendered low to high

    def test_clicking_the_same_price_twice_does_not_duplicate(self, ctx, app):
        click(ctx, app, 101.5, "add")
        click(ctx, app, 101.5, "add")
        assert len(an.levels_for_week(ctx["levels_path"], ctx["week_start"])) == 1

    def test_a_click_with_no_price_under_it_is_ignored_silently(self, ctx, app):
        """A tap in the axis margins reaches the server as NaN; nagging about a bad
        price would be noise, since the user never meant to draw there."""
        app._on_tap(ctx, types.SimpleNamespace(x=ctx["x0"], y=float("nan")))
        assert an.levels_for_week(ctx["levels_path"], ctx["week_start"]).empty
        assert "nan" not in ctx["status"].text

    def test_a_click_far_outside_the_week_range_is_not_saved(self, ctx, app):
        click(ctx, app, 9000.0, "add")
        assert an.levels_for_week(ctx["levels_path"], ctx["week_start"]).empty
        assert "outside" in ctx["status"].text               # the user is told why

    def test_the_price_label_is_fully_inside_the_canvas(self, ctx, app):
        """A label anchored to the week's right edge draws to the right of that anchor,
        which is off the canvas: in the browser 3296.828 showed up as "32".
        """
        click(ctx, app, 101.0, "add")
        assert ctx["labels"][0].text_align == "right"
        assert ctx["labels"][0].x == ctx["x1"]

    def test_delete_click_near_a_line_removes_it(self, ctx, app):
        click(ctx, app, 101.0, "add")
        click(ctx, app, 101.0004, "delete")                  # within DELETE_TOL_PCT
        assert an.levels_for_week(ctx["levels_path"], ctx["week_start"]).empty

    def test_delete_click_in_blank_space_keeps_the_line(self, ctx, app):
        click(ctx, app, 101.0, "add")
        click(ctx, app, 98.0, "delete")                      # nowhere near the line
        assert ctx["prices"] == [101.0]


class TestDrag:
    def test_dragging_a_line_rewrites_the_row(self, ctx, app):
        click(ctx, app, 101.0, "add")
        drag(ctx, app, 101.0, 101.75)
        assert saved(ctx) == [101.75]
        assert ctx["prices"] == [101.75]

    def test_a_dragged_level_stays_horizontal(self, ctx, app):
        click(ctx, app, 101.0, "add")
        drag(ctx, app, 101.0, 101.75)
        assert level_ys(ctx) == [101.75, 101.75]
        assert list(ctx["line_srcs"][0].data["x"]) == [ctx["x0"], ctx["x1"]]

    def test_dragging_sideways_moves_nothing_but_the_price(self, ctx, app):
        """Only the vertical position of the pointer means anything: a level spans the
        whole week, so sideways motion must not shift its ends or tilt it."""
        click(ctx, app, 101.0, "add")
        press(ctx, app, 101.0)
        move_to(ctx, app, 101.0, x=ctx["x1"])
        release(ctx, app, 101.4, x=ctx["x1"])
        assert saved(ctx) == [101.4]
        assert list(ctx["line_srcs"][0].data["x"]) == [ctx["x0"], ctx["x1"]]
        assert level_ys(ctx) == [101.4, 101.4]

    def test_the_line_follows_the_cursor_before_the_release(self, ctx, app):
        """A drag that shows nothing on screen reads as a broken control, so the line
        previews where the pointer is - but the file waits for the release."""
        click(ctx, app, 101.0, "add")
        press(ctx, app, 101.0)
        move_to(ctx, app, 101.75)
        assert level_ys(ctx) == [101.75, 101.75]
        assert saved(ctx) == [101.0]
        release(ctx, app, 101.75)
        assert saved(ctx) == [101.75]

    def test_pressing_in_blank_space_grabs_nothing(self, ctx, app):
        click(ctx, app, 101.0, "add")
        press(ctx, app, 98.0)
        assert ctx["grabbed"] is None
        move_to(ctx, app, 102.0)
        release(ctx, app, 102.0)
        assert saved(ctx) == [101.0]

    def test_the_grab_is_a_few_pixels_wide(self, ctx, app):
        """Hitting a two-pixel line with a pointer is fiddly, so the press may land a
        handful of pixels above or below it and still take hold."""
        click(ctx, app, 101.0, "add")
        tol = app.grab_tolerance(ctx)
        press(ctx, app, 101.0 + 0.9 * tol)
        assert ctx["grabbed"] == 101.0
        press(ctx, app, 101.0 + 3 * tol)
        assert ctx["grabbed"] is None

    def test_pressing_and_releasing_on_the_spot_writes_nothing(self, ctx, app, monkeypatch):
        click(ctx, app, 101.0, "add")
        calls = []
        monkeypatch.setattr(app, "update_level", lambda *a, **k: calls.append(a))
        press(ctx, app, 101.0)
        release(ctx, app, 101.0)
        assert calls == []
        assert saved(ctx) == [101.0]

    def test_dragging_one_level_leaves_the_others_alone(self, ctx, app):
        click(ctx, app, 100.0, "add")
        click(ctx, app, 101.0, "add")
        drag(ctx, app, 100.0, 100.5)
        assert saved(ctx) == [100.5, 101.0]
        assert level_ys(ctx, 0) == [100.5, 100.5]
        assert level_ys(ctx, 1) == [101.0, 101.0]

    def test_dragging_onto_another_level_collapses_them(self, ctx, app):
        click(ctx, app, 100.0, "add")
        click(ctx, app, 101.0, "add")
        drag(ctx, app, 100.0, 101.0)
        assert ctx["prices"] == [101.0]

    def test_dragging_beyond_the_sandbox_snaps_back(self, ctx, app):
        click(ctx, app, 101.0, "add")
        drag(ctx, app, 101.0, 9000.0)
        assert saved(ctx) == [101.0]
        assert level_ys(ctx) == [101.0, 101.0]          # the line is restored on screen

    def test_a_drag_ignored_outside_move_mode_changes_nothing(self, ctx, app):
        click(ctx, app, 101.0, "add")
        press(ctx, app, 101.0, mode="add")
        move_to(ctx, app, 101.75)
        release(ctx, app, 101.75)
        assert saved(ctx) == [101.0]

    def test_switching_modes_abandons_a_half_finished_drag(self, ctx, app):
        click(ctx, app, 101.0, "add")
        press(ctx, app, 101.0)
        assert ctx["grabbed"] == 101.0
        app._set_mode(ctx, "add")
        assert ctx["grabbed"] is None
        release(ctx, app, 101.75)
        assert saved(ctx) == [101.0]


class TestRandomWeekButton:
    def test_each_press_shows_a_different_week_until_the_rotation_wraps(self, ctx, app):
        seen = [ctx["monday"]]
        for _ in range(3):
            app._random_week(ctx)
            seen.append(ctx["monday"])
        assert len(set(seen[:3])) == 3                        # no repeats before the wrap
        assert len(an.load_queue(ctx["queue_path"], ctx["weeks"])) == 2   # refilled, popped

    def test_loading_a_week_fits_the_view_to_that_week(self, ctx, app):
        """A week jump must re-fit the chart. Assigning to a DataRange1d turns off
        auto-ranging for good - Bokeh says so in its own source - so the app computes the
        fit itself instead of hoping the view re-reads the data. Getting this wrong showed
        up in the browser as an empty canvas with no axis labels either.
        """
        ctx["fig"].x_range.start = 0.0                        # simulate a user zoom
        ctx["fig"].y_range.end = 100.0
        app._random_week(ctx)
        xspan, yspan = ctx["x1"] - ctx["x0"], ctx["hi"] - ctx["lo"]
        assert ctx["fig"].x_range.start == ctx["x0"] - xspan * app.X_PAD
        assert ctx["fig"].x_range.end == ctx["x1"] + xspan * app.X_PAD
        assert ctx["fig"].y_range.start == pytest.approx(ctx["lo"] - yspan * app.Y_PAD)
        assert ctx["fig"].y_range.end == pytest.approx(ctx["hi"] + yspan * app.Y_PAD)


class TestBarIndexAxis:
    """The week is drawn at bar positions, so the ~23h gaps between the fixture's trading
    days take no more room than any other bar, while the axis still reads as real time.
    """

    @staticmethod
    def week(ctx):
        return ctx["bars"].loc[ctx["week_start"]:ctx["week_end"]]

    def test_the_week_is_drawn_one_unit_apart(self, ctx):
        n = len(ctx["bar_src"].data["open"])
        assert list(np.asarray(ctx["bar_src"].data["left"])) == list(range(n))
        assert ctx["x0"] == 0 and ctx["x1"] == n
        assert len(set(self.week(ctx).index.normalize())) > 1     # the frame has day gaps

    def test_the_fitted_view_is_in_the_same_units_as_the_chart(self, ctx, app):
        xr = ctx["fig"].x_range
        span = xr.end - xr.start
        assert span == pytest.approx((ctx["x1"] - ctx["x0"]) * (1 + 2 * app.X_PAD), rel=0.02)

    def test_the_axis_is_labelled_with_the_real_time_of_each_tick(self, ctx):
        week = self.week(ctx)
        ax = ctx["fig"].xaxis[0]
        labels = ax.major_label_overrides
        assert 0 < len(ax.ticker.ticks) <= 12
        assert set(ax.ticker.ticks) <= set(range(len(week)))
        for t in ax.ticker.ticks:
            ts = week.index[t]
            assert labels[t] in (ts.strftime("%H:%M"), ts.strftime("%a %d/%m %H:%M"),
                                 ts.strftime("%a %d/%m"))

    def test_the_labels_have_room_to_breathe(self, ctx, app):
        """A week is 1,400 bars across 1,180 pixels, so the room one label needs is a
        fraction of a bar: without the gap the app works out from the plot width, five day
        names print over each other at the left edge."""
        ax = ctx["fig"].xaxis[0]
        xr = ctx["fig"].x_range
        n = len(self.week(ctx))
        hi, lo = min(int(np.ceil(xr.end)), n), max(int(np.floor(xr.start)), 0)
        gap = app.min_label_gap(hi - lo, ctx["fig"].width)
        ticks = sorted(ax.ticker.ticks)
        assert all(b - a >= gap for a, b in zip(ticks, ticks[1:]))
        assert ax.major_label_orientation in (0, "horizontal")

    def test_levels_still_record_the_real_week(self, ctx, app):
        """Positions are a display choice: the saved row must stay in timestamps, or every
        later study reading drawn_levels.csv would lose the week it belongs to."""
        click(ctx, app, 101.0, "add")
        rows = an.levels_for_week(ctx["levels_path"], ctx["week_start"])
        assert rows["week_start"].iloc[0] == pd.Timestamp(ctx["week_start"])
        assert rows["week_end"].iloc[0] == pd.Timestamp(ctx["week_end"])


class TestStartupErrors:
    def test_a_damaged_levels_file_stops_the_app_from_starting(self, tmp_path, app, synth_week):
        bars = pd.concat([synth_week("2025-03-03"), synth_week("2025-03-10")])
        p = tmp_path / "levels.csv"
        p.write_text("week_start,week_end,price,created_at\n"
                     "2025-03-03 06:00,2025-03-07 06:55,not-a-number,2026-12-07 15:04:00\n")
        with pytest.raises(an.MalformedLevelsError):
            app.init(Document(), bars=bars, levels_path=p,
                     queue_path=tmp_path / "q.json", rng=np.random.default_rng(0))

    def test_no_complete_weeks_raises_rather_than_showing_an_empty_chart(
            self, tmp_path, app, synth_week):
        with pytest.raises(RuntimeError, match="no complete"):
            app.init(Document(), bars=synth_week("2025-03-03", n_days=2),
                     levels_path=tmp_path / "levels.csv",
                     queue_path=tmp_path / "q.json", rng=np.random.default_rng(0))
