import numpy as np
import pandas as pd

from alpharesearch.charting import bar_ticks, candle_data, LABEL_PX, min_label_gap, UP, DOWN
from tests.conftest import synth_week_bars


def _bars():
    idx = pd.date_range("2025-03-03 06:00", periods=2, freq="5min")
    return pd.DataFrame({"open": [100.0, 102.0], "high": [101.0, 103.0],
                         "low": [99.0, 101.0], "close": [100.5, 101.5],
                         "volume": [0.0, 0.0]}, index=idx)


def test_candle_data_shapes_and_direction():
    d = candle_data(_bars())
    assert (d["top"][0], d["bottom"][0]) == (100.5, 100.0)   # up bar
    assert (d["top"][1], d["bottom"][1]) == (102.0, 101.5)   # down bar
    assert list(d["color"]) == [UP, DOWN]
    # right edge is one bar width (5 min) past the timestamp
    assert d["right"][0] - d["left"][0] == np.timedelta64(5 * 60 * 10**6, "ns")
    assert d["stamp"][0].startswith("2025-03-03 06:00")


def test_candle_data_empty():
    empty = _bars().iloc[:0]
    d = candle_data(empty)
    assert len(d["open"]) == 0


def test_candle_data_pos_draws_one_unit_apart():
    """With positions, a bar is exactly one unit wide, so non-trading time takes no space
    and a 15m/1h/1d grid is not drawn as 5-minute slivers."""
    d = candle_data(_bars(), pos=np.arange(2))
    assert list(d["left"]) == [0, 1] and list(d["right"]) == [1, 2]
    assert list(d["center"]) == [0.5, 1.5]            # the wick is vertical, not a diagonal
    assert d["stamp"][0].startswith("2025-03-03 06:00")   # the real time is still carried
    assert list(d["color"]) == [UP, DOWN]


def test_candle_data_pos_may_start_anywhere():
    # the replay draws absolute positions, so a bar keeps its x as the window slides
    d = candle_data(_bars(), pos=np.arange(10, 12))
    assert list(d["left"]) == [10, 11] and list(d["right"]) == [11, 12]


def test_candle_data_without_pos_keeps_the_datetime_layout():
    d = candle_data(_bars())
    assert pd.api.types.is_datetime64_any_dtype(pd.Series(d["left"]))
    assert d["right"][0] - d["left"][0] == np.timedelta64(5 * 60 * 10**6, "ns")
    assert d["center"][0] - d["left"][0] == np.timedelta64(int(2.5 * 60 * 10**6), "ns")


def test_candle_data_empty_with_pos():
    d = candle_data(_bars().iloc[:0], pos=np.arange(0))
    assert len(d["left"]) == 0 and len(d["open"]) == 0


class TestBarTicks:
    """`bar_ticks` decides where a bar-index axis gets its labels, adaptively."""

    def test_empty_index_has_no_ticks(self):
        assert bar_ticks(pd.DatetimeIndex([])) == ([], {})

    def test_a_multi_day_window_ticks_the_first_bar_of_each_trading_day(self):
        idx = synth_week_bars("2025-03-03", n_days=5, n_bars=12).index
        ticks, labels = bar_ticks(idx)
        assert ticks == [0, 12, 24, 36, 48]              # one per day, at its own bar
        assert labels[0] == idx[0].strftime("%a %d/%m")
        assert labels[48] == idx[48].strftime("%a %d/%m")
        assert set(labels) == set(ticks)

    def test_a_shorter_window_ticks_hours_and_names_the_date_only_on_a_day_start(self):
        idx = synth_week_bars("2025-03-03", n_days=2, n_bars=48).index   # 2 days x 4 hours
        ticks, labels = bar_ticks(idx)
        assert ticks == list(range(0, 96, 12))           # every hour start, no day-only mode
        assert labels[0] == idx[0].strftime("%a %d/%m %H:%M")   # Thursday 06:00
        assert labels[48] == idx[48].strftime("%a %d/%m %H:%M")  # Friday 06:00
        assert labels[12] == "07:00"                    # mid-day: time only

    def test_a_zoomed_window_falls_back_to_a_stride(self):
        idx = synth_week_bars("2025-03-03", n_days=1, n_bars=12).index   # one hour of bars
        ticks, labels = bar_ticks(idx)
        assert ticks == list(range(12))
        assert labels[0] == "06:00" and labels[11] == "06:55"

    def test_label_count_stays_readable_when_the_window_is_long(self):
        idx = synth_week_bars("2025-03-03", n_days=30, n_bars=12).index  # 30 day starts
        for max_labels in (6, 12):
            ticks, labels = bar_ticks(idx, max_labels=max_labels)
            assert 0 < len(ticks) <= max_labels
            assert set(ticks) <= set(range(0, 360, 12))  # still only day starts
            assert set(labels) == set(ticks)

    def test_start_shifts_every_position(self):
        # the replay draws at absolute bar indices, so a slice starting at bar 100 must be
        # labelled at 100, not at 0
        idx = synth_week_bars("2025-03-03", n_days=5, n_bars=12).index
        rel_ticks, rel_labels = bar_ticks(idx)
        ticks, labels = bar_ticks(idx, start=100)
        assert ticks == [t + 100 for t in rel_ticks]
        assert labels == {t + 100: rel_labels[t] for t in rel_ticks}

    def test_every_label_names_the_bar_it_sits_on(self):
        idx = synth_week_bars("2025-03-03", n_days=2, n_bars=48).index
        ticks, labels = bar_ticks(idx, max_labels=12)
        for t in ticks:
            assert labels[t] in (idx[t].strftime("%H:%M"), idx[t].strftime("%a %d/%m %H:%M"),
                                 idx[t].strftime("%a %d/%m"))

    @staticmethod
    def _index(days):
        """One index out of (start, n_bars) sessions, so a frame can hold a stub day."""
        out = pd.DatetimeIndex([])
        for start, k in days:
            out = out.append(pd.date_range(start, periods=k, freq="5min"))
        return out

    def test_min_gap_is_the_room_a_label_needs_in_bars(self):
        assert min_label_gap(160, 1180) == int(np.ceil(LABEL_PX * 160 / 1180))
        assert min_label_gap(1, 1180) == 1          # never zero: labels always need a bar
        assert min_label_gap(1400, 1180) > min_label_gap(160, 1180)   # more bars, more room

    def test_ticks_are_never_closer_than_the_gap_allows(self):
        idx = synth_week_bars("2025-03-03", n_days=2, n_bars=48).index   # hours every 12 bars
        ticks, _ = bar_ticks(idx, min_gap=25)
        assert ticks and all(b - a >= 25 for a, b in zip(ticks, ticks[1:]))
        assert 12 not in ticks and 24 not in ticks      # too near the tick before them

    def test_a_stub_day_yields_its_label_to_the_session_behind_it(self):
        # Fri 48 bars, the Saturday stub 2, Mon 48, Tue 48: naming the stub would print
        # "Sat 08/03" on top of "Mon 03/10" and say less
        idx = self._index([("2025-03-07 06:00", 48), ("2025-03-08 06:00", 2),
                           ("2025-03-10 06:00", 48), ("2025-03-11 06:00", 48)])
        ticks, labels = bar_ticks(idx, min_gap=8)
        assert 48 not in ticks and 50 in ticks
        assert labels[50] == idx[50].strftime("%a %d/%m") == "Mon 10/03"

    def test_a_label_that_would_hang_off_the_edge_is_dropped(self):
        idx = synth_week_bars("2025-03-03", n_days=5, n_bars=48).index
        ticks, _ = bar_ticks(idx, min_gap=8)
        assert 0 not in ticks and 48 in ticks              # the first day starts at the edge
        assert ticks and max(ticks) <= len(idx) - 1 - 4

    def test_the_axis_never_ends_up_with_no_labels_at_all(self):
        idx = synth_week_bars("2025-03-03", n_days=5, n_bars=12).index
        ticks, labels = bar_ticks(idx, min_gap=500)         # wider than the whole window
        assert len(ticks) == 1 and 0 <= ticks[0] < len(idx)
        assert labels[ticks[0]]


class TestNarrowCanvas:
    """A canvas narrower than the plot's nominal width asks for more bar room per label.

    `sizing_mode="stretch_width"` hands the model the measured width, so the same week shown in
    a side-by-side window has to fit its day labels into ~500 pixels instead of 1180. The gap
    grows with the request - and a gap wider than a trading day has to thin the days, not
    erase them. The fallback above is for a window too small to name; this is a window a week
    wide, where one label out of seven is a bug rather than a last resort.
    """

    # a week of hourly bars: 23-25 bar days, which is what XAUUSD looks like at tf="1h"
    HOUR_WEEK = pd.date_range("2025-06-02 01:00", periods=168, freq="h")

    def test_the_measured_collapse_at_five_hundred_pixels(self):
        """The sign-off capture was 867 device pixels at a Retina scale, i.e. a ~500 CSS pixel
        canvas. Every 24-bar day came out narrower than the 33 bars a label then needed, so all
        seven were dropped at once and a week of price action printed a single date."""
        gap = min_label_gap(len(self.HOUR_WEEK), 500)
        assert gap > 24                                 # the trap: no day clears it
        ticks, labels = bar_ticks(self.HOUR_WEEK, start=0, min_gap=gap)
        assert len(ticks) >= 3                          # thinned, not emptied
        assert set(ticks) == set(labels)

    def test_thinning_still_keeps_the_labels_apart(self):
        """Naming more days is only allowed as far as they do not print over each other."""
        gap = min_label_gap(len(self.HOUR_WEEK), 500)
        ticks, _ = bar_ticks(self.HOUR_WEEK, start=0, min_gap=gap)
        assert all(b - a >= gap for a, b in zip(ticks, ticks[1:]))

    def test_a_canvas_wide_enough_for_every_day_is_left_alone(self):
        gap = min_label_gap(len(self.HOUR_WEEK), 1180)
        ticks, _ = bar_ticks(self.HOUR_WEEK, start=0, min_gap=gap)
        assert len(ticks) == 6                          # what the fitted app opens with
