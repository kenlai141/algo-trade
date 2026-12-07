"""Week enumeration, level store and random-week queue for the interactive annotator.

Everything here is pure pandas/numpy so the rules can be tested without a Bokeh
server. Spec: docs/superpowers/specs/2026-12-07-level-annotator-design.md
"""
import numpy as np
import pandas as pd
import pytest

from alpharesearch import annotation as an


class TestEnumerateWeeks:
    def test_one_full_week_gives_one_row(self, synth_week):
        w = an.enumerate_weeks(synth_week("2025-03-10"))
        assert len(w) == 1
        row = w.iloc[0]
        assert row["monday"] == pd.Timestamp("2025-03-10")
        assert row["week_start"] == pd.Timestamp("2025-03-10 06:00")
        assert row["week_end"] == pd.Timestamp("2025-03-14 06:55")
        assert row["n_bars"] == 60

    def test_week_spanning_year_boundary_is_not_split(self, synth_week):
        # Mon 2025-12-29 .. Fri 2026-01-02 is a single calendar week.
        w = an.enumerate_weeks(synth_week("2025-12-29"))
        assert len(w) == 1
        assert w.iloc[0]["monday"] == pd.Timestamp("2025-12-29")

    def test_incomplete_week_is_excluded(self, synth_week):
        assert an.enumerate_weeks(synth_week("2025-03-10", n_days=3)).empty

    def test_saturday_tail_bars_do_not_change_the_count(self, synth_week):
        # Five weekday dates plus a Saturday tail (the real data has one: the Friday
        # session runs to ~05:00 HKT Saturday). The tail must not disqualify the week.
        assert len(an.enumerate_weeks(synth_week("2025-03-10", n_days=6))) == 1

    def test_weeks_sorted_and_unique(self, synth_week):
        bars = pd.concat([synth_week("2025-03-10"), synth_week("2025-03-03")])
        w = an.enumerate_weeks(bars)
        assert list(w["monday"]) == [pd.Timestamp("2025-03-03"), pd.Timestamp("2025-03-10")]
        assert w["monday"].is_unique

    def test_saturday_only_bars_do_not_form_a_week(self):
        idx = pd.date_range("2025-03-15 06:00", periods=10, freq="5min")  # a Saturday
        bars = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5,
                             "close": 1.5, "volume": 0.0}, index=idx)
        assert an.enumerate_weeks(bars).empty


class TestLevelStore:
    def test_missing_file_loads_empty(self, tmp_path):
        got = an.load_levels(tmp_path / "nope.csv")
        assert got.empty
        assert list(got.columns) == an.LEVEL_COLUMNS

    def test_append_then_load_roundtrip(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.5123,
                        created_at="2026-12-07 15:04:00")
        got = an.load_levels(p)
        assert len(got) == 1
        assert got.loc[0, "price"] == 2640.512          # rounded to LEVEL_PRICE_DP
        assert got.loc[0, "week_start"] == pd.Timestamp("2025-03-10 06:00")
        assert got.loc[0, "created_at"] == pd.Timestamp("2026-12-07 15:04:00")

    def test_duplicate_level_in_same_week_is_a_noop(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.512)
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.512)
        assert len(an.load_levels(p)) == 1

    def test_same_price_in_a_different_week_is_a_new_row(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.5)
        an.append_level(p, "2025-03-17 06:00", "2025-03-21 06:55", 2640.5)
        assert len(an.load_levels(p)) == 2

    def test_levels_for_week_scopes_and_sorts(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2650.0)
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2610.0)
        an.append_level(p, "2025-03-17 06:00", "2025-03-21 06:55", 2620.0)
        got = an.levels_for_week(p, "2025-03-10 06:00")
        assert list(got["price"]) == [2610.0, 2650.0]

    def test_update_moves_the_price(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.0)
        an.update_level(p, "2025-03-10 06:00", 2640.0, 2645.5)
        assert list(an.levels_for_week(p, "2025-03-10 06:00")["price"]) == [2645.5]

    def test_update_onto_an_existing_level_collapses_rather_than_duplicates(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.0)
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2650.0)
        an.update_level(p, "2025-03-10 06:00", 2640.0, 2650.0)
        assert list(an.levels_for_week(p, "2025-03-10 06:00")["price"]) == [2650.0]

    def test_update_of_an_absent_level_raises(self, tmp_path):
        p = tmp_path / "levels.csv"
        with pytest.raises(KeyError):
            an.update_level(p, "2025-03-10 06:00", 2640.0, 2650.0)

    def test_delete_removes_exactly_one_row(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.0)
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2650.0)
        an.delete_level(p, "2025-03-10 06:00", 2640.0)
        assert list(an.levels_for_week(p, "2025-03-10 06:00")["price"]) == [2650.0]

    def test_delete_is_idempotent(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.0)
        an.delete_level(p, "2025-03-10 06:00", 9999.0)
        assert len(an.load_levels(p)) == 1

    def test_write_leaves_no_temp_files(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.0)
        assert sorted(f.name for f in tmp_path.iterdir()) == ["levels.csv"]

    def test_non_finite_price_is_rejected(self, tmp_path):
        p = tmp_path / "levels.csv"
        with pytest.raises(ValueError):
            an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", float("nan"))

    def test_malformed_file_raises_and_is_not_rewritten(self, tmp_path):
        p = tmp_path / "levels.csv"
        p.write_text("week_start,week_end,price,created_at\n"
                     "not-a-date,2025-03-14 06:55,2640.0,2026-12-07 15:04:00\n")
        before = p.read_text()
        with pytest.raises(an.MalformedLevelsError) as exc:
            an.load_levels(p)
        assert str(p) in str(exc.value)
        assert p.read_text() == before                 # untouched

    def test_missing_column_raises(self, tmp_path):
        p = tmp_path / "levels.csv"
        p.write_text("week_start,price\n2025-03-10 06:00,2640.0\n")
        with pytest.raises(an.MalformedLevelsError):
            an.load_levels(p)

    def test_error_names_the_offending_row(self, tmp_path):
        p = tmp_path / "levels.csv"
        p.write_text("week_start,week_end,price,created_at\n"
                     "2025-03-10 06:00,2025-03-14 06:55,2640.0,2026-12-07 15:04:00\n"
                     "2025-03-10 06:00,2025-03-14 06:55,abc,2026-12-07 15:04:00\n")
        with pytest.raises(an.MalformedLevelsError) as exc:
            an.load_levels(p)
        assert "3" in str(exc.value)                   # data row 2 == physical line 3


class TestValidatePrice:
    def test_inside_the_range_is_fine(self):
        an.validate_price(100.0, week_low=98.0, week_high=102.0)

    def test_within_the_sandbox_is_fine(self):
        # range 4.0, sandbox 10% -> 0.4 of slack
        an.validate_price(102.3, week_low=98.0, week_high=102.0)

    def test_outside_the_sandbox_is_rejected(self):
        with pytest.raises(ValueError):
            an.validate_price(2640.0, week_low=98.0, week_high=102.0)

    def test_zero_and_nan_are_rejected(self):
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                an.validate_price(bad, week_low=98.0, week_high=102.0)


def three_week_frame():
    mondays = pd.to_datetime(["2025-03-03", "2025-03-10", "2025-03-17"])
    return pd.DataFrame({"monday": mondays})


class TestWeekQueue:
    def test_first_pass_shows_every_week_once(self, tmp_path):
        p = tmp_path / "queue.json"
        weeks = three_week_frame()
        seen = [an.next_week(p, weeks, rng=np.random.default_rng(0))["monday"]
                for _ in range(3)]
        assert len(set(seen)) == 3

    def test_queue_reshuffles_after_being_emptied(self, tmp_path):
        p = tmp_path / "queue.json"
        weeks = three_week_frame()
        first = [an.next_week(p, weeks, rng=np.random.default_rng(0))["monday"]
                 for _ in range(3)]
        fourth = an.next_week(p, weeks, rng=np.random.default_rng(0))["monday"]
        assert fourth in set(first)                    # a new pass has begun

    def test_cursor_shrinks_as_weeks_are_shown(self, tmp_path):
        p = tmp_path / "queue.json"
        weeks = three_week_frame()
        an.next_week(p, weeks, rng=np.random.default_rng(0))
        assert len(an.load_queue(p, weeks)) == 2

    def test_cursor_survives_a_restart(self, tmp_path):
        p = tmp_path / "queue.json"
        weeks = three_week_frame()
        shown = [an.next_week(p, weeks, rng=np.random.default_rng(0))["monday"]
                 for _ in range(2)]
        third = an.next_week(str(p), weeks, rng=np.random.default_rng(0))["monday"]
        assert third not in shown
        assert len(set(shown + [third])) == 3

    def test_stale_entries_are_dropped_and_the_queue_refills(self, tmp_path):
        p = tmp_path / "queue.json"
        weeks = three_week_frame()
        p.write_text('{"pending": ["1999-01-04T00:00:00"]}')
        assert len(an.load_queue(p, weeks)) == 3

    def test_damaged_queue_raises(self, tmp_path):
        p = tmp_path / "queue.json"
        p.write_text("{not json")
        with pytest.raises(an.MalformedLevelsError):
            an.load_queue(p, three_week_frame())

    def test_next_week_row_matches_the_bars(self, tmp_path, synth_week):
        bars = pd.concat([synth_week("2025-03-03"), synth_week("2025-03-10")])
        weeks = an.enumerate_weeks(bars)
        row = an.next_week(tmp_path / "queue.json", weeks, rng=np.random.default_rng(0))
        sel = bars[(bars.index >= row["monday"])
                   & (bars.index < row["monday"] + pd.Timedelta(days=7))]
        assert row["week_start"] == sel.index.min()
        assert row["week_end"] == sel.index.max()
        assert row["n_bars"] == len(sel)
