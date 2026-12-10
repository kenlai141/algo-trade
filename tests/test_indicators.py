"""Pure indicator tests: registry, primitives, params. No Bokeh, no server."""
import numpy as np
import pandas as pd
import pytest

from alpharesearch import indicators as IND
from alpharesearch.features import rsi as feature_rsi
from tests.conftest import synth_week_bars, zigzag_bars


class TestPrimitives:
    def test_ema_is_the_ewm_the_rest_of_the_repo_already_uses(self):
        b = zigzag_bars(300)
        pd.testing.assert_series_equal(
            IND.ema(b["close"], 200), b["close"].ewm(span=200, adjust=False).mean())

    def test_ema_of_span_one_is_the_close_itself(self):
        b = zigzag_bars(50)
        pd.testing.assert_series_equal(IND.ema(b["close"], 1), b["close"])

    def test_rsi_delegates_to_the_feature_primitive(self):
        """One implementation. A second one drifts, and the chart would disagree with the study."""
        b = zigzag_bars(300)
        pd.testing.assert_series_equal(IND.rsi(b["close"], 14), feature_rsi(b["close"], 14))

    def test_rsi_needs_down_bars_and_that_is_documented_not_broken(self):
        up_only = synth_week_bars("2025-03-03", n_days=5, n_bars=48)["close"]
        assert not np.isfinite(IND.rsi(up_only, 14)).any()
        assert np.isfinite(IND.rsi(zigzag_bars(240)["close"], 14)).sum() > 200


class TestRegistry:
    def test_the_two_shipped_indicators_are_registered(self):
        assert set(IND.INDICATORS) >= {"ema", "rsi"}
        assert IND.get("ema").kind == "overlay"
        rsi = IND.get("rsi")
        assert rsi.kind == "pane" and rsi.y_range == (0, 100) and rsi.guides == (30, 70)

    def test_every_entry_is_well_formed(self):
        for ind in IND.INDICATORS.values():
            assert ind.kind in IND.KINDS
            assert ind.id and ind.label and ind.params
            for p in ind.params:
                assert p.lo <= p.default <= p.hi and p.lo > 0

    def test_an_unknown_id_names_the_ones_that_exist(self):
        with pytest.raises(ValueError) as exc:
            IND.get("nope")
        assert "ema" in str(exc.value) and "nope" in str(exc.value)

    def test_labels_are_unique_so_the_dropdown_maps_back(self):
        assert len({i.label for i in IND.INDICATORS.values()}) == len(IND.INDICATORS)

    def test_every_entry_declares_the_series_it_returns(self):
        """The app builds one line per name without running `compute` to find out.
        A future indicator that forgets `series` fails here, not in the browser."""
        for entry in IND.INDICATORS.values():
            assert entry.series and all(isinstance(n, str) for n in entry.series)

    def test_the_declared_series_matches_what_compute_returns(self):
        b = zigzag_bars(120)
        for entry in IND.INDICATORS.values():
            got = entry.compute(b, **{p.name: p.default for p in entry.params})
            assert tuple(got) == entry.series


class TestParams:
    def test_a_numeric_string_becomes_a_whole_number_window(self):
        assert IND.parse_params(IND.get("ema"), {"period": "50.0"}) == {"period": 50}

    def test_an_omitted_param_takes_its_default(self):
        assert IND.parse_params(IND.get("rsi"), {}) == {"period": 14}

    def test_out_of_range_is_rejected_naming_the_param(self):
        with pytest.raises(ValueError, match="period"):
            IND.parse_params(IND.get("ema"), {"period": 0})
        with pytest.raises(ValueError, match="period"):
            IND.parse_params(IND.get("rsi"), {"period": 5000})

    def test_junk_is_rejected(self):
        with pytest.raises(ValueError):
            IND.parse_params(IND.get("ema"), {"period": "abc"})
        with pytest.raises(ValueError):
            IND.parse_params(IND.get("ema"), {"period": np.nan})


class TestRenderFrame:
    def test_x_is_the_bar_centres_the_candles_sit_on(self):
        b = zigzag_bars(200)
        out = IND.render_frame(b, IND.get("ema"), {"period": 20}, warm_i=50, cursor=199)
        assert list(out["x"]) == [i + 0.5 for i in range(50, 200)]

    def test_every_series_is_exactly_as_long_as_x(self):
        b = zigzag_bars(200)
        out = IND.render_frame(b, IND.get("rsi"), {"period": 14}, warm_i=37, cursor=180)
        assert len(out["x"]) == len(out["rsi"]) == 180 - 37 + 1

    def test_nothing_past_the_cursor_is_returned(self):
        b = zigzag_bars(200)
        out = IND.render_frame(b, IND.get("ema"), {"period": 20}, warm_i=0, cursor=100)
        assert len(out["x"]) == 101 and max(out["x"]) == 100.5

    def test_a_future_bar_cannot_reach_the_line(self):
        """The no-lookahead pin: identical output when the unrevealed tail is rewritten."""
        b = zigzag_bars(200)
        before = IND.render_frame(b, IND.get("rsi"), {"period": 14}, warm_i=0, cursor=120)
        spiked = b.copy()
        spiked.loc[spiked.index[150]:, "close"] = 1e6
        after = IND.render_frame(spiked, IND.get("rsi"), {"period": 14}, warm_i=0, cursor=120)
        np.testing.assert_array_equal(after["rsi"], before["rsi"])   # NaNs compare equal

    def test_the_line_is_warm_at_its_left_edge(self):
        """Why the compute reaches back past the drawn window: an EMA restarted at the edge
        is measurably wrong there (99.81 from full history vs 100.5 restarted)."""
        b = zigzag_bars(100)
        drawn = IND.render_frame(b, IND.get("ema"), {"period": 200}, warm_i=50, cursor=99)
        assert drawn["ema"][0] == pytest.approx(IND.ema(b["close"], 200).iloc[50])
        assert drawn["ema"][0] != pytest.approx(
            IND.ema(b["close"].iloc[50:], 200).iloc[0])

    def test_leading_nans_survive_instead_of_becoming_zero(self):
        b = zigzag_bars(100)
        out = IND.render_frame(b, IND.get("rsi"), {"period": 14}, warm_i=0, cursor=99)
        assert np.isnan(out["rsi"][:14]).all()
        assert np.isfinite(out["rsi"][14:]).all()

    def test_a_cursor_before_the_warm_up_edge_is_empty_not_negative(self):
        b = zigzag_bars(50)
        out = IND.render_frame(b, IND.get("ema"), {"period": 20}, warm_i=40, cursor=40)
        assert len(out["x"]) == 1 and len(out["ema"]) == 1


class TestSettings:
    def test_round_trip(self, tmp_path):
        items = [{"id": "ema", "params": {"period": 200}},
                 {"id": "rsi", "params": {"period": 14}}]
        p = tmp_path / "indicators.json"
        IND.save_settings(items, p)
        assert IND.load_settings(p) == items

    def test_an_absent_file_means_no_indicators(self, tmp_path):
        assert IND.load_settings(tmp_path / "missing.json") == []

    def test_writing_leaves_no_temp_file_behind(self, tmp_path):
        p = tmp_path / "indicators.json"
        IND.save_settings([{"id": "ema", "params": {"period": 5}}], p)
        assert p.exists() and list(tmp_path.glob("*.tmp")) == []

    def test_a_broken_file_raises_instead_of_silently_losing_the_setup(self, tmp_path):
        p = tmp_path / "indicators.json"
        p.write_text("{not json", encoding="utf-8")
        with pytest.raises(IND.MalformedIndicatorsError):
            IND.load_settings(p)

    def test_the_wrong_shape_is_also_malformed(self, tmp_path):
        p = tmp_path / "indicators.json"
        p.write_text('{"id": "ema"}', encoding="utf-8")       # dict, not a list
        with pytest.raises(IND.MalformedIndicatorsError):
            IND.load_settings(p)
        p.write_text('[{"id": "ema"}]', encoding="utf-8")     # params missing
        with pytest.raises(IND.MalformedIndicatorsError):
            IND.load_settings(p)

    def test_bytes_that_are_not_text_at_all_count_as_malformed(self, tmp_path):
        """Saved in another encoding, truncated by a full disk, or just binary: the decode fails
        before any JSON runs, and a preferences file that cannot be read has to degrade the same
        way as one that cannot be understood rather than take the page down."""
        p = tmp_path / "indicators.json"
        p.write_bytes(b'[{"id": "ema\xff", "params": {}}]')
        with pytest.raises(IND.MalformedIndicatorsError):
            IND.load_settings(p)

    def test_prune_drops_entries_whose_indicator_no_longer_exists(self):
        items = [{"id": "ema", "params": {"period": 5}}, {"id": "gone", "params": {}}]
        kept, skipped = IND.prune(items)
        assert [k["id"] for k in kept] == ["ema"] and skipped == ["gone"]

    def test_prune_survives_an_entry_with_no_id_at_all(self):
        """`load_settings` would have called this file malformed first, so this is the direct
        call of a public helper - and "never fatal" has to mean an entry that is not even a
        usable record, not just one naming an indicator that went away."""
        kept, skipped = IND.prune([{"id": "ema", "params": {"period": 5}}, {"params": {}}])
        assert [k["id"] for k in kept] == ["ema"]
        assert len(skipped) == 1 and isinstance(skipped[0], str)


class TestConcurrentWrite:
    """Two browser tabs are two applications sharing one preferences file.

    Every structural change rewrites the whole list, so a tab left open from earlier silently
    destroys the setup made in the other. A writer that says what it last read can be refused
    instead; a writer that says nothing keeps the old, unconditional behaviour.
    """

    MINE = [{"id": "ema", "params": {"period": 20}}]
    THEIRS = [{"id": "rsi", "params": {"period": 7}}]

    def test_a_save_can_refuse_to_overwrite_text_it_never_read(self, tmp_path):
        p = tmp_path / "indicators.json"
        IND.save_settings(self.MINE, p)
        seen = IND.settings_payload(self.MINE)          # what this window believes is on disk
        IND.save_settings(self.THEIRS, p)               # the other window writes
        refused = IND.save_settings([{"id": "ema", "params": {"period": 50}}], p, expected=seen)
        assert refused is False
        assert IND.load_settings(p) == self.THEIRS      # its setup survived the collision

    def test_an_expected_text_that_still_matches_writes(self, tmp_path):
        p = tmp_path / "indicators.json"
        IND.save_settings(self.MINE, p)
        assert IND.save_settings(self.MINE, p, expected=IND.settings_payload(self.MINE)) is True
        assert IND.load_settings(p) == self.MINE

    def test_a_missing_file_is_never_a_conflict(self, tmp_path):
        """Nothing is there to destroy, and an expected text that cannot match because the file
        was deleted out from under us must not wedge the app into never saving again."""
        p = tmp_path / "absent.json"
        assert IND.save_settings(self.MINE, p, expected=IND.settings_payload(self.MINE)) is True
        assert IND.load_settings(p) == self.MINE

    def test_settings_payload_is_the_text_the_writer_writes(self, tmp_path):
        """The caller has to predict the file to recognise it later, so the text handed back by
        a successful save must be exactly what the payload says it will be."""
        p = tmp_path / "indicators.json"
        text = IND.settings_payload(self.MINE)
        assert IND.save_settings(self.MINE, p, expected=None) is True
        assert p.read_text(encoding="utf-8") == text

    def test_a_file_that_cannot_be_decoded_refuses_rather_than_raising(self, tmp_path):
        """The compare needs to read the file, and an unreadable file is by definition not the
        text we last saw. Raising here would stop a save mid-replay; refusing costs one note and
        leaves the caller free to adopt `None` and write next time."""
        p = tmp_path / "indicators.json"
        p.write_bytes(b"\xff\xfe-not utf-8")
        assert IND.save_settings(self.MINE, p, expected=IND.settings_payload(self.MINE)) is False
        assert p.read_bytes() == b"\xff\xfe-not utf-8"      # and nothing was destroyed


class TestExtensible:
    def test_a_two_param_multi_series_pane_indicator_needs_no_app_change(self):
        """MACD-shaped: three params, three series, its own pane. Nothing in the app knows
        about it, and nothing in the registry either - it is just data."""
        ind = IND.Indicator(
            id="_two", label="TwoLine", kind="pane",
            params=(IND.Param("fast", "fast", 12, 2, 100),
                    IND.Param("slow", "slow", 26, 3, 300)),
            compute=lambda bars, fast, slow: {
                "fast": IND.ema(bars["close"], fast),
                "slow": IND.ema(bars["close"], slow)},
            series=("fast", "slow"))
        IND.register(ind)
        try:
            params = IND.parse_params(ind, {"fast": "12", "slow": "26"})
            out = IND.render_frame(zigzag_bars(120), ind, params, warm_i=0, cursor=119)
            assert set(out) == {"x", "fast", "slow"}
            assert len(out["fast"]) == len(out["slow"]) == len(out["x"]) == 120
            assert IND.get("_two").kind == "pane"
        finally:
            IND.INDICATORS.pop("_two", None)

    def test_registering_rejects_a_kind_that_is_not_overlay_or_pane(self):
        with pytest.raises(ValueError, match="kind"):
            IND.register(IND.Indicator(
                id="_bad", label="Bad", kind="background",
                params=(IND.Param("p", "p", 1, 1, 10),),
                compute=lambda bars, p: {"y": bars["close"] * 0}))

    def test_registering_rejects_an_indicator_with_nothing_to_configure(self):
        with pytest.raises(ValueError, match="parameters"):
            IND.register(IND.Indicator(
                id="_noparam", label="None", kind="overlay", params=(),
                compute=lambda bars: {"y": bars["close"]}))
