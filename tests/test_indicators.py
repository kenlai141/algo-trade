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
