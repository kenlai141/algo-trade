import numpy as np
import pandas as pd
import pytest

from alpharesearch import manual_backtest as mb
from tests.conftest import synth_week_bars


@pytest.fixture
def bars():
    # 5 days x 288 bars = a full HKT day grid; closes are monotonic so fills are exact.
    return synth_week_bars("2025-03-03", n_days=5, n_bars=288, start_hour=0)


class TestResolveTimeframe:
    def test_none_rule_keeps_raw_frame(self, bars):
        assert len(mb.resolve_timeframe(bars, "5m")) == len(bars)

    def test_hour_rule_resamples(self, bars):
        agg = mb.resolve_timeframe(bars, "1h")
        assert len(agg) < len(bars)
        assert agg.index[0] == bars.index[0]      # label/closed left


class TestResolveStart:
    def test_snaps_to_first_bar_at_or_after(self, bars):
        assert mb.resolve_start(bars, "2025-03-04 06:00") == \
            int(bars.index.searchsorted(pd.Timestamp("2025-03-04 06:00")))

    def test_date_only_is_midnight(self, bars):
        assert mb.resolve_start(bars, "2025-03-04") == int(
            bars.index.searchsorted(pd.Timestamp("2025-03-04")))

    def test_out_of_range_raises(self, bars):
        with pytest.raises(ValueError):
            mb.resolve_start(bars, "2099-01-01")

    def test_unparseable_raises(self, bars):
        with pytest.raises(ValueError):
            mb.resolve_start(bars, "not a date")
