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


TRADE_KEYS = set(mb.TRADE_COLUMNS)


class TestMakeTrade:
    def _bars(self):
        idx = pd.date_range("2025-03-03", periods=4, freq="5min")
        return pd.DataFrame({"open": [1.0] * 4, "high": [1.0] * 4, "low": [1.0] * 4,
                             "close": [100.0, 101.0, 99.0, 102.0],
                             "volume": [0.0] * 4}, index=idx)

    def test_long_win_matches_hand_math(self):
        t = mb._make_trade("s1", 0.19, 1, 0, 1, self._bars(), "manual")
        assert t["entry_px"] == 100.0 and t["exit_px"] == 101.0
        assert t["bars_held"] == 1 and t["side"] == 1
        import math
        assert t["ret_gross"] == pytest.approx(math.log(101.0 / 100.0))
        assert t["cost"] == pytest.approx(0.19 / 100.0 + 0.19 / 101.0)
        assert t["ret_net"] == pytest.approx(t["ret_gross"] - t["cost"])
        assert t["pnl_price"] == pytest.approx(1.0)
        # one MGC contract = 10 oz, minus the round-turn cost in dollars
        assert t["pnl_usd_1lot"] == pytest.approx(1.0 * 10.0 - 2 * 0.19 * 10.0)
        assert set(t) == TRADE_KEYS

    def test_short_losers_sign(self):
        t = mb._make_trade("s1", 0.0, -1, 1, 2, self._bars(), "manual")
        # short from 101 -> 99 makes 2.0/oz
        assert t["ret_gross"] == pytest.approx(np.log(101.0 / 99.0))
        assert t["pnl_price"] == pytest.approx(2.0)


class TestSummarize:
    def _t(self, net, pnl_usd=0.0):
        return {"session_id": "s", "cost_per_side": 0.0, "entry_ts": 0, "exit_ts": 1,
                "side": 1, "entry_px": 1.0, "exit_px": 1.0, "bars_held": 1,
                "exit_reason": "manual", "ret_gross": net, "cost": 0.0,
                "ret_net": net, "pnl_price": pnl_usd, "pnl_usd_1lot": pnl_usd}

    def test_empty(self):
        s = mb.summarize([])
        assert s["n_trades"] == 0 and s["win_rate"] != s["win_rate"]  # NaN

    def test_win_rate_and_counts(self):
        s = mb.summarize([self._t(0.01), self._t(-0.005), self._t(0.02), self._t(-0.001)])
        assert s["n_trades"] == 4
        assert s["win_rate"] == pytest.approx(0.5)
        assert s["net_bps"] == pytest.approx((0.01 - 0.005 + 0.02 - 0.001) * 1e4)
        assert s["avg_win_bps"] == pytest.approx(np.mean([0.01, 0.02]) * 1e4)
        assert s["avg_loss_bps"] == pytest.approx(np.mean([-0.005, -0.001]) * 1e4)
        assert s["profit_factor"] == pytest.approx(0.03 / 0.006)

    def test_profit_factor_no_losses_is_nan(self):
        s = mb.summarize([self._t(0.01), self._t(0.02)])
        assert s["profit_factor"] != s["profit_factor"]   # NaN

    def test_profit_factor_no_wins_is_zero(self):
        s = mb.summarize([self._t(-0.01), self._t(-0.02)])
        assert s["win_rate"] == pytest.approx(0.0)
        assert s["profit_factor"] == pytest.approx(0.0)

    def test_max_drawdown_on_trade_equity(self):
        s = mb.summarize([self._t(0.05), self._t(-0.02), self._t(-0.02), self._t(0.01)])
        # cum: .05 .03 .01 .02 ; peak .05 ; trough .01 ; dd = expm1(-0.04)
        assert s["max_drawdown"] == pytest.approx(float(np.expm1(-0.04)), rel=1e-6)
