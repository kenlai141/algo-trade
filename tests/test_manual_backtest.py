import numpy as np
import pandas as pd
import pytest

from alpharesearch import config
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

    def test_profit_factor_zero_sum_losses_is_nan_not_crash(self):
        # a zero-cost same-bar round trip records ret_net == 0.0; it lands in the
        # losses bucket (net <= 0) yet sums to 0.0, which must not divide by zero.
        s = mb.summarize([self._t(0.01), self._t(0.0), self._t(0.0)])
        assert s["profit_factor"] != s["profit_factor"]   # NaN: no real losing trades

    def test_max_drawdown_on_trade_equity(self):
        s = mb.summarize([self._t(0.05), self._t(-0.02), self._t(-0.02), self._t(0.01)])
        # cum: .05 .03 .01 .02 ; peak .05 ; trough .01 ; dd = expm1(-0.04)
        assert s["max_drawdown"] == pytest.approx(float(np.expm1(-0.04)), rel=1e-6)


def _flat_bars(closes):
    idx = pd.date_range("2025-03-03", periods=len(closes), freq="5min")
    c = np.asarray(closes, float)
    return pd.DataFrame({"open": c, "high": c, "low": c, "close": c,
                         "volume": np.zeros(len(c))}, index=idx)


@pytest.fixture
def session():
    # closes 100,101,102,103,104 -> fills are trivial to check by hand
    return mb.ReplaySession(_flat_bars([100, 101, 102, 103, 104]), "2025-03-03",
                            cost_per_side=0.0)


class TestSession:
    def test_starts_flat_at_cursor(self, session):
        assert session.cursor == 0 and session.position == "flat"
        assert session.open is None and session.trades == []
        assert len(session.visible) == 1

    def test_step_reveals_one_bar(self, session):
        session.step()
        assert session.cursor == 1 and len(session.visible) == 2

    def test_only_revealed_bars_are_visible(self):
        # the no-lookahead invariant: a future bar's price is never in the visible slice
        s = mb.ReplaySession(_flat_bars([100, 101, 102, 103]), "2025-03-03", cost_per_side=0.0)
        assert list(s.visible["close"]) == [100.0]        # 103 is not shown yet
        s.step()
        assert s.cursor == 1 and list(s.visible["close"]) == [100.0, 101.0]
        assert 103.0 not in list(s.visible["close"])
        assert s.ended is False                           # auto-stop arrives in Task 7

    def test_open_long_fills_at_current_close(self, session):
        session.decide("long")
        assert session.position == "long"
        assert session.open["side"] == 1 and session.open["entry_px"] == 100.0
        assert session.open["entry_i"] == 0
        assert session.trades == []                 # nothing closed yet

    def test_long_then_flat_closes_one_trade(self, session):
        session.decide("long")
        session.step()                              # now at close 101
        session.decide("flat")
        assert len(session.trades) == 1
        t = session.trades[0]
        assert t["side"] == 1 and t["entry_px"] == 100.0 and t["exit_px"] == 101.0
        assert t["ret_gross"] == pytest.approx(np.log(101.0 / 100.0))
        assert t["exit_reason"] == "manual"
        assert session.position == "flat" and session.open is None

    def test_flip_short_to_long_books_one_and_opens_other(self, session):
        session.decide("short")                     # open short @100
        session.step()                              # @101
        session.decide("long")                      # flip: close short @101, open long @101
        assert len(session.trades) == 1
        assert session.trades[0]["side"] == -1 and session.trades[0]["exit_px"] == 101.0
        assert session.trades[0]["exit_reason"] == "flip"
        assert session.position == "long" and session.open["entry_px"] == 101.0
        assert session.open["entry_i"] == 1

    def test_noop_states_change_nothing(self, session):
        assert session.decide("flat") is False      # flat->flat
        session.decide("long")
        assert session.decide("long") is False      # long->long no-op
        assert session.trades == []
        assert session.open["entry_i"] == 0         # unchanged, not re-opened

    def test_same_bar_roundtrip_is_a_zero_bar_trade(self, session):
        session.decide("long")
        session.decide("flat")                      # close on the same bar
        assert session.trades[0]["bars_held"] == 0
        assert session.trades[0]["ret_gross"] == pytest.approx(0.0)

    def test_cost_makes_a_flat_roundtrip_lose(self):
        s = mb.ReplaySession(_flat_bars([100, 100]), "2025-03-03", cost_per_side=0.19)
        s.decide("long")
        s.decide("flat")
        assert s.trades[0]["ret_net"] < 0
        assert s.trades[0]["cost"] == pytest.approx(0.19 / 100 + 0.19 / 100)

    def test_floating_pnl_of_open_trade(self, session):
        session.decide("long")                      # @100
        session.step()                              # @101
        assert session.floating() == pytest.approx(np.log(101.0 / 100.0))
        assert session.stats()["n_trades"] == 0     # still open -> not in stats


class TestUndo:
    def _s(self):
        return mb.ReplaySession(_flat_bars([100, 101, 102, 103]), "2025-03-03",
                                cost_per_side=0.0)

    def test_undo_reopens_what_a_flat_closed(self):
        s = self._s()
        s.decide("long")
        s.step()
        s.decide("flat")                         # closed a trade
        assert len(s.trades) == 1
        s.undo()
        assert s.trades == []
        assert s.position == "long" and s.open["entry_i"] == 0

    def test_undo_of_open_returns_to_flat(self):
        s = self._s()
        s.decide("long")
        s.undo()
        assert s.position == "flat" and s.open is None and s.trades == []

    def test_undo_unwinds_a_flip(self):
        s = self._s()
        s.decide("short")
        s.step()
        s.decide("long")                         # flip closed the short, opened long
        s.undo()
        assert s.trades == []
        assert s.position == "short" and s.open["entry_i"] == 0

    def test_repeated_undo_to_start(self):
        s = self._s()
        s.decide("long")
        s.undo()
        s.undo()                                 # nothing left to undo
        assert s.position == "flat" and s.open is None and s.trades == []

    def test_undo_does_not_step_the_cursor(self):
        s = self._s()
        s.decide("long")
        before = s.cursor
        s.undo()
        assert s.cursor == before

    def test_noop_decision_leaves_nothing_to_undo(self):
        s = self._s()
        assert s.decide("flat") is False         # flat->flat not recorded
        assert s.undo() is False                 # so undo has nothing


class TestStop:
    def test_stop_closes_open_at_current_close(self):
        s = mb.ReplaySession(_flat_bars([100, 101, 102]), "2025-03-03", cost_per_side=0.0)
        s.decide("long")                         # @100
        s.step()                                 # @101
        s.step()                                 # @102 (last bar)
        # stepping onto the last bar auto-stops with end_of_data
        assert s.ended is True
        assert len(s.trades) == 1 and s.trades[0]["exit_px"] == 102.0
        assert s.trades[0]["exit_reason"] == "end_of_data"

    def test_manual_stop_reason(self):
        s = mb.ReplaySession(_flat_bars([100, 101, 102, 103]), "2025-03-03",
                             cost_per_side=0.0)
        s.decide("short")
        s.stop("session_end")
        assert s.ended and s.position == "flat"
        assert s.trades[-1]["exit_reason"] == "session_end"

    def test_stop_when_flat_records_nothing(self):
        s = mb.ReplaySession(_flat_bars([100, 101, 102, 103]), "2025-03-03",
                             cost_per_side=0.0)
        s.stop("session_end")
        assert s.ended and s.trades == []

    def test_actions_after_stop_are_ignored(self):
        s = mb.ReplaySession(_flat_bars([100, 101, 102, 103]), "2025-03-03",
                             cost_per_side=0.0)
        s.stop("session_end")
        assert s.decide("long") is False
        assert s.step() is False
        assert s.cursor == 0                     # no further reveal either


class TestTradeStore:
    def test_absent_file_loads_empty(self, tmp_path):
        f = mb.load_trades(tmp_path / "nope.csv")
        assert list(f.columns) == mb.TRADE_COLUMNS and f.empty

    def test_roundtrip_scoped_by_session(self, tmp_path):
        p = tmp_path / "trades.csv"
        t = mb._make_trade("s1", 0.19, 1, 0, 1,
                           _flat_bars([100.123456, 101.0]), "manual")
        mb.replace_session_trades(p, "s1", [t])
        mb.replace_session_trades(p, "s2", [dict(t, session_id="s2")])
        got = mb.load_trades(p)
        assert sorted(got["session_id"]) == ["s1", "s2"]
        assert got.loc[got.session_id == "s1", "entry_px"].iloc[0] == pytest.approx(100.123456)

    def test_replace_only_touches_one_session(self, tmp_path):
        p = tmp_path / "trades.csv"
        t1 = mb._make_trade("s1", 0.0, 1, 0, 1, _flat_bars([100, 101]), "manual")
        t2 = mb._make_trade("s2", 0.0, 1, 0, 1, _flat_bars([100, 101]), "manual")
        mb.replace_session_trades(p, "s1", [t1])
        mb.replace_session_trades(p, "s2", [t2])
        mb.replace_session_trades(p, "s1", [])      # undo everything in s1
        got = mb.load_trades(p)
        assert list(got["session_id"]) == ["s2"]

    def test_no_temp_files_left(self, tmp_path):
        p = tmp_path / "trades.csv"
        mb.replace_session_trades(p, "s1", [
            mb._make_trade("s1", 0.0, 1, 0, 1, _flat_bars([100, 101]), "manual")])
        assert not list(tmp_path.glob(".*trades*")) and not list(tmp_path.glob("*.tmp"))

    def test_malformed_refuses(self, tmp_path):
        p = tmp_path / "trades.csv"
        p.write_text("session_id,cost_per_side\ns1,0.19\n", encoding="utf-8")  # wrong schema
        with pytest.raises(mb.MalformedTradesError):
            mb.load_trades(p)


class TestResume:
    def test_save_then_restore_roundtrips_state(self, tmp_path):
        s = mb.ReplaySession(_flat_bars([100, 101, 102, 103, 104]), "2025-03-03",
                             cost_per_side=0.19)
        s.decide("long")
        s.step()
        sp = tmp_path / "session.json"
        mb.save_session(s, sp)
        r = mb.load_session(sp)
        assert r["session_id"] == s.session_id and r["cursor"] == 1
        assert r["open"]["side"] == 1 and r["cost_per_side"] == pytest.approx(0.19)

    def test_reconstruct_continues_the_session(self, tmp_path):
        bars = _flat_bars([100, 101, 102, 103, 104])
        s = mb.ReplaySession(bars, "2025-03-03", cost_per_side=0.0)
        s.decide("long")
        s.step()
        state = {"session_id": s.session_id, "tf": s.tf, "cost_per_side": s.cost_per_side,
                 "cursor": s.cursor, "open": s.open, "ended": s.ended}
        r = mb.ReplaySession.restore(bars, state, trades=[])
        assert r.cursor == 1 and r.position == "long" and r.open["entry_i"] == 0

    def test_absent_session_file_is_none(self, tmp_path):
        assert mb.load_session(tmp_path / "missing.json") is None

    def test_corrupt_session_file_is_none_not_error(self, tmp_path):
        p = tmp_path / "session.json"
        p.write_text("{ this is not json", encoding="utf-8")
        assert mb.load_session(p) is None


class TestWarmup:
    """Bars before the start are drawn so the first decision has context.

    They are display-only: `visible` stays the tradeable range, so a fill can never land
    inside the warm-up. These tests shrink `MANUAL_WARMUP_BARS` to keep the frames small.
    """

    W = 8

    def _session(self, frame, at=20, **kw):
        return mb.ReplaySession(frame, str(frame.index[at]), cost_per_side=0.0, **kw)

    def _short(self, monkeypatch, n=40, at=20, **kw):
        monkeypatch.setattr(config, "MANUAL_WARMUP_BARS", self.W)
        bars = _flat_bars([100.0 + i for i in range(n)])
        return bars, self._session(bars, at=at, **kw)

    def test_the_documented_warmup_is_300_bars(self):
        assert config.MANUAL_WARMUP_BARS == 300
        # context is meant to outlast the follow window, or the chart would start bare
        assert config.MANUAL_WARMUP_BARS > config.MANUAL_LOOKBACK_BARS

    def test_plotted_is_the_warmup_plus_every_revealed_bar(self, monkeypatch):
        bars, s = self._short(monkeypatch)
        assert len(s.visible) == 1                       # still exactly one tradeable bar
        assert len(s.plotted) == self.W + 1
        assert s.warm_i == s.cursor - self.W
        assert list(s.plotted["close"]) == \
            [float(bars["close"].iloc[i]) for i in range(s.warm_i, s.cursor + 1)]

    def test_the_warmup_ends_exactly_where_trading_begins(self, monkeypatch):
        bars, s = self._short(monkeypatch)
        assert s.plotted.index[-1] == s.visible.index[0] == s.start_ts
        assert s.plotted.index[0] == bars.index[s.start_i - self.W] < s.start_ts

    def test_stepping_adds_to_both_ranges(self, monkeypatch):
        _, s = self._short(monkeypatch)
        s.step()
        s.step()
        assert len(s.visible) == 3
        assert len(s.plotted) == self.W + 3
        assert s.warm_i == s.start_i - self.W            # the warm-up itself never moves

    def test_clamps_at_the_first_bar_when_the_start_is_early(self, monkeypatch):
        _, s = self._short(monkeypatch, n=12, at=3)
        assert s.warm_i == 0 and len(s.plotted) == 4     # 3 bars of history + the start bar
        assert len(s.visible) == 1

    def test_a_decision_never_fills_inside_the_warmup(self, monkeypatch):
        bars, s = self._short(monkeypatch)
        s.decide("long")
        assert s.open["entry_i"] == s.cursor == s.start_i
        assert s.open["entry_px"] == float(bars["close"].iloc[s.cursor])
        s.step()
        s.decide("flat")
        assert s.trades[0]["bars_held"] == 1      # counted from the cursor, not the warm-up

    def test_a_future_bar_cannot_reach_the_plot(self, monkeypatch):
        bars, s = self._short(monkeypatch)
        later = bars.copy()
        later.iloc[s.cursor + 3, later.columns.get_loc("close")] = 9.0e4
        assert list(self._session(later).plotted["close"]) == list(s.plotted["close"])

    def test_a_warmup_bar_really_is_plotted(self, monkeypatch):
        # The pair to the test above. Without it, "the future does not change `plotted`"
        # could pass simply because the slice were empty or misaligned.
        bars, s = self._short(monkeypatch)
        past = bars.copy()
        past.iloc[s.warm_i, past.columns.get_loc("close")] = 1.0
        moved = self._session(past)
        assert float(moved.plotted["close"].iloc[0]) == 1.0
        assert len(moved.plotted) == len(s.plotted)

    def test_a_resumed_session_draws_the_same_warmup(self, monkeypatch):
        monkeypatch.setattr(config, "MANUAL_WARMUP_BARS", self.W)
        bars = _flat_bars([100.0 + i for i in range(40)])
        s = self._session(bars)
        s.step()
        state = {"session_id": s.session_id, "tf": s.tf, "cost_per_side": s.cost_per_side,
                 "cursor": s.cursor, "start_i": s.start_i, "open": s.open, "ended": s.ended}
        r = mb.ReplaySession.restore(bars, state, trades=[])
        assert r.warm_i == s.warm_i
        assert list(r.plotted["close"]) == list(s.plotted["close"])

    def test_the_warmup_counts_bars_not_wall_clock(self, monkeypatch):
        # a coarser timeframe keeps the same number of context bars, so it simply reaches
        # further back in time: 300 bars of 1h is 300 hours, of 5m is 25 hours.
        monkeypatch.setattr(config, "MANUAL_WARMUP_BARS", self.W)
        bars = _flat_bars([100.0 + i for i in range(40 * 12)])      # 40h of 5m bars
        s5 = self._session(bars, at=200)
        sh = self._session(mb.resolve_timeframe(bars, "1h"), at=20)
        assert len(s5.plotted) == len(sh.plotted) == self.W + 1
        assert (sh.plotted.index[-1] - sh.plotted.index[0]) > \
            (s5.plotted.index[-1] - s5.plotted.index[0])
