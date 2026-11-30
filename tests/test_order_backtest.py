"""Path-aware order backtester: fill resolution, causality, contract, economic sanity.

The engine is judged by whether it refuses to manufacture an edge: a bar spanning stop and
target must resolve to the stop, a gap through a level must fill at the open (worse), and
random entries on a flat book must net to about the round-turn cost, not to profit.
"""
import numpy as np
import pandas as pd
import pytest

from alpharesearch import config
from alpharesearch.order_backtest import order_backtest


def mk_bars(rows, day=0):
    """rows: list of (o,h,l,c). Returns a bars frame on a single trading day with a
    bar_from_end countdown and a constant ATR (1.0) so geometry is exact."""
    idx = pd.date_range("2025-01-06 06:00", periods=len(rows), freq="5min")
    arr = np.asarray(rows, dtype=float)
    df = pd.DataFrame(arr, columns=["open", "high", "low", "close"], index=idx)
    df["volume"] = 0.0
    df["trading_day"] = pd.Timestamp("2025-01-06") if day == 0 else day
    df["bar_from_end"] = np.arange(len(rows) - 1, -1, -1)
    df["atr"] = 1.0
    return df


def entries_for(bars, signals, levels):
    e = pd.DataFrame(index=bars.index)
    e["signal"] = np.asarray(signals, dtype=float)
    e["level"] = np.asarray(levels, dtype=float)
    return e


def test_rejects_conflicting_target_specs():
    bars = mk_bars([(100, 101, 99, 100)])
    e = entries_for(bars, [1], [100.5])
    with pytest.raises(ValueError, match="exactly one"):
        order_backtest(bars, e, target_atr=2.0, target_price=200.0)


def test_rejects_conflicting_stop_specs():
    # stop_price and stop_atr are mutually exclusive: silently dropping one would let the
    # risk geometry differ from what the caller asked for, so it must raise.
    bars = mk_bars([(100, 101, 99, 100)])
    e = entries_for(bars, [1], [100.5])
    with pytest.raises(ValueError, match="exactly one"):
        order_backtest(bars, e, stop_atr=2.0, stop_price=98.0)


def test_rejects_misaligned_entries():
    bars = mk_bars([(100, 101, 99, 100), (100, 101, 99, 100)])
    e = entries_for(bars.iloc[1:], [1], [100.5])   # wrong index (missing first bar)
    with pytest.raises(ValueError):
        order_backtest(bars, e)


# ---------------------------------------------------- Group A: fill resolution
def test_stop_and_target_in_same_bar_takes_stop():
    """THE worst-case test: bar spans stop and target -> stop fills first, loss booked."""
    bars = mk_bars([(100, 100.5, 99.5, 100),     # i=0: high 100.5 >= level -> fill at 100
                    (100, 104, 98, 100)])         # i=1: spans stop(98) and target(104)
    e = entries_for(bars, [1, 0], [100.0, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=4.0, flat_buffer=1)
    t = res["trades"].iloc[0]
    assert t["exit_reason"] == "stop"
    assert np.isclose(t["exit_px"], 98.0)
    assert t["ret_net"] < 0


def test_buy_stop_gap_up_fills_at_open():
    # bar opens above the trigger level -> filled at open (worse than level). The entry bar
    # is NOT the session's last bar (bar_from_end==1) so the flat-at-close mandate permits
    # the entry; the position is then flattened on the next (closing) bar.
    bars = mk_bars([(101, 102, 100.5, 101.5),   # open 101 > level 100 -> fill at 101
                    (101.5, 102, 101, 101.5)])    # carried to the closing bar -> flat
    e = entries_for(bars, [1, 0], [100.0, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, rr_target=2.0, max_hold_bars=99, flat_buffer=1)
    assert np.isclose(res["trades"].iloc[0]["entry_px"], 101.0)


def test_no_touch_no_fill():
    bars = mk_bars([(100, 100.4, 99.9, 100.1)])  # high 100.4 < level 100.5
    e = entries_for(bars, [1], [100.5])
    res = order_backtest(bars, e)
    assert len(res["trades"]) == 0


def test_target_gap_honored_at_target():
    bars = mk_bars([(100, 100.5, 99.5, 100),     # fill long at 100
                    (105, 106, 104.5, 105.5)])    # gaps up through target 104
    e = entries_for(bars, [1, 0], [100.0, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=4.0, flat_buffer=1)
    t = res["trades"].iloc[0]
    assert t["exit_reason"] == "target"
    assert np.isclose(t["exit_px"], 104.0)        # limit filled at target, not the gap open


# --------------------------------------------- Group A cont.: adverse-fill realism
def test_gap_through_stop_fills_at_open_not_stop():
    # long filled at 100, stop 98; next bar OPENS at 95 (gaps below stop) -> filled at 95
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (95, 96, 94, 95)])
    e = entries_for(bars, [1, 0], [100.0, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=4.0, flat_buffer=1)
    t = res["trades"].iloc[0]
    assert t["exit_reason"] == "stop"
    assert np.isclose(t["exit_px"], 95.0)         # not 98: the worse gap open
    assert t["exit_px"] < 98.0


def test_entry_bar_same_bar_stop():
    # entry bar fills at 100 (high>=100) and its low 97 <= stop 98 -> open and close same bar.
    # the entry bar carries bar_from_end==1 so the mandate permits it (a bfe==0 bar is never
    # entered on), and the same-bar worst-case stop resolution books the loss immediately.
    bars = mk_bars([(100, 100.5, 97, 99),      # stop=98, low 97 hits it on the entry bar
                    (99, 99.5, 98.5, 99)])       # position already closed same bar; ignored
    e = entries_for(bars, [1, 0], [100.0, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=4.0, flat_buffer=1)
    t = res["trades"].iloc[0]
    assert t["bars_held"] == 1
    assert t["exit_reason"] == "stop"
    assert np.isclose(t["exit_px"], 98.0)
    assert t["ret_net"] < 0


# --------------------------------------- Group C: session/time exit contract
def test_time_exit():
    # max_hold reached while still outside the flat window -> pinned reason "time".
    # 4 bars (bar_from_end=[3,2,1,0]), flat_buffer=0 so the flat-close rule never fires
    # first, stop 98 / target 200 never touched -> the ONLY exit is the time rule at i=2.
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 101, 99, 100),
                    (100, 101, 99, 100),
                    (100, 101, 99, 100)])
    e = entries_for(bars, [1, 0, 0, 0], [100.0, np.nan, np.nan, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=100.0, max_hold_bars=2, flat_buffer=0)
    assert res["trades"].iloc[0]["exit_reason"] == "time"


def test_eod_exit():
    # still open on the last bar of the day (bar_from_end==0) with a generous hold window
    # -> the day-boundary rule closes it at that bar's close with reason "eod".
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 101, 99, 100),
                    (100, 101, 99, 100)])   # bar_from_end=[2,1,0]
    e = entries_for(bars, [1, 0, 0], [100.0, np.nan, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=100.0, max_hold_bars=99, flat_buffer=0)
    assert res["trades"].iloc[0]["exit_reason"] == "eod"


def test_flat_at_close_no_position_crosses_day():
    # a position opened well before the flat window is force-closed the moment the
    # bar_from_end countdown enters the buffer (reason=flat_close), so nothing is carried
    # into the next day: the final bar is flat.
    # 4 bars (bar_from_end=[3,2,1,0]), flat_buffer=2 -> entry allowed at i=0/1, buffer
    # reached at i=2 -> flat_close there, i=3 stays flat.
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 101, 99, 100),
                    (100, 101, 99, 100),
                    (100, 101, 99, 100)])
    e = entries_for(bars, [1, 0, 0, 0], [100.0, np.nan, np.nan, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=100.0,
                         max_hold_bars=99, flat_buffer=2)
    assert res["trades"].iloc[0]["exit_reason"] == "flat_close"
    assert res["path"]["pos"].iloc[-1] == 0   # day ends flat, position never crosses


def test_no_entry_inside_flat_buffer():
    # an order signal fired inside the flat window is skipped, not traded into a phantom
    # same-bar round trip: with a single bar (bar_from_end==0) and flat_buffer=1 the level
    # is touched but no trade is ever booked.
    bars = mk_bars([(100, 102, 98, 100)])   # would fill and stop out same bar if allowed
    e = entries_for(bars, [1], [100.0])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=4.0, flat_buffer=1)
    assert len(res["trades"]) == 0
    assert (res["path"]["pos"] == 0).all()


def test_no_entry_on_session_closing_bar():
    # the flat-at-close mandate holds even with flat_buffer=0: an order that fires on the
    # session's LAST bar (bar_from_end==0) is refused, so a position can never be opened
    # there and carried across the day boundary into the next session. Before the guard,
    # flat_buffer=0 entered on the closing bar and rode the position into day 2.
    idx = pd.date_range("2025-01-06 06:00", periods=4, freq="5min")
    df = pd.DataFrame({
        "open":  [100.0, 100.0, 101.0, 101.0],
        "high":  [100.5, 100.5, 102.0, 102.0],
        "low":   [99.5,  99.5,  100.5, 100.5],
        "close": [100.0, 100.0, 101.0, 101.0],
        "volume": 0.0,
        "atr": 1.0,
    }, index=idx)
    # two trading days of two bars each; bar_from_end resets to 0 on each session's close
    df["trading_day"] = [pd.Timestamp("2025-01-06"), pd.Timestamp("2025-01-06"),
                         pd.Timestamp("2025-01-07"), pd.Timestamp("2025-01-07")]
    df["bar_from_end"] = [1, 0, 1, 0]
    e = entries_for(df, [0, 1, 0, 0], [np.nan, 100.0, np.nan, np.nan])  # fires on bfe==0
    res = order_backtest(df, e, stop_atr=2.0, target_atr=4.0, flat_buffer=0)
    assert len(res["trades"]) == 0
    assert (res["path"]["pos"] == 0).all()   # nothing opened -> nothing crosses the day


# -------------------------------------------------------- Group C: short side
def test_short_only_when_allowed():
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 101, 99, 100)])
    e = entries_for(bars, [-1, 0], [99.5, np.nan])   # sell-stop at 99.5
    res_off = order_backtest(bars, e, allow_short=False)
    assert len(res_off["trades"]) == 0
    res_on = order_backtest(bars, e, allow_short=True, stop_atr=2.0, target_atr=4.0,
                            flat_buffer=1)
    assert res_on["trades"].iloc[0]["side"] == -1.0


def test_short_target_fills_on_down_move():
    bars = mk_bars([(100, 100.5, 99.4, 100),     # low 99.4 <= level 99.5 -> short fill
                    (96, 96.5, 95.5, 96)])         # breaks below target 95.5
    e = entries_for(bars, [-1, 0], [99.5, np.nan])
    res = order_backtest(bars, e, allow_short=True, stop_atr=2.0, target_atr=4.0,
                         flat_buffer=1)  # target 95.5
    t = res["trades"].iloc[0]
    assert t["side"] == -1.0
    assert t["exit_reason"] == "target"


def test_short_gap_through_stop_fills_at_open():
    # mirror of the long gap-through-stop: short filled at 99.5, stop 101.5; next bar OPENS
    # above the stop (gaps up through it) -> stop exits at the worse open (103), not 101.5.
    bars = mk_bars([(100, 100.5, 99.4, 100),   # low 99.4 <= level 99.5 -> short fill at 99.5
                    (103, 104, 102.5, 103)])    # opens above stop 101.5
    e = entries_for(bars, [-1, 0], [99.5, np.nan])
    res = order_backtest(bars, e, allow_short=True, stop_atr=2.0, target_atr=4.0, flat_buffer=1)
    t = res["trades"].iloc[0]
    assert t["side"] == -1.0
    assert t["exit_reason"] == "stop"
    assert np.isclose(t["exit_px"], 103.0)      # not 101.5: the worse gap open
    assert t["exit_px"] > 101.5


# ------------------------------------ Group B: H11 entry builder causality
def test_prior_day_breakout_entries_uses_prior_day_high(bars):
    from alpharesearch.market_structure import prior_day_breakout_entries, prior_day_levels
    e = prior_day_breakout_entries(bars)
    lvl = prior_day_levels(bars)
    assert list(e.columns) == ["signal", "level"]
    fired = e.index[e["signal"] == 1]
    assert len(fired) > 0, "no breakout events fired on real data"
    for t in fired[:50]:
        # level must equal the PRIOR day's high, never the current day's running max
        assert np.isclose(e.loc[t, "level"], lvl.loc[t, "prev_high"])
    # one event per trading day at most
    days = bars.loc[fired, "trading_day"]
    assert days.is_unique, "more than one breakout entry on some trading day"


# --------------------------------- Group C: reconciliation, r_multiple, stats
def test_trades_reconcile_with_path():
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 104, 98, 100),
                    (101, 101.5, 100.5, 101)])
    e = entries_for(bars, [1, 0, 0], [100.0, np.nan, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=4.0, flat_buffer=1)
    assert np.isclose(res["path"]["pnl_net"].sum(), res["trades"]["ret_net"].sum(),
                      rtol=1e-9, atol=1e-12)
    assert np.isclose(res["path"]["pnl_gross"].sum(), res["trades"]["ret_gross"].sum(),
                      rtol=1e-9, atol=1e-12)


def test_r_multiple_matches_stop_geometry():
    # a stop-out should be ~ -1R net of cost
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 101, 98, 100)])          # hits stop 98, risk 2
    e = entries_for(bars, [1, 0], [100.0, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=4.0, flat_buffer=1)
    t = res["trades"].iloc[0]
    assert t["exit_reason"] == "stop"
    assert -1.3 < t["r_multiple"] < -0.9            # ~ -1R minus a hair of cost


def test_stats_present(bars):
    from alpharesearch.market_structure import prior_day_breakout_entries
    sub = bars.iloc[:5000]
    e = prior_day_breakout_entries(sub)
    res = order_backtest(sub, e)
    assert set(["n_trades", "net_sharpe", "max_drawdown", "win_rate"]) <= set(res["stats"])


# ---------------------------------- Group B: no hindsight, ATR frozen at entry
def test_no_hindsight_exit():
    # stop hit at bar 1; a huge favorable move at bar 2 must NOT move the exit to bar 2
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 101, 98, 100),      # stop 98 hit here
                    (200, 201, 199, 200)])    # enormous later rally - irrelevant
    e = entries_for(bars, [1, 0, 0], [100.0, np.nan, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=50.0, flat_buffer=1)
    t = res["trades"].iloc[0]
    assert t["exit_ts"] == bars.index[1]
    assert np.isclose(t["exit_px"], 98.0)


def test_atr_frozen_at_entry():
    # ATR explodes after entry; stop/target were set from the ENTRY bar's ATR (a=1)
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 100.6, 99.9, 100),
                    (100, 101, 98, 100)])
    a = pd.Series([1.0, 100.0, 100.0], index=bars.index)
    e = entries_for(bars, [1, 0, 0], [100.0, np.nan, np.nan])
    res = order_backtest(bars, e, atr=a, stop_atr=2.0, target_atr=4.0, flat_buffer=1)
    t = res["trades"].iloc[0]
    # risk was 2.0 (a=1 at entry), stop 98 -> bar2 low 98 stops out at 98, not a 100-ATR stop
    assert np.isclose(t["exit_px"], 98.0)
    assert t["exit_reason"] == "stop"


# ------------------------------ Group D: economic sanity + integration smoke
def test_random_entries_lose_about_cost():
    """The order-engine analogue of test_ic_rejects_pure_noise: a flat/noisy book must
    not manufacture a positive edge - net EV should sit at (or below) the round-turn cost."""
    rng = np.random.default_rng(7)
    n = 4000
    idx = pd.date_range("2025-01-06 06:00", periods=n, freq="5min")
    base = 100 + np.cumsum(rng.standard_normal(n) * 0.01)
    df = pd.DataFrame(index=idx)
    df["open"] = base
    df["close"] = base + rng.standard_normal(n) * 0.001   # ~zero drift between fills
    df["high"] = np.maximum(df["open"], df["close"]) + 0.01
    df["low"] = np.minimum(df["open"], df["close"]) - 0.01
    df["volume"] = 0.0
    df["trading_day"] = np.repeat(pd.Timestamp("2025-01-06"), n)
    df["bar_from_end"] = np.arange(n - 1, -1, -1)
    df["atr"] = 1.0
    sig = np.zeros(n); sig[::40] = 1.0          # one long entry every ~40 bars
    e = entries_for(df, sig, df["close"].to_numpy())
    res = order_backtest(df, e, stop_atr=0.5, target_atr=0.5, flat_buffer=1,
                         cost_per_side=config.COST_PER_SIDE)
    round_turn = 2 * config.COST_PER_SIDE / 100.0   # ~0.004 in log terms at price ~100
    # net EV must be a LOSS (no fabricated edge) and sit at the round-turn cost, not drift
    # to a spurious profit or a catastrophic over-estimate of friction.
    assert -1.5 * round_turn < res["trades"]["ret_net"].mean() < 0.0


def test_real_data_smoke(bars):
    from alpharesearch.market_structure import prior_day_breakout_entries
    e = prior_day_breakout_entries(bars)
    res = order_backtest(bars, e)
    assert "r_multiple" in res["trades"].columns
    assert len(res["path"]) == len(bars)
    # No assertion on the SIGN of the result: whether H11 clears cost is the notebook's
    # question, not this library test's.
