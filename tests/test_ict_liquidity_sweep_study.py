"""ICT liquidity-sweep study tests (synthetic frames; scripts/ is not a package, so the
study module is imported by path with importlib, mirroring tests/test_asia_break_continuation.py)."""
import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parent.parent / "scripts" / "ict_liquidity_sweep_study.py"
_spec = importlib.util.spec_from_file_location("ict_sweep", _PATH)
ict = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ict)


def test_module_has_public_surface():
    for name in ("find_pools", "find_sweeps", "walk_sweep_trades",
                 "contest_hit", "control_entries", "stage1", "run"):
        assert hasattr(ict, name), name


# ---- shared synthetic-frame helpers (used across the study tests) ----
def _ohlc(opens, highs, lows, closes, day="2025-06-10"):
    import numpy as np, pandas as pd
    n = len(closes)
    idx = pd.date_range("2025-06-10 06:00", periods=n, freq="5min")
    return pd.DataFrame({
        "open": np.asarray(opens, float), "high": np.asarray(highs, float),
        "low": np.asarray(lows, float), "close": np.asarray(closes, float),
        "volume": 0.0, "trading_day": pd.Timestamp(day),
        "bar_from_end": np.arange(n - 1, -1, -1),
    }, index=idx)


def make_frame_with_two_equal_highs(high_prices=(110.0, 110.05), k=3):
    """Flat base (ATR small) with two swing-high pivots at ~equal price.
    Returns bars and the positional index of the SECOND pivot."""
    base_h = [100.0] * 60; base_l = [99.4] * 60; base_c = [99.7] * 60
    opens = list(base_h)
    highs, lows, closes = list(base_h), list(base_l), list(base_c)
    pivots = []
    for price in high_prices:
        i = 5 + len(pivots) * 20
        highs[i] = price          # pivot high: strictly above neighbours (flat base = 100)
        closes[i] = price - 0.05
        pivots.append(i)
    bars = _ohlc(opens, highs, lows, closes)
    return bars, pivots[-1]


def test_pool_forms_only_after_second_pivot_confirms():
    import numpy as np
    bars, piv2 = make_frame_with_two_equal_highs()
    bars = ict.prep(bars)
    pool_high, _ = ict.find_pools(bars, k=3, tau_atr=0.25, atr_n=14, lookback=276)
    # pivot at piv2 is knowable only at piv2 + k
    assert any(np.isfinite(pool_high[piv2 + 3:]))
    assert np.isnan(pool_high[:piv2 + 3]).all()   # before confirm: no standing equal-high pool


def test_pool_rejects_pivots_outside_tolerance():
    import numpy as np
    bars, _ = make_frame_with_two_equal_highs(high_prices=(110.0, 130.0))  # spread far > tau*ATR
    bars = ict.prep(bars)
    pool_high, _ = ict.find_pools(bars, k=3, tau_atr=0.25, atr_n=14, lookback=276)
    assert np.isnan(pool_high).all()


# ---- Task 3: sweep-reclaim trigger ----
def _frame_with_pool_then_sweep():
    """Two equal highs at 110 (pool_high=110), then a bar that pierces to 111 with its
    high but CLOSES back at 109.8 (reclaim), followed by an entry bar."""
    import numpy as np, pandas as pd
    bars, _ = make_frame_with_two_equal_highs()
    o = bars["open"].to_numpy(float).copy(); hh = bars["high"].to_numpy(float).copy()
    ll = bars["low"].to_numpy(float).copy(); cc = bars["close"].to_numpy(float).copy()
    # pick a bar well after the pool stands (index 50), inside the same day
    t = 50
    hh[t] = 111.0; cc[t] = 109.8       # sweep (high>pools) then reclaim (close<level)
    return ict.prep(pd.DataFrame({
        "open": o, "high": hh, "low": ll, "close": cc, "volume": 0.0,
        "trading_day": bars["trading_day"].to_numpy(),
        "bar_from_end": bars["bar_from_end"].to_numpy(),
    }, index=bars.index)), t


def test_sweep_and_reclaim_detected_short_on_high_pool():
    bars, t = _frame_with_pool_then_sweep()
    ph, pl = ict.find_pools(bars)
    sw = ict.find_sweeps(bars, ph, pl)
    row = sw[sw["sweep_i"] == t]
    assert len(row) == 1 and float(row["side"].iloc[0]) == -1.0
    assert int(row["entry_i"].iloc[0]) == t + 2


def test_true_break_no_close_back_is_not_a_sweep():
    bars, t = _frame_with_pool_then_sweep()
    cc = bars["close"].to_numpy(float).copy(); cc[t + 1] = 111.5   # close ABOVE = break held
    bars2 = bars.copy(); bars2["close"] = cc
    ph, pl = ict.find_pools(bars2)
    sw = ict.find_sweeps(bars2, ph, pl)
    assert sw[sw["sweep_i"] == t].empty


def test_one_event_per_pool_per_day():
    bars, t = _frame_with_pool_then_sweep()
    hh = bars["high"].to_numpy(float).copy(); cc = bars["close"].to_numpy(float).copy()
    # second sweep of the same high pool, same day, later bar
    s = t + 6
    hh[s] = 111.0; cc[s] = 109.8
    bars2 = bars.copy(); bars2["high"] = hh; bars2["close"] = cc
    ph, pl = ict.find_pools(bars2)
    sw = ict.find_sweeps(bars2, ph, pl)
    assert len(sw[sw["side"] == -1.0]) == 1


# ---- Task 4: fixed-bracket fade walker ----
def _single_event_frame(fill=100.0, atr=1.0):
    """Constant ATR(300)=atr; a single fade-short event (side=-1) entered at index 5."""
    import numpy as np, pandas as pd
    n = 20
    o = [fill] * n; h = [fill + 0.2] * n; l = [fill - 0.2] * n; c = [fill] * n
    bars = pd.DataFrame({
        "open": o, "high": h, "low": l, "close": c, "volume": 0.0,
        "trading_day": pd.Timestamp("2025-06-10"),
        "bar_from_end": np.arange(n - 1, -1, -1),
        "atr300": [atr] * n,
    }, index=pd.date_range("2025-06-10 06:00", periods=n, freq="5min"))
    ev = pd.DataFrame([{"entry_i": 5, "side": -1.0, "pool_level": 100.0, "sweep_i": 3,
                        "confirm_i": 4, "day": pd.Timestamp("2025-06-10")}])
    return bars, ev


def test_fade_short_target_and_stop_geometry():
    bars, ev = _single_event_frame(fill=100.0, atr=1.0)   # 1R = 3.0
    tr = ict.walk_sweep_trades(bars, ev, k=2.0, direction="fade")
    row = tr.iloc[0]
    assert row["stop_px"] == 100.0 + 3.0          # short: stop above
    assert row["target_px"] == 100.0 - 2.0 * 3.0  # 2R below


def test_stop_checked_before_target_on_spanning_bar():
    import numpy as np
    bars, ev = _single_event_frame(fill=100.0, atr=1.0)
    hh = bars["high"].to_numpy(float).copy(); ll = bars["low"].to_numpy(float).copy()
    # bar 6 spans BOTH stop (103) and target (94): worst case must book the STOP
    hh[6] = 103.5; ll[6] = 93.5
    bars["high"] = hh; bars["low"] = ll
    tr = ict.walk_sweep_trades(bars, ev, k=2.0, direction="fade")
    assert tr.iloc[0]["exit_reason"] == "stop"


def test_inversion_join_control_flips_side():
    bars, ev = _single_event_frame()
    fade = ict.walk_sweep_trades(bars, ev, k=2.0, direction="fade").iloc[0]
    join = ict.walk_sweep_trades(bars, ev, k=2.0, direction="join").iloc[0]
    # the event side is recorded unchanged; the *executed* trade side is what inverts
    assert join["side"] == fade["side"] == -1.0
    assert join["trade_side"] == -fade["trade_side"]
    assert join["stop_px"] == 100.0 - 3.0 and join["target_px"] == 100.0 + 2.0 * 3.0


def test_flat_at_day_end_when_bracket_unresolved():
    bars, ev = _single_event_frame(fill=100.0, atr=1.0)   # bracket never touched (range +-0.2)
    tr = ict.walk_sweep_trades(bars, ev, k=2.0, direction="fade").iloc[0]
    assert tr["exit_reason"] == "flat_close"
    assert tr["exit_i"] == len(bars) - 1                  # last bar of the day


def test_no_trade_when_entry_atr_nan():
    import numpy as np
    bars, ev = _single_event_frame()
    a = bars["atr300"].to_numpy(float).copy(); a[5] = np.nan
    bars["atr300"] = a
    tr = ict.walk_sweep_trades(bars, ev, k=2.0, direction="fade")
    assert tr.empty


# ---- Task 5: stage-1 first-touch contest + deterministic base-rate control ----
def test_contest_hit_directional():
    import numpy as np, pandas as pd
    n = 10
    bars = pd.DataFrame({
        "open": [100.0] * n, "high": [100.0] * n, "low": [100.0] * n,
        "close": [100.0] * n, "volume": 0.0,
        "trading_day": pd.Timestamp("2025-06-10"),
        "bar_from_end": np.arange(n - 1, -1, -1), "atr300": [1.0] * n,
    }, index=pd.date_range("2025-06-10 06:00", periods=n, freq="5min"))
    hh = bars["high"].to_numpy(float).copy(); hh[3] = 103.5   # +1R=3 touched first for a long
    bars["high"] = hh
    assert ict.contest_hit(bars, 0, +1.0) == 1.0       # favourable before adverse
    assert ict.contest_hit(bars, 0, -1.0) == 0.0       # short: adverse (up-move) first


def test_stage1_uses_control_not_simulation():
    bars, ev = _single_event_frame()
    ph, pl = ict.find_pools(bars)
    sw = ict.find_sweeps(bars, ph, pl)
    ctrl = ict.control_entries(bars, sw, ph, pl)
    assert set(ctrl.columns) >= {"entry_i", "side"}     # deterministic index/side, no RNG
    out = ict.stage1(bars, sw, ctrl)
    assert set(out) >= {"p_event", "p_base", "z", "passed"}


def test_two_proportion_z_matches_manual():
    import math
    z = ict.two_proportion_z(0.6, 100, 0.4, 100)
    p = (0.6 * 100 + 0.4 * 100) / 200
    se = math.sqrt(p * (1 - p) * (1 / 100 + 1 / 100))
    assert abs(z - (0.6 - 0.4) / se) < 1e-9


# ---- Task 6: derived verdict ----
def test_verdict_is_false_when_any_gate_fails():
    # A synthetic flat frame (ATR(300) undefined) cannot pass every gate -> supported False.
    bars, _ = make_frame_with_two_equal_highs()
    bars = ict.prep(bars)
    out = ict.run(bars=bars)
    assert "supported" in out["verdict"] and "reasons" in out["verdict"]
    assert out["verdict"]["supported"] is False          # no real edge on a synthetic flat frame


# ---- Task 7: no-lookahead truncation ----
def test_no_lookahead_truncation():
    """Truncating the frame right after a resolved trade's exit leaves that trade unchanged.
    The exit must be an INTERIOR bar (bracket hit before day-end) so the truncation actually
    removes future bars - a day-end flat_close exit would make the cut a no-op and the test
    vacuous."""
    import numpy as np, pandas as pd
    bars, ev = _single_event_frame(fill=100.0, atr=1.0)
    hh = bars["high"].to_numpy(float).copy(); hh[7] = 103.5   # short stop (103) touched at bar 7
    bars["high"] = hh
    full = ict.walk_sweep_trades(bars, ev, k=2.0, direction="fade")
    assert full.iloc[0]["exit_reason"] == "stop"        # resolved before the day's last bar
    assert int(full.iloc[0]["exit_i"]) < len(bars) - 1  # non-trivial: there is future data to drop
    cut = int(full.iloc[0]["exit_i"]) + 1
    tr = ict.walk_sweep_trades(bars.iloc[:cut].reset_index(drop=True), ev, k=2.0, direction="fade")
    pd.testing.assert_frame_equal(full.iloc[:1].reset_index(drop=True), tr)
