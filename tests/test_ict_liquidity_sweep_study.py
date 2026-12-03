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
