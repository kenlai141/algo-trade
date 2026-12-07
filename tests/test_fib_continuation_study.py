"""Tests for scripts/fib_continuation_study.py (loaded by path, mirrors test_gbt_signal_study)."""
import importlib.util as ilu
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = ilu.spec_from_file_location("fib_continuation_study", ROOT / "scripts" / "fib_continuation_study.py")
FIB = ilu.module_from_spec(_spec)
_spec.loader.exec_module(FIB)
from alpharesearch import config  # noqa: E402


# --------------------------------------------------------------------- Task 1: scaffold
def test_module_exposes_pre_registered_constants():
    assert FIB.ADX_GRID == (20.0, 25.0, 30.0)
    assert FIB.PRIMARY_ADX == 25.0
    assert FIB.K_GRID == (2.0, 3.0)
    assert FIB.PRIMARY_K == 2.0
    assert FIB.RISK_ATR_MULT == 3.0
    assert FIB.POCKET_LO == 0.50 and FIB.POCKET_HI == 0.618
    assert FIB.SWING_K == 3


# ------------------------------------------------------------------------ Task 2: refs
def _ref_frame():
    """3 days x 30 asia-ish bars with a rising close so EMA250 slope is well defined."""
    rows = []
    px = 100.0
    for d in range(3):
        day = pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)
        for i in range(30):
            px += 0.5
            rows.append({"datetime": day + pd.Timedelta(minutes=5 * i),
                         "open": px - 0.2, "high": px + 0.5, "low": px - 0.5,
                         "close": px, "volume": 0.0, "trading_day": day, "session": "asia",
                         "bar_of_day": i, "bar_from_end": 29 - i})
    return pd.DataFrame(rows).set_index("datetime").sort_index()


def test_add_refs_are_prior_day_and_day_constant():
    # short windows so ATR/EMA are populated within the tiny synthetic frame
    bars = FIB.add_refs(_ref_frame(), ema_span=20, atr_n=5)
    d0 = pd.Timestamp("2026-01-01")
    d1 = pd.Timestamp("2026-01-02")
    # day 0 has no prior day -> NaN refs; day 1 carries a finite value
    assert np.isnan(bars.loc[bars["trading_day"] == d0, "atr300_ref"].to_numpy()).all()
    day1 = bars[bars["trading_day"] == d1]
    assert np.isfinite(day1["atr300_ref"]).all()
    # constant within the day (a single value for the whole session)
    assert day1["atr300_ref"].nunique() == 1 and day1["ema250_ref"].nunique() == 1
    assert "adx_14_h1" in bars.columns and "ema250_slope_ref" in bars.columns


def test_add_refs_slope_never_sees_own_day():
    # ema250_slope_ref for a day must be fixed by PRIOR days only: thrashing a day's late
    # bars must not change that day's own slope value (the prior-day leak guard).
    base = FIB.add_refs(_ref_frame(), ema_span=20, atr_n=5)
    d2 = pd.Timestamp("2026-01-03")          # day-0/1 slope are NaN warm-up; day-2 is finite
    before = base.loc[base["trading_day"] == d2, "ema250_slope_ref"].to_numpy()
    assert np.isfinite(before).all()
    mutated = _ref_frame()
    late = mutated["trading_day"] == d2
    mutated.loc[late, ["open", "high", "low", "close"]] = 500.0   # spike day-2's own closes
    after = FIB.add_refs(mutated, ema_span=20, atr_n=5)
    after = after.loc[after["trading_day"] == d2, "ema250_slope_ref"].to_numpy()
    assert np.allclose(before, after, equal_nan=True), "slope ref leaked day-2's own bars"


# -------------------------------------------------------------------- Task 3: impulses
def test_asia_impulses_confirmed_pair_geometry():
    # V then rise: a clear swing low at idx 3, swing high later -> one up impulse.
    n = 24
    closes = np.array([10, 9, 8, 7, 8, 9, 10, 11, 12, 13, 14, 15,
                       14, 13, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21], dtype=float)
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    day = pd.Timestamp("2026-01-01")
    b = pd.DataFrame({
        "open": closes, "high": closes + 0.5, "low": closes - 0.5, "close": closes,
        "trading_day": [day] * n, "session": ["asia"] * n,
        "bar_of_day": np.arange(n), "bar_from_end": np.arange(n, 0, -1) - 1}, index=idx)
    imp = FIB.asia_impulses(b, k=3)
    assert len(imp) >= 1
    up = imp[imp["direction"] == 1]
    assert len(up) >= 1, "no up-impulse from a confirmed low->high pair"
    row = up.iloc[0]
    assert row["R"] == pytest.approx(row["hi_px"] - row["lo_px"])
    assert row["start_i"] < row["end_i"]                 # leg is time-ordered
    assert row["end_i"] >= FIB.SWING_K                   # second pivot is confirmed


# ----------------------------------------------------------------------- Task 4: events
def _event_frame_and_impulse():
    """Up-impulse low->high, then a pullback that dips into the 50-61.8% pocket and resumes.
    Bars are hand-built so the deepest retrace low lands at a known depth of R."""
    # impulse: swing low 100 at i=3, swing high 110.2 at i=11  => R=10, term=~110
    prices = [102, 101, 100.2, 100, 101, 103, 105, 107, 108, 109, 110, 110.2,   # up to i=11
              108, 106, 104.85, 105.5, 107, 109, 111]                          # retrace ~104.85 then resume
    n = len(prices)
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    day = pd.Timestamp("2026-01-01")
    b = pd.DataFrame({
        "open": prices, "high": [p + 0.3 for p in prices], "low": [p - 0.3 for p in prices],
        "close": prices, "volume": 0.0,
        "trading_day": [day] * n, "session": ["asia"] * n,
        "bar_of_day": np.arange(n), "bar_from_end": np.arange(n, 0, -1) - 1}, index=idx)
    b = FIB.add_refs(b, ema_span=20, atr_n=5)
    b["ema250_ref"] = 90.0          # force trend-up side of the gate
    b["ema250_slope_ref"] = 1.0
    b["adx_14_h1"] = 30.0           # passes every ADX arm
    b["atr300_ref"] = 5.0
    imp = pd.DataFrame([{"day": day, "direction": 1, "start_i": 3, "end_i": 11,
                         "lo_i": 3, "hi_i": 11, "lo_px": 100.0, "hi_px": 110.0, "R": 10.0}])
    return b, imp


def test_find_fib_events_pocket_touch_and_confirm():
    b, imp = _event_frame_and_impulse()
    ev = FIB.find_fib_events(b, imp, adx_gate=25.0)
    assert len(ev) == 1
    e = ev.iloc[0]
    assert e["side"] == 1.0
    assert e["confirm_i"] > 14            # confirm strictly after the ~104.85 retrace low bar (i=14)
    # pocket touch: deepest low reached >=50% (<=105) but held >=61.8% - tol (>= ~103.8)
    deepest = b["low"].iloc[12:int(e["confirm_i"]) + 1].min()
    assert deepest <= 110.0 - 0.50 * 10.0 + 0.6
    assert deepest >= 110.0 - 0.618 * 10.0 - 0.10 * 5.0


def test_find_fib_events_blowthrough_invalidates():
    b, imp = _event_frame_and_impulse()
    # push the retrace far below the 61.8% deep bound before any resume
    b.loc[b.index[14], "low"] = 100.0     # 100 is 1.0*R deep -> pocket breached
    b.loc[b.index[14], "close"] = 100.1
    ev = FIB.find_fib_events(b, imp, adx_gate=25.0)
    assert len(ev) == 0, "a retrace through the golden pocket must not confirm"


def test_find_fib_events_respects_trend_gate():
    b, imp = _event_frame_and_impulse()
    b["adx_14_h1"] = 10.0                 # below every arm
    assert len(FIB.find_fib_events(b, imp, adx_gate=25.0)) == 0


# ------------------------------------------------------------------------ Task 5: walk
def _walk_frame():
    n = 20
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    day = pd.Timestamp("2026-01-01")
    px = np.full(n, 100.0)
    b = pd.DataFrame({"open": px, "high": px + 0.5, "low": px - 0.5, "close": px,
                      "trading_day": [day] * n, "session": ["asia"] * n,
                      "bar_of_day": np.arange(n), "bar_from_end": np.arange(n, 0, -1) - 1},
                     index=idx)
    b["atr300_ref"] = 1.0          # 1R = 3.0 exactly
    return b


def _entries(rows):
    return pd.DataFrame(rows, columns=["confirm_i", "side"])


def test_walk_bracket_geometry_and_entry_lag():
    b = _walk_frame()
    tr = FIB.walk_fib_trades(b, _entries([(3, 1.0)]), k=2.0)
    row = tr.iloc[0]
    assert row["entry_i"] == 4 and row["entry_px"] == b["open"].iloc[4]
    assert row["stop_px"] == pytest.approx(row["entry_px"] - 3.0)
    assert row["target_px"] == pytest.approx(row["entry_px"] + 2.0 * 3.0)


def test_walk_stop_checked_before_target():
    b = _walk_frame()
    fill = b["open"].iloc[4]
    b.loc[b.index[5], "low"] = fill - 4.0        # spans stop
    b.loc[b.index[5], "high"] = fill + 7.0       # and target on the same bar
    tr = FIB.walk_fib_trades(b, _entries([(3, 1.0)]), k=2.0)
    assert tr.iloc[0]["exit_reason"] == "stop"


def test_walk_flat_at_day_end():
    b = _walk_frame()
    tr = FIB.walk_fib_trades(b, _entries([(3, 1.0)]), k=2.0)   # never reaches 3 pts
    assert tr.iloc[0]["exit_reason"] == "flat_close"
    assert tr.iloc[0]["exit_i"] == len(b) - 1


def test_walk_no_entry_inside_flat_buffer():
    b = _walk_frame()
    last = len(b) - 1 - config.FLAT_BUFFER_BARS   # entry lands inside the 6-bar buffer
    assert len(FIB.walk_fib_trades(b, _entries([(last, 1.0)]), k=2.0)) == 0


def test_walk_trades_do_not_overlap():
    b = _walk_frame()
    tr = FIB.walk_fib_trades(b, _entries([(1, 1.0), (2, 1.0), (3, 1.0)]), k=2.0)
    assert len(tr) == 1


def test_walk_invert_flips_side():
    b = _walk_frame()
    real = FIB.walk_fib_trades(b, _entries([(3, 1.0)]), k=2.0)
    inv = FIB.walk_fib_trades(b, _entries([(3, 1.0)]), k=2.0, invert=True)
    assert real.iloc[0]["side"] == -inv.iloc[0]["side"]


# ------------------------------------------------------------- Task 6: summary/placebo/stage1
def test_summarize_columns_and_empty():
    b = _walk_frame()
    tr = FIB.walk_fib_trades(b, _entries([(3, 1.0)]), k=2.0)
    s = FIB.summarize(tr, tag="x")
    assert {"tag", "n_trades", "ev_net_bps", "hit_rate", "avg_r_multiple",
            "median_hold_bars", "flat_share"} <= set(s)
    e = FIB.summarize(tr.iloc[0:0], tag="e")
    assert e["n_trades"] == 0 and e["ev_net_bps"] != e["ev_net_bps"]   # NaN on empty


def test_placebo_deterministic_and_disjoint():
    b = _walk_frame()
    b["ema250_ref"] = 50.0
    b["ema250_slope_ref"] = 1.0
    b["adx_14_h1"] = 30.0
    ev = _entries([(5, 1.0), (12, 1.0)])
    p1 = FIB.placebo_events(b, ev, adx_gate=25.0, seed=7)
    p2 = FIB.placebo_events(b, ev, adx_gate=25.0, seed=7)
    assert list(p1["confirm_i"]) == list(p2["confirm_i"]), "placebo must be deterministic"
    assert set(p1["confirm_i"]).isdisjoint({5, 12}), "placebo reused an event bar"


# --------------------------------------------------------------------------- Task 7: run
def test_run_returns_verdict_and_counts_trials():
    bars = _event_frame_and_impulse()[0]         # one clean confirmed Asia setup with gates on
    before = config.TRIALS
    out = FIB.run(bars=bars)
    assert set(out) >= {"grid", "controls", "stage1", "trades", "verdict"}
    assert {"primary", "inversion", "placebo"} <= set(out["controls"]["cut"].unique())
    for key in ("supported", "fold_sign_consistency", "dsr", "ev_stressed_bps",
                "n_trials", "n_events_primary", "testable"):
        assert key in out["verdict"]
    assert config.TRIALS > before, "scored cells must advance config.TRIALS"


def test_run_not_supported_on_thin_sample():
    bars = _event_frame_and_impulse()[0]
    out = FIB.run(bars=bars)
    # a single event cannot beat the DSR>0.5 / >=20-trade bar: verdict must be a null
    assert out["verdict"]["supported"] is False


# ------------------------------------------------------------------------ Task 8: report/nolook
def test_events_have_no_lookahead_under_future_mutation():
    b, imp = _event_frame_and_impulse()
    e = FIB.find_fib_events(b, imp, adx_gate=25.0)
    assert len(e) == 1
    ci = int(e.iloc[0]["confirm_i"])
    b2 = b.copy()
    b2.loc[b2.index[ci + 1]:, ["open", "high", "low", "close"]] = 999.0
    e2 = FIB.find_fib_events(b2, imp, adx_gate=25.0)
    # the confirm at/before ci must be unchanged: mutating only bars after ci cannot move it
    if len(e2):
        assert int(e2.iloc[0]["confirm_i"]) == ci


def test_report_runs(capsys):
    bars = _event_frame_and_impulse()[0]
    FIB._report(FIB.run(bars=bars))
    out = capsys.readouterr().out
    assert "FIBONACCI" in out.upper() and "VERDICT" in out.upper()
