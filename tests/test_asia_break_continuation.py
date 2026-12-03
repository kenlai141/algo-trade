"""Tests for the Asia-break continuation study (fixed 3xATR(300) bracket).

Definition of done per spec §9. Uses small synthetic frames so no full-cache
dependency; the walker is exercised directly with a pinned atr300.
"""
import importlib.util as ilu
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_spec = ilu.spec_from_file_location(
    "asia_break_continuation_study", ROOT / "scripts" / "asia_break_continuation_study.py")
AC = ilu.module_from_spec(_spec)
_spec.loader.exec_module(AC)
find_breakouts = AC.find_breakouts


def _bars(days=3, per_day=4):
    """Synthetic frame with the columns the walker needs. session='asia' for the
    first half of each day, 'london' for the second; bar_from_end counts down."""
    rows = []
    for d in range(days):
        day = pd.Timestamp("2026-01-01") + pd.Timedelta(days=d)
        for i in range(per_day):
            sess = "asia" if i < per_day // 2 else "london"
            rows.append({"datetime": day + pd.Timedelta(minutes=5 * i),
                         "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                         "trading_day": day, "session": sess,
                         "bar_from_end": per_day - 1 - i})
    return pd.DataFrame(rows).set_index("datetime")


def _one_breakout_frame():
    """One up-break: an Asia bar CLOSES above prev_high. Entry at next bar open.
    atr300 pinned to 1.0 so 1R = 3.0 exactly. per_day=12 so the breakout bar
    (index 1) has bar_from_end=10 >= FLAT_BUFFER_BARS(6), else find_breakouts
    drops it and no trade is produced."""
    b = _bars(days=1, per_day=12)
    b["prev_high"] = 100.5
    b["prev_low"] = 90.0
    b.loc[b.index[1], "close"] = 101.0     # bar 1 closes above prev_high -> up-break
    b["ema100"] = 95.0                      # finite so find_breakouts warm-up gate passes
    b["atr300"] = 1.0
    return b


# ---- Task 1: helpers ----
def test_add_atr300_present_and_warmup():
    b = _bars()
    out = AC.add_atr300(b, n=2)
    assert "atr300" in out.columns
    assert out["atr300"].iloc[:1].isna().all()   # min_periods=n -> first n-1 NaN


def test_session_end_index_last_of_group():
    b = _bars(days=1, per_day=4)
    end = AC._session_end_index(b)
    # asia = positions 0,1 -> last asia idx 1 ; london = 2,3 -> last 3
    assert list(end) == [1, 1, 3, 3]


# ---- Task 2: join, Mode A, bracket ----
def test_join_long_bracket_geometry():
    b = _one_breakout_frame()
    brk = find_breakouts(b, session="asia")
    tr = AC.walk_continuation_trades(b, brk, k=2.0, hold="run", direction="join")
    assert len(tr) == 1
    row = tr.iloc[0]
    assert row["side"] == 1.0                       # join the up-break = long
    fill = row["entry_px"]
    assert row["stop_px"] == fill - 3.0             # 1R = 3*atr300(=1)
    assert row["target_px"] == fill + 2.0 * 3.0     # 2R target


def test_stop_checked_before_target_worst_case():
    b = _one_breakout_frame()
    fill = b["open"].iloc[2]
    b.loc[b.index[2], "low"] = fill - 4.0           # spans stop (fill-3)
    b.loc[b.index[2], "high"] = fill + 7.0          # and target (fill+6)
    brk = find_breakouts(b, session="asia")
    tr = AC.walk_continuation_trades(b, brk, k=2.0, hold="run", direction="join")
    assert tr.iloc[0]["exit_reason"] == "stop"      # loss booked, not the target


def test_warmup_nan_atr_no_trade():
    b = _one_breakout_frame()
    b.loc[b.index[2], "atr300"] = np.nan            # entry bar ATR NaN
    brk = find_breakouts(b, session="asia")
    tr = AC.walk_continuation_trades(b, brk, k=2.0, hold="run", direction="join")
    assert len(tr) == 0


# ---- Task 3: Mode B + fade mirror ----
def test_mode_b_flat_at_session_end():
    b = _one_breakout_frame()
    brk = find_breakouts(b, session="asia")
    tr = AC.walk_continuation_trades(b, brk, k=2.0, hold="session", direction="join")
    assert len(tr) == 1
    row = tr.iloc[0]
    assert row["exit_reason"] == "flat_close"
    assert row["exit_i"] == int(AC._session_end_index(b)[row["entry_i"]])


def test_fade_side_flips_and_mirrors_stop():
    b = _one_breakout_frame()
    brk = find_breakouts(b, session="asia")
    join = AC.walk_continuation_trades(b, brk, k=2.0, hold="run", direction="join")
    fade = AC.walk_continuation_trades(b, brk, k=2.0, hold="run", direction="fade")
    assert join.iloc[0]["side"] == 1.0 and fade.iloc[0]["side"] == -1.0
    f = fade.iloc[0]
    assert f["stop_px"] > f["entry_px"] and f["target_px"] < f["entry_px"]


# ---- Task 4: summarize ----
def test_summarize_columns_and_empty():
    b = _one_breakout_frame()
    brk = find_breakouts(b, session="asia")
    tr = AC.walk_continuation_trades(b, brk, k=2.0, hold="run", direction="join")
    s = AC.summarize(tr, tag="x")
    for col in ("tag", "n_trades", "ev_net_bps", "hit_rate", "avg_r_multiple",
                "median_hold_bars", "eod_or_flat_share"):
        assert col in s
    empty = AC.summarize(tr.iloc[0:0], tag="e")
    assert empty["n_trades"] == 0 and empty["ev_net_bps"] != empty["ev_net_bps"]  # NaN


# ---- Task 5: run ----
def test_run_returns_keys_and_counts_six_trials():
    b = _bars(days=3, per_day=6)
    b["prev_high"] = 100.5
    b["prev_low"] = 90.0
    b.loc[b.index[1], "close"] = 101.0
    before = AC.config.TRIALS
    out = AC.run(bars=b)
    assert set(out) >= {"grid", "controls", "per_side", "trades", "verdict"}
    assert len(out["grid"]) == 4                       # {A,B} x {2R,3R}
    assert len(out["controls"]) == 3                   # primary, C1 fade, C2 non-Asia
    assert AC.config.TRIALS - before == 6              # primary + 3 sensitivity + C1 + C2
    assert "supported" in out["verdict"]
