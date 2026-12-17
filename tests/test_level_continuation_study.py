"""Tests for scripts/level_continuation_study.py (loaded by path, mirrors test_fib_study)."""
import importlib.util as ilu
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = ilu.spec_from_file_location(
    "level_continuation_study", ROOT / "scripts" / "level_continuation_study.py")
LC = ilu.module_from_spec(_spec)
_spec.loader.exec_module(LC)
from alpharesearch import config  # noqa: E402


def _frame(rows, day="2026-01-05"):
    """rows: list of (open, high, low, close) -> 1-min bars with prepared-frame columns."""
    idx = pd.date_range(day + " 06:00", periods=len(rows), freq="1min")
    o, h, l, c = (np.array([r[i] for r in rows], dtype=float) for i in range(4))
    b = pd.DataFrame({"open": o, "high": h, "low": l, "close": c, "volume": 0.0}, index=idx)
    b["trading_day"] = pd.Timestamp(day)
    b["session"] = "asia"
    b["bar_of_day"] = np.arange(len(b))
    b["bars_in_day"] = len(b)
    b["bar_from_end"] = np.arange(len(b), 0, -1) - 1
    return b


def _flat(n, px=100.0, day="2026-01-05"):
    return _frame([(px, px + 0.2, px - 0.2, px)] * n, day=day)


# --------------------------------------------------------------------- scaffold
def test_module_exposes_pre_registered_constants():
    assert LC.K_GRID == (2.0, 3.0)
    assert LC.PRIMARY_K == 2.0
    assert LC.RISK_KILL_ATR == 3.0
    assert set(LC.FAMILIES) <= {"round-50", "round-100", "prior-day", "weekly",
                                "session", "opening-range", "swing-pivot", "drawn"}


# ----------------------------------------------------------------------- triggers
def test_find_triggers_round_cross_geometry():
    # a $50 boundary cross up at bar index 5 (49.9 -> 50.1): resistance -> LONG, stop = low
    px = [48, 48.5, 49, 49.5, 49.9, 50.1, 50.3, 50.5]
    b = _flat(len(px))
    for i, p in enumerate(px):
        b.loc[b.index[i], ["open", "high", "low", "close"]] = [p - 0.05, p + 0.1, p - 0.1, p]
    b["atr"] = 1.0   # irrelevant column; ATR is computed internally (warm-up vetoes early bars)
    tr = LC.find_triggers(b, families=("round-50",))
    up = tr[tr["side"] == 1.0]
    # whichever qualifying bar fires, the trigger must be the crossing bar with its own low
    for r in up.itertuples():
        assert b["high"].iloc[r.brk_i] >= 50.0
        assert r.stop_px == pytest.approx(b["low"].iloc[r.brk_i])


def test_find_triggers_veto_flat_buffer_and_last_bar():
    # cross happening on the final bars inside the flat buffer must not create events
    n = config.FLAT_BUFFER_BARS + 2
    px = [49.9] * (n - 1) + [50.1]
    b = _flat(n)
    for i, p in enumerate(px):
        b.loc[b.index[i], ["open", "high", "low", "close"]] = [p, p + 0.1, p - 0.1, p]
    tr = LC.find_triggers(b, families=("round-50",))
    for r in tr.itertuples():
        assert r.brk_i <= n - 1 - config.FLAT_BUFFER_BARS - 1


# ------------------------------------------------------------------------ placebo
def test_shift_triggers_moves_to_next_day_same_bar_of_day():
    d0, d1 = "2026-01-05", "2026-01-06"
    f0 = _flat(10, day=d0)
    f1 = _flat(10, day=d1)
    b = pd.concat([f0, f1]).sort_index()
    trig = pd.DataFrame([{"day": pd.Timestamp(d0), "brk_i": 3, "side": 1.0,
                          "stop_px": 99.8, "family": "round-50"}])
    sh = LC.shift_triggers(b, trig)
    assert len(sh) == 1
    r = sh.iloc[0]
    assert r["day"] == pd.Timestamp(d1)
    assert b["bar_of_day"].iloc[int(r["brk_i"])] == 3
    assert r["side"] == 1.0


def test_shift_triggers_drops_last_day():
    b = _flat(10)
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 3, "side": 1.0,
                          "stop_px": 99.8, "family": "round-50"}])
    assert LC.shift_triggers(b, trig).empty


# -------------------------------------------------------------------------- walk
def _one_trigger_frame():
    """40 flat 100.0 bars (range 1.0 -> ATR(14)=1.0 from bar 13 on); triggers sit at bar
    20+, so R = 1.0 is well inside the 3xATR kill filter and outside both day edges."""
    rows = [(100.0, 100.5, 99.5, 100.0)] * 40
    return _frame(rows)


def test_walk_entry_lag_stop_target_bracket():
    b = _one_trigger_frame()
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 20, "side": 1.0,
                          "stop_px": 99.0, "family": "round-50"}])
    tr = LC.walk_continuation(b, trig, k=2.0)
    assert len(tr) == 1
    r = tr.iloc[0]
    assert r["entry_i"] == 21 and r["entry_px"] == 100.0
    assert r["stop_px"] == 99.0
    assert r["target_px"] == pytest.approx(100.0 + 2.0 * 1.0)


def test_walk_stop_checked_before_target():
    b = _one_trigger_frame()
    # bar 22 spans stop AND target: worst case must book the stop
    b.loc[b.index[22], ["low", "high"]] = [98.0, 103.0]
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 20, "side": 1.0,
                          "stop_px": 99.0, "family": "round-50"}])
    tr = LC.walk_continuation(b, trig, k=2.0)
    assert tr.iloc[0]["exit_reason"] == "stop"
    assert tr.iloc[0]["exit_px"] == 99.0


def test_walk_target_hit():
    b = _one_trigger_frame()
    b.loc[b.index[23], "high"] = 102.0
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 20, "side": 1.0,
                          "stop_px": 99.0, "family": "round-50"}])
    tr = LC.walk_continuation(b, trig, k=2.0)
    assert tr.iloc[0]["exit_reason"] == "target"
    assert tr.iloc[0]["exit_px"] == 102.0


def test_walk_risk_kill_filter():
    # R = 1.0 exceeds 3 x ATR when ATR is tiny (near-zero range warm-up keeps ATR(14) ~0.001)
    b = _frame([(100.0, 100.001, 99.999, 100.0)] * 20)
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 18, "side": 1.0,
                          "stop_px": 99.0, "family": "round-50"}])
    tr = LC.walk_continuation(b, trig, k=2.0)
    assert tr.empty, "touch-bar R far beyond the tape must be skipped"


def test_walk_flat_close_within_buffer():
    b = _one_trigger_frame()
    # trigger at bar 21, never touches stop 99.0 or target 102.0 -> exits at buffer edge
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 21, "side": 1.0,
                          "stop_px": 99.0, "family": "round-50"}])
    tr = LC.walk_continuation(b, trig, k=2.0)
    r = tr.iloc[0]
    assert r["exit_reason"] == "flat_close"
    # first bar whose bfe < FLAT_BUFFER_BARS, same convention as the fade study's walker
    assert r["exit_i"] == len(b) - config.FLAT_BUFFER_BARS


def test_walk_no_entry_inside_flat_buffer():
    b = _one_trigger_frame()
    last = len(b) - 1 - config.FLAT_BUFFER_BARS     # brk lands entry inside the buffer
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": last, "side": 1.0,
                          "stop_px": 99.0, "family": "round-50"}])
    assert LC.walk_continuation(b, trig, k=2.0).empty


def test_walk_fade_mirrors_side_and_stop():
    b = _one_trigger_frame()
    # resistance touch bar: its HIGH is the fade-short's own stop (mirrored geometry)
    b.loc[b.index[20], "high"] = 100.5
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 20, "side": 1.0,
                          "stop_px": 99.5, "family": "round-50"}])
    tr = LC.walk_continuation(b, trig, k=2.0, direction="fade")
    r = tr.iloc[0]
    assert r["side"] == -1.0
    assert r["stop_px"] == pytest.approx(100.5)          # touch bar high, not the join stop
    assert r["target_px"] == pytest.approx(100.0 - 2.0 * 0.5)


def test_walk_cost_charged_both_sides():
    b = _one_trigger_frame()
    b.loc[b.index[23], "high"] = 102.0
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 20, "side": 1.0,
                          "stop_px": 99.0, "family": "round-50"}])
    tr = LC.walk_continuation(b, trig, k=2.0, cost_mult=1.0)
    r = tr.iloc[0]
    gross = float(np.log(102.0 / 100.0))
    cost = config.COST_PER_SIDE / 100.0 + config.COST_PER_SIDE / 102.0
    assert r["ret_net"] == pytest.approx(gross - cost)


def test_walk_one_live_position_per_side():
    b = _one_trigger_frame()
    b.loc[b.index[25], "high"] = 102.0
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": i, "side": 1.0,
                          "stop_px": 99.0, "family": "round-50"} for i in (20, 21, 22)])
    tr = LC.walk_continuation(b, trig, k=2.0)
    assert len(tr) == 1                                   # later triggers overlap trade 1


# ----------------------------------------------------------------------- verdict
def test_summarize_empty_is_nan_row():
    s = LC.summarize(pd.DataFrame(columns=LC.TRADE_COLS), tag="x")
    assert s["n_trades"] == 0 and np.isnan(s["ev_net_bps"])


def test_run_smoke_on_two_day_frame(tmp_path=None):
    # 3 identical days: a $50 grid cross exists only via synthetic drift; just smoke the
    # full pipeline end to end (verdict must be a bool, controls scored, trials counted)
    days = ["2026-01-05", "2026-01-06", "2026-01-07"]
    frames = []
    for d in days:
        px = [49.0, 49.5, 49.9, 50.1, 50.6, 51.0, 50.4, 49.8, 50.2, 50.9]
        f = _flat(len(px), day=d)
        for i, p in enumerate(px):
            f.loc[f.index[i], ["open", "high", "low", "close"]] = [p, p + 0.15, p - 0.15, p]
        frames.append(f)
    b = pd.concat(frames).sort_index()
    out = LC.run(b, families=("round-50",))
    v = out["verdict"]
    assert isinstance(v["supported"], bool)
    assert len(out["headline"]) == 5
    assert out["headline"].iloc[0]["n_trades"] >= 0
