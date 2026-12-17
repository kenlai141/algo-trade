"""Tests for scripts/htf_sweep_trade_study.py (loaded by path, mirrors test_level_continuation_study).

The multi-timeframe level construction itself (HLS.build_htf_levels -> D.aggregate + MS.swings) is
already covered by htf_level_seq_study; here it is monkeypatched to a flat level so these tests
exercise THIS study's own logic: sweep detection / one-per-candle / reclaim wait, the shared
bracket walk, the day-shift placebo, and the end-to-end evaluate() verdict shape.
"""
import importlib.util as ilu
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = ilu.spec_from_file_location(
    "htf_sweep_trade_study", ROOT / "scripts" / "htf_sweep_trade_study.py")
HTS = ilu.module_from_spec(_spec)
_spec.loader.exec_module(HTS)
from alpharesearch import config  # noqa: E402

RULE = "15min"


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
    return _frame([(px, px + 0.5, px - 0.5, px)] * n, day=day)


def _set(b, i, ohlc):
    b.loc[b.index[i], ["open", "high", "low", "close"]] = ohlc


def _patch_levels(monkeypatch, res=105.0, sup=95.0):
    """Freeze the HTF level builder to a constant resistance/support line aligned to exec bars."""
    def fake(exec_df, rule, swing_k=3):
        n = len(exec_df)
        return {"prev_high": np.full(n, res), "prev_low": np.full(n, sup),
                "sw_hi": np.full(n, res), "sw_lo": np.full(n, sup)}
    monkeypatch.setattr(HTS.HLS, "build_htf_levels", fake)


# --------------------------------------------------------------------- scaffold
def test_module_exposes_pre_registered_constants():
    assert HTS.K_PRIMARY == 2.0 and HTS.K_ALT == 3.0
    assert HTS.RISK_KILL_ATR == 3.0
    assert HTS.ATR_N == 14
    assert HTS.SWEEP_BUF > 0 and HTS.RECLAIM_WIN > 0


# -------------------------------------------------------------------- triggers
def test_build_triggers_sweep_side_and_stop(monkeypatch):
    _patch_levels(monkeypatch)
    b = _flat(40)
    _set(b, 20, [104.0, 106.0, 104.0, 105.5])       # push through resistance 105 -> LONG
    _set(b, 30, [94.8, 95.0, 94.0, 94.5])           # push through support 95 -> SHORT
    joins, _ = HTS.build_triggers(b, RULE, "htf-bar")
    rj = joins[joins["family"] == "htf-bar/R"].iloc[0]
    assert rj["side"] == 1.0 and rj["brk_i"] == 20
    assert rj["stop_px"] == pytest.approx(b["low"].iloc[20])      # sweep bar low
    sj = joins[joins["family"] == "htf-bar/S"].iloc[0]
    assert sj["side"] == -1.0 and sj["brk_i"] == 30
    assert sj["stop_px"] == pytest.approx(b["high"].iloc[30])     # sweep bar high


def test_build_triggers_one_sweep_per_htf_candle(monkeypatch):
    _patch_levels(monkeypatch)
    b = _flat(40)                                    # 06:15..06:29 share one floor('15min') bucket
    _set(b, 16, [104.0, 106.0, 104.0, 105.5])        # first push-through of the candle
    _set(b, 18, [105.5, 106.0, 105.0, 105.6])        # second: must NOT create another event
    joins, _ = HTS.build_triggers(b, RULE, "htf-bar")
    r = joins[joins["family"] == "htf-bar/R"]
    assert len(r) == 1 and r.iloc[0]["brk_i"] == 16


def test_build_triggers_reclaim_waits_for_close_inside(monkeypatch):
    _patch_levels(monkeypatch)
    b = _flat(40)
    _set(b, 20, [104.0, 106.0, 104.0, 105.5])        # sweep up through 105
    _set(b, 21, [105.0, 105.2, 104.0, 104.0])        # close back BELOW 105 -> reclaim
    _, reclaims = HTS.build_triggers(b, RULE, "htf-bar")
    rc = reclaims[reclaims["family"] == "htf-bar/R-reclaim"].iloc[0]
    assert rc["side"] == -1.0                        # fades the sweep (opposite of the LONG join)
    assert rc["brk_i"] == 21
    assert rc["stop_px"] == pytest.approx(b["high"].iloc[20])   # stop at the sweep extreme


def test_build_triggers_no_reclaim_without_close_inside(monkeypatch):
    _patch_levels(monkeypatch)
    b = _flat(40)
    _set(b, 20, [104.0, 106.0, 104.0, 105.5])        # sweep up through 105
    for i in range(21, 40):                          # breakout RUNS: every close stays ABOVE 105
        _set(b, i, [106.0, 107.0, 105.5, 106.5])     # -> never closes back inside -> no reclaim
    _, reclaims = HTS.build_triggers(b, RULE, "htf-bar")
    assert reclaims.empty


def test_build_triggers_no_sweep_below_buffer(monkeypatch):
    _patch_levels(monkeypatch)
    b = _flat(40)
    _set(b, 20, [104.0, 105.05, 104.0, 104.5])       # wick 105.05 < 105 + 0.15*ATR -> not a sweep
    joins, reclaims = HTS.build_triggers(b, RULE, "htf-bar")
    assert joins.empty and reclaims.empty


# ------------------------------------------------------------------------ placebo
def test_shift_triggers_moves_to_next_day_same_bar_of_day(monkeypatch):
    b = pd.concat([_flat(20, day="2026-01-05"), _flat(20, day="2026-01-06")]).sort_index()
    b["bar_of_day"] = b.groupby("trading_day").cumcount()
    b["bar_from_end"] = 20 - b["bar_of_day"] - 1
    trig = pd.DataFrame([{"day": pd.Timestamp("2026-01-05"), "brk_i": 5, "side": 1.0,
                          "stop_px": 99.5, "family": "htf-bar/R"}])
    sh = HTS.shift_triggers(b, trig)
    assert len(sh) == 1
    r = sh.iloc[0]
    assert r["day"] == pd.Timestamp("2026-01-06")
    assert int(b["bar_of_day"].iloc[int(r["brk_i"])]) == 5
    assert r["side"] == 1.0
    assert r["stop_px"] == pytest.approx(b["low"].iloc[int(r["brk_i"])])   # recomputed extreme


def test_shift_triggers_drops_last_day():
    b = _flat(20)
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 5, "side": 1.0,
                          "stop_px": 99.5, "family": "htf-bar/R"}])
    assert HTS.shift_triggers(b, trig).empty


# -------------------------------------------------------------------------- walk
def _one_trigger_frame():
    """40 flat 100.0 bars (range 1.0 -> ATR(14)=1.0 from bar 13 on); trigger at bar 20 keeps
    R=1.0 inside the 3xATR kill filter and outside the flat buffer."""
    return _flat(40)


def test_walk_entry_lag_stop_target_bracket():
    b = _one_trigger_frame()
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 20, "side": 1.0,
                          "stop_px": 99.0, "family": "htf-bar/R"}])
    tr = HTS.walk_bracket(b, trig, k=2.0)
    r = tr.iloc[0]
    assert r["entry_i"] == 21 and r["entry_px"] == 100.0
    assert r["stop_px"] == 99.0
    assert r["target_px"] == pytest.approx(100.0 + 2.0 * 1.0)


def test_walk_stop_checked_before_target():
    b = _one_trigger_frame()
    _set(b, 22, [100.0, 103.0, 98.0, 100.0])         # bar spanning stop AND target -> book loss
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 20, "side": 1.0,
                          "stop_px": 99.0, "family": "htf-bar/R"}])
    tr = HTS.walk_bracket(b, trig, k=2.0)
    assert tr.iloc[0]["exit_reason"] == "stop" and tr.iloc[0]["exit_px"] == 99.0


def test_walk_target_hit():
    b = _one_trigger_frame()
    _set(b, 23, [100.0, 102.0, 100.0, 101.5])
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 20, "side": 1.0,
                          "stop_px": 99.0, "family": "htf-bar/R"}])
    tr = HTS.walk_bracket(b, trig, k=2.0)
    assert tr.iloc[0]["exit_reason"] == "target" and tr.iloc[0]["exit_px"] == 102.0


def test_walk_flat_close_within_buffer():
    b = _one_trigger_frame()
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 21, "side": 1.0,
                          "stop_px": 99.0, "family": "htf-bar/R"}])   # never reaches 99 or 102
    tr = HTS.walk_bracket(b, trig, k=2.0)
    assert tr.iloc[0]["exit_reason"] == "flat_close"
    assert tr.iloc[0]["exit_i"] == len(b) - config.FLAT_BUFFER_BARS


def test_walk_risk_kill_filter():
    b = _frame([(100.0, 100.001, 99.999, 100.0)] * 20)   # ATR ~0.001, so R=1.0 >> 3*ATR
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 18, "side": 1.0,
                          "stop_px": 99.0, "family": "htf-bar/R"}])
    assert HTS.walk_bracket(b, trig, k=2.0).empty


def test_walk_flip_mirrors_side_and_stop():
    b = _one_trigger_frame()
    _set(b, 20, [100.0, 100.5, 99.5, 100.0])         # sweep bar high 100.5 is the mirror stop
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 20, "side": 1.0,
                          "stop_px": 99.5, "family": "htf-bar/R"}])
    r = HTS.walk_bracket(b, trig, k=2.0, flip=True).iloc[0]
    assert r["side"] == -1.0
    assert r["stop_px"] == pytest.approx(100.5)      # mirrored geometry, not a bare sign flip
    assert r["target_px"] == pytest.approx(100.0 - 2.0 * 0.5)


def test_walk_cost_charged_both_sides():
    b = _one_trigger_frame()
    _set(b, 23, [100.0, 102.0, 100.0, 101.5])
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": 20, "side": 1.0,
                          "stop_px": 99.0, "family": "htf-bar/R"}])
    r = HTS.walk_bracket(b, trig, k=2.0, cost_mult=1.0).iloc[0]
    gross = float(np.log(102.0 / 100.0))
    cost = config.COST_PER_SIDE / 100.0 + config.COST_PER_SIDE / 102.0
    assert r["ret_net"] == pytest.approx(gross - cost)


def test_walk_one_live_position_per_leg():
    b = _one_trigger_frame()
    _set(b, 25, [100.0, 102.0, 100.0, 101.5])
    trig = pd.DataFrame([{"day": b["trading_day"].iloc[0], "brk_i": i, "side": 1.0,
                          "stop_px": 99.0, "family": "htf-bar/R"} for i in (20, 21, 22)])
    assert len(HTS.walk_bracket(b, trig, k=2.0)) == 1


# ----------------------------------------------------------------------- verdict
def test_evaluate_returns_gate_matrix(monkeypatch):
    _patch_levels(monkeypatch)
    b = _flat(40)
    _set(b, 20, [104.0, 106.0, 104.0, 105.5])
    _set(b, 21, [105.0, 105.2, 104.0, 104.0])         # sweep then reclaim
    df, triggers = HTS.evaluate(b, RULE, "htf-bar", HTS.SWEEP_BUF, HTS.RECLAIM_WIN)
    assert list(df["strategy"]) == ["join", "reclaim"]
    assert all(isinstance(s, bool) for s in df["supported"])
    assert set(triggers) == {"join", "reclaim"}
    # one sweep with a same-candle reclaim -> both strategies carry an event
    assert len(triggers["join"]) == 1 and len(triggers["reclaim"]) == 1
