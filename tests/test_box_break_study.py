"""Tests for the coil-breakout study: causality of the box state, and the group definitions.

The load-bearing claim of scripts/box_break_study.py is that a break is labelled using ONLY bars
up to t-1, so every box test has two halves: a future bar must not change the answer, and a PAST
bar must. Without the second half the first passes vacuously (a function that reads nothing at all
also ignores the future), which is the trap this file's fixtures are built to avoid.

Frames are hand-built and satisfy the REAL pre-registered thresholds (>= 36-bar box, efficiency
<= 0.15, 0.35 x trailing median day range) rather than loosened copies of them, and atr300 is
pinned so gap and 1R come out exact.
"""
import importlib.util as ilu
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
_spec = ilu.spec_from_file_location(
    "box_break_study", ROOT / "scripts" / "box_break_study.py")
BS = ilu.module_from_spec(_spec)
_spec.loader.exec_module(BS)

PER_DAY = 60
N_DAYS = 7
BAND = BS.SIDEWAYS_BAND_FRAC * 10.0          # prior days range 10 -> band 3.5
ATR = 5.0                                    # pinned: 1R = 15.0, gap = (level - edge)/5


def _chop(cycles: int, peaks: tuple[int, ...]) -> list[tuple[float, float, float]]:
    """(high, low, close) for `cycles` six-bar oscillations between 100.5 and 102.9.

    Only the cycles listed in `peaks` print the 102.9 top; the rest cap at 102.0, so the number of
    separate visits to the coil top equals len(peaks) while the width stays 2.4 (< band 3.5).
    """
    rows = []
    for c in range(cycles):
        top = 102.9 if c in peaks else 102.0
        rows += [(100.7, 100.5, 100.6), (101.4, 100.6, 101.3), (top, 101.2, top - 0.1),
                 (top - 0.1, 101.5, 101.6), (101.6, 100.9, 101.0), (101.0, 100.6, 100.7)]
    return rows


def _frame(prev_high: float = 105.0, cycles: int = 8, peaks: tuple[int, ...] = (0, 2, 4, 6),
           break_bar: int = 50, drift: bool = False) -> pd.DataFrame:
    """7 x 60 M5 bars. Days 0-5 trade a flat 95-105 band (range 10). Day 6 coils, then at
    `break_bar` closes above `prev_high`.

    drift=True replaces the coil with a monotone creep of the same 48 bars inside the same band --
    containment holds but efficiency does not, which is what the `live` gate is for.
    """
    rows = []
    for d in range(N_DAYS):
        day = pd.Timestamp("2026-01-05") + pd.Timedelta(days=d)
        for i in range(PER_DAY):
            if d < N_DAYS - 1:
                hi, lo, cl = 105.0, 95.0, 100.0
            elif drift and i < break_bar:
                cl = 100.5 + 3.0 * i / break_bar
                hi, lo = cl + 0.1, cl - 0.1
            elif i < 6 * cycles and i < break_bar:
                hi, lo, cl = _chop(cycles, peaks)[i]
            elif i == break_bar:
                hi, lo, cl = prev_high + 1.0, 101.0, prev_high + 0.6
            elif i > break_bar:
                hi, lo, cl = prev_high + 1.2, prev_high + 0.4, prev_high + 0.8
            else:
                hi, lo, cl = 101.0, 100.5, 100.7
            rows.append({"datetime": day + pd.Timedelta(minutes=5 * i),
                         "open": lo + 0.05, "high": hi, "low": lo, "close": cl,
                         "trading_day": day, "session": "london",
                         "bar_from_end": PER_DAY - 1 - i,
                         "prev_high": prev_high, "prev_low": 95.0,
                         "ema100": 100.0, "atr300": ATR})
    return pd.DataFrame(rows).set_index("datetime")


def _state(bars):
    """(band, run_starts) for a frame -- the two causal views every box lookup needs."""
    band = BS.band_ref(bars)
    return band, BS.run_starts(bars, band)


# ---- band_ref: the regime yardstick must not measure its own day ----
def test_band_ref_uses_previous_days_only():
    bars = _frame()
    band = BS.band_ref(bars)
    assert np.isnan(band[:5 * PER_DAY]).all()               # min_periods=5: no yardstick yet
    assert np.isclose(band[5 * PER_DAY], BAND)              # day 5 sees exactly 5 prior days
    assert np.isclose(band[-1], BAND)
    # the real test: make the CURRENT day enormous and its own band must not move
    big = _frame()
    big.loc[big.index[6 * PER_DAY:], "high"] = 130.0
    assert np.isclose(BS.band_ref(big)[-1], BAND)


def test_band_ref_is_constant_within_a_day():
    band = BS.band_ref(_frame())[6 * PER_DAY:7 * PER_DAY]
    assert len({round(float(x), 12) for x in band}) == 1   # one yardstick per day, not per bar


# ---- run_starts: containment, and causal ----
def test_run_starts_cuts_when_the_band_would_be_breached():
    bars = _frame()
    _, start = _state(bars)
    t = 6 * PER_DAY + 50
    assert start[t - 1] == 6 * PER_DAY                      # the whole coil is one run
    assert start[t] == t                                    # the break bar opens the next run


def test_run_starts_truncation_leaves_the_past_unchanged():
    bars = _frame()
    band = BS.band_ref(bars)
    full = BS.run_starts(bars, band)
    cut = 6 * PER_DAY + 40                                  # mid-coil, before the break
    trunc = BS.run_starts(bars.iloc[:cut], band[:cut])
    assert (full[:cut] == trunc).all()
    assert (trunc < np.arange(cut)).any()                   # non-vacuous: runs really do span bars


# ---- box_at: reads <= t-1, needs length AND efficiency ----
def test_box_at_ignores_the_future_and_uses_the_past():
    bars = _frame()
    t = 6 * PER_DAY + 50
    band, start = _state(bars)
    base = BS.box_at(bars, t, start, band)
    assert base["live"] and base["bars"] == 50
    assert np.isclose(base["hi"], 102.9) and np.isclose(base["lo"], 100.5)
    assert base["top_tests"] == 4 and base["bot_tests"] >= 4
    assert base["efficiency"] <= BS.SIDEWAYS_MAX_ER

    later = bars.copy()                                     # a FUTURE bar spikes: history is intact
    later.loc[later.index[t + 3], "high"] = 300.0
    band2, start2 = _state(later)
    assert BS.box_at(later, t, start2, band2) == base

    earlier = bars.copy()                                   # a PAST bar digs: the box must change
    earlier.loc[earlier.index[t - 10], "low"] = 90.0
    band3, start3 = _state(earlier)
    moved = BS.box_at(earlier, t, start3, band3)
    assert moved["lo"] < base["lo"] or not moved["live"]


def test_box_at_is_not_live_before_it_reaches_min_bars():
    bars = _frame()
    band, start = _state(bars)
    t = 6 * PER_DAY + 20                                    # 20 bars: contained but too short
    assert not BS.box_at(bars, t, start, band)["live"]


def test_a_drift_inside_the_band_is_not_a_box():
    """Containment alone calls a crawl sideways; the efficiency gate is what rejects it."""
    bars = _frame(drift=True)
    t = 6 * PER_DAY + 50
    band, start = _state(bars)
    b = BS.box_at(bars, t, start, band)
    assert not b["live"] and b["bars"] >= BS.SIDEWAYS_MIN_BARS
    assert b["efficiency"] > BS.SIDEWAYS_MAX_ER


# ---- classify: the four groups are the four things they claim to be ----
def _events(bars, **kw):
    brk = BS.find_breakouts(bars, session="all")
    return BS.classify(bars, brk, **kw)


def test_classify_finds_the_tested_coil():
    ev = _events(_frame())
    assert len(ev) == 1 and ev.iloc[0]["group"] == "tested_coil"
    assert ev.iloc[0]["tests"] >= BS.TEST_MIN
    assert 0 <= ev.iloc[0]["gap_atr"] <= BS.WINDOW_ATR      # (105 - 102.9)/5 = 0.42


def test_classify_group_boundaries():
    brk_i = 6 * PER_DAY + 50
    far = _events(_frame(prev_high=110.0))                  # gap (110-102.9)/5 = 1.42 > window
    assert far.iloc[0]["brk_i"] == brk_i and far.iloc[0]["group"] == "box_elsewhere"

    # 102.85 sits between the coil peak's CLOSE (102.8) and its WICK (102.9), so the coil top
    # already reaches past the level without the level being broken early. Put the level any lower
    # and the peak close itself is the break, three bars into a run that is not yet a box.
    over = _events(_frame(prev_high=102.85))
    assert over.iloc[0]["brk_i"] == brk_i
    assert over.iloc[0]["gap_atr"] < 0 and over.iloc[0]["group"] == "box_covers_level"

    untested = _events(_frame(peaks=(0, 4)))                # 48 bars, only 2 visits to the top
    assert untested.iloc[0]["brk_i"] == brk_i
    assert untested.iloc[0]["tests"] == 2
    assert untested.iloc[0]["group"] == "untested_edge"


def test_classify_labels_events_not_trades_and_adds_nothing():
    """The walker returns only its own columns, so every label has to live on the event frame."""
    ev = _events(_frame())
    assert list(ev.columns) == ["brk_i", "side", "datetime", "up", "level", "edge", "gap_atr",
                                "tests", "box_bars", "efficiency", "group"]
    assert ev.iloc[0]["side"] == -1.0                       # find_breakouts' side is the FADE side


def test_classify_is_causal_end_to_end():
    """Truncating everything after the break bar cannot change how that break is labelled."""
    bars = _frame()
    t = 6 * PER_DAY + 50
    full = _events(bars)
    trunc = _events(bars.iloc[:t + 1])
    assert len(trunc) == len(full) == 1
    for col in ("group", "gap_atr", "tests", "edge"):
        assert full.iloc[0][col] == trunc.iloc[0][col]


# ---- risk geometry: the universal 3 x ATR(300) unit, unchanged by this study ----
def test_scored_bracket_uses_the_universal_risk_unit():
    bars = _frame()
    ev = _events(bars)
    tr = BS.scored(bars, ev)
    assert len(tr) == 1 and tr.iloc[0]["side"] == 1.0       # join the up-break -> long
    fill = tr.iloc[0]["entry_px"]
    assert np.isclose(tr.iloc[0]["stop_px"], fill - BS.RISK_ATR_MULT * ATR)
    assert np.isclose(tr.iloc[0]["target_px"], fill + 2.0 * BS.RISK_ATR_MULT * ATR)


# ---- the abstain itself: gates and the ceiling table ----
def test_run_abstains_on_thin_sample_and_still_reports_the_ceiling():
    out = BS.run(bars=_frame())
    v = out["verdict"]
    assert v["n_treated"] == 1 and v["gates"]["enough_sample"] is False
    assert v["supported"] is False                          # abstain, never a silent pass
    assert "ceiling: any live box" in "".join(out["power"]["cut"])
    assert out["power"].iloc[0]["n_events"] == 1
    assert set(out["events"]["group"]) <= set(BS.GROUPS)
    assert list(out["grid"]["tag"]) == list(BS.GROUPS)     # empty groups still get a row
