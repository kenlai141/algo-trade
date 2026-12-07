# Fibonacci Intraday-Asia Retracement Continuation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `scripts/fib_continuation_study.py` — a leakage-free event study of a Fibonacci golden-pocket retracement continuation in the Asia session on XAUUSD M5, gated by ADX/EMA250 and judged by the repo's standard validation battery.

**Architecture:** A single owner module in `scripts/`, reusing `asia_breakout_fade_study.load_frames / fold_sign_consistency / deflated_strategy_sharpe` and the repo's causal primitives (`market_structure.swings/atr/adx`, `_daily_to_bars` day-shift pattern). Pipeline: prior-day references → confirmed Asia impulses → golden-pocket touch + resumption confirm (trend-gated, per ADX arm) → universal 3×ATR bracket → stage-1 frequency gate → controls → walk-forward + Deflated Sharpe → derived verdict. Pure functions, each unit-tested on synthetic frames.

**Tech Stack:** Python 3.13, pandas, numpy, pytest. No new dependencies; no cache rebuild (ATR/EMA/swings/ADX computed inline from `bars`).

Spec: [docs/superpowers/specs/2026-12-07-fib-continuation-design.md](../specs/2026-12-07-fib-continuation-design.md)

---

## File Structure

- **Create `scripts/fib_continuation_study.py`** — all study logic (constants, reference builder, impulse/event finders, bracket walker, placebo, stage-1, run/verdict, report). Mirrors `asia_break_continuation_study.py`.
- **Create `tests/test_fib_continuation_study.py`** — pure-function tests loaded by path (same pattern as `tests/test_gbt_signal_study.py`).
- **Deferred (not in this plan):** `notebooks/09_fib_continuation.ipynb` via a `nb_build_fib.py` builder — rendered after the runner passes, per spec §8.

Test-module loader header used throughout:

```python
import importlib.util as ilu
from pathlib import Path
import numpy as np
import pandas as pd
import pytest
from alpharesearch import config

ROOT = Path(__file__).resolve().parent.parent
_spec = ilu.spec_from_file_location("fib_continuation_study", ROOT / "scripts" / "fib_continuation_study.py")
FIB = ilu.module_from_spec(_spec)
_spec.loader.exec_module(FIB)
```

---

## Task 1: Module scaffold + constants

**Files:**
- Create: `scripts/fib_continuation_study.py`
- Test: `tests/test_fib_continuation_study.py`

- [ ] **Step 1: Write the failing test** — module imports and exposes the pre-registered constants.

```python
# tests/test_fib_continuation_study.py  (prepend the loader header above)
def test_module_exposes_pre_registered_constants():
    assert FIB.ADX_GRID == (20.0, 25.0, 30.0)
    assert FIB.PRIMARY_ADX == 25.0
    assert FIB.K_GRID == (2.0, 3.0)
    assert FIB.PRIMARY_K == 2.0
    assert FIB.RISK_ATR_MULT == 3.0
    assert FIB.POCKET_LO == 0.50 and FIB.POCKET_HI == 0.618
    assert FIB.SWING_K == 3
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fib_continuation_study.py::test_module_exposes_pre_registered_constants -v`
Expected: FAIL — file not found / `AttributeError: ADX_GRID`.

- [ ] **Step 3: Write minimal implementation** — create the file with the header.

```python
"""Fibonacci intraday-Asia retracement continuation event study (XAUUSD M5).

Spec: docs/superpowers/specs/2026-12-07-fib-continuation-design.md
Plan: docs/superpowers/plans/2026-12-07-fib-continuation.md

Join a trend-confirmed resumption out of the 50-61.8% golden pocket of a confirmed intraday
Asia impulse. Risk = 3 x prior-day ATR(300) (frozen, day-constant), target k*R, stop-before-target
worst case, flat at the trading-day end. Gated behind C1 mode-inversion and C2 base-rate placebo,
purged walk-forward sign consistency and Deflated Sharpe. Single owner of all scoring; returns
DataFrames so a notebook renders the exact objects this checker used.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alpharesearch import config                 # noqa: E402
from alpharesearch import data as D              # noqa: E402
from alpharesearch import market_structure as M  # noqa: E402
from asia_breakout_fade_study import (           # noqa: E402
    load_frames, fold_sign_consistency, deflated_strategy_sharpe)

# Pre-registered, never searched (spec §1). ADX is a GATE only, not a risk input.
ADX_GRID = (20.0, 25.0, 30.0)
PRIMARY_ADX = 25.0
K_GRID = (2.0, 3.0)
PRIMARY_K = 2.0
RISK_ATR_MULT = 3.0
POCKET_LO, POCKET_HI = 0.50, 0.618
POCKET_TOL_ATR = 0.10        # deep-boundary slack, in atr300_ref units (spec §3 tol)
SWING_K = 3                  # market_structure confirmation lag
BRACKET_COLS = ["brk_i", "entry_i", "side", "entry_px", "stop_px", "target_px", "exit_i",
                "exit_px", "exit_reason", "hold_bars", "ret_net", "r_multiple"]
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fib_continuation_study.py::test_module_exposes_pre_registered_constants -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/fib_continuation_study.py tests/test_fib_continuation_study.py
git commit -m "feat(fib): module scaffold and pre-registered constants"
```

---

## Task 2: Prior-day references + causal ADX

**Files:**
- Modify: `scripts/fib_continuation_study.py`
- Test: `tests/test_fib_continuation_study.py`

- [ ] **Step 1: Write the failing test** — refs non-null from day 2, constant within a day, strictly prior-day (day N never sees its own bars).

```python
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
                         "close": px, "trading_day": day, "session": "asia",
                         "bar_of_day": i, "bar_from_end": 29 - i})
    return pd.DataFrame(rows).set_index("datetime").sort_index()


def test_add_refs_are_prior_day_and_day_constant():
    bars = FIB.add_refs(_ref_frame())
    d0 = pd.Timestamp("2026-01-01"); d1 = pd.Timestamp("2026-01-02")
    # day 0 has no prior day -> NaN refs; day 1 carries a finite value
    assert np.isnan(bars.loc[bars["trading_day"] == d0, "atr300_ref"].to_numpy()).all()
    day1 = bars[bars["trading_day"] == d1]
    assert np.isfinite(day1["atr300_ref"]).all()
    # constant within the day (a single value for the whole session)
    assert day1["atr300_ref"].nunique() == 1 and day1["ema250_ref"].nunique() == 1
    assert "adx_14_h1" in bars.columns and "ema250_slope_ref" in bars.columns
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fib_continuation_study.py::test_add_refs_are_prior_day_and_day_constant -v`
Expected: FAIL — `AttributeError: add_refs`.

- [ ] **Step 3: Write minimal implementation**

```python
def add_refs(bars: pd.DataFrame, *, ema_span: int = 250, atr_n: int = 300,
             adx_n: int = 14) -> pd.DataFrame:
    """Attach strictly prior-day, day-constant references + causal hourly ADX (spec §2).

    A day may only ever see the day before it: the EMA250 / ATR(300) values are the
    *previous* trading day's last printed value, mapped back onto every bar of the day.
    This makes both non-null from the Asia open (except the first day -> NaN, correct
    warm-up) and constant across the session, so neither the trend gate nor 1R drifts
    with the bars being traded. ADX reuses the features causal-hourly pattern (shift(1)
    so an unfinished hour is never exposed)."""
    out = bars.copy()
    day = out["trading_day"]
    c = out["close"]
    ema = c.ewm(span=ema_span, adjust=False).mean()
    atr = M.atr(out, atr_n)
    dlast_ema = ema.groupby(day).last()
    dlast_atr = atr.groupby(day).last()
    out["ema250_ref"] = day.map(dlast_ema.shift(1))
    out["atr300_ref"] = day.map(dlast_atr.shift(1))
    slope = (dlast_ema - dlast_ema.shift(1)) / dlast_atr.shift(1)
    out["ema250_slope_ref"] = day.map(slope)
    h1 = D.aggregate(out, "60min")
    adx_h1 = M.adx(h1, adx_n).shift(1)
    stamp = (out.index - pd.Timedelta(hours=1)).floor("60min")
    out["adx_14_h1"] = stamp.map(adx_h1["adx"]).to_numpy()
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fib_continuation_study.py::test_add_refs_are_prior_day_and_day_constant -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/fib_continuation_study.py tests/test_fib_continuation_study.py
git commit -m "feat(fib): prior-day EMA/ATR refs + causal hourly ADX"
```

---

## Task 3: Confirmed Asia impulses

**Files:**
- Modify: `scripts/fib_continuation_study.py`
- Test: `tests/test_fib_continuation_study.py`

- [ ] **Step 1: Write the failing test** — a low→high confirmed pivot pair becomes an up-impulse with the right `R`, and a pivot still within `k` bars of its extreme is not usable.

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fib_continuation_study.py::test_asia_impulses_confirmed_pair_geometry -v`
Expected: FAIL — `AttributeError: asia_impulses`.

- [ ] **Step 3: Write minimal implementation**

```python
def asia_impulses(bars: pd.DataFrame, *, k: int = SWING_K) -> pd.DataFrame:
    """Confirmed in-Asia pivot pairs -> candidate impulse legs (spec §3 step 1).

    Uses market_structure.swings, whose marks are 1 only at a *confirmed* pivot (the
    trailing k bars stay NaN, so a pivot is never usable before k later bars prove it).
    An impulse is a consecutive opposite-kind pair inside one trading day's Asia session:
    low->high = up (direction +1), high->low = down (direction -1). end_i is the extreme
    (second) pivot bar; the retracement is searched strictly after it."""
    sw = M.swings(bars, k)
    day = bars["trading_day"].to_numpy()
    sess = bars["session"].astype(str).to_numpy()
    hi = bars["high"].to_numpy(float)
    lo = bars["low"].to_numpy(float)
    hmark = sw["swing_high_mark"].to_numpy(float)
    lmark = sw["swing_low_mark"].to_numpy(float)

    piv = []
    for i in range(len(bars)):
        if sess[i] != "asia":
            continue
        if hmark[i] == 1.0:
            piv.append((i, day[i], "H", hi[i]))
        elif lmark[i] == 1.0:
            piv.append((i, day[i], "L", lo[i]))

    rows = []
    for (i0, d0, k0, p0), (i1, d1, k1, p1) in zip(piv, piv[1:]):
        if d0 != d1 or k0 == k1:
            continue
        if k0 == "L":
            direction, lo_i, hi_i, lo_px, hi_px = 1, i0, i1, p0, p1
        else:
            direction, hi_i, lo_i, hi_px, lo_px = -1, i0, i1, p0, p1
        R = hi_px - lo_px
        if R <= 0:
            continue
        rows.append({"day": d0, "direction": direction, "start_i": i0, "end_i": i1,
                     "lo_i": lo_i, "hi_i": hi_i, "lo_px": lo_px, "hi_px": hi_px, "R": R})
    return pd.DataFrame(rows, columns=["day", "direction", "start_i", "end_i",
                                       "lo_i", "hi_i", "lo_px", "hi_px", "R"])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fib_continuation_study.py::test_asia_impulses_confirmed_pair_geometry -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/fib_continuation_study.py tests/test_fib_continuation_study.py
git commit -m "feat(fib): confirmed Asia impulse finder"
```

---

## Task 4: Golden-pocket retracement + resumption confirm (trend-gated)

**Files:**
- Modify: `scripts/fib_continuation_study.py`
- Test: `tests/test_fib_continuation_study.py`

- [ ] **Step 1: Write the failing test** — pocket geometry, invalidation on blow-through, trend gate, and causality (nothing before the extreme bar can confirm).

```python
def _event_frame_and_impulse():
    """Up-impulse low->high, then a pullback that dips into the 50-61.8% pocket and resumes.
    Bars are hand-built so the deepest retrace low lands at a known depth of R."""
    # impulse: swing low 100 at i=3, swing high 110 at i=11  => R=10, term=110
    prices = [102, 101, 100.2, 100, 101, 103, 105, 107, 108, 109, 110, 110.2,   # up to i=11
              108, 106, 104.85, 105.5, 107, 109, 111]                          # retrace to ~104.85 then resume
    n = len(prices)
    idx = pd.date_range("2026-01-01", periods=n, freq="5min")
    day = pd.Timestamp("2026-01-01")
    b = pd.DataFrame({
        "open": prices, "high": [p + 0.3 for p in prices], "low": [p - 0.3 for p in prices],
        "close": prices, "trading_day": [day] * n, "session": ["asia"] * n,
        "bar_of_day": np.arange(n), "bar_from_end": np.arange(n, 0, -1) - 1}, index=idx)
    b = FIB.add_refs(b)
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
    deepest = b["low"].iloc[12:e["confirm_i"] + 1].min()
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fib_continuation_study.py::test_find_fib_events_pocket_touch_and_confirm -v`
Expected: FAIL — `AttributeError: find_fib_events`.

- [ ] **Step 3: Write minimal implementation**

```python
def find_fib_events(bars: pd.DataFrame, impulses: pd.DataFrame, *,
                    adx_gate: float) -> pd.DataFrame:
    """Per impulse: retrace into the golden pocket, then a resumption bar, then the trend gate.

    Causal (spec §3): the pocket and its deep/shallow bounds use only the impulse's confirmed
    pivots; the confirm bar must come strictly after the deepest retrace bar; the gate is read
    as-of the confirm bar. Blow-through past the 61.8% bound (plus tol) before resuming kills the
    setup (price kept going, no reversal). One event max per impulse per side."""
    b = bars
    n = len(b)
    day = b["trading_day"].to_numpy()
    sess = b["session"].astype(str).to_numpy()
    h, l, c = b["high"].to_numpy(float), b["low"].to_numpy(float), b["close"].to_numpy(float)
    adx = b["adx_14_h1"].to_numpy(float)
    ema = b["ema250_ref"].to_numpy(float)
    slope = b["ema250_slope_ref"].to_numpy(float)
    atr = b["atr300_ref"].to_numpy(float)

    rows = []
    for r in impulses.itertuples():
        d, direction, R = r.day, int(r.direction), float(r.R)
        run_ext = int(r.end_i)          # bar holding the deepest retrace low (long) / high (short)
        touched = False
        ci = None
        for j in range(int(r.end_i) + 1, n):
            if day[j] != d or sess[j] != "asia":
                break
            if direction > 0:
                shallow = r.hi_px - POCKET_LO * R
                deep = r.hi_px - POCKET_HI * R - POCKET_TOL_ATR * atr[j]
                if l[j] < l[run_ext]:
                    run_ext = j
                if not touched and l[j] <= shallow:
                    touched = True
                if touched:
                    if l[j] < deep:                     # breached the pocket -> no reversal
                        ci = None
                        break
                    if j > run_ext and c[j] > h[run_ext]:   # resumption beyond the retrace bar
                        ci = j
                        break
            else:
                shallow = r.lo_px + POCKET_LO * R
                deep = r.lo_px + POCKET_HI * R + POCKET_TOL_ATR * atr[j]
                if h[j] > h[run_ext]:
                    run_ext = j
                if not touched and h[j] >= shallow:
                    touched = True
                if touched:
                    if h[j] > deep:
                        ci = None
                        break
                    if j > run_ext and c[j] < l[run_ext]:
                        ci = j
                        break
        if ci is None or not np.isfinite(atr[ci]):
            continue
        if direction > 0:
            ok = adx[ci] >= adx_gate and c[ci] > ema[ci] and slope[ci] > 0
        else:
            ok = adx[ci] >= adx_gate and c[ci] < ema[ci] and slope[ci] < 0
        if not ok:
            continue
        rows.append({"day": d, "impulse_dir": direction, "confirm_i": ci, "side": float(direction),
                     "R": R, "start_i": int(r.start_i), "end_i": int(r.end_i)})
    return pd.DataFrame(rows, columns=["day", "impulse_dir", "confirm_i", "side", "R",
                                       "start_i", "end_i"])
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fib_continuation_study.py -k find_fib_events -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/fib_continuation_study.py tests/test_fib_continuation_study.py
git commit -m "feat(fib): golden-pocket retrace + trend-gated resumption confirm"
```

---

## Task 5: Universal bracket walker (prior-day 1R)

**Files:**
- Modify: `scripts/fib_continuation_study.py`
- Test: `tests/test_fib_continuation_study.py`

- [ ] **Step 1: Write the failing test** — geometry, stop-before-target, `open[t+1]`, day-end flat, non-overlap, inversion.

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fib_continuation_study.py -k walk -v`
Expected: FAIL — `AttributeError: walk_fib_trades` / `_day_end_index`.

- [ ] **Step 3: Write minimal implementation**

```python
def _day_end_index(bars: pd.DataFrame) -> np.ndarray:
    """Positional index of the last bar of each bar's own trading day (forced-flat anchor)."""
    day = bars["trading_day"].to_numpy()
    last: dict = {}
    for i, d in enumerate(day):
        last[d] = i
    return np.array([last[d] for d in day], dtype=np.int64)


def walk_fib_trades(bars: pd.DataFrame, events: pd.DataFrame, *, k: float,
                    cost_mult: float = 1.0, invert: bool = False) -> pd.DataFrame:
    """Resolve each event to one round trip under the universal bracket, risk = 3*atr300_ref.

    Differs from the continuation/ICT walkers only in that the risk unit is the PRIOR-DAY,
    DAY-CONSTANT ATR(300) (spec §7(c)); geometry, stop-before-target worst case, entry
    open[t+1], day-end flat and the no-overlap busy walker are identical, so EV/R stay
    internally comparable across ADX arms and controls."""
    b = bars
    n = len(b)
    o, h, l, c = (b[col].to_numpy(float) for col in ("open", "high", "low", "close"))
    day = b["trading_day"].to_numpy()
    bfe = b["bar_from_end"].to_numpy()
    atr = b["atr300_ref"].to_numpy(float)
    cps = config.COST_PER_SIDE * cost_mult
    dend = _day_end_index(b)

    trades = []
    busy = -1
    for r in events.itertuples():
        di = int(r.confirm_i)
        side = float(r.side) * (-1.0 if invert else 1.0)
        ei = di + 1
        if ei <= busy or ei >= n or day[ei] != day[di]:
            continue
        if bfe[ei] < config.FLAT_BUFFER_BARS or not np.isfinite(atr[ei]):
            continue
        fill = o[ei]
        risk = RISK_ATR_MULT * atr[ei]
        if not np.isfinite(fill) or risk <= 0:
            continue
        stop = fill - side * risk
        target = fill + side * k * risk
        hi = int(dend[ei])
        exit_i = exit_px = reason = None
        for j in range(ei, hi + 1):
            if side > 0:
                if l[j] <= stop:
                    exit_i, exit_px, reason = j, min(stop, o[j]), "stop"
                elif h[j] >= target:
                    exit_i, exit_px, reason = j, target, "target"
            else:
                if h[j] >= stop:
                    exit_i, exit_px, reason = j, max(stop, o[j]), "stop"
                elif l[j] <= target:
                    exit_i, exit_px, reason = j, target, "target"
            if exit_i is not None:
                break
        if exit_i is None:
            exit_i, exit_px, reason = hi, c[hi], "flat_close"
        gross = side * float(np.log(exit_px / fill))
        cost = cps / fill + cps / exit_px
        r_mult = (side * (exit_px - fill) - 2 * cps) / risk
        trades.append({"brk_i": di, "entry_i": ei, "side": side, "entry_px": fill,
                       "stop_px": stop, "target_px": target, "exit_i": exit_i,
                       "exit_px": float(exit_px), "exit_reason": reason,
                       "hold_bars": exit_i - ei, "ret_net": gross - cost, "r_multiple": r_mult})
        busy = exit_i
    return pd.DataFrame(trades, columns=BRACKET_COLS)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fib_continuation_study.py -k walk -v`
Expected: PASS (6 tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/fib_continuation_study.py tests/test_fib_continuation_study.py
git commit -m "feat(fib): universal bracket walker with prior-day risk unit"
```

---

## Task 6: Summarize, placebo (C2), stage-1

**Files:**
- Modify: `scripts/fib_continuation_study.py`
- Test: `tests/test_fib_continuation_study.py`

- [ ] **Step 1: Write the failing test** — summarize columns; placebo is deterministic and never reuses an event confirm bar.

```python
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
    ev = _entries([(5, 1.0), (12, 1.0)]).rename(columns={"confirm_i": "confirm_i"})
    p1 = FIB.placebo_events(b, ev, adx_gate=25.0, seed=7)
    p2 = FIB.placebo_events(b, ev, adx_gate=25.0, seed=7)
    assert list(p1["confirm_i"]) == list(p2["confirm_i"]), "placebo must be deterministic"
    assert set(p1["confirm_i"]).isdisjoint({5, 12}), "placebo reused an event bar"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fib_continuation_study.py -k "summarize or placebo" -v`
Expected: FAIL — `AttributeError`.

- [ ] **Step 3: Write minimal implementation**

```python
def summarize(trades: pd.DataFrame, *, tag: str) -> dict:
    """Headline row for one scored variant. Empty -> n_trades=0, NaNs elsewhere. flat_share is
    the §7(a) diagnostic: how much of the book closed on the day-end cap, not the bracket."""
    n = int(len(trades))
    if n == 0:
        return {"tag": tag, "n_trades": 0, "ev_net_bps": np.nan, "hit_rate": np.nan,
                "avg_r_multiple": np.nan, "median_hold_bars": np.nan, "flat_share": np.nan}
    tgt = trades["exit_reason"] == "target"
    flat = trades["exit_reason"] == "flat_close"
    return {"tag": tag, "n_trades": n,
            "ev_net_bps": round(float(trades["ret_net"].mean()) * 1e4, 2),
            "hit_rate": round(float(tgt.mean()), 3),
            "avg_r_multiple": round(float(trades["r_multiple"].mean()), 3),
            "median_hold_bars": float(trades["hold_bars"].median()),
            "flat_share": round(float(flat.mean()), 3)}


def placebo_events(bars: pd.DataFrame, events: pd.DataFrame, *, adx_gate: float,
                   seed: int = 0, cap: int | None = None) -> pd.DataFrame:
    """C2 base-rate: trend-gated Asia bars that are NOT event confirms, matched in count.

    Deterministic (fixed seed -> same bars every run). Deliberately NOT a permutation of the
    events — a fresh sample of qualifying non-event bars, so the placebo tests the same-session
    base rate rather than the events relabelled (the repo's known placebo pitfall)."""
    b = bars
    n = len(b)
    sess = b["session"].astype(str).to_numpy()
    bfe = b["bar_from_end"].to_numpy()
    c = b["close"].to_numpy(float)
    adx = b["adx_14_h1"].to_numpy(float)
    ema = b["ema250_ref"].to_numpy(float)
    slope = b["ema250_slope_ref"].to_numpy(float)
    atr = b["atr300_ref"].to_numpy(float)
    used = set(int(x) for x in events["confirm_i"]) if len(events) else set()
    cand = []
    for i in range(n):
        if sess[i] != "asia" or bfe[i] < config.FLAT_BUFFER_BARS or not np.isfinite(atr[i]):
            continue
        if not np.isfinite(adx[i]) or adx[i] < adx_gate or i in used:
            continue
        if c[i] > ema[i] and slope[i] > 0:
            cand.append((i, 1.0))
        elif c[i] < ema[i] and slope[i] < 0:
            cand.append((i, -1.0))
    m = cap if cap is not None else int(len(events))
    if m == 0 or not cand:
        return pd.DataFrame([], columns=["confirm_i", "side"])
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(cand), size=min(m, len(cand)), replace=False)
    rows = [{"confirm_i": cand[t][0], "side": cand[t][1]} for t in sorted(pick)]
    return pd.DataFrame(rows, columns=["confirm_i", "side"])


def stage1_counts(impulses: pd.DataFrame, events_by_adx: dict) -> pd.DataFrame:
    """Testability gate (spec §5): per ADX arm, impulse count and surviving setup count, and a
    flag for whether the primary arm clears the >=20-trade Deflated-Sharpe floor."""
    rows = []
    for adx in ADX_GRID:
        ev = events_by_adx[adx]
        rows.append({"adx_gate": adx, "n_impulses": int(len(impulses)),
                     "n_events": int(len(ev)),
                     "testable": bool(len(ev) >= 20)})
    return pd.DataFrame(rows)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fib_continuation_study.py -k "summarize or placebo" -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/fib_continuation_study.py tests/test_fib_continuation_study.py
git commit -m "feat(fib): summarize + deterministic C2 placebo + stage-1 frequency gate"
```

---

## Task 7: `run()` battery + derived verdict

**Files:**
- Modify: `scripts/fib_continuation_study.py`
- Test: `tests/test_fib_continuation_study.py`

- [ ] **Step 1: Write the failing test** — run returns the battery shapes and increments `config.TRIALS` per scored cell.

```python
def test_run_returns_verdict_and_counts_trials(tmp_path, monkeypatch):
    bars = _event_frame_and_impulse()[0]         # one clean confirmed Asia setup with gates on
    # widen so stage-1 has at least something; we only assert shapes + trial accounting here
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_fib_continuation_study.py::test_run_returns_verdict_and_counts_trials -v`
Expected: FAIL — `AttributeError: run`.

- [ ] **Step 3: Write minimal implementation**

```python
def _scored_events(bars, impulses, adx):
    return find_fib_events(bars, impulses, adx_gate=adx)


def run(bars: pd.DataFrame | None = None, *, cost_mult: float = 1.0,
        seed: int = 0) -> dict:
    """The §5/§6 battery as a verdict dict. Primary cell = (adx=25, k=2, both). Nothing is
    tuned out-of-sample; the 20/30 ADX arms are logged sensitivity, not alternate shots at a
    pass; a clean null or an insufficient-event sample is a valid, derived outcome."""
    if bars is None:
        bars = load_frames()
    if "atr300_ref" not in bars.columns or "adx_14_h1" not in bars.columns:
        bars = add_refs(bars)

    impulses = asia_impulses(bars, k=SWING_K)
    events_by_adx = {adx: _scored_events(bars, impulses, adx) for adx in ADX_GRID}
    stage1 = stage1_counts(impulses, events_by_adx)

    grid = []
    for adx in ADX_GRID:
        ev = events_by_adx[adx]
        for k in K_GRID:
            tr = walk_fib_trades(bars, ev, k=k, cost_mult=cost_mult)
            config.TRIALS += 1
            grid.append(summarize(tr, tag=f"adx{adx:g}/k{k:g}"))
    grid = pd.DataFrame(grid)

    pev = events_by_adx[PRIMARY_ADX]
    ptr = walk_fib_trades(bars, pev, k=PRIMARY_K, cost_mult=cost_mult)      # primary book
    inv = summarize(walk_fib_trades(bars, pev, k=PRIMARY_K, cost_mult=cost_mult,
                                    invert=True), tag="inversion")
    config.TRIALS += 1
    plc = summarize(walk_fib_trades(bars, placebo_events(bars, pev, adx_gate=PRIMARY_ADX,
                                   seed=seed), k=PRIMARY_K, cost_mult=cost_mult), tag="placebo")
    config.TRIALS += 1
    stress = summarize(walk_fib_trades(bars, pev, k=PRIMARY_K,
                                       cost_mult=cost_mult * config.COST_STRESS_MULT),
                       tag="stress2x")
    controls = pd.DataFrame([{"cut": "primary", **summarize(ptr, tag="primary")},
                             {"cut": "inversion", **inv}, {"cut": "placebo", **plc}])

    wfrac, wfolds = fold_sign_consistency(bars, ptr)
    dsr = deflated_strategy_sharpe(ptr)
    testable = bool(len(ptr) >= 20)

    def _gt(a, bb):
        return (a == a) and (bb == bb) and (a > bb)

    ev1 = float(grid.loc[grid["tag"] == f"adx{PRIMARY_ADX:g}/k{PRIMARY_K:g}",
                         "ev_net_bps"].iloc[0])
    passed = bool(
        testable
        and int(len(ptr)) > 0 and ev1 == ev1 and ev1 > 0
        and (stress["ev_net_bps"] == stress["ev_net_bps"] and stress["ev_net_bps"] > 0)
        and _gt(ev1, inv["ev_net_bps"]) and _gt(ev1, plc["ev_net_bps"])
        and (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY)
        and (dsr["dsr"] == dsr["dsr"] and dsr["dsr"] > 0.5))
    verdict = {"supported": passed, "testable": testable, "n_events_primary": int(len(pev)),
               "fold_sign_consistency": wfrac, "n_folds": wfolds, "dsr": dsr,
               "ev_stressed_bps": stress["ev_net_bps"], "n_trials": config.TRIALS,
               "mode_inversion_bps": inv["ev_net_bps"], "placebo_bps": plc["ev_net_bps"]}
    return {"grid": grid, "controls": controls, "stage1": stage1, "trades": ptr, "verdict": verdict}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/test_fib_continuation_study.py::test_run_returns_verdict_and_counts_trials tests/test_fib_continuation_study.py::test_run_not_supported_on_thin_sample -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/fib_continuation_study.py tests/test_fib_continuation_study.py
git commit -m "feat(fib): run() battery with ADX grid, controls, testability gate, verdict"
```

---

## Task 8: Report, main(), full-suite green, no-lookahead test

**Files:**
- Modify: `scripts/fib_continuation_study.py`
- Test: `tests/test_fib_continuation_study.py`

- [ ] **Step 1: Write the failing tests** — a no-lookahead test on the event finder (per spec §6.7), and that `main` prints the tables.

```python
def test_events_have_no_lookahead_under_future_mutation():
    b, imp = _event_frame_and_impulse()
    e = FIB.find_fib_events(b, imp, adx_gate=25.0)
    assert len(e) == 1
    ci = int(e.iloc[0]["confirm_i"])
    b2 = b.copy()
    b2.iloc[ci + 1:] = b2.iloc[ci + 1:]                 # index unchanged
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_fib_continuation_study.py -k "no_lookahead or report" -v`
Expected: FAIL — `AttributeError: _report`.

- [ ] **Step 3: Write minimal implementation**

```python
def _report(out: dict) -> None:
    pd.set_option("display.width", 120)
    print("=" * 96)
    print("FIBONACCI INTRADAY-ASIA RETRACEMENT CONTINUATION  (3xATR(300) bracket, net of MGC cost)")
    print("=" * 96)
    print("stage-1 frequency / testability:")
    print(out["stage1"].to_string(index=False))
    print("\nvariant grid (adx x k):")
    print(out["grid"].to_string(index=False))
    print("\nmatched controls (primary geometry adx=25/k=2):")
    print(out["controls"].to_string(index=False))
    v = out["verdict"]
    print(f"\nVERDICT: supported = {v['supported']}  (testable = {v['testable']}, "
          f"primary events = {v['n_events_primary']})")
    print(f"  fold EV sign-consistency {v['fold_sign_consistency']} over {v['n_folds']} folds "
          f"(need >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
    print(f"  deflated Sharpe {v['dsr']} at {v['n_trials']} trials")
    print(f"  cost-stressed ({config.COST_STRESS_MULT}x) primary EV = {v['ev_stressed_bps']} bps")
    print(f"  C1 inversion = {v['mode_inversion_bps']} bps | C2 placebo = {v['placebo_bps']} bps")


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cost-mult", type=float, default=1.0)
    a = ap.parse_args()
    _report(run(cost_mult=a.cost_mult))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the full test suite**

Run: `python -m pytest tests/test_fib_continuation_study.py -v`
Expected: PASS (all tasks' tests green).

- [ ] **Step 5: Smoke-run against the cache**

Run: `python scripts/fib_continuation_study.py`
Expected: prints the stage-1, grid, and control tables and a `VERDICT: supported = ...` line (a `False` on this 491-day sample is the expected, publishable outcome per §7). Record `stage1.n_events` — if `< 20` the null is "insufficient events", reported as such.

- [ ] **Step 6: Commit**

```bash
git add scripts/fib_continuation_study.py tests/test_fib_continuation_study.py
git commit -m "feat(fib): report/main + no-lookahead event test; full suite green"
```

---

## Self-Review (completed inline)

- **Spec coverage:** §1/§2 refs → Task 2; §3 impulse+event → Tasks 3–4; §4 bracket → Task 5; §5 stage-1 + grid + controls → Tasks 6–7; §6 controls incl. no-lookahead + honest TRIALS → Tasks 6–8; §7(a) `flat_share` → Task 6; §7(b) testability gate → Task 7 `testable`; §7(c) prior-day risk → Task 5; §11 ADX grid → Tasks 1/7. Notebook (§8) explicitly deferred.
- **Placeholders:** none — every step has runnable code + exact command + expected result.
- **Type consistency:** `add_refs` columns (`ema250_ref`, `atr300_ref`, `ema250_slope_ref`, `adx_14_h1`) match Tasks 4–6 consumers; `asia_impulses` → `find_fib_events` fields (`end_i`, `direction`, `hi_px`, `lo_px`, `R`, `start_i`) consistent; walker consumes `confirm_i`/`side` produced by both events and placebo; `BRACKET_COLS` used in Task 5 return and read by Task 6 `summarize`.

## Notes for the implementer

- Reuse the imported `fold_sign_consistency` / `deflated_strategy_sharpe` verbatim; both read `config.TRIALS`, so keep the per-cell `+= 1` exactly where placed or the DSR deflation is dishonest.
- Synthetic fixtures must carry `trading_day`, `session="asia"`, `bar_of_day`, `bar_from_end` and finite `atr300_ref` — the walkers and event finder guard on all of them (the repo's known "vacuous test frame" pitfall).
- If real-data `find_fib_events` returns zero events across all ADX arms, that is a valid §7(b) result, not a bug — do not loosen `POCKET_*`, `ADX_GRID`, or `SWING_K` to force trades.
