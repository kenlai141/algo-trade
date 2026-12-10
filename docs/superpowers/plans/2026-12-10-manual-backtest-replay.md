# Manual Backtest Replay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a local Bokeh app that replays XAUUSD M5 history one bar at a time so a user can make discretionary Flat/Long/Short decisions, stop at any moment, and read the resulting win rate and supporting stats.

**Architecture:** Standalone Bokeh server app (`scripts/manual_backtest_app.py`) driving a candlestick chart, with all trading rules in a Bokeh-free module (`alpharesearch/manual_backtest.py`) that is fully unit-tested. Closed trades persist to `manual_backtest/trades.csv` (source of truth, rewritten atomically like the level annotator's CSV); resumable cursor/open-position state lives in `manual_backtest/session.json`. Fills use the current revealed bar's close, so no decision sees a future bar.

**Tech Stack:** Python 3.13, pandas 3.x, numpy 2.x, Bokeh 3.10 (server), pytest. Reuses `alpharesearch.data` (bars, aggregate), `alpharesearch.config` (cost), `alpharesearch.evaluation.max_drawdown`, and `alpharesearch/order_backtest.py`'s trade/statistics conventions.

**Design spec:** `docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md`

**Branch hygiene:** Create a fresh branch for implementation — `git switch -c feat/manual-backtest` from the current `feat/level-annotator` tip (the annotator already provides the pattern being reused). Commit docs and code there.

---

## File Structure

- `alpharesearch/config.py` — **modify**: add `MANUAL_*` paths/constants (Task 1).
- `alpharesearch/charting.py` — **create**: `candle_data()` + `UP`/`DOWN`, shared by both apps (Task 2).
- `scripts/level_annotator_app.py` — **modify**: import `candle_data`/`UP`/`DOWN` from `charting` instead of defining them (Task 2).
- `alpharesearch/manual_backtest.py` — **create**: pure logic. `resolve_timeframe`/`resolve_start` (Task 3), `_make_trade`/`summarize` (Task 4), `ReplaySession` state machine (Tasks 5-7), trades CSV store (Task 8), session.json resume (Task 9).
- `scripts/manual_backtest_app.py` — **create**: Bokeh chart + controls + wiring (Tasks 10-11).
- `tests/test_manual_backtest.py` — **create**: pure-module TDD suite (Tasks 3-9).
- `tests/test_manual_backtest_app.py` — **create**: app smoke tests (Task 12).
- `manual_backtest/trades.csv` — **create**: header-only, tracked (Task 1).
- `.gitignore` — **modify**: ignore `manual_backtest/session.json` (Task 1).
- `README.md` — **modify**: usage section (Task 13).

Run all tests from the repo root. Windows venv layout: `.venv\Scripts\python.exe`, `.venv\Scripts\bokeh.exe`.

---

## Task 1: Config constants, gitignore, tracked trades file

**Files:**
- Modify: `alpharesearch/config.py` (append after the annotator block, ~line 123)
- Modify: `.gitignore`
- Create: `manual_backtest/trades.csv`

- [ ] **Step 1: Add the constants to `alpharesearch/config.py`**

Append at the end of the file:

```python
# ---------------------------------------------------------- manual backtest replay
# See docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md
MANUAL_DIR = str(ROOT / "manual_backtest")
MANUAL_TRADES_PATH = str(ROOT / "manual_backtest" / "trades.csv")     # tracked
MANUAL_SESSION_PATH = str(ROOT / "manual_backtest" / "session.json")  # git-ignored
MANUAL_COST_DEFAULT = COST_PER_SIDE   # $0.19 / oz / side (COMEX MGC), editable per session
MANUAL_LOOKBACK_BARS = 160            # initial revealed window width (bars)
# tf label -> pandas resample rule passed to data.aggregate(); None keeps the raw M5 frame.
MANUAL_TIMEFRAMES = {"5m": None, "15m": "15min", "1h": "1h", "1d": "1D"}
# Reasons a manual trade can close.
MANUAL_EXIT_REASONS = ("manual", "flip", "session_end", "end_of_data")
```

- [ ] **Step 2: Ignore the resumable session state in `.gitignore`**

Add a line to `.gitignore` (alongside the existing `annotations/week_queue.json` entry):

```
manual_backtest/session.json
```

- [ ] **Step 3: Create the tracked, header-only trades CSV**

Create `manual_backtest/trades.csv` containing exactly:

```
session_id,cost_per_side,entry_ts,exit_ts,side,entry_px,exit_px,bars_held,exit_reason,ret_gross,cost,ret_net,pnl_price,pnl_usd_1lot
```

- [ ] **Step 4: Verify config imports cleanly**

Run: `.venv\Scripts\python.exe -c "from alpharesearch import config; print(config.MANUAL_COST_DEFAULT, config.MANUAL_TIMEFRAMES)"`
Expected: `0.19 {'5m': None, '15m': '15min', '1h': '1h', '1d': '1D'}`

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/config.py .gitignore manual_backtest/trades.csv
git commit -m "feat(manual-backtest): config constants, tracked trades file, ignore session state"
```

---

## Task 2: Extract the shared candle renderer into `alpharesearch/charting.py`

Both the annotator and the replay app draw the same OHLC→glyph dictionary. Per the repo's
"reference shared code, don't copy it" rule, move it to a pure module. This is a behaviour-
preserving move; the annotator's existing tests must stay green.

**Files:**
- Create: `alpharesearch/charting.py`
- Modify: `scripts/level_annotator_app.py` (delete the local `candle_data`/`UP`/`DOWN`, import them)

- [ ] **Step 1: Write the failing test**

Create `tests/test_charting.py`:

```python
import numpy as np
import pandas as pd

from alpharesearch.charting import candle_data, UP, DOWN


def _bars():
    idx = pd.date_range("2025-03-03 06:00", periods=2, freq="5min")
    return pd.DataFrame({"open": [100.0, 102.0], "high": [101.0, 103.0],
                         "low": [99.0, 101.0], "close": [100.5, 101.5],
                         "volume": [0.0, 0.0]}, index=idx)


def test_candle_data_shapes_and_direction():
    d = candle_data(_bars())
    assert (d["top"][0], d["bottom"][0]) == (100.5, 100.0)   # up bar
    assert (d["top"][1], d["bottom"][1]) == (102.0, 101.5)   # down bar
    assert list(d["color"]) == [UP, DOWN]
    # right edge is one bar width (5 min) past the timestamp
    assert d["right"][0] - d["left"][0] == np.timedelta64(5 * 60 * 10**6, "ns")
    assert d["stamp"][0].startswith("2025-03-03 06:00")


def test_candle_data_empty():
    empty = _bars().iloc[:0]
    d = candle_data(empty)
    assert len(d["open"]) == 0
```

- [ ] **Step 2: Run it to confirm it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_charting.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'alpharesearch.charting'`

- [ ] **Step 3: Create `alpharesearch/charting.py`**

```python
"""Shared Bokeh candle helpers. Pure: turns an OHLC frame into glyph columns.

Extracted from scripts/level_annotator_app.py so the level annotator and the manual
backtest app render candles identically (docs/superpowers/specs/
2026-12-10-manual-backtest-replay-design.md). No Bokeh import here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

UP, DOWN = "#26a69a", "#ef5350"


def candle_data(week: pd.DataFrame) -> dict:
    """OHLC in the column layout the body (quad) and wick (segment) glyphs expect."""
    t = week.index.to_numpy()
    op, hi, lo, cl = (week[c].to_numpy() for c in ("open", "high", "low", "close"))
    return {"left": t, "right": t + np.timedelta64(5 * 60 * 10**6, "ns"),
            "top": np.maximum(op, cl), "bottom": np.minimum(op, cl),
            "hi": hi, "lo": lo,
            "color": np.where(cl >= op, UP, DOWN),
            "stamp": [ts.strftime("%Y-%m-%d %H:%M") for ts in week.index],
            "open": op, "high": hi, "low": lo, "close": cl}
```

- [ ] **Step 4: Run it to confirm it passes**

Run: `.venv\Scripts\python.exe -m pytest tests/test_charting.py -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Point the annotator at the shared helper**

In `scripts/level_annotator_app.py`:

1. Replace the `from alpharesearch.data import load_bars` line region to also import the helper — add:
   ```python
   from alpharesearch.charting import candle_data, UP, DOWN
   ```
2. Delete the local constants `UP, DOWN = "#26a69a", "#ef5350"` (keep `LINE_COLOR`, `NAN`, `POOL_MIN`, `X_PAD`, `Y_PAD`).
3. Delete the local `def candle_data(...)` function body entirely (its two callers, `build_app` and `_load_week`, now resolve the import).

- [ ] **Step 6: Run the annotator's existing tests to prove no behaviour changed**

Run: `.venv\Scripts\python.exe -m pytest tests/test_level_annotator_app.py -v`
Expected: PASS (all existing annotator tests, unchanged)

- [ ] **Step 7: Commit**

```bash
git add alpharesearch/charting.py scripts/level_annotator_app.py tests/test_charting.py
git commit -m "refactor(charting): extract candle_data shared by annotator and replay app"
```

---

## Task 3: Pure module scaffold — timeframe + start resolution

**Files:**
- Create: `alpharesearch/manual_backtest.py`
- Create: `tests/test_manual_backtest.py`

- [ ] **Step 1: Write the failing tests**

Create `tests/test_manual_backtest.py`:

```python
import numpy as np
import pandas as pd
import pytest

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
```

- [ ] **Step 2: Run to confirm they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py -v`
Expected: FAIL — `ModuleNotFoundError` / attribute errors.

- [ ] **Step 3: Write the module header + these two functions**

Create `alpharesearch/manual_backtest.py`:

```python
"""Manual bar-replay backtest: a discretionary decision state machine + trade stats.

Pure logic for scripts/manual_backtest_app.py. No Bokeh import, so every rule below is
unit-testable without a server. Spec:
docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md

The one invariant: a session may read bars 0..cursor and nothing beyond, and every fill
is close[cursor]. That is what makes a manual replay honest.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import aggregate
from .evaluation import max_drawdown


class MalformedTradesError(ValueError):
    """The trades CSV cannot be trusted; callers must not overwrite it."""


def resolve_timeframe(bars: pd.DataFrame, tf: str) -> pd.DataFrame:
    rule = config.MANUAL_TIMEFRAMES[tf]
    return bars if rule is None else aggregate(bars, rule)


def resolve_start(bars: pd.DataFrame, start) -> int:
    """Positional index of the first bar at/after `start` (naive HKT wall clock)."""
    ts = pd.to_datetime(start)                       # raises ValueError on junk input
    if len(bars) == 0:
        raise ValueError("no bars to start from")
    if ts < bars.index[0] or ts > bars.index[-1]:
        raise ValueError(f"{ts} is outside the data range "
                         f"[{bars.index[0]}, {bars.index[-1]}]")
    i = int(bars.index.searchsorted(ts, side="left"))
    return min(i, len(bars) - 1)
```

- [ ] **Step 4: Run to confirm they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py -v`
Expected: PASS (6 tests)

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/manual_backtest.py tests/test_manual_backtest.py
git commit -m "feat(manual-backtest): timeframe resample + start-bar resolution"
```

---

## Task 4: Trade record + win-rate statistics

The per-trade fields and the log-return/cost math match `order_backtest.record` exactly, so
a manual round trip reads the same as an automated one.

**Files:**
- Modify: `alpharesearch/manual_backtest.py` (append `_make_trade`, `summarize`)
- Modify: `tests/test_manual_backtest.py` (append `TestTrade`, `TestSummarize`)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_manual_backtest.py`:

```python
TRADE_KEYS = set(mb.TRADE_COLUMNS)


class TestMakeTrade:
    def _bars(self):
        idx = pd.date_range("2025-03-03", periods=4, freq="5min")
        return pd.DataFrame({"open": [1.0]*4, "high": [1.0]*4, "low": [1.0]*4,
                             "close": [100.0, 101.0, 99.0, 102.0],
                             "volume": [0.0]*4}, index=idx)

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

    def test_max_drawdown_on_trade_equity(self):
        s = mb.summarize([self._t(0.05), self._t(-0.02), self._t(-0.02), self._t(0.01)])
        # cum: .05 .03 .01 .02 ; peak .05 ; trough .01 ; dd = expm1(-0.04)
        assert s["max_drawdown"] == pytest.approx(float(np.expm1(-0.04)), rel=1e-6)
```

- [ ] **Step 2: Run to confirm they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py::TestMakeTrade tests/test_manual_backtest.py::TestSummarize -v`
Expected: FAIL — `AttributeError: module ... has no attribute 'TRADE_COLUMNS'`.

- [ ] **Step 3: Implement `_make_trade` + `summarize`**

Append to `alpharesearch/manual_backtest.py`:

```python
TRADE_COLUMNS = ["session_id", "cost_per_side", "entry_ts", "exit_ts", "side",
                 "entry_px", "exit_px", "bars_held", "exit_reason",
                 "ret_gross", "cost", "ret_net", "pnl_price", "pnl_usd_1lot"]


def _make_trade(session_id, cost_per_side, side, entry_i, exit_i, bars, reason):
    """One closed round trip. Mirrors order_backtest.record's return/cost definitions."""
    entry_px = float(bars["close"].iloc[entry_i])
    exit_px = float(bars["close"].iloc[exit_i])
    ret_gross = side * float(np.log(exit_px / entry_px))
    cost = cost_per_side / entry_px + cost_per_side / exit_px
    pnl_price = side * (exit_px - entry_px)
    pnl_usd = pnl_price * config.CONTRACT_OZ - 2 * cost_per_side * config.CONTRACT_OZ
    return {"session_id": session_id, "cost_per_side": cost_per_side,
            "entry_ts": bars.index[entry_i], "exit_ts": bars.index[exit_i],
            "side": int(side), "entry_px": entry_px, "exit_px": exit_px,
            "bars_held": int(exit_i - entry_i), "exit_reason": reason,
            "ret_gross": ret_gross, "cost": cost, "ret_net": ret_gross - cost,
            "pnl_price": pnl_price, "pnl_usd_1lot": pnl_usd}


def summarize(trades) -> dict:
    """Session statistics over CLOSED trades, in the same log-return space as the studies."""
    t = pd.DataFrame(list(trades))
    if t.empty:
        return {"n_trades": 0, "win_rate": float("nan"), "net_bps": 0.0,
                "avg_trade_net_bps": float("nan"), "avg_win_bps": float("nan"),
                "avg_loss_bps": float("nan"), "profit_factor": float("nan"),
                "max_drawdown": 0.0, "total_usd_1lot": 0.0}
    net = t["ret_net"].to_numpy(float)
    wins, losses = net[net > 0], net[net <= 0]
    dd, _, _ = max_drawdown(pd.Series(np.cumsum(net))) if len(net) >= 2 else (0.0, None, None)
    bps = lambda a: float(np.mean(a) * 1e4) if a.size else float("nan")
    if losses.size == 0:
        pf = float("nan")
    else:
        pf = float(wins.sum()) / abs(float(losses.sum()))
    return {"n_trades": int(len(net)), "win_rate": float((net > 0).mean()),
            "net_bps": float(net.sum() * 1e4), "avg_trade_net_bps": bps(net),
            "avg_win_bps": bps(wins), "avg_loss_bps": bps(losses),
            "profit_factor": pf, "max_drawdown": float(dd),
            "total_usd_1lot": float(t["pnl_usd_1lot"].sum())}
```

- [ ] **Step 4: Run to confirm they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py -v`
Expected: PASS (all tests to date)

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/manual_backtest.py tests/test_manual_backtest.py
git commit -m "feat(manual-backtest): trade record + win-rate/statistics"
```

---

## Task 5: `ReplaySession` — reveal, position state machine, fills

This is the heart: a cursor over revealed bars and a Flat/Long/Short machine that fills at
`close[cursor]`. The no-lookahead invariant is asserted here.

**Files:**
- Modify: `alpharesearch/manual_backtest.py` (add `ReplaySession`)
- Modify: `tests/test_manual_backtest.py` (add `TestSession`)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_manual_backtest.py`:

```python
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
```

- [ ] **Step 2: Run to confirm they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py::TestSession -v`
Expected: FAIL — `AttributeError: ... no attribute 'ReplaySession'`.

- [ ] **Step 3: Implement the class**

Append to `alpharesearch/manual_backtest.py`:

```python
_SIDE_OF = {"flat": 0, "long": 1, "short": -1}


class ReplaySession:
    """One discretionary replay over a bar frame. All fills are close[cursor]."""

    def __init__(self, bars, start, *, cost_per_side=None, session_id=None, tf="5m"):
        self.bars = resolve_timeframe(bars, tf)
        if len(self.bars) == 0:
            raise ValueError("empty bar frame")
        self.tf = tf
        self.cost_per_side = (float(config.MANUAL_COST_DEFAULT)
                              if cost_per_side is None else float(cost_per_side))
        self.session_id = session_id or pd.Timestamp.now().strftime("ms%Y%m%d%H%M%S%f")
        self.cursor = resolve_start(self.bars, start)
        self.start_i = self.cursor
        self.start_ts = self.bars.index[self.cursor]
        self.position = "flat"
        self.open = None            # {side, entry_i, entry_px, entry_ts}
        self.trades = []            # closed round trips this session (list[dict])
        self._undo = []             # snapshots, newest last
        self.ended = False

    # ------------------------------------------------------------- reveal
    def step(self, n: int = 1) -> bool:
        if self.ended:
            return False
        self.cursor = min(self.cursor + n, len(self.bars) - 1)
        return self.cursor < len(self.bars) - 1

    @property
    def visible(self) -> pd.DataFrame:
        return self.bars.iloc[self.start_i:self.cursor + 1]

    @property
    def close(self) -> float:
        return float(self.bars["close"].iloc[self.cursor])

    # ------------------------------------------------------------- act
    def decide(self, action: str) -> bool:
        if self.ended or action not in _SIDE_OF:
            return False
        side = _SIDE_OF[action]
        if side == _SIDE_OF[self.position]:
            return False                               # no-op: same state
        self._undo.append(self._snapshot())
        if self.open is not None:                      # close whatever is open first
            reason = "flip" if side != 0 else "manual"
            self.trades.append(_make_trade(self.session_id, self.cost_per_side,
                                 self.open["side"], self.open["entry_i"], self.cursor,
                                 self.bars, reason))
            self.open = None
            self.position = "flat"
        if side != 0:                                  # then open the requested side
            self.open = {"side": side, "entry_i": self.cursor, "entry_px": self.close,
                         "entry_ts": self.bars.index[self.cursor]}
            self.position = "long" if side > 0 else "short"
        return True

    def floating(self) -> float:
        if self.open is None:
            return 0.0
        return self.open["side"] * float(np.log(self.close / self.open["entry_px"]))

    def stats(self) -> dict:
        return summarize(self.trades)

    # --------------------------------------------------------- undo (Task 6)
    def _snapshot(self) -> dict:
        return {"position": self.position,
                "open": dict(self.open) if self.open else None,
                "n_trades": len(self.trades)}

    def _restore(self, snap: dict) -> None:
        self.position = snap["position"]
        self.open = dict(snap["open"]) if snap["open"] else None
        del self.trades[snap["n_trades"]:]
```

- [ ] **Step 4: Run to confirm they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py::TestSession -v`
Expected: PASS (all `TestSession` tests). End-of-data auto-stop is deferred to Task 7, so
`test_only_revealed_bars_are_visible` asserts `ended is False` at this stage.

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/manual_backtest.py tests/test_manual_backtest.py
git commit -m "feat(manual-backtest): ReplaySession reveal + position state machine"
```

---

## Task 6: Undo decisions

Undo reverses one trade decision (not bar reveals) via snapshot restore.

**Files:**
- Modify: `alpharesearch/manual_backtest.py` (add `ReplaySession.undo`)
- Modify: `tests/test_manual_backtest.py` (add `TestUndo`)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_manual_backtest.py`:

```python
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
```

- [ ] **Step 2: Run to confirm they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py::TestUndo -v`
Expected: FAIL — `AttributeError: 'ReplaySession' object has no attribute 'undo'`.

- [ ] **Step 3: Implement `undo`**

Append to `alpharesearch/manual_backtest.py` inside the `ReplaySession` class body (after
`_restore`):

```python
    def undo(self) -> bool:
        if not self._undo:
            return False
        self._restore(self._undo.pop())
        return True
```

- [ ] **Step 4: Run to confirm they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py::TestUndo -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/manual_backtest.py tests/test_manual_backtest.py
git commit -m "feat(manual-backtest): snapshot undo of trade decisions"
```

---

## Task 7: Stop and end-of-data

"Stop at any moment" closes any open position at the current bar's close and finalises the
session; running out of data does the same.

**Files:**
- Modify: `alpharesearch/manual_backtest.py` (add `ReplaySession.stop`)
- Modify: `tests/test_manual_backtest.py` (add `TestStop`)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_manual_backtest.py`:

```python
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
```

- [ ] **Step 2: Run to confirm they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py::TestStop -v`
Expected: FAIL — `AttributeError: ... has no attribute 'stop'`.

- [ ] **Step 3: Implement `stop` and wire end-of-data into `step`**

Append `stop` to `ReplaySession` in `alpharesearch/manual_backtest.py`:

```python
    def stop(self, reason: str = "session_end") -> None:
        if self.open is not None:
            self.trades.append(_make_trade(self.session_id, self.cost_per_side,
                                 self.open["side"], self.open["entry_i"], self.cursor,
                                 self.bars, reason))
            self.open = None
            self.position = "flat"
        self.ended = True
```

Then replace the `step` body written in Task 5 with the version that ends the session when
the final bar is revealed (`test_stop_closes_open_at_current_close` steps onto the last bar
and expects reason `end_of_data`):

```python
    def step(self, n: int = 1) -> bool:
        if self.ended:
            return False
        self.cursor = min(self.cursor + n, len(self.bars) - 1)
        if self.cursor >= len(self.bars) - 1:
            self.stop("end_of_data")
            return False
        return True
```

- [ ] **Step 4: Run the full pure-module file to confirm everything passes**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py -v`
Expected: PASS (Tasks 3-7 all green, including `test_step_never_reveals_the_future`).

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/manual_backtest.py tests/test_manual_backtest.py
git commit -m "feat(manual-backtest): stop/end-of-data auto-close of the open position"
```

---

## Task 8: Trades CSV store (atomic, malformed-safe)

Mirror `annotation.py`: the CSV is the durable record; write the whole file atomically so a
crash cannot truncate it; a damaged file refuses to start.

**Files:**
- Modify: `alpharesearch/manual_backtest.py` (add `load_trades`, `_write_trades`, `replace_session_trades`)
- Modify: `tests/test_manual_backtest.py` (add `TestTradeStore`)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_manual_backtest.py`:

```python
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
```

- [ ] **Step 2: Run to confirm they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py::TestTradeStore -v`
Expected: FAIL — `AttributeError: ... 'load_trades'`.

- [ ] **Step 3: Implement the store**

Append to `alpharesearch/manual_backtest.py`:

```python
def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in TRADE_COLUMNS})


def load_trades(path=config.MANUAL_TRADES_PATH) -> pd.DataFrame:
    """Read the trades CSV. Absent -> empty; damaged -> raise (never overwrite real work)."""
    p = Path(path)
    if not p.exists():
        return _empty_trades()
    try:
        raw = pd.read_csv(p)
    except pd.errors.ParserError as exc:
        raise MalformedTradesError(f"{p}: cannot be parsed as CSV ({exc})") from exc
    missing = [c for c in TRADE_COLUMNS if c not in raw.columns]
    if missing:
        raise MalformedTradesError(f"{p}: missing column(s) {missing}; refusing to overwrite")
    out = raw[TRADE_COLUMNS].copy()
    for col in ("entry_ts", "exit_ts"):
        out[col] = pd.to_datetime(out[col], errors="coerce")
    bad = pd.to_numeric(out["entry_px"], errors="coerce").isna() | \
        pd.to_numeric(out["exit_px"], errors="coerce").isna() | \
        pd.to_numeric(out["ret_net"], errors="coerce").isna()
    if bad.any():
        rows = (np.flatnonzero(bad.to_numpy()) + 2).tolist()     # +2: header + 1-based
        raise MalformedTradesError(f"{p}: unusable prices on line(s) {rows}; refusing to overwrite")
    return out.reset_index(drop=True)


def _write_trades(path, frame: pd.DataFrame) -> None:
    """Replace the CSV atomically so an interrupted write cannot truncate it."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".trades.", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="") as fh:
            frame[TRADE_COLUMNS].to_csv(fh, index=False, lineterminator="\n")
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def replace_session_trades(path, session_id, trades) -> pd.DataFrame:
    """Persist one session's closed trades, leaving every other session's rows untouched."""
    frame = load_trades(path)
    others = frame[frame["session_id"] != session_id]
    mine = pd.DataFrame(list(trades), columns=TRADE_COLUMNS)
    if not mine.empty:
        mine["session_id"] = session_id
    out = pd.concat([others, mine], ignore_index=True)
    out = out.sort_values(["session_id", "entry_ts"]).reset_index(drop=True)
    _write_trades(path, out)
    return out
```

- [ ] **Step 4: Run to confirm they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py::TestTradeStore -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/manual_backtest.py tests/test_manual_backtest.py
git commit -m "feat(manual-backtest): atomic malformed-safe trades CSV store"
```

---

## Task 9: Session resume state (`session.json`)

Persist cursor + open position + meta so a refresh continues a session; a corrupt file must
never block starting fresh.

**Files:**
- Modify: `alpharesearch/manual_backtest.py` (add `save_session`, `load_session`, `ReplaySession.restore`)
- Modify: `tests/test_manual_backtest.py` (add `TestResume`)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_manual_backtest.py`:

```python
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
```

- [ ] **Step 2: Run to confirm they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py::TestResume -v`
Expected: FAIL — `AttributeError: ... 'save_session'`.

- [ ] **Step 3: Implement save/load/restore**

Append to `alpharesearch/manual_backtest.py`:

```python
def save_session(session, path=config.MANUAL_SESSION_PATH) -> dict:
    state = {"session_id": session.session_id, "tf": session.tf,
             "cost_per_side": session.cost_per_side, "cursor": int(session.cursor),
             "start_i": int(session.start_i),
             "start_ts": pd.Timestamp(session.start_ts).isoformat(),
             "open": session.open, "ended": bool(session.ended)}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, p)
    return state


def load_session(path=config.MANUAL_SESSION_PATH):
    """The resumable state, or None if absent/unreadable. A bad cursor file never blocks
    starting a fresh session, so unlike the trades CSV this degrades silently."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None


@classmethod
def _restore(cls, bars, state, trades):
    obj = cls.__new__(cls)
    obj.bars = resolve_timeframe(bars, state["tf"])
    obj.tf = state["tf"]
    obj.cost_per_side = float(state["cost_per_side"])
    obj.session_id = state["session_id"]
    obj.cursor = int(state["cursor"])
    obj.start_i = int(state.get("start_i", state["cursor"]))
    obj.start_ts = obj.bars.index[obj.start_i]
    obj.open = dict(state["open"]) if state.get("open") else None
    obj.position = ("flat" if obj.open is None
                    else ("long" if obj.open["side"] > 0 else "short"))
    obj.trades = list(trades)
    obj._undo = []
    obj.ended = bool(state["ended"])
    return obj


ReplaySession.restore = _restore
```

- [ ] **Step 4: Run to confirm they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest.py -v`
Expected: PASS (full pure module green)

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/manual_backtest.py tests/test_manual_backtest.py
git commit -m "feat(manual-backtest): resumable session.json save/load/restore"
```

---

## Task 10: The Bokeh replay app

`scripts/manual_backtest_app.py` — chart, controls, and the wiring that mutates the
`ReplaySession`, persists it, and re-renders from it. Follows the annotator's structure
(`build_app` → `(layout, ctx)`, `init(doc, ...)`, `curdoc()` import guard).

**Files:**
- Create: `scripts/manual_backtest_app.py`

- [ ] **Step 1: Write the full app module**

Create `scripts/manual_backtest_app.py`:

```python
"""Manual backtest replay: candlestick bar-replayer you trade by click.

Launch:  .venv/bin/bokeh serve scripts/manual_backtest_app.py --show
Design:  docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md

The ReplaySession is the single source of truth. Every action mutates it, writes
trades.csv + session.json, then re-renders the whole view from it, so the screen can never
disagree with the disk.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import (Button, ColumnDataSource, DataRange1d, Div, HoverTool,
                          Select, Span, TextInput)
from bokeh.plotting import figure

from alpharesearch import config
from alpharesearch.charting import candle_data, UP, DOWN
from alpharesearch.data import load_bars
from alpharesearch.manual_backtest import (MalformedTradesError, ReplaySession,
                                           load_session, load_trades,
                                           replace_session_trades, save_session)

BAR = pd.Timedelta(minutes=5)
TRADE_COLOR = "#e8b339"
EXIT_COLOR = "#555555"
X_PAD, Y_PAD = 0.02, 0.06


def build_app(bars, trades_path, session_path):
    """Create the document contents. Returns (layout, ctx); the tests poke ctx."""
    fig = figure(x_axis_type="datetime",
                 x_range=DataRange1d(range_padding=X_PAD),
                 y_range=DataRange1d(range_padding=Y_PAD),
                 width=1180, height=560, output_backend="webgl")
    bar_src = ColumnDataSource(data=candle_data(bars.iloc[:0]))
    bodies = fig.quad(left="left", right="right", top="top", bottom="bottom",
                      fill_color="color", line_color="color", source=bar_src, name="bodies")
    fig.segment(x0="left", y0="lo", x1="right", y1="hi", line_color="color",
                source=bar_src, name="wicks")
    fig.add_tools(HoverTool(renderers=[bodies], mode="vline", tooltips=[
        ("time", "@stamp"), ("open", "@open{0.000}"), ("high", "@high{0.000}"),
        ("low", "@low{0.000}"), ("close", "@close{0.000}")]))
    cursor = Span(dimension="height", location=None, line_color="#777",
                  line_width=1, line_dash="dotted", visible=False)
    fig.add_renderer(cursor)
    marker_src = ColumnDataSource(data={"x": [], "y": [], "marker": [], "color": []})
    fig.scatter(x="x", y="y", marker="marker", size=13, source=marker_src,
                line_color="color", fill_color="color", fill_alpha=0.9, name="markers")
    seg_src = ColumnDataSource(data={"x0": [], "x1": [], "y0": [], "y1": [], "color": []})
    fig.segment(x0="x0", y0="y0", x1="x1", y1="y1", source=seg_src,
                line_color="color", line_width=2, name="trades")

    eq = figure(x_axis_type="datetime", width=1180, height=170,
                y_range=DataRange1d(range_padding=0.1), title="Trade equity (net, log)")
    eq_src = ColumnDataSource(data={"t": [], "equity": []})
    eq.line("t", "equity", source=eq_src, line_color="#5b8def", line_width=2)
    eq.scatter("t", "equity", source=eq_src, size=4, color="#5b8def")

    start_in = TextInput(title="Start (HKT)", value="", width=210,
                         placeholder="2025-03-03 08:00")
    tf_sel = Select(title="Timeframe", value="5m", options=list(config.MANUAL_TIMEFRAMES), width=90)
    cost_in = TextInput(title="Cost / side ($/oz)", value=f"{config.MANUAL_COST_DEFAULT}", width=140)
    load_btn = Button(label="Load / Start", button_type="success")
    step_btn = Button(label="Step \u25b6", button_type="primary")
    long_btn = Button(label="Long", button_type="success")
    short_btn = Button(label="Short", button_type="danger")
    flat_btn = Button(label="Flat", button_type="default")
    undo_btn = Button(label="Undo")
    stop_btn = Button(label="Stop session", button_type="warning")

    title = Div(text="<h3 style='margin:0'>Manual backtest replay</h3>", sizing_mode="stretch_width")
    bar_div, pos_div, stats_div, status = (Div(text="", sizing_mode="stretch_width") for _ in range(4))

    ctx = {"bars": bars, "session": None, "trades_path": str(trades_path),
           "session_path": str(session_path), "fig": fig, "cursor": cursor,
           "bar_src": bar_src, "marker_src": marker_src, "seg_src": seg_src,
           "eq_src": eq_src, "start_in": start_in, "tf_sel": tf_sel, "cost_in": cost_in,
           "buttons": {"load": load_btn, "step": step_btn, "long": long_btn,
                       "short": short_btn, "flat": flat_btn, "undo": undo_btn,
                       "stop": stop_btn},
           "bar_div": bar_div, "pos_div": pos_div, "stats_div": stats_div, "status": status}

    load_btn.on_click(lambda ev: _start(ctx))
    step_btn.on_click(lambda ev: _call(ctx, lambda s: s.step()))
    for name in ("long", "short", "flat"):
        ctx["buttons"][name].on_click(lambda ev, a=name: _call(ctx, lambda s: s.decide(a)))
    undo_btn.on_click(lambda ev: _call(ctx, lambda s: s.undo()))
    stop_btn.on_click(lambda ev: _call(ctx, lambda s: s.stop("session_end")))

    layout = column(title,
                    row(start_in, tf_sel, cost_in, load_btn),
                    row(step_btn, long_btn, short_btn, flat_btn, undo_btn, stop_btn),
                    fig, row(bar_div, pos_div, stats_div), status, eq,
                    sizing_mode="stretch_width")
    _set_enabled(ctx)
    _render(ctx)
    return layout, ctx


def _note(ctx, text):
    ctx["status"].text = f"<span style='color:#888'>{text}</span>"


def _start(ctx):
    try:
        cost = float(ctx["cost_in"].value or config.MANUAL_COST_DEFAULT)
    except ValueError:
        _note(ctx, "cost / side must be a number")
        return
    if not ctx["start_in"].value.strip():
        _note(ctx, "enter a start date, e.g. 2025-03-03 08:00")
        return
    try:
        ctx["session"] = ReplaySession(ctx["bars"], ctx["start_in"].value.strip(),
                                       cost_per_side=cost, tf=ctx["tf_sel"].value)
    except ValueError as exc:
        _note(ctx, f"can't start: {exc}")
        return
    _note(ctx, f"session started at {ctx['session'].start_ts:%Y-%m-%d %H:%M} "
               f"&middot; {ctx['tf_sel'].value}")
    _persist(ctx)
    _set_enabled(ctx)
    _render(ctx)


def _call(ctx, fn):
    s = ctx["session"]
    if s is None or s.ended:
        return
    changed = bool(fn(s))
    _persist(ctx)
    _set_enabled(ctx)
    _render(ctx)
    if not changed and not s.ended:
        _note(ctx, "no change")


def _persist(ctx):
    s = ctx["session"]
    try:
        replace_session_trades(ctx["trades_path"], s.session_id, s.trades)
        save_session(s, ctx["session_path"])
    except MalformedTradesError as exc:
        _note(ctx, f"not saved - {exc}")   # keep replaying; never overwrite a damaged file


def _fit(ctx, vis):
    n = min(config.MANUAL_LOOKBACK_BARS, len(vis))
    win = vis.iloc[-n:]
    x0, x1 = win.index[0], win.index[-1] + BAR
    pad = (x1 - x0) * X_PAD if x1 > x0 else BAR
    xr, yr = ctx["fig"].x_range, ctx["fig"].y_range
    xr.start, xr.end = x0 - pad, x1 + pad
    ylo, yhi = float(win["low"].min()), float(win["high"].max())
    ypad = max((yhi - ylo) * Y_PAD, 1e-6)
    yr.start, yr.end = ylo - ypad, yhi + ypad


def _markers(ctx, s):
    xs, ys, mk, cols = [], [], [], []
    x0s, x1s, y0s, y1s, sc = [], [], [], [], []
    for t in s.trades:
        up = t["side"] > 0
        xs += [t["entry_ts"], t["exit_ts"]]
        ys += [t["entry_px"], t["exit_px"]]
        mk += ["triangle" if up else "inverted_triangle", "cross"]
        cols += [UP if up else DOWN, EXIT_COLOR]
        x0s.append(t["entry_ts"]); x1s.append(t["exit_ts"])
        y0s.append(t["entry_px"]); y1s.append(t["exit_px"])
        sc.append(UP if up else DOWN)
    if s.open is not None:
        up = s.open["side"] > 0
        xs.append(s.open["entry_ts"]); ys.append(s.open["entry_px"])
        mk.append("triangle" if up else "inverted_triangle"); cols.append(UP if up else DOWN)
        x0s.append(s.open["entry_ts"]); x1s.append(s.bars.index[s.cursor])
        y0s.append(s.open["entry_px"]); y1s.append(s.close); sc.append(TRADE_COLOR)
    ctx["marker_src"].data = {"x": xs, "y": ys, "marker": mk, "color": cols}
    ctx["seg_src"].data = {"x0": x0s, "x1": x1s, "y0": y0s, "y1": y1s, "color": sc}


def _render(ctx):
    s = ctx["session"]
    if s is None:
        ctx["bar_src"].data = candle_data(ctx["bars"].iloc[:0])
        ctx["cursor"].visible = False
        for div in (ctx["bar_div"], ctx["pos_div"], ctx["stats_div"]):
            div.text = ""
        return
    vis = s.visible
    ctx["bar_src"].data = candle_data(vis)
    ctx["cursor"].location = s.bars.index[s.cursor] + BAR / 2
    ctx["cursor"].visible = True
    _markers(ctx, s)
    run, ts, cum = 0.0, [], []
    for t in s.trades:
        run += t["ret_net"]; ts.append(t["exit_ts"]); cum.append(run)
    ctx["eq_src"].data = {"t": ts, "equity": cum}
    _fit(ctx, vis)
    b = s.bars.iloc[s.cursor]
    ctx["bar_div"].text = (f"<b>Bar</b><br>{s.bars.index[s.cursor]:%Y-%m-%d %H:%M}<br>"
                           f"O {b['open']:.3f} H {b['high']:.3f} "
                           f"L {b['low']:.3f} C {b['close']:.3f}")
    if s.open is None:
        pos = "FLAT"
    else:
        pos = (f"<b>{'LONG' if s.open['side'] > 0 else 'SHORT'}</b> @ "
               f"{s.open['entry_px']:.3f}<br>floating {s.floating() * 1e4:+.1f} bps")
    ctx["pos_div"].text = f"<b>Position</b><br>{pos}"
    st = s.stats()
    wr = "—" if st["n_trades"] == 0 else f"{st['win_rate'] * 100:.1f}%"
    ctx["stats_div"].text = (
        f"<b>Stats</b><br>trades {st['n_trades']} &middot; win <b>{wr}</b><br>"
        f"net {st['net_bps']:+.1f} bps &middot; PF {_fmt(st['profit_factor'])}<br>"
        f"avg win {_fmt(st['avg_win_bps'])} / loss {_fmt(st['avg_loss_bps'])} bps<br>"
        f"max DD {st['max_drawdown']:.4f} &middot; ${st['total_usd_1lot']:+.2f}/lot")
    if s.ended:
        _note(ctx, "session ended")


def _fmt(v):
    return "—" if v != v else f"{v:.2f}"      # NaN -> em dash


def _set_enabled(ctx):
    s = ctx["session"]
    live = s is not None and not s.ended
    for name in ("step", "long", "short", "flat", "undo", "stop"):
        ctx["buttons"][name].disabled = not live


def init(doc, bars=None, trades_path=None, session_path=None):
    """Build the app onto `doc`. Returns ctx. Resumes an unfinished session if present."""
    bars = load_bars() if bars is None else bars
    trades_path = config.MANUAL_TRADES_PATH if trades_path is None else trades_path
    session_path = config.MANUAL_SESSION_PATH if session_path is None else session_path
    doc.title = "Manual backtest replay"
    layout, ctx = build_app(bars, trades_path, session_path)
    doc.add_root(layout)
    state = load_session(session_path)
    if state and not state.get("ended") and state.get("session_id"):
        trades = load_trades(trades_path)
        mine = trades[trades["session_id"] == state["session_id"]]
        ctx["session"] = ReplaySession.restore(bars, state, mine.to_dict("records"))
        _note(ctx, f"resumed session {state['session_id']} at cursor {state['cursor']}")
        _set_enabled(ctx)
        _render(ctx)
    return ctx


# `bokeh serve` gives the document a session context; a plain import (the tests) does
# not. Without this guard, importing the module would read the 6 MB price CSV.
_doc = curdoc()
if _doc.session_context is not None:
    init(_doc)
```

> **Known cosmetic limitation (accepted for v1):** `charting.candle_data` fixes the body
> width to one 5-minute bar, exact for the default `5m` timeframe. For `15m/1h/1d` the
> bodies render narrow (still correctly centred on the timestamp); sizing them to the true
> bar step is a §12 follow-up, not needed for the M5 use case.

- [ ] **Step 2: Confirm the module imports without touching the CSV**

Run: `.venv\Scripts\python.exe -c "import importlib.util as u; s=u.spec_from_file_location('m','scripts/manual_backtest_app.py'); m=u.module_from_spec(s); s.loader.exec_module(m); print('imported, has build_app:', hasattr(m,'build_app'))"`
Expected: `imported, has build_app: True` (no CSV read, no traceback — the `curdoc()` guard held).

- [ ] **Step 3: Commit**

```bash
git add scripts/manual_backtest_app.py
git commit -m "feat(manual-backtest): Bokeh bar-replay app with manual Long/Short/Flat entry"
```

---

## Task 11: App smoke tests

Mirror `test_level_annotator_app.py`: import-by-path, drive callbacks with a live `ctx`,
assert wiring and the one-bar-on-start reveal — not pixels.

**Files:**
- Create: `tests/test_manual_backtest_app.py`

- [ ] **Step 1: Write the tests**

Create `tests/test_manual_backtest_app.py`:

```python
import importlib.util
from pathlib import Path

import pandas as pd
import pytest
from bokeh.document import Document

from tests.conftest import synth_week_bars

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location(
        "manual_backtest_app", str(ROOT / "scripts" / "manual_backtest_app.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ctx(tmp_path, app):
    bars = synth_week_bars("2025-03-03", n_days=5, n_bars=48, start_hour=0)
    doc = Document()
    out = app.init(doc, bars=bars, trades_path=tmp_path / "trades.csv",
                   session_path=tmp_path / "session.json")
    out["doc"] = doc
    return out


class TestBuild:
    def test_a_root_is_added_and_no_session_yet(self, ctx):
        assert len(ctx["doc"].roots) == 1
        assert ctx["session"] is None

    def test_action_buttons_start_disabled(self, ctx):
        for name in ("step", "long", "short", "flat", "undo", "stop"):
            assert ctx["buttons"][name].disabled is True

    def test_importing_the_module_does_not_load_the_csv(self, app):
        # the curdoc() guard means no session_context -> no init() -> no load_bars()
        assert app.curdoc().session_context is None


class TestStartAndReplay:
    def test_start_reveals_exactly_one_bar(self, ctx, app):
        ctx["start_in"].value = "2025-03-03 00:00"
        app._start(ctx)
        assert ctx["session"] is not None and ctx["session"].cursor == 0
        assert len(ctx["bar_src"].data["open"]) == 1
        for name in ("step", "long", "short", "flat", "stop"):
            assert ctx["buttons"][name].disabled is False

    def test_bad_start_leaves_no_session_and_says_why(self, ctx, app):
        ctx["start_in"].value = "2099-01-01"
        app._start(ctx)
        assert ctx["session"] is None
        assert "can't start" in ctx["status"].text

    def test_step_reveals_the_next_bar(self, ctx, app):
        ctx["start_in"].value = "2025-03-03 00:00"
        app._start(ctx)
        app._call(ctx, lambda s: s.step())
        assert len(ctx["bar_src"].data["open"]) == 2

    def test_a_round_trip_draws_two_markers_and_persists_a_trade(self, ctx, app):
        ctx["start_in"].value = "2025-03-03 00:00"
        app._start(ctx)
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.step())
        app._call(ctx, lambda s: s.decide("flat"))
        assert len(ctx["marker_src"].data["x"]) == 2          # entry + exit
        from alpharesearch import manual_backtest as mb
        saved = mb.load_trades(ctx["trades_path"])
        assert len(saved) == 1 and saved["side"].iloc[0] == 1

    def test_stats_panel_shows_win_rate(self, ctx, app):
        ctx["start_in"].value = "2025-03-03 00:00"
        app._start(ctx)
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.step())
        app._call(ctx, lambda s: s.decide("flat"))           # a winner (rising closes)
        assert "win" in ctx["stats_div"].text
        assert "100.0%" in ctx["stats_div"].text
```

- [ ] **Step 2: Run them**

Run: `.venv\Scripts\python.exe -m pytest tests/test_manual_backtest_app.py -v`
Expected: PASS (all).

- [ ] **Step 3: Run the whole suite**

Run: `.venv\Scripts\python.exe -m pytest -q`
Expected: PASS (no regressions in the annotator/charting tests; new module + app green).

- [ ] **Step 4: Commit**

```bash
git add tests/test_manual_backtest_app.py
git commit -m "test(manual-backtest): app smoke tests for start/replay/markers/persistence"
```

---

## Task 12: Docs and manual sign-off

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Add a usage section to `README.md`**

Append after the annotator section:

````markdown
## Manual backtest replay

    .venv/bin/bokeh serve scripts/manual_backtest_app.py --show

Opens `http://localhost:5006/manual_backtest_app`. Enter a **Start** time (HKT, e.g.
`2025-03-03 08:00`), pick a **Timeframe** (5m/15m/1h/1d) and a **Cost / side** (default the
COMEX MGC figure), then **Load / Start**. **Step ▶** reveals the next bar; **Long / Short /
Flat** open, flip or close a single position at the bar you can currently see — no future
bar is ever shown, so a decision can't use information it shouldn't have. **Undo** reverses
the last decision; **Stop session** closes any open position and finalises.

Win rate and supporting stats (trades, net bps, profit factor, avg win/loss, max drawdown,
USD/lot) update live from your closed trades. Each closed round trip is written immediately
to `manual_backtest/trades.csv`; the cursor and open position persist to
`manual_backtest/session.json` so a reload resumes the session.

Design: `docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md`.
Use one browser tab at a time — concurrent sessions share the files and can overwrite
each other.
````

- [ ] **Step 2: Launch and sign off by hand (not automated)**

Run: `.venv\Scripts\bokeh.exe serve scripts/manual_backtest_app.py --show`
Checklist (all in the browser):
- Start mid-week, then Step repeatedly — no bar appears before you step onto it.
- Long → step → Flat leaves a green up-triangle, a grey cross, and a connecting line.
- Short → Long (flip) closes the short and opens a long at the same bar's close.
- Undo reverts the last decision; the marker and stats update.
- Stats panel shows a sensible win rate; Stop ends the session and greys the action buttons.
- Reload the page — the session resumes at the same cursor with the open position intact.
- WebGL legibility over ~2 weeks of M5 bars.

- [ ] **Step 3: Commit**

```bash
git add README.md
git commit -m "docs(manual-backtest): usage section and manual sign-off checklist"
```

---

## Self-Review (plan vs spec)

- **Spec §4 data/timeframe/start** → Task 3 (`resolve_timeframe`, `resolve_start`).
- **Spec §5 state machine, fills at close, no-lookahead, flip/no-op** → Task 5.
- **Spec §5 undo** → Task 6. **Spec §5 stop / end-of-data** → Task 7.
- **Spec §6 trade record + stats incl. profit_factor edges, `ret_net = ret_gross - cost`** → Task 4.
- **Spec §7 trades CSV atomic + malformed refuse** → Task 8. **session.json resume** → Task 9.
- **Spec §8 chart, markers, trade lines, equity, controls, view fit** → Task 10.
- **Spec §10 pure tests + app smoke + no-CSV-on-import** → Tasks 3-9 (pure), Task 11 (app).
- **Spec §11 config / gitignore / tracked file** → Task 1.
- **Spec §12 future items** → intentionally unbuilt (YAGNI).
- Type/name consistency: `ReplaySession` methods (`step/decide/undo/stop/floating/stats/
  visible/close/restore`), `summarize`, `_make_trade`, `load_trades/replace_session_trades`,
  `save_session/load_session`, `resolve_timeframe/resolve_start`, `candle_data/UP/DOWN` are
  used identically across tasks and the app. `TRADE_COLUMNS` is the single column source.
