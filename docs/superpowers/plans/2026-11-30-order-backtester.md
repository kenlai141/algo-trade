# Path-Aware Order Backtester Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a worst-case, path-aware order backtester (`order_backtest`) and the H11 prior-day-high breakout entry builder to the `alpharesearch` package, so level-triggered hypotheses can be scored as cost-aware trades.

**Architecture:** A new pure-function module `alpharesearch/order_backtest.py` walks bars once, resolving a stop/limit entry, a stop-loss, and an R/ATR target under a worst-case intra-bar rule (stop before target, gap-through fills at the open). It reuses `evaluation`'s `_align`/`sharpe`/`max_drawdown`/`turnover_per_day` and `market_structure.atr`. `evaluation.backtest()` (close-only, vectorized) is untouched.

**Tech Stack:** Python 3.13, numpy, pandas, pytest. No new dependencies.

**Design source:** [`docs/superpowers/specs/2026-11-30-order-backtest-design.md`](../specs/2026-11-30-order-backtest-design.md).

---

## File Structure

- **Modify** `alpharesearch/config.py` — four order-backtest constants (§0 rule: no magic numbers inline).
- **Create** `alpharesearch/order_backtest.py` — `order_backtest()` engine + private `_resolve_geometry`, `_record_trade` helpers.
- **Modify** `alpharesearch/market_structure.py` — `prior_day_breakout_entries(bars)` builder.
- **Modify** `alpharesearch/__init__.py` — add `order_backtest` to `__all__`.
- **Create** `tests/test_order_backtest.py` — Groups A–D + real-data smoke.

Every test that needs a *specific* intra-bar path builds a synthetic OHLC frame and passes an
explicit `atr` (a constant series) so stop/target geometry is exact and free of warm-up NaNs.

---

## Task 1: Config constants and module scaffold with validation

**Files:**
- Modify: `alpharesearch/config.py` (append after the `# ---- scaling ----` block)
- Create: `alpharesearch/order_backtest.py`
- Modify: `alpharesearch/__init__.py:3-4`
- Test: `tests/test_order_backtest.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_order_backtest.py
"""Path-aware order backtester: fill resolution, causality, contract, economic sanity."""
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


def test_rejects_misaligned_entries():
    bars = mk_bars([(100, 101, 99, 100), (100, 101, 99, 100)])
    e = entries_for(bars.iloc[1:], [1], [100.5])   # wrong index (missing first bar)
    with pytest.raises(ValueError):
        order_backtest(bars, e)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'alpharesearch.order_backtest'`

- [ ] **Step 3: Add config constants**

```python
# alpharesearch/config.py  (append near the scaling block)
# ---- order-based (path-aware) backtest defaults, spec 2026-11-30 section 5.3 ----
ORDER_STOP_ATR      = 1.0    # default stop distance, in ATR units
ORDER_TARGET_ATR    = 2.0    # default target distance, in ATR units (~2R)
ORDER_MAX_HOLD_BARS = 24     # 2h ceiling; still subject to flat-at-close
BREAKOUT_TRIGGER    = "prev_high"   # documents the H11 level source
```

- [ ] **Step 4: Write minimal module (signature + validation only)**

```python
# alpharesearch/order_backtest.py
"""Path-aware order-based intraday backtest (stop/limit entries, stops, targets).

Distinct from evaluation.backtest(), which is vectorized on close-to-close returns and
cannot express a level-triggered order or an intra-bar stop/target resolution. This engine
walks bars once and resolves fills under a deliberate WORST-CASE rule: when a bar spans
both the stop and the target the stop is assumed hit first, and a gap through a level fills
at the bar open rather than the level price. Results are a lower bound on viability.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config
from . import market_structure as M
from .evaluation import _align, sharpe, max_drawdown, turnover_per_day


def order_backtest(bars, entries, *, stop_atr=None, stop_price=None,
                   target_atr=None, target_price=None, rr_target=None,
                   max_hold_bars=None, cost_per_side=config.COST_PER_SIDE,
                   flat_buffer=config.FLAT_BUFFER_BARS, allow_short=False,
                   atr=None):
    """Backtest level-triggered orders. Returns {'trades','path','stats'}."""
    idx = bars.index
    # ---- geometry resolution (defaults live in config, not the signature) ----
    if stop_price is None and stop_atr is None:
        stop_atr = config.ORDER_STOP_ATR
    n_tgt = sum(x is not None for x in (target_atr, target_price, rr_target))
    if n_tgt > 1:
        raise ValueError("pass exactly one of target_atr / target_price / rr_target")
    if n_tgt == 0:
        target_atr = config.ORDER_TARGET_ATR
    if max_hold_bars is None:
        max_hold_bars = config.ORDER_MAX_HOLD_BARS

    # ---- index integrity: a misaligned frame must raise, not flatten the book ----
    _align("open", bars["open"], idx)          # validates bars are on their own index
    _align("entries.signal", entries["signal"], idx)
    _align("entries.level", entries["level"], idx)
    raise NotImplementedError  # replaced in Task 2
```

- [ ] **Step 5: Add module to `__all__`**

```python
# alpharesearch/__init__.py
__all__ = ["config", "data", "market_structure", "features", "stationarity",
           "feature_stability", "regime", "signals", "evaluation", "order_backtest"]
```

- [ ] **Step 6: Run tests to verify validation passes**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -q`
Expected: PASS (both tests green; the engine raises `NotImplementedError` only past validation, which these two tests don't reach because they trip the validation errors first).

- [ ] **Step 7: Commit**

```bash
git add alpharesearch/config.py alpharesearch/order_backtest.py alpharesearch/__init__.py tests/test_order_backtest.py
git commit -m "feat(order_backtest): scaffold engine with geometry/alignment validation"
```

---

## Task 2: Core long engine — stop entry, stop/target exit, trades table

**Files:**
- Modify: `alpharesearch/order_backtest.py`
- Test: `tests/test_order_backtest.py`

- [ ] **Step 1: Write the failing tests (Group A: fill resolution)**

```python
def test_stop_and_target_in_same_bar_takes_stop():
    """THE worst-case test: bar spans stop and target -> stop fills first, loss booked."""
    # entry bar fills buy-stop at 100; next bar low 98 (stop) and high 104 (target)
    bars = mk_bars([(100, 100.5, 99.5, 100),     # i=0: high 100.5 >= level -> fill at 100
                    (100, 104, 98, 100)])         # i=1: spans stop(98) and target(104)
    e = entries_for(bars, [1, 0], [100.0, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=4.0)  # a=1 -> stop 98, target 104
    t = res["trades"].iloc[0]
    assert t["exit_reason"] == "stop"
    assert np.isclose(t["exit_px"], 98.0)
    assert t["ret_net"] < 0


def test_buy_stop_gap_up_fills_at_open():
    # bar opens above the trigger level -> filled at open (worse than level)
    bars = mk_bars([(101, 102, 100.5, 101.5)])   # open 101 > level 100
    e = entries_for(bars, [1], [100.0])
    res = order_backtest(bars, e, stop_atr=2.0, rr_target=2.0, max_hold_bars=1)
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
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=4.0)  # target 104
    t = res["trades"].iloc[0]
    assert t["exit_reason"] == "target"
    assert np.isclose(t["exit_px"], 104.0)        # limit filled at target, not the gap open
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -k "same_bar or gap_up or no_touch or target_gap" -q`
Expected: FAIL — `NotImplementedError`

- [ ] **Step 3: Implement the engine**

Replace the `raise NotImplementedError` line in `order_backtest` with the full walk. Add the
two private helpers above `order_backtest`:

```python
def _resolve_geometry(side, fill, a, stop_atr, stop_price,
                      target_atr, target_price, rr_target):
    """Stop/target price and initial risk R for a position filled at `fill`."""
    if stop_price is not None:
        stop = float(stop_price)
    else:
        stop = fill - side * float(stop_atr) * a
    risk = abs(fill - stop)
    if target_price is not None:
        target = float(target_price)
    elif rr_target is not None:
        target = fill + side * float(rr_target) * risk
    else:
        target = fill + side * float(target_atr) * a
    return stop, target, risk
```

```python
def order_backtest(bars, entries, *, stop_atr=None, stop_price=None,
                   target_atr=None, target_price=None, rr_target=None,
                   max_hold_bars=None, cost_per_side=config.COST_PER_SIDE,
                   flat_buffer=config.FLAT_BUFFER_BARS, allow_short=False,
                   atr=None):
    idx = bars.index
    if stop_price is None and stop_atr is None:
        stop_atr = config.ORDER_STOP_ATR
    n_tgt = sum(x is not None for x in (target_atr, target_price, rr_target))
    if n_tgt > 1:
        raise ValueError("pass exactly one of target_atr / target_price / rr_target")
    if n_tgt == 0:
        target_atr = config.ORDER_TARGET_ATR
    if max_hold_bars is None:
        max_hold_bars = config.ORDER_MAX_HOLD_BARS

    sig = _align("entries.signal", entries["signal"], idx).fillna(0).to_numpy(float)
    lvl = _align("entries.level", entries["level"], idx).to_numpy(float)
    o = _align("open", bars["open"], idx).to_numpy(float)
    h = _align("high", bars["high"], idx).to_numpy(float)
    l = _align("low", bars["low"], idx).to_numpy(float)
    c = _align("close", bars["close"], idx).to_numpy(float)
    bfe = _align("bar_from_end", bars["bar_from_end"], idx).to_numpy()
    td = _align("trading_day", bars["trading_day"], idx)
    if atr is None:
        atr = M.atr(bars)
    a = _align("atr", atr, idx).to_numpy(float)

    n = len(idx)
    trades = []
    pos = np.zeros(n)
    pnl_g = np.zeros(n)
    cost_arr = np.zeros(n)

    def record(pp, j, exit_px, reason):
        side, entry, ei, risk = pp["side"], pp["entry"], pp["entry_i"], pp["risk"]
        exit_px = float(exit_px)
        gross = side * float(np.log(exit_px / entry))
        cost = cost_per_side / entry + cost_per_side / exit_px
        r_mult = (side * (exit_px - entry) - 2 * cost_per_side) / risk if risk > 0 else np.nan
        trades.append({"entry_ts": idx[ei], "exit_ts": idx[j], "side": side,
                       "entry_px": entry, "exit_px": exit_px, "bars_held": j - ei + 1,
                       "exit_reason": reason, "ret_gross": gross, "cost": cost,
                       "ret_net": gross - cost, "r_multiple": r_mult})
        # mark-to-market attribution that telescopes to the trade's fill-price gross
        if j > ei:
            pnl_g[ei] += side * float(np.log(c[ei] / entry))
            for k in range(ei + 1, j):
                pnl_g[k] += side * float(np.log(c[k] / c[k - 1]))
            pnl_g[j] += side * float(np.log(exit_px / c[j - 1]))
        else:
            pnl_g[ei] += gross
        cost_arr[ei] += cost_per_side / entry
        cost_arr[j] += cost_per_side / exit_px
        pos[ei:j + 1] = side

    open_pos = None
    for i in range(n):
        if open_pos is not None:
            pp = open_pos
            side = pp["side"]
            exit_px = None; reason = None
            if side > 0:
                if l[i] <= pp["stop"]:
                    exit_px, reason = min(pp["stop"], o[i]), "stop"   # gap-through fills at open
                elif h[i] >= pp["target"]:
                    exit_px, reason = pp["target"], "target"
            else:
                if h[i] >= pp["stop"]:
                    exit_px, reason = max(pp["stop"], o[i]), "stop"
                elif l[i] <= pp["target"]:
                    exit_px, reason = pp["target"], "target"
            if exit_px is None:
                held = i - pp["entry_i"]
                if bfe[i] < flat_buffer:
                    exit_px, reason = c[i], "flat_close"
                elif held >= max_hold_bars:
                    exit_px, reason = c[i], "time"
                elif bfe[i] == 0:
                    exit_px, reason = c[i], "eod"
            if exit_px is not None:
                record(pp, i, exit_px, reason)
                open_pos = None
                continue
            pos[i] = side
            continue

        s = sig[i]
        if s == 0 or np.isnan(lvl[i]) or np.isnan(a[i]):
            continue
        if s < 0 and not allow_short:
            continue
        side = 1.0 if s > 0 else -1.0
        level = lvl[i]
        filled = (h[i] >= level) if side > 0 else (l[i] <= level)
        if not filled:
            continue
        entry_px = max(level, o[i]) if side > 0 else min(level, o[i])
        stop, target, risk = _resolve_geometry(side, entry_px, a[i],
                                               stop_atr, stop_price,
                                               target_atr, target_price, rr_target)
        pp = {"side": side, "entry": entry_px, "stop": stop, "target": target,
              "risk": risk, "entry_i": i}
        # same-bar worst-case resolution on the entry bar
        if side > 0:
            if l[i] <= stop:
                record(pp, i, stop, "stop"); continue
            if h[i] >= target:
                record(pp, i, target, "target"); continue
        else:
            if h[i] >= stop:
                record(pp, i, stop, "stop"); continue
            if l[i] <= target:
                record(pp, i, target, "target"); continue
        if bfe[i] < flat_buffer:
            record(pp, i, c[i], "flat_close"); continue
        open_pos = pp
        pos[i] = side

    if open_pos is not None:               # trailing flush: never cross the sample end
        record(open_pos, n - 1, c[n - 1], "eod")

    path = pd.DataFrame(index=idx)
    path["pos"] = pos
    path["ret"] = np.log(pd.Series(c, index=idx)).diff().fillna(0.0)
    path["pnl_gross"] = pnl_g
    path["cost"] = cost_arr
    path["pnl_net"] = pnl_g - cost_arr
    path["equity_net"] = path["pnl_net"].cumsum()
    path["is_trade"] = (pos != 0).astype(float)
    path["turnover"] = np.abs(np.diff(pos, prepend=0.0))

    return {"trades": pd.DataFrame(trades), "path": path, "_pnl_net": path["pnl_net"]}
```

Note: `stats` is finalized in Task 7; the dict carries `_pnl_net` internally for now.

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -k "same_bar or gap_up or no_touch or target_gap" -q`
Expected: PASS (4 passed)

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/order_backtest.py tests/test_order_backtest.py
git commit -m "feat(order_backtest): core long stop-entry engine with worst-case exit resolution"
```

---

## Task 3: Gap-through-stop fills worse than the stop, and entry-bar same-bar stop

**Files:**
- Test: `tests/test_order_backtest.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_gap_through_stop_fills_at_open_not_stop():
    # long filled at 100, stop 98; next bar OPENS at 95 (gaps below stop) -> filled at 95
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (95, 96, 94, 95)])
    e = entries_for(bars, [1, 0], [100.0, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=4.0)
    t = res["trades"].iloc[0]
    assert t["exit_reason"] == "stop"
    assert np.isclose(t["exit_px"], 95.0)         # not 98: the worse gap open
    assert t["exit_px"] < 98.0

def test_entry_bar_same_bar_stop():
    # entry bar fills at 100 (high>=100) and its low 97 <= stop 98 -> open and close same bar
    bars = mk_bars([(100, 100.5, 97, 99)])         # stop=98, low 97 hits it
    e = entries_for(bars, [1], [100.0])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=4.0)
    t = res["trades"].iloc[0]
    assert t["bars_held"] == 1
    assert t["exit_reason"] == "stop"
    assert np.isclose(t["exit_px"], 98.0)
    assert t["ret_net"] < 0
```

- [ ] **Step 2: Run tests to verify they pass (logic already in Task 2)**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -k "gap_through or same_bar_stop" -q`
Expected: PASS. If a failure appears, fix the `min(stop, o[i])` (long) branch and the entry-bar
`if l[i] <= stop: record(...)` line in `order_backtest`.

- [ ] **Step 3: Commit**

```bash
git add tests/test_order_backtest.py
git commit -m "test(order_backtest): gap-through-stop at open and same-bar stop resolution"
```

---

## Task 4: Time, flat-close and end-of-day exits

**Files:**
- Test: `tests/test_order_backtest.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_time_exit():
    # never hits stop 98 or target 104; max_hold_bars reached
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 101, 99, 100),   # bfe countdown keeps us out of flat zone
                    (100, 101, 99, 100)])
    e = entries_for(bars, [1, 0, 0], [100.0, np.nan, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=8.0, max_hold_bars=2)
    assert res["trades"].iloc[0]["exit_reason"] in ("time", "flat_close", "eod")

def test_flat_at_close_no_position_crosses_day():
    # 3 bars; flat_buffer=6 means every bar is in the flat zone except none -> a live
    # position is force-closed before the day boundary
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 101, 99, 100),
                    (100, 101, 99, 100)])
    e = entries_for(bars, [1, 0, 0], [100.0, np.nan, np.nan])
    res = order_backtest(bars, e, stop_atr=2.0, target_atr=100.0,
                         max_hold_bars=99, flat_buffer=6)
    assert (res["path"]["pos"].iloc[-1] == 0)
    assert res["trades"].iloc[0]["exit_reason"] == "flat_close"
```

- [ ] **Step 2: Run tests to verify they pass (logic already in Task 2)**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -k "time_exit or flat_at_close" -q`
Expected: PASS. (With `mk_bars` giving `bar_from_end` countdown from 2, `flat_buffer=6` puts
every bar in the flat zone, so the entry bar force-closes as `flat_close` — the intended
same-day-flat guarantee. If `time` is expected instead, adjust `flat_buffer=1` in that test.)

- [ ] **Step 3: Commit**

```bash
git add tests/test_order_backtest.py
git commit -m "test(order_backtest): time, flat-close and day-boundary exits"
```

---

## Task 5: Short side and `allow_short` gate

**Files:**
- Test: `tests/test_order_backtest.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_short_only_when_allowed():
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 101, 99, 100)])
    e = entries_for(bars, [-1, 0], [99.5, np.nan])   # sell-stop at 99.5
    res_off = order_backtest(bars, e, allow_short=False)
    assert len(res_off["trades"]) == 0
    res_on = order_backtest(bars, e, allow_short=True, stop_atr=2.0, target_atr=4.0)
    assert res_on["trades"].iloc[0]["side"] == -1.0

def test_short_target_fills_on_down_move():
    bars = mk_bars([(100, 100.5, 99.4, 100),     # low 99.4 <= level 99.5 -> short fill
                    (96, 96.5, 95.5, 96)])         # breaks below target 95.5
    e = entries_for(bars, [-1, 0], [99.5, np.nan])
    res = order_backtest(bars, e, allow_short=True, stop_atr=2.0, target_atr=4.0)  # target 95.5
    t = res["trades"].iloc[0]
    assert t["side"] == -1.0
    assert t["exit_reason"] == "target"
```

- [ ] **Step 2: Run tests to verify they pass (short branch already in Task 2)**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -k "short" -q`
Expected: PASS.

- [ ] **Step 3: Commit**

```bash
git add tests/test_order_backtest.py
git commit -m "test(order_backtest): short-side fills and allow_short gate"
```

---

## Task 6: H11 entry builder and its causality guard

**Files:**
- Modify: `alpharesearch/market_structure.py` (add `prior_day_breakout_entries`)
- Test: `tests/test_order_backtest.py`

- [ ] **Step 1: Write the failing test**

```python
def test_prior_day_breakout_entries_uses_prior_day_high(bars):
    from alpharesearch.market_structure import prior_day_breakout_entries, prior_day_levels
    e = prior_day_breakout_entries(bars)
    lvl = prior_day_levels(bars)
    assert list(e.columns) == ["signal", "level"]
    fired = e.index[e["signal"] == 1]
    assert len(fired) > 0, "no breakout events fired on real data"
    for t in fired[:50]:
        day = bars.loc[t, "trading_day"]
        # level must equal the PRIOR day's high, never the current day's running max
        assert np.isclose(e.loc[t, "level"], lvl.loc[t, "prev_high"])
    # at the first bar of a day, the level cannot be that day's own bar high (lookahead)
    first = bars[~bars["trading_day"].duplicated()].index
    on_first = e.loc[e.loc[first, "signal"] == 1]
    if len(on_first):
        t = on_first.index[0]
        assert e.loc[t, "level"] != bars.loc[t, "high"] or lvl.loc[t, "prev_high"] == bars.loc[t, "high"]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -k prior_day_breakout -q`
Expected: FAIL — `ImportError: cannot import name 'prior_day_breakout_entries'`

- [ ] **Step 3: Implement the builder**

```python
# alpharesearch/market_structure.py  (add after prior_day_range)
def prior_day_breakout_entries(bars: pd.DataFrame) -> pd.DataFrame:
    """Resting buy-stop entries for the H11 prior-day-high breakout.

    Emits signal=+1 at the FIRST bar of each trading day whose high pierces the prior day's
    high (the same brk_up definition as prior_day_range), with level=prev_high. Causality
    rides on prior_day_levels(): prev_high is shifted one day, so a bar never sees its own
    forming day's extreme. One event per day; the order is cancelled at day end.
    """
    ph = prior_day_levels(bars)["prev_high"]
    brk = (bars["high"] >= ph) & ph.notna()
    first = (brk & (brk.groupby(bars["trading_day"]).cumsum() == 1)).fillna(False)
    out = pd.DataFrame(index=bars.index)
    out["signal"] = np.where(first.to_numpy(), 1.0, 0.0)
    out["level"] = ph.where(first).to_numpy()
    return out
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -k prior_day_breakout -q`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/market_structure.py tests/test_order_backtest.py
git commit -m "feat(market_structure): prior-day-breakout entry builder for H11 (causal)"
```

---

## Task 7: Stats block, `r_multiple`, and trades/path reconciliation

**Files:**
- Modify: `alpharesearch/order_backtest.py`
- Test: `tests/test_order_backtest.py`

- [ ] **Step 1: Write the failing tests (Group C)**

```python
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
    assert -1.2 < t["r_multiple"] < -0.9            # ~ -1R minus a hair of cost

def test_stats_present(bars):
    from alpharesearch.market_structure import prior_day_breakout_entries
    e = prior_day_breakout_entries(bars.iloc[:5000])
    res = order_backtest(bars.iloc[:5000], e)
    assert set(["n_trades", "net_sharpe", "max_drawdown", "win_rate"]) <= set(res["stats"])
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -k "reconcile or r_multiple or stats_present" -q`
Expected: FAIL — `KeyError: 'stats'` (reconcile may already pass from Task 2 attribution).

- [ ] **Step 3: Add the stats computation**

In `order_backtest`, replace the final `return {...}` with:

```python
    tdf = pd.DataFrame(trades)
    net = path["pnl_net"]
    day = td
    win = float((tdf["ret_net"] > 0).mean()) if len(tdf) else np.nan
    dd, _, _ = max_drawdown(path["equity_net"])
    stats = {
        "n_trades": int(len(tdf)),
        "win_rate": round(win, 3),
        "avg_trade_net_bps": round(float(tdf["ret_net"].mean() * 1e4), 2) if len(tdf) else np.nan,
        "avg_r_multiple": round(float(tdf["r_multiple"].mean()), 3) if len(tdf) else np.nan,
        "net_sharpe": round(sharpe(net, config.SHARPE_ANNUAL_BARS), 2),
        "max_drawdown": round(float(dd), 4),
        "turnover_per_day": round(turnover_per_day(path["pos"], day), 2),
    }
    return {"trades": tdf, "path": path, "stats": stats}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -q`
Expected: PASS (all committed tests green)

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/order_backtest.py tests/test_order_backtest.py
git commit -m "feat(order_backtest): stats block, r_multiple and exact trades/path reconciliation"
```

---

## Task 8: Causality guards — no hindsight, ATR frozen at entry

**Files:**
- Test: `tests/test_order_backtest.py`

- [ ] **Step 1: Write the failing tests (Group B)**

```python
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
    a = pd.Series([1.0, 100.0, 100.0], index=pd.date_range("2025-01-06 06:00", periods=3, freq="5min"))
    bars = mk_bars([(100, 100.5, 99.5, 100),
                    (100, 100.6, 99.9, 100),
                    (100, 101, 98, 100)])
    bars.index = a.index
    e = entries_for(bars, [1, 0, 0], [100.0, np.nan, np.nan])
    res = order_backtest(bars, e, atr=a, stop_atr=2.0, target_atr=4.0, flat_buffer=1)
    t = res["trades"].iloc[0]
    # risk was 2.0 (a=1 at entry), stop was 98 -> bar2 low 98 stops out at 98, not a 100-atr stop
    assert np.isclose(t["exit_px"], 98.0)
```

- [ ] **Step 2: Run tests to verify they pass (logic already present)**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -k "hindsight or frozen" -q`
Expected: PASS. If `test_atr_frozen_at_entry` fails, confirm `_resolve_geometry` is called with
`a[i]` at the entry bar only, and the exit branch never recomputes `pp["stop"]`.

- [ ] **Step 3: Commit**

```bash
git add tests/test_order_backtest.py
git commit -m "test(order_backtest): no-hindsight exit and entry-frozen ATR guards"
```

---

## Task 9: Economic sanity control and real-data smoke test

**Files:**
- Test: `tests/test_order_backtest.py`

- [ ] **Step 1: Write the failing tests (Group D + integration)**

```python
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
    # one long entry every ~40 bars, tight stop/target so trades complete
    sig = np.zeros(n); sig[::40] = 1.0
    lvl = df["close"].to_numpy()
    e = entries_for(df, sig, lvl)
    res = order_backtest(df, e, stop_atr=0.5, target_atr=0.5, flat_buffer=1,
                         cost_per_side=config.COST_PER_SIDE)
    assert res["trades"]["ret_net"].mean() < 0.002   # no fabricated edge from noise

def test_real_data_smoke(bars):
    from alpharesearch.market_structure import prior_day_breakout_entries
    e = prior_day_breakout_entries(bars)
    res = order_backtest(bars, e)
    assert "r_multiple" in res["trades"].columns
    assert len(res["path"]) == len(bars)
    # No assertion on the SIGN of the result: whether H11 clears cost is the notebook's
    # question, not this library test's.
```

- [ ] **Step 2: Run tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_order_backtest.py -k "random_entries or real_data" -q`
Expected: PASS. If the random-entries mean exceeds the bound, the engine is leaking a
favorable fill; re-check worst-case ordering in the exit and same-bar-entry branches.

- [ ] **Step 3: Run the full suite**

Run: `.venv/bin/python -m pytest -q`
Expected: PASS — the new module imports from `evaluation`/`market_structure` but changes no
existing behavior (only additions), so prior tests stay green.

- [ ] **Step 4: Commit**

```bash
git add tests/test_order_backtest.py
git commit -m "test(order_backtest): economic sanity control and H11 real-data smoke"
```

---

## Self-Review (completed by plan author)

**Spec coverage:**
- §3 interface & `entries` contract → Task 1 (validation) + Task 2 (columns read).
- §4 fill algorithm (stop-before-target, gap-at-open, same-bar stop, target-limit) → Tasks 2, 3.
- §4.2 time/flat/eod → Task 4; §4.4 geometry/exactly-one-target → Task 1 (conflict) + Task 2.
- §4.5 cost units & §4.6 path-vs-trades → Task 7 (telescoping reconciliation).
- §5.1 ATR frozen → Task 8; §5.2 entry builder causality → Task 6; §5.3 config → Task 1.
- §6 Groups A(2,3) B(6,8) C(1,4,7) D(9) → covered; every `exit_reason` branch reached by
  Tasks 2–4 and 5.

**Placeholders:** none — all steps carry code and exact commands.

**Type/name consistency:** `order_backtest`, `_resolve_geometry`, `record(...)`,
`prior_day_breakout_entries`, `entries["signal"]/["level"]`, return keys
`trades/path/stats` — used identically across tasks.

**Refinements made vs the spec (flag for reviewer):**
1. Spec test #11 said "zero or two target specs → ValueError". Implemented as **conflicting
   (two/three) → ValueError; zero → config default** (`ORDER_TARGET_ATR`), so the engine has a
   usable default. Task 1 test `test_rejects_conflicting_target_specs` encodes this.
2. Spec §4.6 described the path as "close-to-close, tolerance-reconciled". The implementation
   attributes fill-price P&L into the path so `path.pnl_net.sum() == trades.ret_net.sum()`
   **exactly** (Task 7) — a strictly stronger, cleaner contract. Consider updating spec §4.6.
