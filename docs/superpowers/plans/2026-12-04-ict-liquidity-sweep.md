# ICT Liquidity-Sweep Reversal Study — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement a two-stage, control-gated event study that fades a liquidity-pool sweep-and-reclaim on XAUUSD M5, reusing the repo's existing honesty harness.

**Architecture:** A standalone `scripts/ict_liquidity_sweep_study.py` owns all scoring (causal equal-high/low pool detection from `market_structure.swings`, a 2-bar sweep→reclaim trigger, a fixed 3×ATR(300) fade bracket walker, and a first-touch base-rate control). Tests build synthetic frames and import the module by path with `importlib` (scripts/ is not a package). No changes to `features.py` and no cache rebuild — the study reads only cached `bars.parquet`.

**Tech Stack:** pandas, numpy, `alpharesearch.{config, market_structure, evaluation}`, the fade/continuation study helpers.

**Spec:** `docs/superpowers/specs/2026-12-04-ict-liquidity-sweep-design.md`

---

## File Structure

- **Create** `scripts/ict_liquidity_sweep_study.py` — pivots/pools, sweep trigger, bracket walker, Stage-1 contest + base-rate control, `run`/verdict, report, CLI.
- **Create** `tests/test_ict_liquidity_sweep_study.py` — unit tests on synthetic frames (§7 of the spec).
- **Reuse (import only, never edit):** `asia_breakout_fade_study.{load_frames, fold_sign_consistency, deflated_strategy_sharpe}`, `asia_break_continuation_study.{add_atr300, walk_continuation_trades}` (as a template), `market_structure.{swings, atr}`.
- **Create later (after a real run):** `docs/ict-liquidity-sweep-results.md`.
- **Create (Task 9, after the run):** `scripts/nb_build_ict_sweep.py` (cell builder) +
  `scripts/build_ict_sweep_notebook.py` (assembler) → `notebooks/04_ict_liquidity_sweep.ipynb`
  (the generated visual demo report). Reuses `scripts/nb_lib.py` (`setup_cells`, `check`) verbatim —
  **not edited**.

Module constants (top of the study script):

```python
PIVOT_K   = 3            # swings() pivot half-width (confirmed at pivot_index + k)
TAU_ATR   = 0.25         # equal-high/low cluster tolerance, in ATR(14) units
CLUSTER_LOOKBACK = 276   # pivots must be within one trading day of the sweep bar
ATR_N_TOL = 14           # ATR used for the tolerance yardstick
ATR_N_RISK = 300         # ATR used for the risk unit (matches continuation study)
RISK_ATR_MULT = 3.0      # 1R = 3 x ATR(300)
K_GRID = (2.0, 3.0)      # reward multiples
```

---

## Task 1: Module scaffold + data prep

**Files:**
- Create: `scripts/ict_liquidity_sweep_study.py`
- Test: `tests/test_ict_liquidity_sweep_study.py`

- [ ] **Step 1: Write the failing smoke test**

```python
# tests/test_ict_liquidity_sweep_study.py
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
```

- [ ] **Step 2: Run it, verify it fails**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -q`
Expected: FAIL — `FileNotFoundError` (script not created yet).

- [ ] **Step 3: Create the scaffold**

```python
# scripts/ict_liquidity_sweep_study.py
"""ICT liquidity-sweep reversal — two-stage, control-gated event study (XAUUSD M5).

Spec: docs/superpowers/specs/2026-12-04-ict-liquidity-sweep-design.md
Plan: docs/superpowers/plans/2026-12-04-ict-liquidity-sweep.md

Fade a sweep-and-reclaim of an equal-high/low liquidity pool: a bar pierces a
swing-pivot pool then the next bar closes back inside (false break / stop hunt);
enter the fade at open[t+2] with a frozen 1R = 3xATR(300), target k*R (k in {2,3}),
stop checked before target, flat at the trading-day end. Stage 1 compares the
first-touch reversal rate to a deterministic matched-control base rate; Stage 2 gates
the net-EV grid behind inversion + placebo + walk-forward + Deflated Sharpe.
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

from alpharesearch import config                       # noqa: E402
from alpharesearch import market_structure as M        # noqa: E402
from asia_breakout_fade_study import (                 # noqa: E402
    load_frames, fold_sign_consistency, deflated_strategy_sharpe,
)
from asia_break_continuation_study import add_atr300   # noqa: E402

PIVOT_K = 3
TAU_ATR = 0.25
CLUSTER_LOOKBACK = 276
ATR_N_TOL = 14
ATR_N_RISK = 300
RISK_ATR_MULT = 3.0
K_GRID = (2.0, 3.0)


def prep(bars: pd.DataFrame) -> pd.DataFrame:
    """Attach the risk ATR(300); tolerance ATR(14) is computed inside find_pools."""
    return add_atr300(bars, n=ATR_N_RISK)


def _day_last_index(bars: pd.DataFrame) -> np.ndarray:
    """Positional index of the last bar of each bar's own trading_day."""
    day = bars["trading_day"].to_numpy()
    n = len(bars)
    last: dict = {}
    for i in range(n):
        last[day[i]] = i
    return np.array([last[day[i]] for i in range(n)], dtype=np.int64)


def find_pools(bars, **kw): raise NotImplementedError
def find_sweeps(bars, *a): raise NotImplementedError
def walk_sweep_trades(bars, *a, **kw): raise NotImplementedError
def contest_hit(bars, *a, **kw): raise NotImplementedError
def control_entries(bars, *a, **kw): raise NotImplementedError
def stage1(bars, *a, **kw): raise NotImplementedError
def run(bars=None, cost_mult=1.0): raise NotImplementedError
```

- [ ] **Step 4: Run it, verify it passes**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -q`
Expected: PASS (1 passed).

- [ ] **Step 5: Commit**

```bash
git add scripts/ict_liquidity_sweep_study.py tests/test_ict_liquidity_sweep_study.py
git commit -m "feat(ict-sweep): scaffold study module + import-by-path test harness"
```

---

## Task 2: Causal equal-high/low pools (`find_pools`)

Implements spec §1 (pool = ≥2 same-side **confirmed** pivots within τ, within one day). Tests §7.1, §7.2.

**Files:**
- Modify: `scripts/ict_liquidity_sweep_study.py`
- Test: `tests/test_ict_liquidity_sweep_study.py`

- [ ] **Step 1: Write the failing tests**

```python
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
    """Flat base (ATR=0.3) with two swing-high pivots P bars apart at ~equal price.
    Returns bars and the positional index of the SECOND pivot."""
    import numpy as np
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
    bars, piv2 = make_frame_with_two_equal_highs()
    bars = ict.prep(bars)
    pool_high, _ = ict.find_pools(bars, k=3, tau_atr=0.25, atr_n=14, lookback=276)
    # pivot at piv2 is knowable only at piv2 + k
    assert any(np.isfinite(pool_high[piv2 + 3:]))
    assert np.isnan(pool_high[:piv2 + 3]).all()   # before confirm: no standing equal-high pool


def test_pool_rejects_pivots_outside_tolerance():
    bars, _ = make_frame_with_two_equal_highs(high_prices=(110.0, 130.0))  # spread far > tau*ATR
    bars = ict.prep(bars)
    pool_high, _ = ict.find_pools(bars, k=3, tau_atr=0.25, atr_n=14, lookback=276)
    assert np.isnan(pool_high).all()
```

- [ ] **Step 2: Run, verify they fail**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -k pool -q`
Expected: FAIL — `NotImplementedError`.

- [ ] **Step 3: Implement `find_pools`** (replace the stub)

```python
def find_pools(bars, *, k=PIVOT_K, tau_atr=TAU_ATR, atr_n=ATR_N_TOL,
               lookback=CLUSTER_LOOKBACK):
    """Per-bar standing equal-high / equal-low liquidity pools from confirmed swings.
    A pool is the last two same-side pivots (by pivot index) that are (a) confirmed by
    bar t (pivot_index + k <= t), (b) within `lookback` bars of t, and (c) within
    `tau_atr * ATR(atr_n)` of each other. Level = max (highs, resistance) / min (lows,
    support). Strictly causal: only pivots whose confirmation bar is <= t are visible.
    Returns (pool_high, pool_low) float arrays, NaN where no pool stands."""
    import bisect
    n = len(bars)
    sw = M.swings(bars, k)
    h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float)
    a = M.atr(bars, atr_n).to_numpy(float)
    mh = sw["swing_high_mark"].to_numpy(float)
    ml = sw["swing_low_mark"].to_numpy(float)

    def arrays(mark, prices):
        idx = np.nonzero(mark == 1.0)[0]                 # pivot bars (marks are NaN in trailing k)
        return idx.astype(np.int64), prices[idx]

    idx_h, px_h = arrays(mh, h)
    idx_l, px_l = arrays(ml, l)
    pool_high = np.full(n, np.nan)
    pool_low = np.full(n, np.nan)

    def scan(idx, px, pool, extreme):
        for t in range(n):
            at = a[t]
            if not np.isfinite(at) or at <= 0:
                continue
            hi = bisect.bisect_right(idx, t - k)         # pivots confirmed by t
            lo = bisect.bisect_left(idx, t - lookback)   # pivots still in the window
            if hi - lo < 2:
                continue
            w = px[lo:hi]                                # oldest -> newest confirmed, fresh
            if abs(w[-1] - w[-2]) <= tau_atr * at:
                pool[t] = extreme(w[-1], w[-2])

    scan(idx_h, px_h, pool_high, max)
    scan(idx_l, px_l, pool_low, min)
    return pool_high, pool_low
```

- [ ] **Step 4: Run, verify pass**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -k pool -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/ict_liquidity_sweep_study.py tests/test_ict_liquidity_sweep_study.py
git commit -m "feat(ict-sweep): causal equal-high/low pool detection from confirmed swings"
```

---

## Task 3: Sweep-and-reclaim trigger (`find_sweeps`)

Implements spec §1 (sweep + 2-bar reclaim, one per side per pool per day, entry at open[t+2]). Tests §7.3, §7.4, §7.8.

**Files:**
- Modify: `scripts/ict_liquidity_sweep_study.py`
- Test: `tests/test_ict_liquidity_sweep_study.py`

- [ ] **Step 1: Write the failing tests**

```python
def _frame_with_pool_then_sweep():
    """Two equal highs at 110 (pool_high=110), then a bar that pierces to 111 with its
    high but CLOSES back at 109.8 (reclaim), followed by an entry bar."""
    import numpy as np
    bars, _ = make_frame_with_two_equal_highs()
    o = bars["open"].to_numpy(float); hh = bars["high"].to_numpy(float)
    ll = bars["low"].to_numpy(float); cc = bars["close"].to_numpy(float)
    # pick a bar well after the pool stands (index 50), inside the same day
    t = 50
    hh[t] = 111.0; cc[t] = 109.8       # sweep (high>pools) then reclaim (close<level)
    return ict.prep(pd.DataFrame({
        "open": o, "high": hh, "low": ll, "close": cc, "volume": 0.0,
        "trading_day": bars["trading_day"].to_numpy(),
        "bar_from_end": bars["bar_from_end"].to_numpy(),
        "atr300": bars["atr300"].to_numpy(),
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
    cc = bars["close"].to_numpy(float); cc[t + 1] = 111.5   # close ABOVE the level = break held
    bars2 = bars.copy(); bars2["close"] = cc
    ph, pl = ict.find_pools(bars2)
    sw = ict.find_sweeps(bars2, ph, pl)
    assert sw[sw["sweep_i"] == t].empty


def test_one_event_per_pool_per_day():
    bars, t = _frame_with_pool_then_sweep()
    hh = bars["high"].to_numpy(float); cc = bars["close"].to_numpy(float)
    # second sweep of the same high pool, same day, later bar
    s = t + 6
    hh[s] = 111.0; cc[s] = 109.8
    bars2 = bars.copy(); bars2["high"] = hh; bars2["close"] = cc
    ph, pl = ict.find_pools(bars2)
    sw = ict.find_sweeps(bars2, ph, pl)
    assert len(sw[sw["side"] == -1.0]) == 1
```

- [ ] **Step 2: Run, verify fail**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -k "sweep or event or break" -q`
Expected: FAIL — `NotImplementedError`.

- [ ] **Step 3: Implement `find_sweeps`**

```python
def find_sweeps(bars, pool_high, pool_low):
    """Sweep-and-reclaim events. High pool: high[t] > pool_high[t] AND close[t+1] <
    pool_high[t] -> fade SHORT (side=-1). Low pool mirrors -> fade LONG (side=+1).
    Entry at open[t+2]; require t+2 in the same trading day and outside FLAT_BUFFER_BARS.
    One event per side per (rounded pool level, day): the first only. Strict pierce.
    Columns: day, sweep_i, confirm_i, entry_i, side, pool_level."""
    n = len(bars)
    o, h, l, c = (bars[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    day = bars["trading_day"].to_numpy()
    bfe = bars["bar_from_end"].to_numpy()
    rows, seen = [], set()
    for t in range(1, n - 2):
        ok_entry = (day[t + 2] == day[t]) and (bfe[t + 2] >= config.FLAT_BUFFER_BARS)
        if not ok_entry:
            continue
        ph = pool_high[t]
        if np.isfinite(ph) and h[t] > ph and c[t + 1] < ph:
            key = (day[t], "h", round(float(ph), 1))
            if key not in seen:
                seen.add(key)
                rows.append({"day": day[t], "sweep_i": t, "confirm_i": t + 1,
                             "entry_i": t + 2, "side": -1.0, "pool_level": float(ph)})
        pl = pool_low[t]
        if np.isfinite(pl) and l[t] < pl and c[t + 1] > pl:
            key = (day[t], "l", round(float(pl), 1))
            if key not in seen:
                seen.add(key)
                rows.append({"day": day[t], "sweep_i": t, "confirm_i": t + 1,
                             "entry_i": t + 2, "side": 1.0, "pool_level": float(pl)})
    cols = ["day", "sweep_i", "confirm_i", "entry_i", "side", "pool_level"]
    return pd.DataFrame(rows, columns=cols)
```

- [ ] **Step 4: Run, verify pass**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -k "sweep or event or break" -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/ict_liquidity_sweep_study.py tests/test_ict_liquidity_sweep_study.py
git commit -m "feat(ict-sweep): 2-bar sweep-reclaim trigger, one per pool per day"
```

---

## Task 4: Fixed-bracket fade walker (`walk_sweep_trades`)

Implements spec §1/§2 (1R = 3×ATR(300) frozen at entry, target k·R, stop before target, flat at day end) + C1 inversion. Tests §7.5, §7.6, §7.7, §7.9.

**Files:**
- Modify: `scripts/ict_liquidity_sweep_study.py`
- Test: `tests/test_ict_liquidity_sweep_study.py`

- [ ] **Step 1: Write the failing tests**

```python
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
    hh = bars["high"].to_numpy(float); ll = bars["low"].to_numpy(float)
    # bar 6 spans BOTH stop (103) and target (94): worst case must book the STOP
    hh[6] = 103.5; ll[6] = 93.5
    bars["high"] = hh; bars["low"] = ll
    tr = ict.walk_sweep_trades(bars, ev, k=2.0, direction="fade")
    assert tr.iloc[0]["exit_reason"] == "stop"


def test_inversion_join_control_flips_side():
    bars, ev = _single_event_frame()
    fade = ict.walk_sweep_trades(bars, ev, k=2.0, direction="fade").iloc[0]
    join = ict.walk_sweep_trades(bars, ev, k=2.0, direction="join").iloc[0]
    assert join["side"] == -fade["side"]
    assert join["stop_px"] == 100.0 - 3.0 and join["target_px"] == 100.0 + 2.0 * 3.0


def test_flat_at_day_end_when_bracket_unresolved():
    bars, ev = _single_event_frame(fill=100.0, atr=1.0)   # bracket never touched (range +-0.2)
    tr = ict.walk_sweep_trades(bars, ev, k=2.0, direction="fade").iloc[0]
    assert tr["exit_reason"] == "flat_close"
    assert tr["exit_i"] == len(bars) - 1                  # last bar of the day


def test_no_trade_when_entry_atr_nan():
    import numpy as np
    bars, ev = _single_event_frame()
    a = bars["atr300"].to_numpy(float); a[5] = np.nan
    bars["atr300"] = a
    tr = ict.walk_sweep_trades(bars, ev, k=2.0, direction="fade")
    assert tr.empty
```

- [ ] **Step 2: Run, verify fail**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -k "fade or stop or inversion or flat or nan" -q`
Expected: FAIL — `NotImplementedError`.

- [ ] **Step 3: Implement `walk_sweep_trades`**

```python
def walk_sweep_trades(bars, events, *, k, direction="fade", cost_mult=1.0):
    """Resolve each event to one fixed-bracket round trip. Entry at open[entry_i];
    1R = RISK_ATR_MULT * ATR(300) frozen at the entry bar; stop = fill - side*R;
    target = fill + side*k*R; stop checked before target each bar (worst case); flat at
    the entry bar's trading-day end. direction 'join' mirrors side (C1 inversion); the
    bracket is symmetric so no separate stop branch is needed. Returns one row per trade."""
    if direction not in ("fade", "join"):
        raise ValueError("direction must be 'fade' or 'join'")
    n = len(bars)
    o, h, l, c = (bars[x].to_numpy(float) for x in ("open", "high", "low", "close"))
    atr = bars["atr300"].to_numpy(float)
    bfe = bars["bar_from_end"].to_numpy()
    cps = config.COST_PER_SIDE * cost_mult
    day_last = _day_last_index(bars)

    trades = []
    for r in events.itertuples():
        ei = int(r.entry_i)
        orig_side = float(r.side)
        side = orig_side if direction == "fade" else -orig_side
        if ei >= n or not np.isfinite(atr[ei]) or bfe[ei] < config.FLAT_BUFFER_BARS:
            continue
        fill = o[ei]
        risk = RISK_ATR_MULT * atr[ei]
        if not np.isfinite(fill) or fill <= 0 or not np.isfinite(risk) or risk <= 0:
            continue
        stop = fill - side * risk
        target = fill + side * k * risk
        hi = min(int(day_last[ei]), n - 1)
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
        trades.append({"entry_i": ei, "side": orig_side, "trade_side": side,
                       "entry_px": fill, "stop_px": stop, "target_px": target,
                       "exit_i": exit_i, "exit_px": float(exit_px), "exit_reason": reason,
                       "hold_bars": exit_i - ei, "ret_net": gross - cost, "r_multiple": r_mult})
    cols = ["entry_i", "side", "trade_side", "entry_px", "stop_px", "target_px",
            "exit_i", "exit_px", "exit_reason", "hold_bars", "ret_net", "r_multiple"]
    return pd.DataFrame(trades, columns=cols)
```

- [ ] **Step 4: Run, verify pass**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -k "fade or stop or inversion or flat or nan" -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/ict_liquidity_sweep_study.py tests/test_ict_liquidity_sweep_study.py
git commit -m "feat(ict-sweep): fixed 3xATR(300) fade bracket walker with day-end flat + inversion"
```

---

## Task 5: Stage 1 first-touch reversal + base-rate control

Implements spec §3 (deterministic matched control, two-proportion z). Tests §7.11.

**Files:**
- Modify: `scripts/ict_liquidity_sweep_study.py`
- Test: `tests/test_ict_liquidity_sweep_study.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_contest_hit_directional():
    import numpy as np, pandas as pd
    n = 10
    bars = pd.DataFrame({
        "open": [100.0] * n, "high": [100.0] * n, "low": [100.0] * n,
        "close": [100.0] * n, "volume": 0.0,
        "trading_day": pd.Timestamp("2025-06-10"),
        "bar_from_end": np.arange(n - 1, -1, -1), "atr300": [1.0] * n,
    }, index=pd.date_range("2025-06-10 06:00", periods=n, freq="5min"))
    hh = bars["high"].to_numpy(float); hh[3] = 103.5   # +1R=3 touched first for a long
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
```

- [ ] **Step 2: Run, verify fail**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -k "contest or stage1 or proportion" -q`
Expected: FAIL — `NotImplementedError` / `AttributeError: two_proportion_z`.

- [ ] **Step 3: Implement `contest_hit`, `control_entries`, `two_proportion_z`, `stage1`**

```python
def contest_hit(bars, i, side, *, mult=1.0):
    """+1 (reversal) if the fade direction moves `mult*R` first, 0.0 if adverse first,
    NaN if unresolved by the trading-day end. On a bar spanning both, adverse books first."""
    n = len(bars)
    o, h, l = (bars[x].to_numpy(float) for x in ("open", "high", "low"))
    atr = bars["atr300"].to_numpy(float)
    if i >= n or not np.isfinite(atr[i]) or atr[i] <= 0:
        return np.nan
    fill = o[i]
    R = mult * RISK_ATR_MULT * atr[i]
    up, dn = fill + R, fill - R
    hi = min(int(_day_last_index(bars)[i]), n - 1)
    for j in range(i, hi + 1):
        if side > 0:
            if l[j] <= dn:
                return 0.0
            if h[j] >= up:
                return 1.0
        else:
            if h[j] >= up:
                return 0.0
            if l[j] <= dn:
                return 1.0
    return np.nan


def control_entries(bars, sweeps, pool_high, pool_low, *, stride=12):
    """Deterministic matched-control entries: same trading days as events; bars where no
    pool stands at t (pool_high/pool_low both NaN) AND not within one day of an event's
    sweep/confirm/entry; emit BOTH sides so the base rate is direction-symmetric. `stride`
    thins ~every 30 min for a comparable event count."""
    if sweeps.empty:
        return pd.DataFrame(columns=["entry_i", "side", "day"])
    n = len(bars)
    day = bars["trading_day"].to_numpy()
    bfe = bars["bar_from_end"].to_numpy()
    event_days = set(sweeps["day"])
    blocked = set()
    for r in sweeps.itertuples():
        blocked.update(range(max(0, r.sweep_i), min(n, r.entry_i + 1)))
    rows = []
    for t in range(1, n - 1):
        if day[t] not in event_days or t in blocked:
            continue
        if np.isfinite(pool_high[t]) or np.isfinite(pool_low[t]):
            continue
        if bfe[t] < config.FLAT_BUFFER_BARS:
            continue
        if t % stride != 0:
            continue
        for s in (1.0, -1.0):
            rows.append({"entry_i": t, "side": s, "day": day[t]})
    return pd.DataFrame(rows, columns=["entry_i", "side", "day"])


def two_proportion_z(p1, n1, p2, n2):
    """Signed z for (p1 - p2); NaN on any empty/no-variance group."""
    if not (n1 > 0 and n2 > 0) or not (p1 == p1 and p2 == p2):
        return np.nan
    p = (p1 * n1 + p2 * n2) / (n1 + n2)
    if p in (0.0, 1.0):
        return np.nan
    se = float(np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2)))
    return (p1 - p2) / se if se > 0 else np.nan


def stage1(bars, sweeps, control):
    """Reversal rate on sweep events (their own fade side) vs the matched-control base rate
    (both sides pooled). Pre-registered gate: p_event > p_base and one-sided z >= 2.0."""
    ev = [contest_hit(bars, int(r.entry_i), float(r.side)) for r in sweeps.itertuples()]
    ev = [x for x in ev if x == x]
    cb = [contest_hit(bars, int(r.entry_i), float(r.side)) for r in control.itertuples()]
    cb = [x for x in cb if x == x]
    p_event = float(np.mean(ev)) if ev else np.nan
    p_base = float(np.mean(cb)) if cb else np.nan
    z = two_proportion_z(p_event, len(ev), p_base, len(cb))
    passed = bool(p_event == p_event and p_base == p_base and p_event > p_base and z == z and z >= 2.0)
    return {"p_event": p_event, "n_event": len(ev), "p_base": p_base,
            "n_base": len(cb), "z": z, "passed": passed}
```

- [ ] **Step 4: Run, verify pass**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -k "contest or stage1 or proportion" -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/ict_liquidity_sweep_study.py tests/test_ict_liquidity_sweep_study.py
git commit -m "feat(ict-sweep): stage-1 first-touch reversal vs deterministic base-rate control"
```

---

## Task 6: Verdict orchestration (`run`, `summarize`)

Implements spec §4 (grid + C1 + C2 + walk-forward + DSR + Stage-1 gate) with a **derived** verdict. Test §7.12.

**Files:**
- Modify: `scripts/ict_liquidity_sweep_study.py`
- Test: `tests/test_ict_liquidity_sweep_study.py`

- [ ] **Step 1: Write the failing test**

```python
def test_verdict_is_false_when_any_gate_fails(monkeypatch):
    # Force a Stage-1 failure and confirm supported is False with a named reason.
    import numpy as np
    bars, _ = make_frame_with_two_equal_highs()
    bars = ict.prep(bars)
    out = ict.run(bars=bars)
    assert "supported" in out["verdict"] and "reasons" in out["verdict"]
    assert out["verdict"]["supported"] is False          # no real edge on a synthetic flat frame
```

- [ ] **Step 2: Run, verify fail**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -k verdict -q`
Expected: FAIL — `NotImplementedError`.

- [ ] **Step 3: Implement `summarize` and `run`**

```python
def summarize(trades: pd.DataFrame, *, tag: str) -> dict:
    n = int(len(trades))
    if n == 0:
        return {"tag": tag, "n_trades": 0, "ev_net_bps": np.nan, "hit_rate": np.nan,
                "avg_r_multiple": np.nan, "median_hold_bars": np.nan}
    tgt = trades["exit_reason"] == "target"
    return {"tag": tag, "n_trades": n,
            "ev_net_bps": round(float(trades["ret_net"].mean()) * 1e4, 2),
            "hit_rate": round(float(tgt.mean()), 3),
            "avg_r_multiple": round(float(trades["r_multiple"].mean()), 3),
            "median_hold_bars": float(trades["hold_bars"].median())}


def run(bars: pd.DataFrame | None = None, cost_mult: float = 1.0) -> dict:
    """Prep -> pools -> sweeps + control -> Stage 1 -> Stage-2 grid (k in K_GRID), C1 join,
    C2 control book, 2x cost stress, walk-forward sign consistency, Deflated Sharpe, and the
    derived all-clauses verdict (Stage-1 gate is required)."""
    if bars is None:
        bars = load_frames()
    if "atr300" not in bars.columns:
        bars = prep(bars)
    pool_high, pool_low = find_pools(bars)
    sweeps = find_sweeps(bars, pool_high, pool_low)
    control = control_entries(bars, sweeps, pool_high, pool_low)
    s1 = stage1(bars, sweeps, control)

    def variant(ev, k, direction, mult, count=True):
        tr = walk_sweep_trades(bars, ev, k=k, direction=direction, cost_mult=mult)
        if count:
            config.TRIALS += 1
        return tr, summarize(tr, tag=f"{'fade' if direction=='fade' else 'join'}/k{k:g}")

    primary = sweeps[sweeps["side"].notna()] if not sweeps.empty else sweeps
    trP, sP = variant(primary, 2.0, "fade", cost_mult)                 # PRIMARY
    _, s3 = variant(primary, 3.0, "fade", cost_mult)
    _, s_join = variant(primary, 2.0, "join", cost_mult)               # C1 inversion
    ctrl_tr, s_ctrl = variant(control, 2.0, "fade", cost_mult)         # C2 base-rate book
    _, s_stress = variant(primary, 2.0, "fade", cost_mult * config.COST_STRESS_MULT, count=False)

    wfrac, wfolds = fold_sign_consistency(bars, trP) if len(trP) else (np.nan, 0)
    dsr = deflated_strategy_sharpe(trP) if len(trP) else {"dsr": np.nan}

    def _gt(a, b):
        return (a == a) and (b == b) and (a > b)

    reasons = []
    if not s1["passed"]:
        reasons.append(f"stage1 reversal rate {s1['p_event']} vs base {s1['p_base']} z={s1['z']}")
    if not (sP["ev_net_bps"] == sP["ev_net_bps"] and sP["ev_net_bps"] > 0):
        reasons.append(f"primary EV not positive: {sP['ev_net_bps']} bps")
    if not (s_stress["ev_net_bps"] == s_stress["ev_net_bps"] and s_stress["ev_net_bps"] > 0):
        reasons.append(f"EV not positive at {config.COST_STRESS_MULT}x cost: {s_stress['ev_net_bps']} bps")
    if not _gt(sP["ev_net_bps"], s_join["ev_net_bps"]):
        reasons.append("fade does not beat continuation (C1)")
    if not _gt(sP["ev_net_bps"], s_ctrl["ev_net_bps"]):
        reasons.append("fade does not beat base-rate control book (C2)")
    if not (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY):
        reasons.append(f"fold sign consistency {wfrac} < {config.STABILITY_MIN_SIGN_CONSISTENCY}")
    if not (dsr.get("dsr") == dsr.get("dsr") and dsr["dsr"] > 0.5):
        reasons.append(f"deflated Sharpe {dsr.get('dsr')} <= 0.5")
    supported = (not reasons) and sP["n_trades"] > 0
    verdict = {"supported": bool(supported), "reasons": reasons, "stage1": s1,
               "fold_sign_consistency": wfrac, "n_folds": wfolds, "dsr": dsr,
               "n_trials": config.TRIALS}

    grid = pd.DataFrame([sP, s3])
    controls = pd.DataFrame([sP, s_join, s_ctrl])
    per_side = (pd.DataFrame([summarize(trP[trP["side"] == sd],
                          tag=f"primary/{'long' if sd > 0 else 'short'}") for sd in (1.0, -1.0)])
                if len(trP) else pd.DataFrame([sP]))
    return {"grid": grid, "controls": controls, "per_side": per_side, "stage1": s1,
            "trades": trP, "sweeps": sweeps, "verdict": verdict}
```

- [ ] **Step 4: Run, verify pass**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -k verdict -q`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/ict_liquidity_sweep_study.py tests/test_ict_liquidity_sweep_study.py
git commit -m "feat(ict-sweep): stage-2 grid, controls, derived all-clauses verdict"
```

---

## Task 7: Report + CLI + no-lookahead test

**Files:**
- Modify: `scripts/ict_liquidity_sweep_study.py`
- Test: `tests/test_ict_liquidity_sweep_study.py`

- [ ] **Step 1: Write the failing no-lookahead test**

```python
def test_no_lookahead_truncation():
    """Truncating the frame right after a resolved trade's exit leaves that trade unchanged."""
    import numpy as np, pandas as pd
    bars, ev = _single_event_frame(fill=100.0, atr=1.0)
    full = ict.walk_sweep_trades(bars, ev, k=2.0, direction="fade")
    cut = int(full.iloc[0]["exit_i"]) + 1
    tr = ict.walk_sweep_trades(bars.iloc[:cut].reset_index(drop=True), ev, k=2.0, direction="fade")
    pd.testing.assert_frame_equal(full.iloc[:1].reset_index(drop=True), tr)
```

- [ ] **Step 2: Run, verify** — if it fails on the `trade_side`/`side` reset-index alignment, that is a real bug to fix in Task 4 code (truncate-safe exit loop); otherwise PASS.

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -k lookahead -q`

- [ ] **Step 3: Add `_report` and `main`**

```python
def _report(out: dict) -> None:
    pd.set_option("display.width", 120)
    print("=" * 96)
    print("ICT LIQUIDITY-SWEEP REVERSAL  (fade equal-high/low sweep-reclaim, 3xATR(300) bracket, net of MGC cost)")
    print("=" * 96)
    s1 = out["stage1"]
    print(f"STAGE 1  reversal P(+1R before -1R): event={s1['p_event']} (n={s1['n_event']}) "
          f"vs base={s1['p_base']} (n={s1['n_base']})  z={s1['z']}  passed={s1['passed']}")
    print("\nstage-2 variant grid (primary = fade/k2):")
    print(out["grid"].to_string(index=False))
    print("\nmatched controls (primary geometry k2):")
    print(out["controls"].to_string(index=False))
    print("\nper-side (transparency only, not a gate):")
    print(out["per_side"].to_string(index=False))
    v = out["verdict"]
    print(f"\nVERDICT: supported = {v['supported']}")
    for r in v["reasons"]:
        print(f"  - failed: {r}")
    print(f"  fold EV sign-consistency {v['fold_sign_consistency']} over {v['n_folds']} folds")
    print(f"  deflated Sharpe {v['dsr']} at {v['n_trials']} trials")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cost-mult", type=float, default=1.0)
    a = ap.parse_args()
    _report(run(cost_mult=a.cost_mult))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the whole study test file**

Run: `.venv/bin/python -m pytest tests/test_ict_liquidity_sweep_study.py -q`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/ict_liquidity_sweep_study.py tests/test_ict_liquidity_sweep_study.py
git commit -m "feat(ict-sweep): report + CLI, no-lookahead truncation test"
```

---

## Task 8: Regression, real-data run, results doc

**Files:**
- Create: `docs/ict-liquidity-sweep-results.md`

- [ ] **Step 1: Full-suite regression (establish the real green baseline first)**

Run: `.venv/bin/python -m pytest -q -o addopts=""`
Expected: all pass (currently 337 passed, 1 skipped on this branch) plus the new study tests. No RL or feature regressions.

- [ ] **Step 2: Run the study on cached bars**

Run: `.venv/bin/python scripts/ict_liquidity_sweep_study.py`
Expected: prints Stage-1 line, grid, controls, per-side, derived verdict. Record the exact numbers.

- [ ] **Step 3: Write `docs/ict-liquidity-sweep-results.md`**

Mirror `docs/asia-breakout-fade-results.md`: a Setup table (from spec §1), a Results section with the
printed grid/controls tables pasted, per-side transparency, and a **Verdict** paragraph whose every
clause is restated from the printed numbers (never a hard-coded `supported`). State explicitly
whether the sweep reverses (Stage 1) and whether it is tradeable net of cost (Stage 2), and note
the trial count. A null is a valid, expected outcome given Gold's demonstrated continuation drift.

- [ ] **Step 4: Commit**

```bash
git add docs/ict-liquidity-sweep-results.md
git commit -m "docs(ict-sweep): liquidity-sweep study results (verdict derived from run)"
```

---

## Task 9: Generated notebook report (visual demo)

**Depends on Tasks 1–8 being complete and the cache being present** (`bars.parquet`) — the notebook
*executes the real study* and renders `run()` output. No fabricated numbers: if a figure disagrees
with the CLI, the study module changed, not the notebook. Mirrors the existing
`build_asia_poke_notebook.py` + `nb_build_asia_poke.py` pair and reuses `nb_lib.setup_cells()`
verbatim (imports, cache-verify gate, `bars` load) — `nb_lib.py` is **not** edited.

**Files:**
- Create: `scripts/nb_build_ict_sweep.py` (cell builder)
- Create: `scripts/build_ict_sweep_notebook.py` (assembler)
- Create (generated): `notebooks/04_ict_liquidity_sweep.ipynb`

- [ ] **Step 1: Write the cell builder** `scripts/nb_build_ict_sweep.py`

```python
"""ICT liquidity-sweep study notebook cells (XAUUSD M5).

Visual demo report companion to ../scripts/ict_liquidity_sweep_study.py. Unlike the descriptive
asia-poke notebook, this is a **gated two-stage** study, so the notebook renders the verdict
machinery itself: the Stage-1 reversal-vs-base-rate contest, the Stage-2 EV grid + matched controls,
one representative traded day, and the fully derived verdict. Every figure is driven from
ICT.run(bars) so the notebook cannot disagree with the CLI checker. Matplotlib only (no plotly).
"""
from nb_lib import md, code


def ict_sweep_cells():
    return [
        md("""## §A Hypothesis & posture

**Hypothesis:** when price *pierces* an equal-high/low liquidity pool (built from confirmed swing
pivots) and **reclaims** back inside within two bars (a stop-hunt / false break), it **reverses** —
fading the sweep has positive expected value net of MGC cost.

This is the **opposite direction** to the completed Asia-fade / continuation studies (which found
gold *continues*), reusing the **same risk engine** (1R = 3×ATR(300), same cost model).

**Posture: a gated falsification test.** Stage 1 checks the mechanism (reversal rate vs a
deterministic base rate); Stage 2 checks tradability (EV grid behind inversion + placebo +
walk-forward + Deflated Sharpe). A clean **null is a valid, publishable outcome**. Every number
below is read from `run()` — none is typed in.
"""),
        code('''# one implementation shared with the CLI checker: load the study module by path.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("ict_sweep", ROOT / "scripts" / "ict_liquidity_sweep_study.py")
ICT = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(ICT)

out = ICT.run(bars=bars)          # prep -> pools -> sweeps+control -> stage1 -> stage2 -> verdict
v = out["verdict"]
print(f"sweep events = {len(out['sweeps']):>4}   trades resolved = {len(out['trades']):>4}"
      f"   trials counted = {v['n_trials']}")
print(f"VERDICT supported = {v['supported']}")
for _r in v["reasons"]:
    print("  - failed: " + _r)'''),

        md("""## §B Stage 1 — does the sweep actually reverse? (mechanism vs base rate)

A threshold-free **first-touch contest** on 1R: for each event (and each matched-control bar) did
price reach **+1R favourable** (reversal) before **−1R adverse**? The event reversal rate is compared
against an **unconditional base rate** measured on same-day, non-event, no-standing-pool bars — a
plain comparison, **not** a Monte-Carlo. Pre-registered gate: `p_event > p_base` **and** one-sided
`z >= 2.0`.
"""),
        code('''s1 = out["stage1"]
_vals = [s1["p_base"], s1["p_event"]]
fig, ax = plt.subplots(figsize=(6.5, 4))
_b = ax.bar(["base rate\\n(matched control)", "sweep-fade\\n(events)"],
            [x if x == x else 0.0 for x in _vals], color=["#9ca3af", "#2563eb"])
for _r, val in zip(_b, _vals):
    ax.text(_r.get_x() + _r.get_width() / 2, val, f"{val:.1%}" if val == val else "n/a",
            ha="center", va="bottom", fontsize=11)
ax.set_ylim(0, 1.0); ax.set_ylabel("P(+1R before -1R)")
ax.set_title(f"Stage 1: reversal rate  (z={s1['z']:.2f}, passed={s1['passed']})")
plt.tight_layout(); plt.show()
print(f"p_event={s1['p_event']} (n={s1['n_event']})   p_base={s1['p_base']} (n={s1['n_base']})"
      f"   z={s1['z']}   gate_passed={s1['passed']}")'''),

        md("""## §C Stage 2 — is it tradable net of cost? (grid + matched controls)

Primary cell = **fade, k=2, both sides, 1x cost**. Every scored variant incremented
`config.TRIALS` (the 2x cost stress is scored but not counted). Controls: **C1** inversion (fade
must beat the join/continuation) and **C2** placebo (fade must beat the base-rate control book).
"""),
        code('''print("stage-2 grid (k=2 primary, k=3):")
print(out["grid"].to_string(index=False))
print("\\nmatched controls (geometry k=2): fade vs join (C1) vs base-rate book (C2):")
print(out["controls"].to_string(index=False))
print("\\nper-side transparency (reported, not a gate):")
print(out["per_side"].to_string(index=False))'''),
        code('''g = out["grid"]
fig, ax = plt.subplots(figsize=(7, 4))
_b = ax.bar(list(g["tag"]), g["ev_net_bps"].fillna(0), color=["#1e3a8a", "#3b82f6"])
ax.bar_label(_b, fmt="%.1f", fontsize=9, padding=2)
ax.axhline(0, color="#6b7280", lw=1)
ax.set_ylabel("EV net of cost (bps)"); ax.set_title("Stage 2: net EV by reward multiple")
plt.tight_layout(); plt.show()'''),

        md("""## §D One traded day, drawn on the bars

A representative event (largest |R|): the frozen entry/stop/target bracket and the exit, over the
local price action. Illustrative of the **geometry** only — the statistics live in §B-§C.
"""),
        code('''tr = out["trades"]
if len(tr):
    row = tr.loc[tr["r_multiple"].abs().idxmax()]
    lo = max(0, int(row["entry_i"]) - 10); hi = min(len(bars), int(row["exit_i"]) + 5)
    seg = bars.iloc[lo:hi]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(seg.index, seg["high"], color="#9ca3af", lw=0.8, label="high")
    ax.plot(seg.index, seg["low"], color="#9ca3af", lw=0.8, label="low")
    ax.plot(seg.index, seg["close"], color="#111827", lw=1.2, label="close")
    ax.axhline(row["entry_px"], color="#2563eb", ls="--", lw=1, label=f"entry {row['entry_px']:.2f}")
    ax.axhline(row["stop_px"], color="#b3261e", ls=":", lw=1.2, label=f"stop {row['stop_px']:.2f}")
    ax.axhline(row["target_px"], color="#047857", ls=":", lw=1.2, label=f"target {row['target_px']:.2f}")
    ax.scatter([seg.index[int(row["entry_i"]) - lo]], [row["entry_px"]], marker="^", s=90,
               color="#2563eb", zorder=5, label=f"{'long' if row['trade_side'] > 0 else 'short'}")
    ax.scatter([seg.index[int(row["exit_i"]) - lo]], [row["exit_px"]], marker="o", s=80,
               color={"target": "#047857", "stop": "#b3261e"}.get(row["exit_reason"], "#6b7280"),
               zorder=5, label=f"exit ({row['exit_reason']})")
    ax.set_title(f"Representative fade: {row['exit_reason']}, R={row['r_multiple']:.2f}, "
                 f"hold={int(row['hold_bars'])} bars")
    ax.legend(fontsize=8, ncol=2, loc="best"); plt.tight_layout(); plt.show()
else:
    print("no trades resolved on this sample - nothing to draw (a null is expected).")'''),

        md("""## §E Robustness & derived verdict

Walk-forward EV sign consistency across purged folds, Deflated Sharpe at the honest trial count,
then the **fully derived** verdict (`supported` + every failing clause named). This paragraph is
read from `run()`, never asserted by hand.
"""),
        code('''print(f"walk-forward EV sign consistency: {v['fold_sign_consistency']} over {v['n_folds']} folds "
      f"(gate >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
print(f"deflated strategy Sharpe: {v['dsr']}")
print(f"\\nVERDICT supported = {v['supported']}")
print("all clauses passed" if not v["reasons"] else "failing clauses:")
for _r in v["reasons"]:
    print("  - " + _r)
print(f"\\nconfig.TRIALS after this run = {v['n_trials']}. "
      "A null is an acceptable outcome given gold's demonstrated continuation drift.")'''),
    ]
```

- [ ] **Step 2: Write the assembler** `scripts/build_ict_sweep_notebook.py`

```python
"""Assemble, syntax-check, (optionally) execute the ICT liquidity-sweep study notebook.

Reuses `nb_lib.setup_cells()` verbatim so the import surface and cache-verify gate are
byte-identical to the main report; only the title cell differs. Study content comes from
`nb_build_ict_sweep.ict_sweep_cells()`, which drives every figure from
`scripts/ict_liquidity_sweep_study.py` loaded by path.

Usage:
    .venv/bin/python scripts/build_ict_sweep_notebook.py            # assemble + compile-check
    .venv/bin/python scripts/build_ict_sweep_notebook.py --execute  # then nbconvert in place
"""
import argparse
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import nbformat as nbf  # noqa: E402
import nb_lib  # noqa: E402
from nb_build_ict_sweep import ict_sweep_cells  # noqa: E402

ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT = ROOT / "notebooks" / "04_ict_liquidity_sweep.ipynb"

TITLE = """# ICT Liquidity-Sweep Reversal (XAUUSD M5)

Visual demo report for [`../scripts/ict_liquidity_sweep_study.py`](../scripts/ict_liquidity_sweep_study.py).
It fades a sweep-and-reclaim of an equal-high/low liquidity pool and asks a **gated** question:
does the false break reverse (Stage 1) and is the fade tradeable net of MGC cost (Stage 2)? Unlike
the descriptive asia-poke notebook, this one renders the verdict machinery itself (Stage-1 contest,
Stage-2 grid + controls, a traded-day illustration, derived verdict). Shares the main report's setup
cells, so `bars` is defined identically here and in the report.
"""


def assemble():
    cells = list(nb_lib.setup_cells())
    cells[0] = nb_lib.md(TITLE)          # same surface, notebook-specific header
    cells += ict_sweep_cells()
    return cells


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--execute", action="store_true",
                    help="run nbconvert --execute --inplace after assembling")
    ap.add_argument("--timeout", type=int, default=900)
    a = ap.parse_args()

    cells = assemble()
    bad = nb_lib.check(cells)
    if bad:
        print("COMPILE ERRORS in code cells (fix before executing):")
        for b in bad:
            print("  " + b)
        return 1

    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nb.metadata["language_info"] = {"name": "python"}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(nb, str(OUT))

    n_code = sum(c.cell_type == "code" for c in cells)
    n_md = sum(c.cell_type == "markdown" for c in cells)
    print(f"wrote {OUT}  ({n_md} markdown + {n_code} code cells, all compile clean)")

    if a.execute:
        import subprocess
        cmd = [sys.executable, "-m", "nbconvert", "--to", "notebook", "--execute", "--inplace",
               str(OUT), f"--ExecutePreprocessor.timeout={a.timeout}"]
        print("executing:", " ".join(cmd))
        return subprocess.call(cmd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 3: Assemble + compile-check (no kernel yet)**

Run: `.venv/bin/python scripts/build_ict_sweep_notebook.py`
Expected: `wrote .../notebooks/04_ict_liquidity_sweep.ipynb  (N markdown + M code cells, all compile clean)`. Any `COMPILE ERRORS` must be fixed before executing.

- [ ] **Step 4: Execute in place on the real cached bars**

Run: `.venv/bin/python scripts/build_ict_sweep_notebook.py --execute`
Expected: exit code 0, notebook re-saved with cell outputs (charts + `run()` numbers). This is the demo — numbers come from the executed study, so the notebook and the §8 CLI run must match exactly.

- [ ] **Step 5: Commit**

```bash
git add scripts/nb_build_ict_sweep.py scripts/build_ict_sweep_notebook.py notebooks/04_ict_liquidity_sweep.ipynb
git commit -m "docs(ict-sweep): generated notebook demo report (builder + assembler, executed)"
```

---

## Self-Review (run before executing)

- **Spec coverage:** §1 pools→Task 2; trigger/entry/one-per-day→Task 3; §1/§2 bracket + §4 C1→Task 4; §3 Stage-1 + base rate→Task 5; §4 grid/C2/walk-forward/DSR/verdict→Task 6; §8 report→Task 7; results→Task 8; §5/§8 notebook demo→Task 9. All spec sections map to a task.
- **Placeholders:** no TBDs; every code step is complete.
- **Type consistency:** `find_pools` returns `(pool_high, pool_low)` arrays used by `find_sweeps`; events carry `entry_i/side`; `walk_sweep_trades` and `contest_hit` both key on `entry_i`/`side` and `atr300`; `run` returns `verdict` with `supported`+`reasons` used by `_report` and asserted by tests. Shared helpers are imported, not modified — no re-run of the Asia studies required (per `project_architecture` + prior `task_experience` lessons).

## Execution Handoff

Plan complete and saved. Two execution options:
1. **Subagent-Driven (recommended)** — fresh subagent per task, review between tasks.
2. **Inline Execution** — execute tasks here with checkpoints.
