# Asia Prior-Day Break Continuation (3×ATR(300) bracket) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a path-aware event study that trades *with* the Asia close-beyond of the prior trading day's high/low, risking a fixed `1R = 3×ATR(300)` for a 2R/3R target, and gate any edge claim behind a geometry-mirrored fade control, a non-Asia placebo, purged walk-forward and Deflated Sharpe.

**Architecture:** A single owner script `scripts/asia_break_continuation_study.py` that reuses the fade study's causal trigger (`find_breakouts`) and evaluation helpers, adds a `3×ATR(300)` fixed-bracket walker with two holding modes (`run` across day boundaries, `session` flat at session end), and a `run()` that scores a pre-registered primary (Mode A / 2R) plus 3 sensitivity combos and 2 controls. Statistics are returned as DataFrames so a notebook can render them unchanged.

**Tech Stack:** Python 3.13, pandas, numpy; `alpharesearch.{config, market_structure, evaluation}`; pytest. Windows PowerShell (use `;` not `&&`).

**Spec:** `docs/superpowers/specs/2026-12-03-asia-break-continuation-design.md`

---

## File Structure

- **Create** `scripts/asia_break_continuation_study.py` — the single owner (helpers, walker, summarize, run, report, CLI).
- **Create** `tests/test_asia_break_continuation.py` — unit tests on synthetic frames (no full-cache dependency).
- **Reuse (import, do not copy)** from `scripts/asia_breakout_fade_study.py`: `load_frames`, `add_prev_day_levels`, `add_ema100`, `find_breakouts`, `fold_sign_consistency`, `deflated_strategy_sharpe`.
- **Optional (Task 7)** add a §H to `notebooks/03_asia_poke_london_sweep.ipynb` via `scripts/nb_build_asia_poke.py`.

Key config constants (already present, do not redefine): `config.COST_PER_SIDE` ($0.19/oz), `config.COST_STRESS_MULT` (2.0), `config.FLAT_BUFFER_BARS` (6), `config.BARS_PER_DAY` (276), `config.STABILITY_MIN_SIGN_CONSISTENCY` (0.60), `config.TRIALS` (mutable counter).

---

## Task 1: Module scaffold + `add_atr300` + `_session_end_index`

**Files:**
- Create: `scripts/asia_break_continuation_study.py`
- Test: `tests/test_asia_break_continuation.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_asia_break_continuation.py
import numpy as np
import pandas as pd
import importlib.util as ilu
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
spec = ilu.spec_from_file_location(
    "asia_break_continuation_study",
    ROOT / "scripts" / "asia_break_continuation_study.py")
AC = ilu.module_from_spec(spec)
spec.loader.exec_module(AC)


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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_asia_break_continuation.py -v`
Expected: FAIL — `ModuleNotFoundError`/`FileNotFoundError` (module not created yet) or `AttributeError: add_atr300`.

- [ ] **Step 3: Write the module scaffold**

```python
# scripts/asia_break_continuation_study.py
"""Asia prior-day break CONTINUATION — fixed 3xATR(300) risk bracket event study (XAUUSD M5).

Spec: docs/superpowers/specs/2026-12-03-asia-break-continuation-design.md

Join the Asia close-beyond of the prior trading day's high (long) / low (short), risk a
frozen 1R = 3xATR(300), target k*R (k in {2,3}), two holding modes (run across day
boundaries; flat at session end). Gated behind a geometry-mirrored fade control (C1) and a
non-Asia placebo (C2), purged walk-forward sign consistency and Deflated Sharpe.
Reuses the fade study's causal trigger and evaluation helpers; returns DataFrames.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for p in (str(ROOT), str(ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from alpharesearch import config                 # noqa: E402
from alpharesearch import market_structure as M  # noqa: E402
from asia_breakout_fade_study import (           # noqa: E402
    load_frames, add_prev_day_levels, add_ema100, find_breakouts,
    fold_sign_consistency, deflated_strategy_sharpe,
)

ATR_N = 300
RISK_ATR_MULT = 3.0
K_GRID = (2.0, 3.0)


def add_atr300(bars: pd.DataFrame, n: int = ATR_N) -> pd.DataFrame:
    """Wilder ATR(n) on M5 (default 300). min_periods=n so the first n-1 bars are NaN."""
    out = bars.copy()
    out["atr300"] = M.atr(out, n)
    return out


def _session_end_index(bars: pd.DataFrame) -> np.ndarray:
    """For each bar, the positional index of the LAST bar of its own (trading_day,
    session) group. Used by the 'session' holding mode to flat at the session end."""
    sess = bars["session"].astype(str).to_numpy()
    day = bars["trading_day"].to_numpy()
    n = len(bars)
    last: dict = {}
    for i in range(n):
        last[(day[i], sess[i])] = i
    return np.array([last[(day[i], sess[i])] for i in range(n)], dtype=np.int64)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_asia_break_continuation.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/asia_break_continuation_study.py tests/test_asia_break_continuation.py
git commit -m "feat(study): continuation study scaffold (add_atr300, session-end index)"
```

---

## Task 2: `walk_continuation_trades` — join side, Mode A (run), fixed bracket

**Files:**
- Modify: `scripts/asia_break_continuation_study.py` (append `walk_continuation_trades`)
- Test: `tests/test_asia_break_continuation.py`

- [ ] **Step 1: Write the failing tests**

```python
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
    # entry bar (index 2) spans both stop (fill-3) and target (fill+6): force a wide bar
    fill = b["open"].iloc[2]
    b.loc[b.index[2], "low"] = fill - 4.0
    b.loc[b.index[2], "high"] = fill + 7.0
    brk = find_breakouts(b, session="asia")
    tr = AC.walk_continuation_trades(b, brk, k=2.0, hold="run", direction="join")
    assert tr.iloc[0]["exit_reason"] == "stop"      # loss booked, not the target


def test_warmup_nan_atr_no_trade():
    b = _one_breakout_frame()
    b.loc[b.index[2], "atr300"] = np.nan            # entry bar ATR NaN
    brk = find_breakouts(b, session="asia")
    tr = AC.walk_continuation_trades(b, brk, k=2.0, hold="run", direction="join")
    assert len(tr) == 0
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `.venv\Scripts\python.exe -m pytest tests/test_asia_break_continuation.py -k "join or stop or warmup" -v`
Expected: FAIL — `AttributeError: module ... has no attribute 'walk_continuation_trades'`.

- [ ] **Step 3: Implement the walker**

```python
def walk_continuation_trades(bars: pd.DataFrame, breakouts: pd.DataFrame, *,
                             k: float, hold: str, direction: str = "join",
                             session: str = "asia", cost_mult: float = 1.0) -> pd.DataFrame:
    """Resolve each trigger to one fixed-bracket round trip.

    k       : target multiple of 1R (2.0 or 3.0).
    hold    : 'run' (hold across day boundaries, cap BARS_PER_DAY bars) or
              'session' (flat at the entry bar's own session end).
    direction: 'join' trades WITH the break (continuation); 'fade' trades against it (C1).
              Because the bracket is symmetric (stop = fill - side*risk), flipping `side`
              mirrors the geometry automatically — no separate stop branch.

    Worst-case: stop checked before target on every bar. Entry at open[t+1].
    """
    if hold not in ("run", "session"):
        raise ValueError("hold must be 'run' or 'session'")
    if direction not in ("join", "fade"):
        raise ValueError("direction must be 'join' or 'fade'")
    b = bars
    n = len(b)
    o, h, l, c = (b[col].to_numpy(float) for col in ("open", "high", "low", "close"))
    atr = b["atr300"].to_numpy(float)
    bfe = b["bar_from_end"].to_numpy()
    sess = b["session"].astype(str).to_numpy()
    cps = config.COST_PER_SIDE * cost_mult
    sess_end = _session_end_index(b)

    trades = []
    for r in breakouts.itertuples():
        bi = int(r.brk_i)
        fade_side = float(r.side)                       # find_breakouts stores the FADE side
        side = -fade_side if direction == "join" else fade_side
        ei = bi + 1
        if ei >= n or not np.isfinite(atr[ei]):         # warm-up / out of range
            continue
        if hold == "session":
            if sess[ei] != sess[bi] or bfe[ei] < config.FLAT_BUFFER_BARS:
                continue                                # cannot flat at a session end
            hi = int(sess_end[ei])
        else:                                           # run
            hi = min(n - 1, ei + config.BARS_PER_DAY)
        fill = o[ei]
        risk = RISK_ATR_MULT * atr[ei]
        if not np.isfinite(fill) or risk <= 0:
            continue
        stop = fill - side * risk
        target = fill + side * k * risk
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
        if exit_i is None:                              # bracket never resolved -> time exit
            exit_i, exit_px, reason = hi, c[hi], "flat_close"
        gross = side * float(np.log(exit_px / fill))
        cost = cps / fill + cps / exit_px
        r_mult = (side * (exit_px - fill) - 2 * cps) / risk
        trades.append({"brk_i": bi, "entry_i": ei, "side": side, "entry_px": fill,
                       "stop_px": stop, "target_px": target, "exit_i": exit_i,
                       "exit_px": float(exit_px), "exit_reason": reason,
                       "hold_bars": exit_i - ei, "ret_net": gross - cost, "r_multiple": r_mult})
    cols = ["brk_i", "entry_i", "side", "entry_px", "stop_px", "target_px", "exit_i",
            "exit_px", "exit_reason", "hold_bars", "ret_net", "r_multiple"]
    return pd.DataFrame(trades, columns=cols)
```

Add the import at the top of the test file: `from asia_breakout_fade_study import find_breakouts` (via the same `ilu` load — simplest is to import it from the loaded `AC` module: `find_breakouts = AC.find_breakouts`).

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_asia_break_continuation.py -k "join or stop or warmup" -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add scripts/asia_break_continuation_study.py tests/test_asia_break_continuation.py
git commit -m "feat(study): continuation walker — join side, Mode A run, fixed 3xATR bracket"
```

---

## Task 3: Mode B (session flat) + fade direction (C1 geometry mirror)

**Files:**
- Modify: `scripts/asia_break_continuation_study.py` (walker already branches on `hold`/`direction`; add nothing new to signature — this task adds coverage)
- Test: `tests/test_asia_break_continuation.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_mode_b_flat_at_session_end():
    b = _one_breakout_frame()
    # keep price inside the bracket (high 101 / low 99 vs stop 97 / target 106) so only
    # the time exit can fire; entry bar 2 is 'asia', its session end is index 5.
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
    # fade SHORT of an up-break: stop sits ABOVE entry (loss side), target BELOW
    f = fade.iloc[0]
    assert f["stop_px"] > f["entry_px"] and f["target_px"] < f["entry_px"]
```

- [ ] **Step 2: Run tests to verify they fail or pass**

Run: `.venv\Scripts\python.exe -m pytest tests/test_asia_break_continuation.py -k "mode_b or fade" -v`
Expected: `test_fade_side_flips_and_mirrors_stop` should already pass (walker supports `direction`); `test_mode_b_flat_at_session_end` passes if the `hold="session"` branch is correct. If both pass, this task is a coverage-only task — still commit the tests. If a branch is missing, fix the walker to match Task 2 Step 3.

- [ ] **Step 3: Run the full file to confirm green**

Run: `.venv\Scripts\python.exe -m pytest tests/test_asia_break_continuation.py -v`
Expected: PASS (all tests so far).

- [ ] **Step 4: Commit**

```bash
git add tests/test_asia_break_continuation.py
git commit -m "test(study): cover Mode B session-flat and fade geometry mirror"
```

---

## Task 4: `summarize()`

**Files:**
- Modify: `scripts/asia_break_continuation_study.py`
- Test: `tests/test_asia_break_continuation.py`

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_asia_break_continuation.py -k summarize -v`
Expected: FAIL — `AttributeError: summarize`.

- [ ] **Step 3: Implement `summarize`**

```python
def summarize(trades: pd.DataFrame, *, tag: str) -> dict:
    """Headline row for one scored variant. Empty -> n_trades=0, NaNs elsewhere."""
    n = int(len(trades))
    if n == 0:
        return {"tag": tag, "n_trades": 0, "ev_net_bps": np.nan, "hit_rate": np.nan,
                "avg_r_multiple": np.nan, "median_hold_bars": np.nan,
                "eod_or_flat_share": np.nan}
    tgt = trades["exit_reason"] == "target"
    flat = trades["exit_reason"] == "flat_close"
    return {"tag": tag, "n_trades": n,
            "ev_net_bps": round(float(trades["ret_net"].mean()) * 1e4, 2),
            "hit_rate": round(float(tgt.mean()), 3),
            "avg_r_multiple": round(float(trades["r_multiple"].mean()), 3),
            "median_hold_bars": float(trades["hold_bars"].median()),
            "eod_or_flat_share": round(float(flat.mean()), 3)}
```

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\python.exe -m pytest tests/test_asia_break_continuation.py -k summarize -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/asia_break_continuation_study.py tests/test_asia_break_continuation.py
git commit -m "feat(study): summarize() with hold/flat diagnostics"
```

---

## Task 5: `run()` — grid, controls, verdict, trial accounting

**Files:**
- Modify: `scripts/asia_break_continuation_study.py`
- Test: `tests/test_asia_break_continuation.py`

- [ ] **Step 1: Write the failing test**

```python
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
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests/test_asia_break_continuation.py -k run -v`
Expected: FAIL — `AttributeError: run`.

- [ ] **Step 3: Implement `run`**

```python
def run(bars: pd.DataFrame | None = None, cost_mult: float = 1.0) -> dict:
    """Pre-registered primary (Mode A / 2R join) + 3 sensitivity combos + C1 fade +
    C2 non-Asia placebo, a 2x cost stress, walk-forward sign consistency, Deflated
    Sharpe, and the §6 all-clauses verdict on the primary book."""
    if bars is None:
        bars = add_atr300(add_ema100(add_prev_day_levels(load_frames())))
    elif "atr300" not in bars.columns:
        bars = add_atr300(add_ema100(add_prev_day_levels(bars)))
    brk_asia = find_breakouts(bars, session="asia")
    brk_non = find_breakouts(bars, session="nonasia")

    def variant(k, hold, direction, sess, mult, count=True):
        bk = brk_asia if sess == "asia" else brk_non
        tr = AC_walk(bars, bk, k=k, hold=hold, direction=direction, session=sess, cost_mult=mult)
        if count:
            config.TRIALS += 1
        return tr, summarize(tr, tag=f"{sess}/{direction}/k{k:g}/{hold}")

    AC_walk = walk_continuation_trades
    tr_A2, s_A2 = variant(2.0, "run", "join", "asia", cost_mult)          # PRIMARY
    _, s_A3 = variant(3.0, "run", "join", "asia", cost_mult)
    _, s_S2 = variant(2.0, "session", "join", "asia", cost_mult)
    _, s_S3 = variant(3.0, "session", "join", "asia", cost_mult)
    _, s_c1 = variant(2.0, "run", "fade", "asia", cost_mult)              # C1
    _, s_c2 = variant(2.0, "run", "join", "nonasia", cost_mult)           # C2
    _, s_h2 = variant(2.0, "run", "join", "asia",
                      cost_mult * config.COST_STRESS_MULT, count=False)   # stress

    grid = pd.DataFrame([s_A2, s_A3, s_S2, s_S3])
    controls = pd.DataFrame([s_A2, s_c1, s_c2])
    per_side = (pd.DataFrame([summarize(tr_A2[tr_A2["side"] == sd],
                          tag=f"primary/{'long' if sd > 0 else 'short'}") for sd in (1, -1)])
                if len(tr_A2) else pd.DataFrame([s_A2]))

    wfrac, wfolds = fold_sign_consistency(bars, tr_A2)
    dsr = deflated_strategy_sharpe(tr_A2)

    def _gt(a, b):
        return (a == a) and (b == b) and (a > b)

    passed = bool(
        s_A2["n_trades"] > 0 and s_c1["n_trades"] > 0 and s_c2["n_trades"] > 0
        and (s_A2["ev_net_bps"] == s_A2["ev_net_bps"] and s_A2["ev_net_bps"] > 0)
        and (s_h2["ev_net_bps"] == s_h2["ev_net_bps"] and s_h2["ev_net_bps"] > 0)
        and _gt(s_A2["ev_net_bps"], s_c1["ev_net_bps"])
        and _gt(s_A2["ev_net_bps"], s_c2["ev_net_bps"])
        and (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY)
        and (dsr["dsr"] == dsr["dsr"] and dsr["dsr"] > 0.5))
    verdict = {"supported": passed, "fold_sign_consistency": wfrac, "n_folds": wfolds,
               "dsr": dsr, "ev_stressed_bps": s_h2["ev_net_bps"], "n_trials": config.TRIALS}
    return {"grid": grid, "controls": controls, "per_side": per_side,
            "trades": tr_A2, "verdict": verdict}
```

Note: `AC_walk` is assigned before `variant` is called; move the line `AC_walk = walk_continuation_trades` above the `def variant` if a linter flags use-before-def. Functionally it is bound before the first `variant(...)` call.

- [ ] **Step 4: Run test to verify it passes**

Run: `.venv\Scripts\python.exe -m pytest tests/test_asia_break_continuation.py -k run -v`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/asia_break_continuation_study.py tests/test_asia_break_continuation.py
git commit -m "feat(study): run() grid + controls + verdict with 6-trial accounting"
```

---

## Task 6: `_report()` + `main()` CLI + smoke run on the real cache

**Files:**
- Modify: `scripts/asia_break_continuation_study.py`

- [ ] **Step 1: Implement `_report` and `main`**

```python
def _report(out: dict) -> None:
    pd.set_option("display.width", 120)
    print("=" * 96)
    print("ASIA PRIOR-DAY BREAK CONTINUATION  (3xATR(300) bracket, net of MGC cost)")
    print("=" * 96)
    print("variant grid (primary = asia/join/k2/run):")
    print(out["grid"].to_string(index=False))
    print("\nmatched controls (primary geometry A/2R):")
    print(out["controls"].to_string(index=False))
    print("\nper-side (transparency only, not a gate):")
    print(out["per_side"].to_string(index=False))
    v = out["verdict"]
    print(f"\nVERDICT: supported = {v['supported']}")
    print(f"  fold EV sign-consistency {v['fold_sign_consistency']} over {v['n_folds']} folds "
          f"(need >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
    print(f"  deflated Sharpe {v['dsr']} at {v['n_trials']} trials")
    print(f"  cost-stressed ({config.COST_STRESS_MULT}x) primary EV = {v['ev_stressed_bps']} bps")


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

- [ ] **Step 2: Smoke-run the full study on the cached bars**

Run: `.venv\Scripts\python.exe scripts/asia_break_continuation_study.py`
Expected: prints the grid, controls, per-side and a VERDICT line (likely `supported = False`, consistent with the repo's standing null). No traceback.

- [ ] **Step 3: Run the whole test file once more**

Run: `.venv\Scripts\python.exe -m pytest tests/test_asia_break_continuation.py -v`
Expected: PASS (all).

- [ ] **Step 4: Commit**

```bash
git add scripts/asia_break_continuation_study.py
git commit -m "feat(study): CLI report + smoke run of Asia-break continuation study"
```

---

## Task 7 (optional): render §H in notebook 03

Only after the numbers exist and the study is committed. Reuse the builder pattern in `scripts/nb_build_asia_poke.py` (path-load the study module, call `run()`, render `grid`/`controls` DataFrames as tables + one EV bar chart). Regenerate with `scripts/build_asia_poke_notebook.py --execute` and verify 0 errors. Remember: no `\n` inside `code('''...''')` string literals (renders literally), and each new chart shifts image indices used by visual spot-checks.

**Files:**
- Modify: `scripts/nb_build_asia_poke.py` (add §H cells), `notebooks/03_asia_poke_london_sweep.ipynb` (regenerated)

- [ ] **Step 1:** Add §H markdown + code cells loading `asia_break_continuation_study` by path and rendering `run()["grid"]` / `run()["controls"]`.
- [ ] **Step 2:** `.venv\Scripts\python.exe scripts/build_asia_poke_notebook.py --execute`
- [ ] **Step 3:** Verify 0 errors, charts render; spot-check numbers match the CLI.
- [ ] **Step 4:** Commit `docs(nb): §H Asia-break continuation results`.

---

## Self-Review

**Spec coverage:**
- §1/§2 hypothesis + definitions → Task 2 walker (side, bracket, entry fill, exit priority, holding modes, cost, warm-up). ✔
- §3 path-aware trade + worst-case → Task 2. ✔
- §4 report DataFrames incl. `median_hold_bars`, `eod_or_flat_share` → Task 4. ✔
- §5 C1 geometry-mirrored fade + C2 non-Asia placebo → Task 3 (fade mirror test) + Task 5 (`variant` for c1/c2). ✔
- §6 pre-registered primary + 5-clause verdict + 6-trial DSR → Task 5. ✔
- §7 caveats (time-exit diagnostic, per-side drift split) → Task 4 `eod_or_flat_share`, Task 5 `per_side`. ✔
- §8 interfaces (import reuse, no new module, no cache rebuild) → scaffold Task 1. ✔
- §9 tests → Tasks 1–5 test steps. ✔

**Placeholder scan:** no TBD/TODO; every code step is complete. Task 7 is explicitly optional and gated on results existing. ✔

**Type consistency:** `walk_continuation_trades` returns columns consumed by `summarize` (`exit_reason`, `hold_bars`, `ret_net`, `r_multiple`, `side`) — names match. `run()` keys (`grid`/`controls`/`per_side`/`trades`/`verdict`) match `_report` and the Task 5 test. `find_breakouts` returns `brk_i`/`side` (fade side) — the walker negates it for `join`. ✔

## Execution Handoff

Plan complete. Two options: (1) **Subagent-Driven** — fresh subagent per task, review between tasks; (2) **Inline** — execute in this session with checkpoints.
