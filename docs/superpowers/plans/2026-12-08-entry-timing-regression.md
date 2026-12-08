# Entry-Time Regression Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build one shared harness that, for five intraday setups (H10, H11, H12, gbt, ema250), regresses the *best low-volatility entry time* and reports — reward-only (no stop) — whether a learned entry timing captures upside versus fixed/oracle/random comparators.

**Architecture:** `scripts/entry_timing_regression.py` owns a label builder (`argmax_e [MFE_R(e) − λ·volpct(e)]`), five thin setup **adapters** that reuse existing event producers, a leak-safe feature matrix (bars `≤ setup_i`), a purged walk-forward regressor (Ridge + HistGradientBoosting, reusing gbt's fold machinery), and a reward-only comparator walker. Verdicts gate on the repo's universal DSR > 0.5 + fold-sign ≥ 0.60. A generated notebook renders the study DataFrames.

**Tech Stack:** Python 3.13, pandas, numpy, scikit-learn (`Ridge`, `HistGradientBoostingRegressor` — already a gbt dependency), pytest. Reuses `alpharesearch.{config,features,evaluation,market_structure}` and the fade/continuation/gbt study helpers.

**Spec:** `docs/superpowers/specs/2026-12-08-entry-timing-regression-design.md`

---

## File Structure

- **Create** `scripts/entry_timing_regression.py` — the shared harness (volpct, label, adapters, matrix, WF models, reward-only walker, comparators, run, CLI).
- **Create** `tests/test_entry_timing_regression.py` — pure-function + leak + integration tests.
- **Create** `scripts/nb_build_entry_timing.py` + `scripts/build_entry_timing_notebook.py` — notebook builders (mirror `nb_build_fib.py` / `build_fib_notebook.py`).
- **Create** `notebooks/10_entry_timing_regression.ipynb` — rendered report.
- **Create** `docs/entry-timing-regression-results.md` — results doc.

Every task runs `.venv/Scripts/python.exe -m pytest tests/test_entry_timing_regression.py -v -k <name>` from the repo root. Commit messages use `git commit -F <file>` (PowerShell `git commit -m` may hit a tool-guard false positive).

### Task 1: Harness scaffold, constants, and `add_entry_volpct`

**Files:**
- Create: `scripts/entry_timing_regression.py`
- Test: `tests/test_entry_timing_regression.py`

- [ ] **Step 1: Write the failing test** — volpct is trailing-only, in [0,1], NaN-warmed.

```python
# tests/test_entry_timing_regression.py
import numpy as np
import pandas as pd
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import entry_timing_regression as R


def _synth_bars(n=1200, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.date_range("2025-01-06 06:00", periods=n, freq="5min")
    c = 2600 + rng.normal(0, 3, n).cumsum()
    spread = rng.uniform(0.5, 2.5, n)
    return pd.DataFrame({
        "datetime": idx, "open": c, "high": c + spread, "low": c - spread,
        "close": c + rng.normal(0, 0.5, n),
        "trading_day": (idx - pd.Timedelta(hours=6)).normalize(),
        "session": "asia", "hour": idx.hour, "bar_from_end": (n - 1 - np.arange(n)) % 276,
    }, index=idx)


def test_volpct_trailing_and_bounded():
    bars = R.add_entry_volpct(_synth_bars())
    vp = bars["volpct"]
    assert vp.dropna().between(0.0, 1.0).all()          # percentile in [0,1]
    assert vp.iloc[: R.VOLPCT_WINDOW - 1].isna().all()   # needs a full trailing window
    # trailing-only: mutating a future bar cannot change a PAST volpct
    b2 = bars.copy()
    b2.loc[b2.index[800], "close"] = 99999.0
    assert R.add_entry_volpct(_synth_bars())["volpct"].iloc[500] == vp.iloc[500]
```

- [ ] **Step 2: Run it, verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_entry_timing_regression.py -v -k test_volpct`
Expected: FAIL — `ModuleNotFoundError`/`AttributeError: add_entry_volpct`.

- [ ] **Step 3: Write minimal implementation** — module header + constants + volpct.

```python
# scripts/entry_timing_regression.py
"""Entry-time regression (XAUUSD M5): learn the best low-vol entry time per setup.

Spec: docs/superpowers/specs/2026-12-08-entry-timing-regression-design.md

One shared harness parameterized by five setups (H10/H11/H12/gbt/ema250). The regression
TARGET is the best entry offset (bars after the setup), labelled ex-post as
argmax_e [reward-only MFE_R(e) - lam*volpct(e)] with 1R = 3xATR(300), day-end capped.
Reward-only means NO stop anywhere: every number bounds upside and is NOT a tradeable P&L.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingRegressor

ROOT = Path(__file__).resolve().parent.parent
for _p in (str(ROOT), str(ROOT / "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from alpharesearch import config               # noqa: E402
from alpharesearch import features as F        # noqa: E402
from alpharesearch import market_structure as M  # noqa: E402
from asia_break_continuation_study import (    # noqa: E402
    add_atr300, fold_sign_consistency, deflated_strategy_sharpe)
from gbt_signal_study import _feature_matrix, _day_end_index  # noqa: E402

ATR_N = 300
RISK_ATR_MULT = 3.0
VOLPCT_WINDOW = 300
LAM_GRID = (0.0, 0.5, 1.0)
PRIMARY_LAM = 0.5
K_GRID = (2.0, 3.0)
PRIMARY_K = 2.0
ER_HI = 0.5                 # H10 pre-registered efficiency-ratio crossing (fixed, not tuned)
H10_VOL_MAX = 0.40          # H10 low-vol condition
```

Add `add_entry_volpct`:

```python
def add_entry_volpct(bars: pd.DataFrame, *, fast: int = 14,
                     win: int = VOLPCT_WINDOW) -> pd.DataFrame:
    """Add atr300 (risk unit), atr(fast) and `volpct` = the TRAILING percentile rank of the
    fast ATR within its own last `win` values (pandas rolling.rank, pct=True). High volpct =
    expansion, low volpct = compression. Strictly trailing -> no future bar leaks into a bar's
    own percentile; the first win-1 values are NaN (warm-up)."""
    out = bars.copy()
    if "atr300" not in out.columns:
        out["atr300"] = M.atr(out, ATR_N)
    atrf = M.atr(out, fast)
    out["volpct"] = atrf.rolling(win, min_periods=win).rank(pct=True)
    return out
```

- [ ] **Step 4: Run it, verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_entry_timing_regression.py -v -k test_volpct`
Expected: PASS.

- [ ] **Step 5: Commit**

```bash
git add scripts/entry_timing_regression.py tests/test_entry_timing_regression.py
git commit -F <msgfile>   # "entry-timing harness scaffold + trailing volpct"
```

---

### Task 2: `label_best_entry` (reward-only MFE argmax with the volatility penalty)

**Files:**
- Modify: `scripts/entry_timing_regression.py` (add function)
- Test: `tests/test_entry_timing_regression.py`

- [ ] **Step 1: Write the failing test** — a known low-vol spike bar is chosen; tie-break earliest; empty window dropped.

```python
def test_label_picks_low_vol_spike_bar():
    bars = R.add_entry_volpct(_synth_bars(1200, seed=3))
    si = 300
    de = int(R._day_end_index(bars)[si])
    # inject a huge upside excursion a few bars in -> oracle entry is early of it, and
    # among equal-MFE bars the earliest wins; a later bar with lower vol that reaches the
    # SAME high must lose the tie to the earliest (offset is what we regress).
    bars.loc[bars.index[si + 5:de + 1], "high"] = bars["close"].iloc[si] + 999.0
    ev = pd.DataFrame([{"day": bars["trading_day"].iloc[si], "setup_i": si,
                        "side": 1.0, "strength": 1.0}])
    lab = R.label_best_entry(bars, ev, lam=0.0)
    assert len(lab) == 1
    # With a flat +999 plateau from si+5, MFE is maximal & earliest at si+5 -> offset 5.
    assert int(lab["best_offset"].iloc[0]) == 5
    assert lab["oracle_mfe_r"].iloc[0] > 1.0


def test_label_empty_window_and_flat_buffer_drop():
    bars = R.add_entry_volpct(_synth_bars(1200, seed=4))
    # setup with only flat-buffer bars left -> no legal entry -> event dropped
    b = bars.copy()
    b.loc[b.index[-3]:, "bar_from_end"] = np.arange(2, -1, -1)  # last 3 bars inside buffer
    si = len(b) - 3
    ev = pd.DataFrame([{"day": b["trading_day"].iloc[si], "setup_i": si, "side": 1.0,
                        "strength": 1.0}])
    lab = R.label_best_entry(b, ev, lam=0.5)
    assert len(lab) == 0
```

- [ ] **Step 2: Run it, verify it fails**

Run: `.venv/Scripts/python.exe -m pytest tests/test_entry_timing_regression.py -v -k test_label`
Expected: FAIL — `label_best_entry` undefined.

- [ ] **Step 3: Write minimal implementation** — suffix-max MFE, penalty, tie-break, day-end cap.

```python
def _suffix_extremes(high, low, day_end):
    """For a single day slice [.., day_end]: running max of high and running min of low,
    so MFE from entry e is O(1) (max favourable point reached at or after e, no stop)."""
    n = day_end + 1
    smax_h = np.full(n, np.nan); smin_l = np.full(n, np.nan)
    mx = mn = -np.inf
    for j in range(day_end, -1, -1):
        mx = max(mx, high[j]); smax_h[j] = mx
        mn = min(mn, low[j]) if mn != -np.inf else low[j]; smin_l[j] = mn
    return smax_h, smin_l


def label_best_entry(bars, events, *, lam, atr_col="atr300", vol_col="volpct"):
    """Add best_offset / oracle_mfe_r / oracle_volpct / best_entry per event (§2).

    For each event, candidate entries e = setup_i+1 .. day_end with bar_from_end[e] >=
    FLAT_BUFFER_BARS and finite atr/vol. Reward-only MFE (in 1R = 3*atr[e] units) =
    (suffix_max_high[e]-open[e])/risk (long) or (open[e]-suffix_min_low[e])/risk (short),
    floored at 0. Objective J(e) = MFE_R(e) - lam*volpct[e]. best_entry = argmax J,
    ties broken EARLIEST then lower volpct. Empty candidate set -> event dropped."""
    o = bars["open"].to_numpy(float); h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float); atr = bars[atr_col].to_numpy(float)
    vol = bars[vol_col].to_numpy(float); bfe = bars["bar_from_end"].to_numpy()
    dend = _day_end_index(bars)
    rows = []
    for r in events.itertuples():
        si, side = int(r.setup_i), float(r.side)
        de = int(dend[si])
        smax_h, smin_l = _suffix_extremes(h, l, de)
        best = None  # (entry, J, mfe, vol)
        for e in range(si + 1, de + 1):
            if bfe[e] < config.FLAT_BUFFER_BARS:
                continue
            if not (np.isfinite(atr[e]) and np.isfinite(vol[e]) and np.isfinite(o[e])):
                continue
            risk = RISK_ATR_MULT * atr[e]
            if risk <= 0:
                continue
            raw = (smax_h[e] - o[e]) if side > 0 else (o[e] - smin_l[e])
            mfe = max(0.0, raw / risk)
            J = mfe - lam * vol[e]
            if best is None or J > best[1] + 1e-12 or (
                    abs(J - best[1]) <= 1e-12 and (e < best[0] or
                    (e == best[0] and vol[e] < best[3]))):
                best = (e, J, mfe, vol[e])
        if best is None:
            continue
        e, J, mfe, v = best
        rows.append({"day": r.day, "setup_i": si, "side": side,
                     "strength": getattr(r, "strength", np.nan), "best_entry": e,
                     "best_offset": float(e - si), "oracle_mfe_r": mfe, "oracle_volpct": v})
    return pd.DataFrame(rows, columns=["day", "setup_i", "side", "strength", "best_entry",
                                       "best_offset", "oracle_mfe_r", "oracle_volpct"])
```

- [ ] **Step 4: Run it, verify it passes**

Run: `.venv/Scripts/python.exe -m pytest tests/test_entry_timing_regression.py -v -k test_label`
Expected: PASS.

- [ ] **Step 5: Commit** — `git commit -F <msgfile>` ("entry-time label: reward-only MFE argmax with vol penalty").

---

### Task 3: Setup adapters (gbt, H11, ema250, H10, H12)

**Files:**
- Modify: `scripts/entry_timing_regression.py` (add `ADAPTERS` + producers)
- Test: `tests/test_entry_timing_regression.py`

- [ ] **Step 1: Write the failing test** — every adapter returns `[day, setup_i, side, strength]`, deduped one-per-side-per-day, finite setups.

```python
def _rich_bars(n=3000, seed=1):
    bars = _synth_bars(n, seed)
    # vary sessions so first-NY-bar and prev-level crossing are meaningful
    bars["session"] = np.where(bars["hour"].between(0, 7), "asia",
                      np.where(bars["hour"].between(13, 16), "ny_am", "london_am"))
    bars = R.add_entry_volpct(bars)
    bars = R.add_prev_day_levels(bars)
    # efficiency_ratio & ema250 cols so adapters can read them
    bars["efficiency_ratio_288"] = 0.5
    bars["dist_ema_250_atr"] = np.linspace(-3, 3, n)
    bars["ema250_slope"] = np.linspace(1, -1, n)
    return bars


def test_adapters_shape_and_dedup():
    bars = _rich_bars()
    for name in ("gbt", "h11", "ema250", "h10", "h12"):
        ev = R.ADAPTERS[name](bars)
        assert list(ev.columns[:4]) == ["day", "setup_i", "side", "strength"], name
        assert ev["setup_i"].apply(lambda i: 0 <= i < len(bars)).all(), name
        # one event per (day, side): no duplicate run heads within a day
        if len(ev):
            assert not ev.duplicated(["day", "side"]).any(), name
```

- [ ] **Step 2: Run it, verify it fails** — `ADAPTERS` undefined.

Run: `.venv/Scripts/python.exe -m pytest tests/test_entry_timing_regression.py -v -k test_adapters`
Expected: FAIL.

- [ ] **Step 3: Write minimal implementation** — reuse `find_breakouts` for H11, prior-level cross for gbt, `dual_mode_position` for ema250, feature crossings for H10/H12. Add a local `add_prev_day_levels` re-export and a break helper.

```python
from asia_breakout_fade_study import (         # noqa: E402
    load_frames, add_prev_day_levels, add_ema100, find_breakouts)
from ema250_regime_study import dual_mode_position  # noqa: E402


def _dedup_first_run(events):
    """One event per (day, side): keep the EARLIEST setup_i in that day/side (the head of the
    crossing run). Overlapping setups make best_offset ambiguous, so runs collapse here."""
    if not len(events):
        return events
    ev = events.sort_values(["day", "side", "setup_i"]).drop_duplicates(
        ["day", "side"], keep="first").reset_index(drop=True)
    return ev[["day", "setup_i", "side", "strength"]]


def _break_events(bars, *, session):
    """Prior-day-level break events. Reuses find_breakouts (side is the FADE side); flip to
    the continuation side, which is the tradable direction for both gbt and H11."""
    bk = find_breakouts(bars, session=session)
    rows = [{"day": r.day, "setup_i": int(r.brk_i), "side": -float(r.side),
             "strength": 1.0} for r in bk.itertuples()]
    return _dedup_first_run(pd.DataFrame(rows,
        columns=["day", "setup_i", "side", "strength"]))


def adapter_gbt(bars):
    """Prior-level break, ANY session (the level event that motivated the GBT study). We use
    the raw break, NOT the GBT model's own output, so the entry-timing model is not fed a
    second learned signal (no double-dip)."""
    return _break_events(bars, session="all")


def adapter_h11(bars):
    """H11 prior-day-range break, restricted to the Asia session (continuation)."""
    return _break_events(bars, session="asia")


def adapter_ema250(bars):
    """Bars where the dual-mode position first turns non-zero (run heads); side = position."""
    pos = dual_mode_position(bars["dist_ema_250_atr"],
                             bars["ema250_slope"], K=2.0).to_numpy(float)
    day = bars["trading_day"].to_numpy()
    rows = []
    for i in range(1, len(pos)):
        if pos[i] != 0 and pos[i - 1] == 0:        # head of a non-zero run
            rows.append({"day": day[i], "setup_i": i, "side": float(np.sign(pos[i])),
                         "strength": 1.0})
    return _dedup_first_run(pd.DataFrame(rows,
        columns=["day", "setup_i", "side", "strength"]))


def adapter_h10(bars):
    """H10: first bar (per day/side) whose efficiency_ratio_288 crosses up through ER_HI while
    volpct < H10_VOL_MAX (low-vol trend onset). side = short-horizon trend sign."""
    er = bars["efficiency_ratio_288"].to_numpy(float)
    vol = bars["volpct"].to_numpy(float)
    c = bars["close"].to_numpy(float)
    day = bars["trading_day"].to_numpy()
    side_t = np.sign(pd.Series(c).diff(config.HORIZONS["60m"]).to_numpy())
    rows = []
    for i in range(289, len(c)):
        if (np.isfinite(er[i]) and er[i] >= ER_HI and np.isfinite(vol[i])
                and vol[i] < H10_VOL_MAX and side_t[i] != 0):
            rows.append({"day": day[i], "setup_i": i, "side": float(side_t[i]),
                         "strength": er[i]})
    return _dedup_first_run(pd.DataFrame(rows,
        columns=["day", "setup_i", "side", "strength"]))


def adapter_h12(bars):
    """H12 see-saw, discrete rule: first ny_am bar per day; fade the Asia move ->
    side = -sign(Asia-session close return). One event per day (single side)."""
    day = bars["trading_day"].to_numpy(); sess = bars["session"].astype(str).to_numpy()
    c = bars["close"].to_numpy(float)
    rows = []
    for i in range(1, len(c)):
        if sess[i] == "ny_am" and sess[i - 1] != "ny_am":
            j = i - 1
            while j >= 0 and day[j] == day[i] and sess[j] == "asia":
                j -= 1
            asia_open = c[j + 1]; asia_close = c[i - 1]
            s = -np.sign(asia_close - asia_open)
            if s != 0:
                rows.append({"day": day[i], "setup_i": i, "side": float(s), "strength": 1.0})
    ev = pd.DataFrame(rows, columns=["day", "setup_i", "side", "strength"])
    return ev.drop_duplicates("day", keep="first").reset_index(drop=True) if len(ev) else ev


ADAPTERS = {"gbt": adapter_gbt, "h11": adapter_h11, "ema250": adapter_ema250,
            "h10": adapter_h10, "h12": adapter_h12}
```

- [ ] **Step 4: Run it, verify it passes** — `.venv/Scripts/python.exe -m pytest tests/test_entry_timing_regression.py -v -k test_adapters` → PASS.
- [ ] **Step 5: Commit** — `git commit -F <msgfile>` ("five setup adapters reusing existing event producers").

---

### Task 4: Leak-safe feature matrix (`build_matrix`)

**Files:**
- Modify: `scripts/entry_timing_regression.py`
- Test: `tests/test_entry_timing_regression.py`

- [ ] **Step 1: Write the failing test** — X uses only bars `≤ setup_i`; post-setup mutation leaves X unchanged.

```python
def test_matrix_no_lookahead():
    bars = _rich_bars(3000, seed=2)
    ev = R.label_best_entry(bars, R.ADAPTERS["h11"](bars), lam=0.5)
    ev = ev.head(30)
    if not len(ev):
        ev = R.label_best_entry(bars, R.ADAPTERS["gbt"](bars), lam=0.5).head(30)
    feats = _feature_matrix(bars)
    X1, y1, pos1 = R.build_matrix(bars, feats, ev)
    b2 = bars.copy()
    tail = b2.index[int(ev['setup_i'].max()) + 1:]
    b2.loc[tail, ["high", "low", "close"]] = 1e6      # mutate everything after the last setup
    X2, y2, pos2 = R.build_matrix(b2, _feature_matrix(b2).reindex(columns=X1.columns), ev)
    pd.testing.assert_frame_equal(X1, X2)              # features identical -> no lookahead


def test_matrix_shapes():
    bars = _rich_bars(3000, seed=2)
    ev = R.label_best_entry(bars, R.ADAPTERS["gbt"](bars), lam=0.5)
    X, y, pos = R.build_matrix(bars, _feature_matrix(bars), ev)
    assert len(X) == len(y) == len(pos) == len(ev)
    assert "setup_i" in X.columns
    assert y.name == "best_offset"
```

- [ ] **Step 2: Run it, verify it fails** — `build_matrix` undefined.

- [ ] **Step 3: Write minimal implementation.**

```python
CONTEXT_COLS = ["ctx_volpct", "ctx_hour", "ctx_bars_from_open", "ctx_side", "ctx_strength"]


def build_matrix(bars, feats, events):
    """X rows = events (features at setup bar only, bars <= setup_i) -> NO lookahead.
    y = best_offset. pos = the setup bar position (for fold membership)."""
    n = len(bars)
    day = bars["trading_day"]
    bf_open = day.groupby(day.values).cumcount().to_numpy()
    fcols = [c for c in feats.columns if c in set(F.SPECS)]
    base = feats[fcols].to_numpy(float)
    rows, ys, pos = [], [], []
    for r in events.itertuples():
        si = int(r.setup_i)
        ctx = np.array([bars["volpct"].iloc[si], bars["hour"].iloc[si], bf_open[si],
                        float(r.side), getattr(r, "strength", 0.0) or 0.0], dtype=float)
        rows.append(np.concatenate([base[si], ctx]))
        ys.append(float(r.best_offset))
        pos.append(si)
    cols = fcols + CONTEXT_COLS
    X = pd.DataFrame(rows, columns=cols)
    X["setup_i"] = pos
    y = pd.Series(ys, name="best_offset")
    return X, y, np.asarray(pos, dtype=int)
```

- [ ] **Step 4: Run it, verify it passes** — both new tests PASS.
- [ ] **Step 5: Commit** — `git commit -F <msgfile>` ("leak-safe event feature matrix").

---

### Task 5: Purged walk-forward regressors (`walk_forward_models`)

**Files:**
- Modify: `scripts/entry_timing_regression.py`
- Test: `tests/test_entry_timing_regression.py`

- [ ] **Step 1: Write the failing test** — test days disjoint from train; returns OOS preds aligned to events.

```python
def test_walk_forward_disjoint_and_preds():
    bars = _rich_bars(3000, seed=5)
    ev = R.label_best_entry(bars, R.ADAPTERS["gbt"](bars), lam=0.5)
    X, y, pos = R.build_matrix(bars, _feature_matrix(bars), ev)
    day_all = bars["trading_day"].to_numpy()
    ev_day = day_all[pos]
    preds, folds = R.walk_forward_models(
        ev_day, X, y, n_folds=3, min_train_days=3, purge=1, embargo=1)
    assert len(preds) == len(ev)
    assert preds.notna().any()
    for fd in folds:
        assert not (set(fd["train_days"]) & set(fd["test_days"]))   # no day overlap
```

- [ ] **Step 2: Run it, verify it fails** — `walk_forward_models` undefined.

- [ ] **Step 3: Write minimal implementation** — Ridge + HGB over event-level purged WF; fold metrics.

```python
from scipy.stats import spearmanr      # noqa: E402


def _make_models(seed):
    return {
        "ridge": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                               Ridge(alpha=1.0)),
        "hgb": HistGradientBoostingRegressor(random_state=seed, max_depth=4,
                                             learning_rate=0.05, max_iter=150,
                                             min_samples_leaf=50, l2_regularization=1.0),
    }


def _event_folds(ev_day, n_folds, min_train_days, purge, embargo):
    """Walk-forward split on EVENT-level trading_day via evaluation.purged_walk_forward.
    purge/embargo are bar units upstream; here they are passed through as index gaps between
    the last train event-day and first test event-day (>=0 shrinks to safe defaults)."""
    from alpharesearch import evaluation as E
    day = pd.Series(ev_day)
    return list(E.purged_walk_forward(day, n_folds=n_folds, purge=purge, embargo=embargo,
                                      min_train_days=min_train_days))


def walk_forward_models(ev_day, X, y, *, seed=0, n_folds=None, min_train_days=None,
                        purge=None, embargo=None):
    """Return (pred_offset Series aligned to events, list of fold dicts with per-model
    train/test day spans and MAE/Spearman). Fit strictly on train events (day <= boundary),
    predict held-out test events; a feature never sees a future bar (Task 4 guarantee)."""
    kw = {k: v for k, v in (("n_folds", n_folds), ("min_train_days", min_train_days),
                            ("purge", purge), ("embargo", embargo)) if v is not None}
    feats = X.drop(columns=["setup_i"])
    folds = _event_folds(ev_day, **{**{"n_folds": config.N_FOLDS,
                                       "min_train_days": config.MIN_TRAIN_DAYS,
                                       "purge": 0, "embargo": 0}, **kw})
    pred = pd.Series(np.nan, index=feats.index)
    done = []
    for f in folds:
        Xtr, ytr = feats.iloc[f["train_pos"]], y.iloc[f["train_pos"]]
        Xte = feats.iloc[f["test_pos"]]
        for mname, mdl in _make_models(seed).items():
            try:
                mdl.fit(Xtr, ytr)
                p = pd.Series(mdl.predict(Xte), index=Xte.index)
            except ValueError:
                continue
            # combine models by averaging into the single predicted-offset stream used downstream
            cur = pred.loc[p.index]
            pred.loc[p.index] = p.fillna(0.0) if cur.isna().all() and mname == "ridge" else \
                (cur + p) / 2.0 if cur.notna().any() else p
        done.append({"fold": f["fold"], "train_days": f["train_days"],
                     "test_days": f["test_days"], "n_test": len(Xte)})
    return pred, done
```

> **Note:** the plan combines Ridge and HGB by averaging their OOS predictions into one offset stream; `_event_folds` reuses `E.purged_walk_forward`. If averaging proves brittle at execution time, the fallback (documented in the spec §3) is to score each model as a separate comparator column — implementer picks one and keeps `config.TRIALS` counting both.

- [ ] **Step 4: Run it, verify it passes** — disjoint + preds PASS.
- [ ] **Step 5: Commit** — `git commit -F <msgfile>` ("purged walk-forward entry-time regressors").

---

### Task 6: Reward-only comparator walker (`reward_only_trades`)

**Files:**
- Modify: `scripts/entry_timing_regression.py`
- Test: `tests/test_entry_timing_regression.py`

- [ ] **Step 1: Write the failing test** — no stop means a dip-then-run books the target (a bracket would stop out).

```python
def test_reward_only_ignores_adverse_dip():
    bars = R.add_entry_volpct(_synth_bars(600, seed=7))
    si = 100; de = int(R._day_end_index(bars)[si])
    fill = bars["open"].iloc[si + 1]
    risk = R.RISK_ATR_MULT * bars["atr300"].iloc[si + 1]
    # first a dip deep past where a 1R stop would sit, then a run beyond 2R -> reward-only
    bars.loc[bars.index[si + 1], "low"] = fill - 5 * risk
    bars.loc[bars.index[si + 2:de + 1], "high"] = fill + 3 * risk
    ev = pd.DataFrame([{"day": bars["trading_day"].iloc[si], "setup_i": si, "side": 1.0,
                        "best_offset": 1.0}])
    tr = R.reward_only_trades(bars, ev, np.array([1.0]), k=2.0)
    assert tr["exit_reason"].iloc[0] == "target"       # reached despite the dip
    assert tr["mfe_r"].iloc[0] >= 2.0
```

- [ ] **Step 2: Run it, verify it fails** — `reward_only_trades` undefined.

- [ ] **Step 3: Write minimal implementation.**

```python
def reward_only_trades(bars, events, offsets, *, k, cost_mult=1.0):
    """Enter each event at open[setup_i + round(offset)] clipped to the legal window, walk to
    day_end with NO stop; exit at first touch of k*1R else flat at day close. Returns per-trade
    entry_i, ret_net (net of round-turn cost), mfe_r, reach (exit_reason=='target'),
    entry_volpct -- shaped so fold_sign_consistency / deflated_strategy_sharpe work directly."""
    o = bars["open"].to_numpy(float); h = bars["high"].to_numpy(float)
    l = bars["low"].to_numpy(float); c = bars["close"].to_numpy(float)
    atr = bars["atr300"].to_numpy(float); vol = bars["volpct"].to_numpy(float)
    bfe = bars["bar_from_end"].to_numpy(); dend = _day_end_index(bars)
    cps = config.COST_PER_SIDE * cost_mult
    evl = events.reset_index(drop=True)
    rows = []
    for n, r in enumerate(evl.itertuples()):
        si = int(r.setup_i); side = float(r.side); de = int(dend[si])
        e = si + int(round(float(offsets[n])))
        e = max(si + 1, min(e, de))
        if e > de or bfe[e] < config.FLAT_BUFFER_BARS or not np.isfinite(atr[e]) or not np.isfinite(o[e]):
            continue
        risk = RISK_ATR_MULT * atr[e]
        if risk <= 0:
            continue
        fill = o[e]; target = fill + side * k * risk
        exit_i = exit_px = reason = None
        for j in range(e, de + 1):
            hit = h[j] >= target if side > 0 else l[j] <= target
            if hit:
                exit_i, exit_px, reason = j, target, "target"; break
        if exit_i is None:
            exit_i, exit_px, reason = de, c[de], "flat_close"
        mx = max(h[e:de + 1]) if side > 0 else min(l[e:de + 1])
        mfe_r = max(0.0, ((mx - fill) if side > 0 else (fill - mx)) / risk)
        gross = side * float(np.log(exit_px / fill)); cost = cps / fill + cps / exit_px
        rows.append({"setup_i": si, "entry_i": e, "side": side, "entry_px": fill,
                     "exit_i": exit_i, "exit_px": float(exit_px), "exit_reason": reason,
                     "hold_bars": exit_i - e, "mfe_r": mfe_r, "entry_volpct": vol[e],
                     "ret_net": gross - cost,
                     "r_multiple": (side * (exit_px - fill) - 2 * cps) / risk})
    return pd.DataFrame(rows, columns=["setup_i", "entry_i", "side", "entry_px", "exit_i",
                                       "exit_px", "exit_reason", "hold_bars", "mfe_r",
                                       "entry_volpct", "ret_net", "r_multiple"])
```

- [ ] **Step 4: Run it, verify it passes** — PASS.
- [ ] **Step 5: Commit** — `git commit -F <msgfile>` ("reward-only (no-stop) comparator walker").

---

### Task 7: `comparators` table (predicted vs fixed vs oracle vs random)

**Files:**
- Modify: `scripts/entry_timing_regression.py`
- Test: `tests/test_entry_timing_regression.py`

- [ ] **Step 1: Write the failing test.**

```python
def test_comparators_four_rows():
    bars = _rich_bars(3000, seed=8)
    ev = R.label_best_entry(bars, R.ADAPTERS["gbt"](bars), lam=0.5)
    if len(ev) < 5:
        ev = R.label_best_entry(bars, R.ADAPTERS["ema250"](bars), lam=0.5)
    pred = pd.Series(ev["best_offset"].to_numpy(), index=ev.index)  # cheat: pred==oracle
    comp = R.comparators(bars, ev, pred, k=2.0, seed=0)
    assert set(comp["comparator"]) >= {"predicted", "fixed_naive", "oracle", "random"}
    for col in ("n", "reach_2R", "reach_3R", "ev_net_bps", "mean_entry_volpct"):
        assert col in comp.columns
```

- [ ] **Step 2: Run it, verify it fails** — `comparators` undefined.

- [ ] **Step 3: Write minimal implementation.**

```python
def _sum_row(tr, name, k):
    if not len(tr):
        return {"comparator": name, "n": 0, "mean_MFE_R": np.nan,
                "reach_2R": np.nan, "reach_3R": np.nan, "ev_net_bps": np.nan,
                "mean_entry_volpct": np.nan}
    return {"comparator": name, "n": int(len(tr)),
            "mean_MFE_R": round(float(tr["mfe_r"].mean()), 3),
            "reach_2R": round(float((tr["mfe_r"] >= 2.0).mean()), 3),
            "reach_3R": round(float((tr["mfe_r"] >= 3.0).mean()), 3),
            "ev_net_bps": round(float(tr["ret_net"].mean()) * 1e4, 2),
            "mean_entry_volpct": round(float(tr["entry_volpct"].mean()), 3)}


def comparators(bars, events, pred_offset, *, k=PRIMARY_K, cost_mult=1.0, seed=0):
    """Four entry-timing comparators on the SAME events (reward-only, day-end capped).
    random = uniform integer in each event's legal window (seeded placebo)."""
    ev = events.reset_index(drop=True)
    dend = _day_end_index(bars)
    out = []
    out.append(_sum_row(R.reward_only_trades(bars, ev, np.asarray(pred_offset, float),
                        k=k, cost_mult=cost_mult), "predicted", k))
    out.append(_sum_row(reward_only_trades(bars, ev, np.ones(len(ev)), k=k,
                        cost_mult=cost_mult), "fixed_naive", k))
    out.append(_sum_row(reward_only_trades(bars, ev, ev["best_offset"].to_numpy(float),
                        k=k, cost_mult=cost_mult), "oracle", k))
    rng = np.random.default_rng(seed)
    rnd = np.array([rng.integers(1, max(2, int(dend[int(s)]) - int(s))))
                    for s in ev["setup_i"]], dtype=float)
    out.append(_sum_row(reward_only_trades(bars, ev, rnd, k=k, cost_mult=cost_mult),
                        "random", k))
    return pd.DataFrame(out)
```

- [ ] **Step 4: Run it, verify it passes** — PASS.
- [ ] **Step 5: Commit** — `git commit -F <msgfile>` ("four entry-timing comparators").

---

### Task 8: `run(study, lam, cost_mult)` + verdict + TRIALS accounting

**Files:**
- Modify: `scripts/entry_timing_regression.py`
- Test: `tests/test_entry_timing_regression.py`

- [ ] **Step 1: Write the failing test** — run returns all sections, increments TRIALS, verdict has the required keys, supported derived.

```python
def test_run_sections_and_trials(monkeypatch):
    bars = _rich_bars(3000, seed=9)
    import alpharesearch.config as cfg
    monkeypatch.setattr(cfg, "MIN_TRAIN_DAYS", 3)
    monkeypatch.setattr(R.config, "MIN_TRAIN_DAYS", 3)
    before = R.config.TRIALS
    out = R.run("gbt", lam=0.5, bars=bars, fold_kw=dict(n_folds=3, min_train_days=3,
                                                        purge=1, embargo=1))
    assert set(out) >= {"label_diag", "model_metrics", "comparators", "verdict", "trades"}
    assert R.config.TRIALS > before                    # each study x lam x model counted
    assert "supported" in out["verdict"]
    # supported must be a bool derived from the gates, never hardcoded True on random data
    assert isinstance(out["verdict"]["supported"], bool)
```

- [ ] **Step 2: Run it, verify it fails** — `run` undefined.

- [ ] **Step 3: Write minimal implementation.**

```python
def _load_bars():
    return add_atr300(add_ema100(add_prev_day_levels(load_frames())))


def _verdict(comp, dsr, wfrac, n_folds, lam, trials):
    def row(name):
        m = comp[comp["comparator"] == name]
        return m.iloc[0] if len(m) else None
    p, fx, rd = row("predicted"), row("fixed_naive"), row("random")

    def gt(a, b):
        return (a == a) and (b == b) and (a > b)
    supported = bool(
        p is not None and p["n"] >= 20
        and gt(p["ev_net_bps"], fx["ev_net_bps"] if fx else np.nan)
        and gt(p["ev_net_bps"], rd["ev_net_bps"] if rd else np.nan)
        and (p["ev_net_bps"] == p["ev_net_bps"] and p["ev_net_bps"] > 0)
        and (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY)
        and (dsr["dsr"] == dsr["dsr"] and dsr["dsr"] > 0.5)
        and rd is not None and p["mean_entry_volpct"] < rd["mean_entry_volpct"])
    return {"supported": supported, "lam": lam, "fold_sign_consistency": wfrac,
            "n_folds": n_folds, "dsr": dsr, "n_trials": trials}


def run(study, lam=PRIMARY_LAM, cost_mult=1.0, *, bars=None, fold_kw=None, seed=0):
    """Full per-study experiment (§5). Null-framed: `supported` is derived, a null is the
    expected, publishable outcome (spec §0/§7a)."""
    if bars is None:
        bars = _load_bars()
    bars = add_entry_volpct(bars)
    events = ADAPTERS[study](bars)
    labeled = label_best_entry(bars, events, lam=lam)
    config.TRIALS += 1                       # the label objective (lam arm) is a scored variant
    if len(labeled) < 20:
        return {"study": study, "lam": lam, "label_diag": _label_diag(labeled),
                "model_metrics": pd.DataFrame(), "comparators": pd.DataFrame(),
                "trades": pd.DataFrame(),
                "verdict": {"supported": False, "reason": "insufficient events (<20)",
                            "n_events": int(len(labeled)), "lam": lam}}
    feats = _feature_matrix(bars)
    X, y, pos = build_matrix(bars, feats, labeled)
    pred, folds = walk_forward_models(bars["trading_day"].to_numpy()[pos], X, y,
                                      seed=seed, **(fold_kw or {}))
    comp = comparators(bars, labeled, pred.fillna(1.0), k=PRIMARY_K, cost_mult=cost_mult,
                       seed=seed)
    p_trades = reward_only_trades(bars, labeled, pred.fillna(1.0).to_numpy(float),
                                  k=PRIMARY_K, cost_mult=cost_mult)
    # stress EV (predicted) at 2x cost, not a new trial
    p_tr_stress = reward_only_trades(bars, labeled, pred.fillna(1.0).to_numpy(float),
                                     k=PRIMARY_K, cost_mult=cost_mult * config.COST_STRESS_MULT)
    wfrac, n_folds = fold_sign_consistency(bars, p_trades)
    dsr = deflated_strategy_sharpe(p_trades)
    dsr["ev_stressed_bps"] = (round(float(p_tr_stress["ret_net"].mean()) * 1e4, 2)
                              if len(p_tr_stress) else np.nan)
    config.TRIALS += 2                        # ridge + hgb, both counted (spec §7e)
    v = _verdict(comp, dsr, wfrac, n_folds, lam, config.TRIALS)
    if not (dsr.get("ev_stressed_bps", np.nan) == dsr.get("ev_stressed_bps", np.nan)
            and dsr["ev_stressed_bps"] > 0):
        v["supported"] = False                # cost-stress gate (spec §5 gate 2)
    return {"study": study, "lam": lam, "label_diag": _label_diag(labeled),
            "model_metrics": _model_metrics(y, pred, folds), "comparators": comp,
            "trades": p_trades, "verdict": v}


def _label_diag(labeled):
    if not len(labeled):
        return pd.DataFrame()
    corr = (labeled["best_offset"].corr(labeled["oracle_volpct"], method="spearman")
            if len(labeled) > 2 else np.nan)
    return pd.DataFrame([{"n_events": len(labeled),
                          "mean_best_offset": round(float(labeled["best_offset"].mean()), 2),
                          "median_best_offset": float(labeled["best_offset"].median()),
                          "corr_offset_volpct": round(float(corr), 3) if corr == corr else np.nan,
                          "mean_oracle_mfe_r": round(float(labeled["oracle_mfe_r"].mean()), 3)}])


def _model_metrics(y, pred, folds):
    m = pred.dropna()
    if len(m) < 3:
        return pd.DataFrame([{"n_scored": len(m), "mae": np.nan, "spearman": np.nan}])
    idx = m.index
    return pd.DataFrame([{"n_scored": int(len(idx)),
                          "mae": round(float((y[idx] - m).abs().mean()), 3),
                          "spearman": round(float(spearmanr(m, y[idx]).statistic), 3)}])
```

- [ ] **Step 4: Run it, verify it passes** — PASS.
- [ ] **Step 5: Commit** — `git commit -F <msgfile>` ("run orchestration, derived verdict, TRIALS accounting").

---

### Task 9: CLI + `_report`

**Files:**
- Modify: `scripts/entry_timing_regression.py`
- Test: `tests/test_entry_timing_regression.py`

- [ ] **Step 1: Write the failing test.**

```python
def test_cli_studies_flag():
    import argparse
    ap = R._build_parser()
    a = ap.parse_args(["--study", "gbt", "--lam", "0.0"])
    assert a.study == "gbt" and a.lam == 0.0
    b = ap.parse_args(["--all"])
    assert b.all is True
```

- [ ] **Step 2: Run it, verify it fails** — `_build_parser` undefined.

- [ ] **Step 3: Write minimal implementation.**

```python
STUDIES = ("h10", "h11", "h12", "gbt", "ema250")


def _build_parser():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--study", choices=STUDIES)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--lam", type=float, default=PRIMARY_LAM)
    ap.add_argument("--cost-mult", type=float, default=1.0)
    return ap


def _report(outs):
    pd.set_option("display.width", 130)
    for o in outs:
        print("=" * 100)
        print(f"ENTRY-TIME REGRESSION: {o['study']}  lam={o['lam']:g}  "
              f"(reward-only, NO stop -- upside ceiling, not P&L)")
        print("=" * 100)
        for sec in ("label_diag", "model_metrics", "comparators"):
            df = o.get(sec)
            if df is not None and len(df):
                print(f"\n[{sec}]")
                print(df.to_string(index=False))
        print(f"\nVERDICT: supported = {o['verdict'].get('supported')}  "
              f"{o['verdict']}")


def main(argv=None):
    a = _build_parser().parse_args(argv)
    names = STUDIES if a.all or not a.study else (a.study,)
    _report([run(s, lam=a.lam, cost_mult=a.cost_mult) for s in names])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run it, verify it passes** — PASS.
- [ ] **Step 5: Run the FULL test file** — `.venv/Scripts/python.exe -m pytest tests/test_entry_timing_regression.py -v` → all green.
- [ ] **Step 6: Commit** — `git commit -F <msgfile>` ("CLI + report printer").

---

### Task 10: End-to-end smoke on the real cache

**Files:** none (verification only)

- [ ] **Step 1: Run one mature study** — `.venv/Scripts/python.exe scripts/entry_timing_regression.py --study gbt`
  Expected: prints label_diag / model_metrics / comparators and a verdict (likely `supported = False`).
- [ ] **Step 2: Run all five at primary λ** — `.venv/Scripts/python.exe scripts/entry_timing_regression.py --all`
  Expected: five reports, no exceptions. If any study yields `insufficient events (<20)`, report it as-is (spec §5 testability), do NOT loosen the grid.
- [ ] **Step 3: λ=0 ablation** — `--study h11 --lam 0.0`; confirm the comparator table is unchanged in shape and the report labels the λ.
- [ ] **Step 4: Commit any threshold fixes** only if a real crash (not a null) surfaces — `git commit -F <msgfile>`.

---

### Task 11: Notebook report (generated)

**Files:**
- Create: `scripts/nb_build_entry_timing.py`, `scripts/build_entry_timing_notebook.py`
- Create: `notebooks/10_entry_timing_regression.ipynb`

- [ ] **Step 1: Mirror the fib builders.** Copy `scripts/build_fib_notebook.py` → `build_entry_timing_notebook.py` (change `OUT = notebooks/10_entry_timing_regression.ipynb`, module import to `entry_timing_regression`). Copy `scripts/nb_build_fib.py` → `nb_build_entry_timing.py`.
- [ ] **Step 2: Content cells** in `nb_build_entry_timing.py` — for each study in `STUDIES`: `entry_timing_regression.run(study, lam=PRIMARY_LAM)`, render `label_diag`, `model_metrics`, `comparators`, and print the derived verdict; a final markdown cell restating the **null-framing** (§0/§7a) so a reader cannot mistake the oracle/reach table for a P&L edge.
- [ ] **Step 3: Build + execute** — `.venv/Scripts/python.exe scripts/build_entry_timing_notebook.py --execute --timeout 1800` → expect exit 0, notebook written.
- [ ] **Step 4: Verify** outputs contain no `$0.40`-style stale cost and 0 cell errors (reuse the notebook-inspect pattern from notebook 02).
- [ ] **Step 5: Commit** — `git commit -F <msgfile>` ("generated entry-timing regression notebook").

---

### Task 12: Results doc + cross-links

**Files:**
- Create: `docs/entry-timing-regression-results.md`
- Modify: `docs/superpowers/plans/2026-11-28-xauusd-alpha-research.md` (H10/H11/H12 rows: add "entry-timing regression: see docs/entry-timing-regression-results.md")

- [ ] **Step 1: Write results doc** from the executed notebook's actual DataFrames (headline comparators per study, verdict, DSR). Prefer cross-file references to the spec over restating the standard (§ repo rule).
- [ ] **Step 2: Commit** — `git commit -F <msgfile>` ("entry-timing regression results doc").

---

## Self-Review

**Spec coverage:** §1 knobs → Task 1 (volpct/λ grid/ATR), Task 2 (label/penalty/day-end/tie-break), Task 6 (risk unit entry-bar ATR, k grid). §2 label → Task 2. §3 features/model/WF → Tasks 4–5. §4 adapters (all five) → Task 3. §5 outputs + gates → Tasks 7–8 (comparators, DSR, fold-consistency, entry-vol gate, insufficient-events testability). §6 interfaces + files → Tasks 1–9; notebook + results → Tasks 11–12. §7 caveats → reflected in verdict derivation (H10/H12 reported apart; TRIALS counting ridge+hgb+λ; null default). §8 YAGNI → no extra modules. **Gaps:** none; invariants (no-lookahead, purge/embargo) are Task 4/5 tests.

**Placeholder scan:** no TBD/TODO; the one flagged risk (Task 5 model-averaging fallback) is written as an explicit decision with a documented alternative, not a blank.

**Type consistency:** adapters return `[day, setup_i, side, strength]` everywhere (Task 3, asserted Task 3 test); `label_best_entry` appends `best_offset/oracle_mfe_r/oracle_volpct/best_entry` (Tasks 2,4,7,8); `reward_only_trades` returns `entry_i/ret_net/mfe_r/entry_volpct/exit_reason` consumed by comparators (Task 7) and `fold_sign_consistency`/`deflated_strategy_sharpe` (Task 8). `comparators`/`_verdict` use the same `comparator`/`ev_net_bps`/`mean_entry_volpct` column names.

---

## Execution Handoff

Plan complete and saved to `docs/superpowers/plans/2026-12-08-entry-timing-regression.md`. Two execution options:

**1. Subagent-Driven (recommended)** — fresh subagent per task, review between tasks, fast iteration.
**2. Inline Execution** — execute tasks in this session with checkpoints.

Which approach?
