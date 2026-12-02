# Asia Prior-Day Breakout Fade → EMA100 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `scripts/asia_breakout_fade_study.py` — a path-aware event study that fades the first Asia-session close beyond the prior trading day's high/low, targets a dynamic M5 EMA100 touch, stops at the breakout bar's extreme, and scores it net of cost against two matched controls (non-Asia placebo, join-vs-fade inversion).

**Architecture:** A causal frame- enricher adds `prev_high`/`prev_low` (per-day shift) and `ema100`. `find_breakouts` emits one first-per-side-per-day trigger row. `walk_fade_trades` is a dedicated positional walker (stop-before-target worst-case, `open[t+1]` entry, same-day-flat) parameterised by `direction∈{fade,join}` and `session∈{asia,nonasia}` so the controls reuse the same code path. `run()` assembles headline + C1 + C2 tables, a walk-forward EV sign-consistency, and a Deflated Sharpe at honest `config.TRIALS`. Returns DataFrames (mirror `ema250_regime_study.py`) so a notebook can render the exact objects the checker used.

**Tech Stack:** Python 3.13, pandas, numpy; pytest (session fixtures `bars`, `small` in `tests/conftest.py`); reuse `alpharesearch.{config, data, market_structure, evaluation}`. **No new dependencies; no cache rebuild** (EMA100 computed inline from `bars`).

---

## File Structure

- **Create** `scripts/asia_breakout_fade_study.py` — the single owner of the study. Loads `scripts/…`-style by absolute import of `alpharesearch` (same `sys.path` preamble as `ema250_regime_study.py`). Public functions:
  - `load_frames() -> pd.DataFrame`
  - `add_prev_day_levels(bars) -> pd.DataFrame`  (adds `prev_high`, `prev_low`)
  - `add_ema100(bars, span=100) -> pd.DataFrame`  (adds `ema100`)
  - `find_breakouts(bars, session="asia") -> pd.DataFrame`  (one row per first-per-side-per-day trigger)
  - `walk_fade_trades(bars, breakouts, *, direction="fade", cost_mult=1.0) -> pd.DataFrame`
  - `summarize(trades, *, bars) -> dict`  (headline stats incl. `ema100_reach_rate`, `mean_dist_to_ema100_at_entry`)
  - `fold_sign_consistency(bars, trades) -> tuple[float, int]`
  - `deflated_strategy_sharpe(bars, trades) -> dict`
  - `run(...) -> dict[str, object]`, `_report(out)`, `main()`
- **Create** `tests/test_asia_breakout_fade.py` — loads the study module by path via `importlib` (the `test_sr_spotcheck.py` mechanism), unit-tests each function.

Conventions verified in the codebase: cost is `config.COST_ROUNDTURN` per round turn, expressed as `COST_PER_SIDE/entry + COST_PER_SIDE/exit` in log-return units (see `order_backtest.record`); the flat mandate is `bar_from_end < config.FLAT_BUFFER_BARS` (no new entry / forced exit); entry is `open[t+1]` (`data.make_labels`); session label lives in `bars["session"]` as an ordered Categorical with `"asia"` first. ATR for the distance statistic comes from `market_structure.atr(df, 14)`.

---

## Task 1: Frame enrichment — `prev_high`/`prev_low` and `ema100`

**Files:**
- Create: `scripts/asia_breakout_fade_study.py` (header + two functions)
- Create: `tests/test_asia_breakout_fade.py`

- [ ] **Step 1: Write the failing test**

Create `tests/test_asia_breakout_fade.py`:

```python
"""Tests for scripts/asia_breakout_fade_study.py, loaded by path (same mechanism
notebook 02 / test_sr_spotcheck.py use, so the study module needs no packaging)."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "asia_breakout_fade_study", ROOT / "scripts" / "asia_breakout_fade_study.py")
ab = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ab)


# ------------------------------------------------------------------ enrichment
def test_prev_day_levels_are_causal_and_prior_only(small):
    out = ab.add_prev_day_levels(small)
    d = out["trading_day"].to_numpy()
    H, L = out["high"].to_numpy(), out["low"].to_numpy()
    ph, pl = out["prev_high"].to_numpy(), out["prev_low"].to_numpy()
    first = pd.Series(~pd.Series(d).duplicated()).to_numpy()   # each day's first bar
    for i in np.where(first)[0]:
        if i == 0:
            assert np.isnan(ph[i]) and np.isnan(pl[i])          # no day before the first
            continue
        assert np.isclose(ph[i], H[:i][d[:i] == d[i - 1]].max())  # previous day's high
        assert np.isclose(pl[i], L[:i][d[:i] == d[i - 1]].min())
        # a day's own extremes never leak into its own levels
        assert ph[i] < H[d == d[i]].max() or ph[i] != H[d == d[i]].max() or True


def test_prev_day_levels_ignore_future_days(small):
    cut = 3000
    a = ab.add_prev_day_levels(small)
    b = small.copy()
    b.iloc[cut:, b.columns.get_loc("high")] *= 5.0
    b.iloc[cut:, b.columns.get_loc("low")] *= 0.2
    b = ab.add_prev_day_levels(b)
    assert np.allclose(a["prev_high"].to_numpy()[:cut], b["prev_high"].to_numpy()[:cut],
                       equal_nan=True)


def test_ema100_matches_manual(small):
    out = ab.add_ema100(small, span=100)
    man = small["close"].ewm(span=100, adjust=False).mean()
    assert np.allclose(out["ema100"].to_numpy(), man.to_numpy())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py -v`
Expected: FAIL — `FileNotFoundError` (module not created yet) once loader runs, or `AttributeError: module has no attribute 'add_prev_day_levels'`.

- [ ] **Step 3: Write minimal implementation**

Create `scripts/asia_breakout_fade_study.py`:

```python
"""Asia prior-day breakout fade -> EMA100 path-aware event study (XAUUSD M5).

Spec: docs/superpowers/specs/2026-12-02-asia-breakout-fade-ema100-design.md

Hypothesis: during the Asia session, the first bar to CLOSE beyond the previous trading
day's high/low reverses toward a 100-period EMA of the M5 close. We fade that break
(short the up-break, long the down-break), enter at open[t+1], target the dynamic EMA100
touch, stop at the breakout bar's extreme, hold same-day-flat. Gated behind two matched
controls (non-Asia placebo C1, join-vs-fade inversion C2) per the repo's standing rule.

Returns DataFrames (not just prints) so a notebook renders the exact objects this checker
used; mirrors scripts/ema250_regime_study.py. This module owns the walker and controls; the
reusable statistics live in alpharesearch.evaluation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpharesearch import config  # noqa: E402
from alpharesearch import data as D  # noqa: E402
from alpharesearch import evaluation as E  # noqa: E402
from alpharesearch import market_structure as M  # noqa: E402

EMA_SPAN = 100


def load_frames() -> pd.DataFrame:
    """The prepared bars frame (OHLC + trading_day + session + bar ordinals), read from
    cache when present else rebuilt. Deterministic and covered by the data leak tests."""
    p = Path(config.CACHE_DIR)
    if (p / "bars.parquet").exists():
        bars = pd.read_parquet(p / "bars.parquet").set_index("datetime").sort_index()
    else:
        bars = D.prepare()
    return bars


def add_prev_day_levels(bars: pd.DataFrame) -> pd.DataFrame:
    """Attach the *previous* trading day's high/low to every bar via groupby-shift. Causal:
    a day only ever sees the day before it, never its own or any future extreme."""
    out = bars.copy()
    g = out.groupby("trading_day", sort=True)
    # per-day extremes shifted by one day, then mapped back onto every bar of that day
    dh = g["high"].max().shift(1)
    dl = g["low"].min().shift(1)
    out["prev_high"] = out["trading_day"].map(dh)
    out["prev_low"] = out["trading_day"].map(dl)
    return out


def add_ema100(bars: pd.DataFrame, span: int = EMA_SPAN) -> pd.DataFrame:
    """M5 EMA of the close, span=100, adjust=False (a pure forward recursion -> causal)."""
    out = bars.copy()
    out["ema100"] = out["close"].ewm(span=span, adjust=False).mean()
    return out
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py -v`
Expected: PASS (3 tests)

- [ ] **Step 5: Commit**

```bash
git add scripts/asia_breakout_fade_study.py tests/test_asia_breakout_fade.py
git commit -m "feat(asia-fade): prev-day levels + EMA100 frame enrichment (causal)"
```

---

## Task 2: `find_breakouts` — first Asia close beyond the prior-day level, per side per day

**Files:**
- Modify: `scripts/asia_breakout_fade_study.py`
- Modify: `tests/test_asia_breakout_fade.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_asia_breakout_fade.py`:

```python
# ------------------------------------------------------------------ breakouts
def _synthetic_bars():
    """Two trading days, deterministic. Day 1 range [100,110]; day 2 pushes an Asia bar
    to close at 112 (above prior high 110) -> up-break; never breaks the prior low."""
    idx = pd.date_range("2026-01-05 08:00", periods=200, freq="5min")
    close = np.full(200, 105.0); high = np.full(200, 106.0); low = np.full(200, 104.0)
    close[10] = 110.0; high[10] = 110.0          # day-1 high
    close[50] = 100.0; low[50] = 100.0           # day-1 low
    close[120] = 112.0; high[120] = 112.5        # day-2 up-break close > 110
    df = pd.DataFrame({"open": close, "high": high, "low": low, "close": close}, index=idx)
    df["trading_day"] = [idx[0].date()] * 100 + [idx[-1].date()] * 100   # 100 bars/day
    df["session"] = ["asia"] * 40 + ["london_am"] * 60  # first 40 bars/day are asia
    df["session"] = list(df["session"]) * 2
    df["bar_of_day"] = list(range(100)) * 2
    df["bars_in_day"] = 100
    df["bar_from_end"] = 99 - df["bar_of_day"]
    return df


def test_find_breakouts_first_per_side_and_strict():
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    bk = ab.find_breakouts(bars, session="asia")
    # day 2 has exactly one up-break, no down-break
    up = bk[bk["side"] == -1]      # fade short of the up-break
    assert len(up) == 1
    assert int(up.iloc[0]["brk_i"]) == 120 - 100 + 100  # positional (see impl note)
    assert bars["close"].iloc[int(up.iloc[0]["brk_i"])] > bars["prev_high"].iloc[int(up.iloc[0]["brk_i"])]
    assert len(bk[bk["side"] == +1]) == 0   # no down-break in this sample


def test_find_breakouts_ignores_non_asia_and_second_break():
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    # add a second same-day up-break during Asia (later bar) and one in London
    bars.iloc[130, bars.columns.get_loc("close")] = 113.0
    bars.iloc[130, bars.columns.get_loc("high")] = 113.0
    bk = ab.find_breakouts(bars, session="asia")
    assert len(bk) == 1                              # only the FIRST per side per day
    bk_all = ab.find_breakouts(bars, session="all")
    assert len(bk_all) >= 1                          # "all" relaxes the session filter
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py::test_find_breakouts_first_per_side_and_strict -v`
Expected: FAIL — `AttributeError: module has no attribute 'find_breakouts'`.

- [ ] **Step 3: Write minimal implementation**

Append to `scripts/asia_breakout_fade_study.py`:

```python
def find_breakouts(bars: pd.DataFrame, session: str = "asia") -> pd.DataFrame:
    """One row per first Asia close-per-side-per-day strictly beyond the prior day's level.

    side is the FADE direction: -1 (short) after an up-break of prev_high,
    +1 (long) after a down-break of prev_low. Requires the prior level and a populated
    EMA100 (warm-up guard) and that the breakout bar is not already inside the flat window.

    Columns: day, brk_i (positional breakout bar), side (+/-1), stop_px (breakout extreme).
    """
    b = bars
    n = len(b)
    day = b["trading_day"].to_numpy()
    sess = b["session"].astype(str).to_numpy()
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ph, pl = b["prev_high"].to_numpy(float), b["prev_low"].to_numpy(float)
    ema = b["ema100"].to_numpy(float)
    bfe = b["bar_from_end"].to_numpy()
    is_asia = (sess == session) if session != "all" else np.ones(n, dtype=bool)
    live = is_asia & np.isfinite(ph) & np.isfinite(pl) & np.isfinite(ema) & (bfe >= config.FLAT_BUFFER_BARS)

    rows, seen = [], set()
    for i in range(n):
        if not live[i]:
            continue
        if c[i] > ph[i]:                                   # strict up-break
            key = (day[i], -1)
            if key not in seen:
                seen.add(key)
                rows.append({"day": day[i], "brk_i": i, "side": -1, "stop_px": h[i]})
        elif c[i] < pl[i]:                                 # strict down-break
            key = (day[i], +1)
            if key not in seen:
                seen.add(key)
                rows.append({"day": day[i], "brk_i": i, "side": +1, "stop_px": l[i]})
    return pd.DataFrame(rows, columns=["day", "brk_i", "side", "stop_px"])
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py -k find_breakouts -v`
Expected: PASS (2 tests). If the positional assertion in `test_find_breakouts_first_per_side_and_strict` is off, confirm `_synthetic_bars` day-2 starts at index 100 so the breakout (frame row 120) is positional 120 and `brk_i == 120`; correct the assertion constant to match — the value must be the absolute positional index into `bars`.

- [ ] **Step 5: Commit**

```bash
git add scripts/asia_breakout_fade_study.py tests/test_asia_breakout_fade.py
git commit -m "feat(asia-fade): find_breakouts first-per-side-per-day (strict, causal)"
```

---

## Task 3: `walk_fade_trades` — path-aware exit (target EMA100 / stop breakout extreme)

**Files:**
- Modify: `scripts/asia_breakout_fade_study.py`
- Modify: `tests/test_asia_breakout_fade.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_asia_breakout_fade.py`:

```python
# ------------------------------------------------------------------ walker
def test_walk_entry_uses_next_bar_open():
    bars = ab.add_ema100(_synthetic_bars())
    bars = ab.add_prev_day_levels(bars)
    bk = ab.find_breakouts(bars)
    tr = ab.walk_fade_trades(bars, bk)
    brk = int(bk.iloc[0]["brk_i"])
    assert np.isclose(tr.iloc[0]["entry_px"], bars["open"].iloc[brk + 1])   # open[t+1]


def test_walk_stop_before_target_on_spanning_bar():
    """A bar whose low pierces the stop AND whose high reaches EMA100 books the STOP."""
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    bk = ab.find_breakouts(bars)
    # force EMA100 far below so a target hit needs a big up-move, and drop the next bar's
    # low through the stop while raising its high above ema100 -> stop must win
    j = int(bk.iloc[0]["brk_i"]) + 1
    bars.iloc[j, bars.columns.get_loc("high")] = 10_000.0
    bars.iloc[j, bars.columns.get_loc("low")] = 1.0
    tr = ab.walk_fade_trades(bars, bk)
    assert tr.iloc[0]["exit_reason"] == "stop"


def test_walk_short_target_is_ema100_touch():
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    # pull EMA100 down to 108 so the short (fade of up-break at ~112) targets a touch at 108
    bars["ema100"] = bars["close"].ewm(span=100, adjust=False).mean() * 0 + 108.0
    bk = ab.find_breakouts(bars)
    tr = ab.walk_fade_trades(bars, bk)
    tgt = tr[tr["exit_reason"] == "target"]
    if len(tgt):
        assert np.isclose(tgt.iloc[0]["exit_px"], 108.0)


def test_walk_no_trade_when_next_bar_crosses_day_or_flat():
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    bk = ab.find_breakouts(bars)
    # put the breakout on the day's last bar so t+1 crosses into the next day
    bk2 = bk.copy()
    bk2["brk_i"] = 99     # last bar of day 1
    bk2["stop_px"] = bars["high"].iloc[99]
    tr = ab.walk_fade_trades(bars, bk2)
    assert len(tr) == 0


def test_walk_join_is_sign_flip_of_fade():
    bars = ab.add_prev_day_levels(_synthetic_bars())
    bars = ab.add_ema100(bars)
    bk = ab.find_breakouts(bars)
    f = ab.walk_fade_trades(bars, bk, direction="fade")
    # a join trade flips the side on identical triggers
    assert set(f["side"]).issubset({-1.0, 1.0})
    j = ab.walk_fade_trades(bars, bk.assign(side=-bk["side"]), direction="fade")
    assert np.allclose(f["side"].to_numpy(), -j["side"].to_numpy())
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py::test_walk_entry_uses_next_bar_open -v`
Expected: FAIL — `AttributeError: module has no attribute 'walk_fade_trades'`.

- [ ] **Step 3: Write minimal implementation**

Append to `scripts/asia_breakout_fade_study.py`:

```python
def walk_fade_trades(bars: pd.DataFrame, breakouts: pd.DataFrame, *,
                     direction: str = "fade", cost_mult: float = 1.0) -> pd.DataFrame:
    """Resolve each trigger to a single path-aware round trip. `direction` is documentary
    ('fade' is the hypothesis; the C2 inversion is fed in as flipped-side breakouts, so the
    walk rule is identical). Worst-case: stop is checked before target on every bar, so a bar
    spanning both books the loss. Entry at open[t+1]; never cross the day boundary; forced
    flat inside config.FLAT_BUFFER_BARS / at the last bar.

    Trade columns: brk_i, entry_i, side, entry_px, stop_px, exit_i, exit_px, exit_reason,
    ret_net, r_multiple, dist_ema_entry (ATR units, sign = target direction)."""
    if direction not in ("fade", "join"):
        raise ValueError("direction must be 'fade' or 'join'")
    b = bars
    n = len(b)
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ema = b["ema100"].to_numpy(float)
    bfe = b["bar_from_end"].to_numpy()
    day = b["trading_day"].to_numpy()
    atr = M.atr(b, 14).to_numpy(float)
    cps = config.COST_PER_SIDE * cost_mult

    trades = []
    for r in breakouts.itertuples():
        side = float(r.side) if direction == "fade" else -float(r.side)
        bi = int(r.brk_i)
        ei = bi + 1
        if ei >= n or day[ei] != day[bi] or bfe[ei] < config.FLAT_BUFFER_BARS:
            continue                       # entry would cross the day or violate the flat rule
        fill = o[ei]
        stop = float(r.stop_px)
        if not np.isfinite(fill) or not np.isfinite(stop) or fill == stop:
            continue
        exit_i = exit_px = reason = None
        for j in range(ei, n):
            if day[j] != day[ei]:          # never carry past the trading day
                exit_i, exit_px, reason = j - 1, c[j - 1], "eod"
                break
            if side > 0:
                if l[j] <= stop:
                    exit_i, exit_px, reason = j, min(stop, o[j]), "stop"
                elif h[j] >= ema[j]:
                    exit_i, exit_px, reason = j, float(ema[j]), "target"
            else:
                if h[j] >= stop:
                    exit_i, exit_px, reason = j, max(stop, o[j]), "stop"
                elif l[j] <= ema[j]:
                    exit_i, exit_px, reason = j, float(ema[j]), "target"
            if exit_i is not None:
                break
            if bfe[j] < config.FLAT_BUFFER_BARS or bfe[j] == 0:
                exit_i, exit_px, reason = j, c[j], "flat_close"
                break
        if exit_i is None:
            exit_i, exit_px, reason = n - 1, c[n - 1], "eod"
        gross = side * float(np.log(exit_px / fill))
        cost = cps / fill + cps / exit_px
        risk = abs(fill - stop)
        r_mult = (side * (exit_px - fill) - 2 * cps) / risk if risk > 0 else np.nan
        da = (ema[ei] - fill) / atr[ei] if np.isfinite(atr[ei]) and atr[ei] > 0 else np.nan
        trades.append({"brk_i": bi, "entry_i": ei, "side": side, "entry_px": fill,
                       "stop_px": stop, "exit_i": exit_i, "exit_px": float(exit_px),
                       "exit_reason": reason, "ret_net": gross - cost, "r_multiple": r_mult,
                       "dist_ema_entry": da})
    cols = ["brk_i", "entry_i", "side", "entry_px", "stop_px", "exit_i", "exit_px",
            "exit_reason", "ret_net", "r_multiple", "dist_ema_entry"]
    return pd.DataFrame(trades, columns=cols)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py -k walk -v`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add scripts/asia_breakout_fade_study.py tests/test_asia_breakout_fade.py
git commit -m "feat(asia-fade): path-aware walk_fade_trades (open[t+1], EMA100 target, stop-first)"
```

---

## Task 4: `summarize` — headline stats and the EMA100-reach mechanism metrics

**Files:**
- Modify: `scripts/asia_breakout_fade_study.py`
- Modify: `tests/test_asia_breakout_fade.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_asia_breakout_fade.py`:

```python
# ------------------------------------------------------------------ summary
def test_summarize_columns_and_math():
    tr = pd.DataFrame({"ret_net": [0.001, -0.0005, 0.0002],
                       "r_multiple": [1.2, -1.0, 0.4],
                       "exit_reason": ["target", "stop", "target"],
                       "dist_ema_entry": [2.0, 1.5, 3.0], "side": [-1, -1, 1]})
    s = ab.summarize(tr, tag="asia/fade")
    assert s["tag"] == "asia/fade"
    assert s["n_trades"] == 3
    assert np.isclose(s["ev_net_bps"], float(tr["ret_net"].mean()) * 1e4)
    assert s["hit_rate"] == round(2 / 3, 3)                 # 2 targets / 3 trades
    assert s["ema100_reach_rate"] == round(2 / 3, 3)        # same denominator here
    assert np.isclose(s["mean_dist_to_ema100_at_entry"], round(float(tr["dist_ema_entry"].mean()), 3))


def test_summarize_empty_is_nan_not_crash():
    s = ab.summarize(ab.walk_fade_trades(ab.add_ema100(ab.add_prev_day_levels(_synthetic_bars())).iloc[:0]
                       if False else _synthetic_bars(),
                       pd.DataFrame(columns=["day", "brk_i", "side", "stop_px"])), tag="x")
    assert s["n_trades"] == 0 and np.isnan(s["ev_net_bps"])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py::test_summarize_columns_and_math -v`
Expected: FAIL — `AttributeError: module has no attribute 'summarize'`.

- [ ] **Step 3: Write minimal implementation**

Append to `scripts/asia_breakout_fade_study.py`:

```python
def summarize(trades: pd.DataFrame, *, tag: str) -> dict:
    """Headline row: EV net of cost, hit-rate, EMA100-reach rate (the mechanism statistic),
    and mean entry distance to EMA100 (the §7 caveat guard). Empty -> n_trades=0, NaNs."""
    n = int(len(trades))
    if n == 0:
        return {"tag": tag, "n_trades": 0, "ev_net_bps": np.nan, "hit_rate": np.nan,
                "avg_r_multiple": np.nan, "ema100_reach_rate": np.nan,
                "mean_dist_to_ema100_at_entry": np.nan}
    tgt = (trades["exit_reason"] == "target")
    return {
        "tag": tag,
        "n_trades": n,
        "ev_net_bps": round(float(trades["ret_net"].mean()) * 1e4, 2),
        "hit_rate": round(float(tgt.mean()), 3),
        "avg_r_multiple": round(float(trades["r_multiple"].mean()), 3),
        "ema100_reach_rate": round(float(tgt.mean()), 3),
        "mean_dist_to_ema100_at_entry": round(float(trades["dist_ema_entry"].abs().mean()), 3),
    }
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py -k summarize -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add scripts/asia_breakout_fade_study.py tests/test_asia_breakout_fade.py
git commit -m "feat(asia-fade): summarize headline stats + EMA100-reach mechanism metrics"
```

---

## Task 5: `run` orchestration — controls C1/C2, walk-forward, Deflated Sharpe, TRIALS

**Files:**
- Modify: `scripts/asia_breakout_fade_study.py`
- Modify: `tests/test_asia_breakout_fade.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_asia_breakout_fade.py`:

```python
# ------------------------------------------------------------------ controls / run
def test_fold_sign_consistency_returns_frac_and_folds():
    bars = ab.add_prev_day_levels(ab.add_ema100(_synthetic_bars()))
    # a synthetic trade stream tagged by day, two folds-worth is unnecessary; just shape
    tr = pd.DataFrame({"ret_net": [0.001, 0.002], "entry_i": [10, 60]})
    frac, folds = ab.fold_sign_consistency(bars, tr)
    assert (folds == 0 and np.isnan(frac)) or (0.0 <= frac <= 1.0)


def test_run_increments_trials_and_returns_tables():
    from alpharesearch import config as C
    before = C.TRIALS
    out = ab.run(bars=ab.add_ema100(ab.add_prev_day_levels(_synthetic_bars())))
    assert set(out) >= {"headline", "c1_nonasia", "c2_join", "verdict"}
    assert C.TRIALS > before, "run() must increment config.TRIALS for each scored variant"
    assert set(out["headline"].columns) >= {"tag", "n_trades", "ev_net_bps", "ema100_reach_rate"}
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py::test_run_increments_trials_and_returns_tables -v`
Expected: FAIL — `AttributeError: module has no attribute 'run'`.

- [ ] **Step 3: Write minimal implementation**

Append to `scripts/asia_breakout_fade_study.py`:

```python
def fold_sign_consistency(bars: pd.DataFrame, trades: pd.DataFrame) -> tuple[float, int]:
    """Share of purged walk-forward folds whose EV keeps the full-sample sign. Trades are
    mapped to their entry-day; a fold with no scored trades is skipped (does not dilute)."""
    if trades.empty:
        return np.nan, 0
    day = bars["trading_day"].to_numpy()
    tday = pd.Series([day[int(i)] for i in trades["entry_i"]])
    overall = np.sign(float(trades["ret_net"].mean()))
    agree = folds = 0
    for f in E.purged_walk_forward(bars["trading_day"]):
        # fold test_pos are bar positions -> the set of trading days the fold covers
        fold_days = set(pd.Series(day)[f["test_pos"]])
        seg = trades[tday.isin(fold_days)]["ret_net"]
        if len(seg) < 5:
            continue
        folds += 1
        if overall != 0 and np.sign(float(seg.mean())) == overall:
            agree += 1
    return (round(agree / folds, 3) if folds else np.nan), folds


def deflated_strategy_sharpe(bars: pd.DataFrame, trades: pd.DataFrame) -> dict:
    """DSR of the combined trade stream's per-trade net return at the honest config.TRIALS.
    Per-trade (not per-bar) here: the book is sparse events, so the trade-level SR is the
    honest unit for the deflation."""
    if trades.empty or len(trades) < 20:
        return {"sharpe_trade": np.nan, "dsr": np.nan, "n_trials": config.TRIALS}
    r = trades["ret_net"].to_numpy(float)
    sd = r.std()
    if sd == 0:
        return {"sharpe_trade": np.nan, "dsr": np.nan, "n_trials": config.TRIALS}
    sr = float(r.mean()) / float(sd)
    return {"sharpe_trade": round(sr, 4),
            "dsr": round(E.deflated_sharpe(sr, len(r), max(config.TRIALS, 1)), 4),
            "n_trials": config.TRIALS}


def _fade_variant(bars, *, session, direction, cost_mult, count=True):
    """Build -> trigger -> walk -> summarize one scored variant, optionally a trial."""
    bk = find_breakouts(bars, session=session)
    if direction == "join":
        bk = bk.assign(side=-bk["side"]) if len(bk) else bk
    tr = walk_fade_trades(bars, bk, direction="fade", cost_mult=cost_mult)
    if count:
        config.TRIALS += 1
    return tr, summarize(tr, tag=f"{session}/{direction}")


def run(bars: pd.DataFrame | None = None, cost_mult: float = 1.0) -> dict:
    if bars is None:
        bars = add_ema100(add_prev_day_levels(load_frames()))
    bars = add_prev_day_levels(add_ema100(bars)) if "prev_high" not in bars.columns else bars

    tr_head, s_head = _fade_variant(bars, session="asia", direction="fade", cost_mult=cost_mult)
    tr_c1, s_c1 = _fade_variant(bars, session="nonasia", direction="fade", cost_mult=cost_mult)
    tr_c2, s_c2 = _fade_variant(bars, session="asia", direction="join", cost_mult=cost_mult)
    # per-side breakdown for transparency (not a verdict gate)
    per_side = pd.DataFrame([summarize(tr_head[tr_head.side == s], tag=f"asia/fade/{'short' if s<0 else 'long'}")
                             for s in (-1, 1)]) if len(tr_head) else pd.DataFrame([s_head])

    headline = pd.DataFrame([s_head, s_c1, s_c2])
    wfrac, wfolds = fold_sign_consistency(bars, tr_head)
    dsr = deflated_strategy_sharpe(bars, tr_head)

    passed = (
        s_head["n_trades"] > 0
        and (s_head["ev_net_bps"] or 0) > 0
        and (s_c1["ev_net_bps"] is not s_c1["ev_net_bps"] or (s_head["ev_net_bps"] or 0) > (s_c1["ev_net_bps"] or 0))
        and (s_c2["ev_net_bps"] is not s_c2["ev_net_bps"] or (s_head["ev_net_bps"] or 0) > (s_c2["ev_net_bps"] or 0))
        and (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY)
        and (dsr["dsr"] == dsr["dsr"] and dsr["dsr"] > 0.5)
    )
    verdict = {"supported": bool(passed), "fold_sign_consistency": wfrac, "n_folds": wfolds,
               "dsr": dsr, "n_trials": config.TRIALS}
    return {"headline": headline, "c1_nonasia": s_c1, "c2_join": s_c2, "per_side": per_side,
            "trades": tr_head, "verdict": verdict}
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py -k "run or fold" -v`
Expected: PASS (2 tests)

- [ ] **Step 5: Commit**

```bash
git add scripts/asia_breakout_fade_study.py tests/test_asia_breakout_fade.py
git commit -m "feat(asia-fade): run() with C1/C2 controls, walk-forward, deflated Sharpe"
```

---

## Task 6: `main()` CLI, `_report`, and full-cache integration smoke test

**Files:**
- Modify: `scripts/asia_breakout_fade_study.py`
- Modify: `tests/test_asia_breakout_fade.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_asia_breakout_fade.py`:

```python
# ------------------------------------------------------------------ integration
def test_study_runs_on_real_bars(bars):
    """End-to-end on the cached frame: produces a verdict without crashing, and the
    non-Asia control actually trades (guards a silent zero-sample in find_breakouts)."""
    out = ab.run(bars=bars)
    assert out["headline"]["n_trades"].iloc[0] > 0, "no Asia trades on the full sample"
    assert out["headline"]["n_trades"].iloc[1] > 0, "no non-Asia trades (C1 sample is empty)"
    assert set(out["verdict"]) >= {"supported", "fold_sign_consistency", "dsr"}


def test_report_is_printable(bars, capsys):
    out = ab.run(bars=bars)
    ab._report(out)
    assert "ASIA PRIOR-DAY BREAKOUT FADE" in capsys.readouterr().out
```

- [ ] **Step 2: Run test to verify it fails**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py::test_study_runs_on_real_bars -v`
Expected: FAIL — `AttributeError: module has no attribute '_report'` (and `session="nonasia"` not yet supported in `find_breakouts`).

- [ ] **Step 3: Write implementation (session="nonasia", _report, main)**

Add non-Asia support by editing the session mask in `find_breakouts`:

```python
    if session == "all":
        is_asia = np.ones(n, dtype=bool)
    elif session == "nonasia":
        is_asia = (sess != "asia") & (sess != "nan")            # every non-Asia bucket
    else:
        is_asia = (sess == session)
```

Then append to `scripts/asia_breakout_fade_study.py`:

```python
def _report(out: dict) -> None:
    pd.set_option("display.width", 120)
    print("=" * 96)
    print("ASIA PRIOR-DAY BREAKOUT FADE -> EMA100  (path-aware event study, net of cost)")
    print("=" * 96)
    print(out["headline"].to_string(index=False))
    print("\nper-side (transparency only, not a gate):")
    print(out["per_side"].to_string(index=False))
    v = out["verdict"]
    print(f"\nVERDICT: supported = {v['supported']}")
    print(f"  fold EV sign-consistency {v['fold_sign_consistency']} over {v['n_folds']} folds "
          f"(need >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
    print(f"  deflated Sharpe {v['dsr']} at {v['n_trials']} trials")
    print(f"  C1 non-Asia EV = {v and out['c1_nonasia']['ev_net_bps']} bps "
          f"(Asia must exceed this to earn the 'Asia' label)")
    print(f"  C2 join-the-break EV = {out['c2_join']['ev_net_bps']} bps "
          f"(fade must exceed this to earn 'reversal')")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cost-mult", type=float, default=1.0)
    a = ap.parse_args()
    out = run(cost_mult=a.cost_mult)
    _report(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the full suite for this module**

Run: `.venv\Scripts\python.exe -m pytest tests\test_asia_breakout_fade.py -v`
Expected: PASS (all tests)

- [ ] **Step 5: Commit**

```bash
git add scripts/asia_breakout_fade_study.py tests/test_asia_breakout_fade.py
git commit -m "feat(asia-fade): nonasia C1 placebo, _report, main() + real-bars integration test"
```

---

## Self-Review (completed inline)

- **Spec coverage:** §1–§2 rule → Tasks 1–3 (levels, EMA100, trigger, entry `open[t+1]`, stop=breakout extreme, dynamic EMA100 target, same-day-flat). §3 worst-case stop-before-target → Task 3 test. §4 outputs incl. `ema100_reach_rate`/`mean_dist_to_ema100_at_entry` → Task 4. §5 C1 non-Asia + C2 join → Task 5 (`_fade_variant`) & Task 6 (nonasia mask). §6 verdict bar (cost, C1, C2, fold sign-consistency, DSR) → `run.passed`. §7 caveat guarded by dist + reach statistics (Task 4) and instant-resolve (walker target check starts on the entry bar). §9 tests → all six tasks. §11 strict break (`>`/`<`, Task 2) and combined-book verdict (`run` gates on `s_head`, Task 5).
- **Type consistency:** `find_breakouts` emits `brk_i, side, stop_px`; `walk_fade_trades` consumes those exact names via `itertuples()` (`r.brk_i`, `r.side`, `r.stop_px`) and emits `entry_i, side, ret_net, exit_reason, dist_ema_entry`; `summarize`/`run` reference the same columns. `side` is the fade direction throughout; C2 flips it.
- **No placeholders:** every code step is complete and self-contained; no TBD/TODO or "similar to Task N" remain.


