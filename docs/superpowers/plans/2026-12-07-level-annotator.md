# Interactive Level Annotator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A local Bokeh app that shows one random calendar week of XAUUSD M5 candles at a time and lets the user click to draw horizontal price levels and drag them, persisted to a CSV for later analysis.

**Architecture:** Pure logic (week enumeration, level store, random-week queue) lives in `alpharesearch/annotation.py` so it is unit-testable without a server; `scripts/level_annotator_app.py` does nothing but wire Bokeh glyphs, tools and callbacks to it. The CSV is the single source of truth — every UI mutation writes it and then re-renders from it.

**Tech Stack:** Python 3.13, pandas 3.1, numpy, Bokeh 3.10 (server app), pytest.

**Spec:** `docs/superpowers/specs/2026-12-07-level-annotator-design.md`

**Verified API notes** (checked against bokeh 3.10.2 in this venv, do not deviate):
- `figure` has **no** `active_drag`; activation is `fig.toolbar.active_drag = tool_or_None`.
- `doc.session_context is None` outside `bokeh serve`; that is how the app script avoids running at import time.
- `LineEditTool(renderers=[...]).dimensions = "height"` constrains dragging to vertical.
- `fig.on_event(Tap, cb)` delivers `cb.event.y` in data (price) space.
- `source.on_change("data", cb)` fires on both server- and tool-initiated edits.
- pandas 3 deprecates `DatetimeIndex.dayofweek`; use `.dt.day_of_week`.

---

### Task 1: Dependency, config constants, gitignore

**Files:**
- Modify: `requirements.txt`
- Modify: `alpharesearch/config.py` (append a new section at the end)
- Modify: `.gitignore`
- Create: `annotations/drawn_levels.csv` (header only)

- [ ] **Step 1: Pin bokeh**

Bokeh is already installed in `.venv` (3.10.2). Record it. Append to the "Reporting / notebook" block of `requirements.txt`, immediately after the `nbconvert` line:

```
bokeh==3.10.2              # interactive level-annotator app (scripts/level_annotator_app.py)
```

- [ ] **Step 2: Verify the pin matches the environment**

Run: `.venv/bin/python -c "import bokeh; print(bokeh.__version__)"`
Expected: `3.10.2`

- [ ] **Step 3: Add the constants**

Append to the end of `alpharesearch/config.py`:

```python
# ------------------------------------------------------- interactive level annotator
# See docs/superpowers/specs/2026-12-07-level-annotator-design.md
ANNOTATIONS_DIR = str(ROOT / "annotations")
DRAWN_LEVELS_PATH = str(ROOT / "annotations" / "drawn_levels.csv")
WEEK_QUEUE_PATH = str(ROOT / "annotations" / "week_queue.json")
# A week is eligible for the random rotation only if all five Mon-Fri dates printed.
WEEK_TRADING_DAYS = 5
# Stored precision. Also the identity granularity: (week_start, price) names a level.
LEVEL_PRICE_DP = 3
LEVEL_SANDBOX_PCT = 0.10     # a click further than this fraction of the week range is a typo
DELETE_TOL_PCT = 0.004       # a click within this fraction of a level deletes it
```

- [ ] **Step 4: Seed the tracked CSV and ignore the cursor**

Create `annotations/drawn_levels.csv` containing exactly one line:

```
week_start,week_end,price,created_at
```

Append to `.gitignore`:

```
# Annotator session state (the levels CSV itself IS tracked)
annotations/week_queue.json
.superpowers/
```

- [ ] **Step 5: Confirm the whole suite still collects**

Run: `.venv/bin/python -m pytest -q --collect-only 2>&1 | tail -3`
Expected: no collection errors except the known pre-existing RL optional-dependency error (baseline, not caused by this change).

- [ ] **Step 6: Commit**

```bash
git add requirements.txt alpharesearch/config.py .gitignore annotations/drawn_levels.csv
git commit -m "chore(annotator): add bokeh dependency, annotator constants and levels CSV scaffold"
```

---

### Task 2: Week enumeration

**Files:**
- Create: `alpharesearch/annotation.py`
- Create: `tests/test_annotation.py`
- Modify: `tests/conftest.py` (append the `synth_week` fixture both annotator test files use)

- [ ] **Step 1: Add the shared synthetic-week factory**

`tests/conftest.py` already exists as the place fixtures are shared from, and the app
tests in Task 5 need the same fake bars. Append to `tests/conftest.py`:

```python
def synth_week_bars(monday, n_days=5, n_bars=12, start_hour=6):
    """Fake M5 bars for `n_days` dates from `monday`, `n_bars` bars per date.

    12 bars/day keeps the frame tiny while still printing five distinct weekday dates,
    which is what the completeness rule counts. `n_days=6` adds the Saturday tail the
    real data has (the Friday session runs into early Saturday HKT).
    """
    idx = pd.DatetimeIndex([])
    for d in range(n_days):
        idx = idx.append(pd.date_range(
            pd.Timestamp(monday) + pd.Timedelta(days=d, hours=start_hour),
            periods=n_bars, freq="5min"))
    px = 100.0 + np.arange(len(idx)) * 0.01
    return pd.DataFrame({"open": px, "high": px + 1.0, "low": px - 1.0,
                         "close": px + 0.5, "volume": 0.0}, index=idx)


@pytest.fixture
def synth_week():
    """Factory form of `synth_week_bars`, for tests that build their own weeks."""
    return synth_week_bars
```

Also add `import numpy as np` and `import pandas as pd` to the existing imports at the
top of `tests/conftest.py` (it currently imports only `pytest` and `alpharesearch.data`).

- [ ] **Step 2: Write the failing tests**

Create `tests/test_annotation.py`. It imports nothing from `conftest` — the synthetic
bars arrive through the `synth_week` fixture defined in Step 1:

```python
"""Week enumeration, level store and random-week queue for the interactive annotator.

Everything here is pure pandas/numpy so the rules can be tested without a Bokeh
server. Spec: docs/superpowers/specs/2026-12-07-level-annotator-design.md
"""
import numpy as np
import pandas as pd
import pytest

from alpharesearch import annotation as an
```


class TestEnumerateWeeks:
    def test_one_full_week_gives_one_row(self, synth_week):
        w = an.enumerate_weeks(synth_week("2025-03-10"))
        assert len(w) == 1
        row = w.iloc[0]
        assert row["monday"] == pd.Timestamp("2025-03-10")
        assert row["week_start"] == pd.Timestamp("2025-03-10 06:00")
        assert row["week_end"] == pd.Timestamp("2025-03-14 06:55")
        assert row["n_bars"] == 60

    def test_week_spanning_year_boundary_is_not_split(self, synth_week):
        # Mon 2025-12-29 .. Fri 2026-01-02 is a single calendar week.
        w = an.enumerate_weeks(synth_week("2025-12-29"))
        assert len(w) == 1
        assert w.iloc[0]["monday"] == pd.Timestamp("2025-12-29")

    def test_incomplete_week_is_excluded(self, synth_week):
        assert an.enumerate_weeks(synth_week("2025-03-10", n_days=3)).empty

    def test_saturday_tail_bars_do_not_change_the_count(self, synth_week):
        # Five weekday dates plus a Saturday tail (the real data has one: the Friday
        # session runs to ~05:00 HKT Saturday). The tail must not disqualify the week.
        assert len(an.enumerate_weeks(synth_week("2025-03-10", n_days=6))) == 1

    def test_weeks_sorted_and_unique(self, synth_week):
        bars = pd.concat([synth_week("2025-03-10"), synth_week("2025-03-03")])
        w = an.enumerate_weeks(bars)
        assert list(w["monday"]) == [pd.Timestamp("2025-03-03"), pd.Timestamp("2025-03-10")]
        assert w["monday"].is_unique

    def test_saturday_only_bars_do_not_form_a_week(self):
        idx = pd.date_range("2025-03-15 06:00", periods=10, freq="5min")  # a Saturday
        bars = pd.DataFrame({"open": 1.0, "high": 2.0, "low": 0.5,
                             "close": 1.5, "volume": 0.0}, index=idx)
        assert an.enumerate_weeks(bars).empty
```

- [ ] **Step 3: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_annotation.py -q`
Expected: `ModuleNotFoundError` / `AttributeError` on `alpharesearch.annotation`.

- [ ] **Step 4: Implement the module**

Create `alpharesearch/annotation.py`:

```python
"""Hand-drawn price levels: calendar-week enumeration, the level store, the rotation.

Pure logic for the interactive annotator. No Bokeh import, so every rule below is
unit-testable without a server. Spec:
docs/superpowers/specs/2026-12-07-level-annotator-design.md
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config


class MalformedLevelsError(ValueError):
    """The levels CSV cannot be trusted. Callers must NOT overwrite it in that state:
    it may hold hours of hand annotation, and silently replacing it is the one
    unrecoverable failure this tool has."""


def enumerate_weeks(bars: pd.DataFrame,
                    min_days: int = config.WEEK_TRADING_DAYS) -> pd.DataFrame:
    """Calendar (Mon-Sun) weeks that printed at least `min_days` weekday sessions.

    A week is a `W-SUN` bucket of the naive HKT bar timestamps, so it runs from the
    Monday 06:00 HKT open to the following Monday's early bars. Only Monday-Friday
    dates count toward completeness: the Friday session spills into small hours
    Saturday, and those tail bars must not read as a sixth trading day.

    Returns one row per eligible week with columns
    `monday`, `week_start`, `week_end`, `n_bars`, ordered by `monday`.
    """
    ts = pd.DataFrame({"week": bars.index.to_period("W-SUN"),
                       "day": bars.index.normalize(),
                       "ts": bars.index})
    weekdays = ts[ts["ts"].dt.day_of_week <= 4]
    out = ts.groupby("week", sort=True).agg(
        week_start=("ts", "min"), week_end=("ts", "max"), n_bars=("ts", "size"))
    out["n_days"] = weekdays.groupby("week")["day"].nunique()
    out = out[out["n_days"] >= min_days]
    out["monday"] = [p.start_time for p in out.index]
    return (out.drop(columns="n_days")
               .reset_index(drop=True)
               .sort_values("monday")
               .reset_index(drop=True))
```

- [ ] **Step 5: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_annotation.py -q`
Expected: `6 passed` (the `TestEnumerateWeeks` cases).

- [ ] **Step 6: Sanity-check against the real data**

Run:

```bash
.venv/bin/python -c "
from alpharesearch.data import load_bars
from alpharesearch.annotation import enumerate_weeks
w = enumerate_weeks(load_bars())
print(len(w), 'eligible weeks'); print(w.head(2).to_string()); print(w['n_bars'].describe())
"
```

Expected: roughly 97 eligible weeks out of 98 buckets, ~1,380 bars in a typical week,
and every `monday` falling on a Monday.

- [ ] **Step 7: Commit**

```bash
git add alpharesearch/annotation.py tests/test_annotation.py tests/conftest.py
git commit -m "feat(annotator): calendar-week enumeration with Mon-Fri completeness rule"
```

---

### Task 3: The level store (CSV read / add / move / delete)

**Files:**
- Modify: `alpharesearch/annotation.py`
- Modify: `tests/test_annotation.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_annotation.py`:

```python
class TestLevelStore:
    def test_missing_file_loads_empty(self, tmp_path):
        got = an.load_levels(tmp_path / "nope.csv")
        assert got.empty
        assert list(got.columns) == an.LEVEL_COLUMNS

    def test_append_then_load_roundtrip(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.5123,
                        created_at="2026-12-07 15:04:00")
        got = an.load_levels(p)
        assert len(got) == 1
        assert got.loc[0, "price"] == 2640.512          # rounded to LEVEL_PRICE_DP
        assert got.loc[0, "week_start"] == pd.Timestamp("2025-03-10 06:00")
        assert got.loc[0, "created_at"] == pd.Timestamp("2026-12-07 15:04:00")

    def test_duplicate_level_in_same_week_is_a_noop(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.512)
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.512)
        assert len(an.load_levels(p)) == 1

    def test_same_price_in_a_different_week_is_a_new_row(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.5)
        an.append_level(p, "2025-03-17 06:00", "2025-03-21 06:55", 2640.5)
        assert len(an.load_levels(p)) == 2

    def test_levels_for_week_scopes_and_sorts(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2650.0)
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2610.0)
        an.append_level(p, "2025-03-17 06:00", "2025-03-21 06:55", 2620.0)
        got = an.levels_for_week(p, "2025-03-10 06:00")
        assert list(got["price"]) == [2610.0, 2650.0]

    def test_update_moves_the_price(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.0)
        an.update_level(p, "2025-03-10 06:00", 2640.0, 2645.5)
        assert list(an.levels_for_week(p, "2025-03-10 06:00")["price"]) == [2645.5]

    def test_update_onto_an_existing_level_collapses_rather_than_duplicates(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.0)
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2650.0)
        an.update_level(p, "2025-03-10 06:00", 2640.0, 2650.0)
        assert list(an.levels_for_week(p, "2025-03-10 06:00")["price"]) == [2650.0]

    def test_update_of_an_absent_level_raises(self, tmp_path):
        p = tmp_path / "levels.csv"
        with pytest.raises(KeyError):
            an.update_level(p, "2025-03-10 06:00", 2640.0, 2650.0)

    def test_delete_removes_exactly_one_row(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.0)
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2650.0)
        an.delete_level(p, "2025-03-10 06:00", 2640.0)
        assert list(an.levels_for_week(p, "2025-03-10 06:00")["price"]) == [2650.0]

    def test_delete_is_idempotent(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.0)
        an.delete_level(p, "2025-03-10 06:00", 9999.0)
        assert len(an.load_levels(p)) == 1

    def test_write_leaves_no_temp_files(self, tmp_path):
        p = tmp_path / "levels.csv"
        an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", 2640.0)
        assert sorted(f.name for f in tmp_path.iterdir()) == ["levels.csv"]

    def test_non_finite_price_is_rejected(self, tmp_path):
        p = tmp_path / "levels.csv"
        with pytest.raises(ValueError):
            an.append_level(p, "2025-03-10 06:00", "2025-03-14 06:55", float("nan"))

    def test_malformed_file_raises_and_is_not_rewritten(self, tmp_path):
        p = tmp_path / "levels.csv"
        p.write_text("week_start,week_end,price,created_at\n"
                     "not-a-date,2025-03-14 06:55,2640.0,2026-12-07 15:04:00\n")
        before = p.read_text()
        with pytest.raises(an.MalformedLevelsError) as exc:
            an.load_levels(p)
        assert str(p) in str(exc.value)
        assert p.read_text() == before                 # untouched

    def test_missing_column_raises(self, tmp_path):
        p = tmp_path / "levels.csv"
        p.write_text("week_start,price\n2025-03-10 06:00,2640.0\n")
        with pytest.raises(an.MalformedLevelsError):
            an.load_levels(p)

    def test_error_names_the_offending_row(self, tmp_path):
        p = tmp_path / "levels.csv"
        p.write_text("week_start,week_end,price,created_at\n"
                     "2025-03-10 06:00,2025-03-14 06:55,2640.0,2026-12-07 15:04:00\n"
                     "2025-03-10 06:00,2025-03-14 06:55,abc,2026-12-07 15:04:00\n")
        with pytest.raises(an.MalformedLevelsError) as exc:
            an.load_levels(p)
        assert "3" in str(exc.value)                   # data row 2 == physical line 3


class TestValidatePrice:
    def test_inside_the_range_is_fine(self):
        an.validate_price(100.0, week_low=98.0, week_high=102.0)

    def test_within_the_sandbox_is_fine(self):
        # range 4.0, sandbox 10% -> 0.4 of slack
        an.validate_price(102.3, week_low=98.0, week_high=102.0)

    def test_outside_the_sandbox_is_rejected(self):
        with pytest.raises(ValueError):
            an.validate_price(2640.0, week_low=98.0, week_high=102.0)

    def test_zero_and_nan_are_rejected(self):
        for bad in (0.0, -1.0, float("nan"), float("inf")):
            with pytest.raises(ValueError):
                an.validate_price(bad, week_low=98.0, week_high=102.0)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_annotation.py -q -k "LevelStore or ValidatePrice"`
Expected: failures of the form `AttributeError: module 'alpharesearch.annotation' has no attribute 'load_levels'`.

- [ ] **Step 3: Implement the store**

Append to `alpharesearch/annotation.py`:

```python
LEVEL_COLUMNS = ["week_start", "week_end", "price", "created_at"]


def _empty_levels() -> pd.DataFrame:
    return pd.DataFrame({
        "week_start": pd.Series(dtype="datetime64[ns]"),
        "week_end": pd.Series(dtype="datetime64[ns]"),
        "price": pd.Series(dtype="float64"),
        "created_at": pd.Series(dtype="datetime64[ns]"),
    })


def load_levels(path: str | Path = config.DRAWN_LEVELS_PATH) -> pd.DataFrame:
    """Read the levels CSV. An absent file means no levels yet; a damaged one is fatal.

    Damaged input raises `MalformedLevelsError` rather than being repaired, because the
    only repair available is to overwrite, and overwriting is how an afternoon of
    hand-drawn levels would get silently destroyed.
    """
    p = Path(path)
    if not p.exists():
        return _empty_levels()
    try:
        raw = pd.read_csv(p)
    except pd.errors.ParserError as exc:
        raise MalformedLevelsError(f"{p}: cannot be parsed as CSV ({exc})") from exc
    missing = [c for c in LEVEL_COLUMNS if c not in raw.columns]
    if missing:
        raise MalformedLevelsError(f"{p}: missing column(s) {missing}; refusing to overwrite")
    out = raw[LEVEL_COLUMNS].copy()
    for col in ("week_start", "week_end", "created_at"):
        out[col] = pd.to_datetime(out[col], errors="coerce")
    out["price"] = pd.to_numeric(out["price"], errors="coerce").round(config.LEVEL_PRICE_DP)
    bad = out[["week_start", "week_end", "price"]].isna().any(axis=1)
    if bad.any():
        rows = (np.flatnonzero(bad.to_numpy()) + 2).tolist()   # +2: 1-based, plus header
        raise MalformedLevelsError(
            f"{p}: unusable values on line(s) {rows}; refusing to overwrite")
    return out.reset_index(drop=True)


def _write_levels(path: str | Path, frame: pd.DataFrame) -> None:
    """Replace the CSV atomically so an interrupted write cannot truncate it."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".drawn_levels.", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="") as fh:
            frame[LEVEL_COLUMNS].astype(str).to_csv(fh, index=False)
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _key(price) -> float:
    return round(float(price), config.LEVEL_PRICE_DP)


def _find(frame: pd.DataFrame, week_start, price):
    if frame.empty:
        return None
    hit = frame[(frame["week_start"] == pd.Timestamp(week_start))
                & (frame["price"] == _key(price))]
    return None if hit.empty else hit.index[0]


def append_level(path, week_start, week_end, price, created_at=None) -> pd.DataFrame:
    """Add one level. Drawing the same level twice is a no-op, not a duplicate row."""
    frame = load_levels(path)
    price = _key(price)
    if not np.isfinite(price):
        raise ValueError(f"price must be finite, got {price}")
    if _find(frame, week_start, price) is not None:
        return frame
    stamp = pd.Timestamp(created_at) if created_at is not None else pd.Timestamp.now().round("s")
    row = pd.DataFrame([{"week_start": pd.Timestamp(week_start),
                         "week_end": pd.Timestamp(week_end),
                         "price": price, "created_at": stamp}])
    out = pd.concat([frame, row], ignore_index=True).sort_values("price").reset_index(drop=True)
    _write_levels(path, out)
    return out


def update_level(path, week_start, old_price, new_price) -> pd.DataFrame:
    """Reprice a level, addressed by (week_start, old_price).

    Dragging onto a price that already has a level collapses the two instead of
    storing the same level twice.
    """
    frame = load_levels(path)
    i = _find(frame, week_start, old_price)
    if i is None:
        raise KeyError(f"no level at {old_price} in the week starting {week_start}")
    new_price = _key(new_price)
    if not np.isfinite(new_price):
        raise ValueError(f"price must be finite, got {new_price}")
    out = frame.copy()
    j = _find(out, week_start, new_price)
    if j is not None and j != i:
        out = out.drop(index=i)
    else:
        out.loc[i, "price"] = new_price
    _write_levels(path, out.sort_values("price").reset_index(drop=True))
    return out.sort_values("price").reset_index(drop=True)


def delete_level(path, week_start, price) -> pd.DataFrame:
    """Remove one level. Deleting an already-absent level is a no-op."""
    frame = load_levels(path)
    i = _find(frame, week_start, price)
    if i is None:
        return frame
    out = frame.drop(index=i).reset_index(drop=True)
    _write_levels(path, out)
    return out


def levels_for_week(path, week_start) -> pd.DataFrame:
    """This week's levels, cheapest first."""
    frame = load_levels(path)
    sel = frame[frame["week_start"] == pd.Timestamp(week_start)]
    return sel.sort_values("price").reset_index(drop=True)


def validate_price(price, week_low, week_high,
                   pct: float = config.LEVEL_SANDBOX_PCT) -> None:
    """Raise unless `price` could plausibly be a level the user meant to mark.

    A stray click far from the printed range is a mis-click, not a support level, and
    persisting it would put a phantom row in the analysis file.
    """
    price, lo, hi = float(price), float(week_low), float(week_high)
    if not np.isfinite(price) or price <= 0:
        raise ValueError(f"price must be finite and positive, got {price}")
    span = max(hi - lo, 1e-9)
    pad = pct * span
    if not (lo - pad <= price <= hi + pad):
        raise ValueError(
            f"price {price} is more than {pct:.0%} outside the week range [{lo}, {hi}]")
```

Also add the missing stdlib imports at the top of `alpharesearch/annotation.py`, so the
module imports `os`, `tempfile` and `Path` alongside what is already there:

```python
import os
import tempfile
from pathlib import Path
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_annotation.py -q`
Expected: all passed (26 tests across the three classes).

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/annotation.py tests/test_annotation.py
git commit -m "feat(annotator): atomic per-week level store with duplicate and malformed-input rules"
```

---

### Task 4: Random-week rotation

**Files:**
- Modify: `alpharesearch/annotation.py`
- Modify: `tests/test_annotation.py`

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_annotation.py`:

```python
def three_week_frame():
    mondays = pd.to_datetime(["2025-03-03", "2025-03-10", "2025-03-17"])
    return pd.DataFrame({"monday": mondays})


class TestWeekQueue:
    def test_first_pass_shows_every_week_once(self, tmp_path):
        p = tmp_path / "queue.json"
        weeks = three_week_frame()
        seen = [an.next_week(p, weeks, rng=np.random.default_rng(0))["monday"]
                for _ in range(3)]
        assert len(set(seen)) == 3

    def test_queue_reshuffles_after_being_emptied(self, tmp_path):
        p = tmp_path / "queue.json"
        weeks = three_week_frame()
        first = [an.next_week(p, weeks, rng=np.random.default_rng(0))["monday"]
                 for _ in range(3)]
        fourth = an.next_week(p, weeks, rng=np.random.default_rng(0))["monday"]
        assert fourth in set(first)                    # a new pass has begun

    def test_cursor_shrinks_as_weeks_are_shown(self, tmp_path):
        p = tmp_path / "queue.json"
        weeks = three_week_frame()
        an.next_week(p, weeks, rng=np.random.default_rng(0))
        assert len(an.load_queue(p, weeks)) == 2

    def test_cursor_survives_a_restart(self, tmp_path):
        p = tmp_path / "queue.json"
        weeks = three_week_frame()
        shown = [an.next_week(p, weeks, rng=np.random.default_rng(0))["monday"]
                 for _ in range(2)]
        # A fresh call with the same file must not re-offer a week already shown.
        third = an.next_week(tmp_path / "queue.json", weeks,
                             rng=np.random.default_rng(0))["monday"]
        assert third not in shown
        assert len(set(shown + [third])) == 3

    def test_stale_entries_are_dropped_and_the_queue_refills(self, tmp_path):
        p = tmp_path / "queue.json"
        weeks = three_week_frame()
        p.write_text('{"pending": ["1999-01-04T00:00:00"]}')
        assert len(an.load_queue(p, weeks)) == 3

    def test_damaged_queue_raises(self, tmp_path):
        p = tmp_path / "queue.json"
        p.write_text("{not json")
        with pytest.raises(an.MalformedLevelsError):
            an.load_queue(p, three_week_frame())

    def test_next_week_row_matches_the_bars(self, tmp_path, synth_week):
        bars = pd.concat([synth_week("2025-03-03"), synth_week("2025-03-10")])
        weeks = an.enumerate_weeks(bars)
        row = an.next_week(tmp_path / "queue.json", weeks, rng=np.random.default_rng(0))
        sel = bars[(bars.index >= row["monday"])
                   & (bars.index < row["monday"] + pd.Timedelta(days=7))]
        assert row["week_start"] == sel.index.min()
        assert row["week_end"] == sel.index.max()
        assert row["n_bars"] == len(sel)
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_annotation.py -q -k WeekQueue`
Expected: `AttributeError: module 'alpharesearch.annotation' has no attribute 'next_week'`.

- [ ] **Step 3: Implement the rotation**

Add `json` to the stdlib imports at the top of `alpharesearch/annotation.py`:

```python
import json
```

Then append:

```python
def load_queue(path: str | Path = config.WEEK_QUEUE_PATH,
               weeks: pd.DataFrame | None = None, rng=None) -> list[str]:
    """Weeks still to be shown, as ISO monday strings.

    Entries for weeks that are no longer in the data are dropped, so a shorter CSV
    cannot make the rotation hand out a week that does not exist. When nothing valid is
    left the queue is reshuffled, which is what makes "no repeats, then start over"
    survive a restart.
    """
    known = {m.isoformat() for m in weeks["monday"]}
    p = Path(path)
    pending: list[str] = []
    if p.exists():
        try:
            pending = json.loads(p.read_text()).get("pending", [])
        except (json.JSONDecodeError, OSError) as exc:
            raise MalformedLevelsError(f"{p}: unreadable week queue ({exc})") from exc
    pending = [m for m in pending if m in known]
    return pending if pending else _refill(p, sorted(known), rng)


def _refill(path: Path, mondays: list[str], rng=None) -> list[str]:
    return _save_queue(path, _shuffled(mondays, rng))


def _shuffled(mondays: list[str], rng=None) -> list[str]:
    rng = np.random.default_rng() if rng is None else rng
    return [mondays[i] for i in rng.permutation(len(mondays))]


def _save_queue(path: str | Path, pending: list[str]) -> list[str]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"pending": list(pending)}, indent=1))
    return list(pending)


def next_week(path: str | Path = config.WEEK_QUEUE_PATH,
              weeks: pd.DataFrame | None = None, rng=None) -> pd.Series:
    """Pop the next week to display; reshuffle the whole rotation once it empties."""
    pending = load_queue(path, weeks, rng=rng)
    monday = pending[0]
    _save_queue(path, pending[1:])
    hit = weeks[weeks["monday"] == pd.Timestamp(monday)]
    if hit.empty:                                  # defensive: load_queue filters this out
        raise KeyError(f"week {monday} is not in the enumerated weeks")
    return hit.iloc[0]
```

`_shuffled` uses `rng.permutation` on positions rather than `rng.shuffle` on the list,
because shuffling a Python list of strings through numpy is the kind of thing that
silently returns an unshuffled copy.

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_annotation.py -q`
Expected: all passed. If `test_first_pass_shows_every_week_once` fails because a seeded
rng repeated a week, that means the refill path was taken too early — check that
`_save_queue(path, pending[1:])` writes the empty list rather than refilling.

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/annotation.py tests/test_annotation.py
git commit -m "feat(annotator): seeded random-week rotation with a persisted cursor"
```

---

### Task 5: The Bokeh app

**Files:**
- Create: `scripts/level_annotator_app.py`
- Create: `tests/test_level_annotator_app.py`

- [ ] **Step 1: Write the failing smoke tests**

Create `tests/test_level_annotator_app.py`:

```python
"""Smoke tests for the annotator app: wiring, mode switching and the draw/drag/delete
callbacks. These drive the callback functions directly with synthetic events, so they
catch Bokeh API drift and logic bugs without a browser. Drag *feel* is checked by hand
(see Task 6); nothing here proves the pixels.
"""
import importlib.util
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from bokeh.document import Document

from alpharesearch import annotation as an

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def app():
    spec = importlib.util.spec_from_file_location(
        "level_annotator_app", str(ROOT / "scripts" / "level_annotator_app.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ctx(tmp_path, synth_week, app):
    """A live app over three synthetic weeks, with the first week loaded."""
    bars = pd.concat([synth_week("2025-03-03"), synth_week("2025-03-10"),
                      synth_week("2025-03-17")])
    doc = Document()
    out = app.init(doc, bars=bars, levels_path=tmp_path / "levels.csv",
                   queue_path=tmp_path / "queue.json", rng=np.random.default_rng(0))
    out["doc"] = doc
    return out


def click(ctx, app, price, mode):
    app._set_mode(ctx, mode)
    app._on_tap(ctx, types.SimpleNamespace(x=ctx["x0"], y=price))


class TestBuild:
    def test_root_is_added_and_a_week_is_loaded(self, ctx):
        assert len(ctx["doc"].roots) == 1
        assert ctx["monday"] in [pd.Timestamp("2025-03-03"), pd.Timestamp("2025-03-10"),
                                pd.Timestamp("2025-03-17")]
        assert len(ctx["bar_src"].data["open"]) == 60        # 5 days x 12 bars

    def test_add_mode_is_the_default(self, ctx):
        assert ctx["mode"] == "add"
        assert ctx["fig"].toolbar.active_drag is ctx["tools"]["pan"]
        assert ctx["tools"]["edit"].visible is False

    def test_no_lines_are_rendered_for_a_fresh_week(self, ctx):
        assert an.levels_for_week(ctx["levels_path"], ctx["week_start"]).empty
        assert ctx["prices"] == []


class TestModeSwitching:
    def test_move_mode_activates_the_edit_tool(self, ctx, app):
        app._set_mode(ctx, "move")
        assert ctx["fig"].toolbar.active_drag is ctx["tools"]["edit"]
        assert ctx["tools"]["edit"].visible is True
        assert ctx["handles"].visible is True

    def test_leaving_move_mode_gives_the_drag_back_to_pan(self, ctx, app):
        app._set_mode(ctx, "move")
        app._set_mode(ctx, "add")
        assert ctx["fig"].toolbar.active_drag is ctx["tools"]["pan"]
        assert ctx["handles"].visible is False


class TestAddAndDelete:
    def test_click_adds_one_level(self, ctx, app):
        click(ctx, app, 101.5, "add")
        assert list(an.levels_for_week(ctx["levels_path"], ctx["week_start"])["price"]) == [101.5]
        assert ctx["prices"] == [101.5]
        assert ctx["line_renderers"][0].visible is True

    def test_two_clicks_add_two_levels(self, ctx, app):
        click(ctx, app, 101.0, "add")
        click(ctx, app, 100.0, "add")
        assert ctx["prices"] == [100.0, 101.0]          # rendered low to high

    def test_clicking_the_same_price_twice_does_not_duplicate(self, ctx, app):
        click(ctx, app, 101.5, "add")
        click(ctx, app, 101.5, "add")
        assert len(an.levels_for_week(ctx["levels_path"], ctx["week_start"])) == 1

    def test_a_click_far_outside_the_week_range_is_not_saved(self, ctx, app):
        click(ctx, app, 9000.0, "add")
        assert an.levels_for_week(ctx["levels_path"], ctx["week_start"]).empty
        assert "outside" in ctx["status"].text          # the user is told why

    def test_delete_click_near_a_line_removes_it(self, ctx, app):
        click(ctx, app, 101.0, "add")
        click(ctx, app, 101.0004, "delete")             # within DELETE_TOL_PCT of the line
        assert an.levels_for_week(ctx["levels_path"], ctx["week_start"]).empty

    def test_delete_click_in_blank_space_keeps_the_line(self, ctx, app):
        click(ctx, app, 101.0, "add")
        click(ctx, app, 98.0, "delete")                 # nowhere near the line
        assert ctx["prices"] == [101.0]


class TestDrag:
    def test_dragging_a_line_rewrites_the_row(self, ctx, app):
        click(ctx, app, 101.0, "add")
        app._set_mode(ctx, "move")
        i = ctx["prices"].index(101.0)
        ctx["line_srcs"][i].data = {"x": [ctx["x0"], ctx["x1"]], "y": [101.75, 101.75]}
        assert list(an.levels_for_week(ctx["levels_path"], ctx["week_start"])["price"]) == [101.75]
        assert ctx["prices"] == [101.75]

    def test_dragging_beyond_the_sandbox_snaps_back(self, ctx, app):
        click(ctx, app, 101.0, "add")
        app._set_mode(ctx, "move")
        i = ctx["prices"].index(101.0)
        ctx["line_srcs"][i].data = {"x": [ctx["x0"], ctx["x1"]], "y": [9000.0, 9000.0]}
        assert list(an.levels_for_week(ctx["levels_path"], ctx["week_start"])["price"]) == [101.0]
        assert ctx["prices"] == [101.0]                 # the on-screen line is restored

    def test_editing_is_ignored_outside_move_mode(self, ctx, app):
        click(ctx, app, 101.0, "add")
        i = ctx["prices"].index(101.0)
        ctx["line_srcs"][i].data = {"x": [ctx["x0"], ctx["x1"]], "y": [101.75, 101.75]}
        assert list(an.levels_for_week(ctx["levels_path"], ctx["week_start"])["price"]) == [101.0]


class TestRandomWeekButton:
    def test_each_press_shows_a_different_week_until_the_rotation_wraps(self, ctx, app):
        seen = [ctx["monday"]]
        for _ in range(3):
            app._random_week(ctx)
            seen.append(ctx["monday"])
        assert len(set(seen[:3])) == 3                 # no repeats before the wrap
        assert len(an.load_queue(ctx["queue_path"], ctx["weeks"])) == 2   # refilled, then popped

    def test_loading_a_week_resets_the_view_to_auto_range(self, ctx, app):
        ctx["fig"].x_range.start = 0.0                  # simulate a user zoom
        app._random_week(ctx)
        assert np.isnan(ctx["fig"].x_range.start)


class TestStartupErrors:
    def test_a_damaged_levels_file_stops_the_app_from_starting(self, tmp_path, app, synth_week):
        bars = pd.concat([synth_week("2025-03-03"), synth_week("2025-03-10")])
        p = tmp_path / "levels.csv"
        p.write_text("week_start,week_end,price,created_at\noops,x,y,z\n")
        with pytest.raises(an.MalformedLevelsError):
            app.init(Document(), bars=bars, levels_path=p,
                     queue_path=tmp_path / "q.json", rng=np.random.default_rng(0))

    def test_no_complete_weeks_raises_rather_than_showing_an_empty_chart(self, tmp_path, app, synth_week):
        with pytest.raises(RuntimeError, match="no complete"):
            app.init(Document(), bars=synth_week("2025-03-03", n_days=2),
                     levels_path=tmp_path / "levels.csv",
                     queue_path=tmp_path / "q.json", rng=np.random.default_rng(0))
```

- [ ] **Step 2: Run them to verify they fail**

Run: `.venv/bin/python -m pytest tests/test_level_annotator_app.py -q`
Expected: `FileNotFoundError` for `scripts/level_annotator_app.py`.

- [ ] **Step 3: Write the app**

Create `scripts/level_annotator_app.py`:

```python
"""Interactive level annotator: weekly XAUUSD candles you draw price lines on.

Launch:  .venv/bin/bokeh serve scripts/level_annotator_app.py --show
Design:  docs/superpowers/specs/2026-12-07-level-annotator-design.md

The CSV store is the source of truth. Every gesture writes it and then re-renders from
it (`_sync`), so what is on screen can never disagree with what a later study reads.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
from bokeh.events import Tap
from bokeh.io import curdoc
from bokeh.layouts import column, row
from bokeh.models import (BoxZoomTool, Button, ColumnDataSource, DataRange1d, Div,
                          HoverTool, Label, LineEditTool, PanTool, ResetTool,
                          WheelZoomTool)
from bokeh.plotting import figure

from alpharesearch import config
from alpharesearch.annotation import (append_level, delete_level, enumerate_weeks,
                                      levels_for_week, next_week, update_level,
                                      validate_price)
from alpharesearch.data import load_bars

BAR = pd.Timedelta(minutes=5)
UP, DOWN = "#26a69a", "#ef5350"
LINE_COLOR = "#e8b339"
POOL_MIN = 12                      # pre-made renderers so drawing feels instant
NAN = float("nan")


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


def build_app(bars, weeks, levels_path, queue_path, rng=None):
    """Create the document contents and return (layout, ctx)."""
    rng = np.random.default_rng() if rng is None else rng
    fig = figure(x_axis_type="datetime",
                 x_range=DataRange1d(range_padding=0.01),
                 y_range=DataRange1d(range_padding=0.05),
                 width=1180, height=620,
                 tools=[PanTool(), WheelZoomTool(), BoxZoomTool(), ResetTool()],
                 output_backend="webgl")          # ~1,400 candles per week
    # Look the tools up by type rather than unpacking fig.tools: figure() is free to
    # expand or reorder the list it is handed, and an unpack would break silently-ish.
    pan = next(t for t in fig.tools if isinstance(t, PanTool))
    wheel = next(t for t in fig.tools if isinstance(t, WheelZoomTool))
    box = next(t for t in fig.tools if isinstance(t, BoxZoomTool))
    reset = next(t for t in fig.tools if isinstance(t, ResetTool))
    bar_src = ColumnDataSource(data=candle_data(bars.iloc[:0]))
    bodies = fig.quad(left="left", right="right", top="top", bottom="bottom",
                      fill_color="color", line_color="color", source=bar_src,
                      name="bodies")
    fig.segment(x0="left", y0="lo", x1="right", y1="hi", line_color="color",
                source=bar_src, name="wicks")
    fig.add_tools(HoverTool(renderers=[bodies], mode="vline", tooltips=[
        ("time", "@stamp"), ("open", "@open{0.000}"), ("high", "@high{0.000}"),
        ("low", "@low{0.000}"), ("close", "@close{0.000}")]))

    handle_src = ColumnDataSource(data={"x": [], "y": []})
    handles = fig.circle(x="x", y="y", source=handle_src, size=8, line_color=LINE_COLOR,
                         fill_color=None, visible=False, name="handles")
    ctx = {"bars": bars, "weeks": weeks, "levels_path": str(levels_path),
           "queue_path": str(queue_path), "rng": rng, "fig": fig,
           "bar_src": bar_src, "handle_src": handle_src, "handles": handles,
           "line_srcs": [], "line_renderers": [], "labels": [], "prices": [],
           "tools": {"pan": pan, "wheel": wheel, "box": box, "reset": reset},
           "mode": "add", "syncing": False, "monday": None, "week_start": None,
           "week_end": None, "x0": None, "x1": None, "lo": NAN, "hi": NAN}

    edit = LineEditTool(dimensions="height", renderers=[], intersection_renderer=handles)
    fig.add_tools(edit)
    ctx["tools"]["edit"] = edit

    for _ in range(POOL_MIN):
        _add_level_slot(ctx)

    title = Div(text="", sizing_mode="stretch_width")
    info = Div(text="", sizing_mode="stretch_width")
    status = Div(text="", sizing_mode="stretch_width")
    buttons = {}
    for mode, label in (("add", "Add line"), ("move", "Move line"), ("delete", "Delete line")):
        b = Button(label=label, name=mode)
        b.on_click(lambda ev, m=mode: _set_mode(ctx, m))
        buttons[mode] = b
        ctx["tools"].setdefault("buttons", {})[mode] = b
    rnd = Button(label="Random week")
    rnd.on_click(lambda ev: _random_week(ctx))

    fig.on_event(Tap, lambda ev: _on_tap(ctx, ev))
    ctx["title"], ctx["info"], ctx["status"] = title, info, status
    ctx["mode_buttons"] = buttons
    ctx["random_button"] = rnd
    layout = column(title,
                    row(*buttons.values()),
                    fig,
                    column(rnd, info, status),
                    sizing_mode="stretch_width")
    _set_mode(ctx, "add")
    return layout, ctx


def _add_level_slot(ctx):
    """One more (line renderer, price label) pair in the pool."""
    i = len(ctx["line_srcs"])
    src = ColumnDataSource(data={"x": [], "y": []})
    renderer = ctx["fig"].line(x="x", y="y", source=src, color=LINE_COLOR,
                               line_width=2, visible=False, name=f"level{i}")
    src.on_change("data", _on_edit(ctx, i))
    label = Label(x=NAN, y=NAN, text="", x_units="data", y_units="data",
                  text_color=LINE_COLOR, text_font_size="11px",
                  render_mode="css", visible=False)
    ctx["fig"].add_layout(label)
    ctx["line_srcs"].append(src)
    ctx["line_renderers"].append(renderer)
    ctx["labels"].append(label)
    ctx["tools"]["edit"].renderers = list(ctx["line_renderers"])


def _ensure_pool(ctx, k):
    while len(ctx["line_srcs"]) < k:
        _add_level_slot(ctx)


def _set_mode(ctx, mode):
    """Exactly one gesture at a time: placing, dragging and panning all want the left button."""
    assert mode in ("add", "move", "delete"), mode
    ctx["mode"] = mode
    ctx["fig"].toolbar.active_drag = (ctx["tools"]["edit"] if mode == "move"
                                      else ctx["tools"]["pan"])
    ctx["tools"]["edit"].visible = mode == "move"
    ctx["handles"].visible = mode == "move"
    for m, b in ctx["mode_buttons"].items():
        b.button_type = "primary" if m == mode else "default"
    _note(ctx, {"add": "click the chart to draw a level",
                "move": "drag a line up or down; release to save",
                "delete": "click a line to remove it"}[mode])


def _note(ctx, text):
    ctx["status"].text = f"<span style='color:#888'>{text}</span>"


def _sync(ctx):
    """Rebuild every on-screen line from the CSV."""
    rows = levels_for_week(ctx["levels_path"], ctx["week_start"])
    prices = [round(float(p), config.LEVEL_PRICE_DP) for p in rows["price"]]
    _ensure_pool(ctx, max(len(prices), POOL_MIN))
    ctx["syncing"] = True
    try:
        ctx["prices"] = prices
        for i, p in enumerate(prices):
            ctx["line_srcs"][i].data = {"x": [ctx["x0"], ctx["x1"]], "y": [p, p]}
            ctx["line_renderers"][i].visible = True
            ctx["labels"][i].x = ctx["x1"]
            ctx["labels"][i].y = p
            ctx["labels"][i].text = f"{p:.3f}"
            ctx["labels"][i].visible = True
        for j in range(len(prices), len(ctx["line_srcs"])):
            ctx["line_srcs"][j].data = {"x": [], "y": []}
            ctx["line_renderers"][j].visible = False
            ctx["labels"][j].visible = False
        ctx["handle_src"].data = {"x": [v for p in prices for v in (ctx["x0"], ctx["x1"])],
                                  "y": [v for p in prices for v in (p, p)]}
        ctx["info"].text = (f"<b>{len(prices)}</b> level(s) saved for this week "
                            f"&nbsp;&middot;&nbsp; written to "
                            f"<code>{Path(ctx['levels_path']).name}</code>")
    finally:
        ctx["syncing"] = False


def _on_edit(ctx, i):
    """Drag release on pool slot `i`: persist the new price, then re-render from the store."""
    def callback(attr, old, new):
        if ctx["syncing"] or ctx["mode"] != "move" or ctx["monday"] is None:
            return
        ys = list(new.get("y", []))
        if len(ys) < 2 or not np.isfinite(ys[0]) or i >= len(ctx["prices"]):
            return
        new_price = round(float(ys[0]), config.LEVEL_PRICE_DP)
        old_price = ctx["prices"][i]
        if new_price == old_price:
            return
        try:
            validate_price(new_price, ctx["lo"], ctx["hi"])
            update_level(ctx["levels_path"], ctx["week_start"], old_price, new_price)
            _note(ctx, f"moved {old_price:.3f} &rarr; {new_price:.3f}")
        except (ValueError, KeyError) as exc:
            _note(ctx, f"reverted: {exc}")
        _sync(ctx)                       # restores the line even when the write was refused
    return callback


def _on_tap(ctx, evt):
    """One click: place a level in Add mode, remove the nearest one in Delete mode."""
    if ctx["syncing"] or ctx["monday"] is None or evt.y is None:
        return
    price = round(float(evt.y), config.LEVEL_PRICE_DP)
    try:
        if ctx["mode"] == "add":
            validate_price(price, ctx["lo"], ctx["hi"])
            append_level(ctx["levels_path"], ctx["week_start"], ctx["week_end"], price)
            _note(ctx, f"drew {price:.3f}")
        elif ctx["mode"] == "delete":
            rows = levels_for_week(ctx["levels_path"], ctx["week_start"])
            if rows.empty:
                return
            gap = (rows["price"] - price).abs()
            tol = config.DELETE_TOL_PCT * (ctx["hi"] - ctx["lo"])
            if float(gap.min()) <= tol:
                hit = float(rows.loc[gap.idxmin(), "price"])
                delete_level(ctx["levels_path"], ctx["week_start"], hit)
                _note(ctx, f"deleted {hit:.3f}")
            else:
                _note(ctx, "click on top of a line to delete it")
    except ValueError as exc:
        _note(ctx, f"ignored: {exc}")
    _sync(ctx)


def _load_week(ctx, monday):
    """Point the chart at one calendar week and redraw its saved levels."""
    monday = pd.Timestamp(monday)
    week = ctx["bars"][(ctx["bars"].index >= monday)
                       & (ctx["bars"].index < monday + pd.Timedelta(days=7))]
    if week.empty:
        raise RuntimeError(f"week of {monday:%Y-%m-%d} has no bars")
    ctx["monday"] = monday
    ctx["week_start"], ctx["week_end"] = week.index.min(), week.index.max()
    ctx["x0"], ctx["x1"] = week.index.min(), week.index.max() + BAR
    ctx["lo"], ctx["hi"] = float(week["low"].min()), float(week["high"].max())
    ctx["bar_src"].data = candle_data(week)
    for r in (ctx["fig"].x_range, ctx["fig"].y_range):
        r.start = r.end = NAN                  # drop any zoom the user had, fit the new week
    ctx["title"].text = (f"<h3 style='margin:0'>Week of {monday:%Y-%m-%d}</h3>"
                         f"<span style='color:#777'>{len(week)} M5 bars "
                         f"&nbsp;&middot;&nbsp; {week.index.min():%a %H:%M} &rarr; "
                         f"{week.index.max():%a %H:%M}</span>")
    _sync(ctx)


def _random_week(ctx):
    row = next_week(ctx["queue_path"], ctx["weeks"], rng=ctx["rng"])
    _load_week(ctx, row["monday"])
    _note(ctx, f"jumped to the week of {pd.Timestamp(row['monday']):%Y-%m-%d}")


def init(doc, bars=None, weeks=None, levels_path=None, queue_path=None, rng=None):
    """Build the app onto `doc`. Returns ctx, which the tests poke."""
    bars = load_bars() if bars is None else bars
    weeks = enumerate_weeks(bars) if weeks is None else weeks
    if weeks.empty:
        raise RuntimeError("no complete Mon-Fri weeks in the data - nothing to annotate")
    levels_path = config.DRAWN_LEVELS_PATH if levels_path is None else levels_path
    queue_path = config.WEEK_QUEUE_PATH if queue_path is None else queue_path
    doc.title = "Level annotator"
    layout, ctx = build_app(bars, weeks, levels_path, queue_path, rng=rng)
    doc.add_root(layout)
    _load_week(ctx, next_week(queue_path, weeks, rng=ctx["rng"])["monday"])
    return ctx


# `bokeh serve` gives the document a session context; a plain import (the tests) does not.
# Without this guard, importing the module would read the 6 MB price CSV.
_doc = curdoc()
if _doc.session_context is not None:
    init(_doc)
```

- [ ] **Step 4: Run the tests to verify they pass**

Run: `.venv/bin/python -m pytest tests/test_level_annotator_app.py -q`
Expected: all passed. Failures to expect and what they mean:
- `active_drag`/`toolbar` attribute errors → a Bokeh version change; re-check
  `fig.toolbar.active_drag`, which is the only supported spelling in 3.10.
- `Label(... visible=False)` rejected → `Label` is a `Decorated`; if the kwarg is
  refused, set `label.visible = False` after `add_layout`.
- `np.isnan(x_range.start)` failing → the reset did not return the range to auto;
  confirm `DataRange1d` is used rather than the default auto range object.

- [ ] **Step 5: Confirm the whole suite is still green**

Run: `.venv/bin/python -m pytest -q -p no:cacheprovider --ignore=tests/test_rl.py 2>&1 | tail -5`
Expected: no failures. `tests/test_rl.py` is excluded because it errors on a missing
optional dependency unrelated to this work — that is the established baseline.

- [ ] **Step 6: Commit**

```bash
git add scripts/level_annotator_app.py tests/test_level_annotator_app.py
git commit -m "feat(annotator): Bokeh candlestick app with click-to-draw, drag-to-move levels"
```

---

### Task 6: Run it for real, then document it

**Files:**
- Modify: `README.md`

- [ ] **Step 1: Start the server against the real CSV**

```bash
.venv/bin/bokeh serve scripts/level_annotator_app.py --show
```

Expected: the browser opens `http://localhost:5006/level_annotator_app` (Bokeh names the
URL after the file) showing one week of
XAUUSD M5 candles, the three mode buttons with **Add line** highlighted, and the
"Random week" button.

- [ ] **Step 2: Verify each interaction by hand**

Work through this list in the browser and fix the app until all six hold. The automated
tests cannot cover any of it — they call the callbacks, not the mouse.

1. **Add** — click once mid-chart: a gold line appears spanning the week with its price
   labelled at the right edge. `cat annotations/drawn_levels.csv` shows the row.
2. **Drag** — switch to Move line, drag the label vertically: the line follows, and only
   follows *vertically* (dragging sideways must not move the endpoints). On release the
   label and the CSV row agree.
3. **Delete** — switch to Delete line, click exactly on a line: it vanishes and its row
   disappears. Click in blank space: nothing is deleted and the status says why.
4. **Persistence** — add two lines, stop the server (Ctrl-C), relaunch, press Random
   until that week comes back: both lines are redrawn.
5. **Random week** — press it 5 times: 5 different weeks, and `python -c` over the queue
   file shows the cursor shrinking then refilling.
6. **Navigation** — wheel-zoom into one day, Shift+drag to pan; the drawn lines keep
   their exact price at every zoom level.

- [ ] **Step 3: Verify the file is analytically usable**

```bash
.venv/bin/python -c "
import pandas as pd
from alpharesearch.annotation import load_levels
d = load_levels()
print(d.dtypes)
print(d.groupby(d['week_start'].dt.date).size().tail())
"
```

Expected: `week_start`/`week_end`/`created_at` as `datetime64[ns]`, `price` as `float64`,
and per-week counts. This is the whole point of the tool — a study script can take the
frame as-is.

- [ ] **Step 4: Document the launch command**

Append to `README.md`:

```markdown
## Annotating price levels by hand

    .venv/bin/bokeh serve scripts/level_annotator_app.py --show

Shows one random calendar week of XAUUSD M5 candles at a time. **Add line** mode: click
the chart to draw a horizontal level. **Move line** mode: drag a level vertically.
**Delete line** mode: click a level to remove it. Every change is written immediately to
`annotations/drawn_levels.csv` (`week_start, week_end, price, created_at`), one row per
level, scoped to the week it was drawn in.

Load the levels in a study:

    from alpharesearch.annotation import load_levels, levels_for_week

Design: `docs/superpowers/specs/2026-12-07-level-annotator-design.md`. Use one browser
tab at a time — concurrent sessions share the CSV and can overwrite each other.
```

- [ ] **Step 5: Commit**

```bash
git add README.md annotations/drawn_levels.csv
git commit -m "docs(annotator): usage notes for the interactive level annotator"
```

(Commit the CSV only if the manual run in Step 2 left levels in it; an annotation session
is worth keeping, a throwaway test click is worth clearing first.)

---

## Self-Review

**Spec coverage.** §1 purpose → whole tool. §2 approach → Task 1 (dependency). §3 file
layout → Tasks 1–5 create each listed path. §4 data source and week definition → Task 2
(`enumerate_weeks` + real-data check). §5 persistence, including row identity by
`(week_start, price)` → Task 3. §6 UI: candles and hover → `build_app`/`candle_data`;
three modes → `_set_mode`; click-add → `_on_tap`; drag → `_on_edit`; random week with a
persisted cursor → Task 4 + `_random_week`. §7 failure handling → `load_levels`
(malformed), `validate_price` (typo), `init` (no complete weeks), `test_damaged_levels_file...`.
§8 testing → Tasks 2–5 tests, Task 6 Step 2 for the hand checks. No gaps.

**Placeholders.** None; every code step contains the code.

**Type consistency.** `enumerate_weeks` returns `monday`/`week_start`/`week_end`/`n_bars`
and Task 4's `next_week` returns one of those rows, which `_random_week` and `init` read
by `["monday"]` — consistent. `ctx["prices"]` is a `list[float]` set in `_sync` and read
by `_on_edit` and the tests by `.index(price)` — consistent. Store functions take
`(path, week_start, ...)` positionally everywhere. `_key`/`_find` are internal to
`annotation.py`.

**One known rough edge.** `_sync` calls `_ensure_pool(ctx, max(len(prices), POOL_MIN))`,
so the pool never shrinks below 12 renderers and each holds an empty `data` dict with
`visible=False`. That is intentional (growth is cheap, churn on every redraw is not), and
it is why `test_no_lines_are_rendered_for_a_fresh_week` asserts on `ctx["prices"]` rather
than on the renderer count.

---

## Implementation notes from Task 6 (deviations from the code listed above)

Running the app against a real browser changed three decisions made while planning. The
code in `scripts/level_annotator_app.py` and `tests/test_level_annotator_app.py` is the
authority; the listings above are not.

1. **Move mode does not use `LineEditTool`.** Two facts, both measured in the browser:
   the tool drags the vertices of its `intersection_renderer` and mirrors the pressed
   line's arrays there only in `_press`, which this Bokeh build never calls, so a drag
   reaches `_pan_start` with nothing selected and moves nothing; and the shared-source
   layout it assumes needs NaN breaks between levels, which destroy the renderer's bounds
   so that `hit_test` returns no index for any point. Replaced by `PanStart` / `Pan` /
   `PanEnd` subscriptions on the figure: press picks the nearest level within
   `config.LEVEL_GRAB_TOL_PX` pixels, move previews it, release writes the row once.
   `_set_mode` therefore sets `active_drag = None` in Move mode instead of activating an
   edit tool, and `_on_move(ctx)` became `_on_pan(ctx, kind, evt)` plus `grab_tolerance`
   and `_preview`.
2. **`POOL_MIN` is back** (12 pre-made line renderers), so `_add_slot`/`_ensure_slots`
   replace `_add_level_slot`/`_ensure_pool` and `ctx` holds `line_srcs`,
   `line_renderers`, `labels` and `grabbed`.
3. **A tap whose `y` is not finite is ignored silently.** Clicking the axis margins
   delivers NaN to the server, and reporting "price must be finite and positive, got nan"
   for a click the user never meant as a drawing gesture is noise; `_on_tap` returns
   before validating.
4. **`_load_week` fits the ranges itself (`_fit_view`) instead of resetting them to NaN.**
   The listing above does `r.start = r.end = NAN` to drop a zoom, and that renders an
   empty canvas after a week jump - no candles, no axis labels - because assigning to a
   `DataRange1d` turns off auto-ranging for good (its own source: an explicit assignment
   "overrides auto-ranging ... until the range is reset"), NaN being an assignment too,
   so the domain becomes [nan, nan]. `None` is not accepted on a datetime axis
   (`Either(Float, Datetime, TimeDelta)`). The app therefore sets the week's span with
   `X_PAD` / `Y_PAD` margins, which is what the auto range would have produced.
   `test_loading_a_week_resets_the_view_to_auto_range` originally asserted `isnan(start)`
   and so encoded the defect; it is now
   `test_loading_a_week_fits_the_view_to_that_week`.
5. **Price labels are right-aligned.** Anchored at the week's right edge with the default
   left alignment, the text ran off the canvas and 3296.828 displayed as "32".

Checks 1-5 were re-run in the browser after these two fixes, with screenshots, because
the earlier pass had confirmed only the status text and the CSV - which is exactly how
the blank chart survived the first round of verification.

Manual checks 1–5 of Task 6 Step 2 were performed with trusted browser input (clicks and
drags dispatched over CDP against the running server, with `annotations/drawn_levels.csv`
and `annotations/week_queue.json` inspected after each). Check 6 was only partly done:
wheel and box zoom and the lines' exact prices at every zoom level were seen, drag-to-pan
is not available in Move mode by design.
