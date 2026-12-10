# Chart Indicators (EMA / RSI) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Let the manual-backtest replay chart take user-configured indicators — EMA of any window overlaid on the candles, RSI of any period in its own pane — from a registry that makes further indicators a data change, not an app change.

**Architecture:** `alpharesearch/indicators.py` is a pure module holding the registry (`Indicator`/`Param`/`INDICATORS`), the compute primitives, `render_frame()` (compute over all bars to the cursor, return only the drawn slice at bar-centre positions) and the settings file. `scripts/manual_backtest_app.py` owns pixels: control rows, one Bokeh renderer per series, one `figure` per pane-type indicator sharing the price chart's `x_range`. Values are recomputed live (6 ms worst case) and never stored; only the settings list is persisted.

**Tech Stack:** Python 3.13, pandas 3.1 (`ewm`, `DatetimeIndex`), numpy, bokeh 3.10 (`figure`, `ColumnDataSource`, `Range1d`, `Select`, `TextInput`, `Button`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-10-chart-indicators-design.md`

**Conventions for this repo (do not deviate):**
- Stage by explicit path, never `git add -A`. `data_cache/` is git-ignored; `manual_backtest/trades.csv` is tracked and **must not** be staged by this plan.
- Conventional Commits with a scope: `feat(indicators): ...`, `test(indicators): ...`, `docs(indicators): ...`.
- Lines up to ~105 characters are in-convention; there is no linter config.
- Run focused tests with `-p no:randomly -o addopts=` because the suite uses `pytest-randomly`.
- Do not push.

**Fixture facts verified against the code (do not re-derive, do not "fix"):**
- `features.rsi(close, n)` returns **NaN for indices 0..n-1** (`wilder_smooth` sets `min_periods=n`, plus the leading `diff`). On a 100-bar zig-zag: 14 NaN, first finite at index 14.
- `tests.conftest.synth_week_bars` produces a **strictly rising** close, so RSI on it is all-NaN. Every RSI assertion must use `tests.conftest.zigzag_bars`, which Task 1 Step 1 adds.
- `ema(close, 200)` at bar 50 of a 100-bar zig-zag: **99.8149** computed from full history vs **100.5** restarted at bar 50. That gap is what Task 2's warm-edge test asserts.
- `synth_week_bars("2025-03-03", n_days=5, n_bars=48, start_hour=0)` = 240 bars in 5 dates with ~20 h gaps; `MANUAL_WARMUP_BARS = 300`, `MANUAL_LOOKBACK_BARS = 160`.

---

## Task 1: The registry and the compute primitives

**Files:**
- Create: `alpharesearch/indicators.py`
- Create: `tests/test_indicators.py`
- Modify: `tests/conftest.py` (add `zigzag_bars` beside `synth_week_bars`)

- [x] **Step 1: Add the fixture this whole feature depends on**

`synth_week_bars` builds a strictly rising close, which makes Wilder RSI identically NaN (no
down bars means a zero denominator). Anything that must see a real RSI number needs bars that
also fall, and Tasks 1-4 and Task 6 both need it, so it belongs in `conftest.py`. Append to
`tests/conftest.py` directly after `synth_week_bars`:

```python
def zigzag_bars(n=240, start="2025-03-03 00:00", freq="5min"):
    """OHLC bars that both rise and fall, unlike `synth_week_bars`.

    Wilder RSI needs down bars: on a strictly rising series the down-average is zero and the
    whole column is NaN, so an RSI test written against `synth_week_bars` would pass while
    drawing an empty line. The alternating -1.5 step always outweighs the 0.01 drift.
    """
    idx = pd.date_range(start, periods=n, freq=freq)
    c = 100.0 + np.arange(n) * 0.01 + np.where(np.arange(n) % 2, -1.5, 0.0)
    return pd.DataFrame({"open": c, "high": c + 1.0, "low": c - 1.0,
                         "close": c, "volume": 0.0}, index=idx)
```

- [x] **Step 2: Write the failing tests**

Create `tests/test_indicators.py`:

```python
"""Pure indicator tests: registry, primitives, params. No Bokeh, no server."""
import numpy as np
import pandas as pd
import pytest

from alpharesearch import indicators as IND
from alpharesearch.features import rsi as feature_rsi
from tests.conftest import synth_week_bars, zigzag_bars


class TestPrimitives:
    def test_ema_is_the_ewm_the_rest_of_the_repo_already_uses(self):
        b = zigzag_bars(300)
        pd.testing.assert_series_equal(
            IND.ema(b["close"], 200), b["close"].ewm(span=200, adjust=False).mean())

    def test_ema_of_span_one_is_the_close_itself(self):
        b = zigzag_bars(50)
        pd.testing.assert_series_equal(IND.ema(b["close"], 1), b["close"])

    def test_rsi_delegates_to_the_feature_primitive(self):
        """One implementation. A second one drifts, and the chart would disagree with the study."""
        b = zigzag_bars(300)
        pd.testing.assert_series_equal(IND.rsi(b["close"], 14), feature_rsi(b["close"], 14))

    def test_rsi_needs_down_bars_and_that_is_documented_not_broken(self):
        up_only = synth_week_bars("2025-03-03", n_days=5, n_bars=48)["close"]
        assert not np.isfinite(IND.rsi(up_only, 14)).any()
        assert np.isfinite(IND.rsi(zigzag_bars(240)["close"], 14)).sum() > 200


class TestRegistry:
    def test_the_two_shipped_indicators_are_registered(self):
        assert set(IND.INDICATORS) >= {"ema", "rsi"}
        assert IND.get("ema").kind == "overlay"
        rsi = IND.get("rsi")
        assert rsi.kind == "pane" and rsi.y_range == (0, 100) and rsi.guides == (30, 70)

    def test_every_entry_is_well_formed(self):
        for ind in IND.INDICATORS.values():
            assert ind.kind in IND.KINDS
            assert ind.id and ind.label and ind.params
            for p in ind.params:
                assert p.lo <= p.default <= p.hi and p.lo > 0

    def test_an_unknown_id_names_the_ones_that_exist(self):
        with pytest.raises(ValueError) as exc:
            IND.get("nope")
        assert "ema" in str(exc.value) and "nope" in str(exc.value)

    def test_labels_are_unique_so_the_dropdown_maps_back(self):
        assert len({i.label for i in IND.INDICATORS.values()}) == len(IND.INDICATORS)

    def test_every_entry_declares_the_series_it_returns(self):
        """The app builds one line per name without running `compute` to find out.
        A future indicator that forgets `series` fails here, not in the browser."""
        for entry in IND.INDICATORS.values():
            assert entry.series and all(isinstance(n, str) for n in entry.series)

    def test_the_declared_series_matches_what_compute_returns(self):
        b = zigzag_bars(120)
        for entry in IND.INDICATORS.values():
            got = entry.compute(b, **{p.name: p.default for p in entry.params})
            assert tuple(got) == entry.series


class TestParams:
    def test_a_numeric_string_becomes_a_whole_number_window(self):
        assert IND.parse_params(IND.get("ema"), {"period": "50.0"}) == {"period": 50}

    def test_an_omitted_param_takes_its_default(self):
        assert IND.parse_params(IND.get("rsi"), {}) == {"period": 14}

    def test_out_of_range_is_rejected_naming_the_param(self):
        with pytest.raises(ValueError, match="period"):
            IND.parse_params(IND.get("ema"), {"period": 0})
        with pytest.raises(ValueError, match="period"):
            IND.parse_params(IND.get("rsi"), {"period": 5000})

    def test_junk_is_rejected(self):
        with pytest.raises(ValueError):
            IND.parse_params(IND.get("ema"), {"period": "abc"})
        with pytest.raises(ValueError):
            IND.parse_params(IND.get("ema"), {"period": np.nan})
```

- [x] **Step 3: Run them to see the failure**

Run: `.venv/bin/python -m pytest tests/test_indicators.py -q -p no:randomly -o addopts=`
Expected: collection error, `ModuleNotFoundError: No module named 'alpharesearch.indicators'`.
(If instead it fails on `zigzag_bars`, Step 1 did not land.)

- [x] **Step 4: Write the module**

Create `alpharesearch/indicators.py`:

```python
"""User-selectable chart indicators: registry, primitives, parameter validation.

Pure module - no Bokeh, no document. The app asks for an indicator by id, gets its
parameters validated, and draws what `compute` returns. Adding an indicator is one
`register()` call here; nothing in the app changes. Spec:
docs/superpowers/specs/2026-12-10-chart-indicators-design.md

Values are never stored. Everything is recomputed from the bars it is given, which is what
keeps a replay honest: an indicator cannot use a bar the replay has not revealed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd

from .features import rsi as _wilder_rsi

KINDS = ("overlay", "pane")
# Assigned by position in the user's list, so two EMAs are always visibly different.
PALETTE = ("#f2a93b", "#5b8def", "#ab47bc", "#26c6da", "#8d6e63", "#d4e157")


def ema(close: pd.Series, span: int) -> pd.Series:
    """EMA on the close, the same recursion `features` uses inline (span, adjust=False)."""
    return close.ewm(span=int(span), adjust=False).mean()


def rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder RSI, 0-100. Delegates to the feature primitive so there is one definition.

    NaN for the first `period` bars (`wilder_smooth` sets `min_periods`), and NaN throughout
    for a series with no down bars. Both are correct: the indicator has no opinion yet.
    """
    return _wilder_rsi(close, int(period))


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: float
    lo: float
    hi: float
    integer: bool = True


@dataclass(frozen=True)
class Indicator:
    id: str
    label: str
    kind: str
    params: tuple[Param, ...]
    compute: Callable[..., dict]
    series: tuple[str, ...] = ()                    # names compute() returns, in draw order
    y_range: tuple[float, float] | None = None      # pane only; None = autoscale
    guides: tuple[float, ...] = ()                  # pane only; horizontal reference lines


INDICATORS: dict[str, Indicator] = {}


def register(ind: Indicator) -> Indicator:
    if ind.kind not in KINDS:
        raise ValueError(f"indicator {ind.id} has kind {ind.kind!r}, expected one of {KINDS}")
    if not ind.params:
        raise ValueError(f"indicator {ind.id} declares no parameters")
    INDICATORS[ind.id] = ind
    return ind


def get(ind_id: str) -> Indicator:
    try:
        return INDICATORS[ind_id]
    except KeyError:
        raise ValueError(f"no such indicator {ind_id!r}; available: "
                         f"{', '.join(sorted(INDICATORS))}") from None


def parse_params(ind: Indicator, raw: dict) -> dict:
    """Coerce user text to the values `compute` wants, or say which one is wrong.

    Missing keys take their default, so a partially typed row still works; a value outside
    the range is refused rather than silently clamped, because a clamped 5000-bar EMA is not
    what the user asked to see.
    """
    out = {}
    for p in ind.params:
        v = raw.get(p.name, p.default)
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{p.name} must be a number, got {v!r}") from None
        if not np.isfinite(f):
            raise ValueError(f"{p.name} must be a finite number, got {v!r}")
        if not p.lo <= f <= p.hi:
            raise ValueError(f"{p.name} must be between {p.lo:g} and {p.hi:g}, got {f:g}")
        out[p.name] = int(round(f)) if p.integer else f
    return out


register(Indicator(
    id="ema", label="EMA", kind="overlay",
    params=(Param("period", "period", 200, 2, 5000),),
    compute=lambda bars, period: {"ema": ema(bars["close"], period)},
    series=("ema",)))

register(Indicator(
    id="rsi", label="RSI", kind="pane",
    params=(Param("period", "period", 14, 2, 200),),
    compute=lambda bars, period: {"rsi": rsi(bars["close"], period)},
    series=("rsi",), y_range=(0, 100), guides=(30, 70)))


def listing() -> tuple[Indicator, ...]:
    """Registry order, which is the dropdown order and the colour order.

    A function, not a module-level tuple: a constant snapshot would silently omit whatever
    gets registered next, which is the entire point of this module.
    """
    return tuple(INDICATORS.values())
```

- [x] **Step 5: Run them to see them pass**

Run: `.venv/bin/python -m pytest tests/test_indicators.py -q -p no:randomly -o addopts=`
Expected: `14 passed`.

- [x] **Step 6: Commit**

```bash
git add alpharesearch/indicators.py tests/test_indicators.py tests/conftest.py
git commit -m "feat(indicators): registry with EMA and RSI primitives plus param validation"
```

---

## Task 2: `render_frame` — compute deep, draw the visible slice

**Files:**
- Modify: `alpharesearch/indicators.py` (append after `parse_params`)
- Modify: `tests/test_indicators.py`

- [x] **Step 1: Write the failing tests**

Append to `tests/test_indicators.py`:

```python
class TestRenderFrame:
    def test_x_is_the_bar_centres_the_candles_sit_on(self):
        b = zigzag_bars(200)
        out = IND.render_frame(b, IND.get("ema"), {"period": 20}, warm_i=50, cursor=199)
        assert list(out["x"]) == [i + 0.5 for i in range(50, 200)]

    def test_every_series_is_exactly_as_long_as_x(self):
        b = zigzag_bars(200)
        out = IND.render_frame(b, IND.get("rsi"), {"period": 14}, warm_i=37, cursor=180)
        assert len(out["x"]) == len(out["rsi"]) == 180 - 37 + 1

    def test_nothing_past_the_cursor_is_returned(self):
        b = zigzag_bars(200)
        out = IND.render_frame(b, IND.get("ema"), {"period": 20}, warm_i=0, cursor=100)
        assert len(out["x"]) == 101 and max(out["x"]) == 100.5

    def test_a_future_bar_cannot_reach_the_line(self):
        """The no-lookahead pin: identical output when the unrevealed tail is rewritten."""
        b = zigzag_bars(200)
        before = IND.render_frame(b, IND.get("rsi"), {"period": 14}, warm_i=0, cursor=120)
        spiked = b.copy()
        spiked.loc[spiked.index[150]:, "close"] = 1e6
        after = IND.render_frame(spiked, IND.get("rsi"), {"period": 14}, warm_i=0, cursor=120)
        np.testing.assert_array_equal(after["rsi"], before["rsi"])   # NaNs compare equal

    def test_the_line_is_warm_at_its_left_edge(self):
        """Why the compute reaches back past the drawn window: an EMA restarted at the edge
        is measurably wrong there (99.81 from full history vs 100.5 restarted)."""
        b = zigzag_bars(100)
        drawn = IND.render_frame(b, IND.get("ema"), {"period": 200}, warm_i=50, cursor=99)
        assert drawn["ema"][0] == pytest.approx(IND.ema(b["close"], 200).iloc[50])
        assert drawn["ema"][0] != pytest.approx(
            IND.ema(b["close"].iloc[50:], 200).iloc[0])

    def test_leading_nans_survive_instead_of_becoming_zero(self):
        b = zigzag_bars(100)
        out = IND.render_frame(b, IND.get("rsi"), {"period": 14}, warm_i=0, cursor=99)
        assert np.isnan(out["rsi"][:14]).all()
        assert np.isfinite(out["rsi"][14:]).all()

    def test_a_cursor_before_the_warm_up_edge_is_empty_not_negative(self):
        b = zigzag_bars(50)
        out = IND.render_frame(b, IND.get("ema"), {"period": 20}, warm_i=40, cursor=40)
        assert len(out["x"]) == 1 and len(out["ema"]) == 1
```

- [x] **Step 2: Run them to see the failure**

Run: `.venv/bin/python -m pytest tests/test_indicators.py::TestRenderFrame -q -p no:randomly -o addopts=`
Expected: 7 failures, `AttributeError: module 'alpharesearch.indicators' has no attribute 'render_frame'`.

- [x] **Step 3: Implement it**

Append to `alpharesearch/indicators.py`:

```python
def render_frame(bars: pd.DataFrame, ind: Indicator, params: dict,
                 warm_i: int, cursor: int) -> dict:
    """Compute over `bars[:cursor+1]`, return the drawn slice at bar-centre positions.

    The split is the whole point. Computing only what is drawn would restart an EMA at the
    left edge of the window and print a visibly wrong line exactly where the user pans to
    read a level; computing only up to the cursor is what keeps a replay indicator from
    seeing a bar that has not been revealed yet. `x` is `+ 0.5` because that is the candle
    centre on the bar-position axis (see `charting.candle_data`).

    NaNs are kept rather than dropped or zero-filled: Bokeh breaks the line at a NaN, which
    is the truthful picture of an indicator that has not warmed up.
    """
    series = ind.compute(bars.iloc[:cursor + 1], **params)
    x = np.arange(warm_i, cursor + 1) + 0.5
    out = {"x": x}
    for name, s in series.items():
        out[name] = np.asarray(s.to_numpy()[warm_i:cursor + 1], dtype=float)
    return out
```

- [x] **Step 4: Run them to see them pass**

Run: `.venv/bin/python -m pytest tests/test_indicators.py -q -p no:randomly -o addopts=`
Expected: `21 passed`.

- [x] **Step 5: Commit**

```bash
git add alpharesearch/indicators.py tests/test_indicators.py
git commit -m "feat(indicators): compute to the cursor, draw the visible slice at bar centres"
```

---

## Task 3: The settings file (and the config path)

**Files:**
- Modify: `alpharesearch/config.py` (MANUAL_* block)
- Modify: `alpharesearch/indicators.py` (append)
- Modify: `tests/test_indicators.py` (append)
- Modify: `.gitignore`

- [x] **Step 1: Write the failing tests**

Append to `tests/test_indicators.py`:

```python
class TestSettings:
    def test_round_trip(self, tmp_path):
        items = [{"id": "ema", "params": {"period": 200}},
                 {"id": "rsi", "params": {"period": 14}}]
        p = tmp_path / "indicators.json"
        IND.save_settings(items, p)
        assert IND.load_settings(p) == items

    def test_an_absent_file_means_no_indicators(self, tmp_path):
        assert IND.load_settings(tmp_path / "missing.json") == []

    def test_writing_leaves_no_temp_file_behind(self, tmp_path):
        p = tmp_path / "indicators.json"
        IND.save_settings([{"id": "ema", "params": {"period": 5}}], p)
        assert p.exists() and list(tmp_path.glob("*.tmp")) == []

    def test_a_broken_file_raises_instead_of_silently_losing_the_setup(self, tmp_path):
        p = tmp_path / "indicators.json"
        p.write_text("{not json", encoding="utf-8")
        with pytest.raises(IND.MalformedIndicatorsError):
            IND.load_settings(p)

    def test_the_wrong_shape_is_also_malformed(self, tmp_path):
        p = tmp_path / "indicators.json"
        p.write_text('{"id": "ema"}', encoding="utf-8")       # dict, not a list
        with pytest.raises(IND.MalformedIndicatorsError):
            IND.load_settings(p)
        p.write_text('[{"id": "ema"}]', encoding="utf-8")     # params missing
        with pytest.raises(IND.MalformedIndicatorsError):
            IND.load_settings(p)

    def test_prune_drops_entries_whose_indicator_no_longer_exists(self):
        items = [{"id": "ema", "params": {"period": 5}}, {"id": "gone", "params": {}}]
        kept, skipped = IND.prune(items)
        assert [k["id"] for k in kept] == ["ema"] and skipped == ["gone"]
```

- [x] **Step 2: Run them to see the failure**

Run: `.venv/bin/python -m pytest tests/test_indicators.py::TestSettings -q -p no:randomly -o addopts=`
Expected: 6 failures, `AttributeError: ... has no attribute 'save_settings'`.

- [x] **Step 3: Implement**

In `alpharesearch/config.py`, add directly after `MANUAL_SESSION_PATH` (keep the trailing
comment alignment of the block):

```python
MANUAL_INDICATORS_PATH = str(ROOT / "manual_backtest" / "indicators.json")  # git-ignored
```

Append to `alpharesearch/indicators.py` (add `import json`, `import os` and `from pathlib import Path`
to the imports at the top):

```python
class MalformedIndicatorsError(ValueError):
    """The settings file exists but cannot be understood. The app degrades to "no
    indicators" and says so; it never rewrites the file behind the user's back."""


def load_settings(path) -> list[dict]:
    """[{"id", "params"}, ...] from disk. Absent means []. Unreadable raises.

    Order is the user's order and it is preserved: it is both the draw order and the colour
    assignment, so sorting or deduplicating here would change the chart.
    """
    p = Path(path)
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise MalformedIndicatorsError(f"{p}: {exc}") from None
    if not isinstance(raw, list):
        raise MalformedIndicatorsError(f"{p}: expected a list, got {type(raw).__name__}")
    for k, item in enumerate(raw):
        if not isinstance(item, dict) or "id" not in item or "params" not in item \
                or not isinstance(item["params"], dict):
            raise MalformedIndicatorsError(f"{p}: entry {k} is not {{id, params}}: {item!r}")
    return [{"id": str(i["id"]), "params": dict(i["params"])} for i in raw]


def save_settings(items: list[dict], path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(items, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def prune(items: list[dict]) -> tuple[list[dict], list[str]]:
    """Split into (usable, dropped ids). A stale id is skipped with a note, never fatal."""
    kept, dropped = [], []
    for item in items:
        (kept if item.get("id") in INDICATORS else dropped).append(
            item if item.get("id") in INDICATORS else item["id"])
    return kept, dropped
```

Add to `.gitignore` (next to the existing `manual_backtest/session.json` line):

```
manual_backtest/indicators.json
```

- [x] **Step 4: Run them to see them pass**

Run: `.venv/bin/python -m pytest tests/test_indicators.py -q -p no:randomly -o addopts=`
Expected: `27 passed`.

- [x] **Step 5: Commit**

```bash
git add alpharesearch/indicators.py alpharesearch/config.py tests/test_indicators.py .gitignore
git commit -m "feat(indicators): atomic indicators.json settings store"
```

---

## Task 4: The extensibility proof

This task exists because "there will be more indicators" is the requirement that justifies
the registry. It must be tested, not asserted.

**Files:**
- Modify: `tests/test_indicators.py`

- [x] **Step 1: Write the test**

Append to `tests/test_indicators.py`:

```python
class TestExtensible:
    def test_a_two_param_multi_series_pane_indicator_needs_no_app_change(self):
        """MACD-shaped: three params, three series, its own pane. Nothing in the app knows
        about it, and nothing in the registry either - it is just data."""
        ind = IND.Indicator(
            id="_two", label="TwoLine", kind="pane",
            params=(IND.Param("fast", "fast", 12, 2, 100),
                    IND.Param("slow", "slow", 26, 3, 300)),
            compute=lambda bars, fast, slow: {
                "fast": IND.ema(bars["close"], fast),
                "slow": IND.ema(bars["close"], slow)},
            series=("fast", "slow"))
        IND.register(ind)
        try:
            params = IND.parse_params(ind, {"fast": "12", "slow": "26"})
            out = IND.render_frame(zigzag_bars(120), ind, params, warm_i=0, cursor=119)
            assert set(out) == {"x", "fast", "slow"}
            assert len(out["fast"]) == len(out["slow"]) == len(out["x"]) == 120
            assert IND.get("_two").kind == "pane"
        finally:
            IND.INDICATORS.pop("_two", None)

    def test_registering_rejects_a_kind_that_is_not_overlay_or_pane(self):
        with pytest.raises(ValueError, match="kind"):
            IND.register(IND.Indicator(
                id="_bad", label="Bad", kind="background",
                params=(IND.Param("p", "p", 1, 1, 10),),
                compute=lambda bars, p: {"y": bars["close"] * 0}))

    def test_registering_rejects_an_indicator_with_nothing_to_configure(self):
        with pytest.raises(ValueError, match="parameters"):
            IND.register(IND.Indicator(
                id="_noparam", label="None", kind="overlay", params=(),
                compute=lambda bars: {"y": bars["close"]}))
```

- [x] **Step 2: Run to see them pass or fail**

Run: `.venv/bin/python -m pytest tests/test_indicators.py::TestExtensible -q -p no:randomly -o addopts=`
Expected: all 3 pass immediately (the machinery was built for this in Tasks 1–2). If any
fails, fix `indicators.py` — **do not weaken the test**; a registry that cannot express a
three-series pane indicator is not a registry.

- [x] **Step 3: Commit**

```bash
git add tests/test_indicators.py
git commit -m "test(indicators): pin that a new indicator is data, not an app change"
```

---

## Task 5: App — overlay indicators on the price chart

**Files:**
- Modify: `scripts/manual_backtest_app.py`
- Modify: `tests/test_manual_backtest_app.py`

- [x] **Step 1: Write the failing tests**

Append to `tests/test_manual_backtest_app.py`:

```python
class TestIndicatorsOnChart:
    """EMA overlays and RSI panes. The chart is in bar units, so the one thing that has to be
    right is that an indicator line lands on the candle centres."""

    @staticmethod
    def _live(ctx, app, start="2025-03-04 01:00", steps=20):
        ctx["start_in"].value = start
        app._start(ctx)
        app._call(ctx, lambda s: s.step(steps))
        return ctx["session"]

    @staticmethod
    def _lines(ctx, app, fig=None):
        fig = ctx["fig"] if fig is None else fig
        return [r for r in fig.renderers if getattr(r, "name", "") == "indicator"]

    def test_adding_an_ema_draws_one_line_on_the_price_chart(self, ctx, app):
        s = self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "20"
        app._add_indicator(ctx)
        lines = self._lines(ctx, app)
        assert len(lines) == 1
        want = [i + 0.5 for i in range(s.warm_i, s.cursor + 1)]
        assert list(lines[0].data_source.data["x"]) == want
        assert len(lines[0].data_source.data["ema"]) == len(want)

    def test_the_overlay_line_tracks_the_cursor_as_bars_are_revealed(self, ctx, app):
        s = self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "20"
        app._add_indicator(ctx)
        n = len(self._lines(ctx, app)[0].data_source.data["x"])
        app._call(ctx, lambda s: s.step())
        assert len(self._lines(ctx, app)[0].data_source.data["x"]) == n + 1

    def test_two_emas_get_two_lines_and_two_colours(self, ctx, app):
        self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        for period in ("20", "200"):
            ctx["ind_inputs"]["period"].value = period
            app._add_indicator(ctx)
        lines = self._lines(ctx, app)
        assert len(lines) == 2
        assert len({l.line_color for l in lines}) == 2
        assert [i["params"]["period"] for i in ctx["indicators"]] == [20, 200]

    def test_a_step_updates_the_line_without_rebuilding_the_figure(self, ctx, app):
        self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "20"
        app._add_indicator(ctx)
        renderer = self._lines(ctx, app)[0]
        fig_before = ctx["fig"]
        app._call(ctx, lambda s: s.step())
        assert ctx["fig"] is fig_before
        assert self._lines(ctx, app)[0] is renderer      # same object, new data

    def test_a_bad_period_is_refused_with_a_message(self, ctx, app):
        self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "0"
        app._add_indicator(ctx)
        assert ctx["indicators"] == [] and self._lines(ctx, app) == []
        assert "period" in ctx["status"].text

    def test_the_line_never_extends_past_the_cursor(self, ctx, app):
        s = self._live(ctx, app)
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "20"
        app._add_indicator(ctx)
        assert max(self._lines(ctx, app)[0].data_source.data["x"]) == s.cursor + 0.5

    def test_the_controls_work_before_a_session_starts_and_draw_nothing(self, ctx, app):
        """Spec §10: setting up an indicator before the replay starts is allowed; inventing
        bars for it is not."""
        ctx["ind_sel"].value = "EMA"
        app._sync_ind_param_inputs(ctx)
        ctx["ind_inputs"]["period"].value = "20"
        app._add_indicator(ctx)
        assert ctx["session"] is None and [i["id"] for i in ctx["indicators"]] == ["ema"]
        drawn = self._lines(ctx, app)[0].data_source.data
        assert len(drawn["x"]) == 0 and len(drawn["ema"]) == 0

    def test_a_pane_indicator_gets_its_own_figure_under_the_chart(self, ctx, app):
        self._live(ctx, app)
        ctx["ind_sel"].value = "RSI"
        app._sync_ind_param_inputs(ctx)
        app._add_indicator(ctx)
        panes = list(ctx["pane_box"].children)
        assert len(panes) == 1
        assert panes[0].x_range is ctx["fig"].x_range      # one pan moves both, no callback
        assert self._lines(ctx, app) == []                 # and it is not on the price chart
```

- [x] **Step 2: Run to see the failure**

Run: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py::TestIndicatorsOnChart -q -p no:randomly -o addopts=`
Expected: 8 failures/errors, `AttributeError: ... no attribute '_add_indicator'` and
`KeyError: 'ind_sel'`.

- [x] **Step 3: Implement the overlay path**

In `scripts/manual_backtest_app.py`:

1. Import the module: add `indicators as ind` to the existing `from alpharesearch import config`
   line, i.e. `from alpharesearch import config, indicators as ind`.

2. Add the geometry constants next to `X_PAD, Y_PAD`:

```python
PRICE_H, PANE_H, PRICE_MIN_H = 560, 150, 280
```

3. Give `build_app` and `init` a fourth path argument. The settings file has to be
   redirectable, or an indicator test would write into the user's real
   `manual_backtest/indicators.json`. Replace `init` wholesale (three lines change: the
   signature, the defaulting, the `build_app` call) and the `build_app` signature line:

```python
def build_app(bars, trades_path, session_path, indicators_path):
```

```python
def init(doc, bars=None, trades_path=None, session_path=None, indicators_path=None):
    """Build the app onto `doc`. Returns ctx. Resumes an unfinished session if present."""
    bars = load_bars() if bars is None else bars
    trades_path = config.MANUAL_TRADES_PATH if trades_path is None else trades_path
    session_path = config.MANUAL_SESSION_PATH if session_path is None else session_path
    indicators_path = (config.MANUAL_INDICATORS_PATH
                       if indicators_path is None else indicators_path)
    doc.title = "Manual backtest replay"
    layout, ctx = build_app(bars, trades_path, session_path, indicators_path)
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
```

4. Point both `init` call sites in `tests/test_manual_backtest_app.py` at a temp file. The
   `ctx` fixture becomes:

```python
@pytest.fixture
def ctx(tmp_path, app):
    bars = synth_week_bars("2025-03-03", n_days=5, n_bars=48, start_hour=0)
    doc = Document()
    out = app.init(doc, bars=bars, trades_path=tmp_path / "trades.csv",
                   session_path=tmp_path / "session.json",
                   indicators_path=tmp_path / "indicators.json")
    out["doc"] = doc
    return out
```

and `test_the_view_frames_the_last_bars_not_the_whole_drawn_range`, which builds its own
`ctx`, gains the same argument:

```python
        ctx = app.init(Document(), bars=bars, trades_path=tmp_path / "trades.csv",
                       session_path=tmp_path / "session.json",
                       indicators_path=tmp_path / "indicators.json")
```

Run: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py -q -p no:randomly -o addopts=`
Expected: all still pass (`18 passed`) — nothing reads the new argument yet.

5. In `build_app`, change the price figure's height to the constant and add the indicator
   state just before the `ctx = {...}` block:

```python
    fig = figure(x_range=DataRange1d(range_padding=X_PAD),
                 y_range=DataRange1d(range_padding=Y_PAD),
                 width=1180, height=PRICE_H, output_backend="webgl")
```

```python
    # Indicators: the settings list is the truth, renderers are derived from it.
    ind_sel = Select(title="Indicator", value=ind.listing()[0].label,
                     options=[i.label for i in ind.listing()], width=140)
    ind_add = Button(label="Add", button_type="primary")
    ind_param_box = column(sizing_mode="stretch_width")   # param inputs for the Add row
    ind_list_box = column(sizing_mode="stretch_width")    # one row per active indicator
    ind_pane_box = column(sizing_mode="stretch_width")    # pane figures, stacked downward
```

and into `ctx`:

```python
           "ind_sel": ind_sel, "ind_add": ind_add, "ind_inputs": {},
           "ind_param_box": ind_param_box, "ind_list_box": ind_list_box,
           "pane_box": ind_pane_box, "indicators": [],
           "indicators_path": str(indicators_path),
```

6. Add the controls row to the layout, between the decision row and the chart:

```python
    layout = column(title,
                    row(start_in, tf_sel, cost_in, load_btn),
                    row(step_btn, long_btn, short_btn, flat_btn, undo_btn, stop_btn),
                    row(ind_sel, ind_param_box, ind_add), ind_list_box,
                    fig, ind_pane_box, row(bar_div, pos_div, stats_div), status, eq,
                    sizing_mode="stretch_width")
```

7. Wire the two handlers after the existing `stop_btn.on_click(...)`:

```python
    ind_sel.on_change("value", lambda attr, old, new: _sync_ind_param_inputs(ctx))
    ind_add.on_click(lambda ev: _add_indicator(ctx))
    _sync_ind_param_inputs(ctx)
```

8. New functions (place them after `_label_axis`, before `_fit`):

```python
def _ind_by_label(label):
    return next(i for i in ind.listing() if i.label == label)


def _sync_ind_param_inputs(ctx):
    """Rebuild the Add-row inputs from the selected indicator's own params.

    This is the seam that lets a three-parameter indicator appear later without the app
    knowing it exists: the row is generated from the registry, not written out.
    """
    spec = _ind_by_label(ctx["ind_sel"].value)
    ctx["ind_inputs"] = {p.name: TextInput(title=p.label, value=f"{p.default:g}", width=90)
                         for p in spec.params}
    ctx["ind_param_box"].children = list(ctx["ind_inputs"].values())


def _raw_params(ctx):
    return {name: box.value for name, box in ctx["ind_inputs"].items()}


def _draw_indicators(ctx):
    """Push current values into the existing sources. Never creates or destroys anything."""
    s = ctx["session"]
    for item in ctx["indicators"]:
        if s is None:
            item["src"].data = {"x": np.arange(0), **{n: [] for n in item["names"]}}
            continue
        item["src"].data = ind.render_frame(
            s.bars, ind.get(item["id"]), item["params"], s.warm_i, s.cursor)


def _add_indicator(ctx):
    spec = _ind_by_label(ctx["ind_sel"].value)
    try:
        params = ind.parse_params(spec, _raw_params(ctx))
    except ValueError as exc:
        _note(ctx, f"{spec.label}: {exc}")
        return
    ctx["indicators"].append({"id": spec.id, "params": params})
    _sync_indicators(ctx)


def _overlay(ctx, spec, item, slot):
    """One line per declared series, all on the price chart, colours cycled by list position.

    `slot` is the instance's index in the user's list, so EMA 20 and EMA 200 cannot share a
    colour; a multi-series indicator (MACD later) steps through the palette per line.
    """
    src = ColumnDataSource(data={"x": np.arange(0)})
    item["names"] = spec.series
    item["src"] = src
    for j, name in enumerate(spec.series):
        ctx["fig"].line(x="x", y=name, source=src, name="indicator",
                        line_color=ind.PALETTE[(slot + j) % len(ind.PALETTE)],
                        line_width=1.6)
    return src


def _pane(ctx, spec, item, slot):
    """A pane-type indicator gets its own figure, stacked under the price chart.

    `x_range` is the price chart's object, not a copy: that is what keeps the panes and the
    equity curve aligned to the candles through a pan or a zoom without a single callback to
    keep them in step. Task 6 adds the declared vertical scale and the reference lines.
    """
    pane = figure(x_range=ctx["fig"].x_range, y_range=DataRange1d(range_padding=Y_PAD),
                  width=1180, height=PANE_H, output_backend="webgl")
    src = ColumnDataSource(data={"x": np.arange(0)})
    item["names"] = spec.series
    item["src"] = src
    item["pane"] = pane
    for j, name in enumerate(spec.series):
        pane.line(x="x", y=name, source=src, name="indicator",
                  line_color=ind.PALETTE[(slot + j) % len(ind.PALETTE)], line_width=1.6)
    return pane


def _persist_indicators(ctx):
    """Write the settings list - ids and parameters, never values. A failed write is a note,
    not a stop: what is on screen is still correct and the replay must carry on."""
    try:
        ind.save_settings([{"id": i["id"], "params": i["params"]}
                           for i in ctx["indicators"]], ctx["indicators_path"])
    except OSError as exc:
        _note(ctx, f"indicators not saved - {exc}")


def _sync_indicators(ctx, persist=True):
    """Rebuild renderers and panes from the settings list, then redraw.

    Structural changes only: add, remove, load. A `step` goes through `_draw_indicators` and
    never comes here. Old lines are found by name, so a rebuild cannot stack a second copy of
    itself, and the cursor Span, candles and trade glyphs are left where they are. Panes are
    cheaper to replace than to reconcile: the whole box is rebuilt from the list.
    """
    fig = ctx["fig"]
    for renderer in [r for r in fig.renderers if getattr(r, "name", "") == "indicator"]:
        fig.renderers.remove(renderer)
    ctx["pane_box"].children = []
    for slot, item in enumerate(ctx["indicators"]):
        spec = ind.get(item["id"])
        if spec.kind == "overlay":
            _overlay(ctx, spec, item, slot)
        else:
            _pane(ctx, spec, item, slot)
    _draw_indicators(ctx)
    if persist:
        _persist_indicators(ctx)
```

9. Hook the redraw into `_render`, on the line after `_markers(ctx, s)` (the early return for
   "no session yet" needs nothing: `_draw_indicators` clears the sources itself):

```python
    _markers(ctx, s)
    _draw_indicators(ctx)
```

- [x] **Step 4: Run them to see them pass**

Run: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py::TestIndicatorsOnChart -q -p no:randomly -o addopts=`
Expected: `8 passed`. Then the whole app file: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py -q -p no:randomly -o addopts=` → `26 passed` (18 before the task).

- [x] **Step 5: Commit**

```bash
git add scripts/manual_backtest_app.py tests/test_manual_backtest_app.py
git commit -m "feat(indicators): add indicator controls and draw overlays at bar centres"
```

---

## Task 6: App — a pane that means what it says

Task 5 gives a pane its figure and its shared x axis. This task gives it the three things the
registry declares but the app has not honoured yet — its fixed vertical scale, its reference
lines, no second time axis — plus the height budget, and the pin that the pane actually carries
numbers.

**Files:**
- Modify: `scripts/manual_backtest_app.py` (`_pane`, `_sync_indicators`, imports)
- Modify: `tests/test_manual_backtest_app.py`

- [x] **Step 1: Write the failing tests**

In `tests/test_manual_backtest_app.py`, extend the conftest import to
`from tests.conftest import synth_week_bars, zigzag_bars`, then add this fixture next to the
existing `ctx` one, plus two module-level helpers the new class uses:

```python
@pytest.fixture
def zig_ctx(tmp_path, app):
    """Bars that fall as well as rise.

    `synth_week_bars` is strictly rising, and Wilder RSI over a series with no down bars is
    NaN everywhere, so a pane test built on it would assert against an empty line.
    """
    doc = Document()
    out = app.init(doc, bars=zigzag_bars(240), trades_path=tmp_path / "trades.csv",
                   session_path=tmp_path / "session.json",
                   indicators_path=tmp_path / "indicators.json")
    out["doc"] = doc
    return out


def _add(app, ctx, label, **params):
    """Choose an indicator, type its parameters, press Add."""
    ctx["ind_sel"].value = label
    app._sync_ind_param_inputs(ctx)
    for name, value in params.items():
        ctx["ind_inputs"][name].value = str(value)
    app._add_indicator(ctx)


def _start_step(app, ctx, start, steps=20):
    """Start a session and reveal `steps` bars. (Task 5's class has its own `_live` for the
    rising fixture; this one takes the start date because the pane tests need `zig_ctx`'s.)"""
    ctx["start_in"].value = start
    app._start(ctx)
    app._call(ctx, lambda s: s.step(steps))
    return ctx["session"]
```

Append the class:

```python
class TestPaneGeometry:
    """A pane is not just a second chart: it has to say what it measures and stay in step."""

    def test_the_pane_prints_the_scale_the_indicator_declared(self, zig_ctx, app):
        """30 and 70 only mean anything on a fixed 0-100 axis, whatever is in view."""
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        pane = zig_ctx["pane_box"].children[0]
        assert (pane.y_range.start, pane.y_range.end) == (0, 100)

    def test_the_declared_reference_lines_are_drawn_on_the_pane(self, zig_ctx, app):
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        pane = zig_ctx["pane_box"].children[0]
        guides = [r for r in pane.renderers if getattr(r, "name", "") == "guide"]
        assert sorted(g.location for g in guides) == [30, 70]
        assert all(g.dimension == "width" for g in guides)   # horizontal

    def test_the_pane_shows_no_time_axis_of_its_own(self, zig_ctx, app):
        """Labels belong next to the candles. Repeating them per pane is what made the old
        stack unreadable, and it is why `_label_axis` needs no pane-aware branch at all."""
        s = _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        assert zig_ctx["pane_box"].children[0].xaxis[0].visible is False
        assert zig_ctx["fig"].xaxis[0].ticker.ticks          # the price chart still labels itself

    def test_the_price_chart_makes_room_for_each_pane_and_stops_at_the_floor(self, zig_ctx, app):
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        assert zig_ctx["fig"].height == app.PRICE_H
        _add(app, zig_ctx, "RSI", period=14)
        assert zig_ctx["fig"].height == app.PRICE_H - app.PANE_H
        for period in (7, 21, 5):
            _add(app, zig_ctx, "RSI", period=period)
        assert len(zig_ctx["pane_box"].children) == 4
        assert zig_ctx["fig"].height == app.PRICE_MIN_H
        assert all(p.height == app.PANE_H for p in zig_ctx["pane_box"].children)

    def test_panes_stack_downward_in_the_order_of_the_list(self, zig_ctx, app):
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        _add(app, zig_ctx, "EMA", period=20)
        _add(app, zig_ctx, "RSI", period=7)
        panes = list(zig_ctx["pane_box"].children)
        assert panes == [zig_ctx["indicators"][0]["pane"], zig_ctx["indicators"][2]["pane"]]

    def test_the_pane_line_lands_on_the_candles_and_carries_real_numbers(self, zig_ctx, app):
        s = _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        data = zig_ctx["indicators"][0]["src"].data
        assert list(data["x"]) == [i + 0.5 for i in range(s.warm_i, s.cursor + 1)]
        assert np.isnan(data["rsi"][:14]).all()          # not warmed up, and shown as such
        assert np.isfinite(data["rsi"][14:]).all()
        assert (data["rsi"][14:] > 0).all() and (data["rsi"][14:] < 100).all()

    def test_a_pane_without_a_declared_range_is_left_to_autoscale(self, zig_ctx, app):
        """The app reads the field instead of hard-coding RSI's scale, so the next pane-type
        indicator arrives without an app change."""
        from alpharesearch import indicators as IND
        IND.register(IND.Indicator(
            id="_auto", label="AutoPane", kind="pane",
            params=(IND.Param("period", "period", 5, 2, 100),),
            compute=lambda bars, period: {"line": bars["close"] * 0},
            series=("line",)))
        try:
            _start_step(app, zig_ctx, "2025-03-03 08:00")
            _add(app, zig_ctx, "AutoPane", period=5)
            pane = zig_ctx["pane_box"].children[-1]
            assert isinstance(pane.y_range, DataRange1d)
            assert [r for r in pane.renderers if getattr(r, "name", "") == "guide"] == []
        finally:
            IND.INDICATORS.pop("_auto", None)
```

Add `DataRange1d` to the bokeh models import at the top of the test file, beside the existing
`from bokeh.document import Document`:

```python
from bokeh.models import DataRange1d
```

- [x] **Step 2: Run to see the failure**

Run: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py::TestPaneGeometry -q -p no:randomly -o addopts=`
Expected: **4 failures, 3 passes.** The failures are the four behaviours this task adds — the
declared scale, the guides, the hidden pane axis, the height budget. The three that already pass
(stack order, the line's numbers, the autoscale fallback) are the pins that Task 6's rewrite must
not break; leave them in. If a fourth one fails, read it before touching anything: Task 5 built
the figure, so an unexpected failure there is a real defect, not a missing feature.

- [x] **Step 3: Implement it**

In `scripts/manual_backtest_app.py`, add `Range1d` to the existing `from bokeh.models import
(...)` list, then replace `_pane` whole:

```python
def _pane(ctx, spec, item, slot):
    """A pane-type indicator gets its own figure, stacked under the price chart.

    `x_range` is the price chart's object, not a copy, so a pan or a zoom moves the candles,
    every pane and the equity curve together with no callback to keep them in step.

    A declared `y_range` becomes a fixed `Range1d`: an oscillator read against whatever happens
    to be in view is not the same measurement. `guides` are the levels that give that scale its
    meaning, and they go under the line. The x axis is switched off because the price chart
    already prints the time of every bar these panes are aligned to.
    """
    y_range = (Range1d(*spec.y_range) if spec.y_range
               else DataRange1d(range_padding=Y_PAD))
    pane = figure(x_range=ctx["fig"].x_range, y_range=y_range,
                  width=1180, height=PANE_H, output_backend="webgl")
    pane.xaxis[0].visible = False
    for level in spec.guides:
        pane.renderers.append(Span(dimension="width", location=float(level),
                                   line_color="#888888", line_width=1,
                                   line_dash="dashed", name="guide"))
    src = ColumnDataSource(data={"x": np.arange(0)})
    item["names"] = spec.series
    item["src"] = src
    item["pane"] = pane
    for j, name in enumerate(spec.series):
        pane.line(x="x", y=name, source=src, name="indicator",
                  line_color=ind.PALETTE[(slot + j) % len(ind.PALETTE)], line_width=1.6)
    return pane


def _resize(ctx):
    """Give each pane height out of the price chart, but never past the floor: a long stack
    should make the page scroll, not turn the candles into a sliver."""
    ctx["fig"].height = max(PRICE_MIN_H,
                            PRICE_H - PANE_H * len(ctx["pane_box"].children))
```

Call it from `_sync_indicators`, between the rebuild loop and the redraw:

```python
        else:
            _pane(ctx, spec, item, slot)
    _resize(ctx)
    _draw_indicators(ctx)
```

- [x] **Step 4: Run them to see them pass**

Run: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py -q -p no:randomly -o addopts=`
Expected: `33 passed` (26 + 7).

- [x] **Step 5: Commit**

```bash
git add scripts/manual_backtest_app.py tests/test_manual_backtest_app.py
git commit -m "feat(indicators): give pane indicators their declared scale and reference lines"
```

---

## Task 7: App — one row per instance, and the file that remembers them

Adding is not the feature; living with two EMAs and an RSI is. This task gives every instance
its own editable row and remove button, keeps `indicators.json` in step with the list, and pins
the claim that a pan costs nothing.

**Files:**
- Modify: `scripts/manual_backtest_app.py`
- Modify: `tests/test_manual_backtest_app.py`

- [x] **Step 1: Write the failing tests**

At the top of `tests/test_manual_backtest_app.py` add `import json` (beside `import
importlib.util`) and `from alpharesearch import indicators as IND` (beside `from alpharesearch
import config`). Then append:

```python
class TestIndicatorRows:
    """Every active instance is editable and removable on its own, and the list survives."""

    @staticmethod
    def _lines(ctx):
        return [r for r in ctx["fig"].renderers if getattr(r, "name", "") == "indicator"]

    def test_each_instance_gets_a_row_that_names_it(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        _add(app, ctx, "EMA", period=200)
        assert len(ctx["ind_list_box"].children) == 2
        assert [i["tag_div"].text for i in ctx["indicators"]] == ["<b>EMA</b> 20",
                                                                  "<b>EMA</b> 200"]

    def test_editing_a_row_retunes_only_that_instance(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        _add(app, ctx, "EMA", period=200)
        first, second = ctx["indicators"]
        first["inputs"]["period"].value = "50"
        app._retune(ctx, first)
        s = ctx["session"]
        assert [i["params"]["period"] for i in ctx["indicators"]] == [50, 200]
        assert first["tag_div"].text == "<b>EMA</b> 50"
        want = IND.render_frame(s.bars, IND.get("ema"), {"period": 50}, s.warm_i, s.cursor)
        np.testing.assert_allclose(first["src"].data["ema"], want["ema"])
        other = IND.render_frame(s.bars, IND.get("ema"), {"period": 200}, s.warm_i, s.cursor)
        np.testing.assert_allclose(second["src"].data["ema"], other["ema"])

    def test_a_retune_does_not_rebuild_the_renderers(self, ctx, app):
        """The series names of an indicator do not change with its period, so there is nothing
        structural to rebuild and the user's zoom must survive the edit."""
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        renderer = self._lines(ctx)[0]
        xr = ctx["fig"].x_range
        window = (xr.start, xr.end)
        ctx["indicators"][0]["inputs"]["period"].value = "60"
        app._retune(ctx, ctx["indicators"][0])
        assert self._lines(ctx) == [renderer]
        assert (xr.start, xr.end) == window

    def test_a_bad_edit_is_refused_and_changes_nothing(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        item = ctx["indicators"][0]
        renderer = self._lines(ctx)[0]
        before = np.array(item["src"].data["ema"], dtype=float)
        item["inputs"]["period"].value = "0"
        app._retune(ctx, item)
        assert item["params"] == {"period": 20} and item["tag_div"].text == "<b>EMA</b> 20"
        np.testing.assert_array_equal(item["src"].data["ema"], before)
        assert self._lines(ctx) == [renderer]
        assert "period" in ctx["status"].text

    def test_removing_an_instance_takes_its_line_and_its_pane(self, zig_ctx, app):
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "EMA", period=20)
        _add(app, zig_ctx, "RSI", period=14)
        _add(app, zig_ctx, "EMA", period=200)
        app._remove_indicator(zig_ctx, zig_ctx["indicators"][1])
        assert [i["id"] for i in zig_ctx["indicators"]] == ["ema", "ema"]
        assert len(zig_ctx["pane_box"].children) == 0
        assert len(self._lines(zig_ctx)) == 2
        assert len({r.line_color for r in self._lines(zig_ctx)}) == 2   # re-indexed, not reused
        assert zig_ctx["fig"].height == app.PRICE_H                     # the room came back

    def test_removing_the_last_one_leaves_no_trace(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        app._remove_indicator(ctx, ctx["indicators"][0])
        assert self._lines(ctx) == [] and list(ctx["pane_box"].children) == []
        assert json.loads(Path(ctx["indicators_path"]).read_text()) == []

    def test_the_file_records_the_request_never_the_numbers(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        _add(app, ctx, "RSI", period=9)
        saved = json.loads(Path(ctx["indicators_path"]).read_text())
        assert saved == [{"id": "ema", "params": {"period": 20}},
                         {"id": "rsi", "params": {"period": 9}}]

    def test_a_pan_or_a_zoom_recomputes_nothing(self, ctx, app, monkeypatch):
        """The values depend on the cursor, not on the viewport: recomputing on every wheel
        notch is how a chart stutters. `render_frame` is the only place that computes."""
        _start_step(app, ctx, "2025-03-04 01:00")
        _add(app, ctx, "EMA", period=20)
        _add(app, ctx, "RSI", period=14)
        calls, real = [], IND.render_frame
        monkeypatch.setattr(IND, "render_frame",
                            lambda *a, **k: (calls.append(1), real(*a, **k))[1])
        xr = ctx["fig"].x_range
        xr.start, xr.end = xr.start + 12, xr.end + 12      # pan
        xr.start, xr.end = xr.start, xr.end - 6            # zoom
        assert calls == []
        app._call(ctx, lambda s: s.step())                 # one bar revealed
        assert len(calls) == 2                             # once per instance, not per gesture

    def test_choosing_an_indicator_rebuilds_the_inputs_from_the_registry(self, ctx, app):
        ctx["ind_sel"].value = "RSI"
        app._sync_ind_param_inputs(ctx)
        assert list(ctx["ind_inputs"]) == ["period"]
        assert ctx["ind_inputs"]["period"].value == "14"   # RSI's default, not EMA's
```

- [x] **Step 2: Run to see the failure**

Run: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py::TestIndicatorRows -q -p no:randomly -o addopts=`
Expected: **7 failures, 1 pass.** Two of the failures are `KeyError: 'inputs'` /
`'tag_div'` and three are `AttributeError` on `_retune` / `_remove_indicator`. The pass is
`test_the_file_records_the_request_never_the_numbers` — Task 5 already writes that shape, and
it stays as the pin that the rows must not corrupt it.

- [x] **Step 3: Implement it**

In `scripts/manual_backtest_app.py`, add after `_overlay` / `_pane`:

```python
def _ind_tag(spec, item):
    vals = " ".join(f"{item['params'][p.name]:g}" for p in spec.params)
    return f"<b>{spec.label}</b> {vals}"


def _indicator_rows(ctx):
    """One row per instance: colour, name, one box per parameter, a remove button.

    The boxes are generated from the registry, exactly like the Add row, which is what lets a
    three-parameter indicator arrive later with no change here. A retune refreshes only the
    label Div rather than rebuilding the row, so the box under the user's caret survives.
    """
    rows = []
    for slot, item in enumerate(ctx["indicators"]):
        spec = ind.get(item["id"])
        colour = ind.PALETTE[slot % len(ind.PALETTE)]
        item["tag_div"] = Div(text=_ind_tag(spec, item), width=140)
        item["inputs"] = {}
        for p in spec.params:
            box = TextInput(title=p.label, value=f"{item['params'][p.name]:g}", width=90)
            box.on_change("value", lambda attr, old, new, it=item: _retune(ctx, it))
            item["inputs"][p.name] = box
        remove = Button(label="\u00d7", width=44)
        remove.on_click(lambda ev, it=item: _remove_indicator(ctx, it))
        swatch = Div(text=f'<span style="background:{colour};padding:0 9px">&nbsp;</span>',
                     width=32)
        rows.append(row(swatch, item["tag_div"], *item["inputs"].values(), remove))
    ctx["ind_list_box"].children = rows


def _retune(ctx, item):
    """Re-read one row. Values only: the renderer keeps its place, its colour and the zoom."""
    spec = ind.get(item["id"])
    try:
        params = ind.parse_params(spec, {n: b.value for n, b in item["inputs"].items()})
    except ValueError as exc:
        _note(ctx, f"{spec.label}: {exc}")
        return
    item["params"] = params
    item["tag_div"].text = _ind_tag(spec, item)
    _draw_indicators(ctx)
    _persist_indicators(ctx)


def _remove_indicator(ctx, item):
    """Drop this instance and rebuild the rest, because colour follows list position."""
    ctx["indicators"] = [i for i in ctx["indicators"] if i is not item]
    _sync_indicators(ctx)
```

Hook the rows into the structural rebuild — add this line to `_sync_indicators`, just before
`_resize(ctx)`:

```python
    _indicator_rows(ctx)
    _resize(ctx)
    _draw_indicators(ctx)
```

- [x] **Step 4: Run them to see them pass**

Run: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py -q -p no:randomly -o addopts=`
Expected: `41 passed` (33 + 8).

- [x] **Step 5: Commit**

```bash
git add scripts/manual_backtest_app.py tests/test_manual_backtest_app.py
git commit -m "feat(indicators): per-instance controls with settings persistence"
```

---

## Task 8: Fix the equity subplot onto the bar-position axis

The bar-position axis change left the equity curve on `x_axis_type="datetime"`, plotting raw
exit timestamps against a neighbour scale measured in bars. It is a defect from that commit and
this feature cannot be judged next to it, so it gets its own task with its own tests.

**Files:**
- Modify: `scripts/manual_backtest_app.py` (`build_app`, `ctx`, `_render`)
- Modify: `tests/test_manual_backtest_app.py`

- [x] **Step 1: Write the failing tests**

Add `from bokeh.models.tickers import DatetimeTicker` to the imports at the top of
`tests/test_manual_backtest_app.py`, then append:

```python
class TestEquityOnTheBarAxis:
    """The third thing that has to agree with the candles.

    A datetime axis put the curve on a scale whose neighbours are bar units: it slid off screen
    whenever the price chart was framed in bars, and a weekend stretched it for no reason.
    """

    def test_the_curve_shares_the_price_axis_object(self, ctx, app):
        assert ctx["eq"].x_range is ctx["fig"].x_range

    def test_nothing_about_it_is_a_clock_axis_anymore(self, ctx, app):
        assert not isinstance(ctx["eq"].xaxis[0].ticker, DatetimeTicker)
        assert ctx["eq"].xaxis[0].visible is False     # the price chart owns the time labels

    def test_its_points_sit_on_the_bar_of_each_exit(self, ctx, app):
        _start_step(app, ctx, "2025-03-04 01:00")
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.step(3))
        app._call(ctx, lambda s: s.decide("flat"))
        s = ctx["session"]
        assert list(ctx["eq_src"].data["x"]) == [app._pos(s, t["exit_ts"]) for t in s.trades]
        assert "t" not in ctx["eq_src"].data

    def test_it_no_longer_stretches_across_the_overnight_gap(self, ctx, app):
        """Two exits either side of the daily break: hours apart on the clock, one bar apart
        on the axis, which is the whole point of the change."""
        _start_step(app, ctx, "2025-03-04 01:00")
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.step(35))            # to the last bar of the day
        app._call(ctx, lambda s: s.decide("flat"))
        app._call(ctx, lambda s: s.step())              # the first bar of the next day
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.decide("flat"))
        s, data = ctx["session"], ctx["eq_src"].data
        t0, t1 = [t["exit_ts"] for t in s.trades]
        gap_bars = s.bars.index.get_loc(t1) - s.bars.index.get_loc(t0)
        assert (t1 - t0) > pd.Timedelta(hours=20) and gap_bars == 1
        assert data["x"][1] - data["x"][0] == pytest.approx(1)

    def test_an_unstarted_session_shows_no_curve(self, ctx, app):
        assert ctx["eq_src"].data == {"x": [], "equity": []}
        ctx["start_in"].value = "2025-03-04 01:00"
        app._start(ctx)
        assert list(ctx["eq_src"].data["x"]) == []

    def test_the_equity_figure_stays_in_the_page_below_the_panes(self, zig_ctx, app):
        """Adding a pane must not push the curve out of the layout."""
        _start_step(app, zig_ctx, "2025-03-03 08:00")
        _add(app, zig_ctx, "RSI", period=14)
        root = zig_ctx["doc"].roots[0]
        assert any(m is zig_ctx["eq"] for m in _walk(root))
        assert list(zig_ctx["eq_src"].data["x"]) == []   # the session has no closed trades yet
```

The last test needs a tiny layout walker in the same file, above the classes:

```python
def _walk(layout):
    """Every model in a layout tree, so a test can ask whether a figure is still on the page."""
    yield layout
    for child in getattr(layout, "children", []):
        yield from _walk(child)
```

- [x] **Step 2: Run to see the failure**

Run: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py::TestEquityOnTheBarAxis -q -p no:randomly -o addopts=`
Expected: 6 failures/errors — `KeyError: 'eq'` in the first two and the last, and the middle
three failing on the column names (the source still carries `t`, never `x`) or on the timestamp
spacing the fix removes.

- [x] **Step 3: Implement it**

In `scripts/manual_backtest_app.py`, replace the equity figure block:

```python
    # One x_range object shared with the price chart: the curve, the panes and the candles pan
    # and zoom together with no callback. The y range stays its own, so the whole run's
    # high-water mark is still readable however tightly the price chart is zoomed.
    eq = figure(x_range=fig.x_range, width=1180, height=170,
                y_range=DataRange1d(range_padding=0.1), title="Trade equity (net, log)")
    eq.xaxis[0].visible = False
    eq_src = ColumnDataSource(data={"x": [], "equity": []})
    eq.line("x", "equity", source=eq_src, line_color="#5b8def", line_width=2)
    eq.scatter("x", "equity", source=eq_src, size=4, color="#5b8def")
```

add the figure to `ctx` (beside `"eq_src": eq_src,`):

```python
           "eq": eq, "eq_src": eq_src, "start_in": start_in, "tf_sel": tf_sel,
```

and in `_render` replace the two equity blocks. The empty-state branch:

```python
    if s is None:
        ctx["bar_src"].data = candle_data(ctx["bars"].iloc[:0], pos=np.arange(0))
        ctx["cursor"].visible = False
        ctx["eq_src"].data = {"x": [], "equity": []}
```

and the redraw itself, which uses the same `_pos()` the markers use:

```python
    run, xs, cum = 0.0, [], []
    for t in s.trades:
        run += t["ret_net"]; xs.append(_pos(s, t["exit_ts"])); cum.append(run)
    ctx["eq_src"].data = {"x": xs, "equity": cum}
```

- [x] **Step 4: Run them to see them pass**

Run: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py -q -p no:randomly -o addopts=`
Expected: `47 passed` (41 + 6).

- [x] **Step 5: Commit**

```bash
git add scripts/manual_backtest_app.py tests/test_manual_backtest_app.py
git commit -m "fix(charting): put the replay equity curve on the bar-position axis"
```

---

## Task 9: Come back on reload, and prove the indicators touch no money

Two halves that share a subject: the settings list is restored when the page is opened again,
and the honesty claims in §9 of the spec get executable pins rather than prose.

**Files:**
- Modify: `scripts/manual_backtest_app.py` (`init`, new `_restore_indicators`)
- Modify: `tests/test_manual_backtest_app.py`

- [x] **Step 1: Write the failing tests**

Add `from alpharesearch import manual_backtest as mb` to the imports at the top of
`tests/test_manual_backtest_app.py` (the older tests import it inside their bodies; leave them),
then append:

```python
class TestRestoreAndHonesty:
    """The setup comes back, and it changes nothing about the money."""

    @staticmethod
    def _fresh(app, tmp_path, bars, settings, name="a"):
        """A separate directory per run, so two apps in one test cannot share a trade file."""
        root = tmp_path / name
        root.mkdir()
        (root / "indicators.json").write_text(json.dumps(settings), encoding="utf-8")
        return app.init(Document(), bars=bars, trades_path=root / "trades.csv",
                        session_path=root / "session.json",
                        indicators_path=root / "indicators.json")

    @staticmethod
    def _play(app, ctx):
        ctx["start_in"].value = "2025-03-03 08:00"
        app._start(ctx)
        app._call(ctx, lambda s: s.decide("long"))
        app._call(ctx, lambda s: s.step(5))
        app._call(ctx, lambda s: s.decide("short"))
        app._call(ctx, lambda s: s.step(5))
        app._call(ctx, lambda s: s.decide("flat"))
        app._call(ctx, lambda s: s.undo())
        app._call(ctx, lambda s: s.stop("session_end"))
        return mb.load_trades(ctx["trades_path"])

    def test_a_saved_setup_comes_back_on_the_next_load(self, tmp_path, app):
        settings = [{"id": "ema", "params": {"period": 20}},
                    {"id": "ema", "params": {"period": 200}},
                    {"id": "rsi", "params": {"period": 14}}]
        ctx = self._fresh(app, tmp_path, zigzag_bars(240), settings)
        assert ctx["indicators"] == settings            # order and values, exactly as saved
        _start_step(app, ctx, "2025-03-03 08:00")
        lines = [r for r in ctx["fig"].renderers if getattr(r, "name", "") == "indicator"]
        assert len(lines) == 2 and len(ctx["pane_box"].children) == 1
        assert len(ctx["ind_list_box"].children) == 3

    def test_a_restored_instance_is_drawn_not_just_listed(self, tmp_path, app):
        ctx = self._fresh(app, tmp_path, zigzag_bars(240),
                          [{"id": "rsi", "params": {"period": 14}}])
        s = _start_step(app, ctx, "2025-03-03 08:00")
        data = ctx["indicators"][0]["src"].data
        assert list(data["x"]) == [i + 0.5 for i in range(s.warm_i, s.cursor + 1)]
        assert np.isfinite(data["rsi"][14:]).all()

    def test_a_malformed_file_starts_clean_and_is_left_alone(self, tmp_path, app):
        """A damaged preference file must not stop a replay, and reading it is not editing it."""
        root = tmp_path / "broken"
        root.mkdir()
        (root / "indicators.json").write_text("{not json", encoding="utf-8")
        ctx = app.init(Document(), bars=zigzag_bars(240), trades_path=root / "trades.csv",
                       session_path=root / "session.json",
                       indicators_path=root / "indicators.json")
        assert ctx["indicators"] == []
        assert "indicators.json" in ctx["status"].text
        assert (root / "indicators.json").read_text(encoding="utf-8") == "{not json"
        assert ctx["session"] is None                  # and the app is otherwise untouched

    def test_an_unknown_id_is_skipped_by_name_and_the_rest_survive(self, tmp_path, app):
        ctx = self._fresh(app, tmp_path, zigzag_bars(240),
                          [{"id": "ema", "params": {"period": 20}},
                           {"id": "macd", "params": {"fast": 12}}], name="stale")
        assert [i["id"] for i in ctx["indicators"]] == ["ema"]
        assert "macd" in ctx["status"].text
        saved = json.loads((tmp_path / "stale" / "indicators.json").read_text())
        assert [i["id"] for i in saved] == ["ema", "macd"]   # load writes nothing

    def test_an_out_of_range_period_in_the_file_is_skipped_with_a_note(self, tmp_path, app):
        ctx = self._fresh(app, tmp_path, zigzag_bars(240),
                          [{"id": "ema", "params": {"period": 99999}}], name="range")
        assert ctx["indicators"] == [] and "period" in ctx["status"].text

    def test_the_same_decisions_give_the_same_trades_with_indicators_on(self, tmp_path, app):
        """The spec's central promise, as data: overlays are reading aids. Two independent apps,
        the same bars, the same decisions, indicators on one side and off the other."""
        bars = zigzag_bars(240)
        settings = [{"id": "ema", "params": {"period": 20}},
                    {"id": "ema", "params": {"period": 200}},
                    {"id": "rsi", "params": {"period": 14}}]
        runs = {}
        for name, cfg in (("plain", []), ("shown", settings)):
            ctx = self._fresh(app, tmp_path, bars, cfg, name=name)
            runs[name] = self._play(app, ctx).drop(columns=["session_id"])
        assert runs["plain"].shape[0] == 3                     # the sequence really did trade
        assert runs["plain"].equals(runs["shown"])

    def test_touching_an_indicator_writes_no_trade_data(self, tmp_path, app):
        ctx = self._fresh(app, tmp_path, zigzag_bars(240), [], name="clean")
        _start_step(app, ctx, "2025-03-03 08:00")
        app._call(ctx, lambda s: s.decide("long"))
        before = (Path(ctx["trades_path"]).read_bytes(), Path(ctx["session_path"]).read_bytes())
        _add(app, ctx, "EMA", period=20)
        ctx["indicators"][0]["inputs"]["period"].value = "30"
        app._retune(ctx, ctx["indicators"][0])
        app._remove_indicator(ctx, ctx["indicators"][0])
        assert before == (Path(ctx["trades_path"]).read_bytes(),
                          Path(ctx["session_path"]).read_bytes())
```

- [x] **Step 2: Run to see the failure**

Run: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py::TestRestoreAndHonesty -q -p no:randomly -o addopts=`
Expected: **5 failures, 2 passes.** The failures are the five that need a loader — the restored
list, the restored drawing, the malformed file's note, the unknown id, the out-of-range period.
Read the two passes before celebrating: `test_touching_an_indicator_writes_no_trade_data` holds
already because Tasks 5-7 never route indicator state into the trade files, and
`test_the_same_decisions_give_the_same_trades_with_indicators_on` passes *vacuously* right now
because without a loader neither app has an indicator at all. That is precisely why the restore
tests have to fail first.

- [x] **Step 3: Implement it**

In `scripts/manual_backtest_app.py`, add next to the other indicator functions:

```python
def _restore_indicators(ctx):
    """Rebuild the saved list at load, and write nothing.

    A damaged preference file must not stand between the user and a replay, so the worst case is
    "no indicators" plus a line saying so — the `session.json` rule with a note added. Reading is
    not editing: an entry the app cannot use stays in the file until the next structural change,
    so loading cannot destroy a setup the user meant to fix by hand. Order survives because it is
    both the draw order and the colour order.
    """
    try:
        raw = ind.load_settings(ctx["indicators_path"])
    except ind.MalformedIndicatorsError as exc:
        _note(ctx, f"indicators.json could not be read ({exc}) &middot; starting with none")
        return
    kept, dropped = ind.prune(raw)
    for stale in dropped:
        _note(ctx, f"indicators.json: no such indicator {stale!r} &middot; skipped")
    out = []
    for item in kept:
        try:
            spec = ind.get(item["id"])
            out.append({"id": spec.id, "params": ind.parse_params(spec, item["params"])})
        except ValueError as exc:
            _note(ctx, f"indicators.json: {exc} &middot; skipped")
    ctx["indicators"] = out
    _sync_indicators(ctx, persist=False)
```

and call it in `init`, before the session resume so that a "resumed session" note still wins the
status line:

```python
    doc.add_root(layout)
    _restore_indicators(ctx)
    state = load_session(session_path)
```

- [x] **Step 4: Run them to see them pass**

Run: `.venv/bin/python -m pytest tests/test_manual_backtest_app.py tests/test_indicators.py -q -p no:randomly -o addopts=`
Expected: `55 passed` (47 + 8) and `30 passed` for `tests/test_indicators.py` (27 from Tasks 1-3
plus Task 4's three).

- [x] **Step 5: Full suite**

Run: `.venv/bin/python -m pytest -q > data_cache/pytest_indicators.log 2>&1; echo EXIT=$?; grep -c "^FAILED" data_cache/pytest_indicators.log`
Expected: `EXIT=0`, `0`. The one skip is the pre-existing cache-dependent skip, not this feature.

- [x] **Step 6: Commit**

```bash
git add scripts/manual_backtest_app.py tests/test_manual_backtest_app.py
git commit -m "feat(indicators): restore the saved setup on load and pin that trades are untouched"
```

---

## Task 10: Document it, then look at it

The last task is the one no unit test can do: "the line passes through the candles" and "the
stack is readable" are claims about pixels. Write the docs, then check them against a real
browser.

**Files:**
- Modify: `README.md` (new "Indicators" subsection)
- Modify: `docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md` (§8, §11)
- Create: `data_cache/browser_probe_app.py` (git-ignored, never committed)

- [x] **Step 1: README**

In `README.md`, insert this subsection immediately before `### Files and resuming`:

```markdown
### Indicators

`Indicator [EMA ▾] period [200] + Add` draws an EMA of any window through the candle centres;
`RSI` gets its own pane below the chart, pinned to 0-100 with dashed 30/70 lines so those levels
mean the same thing at any zoom. Add as many as you like, the same indicator twice included -
each instance keeps its own period, its own colour (taken from its place in the list) and its own
row, where it can be retuned or dropped with `x`. The price chart gives up height per pane down
to a floor, after which the page simply gets longer.

Everything is recomputed live from the full history up to the cursor and nothing is stored, so an
indicator can only ever use bars the replay has already revealed: a line cannot preview where price
is going, and it cannot disagree with the data behind it. Panning and zooming recompute nothing -
the panes and the equity curve share the price chart's axis object, so they move with it. The list
you added is remembered in `manual_backtest/indicators.json` (git-ignored); the values are not.

Indicators are reading aids. They cannot change a fill, a statistic or a row of `trades.csv`, and
turning them off leaves the chart exactly as it was.

To add another one, register it in `alpharesearch/indicators.py`: a `kind` of `"overlay"` or
`"pane"`, its parameters, and a `compute` returning a dict of named series. Nothing in the app
has to learn it exists - `tests/test_indicators.py::TestExtensible` is the proof.
```

Then extend the "Continuous bars" paragraph, which currently ends `...all still carry real
timestamps.`, so the equity curve's new axis is not a surprise. Append this as the paragraph's
last sentence:

```markdown
The equity curve below the chart was moved onto the same bar axis, so it lines up with the
candles it describes instead of stretching across the hours nothing traded.
```

- [x] **Step 2: Cross-reference the replay spec**

In `docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md` §8, replace the equity
bullet:

```markdown
- an optional **equity curve**: a small second `figure` under the chart plotting cumulative
  `ret_net` against the bar position of each exit. It shares the price chart's `x_range` object
  and prints no x axis of its own, so it stays aligned with the candles through every pan.
```

and add a control bullet after the **Decision bar** one:

```markdown
- **Indicator bar:** an `Indicator` select, one parameter box per parameter of the chosen
  indicator, `Add`; below it, one row per active instance (colour, name, its own boxes, `×`).
  Overlay-type indicators draw on the price chart, pane-type indicators stack downward. What
  they compute, what they cost and what they may never touch is specified in
  `2026-12-10-chart-indicators-design.md`.
```

and in §11 add the constant after `MANUAL_WARMUP_BARS`:

```
MANUAL_INDICATORS_PATH    = str(ROOT / "manual_backtest" / "indicators.json") # git-ignored
```

and update the sentence under that block to say that `.gitignore` gains
`manual_backtest/session.json` and `manual_backtest/indicators.json`.

- [x] **Step 3: Run the suite once more before touching a browser**

Run: `.venv/bin/python -m pytest -q > data_cache/pytest_indicators.log 2>&1; echo EXIT=$?; grep -c "^FAILED" data_cache/pytest_indicators.log`
Expected: `EXIT=0`, `0`.

- [x] **Step 4: Write the browser probe launcher**

A second server pointed at the real app would resume the user's `manual_backtest/session.json`
and rewrite their `trades.csv`. So the sign-off runs through a launcher that redirects all three
files into the git-ignored cache. Create `data_cache/browser_probe_app.py`:

```python
"""Throwaway launcher for the manual browser sign-off - lives in git-ignored data_cache/.

Points the replay app's three files at data_cache/browser_probe/ so looking at the chart cannot
touch manual_backtest/trades.csv or resume somebody's real session, then lets the app's own
curdoc() guard build the page from these paths.
"""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alpharesearch import config                                    # noqa: E402

TMP = ROOT / "data_cache" / "browser_probe"
TMP.mkdir(exist_ok=True)
config.MANUAL_TRADES_PATH = str(TMP / "trades.csv")
config.MANUAL_SESSION_PATH = str(TMP / "session.json")
config.MANUAL_INDICATORS_PATH = str(TMP / "indicators.json")

_spec = importlib.util.spec_from_file_location(
    "manual_backtest_app", str(ROOT / "scripts" / "manual_backtest_app.py"))
_app = importlib.util.module_from_spec(_spec)
sys.modules["manual_backtest_app"] = _app
_spec.loader.exec_module(_app)          # the guard runs init() against the patched paths
```

- [x] **Step 5: Look at it**

Run (background): `.venv/bin/bokeh serve data_cache/browser_probe_app.py --port 5007 > data_cache/probe_server.log 2>&1`
Then: `curl -s -o /dev/null -w '%{http_code}\n' http://localhost:5007/browser_probe_app` → `200`.

Open `http://localhost:5007/browser_probe_app` in Chrome (the chrome-devtools MCP can drive it;
port 5007 avoids the user's own server on 5006). Check, in order, and treat any miss as a bug in
Tasks 5-9 rather than something to document around:

1. Start `2025-06-05 08:00`, Timeframe `1h`, **Load / Start** - the candles appear and the price
   chart is at full height with no panes.
2. Add **EMA 20** and **EMA 200**: two lines, two colours, each passing through the *centres* of
   the candles (not half a bar left of them), neither extending past the dotted cursor rule.
3. Add **RSI 14**: a pane appears below, its y axis reading 0-100 with dashed lines at 30 and 70,
   its own time axis absent, the price chart shortened by one pane.
4. Pan and zoom the price chart: the lines, the pane and the equity curve move together, with no
   stutter and no visible lag (a gesture recomputes nothing - Task 7 pins it, confirm it by feel).
5. **Step** ten times: each line gains exactly one bar per step and still stops at the cursor.
6. Retune RSI's period to 5 in its row: the pane line changes, its scale and guides do not; the
   EMAs and the current zoom are untouched. Press `×` on **EMA 20**: its line goes, the remaining
   colours shift up, and the pane stays.
7. Reload the page: EMA 200 and RSI 5 come back in that order with those periods.
8. Hover a candle: the tooltip still shows the real HKT timestamp, and `manual_backtest/trades.csv`
   in the repo is byte-identical to before the session (`git status --short` clean for it).
9. Console (`list_console_messages`) is free of errors and WebGL warnings.

Take three screenshots into `data_cache/` (git-ignored, so they document the check rather than
join the repo): the 1h weekend view with EMA 200 + RSI 14; a 5m view across the daily break; the
page after the reload.

- [x] **Step 6: Stop the server and commit the docs**

```bash
pkill -f "bokeh serve data_cache/browser_probe_app.py"
git status --short        # trades.csv must not appear unless the user traded in it
```

```bash
git add README.md docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md
git commit -m "docs(indicators): document the replay chart indicators and align the equity curve"
```

`docs/superpowers/specs/2026-12-10-chart-indicators-design.md` and this plan are committed in the
same step if the user has asked for docs work to be committed; otherwise leave them staged or
uncommitted as instructed.

---

## Definition of done

| spec section | task |
|---|---|
| §2 registry as data, §4 `ema`/`rsi` entries, validation | Task 1 |
| §2/§5 compute deep, draw the tail, bar centres, NaN handling | Task 2 |
| §7 `indicators.json`, atomic write, malformed degrades | Task 3 (store) + Task 9 (load) |
| "there will be more indicators" | Task 4 (pure) + Task 6 Step 1 (through the app) |
| §8 controls, §5 overlays | Task 5 |
| §5 panes: shared `x_range`, declared scale, guides, hidden axis, heights | Task 6 |
| §8 per-instance rows, §6 recompute triggers | Task 7 |
| §5 equity subplot fix | Task 8 |
| §9 honesty constraints | Task 2 (no lookahead) + Task 9 (no writes, identical trades) |
| §10 failure table | Tasks 5, 7, 9 (each row's test is named in the task) |
| §11 browser sign-off | Task 10 |

Nothing in the plan touches `manual_backtest/trades.csv`, `alpharesearch/charting.py`,
`scripts/level_annotator_app.py` or the annotator's design doc. `alpharesearch/features.py` is
imported, never edited.

The 18 app tests, the charting tests and the warm-up tests that came in 5ac5456 and 68d2ad3 are
not edited by any task here — only new classes and new files are added. If a task seems to need
one of them changed, stop and check: the shared `x_range` and the bar-centre convention were chosen
precisely so the existing axis behaviour keeps passing.

