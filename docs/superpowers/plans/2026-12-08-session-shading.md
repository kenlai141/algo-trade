# Session Shading for the Level Annotator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Shade the Asia, London and New York sessions behind the candles of the interactive level annotator — orange, green and blue, semi-transparent — each box covering one session's high and low.

**Architecture:** One pure function in `alpharesearch/market_structure.py` turns a week of bars into one row per contiguous session run (`session_boxes`). The Bokeh app feeds those rows into a single small `ColumnDataSource` drawn as one `quad` plus one `text` glyph at `level="underlay"`, so candles, wicks and the user's drawn levels always paint on top. Nothing is persisted: the boxes are derived from the price data on every week load. A `Toggle` shows and hides them.

**Tech Stack:** Python 3.13, pandas 2, numpy, Bokeh 3.10 (server app), pytest.

Spec: `docs/superpowers/specs/2026-12-07-level-annotator-design.md` §9 (session shading).

---

## Baseline

Every task ends with the suite green. Run from the repo root with the project interpreter:

```bash
.venv/bin/python -m pytest tests/test_market_structure.py -q          # 31 passed before this plan
.venv/bin/python -m pytest tests/test_level_annotator_app.py tests/test_annotation.py -q -W error::DeprecationWarning
.venv/bin/python -m pytest tests/ -q --ignore=tests/test_rl.py -p no:warnings   # full regression
```

`tests/test_rl.py` stays out of the regression baseline for the reason recorded in the RL plan (a pre-existing failure unrelated to this work).

## Invariants to respect

- Computation lives in `alpharesearch/`; `scripts/` is a thin entry point. `session_boxes` therefore goes in the package, and the app only lays out columns.
- Every statistical/definition constant lives in `alpharesearch/config.py`, never inline — which is why the hour→band table is a config constant and not an `if` chain inside the app.
- Tests import `scripts/level_annotator_app.py` by path (`importlib.util.spec_from_file_location`), never as a module.
- Stage explicit paths in every commit; never `git add -A`. Cache artifacts stay uncommitted.
- TDD: the test for a behaviour is written and seen failing before the behaviour exists.

## Working tree caveat

The level annotator itself (Tasks 1–6 of `docs/superpowers/plans/2026-12-07-level-annotator.md`) is finished but **not yet committed**, pending the user's decision. The commits below stage only the session-shading files, so they stay reviewable on their own. If the annotator commits have been made by the time you execute this plan, nothing here changes; if they have not, do not fold their files into a session-shading commit.

---

## File structure

| file | operation | responsibility |
|---|---|---|
| `alpharesearch/config.py` | modify (after `SESSION_ORDER`, line 30) | `HKT_SESSION_BANDS`: the hour→band table, single source of truth |
| `alpharesearch/market_structure.py` | modify (`_session_bucket` at 503–509; add `session_boxes` after it) | the session runs and their high/low |
| `tests/test_market_structure.py` | modify (append a section) | pure tests for the run logic |
| `scripts/level_annotator_app.py` | modify | box source, two underlay renderers, repaint on load, toggle |
| `tests/test_level_annotator_app.py` | modify (append classes + a full-day fixture) | wiring tests, no pixels |
| `README.md` | modify | one line in the annotator section |
| `docs/superpowers/specs/2026-12-07-level-annotator-design.md` | already updated | §9 is the contract this plan implements |

---

### Task 1: `session_boxes` — the numbers behind the shading

**Files:**
- Modify: `alpharesearch/config.py` (insert after line 30, the end of `SESSION_ORDER`)
- Modify: `alpharesearch/market_structure.py:503-509` (`_session_bucket`) and add `session_boxes` below it
- Modify: `alpharesearch/market_structure.py` imports (line 11–13 area: it currently imports `numpy` and `pandas` only)
- Test: `tests/test_market_structure.py` (append a new section)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_market_structure.py`:

```python
# ------------------------------------------------------- session shading (spec §9)
STEP = pd.Timedelta(minutes=5)


def _full_day(synth_week_bars, monday="2025-03-03"):
    """One synthetic trading day: 06:00 HKT through 05:55 the next morning, 288 bars.

    The box rules only show up if the fixture really spans all three bands, so the
    length and the span are asserted here rather than trusted.
    """
    b = synth_week_bars(monday, n_days=1, n_bars=288)
    assert len(b) == 288
    assert b.index.min() == pd.Timestamp(f"{monday} 06:00")
    assert b.index.max() == pd.Timestamp(f"{monday} 06:00") + pd.Timedelta(hours=23, minutes=55)
    return b


def test_a_full_day_is_three_session_boxes(synth_week_bars):
    box = ms.session_boxes(_full_day(synth_week_bars))
    assert list(box["session"]) == ["Asia", "London", "NY"]
    assert list(box["start"]) == [pd.Timestamp("2025-03-03 06:00"),
                                  pd.Timestamp("2025-03-03 16:00"),
                                  pd.Timestamp("2025-03-03 21:00")]


def test_the_ny_box_runs_across_the_hkt_midnight(synth_week_bars):
    """NY is 21:00-05:55 HKT, so one run covers two calendar dates. A test that only
    counted boxes per date would miss a split at midnight."""
    box = ms.session_boxes(_full_day(synth_week_bars))
    assert box.loc[2, "end"] == pd.Timestamp("2025-03-04 05:55")


def test_box_edges_are_the_bands_own_extremes(synth_week_bars):
    b = _full_day(synth_week_bars)
    box = ms.session_boxes(b)
    asia = b[(b.index.hour >= 6) & (b.index.hour < 16)]
    assert box.loc[0, "low"] == asia["low"].min()
    assert box.loc[0, "high"] == asia["high"].max()
    ny = b[(b.index.hour >= 21) | (b.index.hour < 6)]
    assert box.loc[2, "low"] == ny["low"].min()
    assert box.loc[2, "high"] == ny["high"].max()


def test_a_gap_inside_a_session_starts_a_second_box(synth_week_bars):
    """Bands are contiguous, so the only thing that can split a run is missing bars:
    a hole in Asia must not be painted as one box spanning the hole."""
    b = _full_day(synth_week_bars)
    b = b[~((b.index >= "2025-03-03 06:30") & (b.index < "2025-03-03 07:00"))]
    box = ms.session_boxes(b)
    assert list(box["session"])[:3] == ["Asia", "Asia", "London"]
    assert box.loc[0, "end"] == pd.Timestamp("2025-03-03 06:25")
    assert box.loc[1, "start"] == pd.Timestamp("2025-03-03 07:00")


def test_boxes_partition_real_bars_without_overlap(small):
    """Every bar belongs to exactly one run, and runs are ordered and disjoint."""
    box = ms.session_boxes(small)
    n = ((box["end"] - box["start"]) / STEP).round() + 1
    assert int(n.sum()) == len(small)
    assert (box["start"].to_numpy()[1:] >= box["end"].to_numpy()[:-1]).all()
    assert set(box["session"]) == {"Asia", "London", "NY"}


def test_empty_input_gives_an_empty_box_table(synth_week_bars):
    box = ms.session_boxes(_full_day(synth_week_bars).iloc[:0])
    assert box.empty
    assert list(box.columns) == ["session", "start", "end", "low", "high"]


def test_hour_to_band_table_unchanged_by_the_refactor():
    """`session_seesaw` classifies bars with this split; the boxes must not redefine it."""
    expected = {h: ("Asia" if 6 <= h <= 15 else "London" if 16 <= h <= 20 else "NY")
                for h in range(24)}
    assert {h: ms._session_bucket(h) for h in range(24)} == expected
```

- [ ] **Step 2: Run them and watch them fail**

Run: `.venv/bin/python -m pytest tests/test_market_structure.py -q -k "box or band"`
Expected: FAIL with `AttributeError: module 'alpharesearch.market_structure' has no attribute 'session_boxes'` (the last test passes already and should be seen passing; `test_hour_to_band_table_unchanged_by_the_refactor` is a guard, not a new behaviour).

- [ ] **Step 3: Add the band table to config**

Insert in `alpharesearch/config.py` directly after the `SESSION_ORDER` list (line 29–30):

```python
# Coarse HKT-hour bands: which market is awake, read off the axis the chart uses. They
# tile the 24 hours, so a bar falls in exactly one. Deliberately NOT the DST-aware
# `SESSIONS` windows above - the annotator's session shading trades a summer/winter
# shift for one definition that lines up with the printed clock (spec §9).
HKT_SESSION_BANDS: dict[str, tuple[int, int]] = {
    "Asia":   (6, 16),    # 06:00-15:55 HKT
    "London": (16, 21),   # 16:00-20:55
    "NY":     (21, 6),    # 21:00-05:55, wrapping past the HKT midnight
}
```

- [ ] **Step 4: Write the function and point `_session_bucket` at the table**

In `alpharesearch/market_structure.py`, add the package import next to the existing ones (after `import pandas as pd`, line 13):

```python
from . import config
```

Replace `_session_bucket` (lines 503–509) and add `session_boxes` under it:

```python
def _session_bucket(hour: int) -> str:
    """Coarse HKT session split, shared by the see-saw test and the chart's shading."""
    for name, (start, end) in config.HKT_SESSION_BANDS.items():
        inside = start <= hour < end if start < end else hour >= start or hour < end
        if inside:
            return name
    raise ValueError(f"hour {hour} falls in no session band")


def session_boxes(bars: pd.DataFrame,
                  step: pd.Timedelta = pd.Timedelta(minutes=5)) -> pd.DataFrame:
    """One row per contiguous run of a coarse HKT session band.

    Columns are `session, start, end, low, high`. A run ends when the band changes *or*
    when the bars stop being consecutive, so a data hole or a closed weekend can never
    fuse two sessions into one box. The NY band wraps past midnight, so one run spans
    two HKT dates.

    `start` and `end` are the timestamps of the run's first and last bar; a bar's own
    width is added by whoever draws the box, which is how `candle_data` places candles.
    Empty input returns an empty frame carrying those columns.
    """
    if bars.empty:
        return pd.DataFrame(columns=["session", "start", "end", "low", "high"])
    ts = bars.index
    sess = np.array([_session_bucket(h) for h in ts.hour])
    new_run = np.empty(len(bars), dtype=bool)
    new_run[0] = True
    new_run[1:] = (sess[1:] != sess[:-1]) | ((ts[1:] - ts[:-1]) != step)
    d = pd.DataFrame({"session": sess, "run": np.cumsum(new_run), "ts": ts,
                      "low": bars["low"].to_numpy(), "high": bars["high"].to_numpy()})
    out = d.groupby("run", sort=True).agg(
        session=("session", "first"), start=("ts", "min"), end=("ts", "max"),
        low=("low", "min"), high=("high", "max"))
    return out.reset_index(drop=True)[["session", "start", "end", "low", "high"]]
```

Built with a named-aggregation `groupby.agg` rather than `groupby.apply`: `apply` over groups on a frame that still holds the grouping column emits a pandas `FutureWarning` asking for `include_groups=False` (the study scripts in this repo already had to pass it), and the app tests run with `-W error::DeprecationWarning`, which turns Bokeh deprecations into failures — so warning-free code is the house rule, not a stylistic preference.

One copy of the split stays outside this table, on purpose: `scripts/nb_build_part1.py:127` defines `_sess` inside a notebook cell string for the H12 see-saw table. Changing it would silently restate a number in an already-executed report, which is out of scope here — but if that notebook is ever regenerated, its split should be pointed at `config.HKT_SESSION_BANDS` so the two cannot disagree.

- [ ] **Step 5: Run the new tests, then the whole module**

Run: `.venv/bin/python -m pytest tests/test_market_structure.py -q -k "box or band"`
Expected: PASS (7 passed)
Run: `.venv/bin/python -m pytest tests/test_market_structure.py -q`
Expected: PASS, including `test_session_seesaw_table`, which proves the refactored `_session_bucket` still classifies bars as before.

- [ ] **Step 6: Commit**

```bash
git add alpharesearch/config.py alpharesearch/market_structure.py tests/test_market_structure.py
git commit -m "feat(sessions): session_boxes over contiguous coarse HKT bands"
```

---

### Task 2: Paint the boxes behind the candles

**Files:**
- Modify: `scripts/level_annotator_app.py` (constants at 33–38, `build_app` at 76–100, new `session_box_data`, `_load_week` at 313–330)
- Test: `tests/test_level_annotator_app.py` (new fixture + class)

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_level_annotator_app.py`. The existing `ctx` fixture builds days of 12 bars (one hour each), which would put every bar in the Asia band, so these tests need a fixture whose days span a full 24 hours:

```python
@pytest.fixture
def wctx(tmp_path, synth_week, app):
    """A live app over weeks whose days cover the whole 24 hours.

    288 bars per date is one HKT day (06:00 -> 05:55), so each day holds all three
    session bands. Two weeks exist so a test can jump between them; the week that ends
    up loaded first depends on the shuffle, so the fixture pins it to 2025-03-03.
    """
    bars = pd.concat([synth_week("2025-03-03", n_days=5, n_bars=288),
                      synth_week("2025-03-10", n_days=5, n_bars=288)])
    doc = Document()
    out = app.init(doc, bars=bars, levels_path=tmp_path / "levels.csv",
                   queue_path=tmp_path / "queue.json", rng=np.random.default_rng(0))
    app._load_week(out, "2025-03-03")
    out["doc"] = doc
    return out


class TestSessionBoxes:
    def test_a_loaded_week_paints_three_boxes_a_day(self, wctx, app):
        assert len(wctx["box_src"].data["left"]) == 15   # 5 days x Asia/London/NY
        assert sorted(set(wctx["box_src"].data["label"])) == ["Asia", "London", "NY"]

    def test_the_first_box_is_the_first_day_asia_run(self, wctx, app):
        d = wctx["box_src"].data
        assert d["left"][0] == np.datetime64("2025-03-03 06:00")
        assert d["right"][0] == np.datetime64("2025-03-03 16:00")   # last bar 15:55 + 5 min
        assert d["label"][0] == "Asia"
        assert d["fill"][0] == app.SESSION_COLORS["Asia"]

    def test_box_edges_are_the_session_high_and_low(self, wctx, app):
        """Checked against the bars, not against `session_boxes`, so a bug in that
        function cannot be agreed with by both sides of the assertion."""
        week = wctx["bars"][(wctx["bars"].index >= wctx["week_start"])
                            & (wctx["bars"].index <= wctx["week_end"])]
        asia = week[(week.index.hour >= 6) & (week.index.hour < 16)]
        d = wctx["box_src"].data
        assert d["top"][0] == asia["high"].max()
        assert d["bottom"][0] == asia["low"].min()

    def test_boxes_paint_behind_the_candles(self, wctx, app):
        assert wctx["box_renderer"].level == "underlay"
        assert wctx["session_text"].level == "underlay"

    def test_boxes_stay_out_of_the_hover(self, wctx, app):
        from bokeh.models import HoverTool
        hover = next(t for t in wctx["fig"].tools if isinstance(t, HoverTool))
        assert [r.name for r in hover.renderers] == ["bodies"]

    def test_a_week_jump_repaints_the_boxes(self, wctx, app):
        app._load_week(wctx, "2025-03-10")
        d = wctx["box_src"].data
        assert len(d["left"]) == 15
        assert min(d["left"]) >= np.datetime64(wctx["week_start"])
        assert max(d["right"]) <= np.datetime64(wctx["week_end"]) + np.timedelta64(5, "m")

    def test_shading_does_not_disturb_a_drawn_level(self, wctx, app):
        click(wctx, app, float(wctx["lo"]) + 1.0, "add")
        assert len(wctx["prices"]) == 1
        assert wctx["line_renderers"][0].visible is True
        assert len(wctx["box_src"].data["left"]) == 15

    def test_session_box_data_of_an_empty_week_is_empty(self, app):
        empty = pd.DataFrame({"open": [], "high": [], "low": [], "close": []},
                             index=pd.DatetimeIndex([], name="datetime"))
        assert len(app.session_box_data(empty)["left"]) == 0
```

- [ ] **Step 2: Run them and watch them fail**

Run: `.venv/bin/python -m pytest tests/test_level_annotator_app.py -q -k SessionBoxes -W error::DeprecationWarning`
Expected: FAIL with `KeyError: 'box_src'` (and `AttributeError: module 'level_annotator_app' has no attribute 'session_box_data'` for the last one).

- [ ] **Step 3: Add the palette and the box data builder**

In `scripts/level_annotator_app.py`, add one import below `from alpharesearch.data import load_bars` (line 31):

```python
from alpharesearch.market_structure import session_boxes
```

and after the existing palette constants (lines 33–38):

```python
# Session shading (spec §9): context, not annotation, so it is painted under the candles
# and nothing about it reaches the CSV.
SESSION_COLORS = {"Asia": "#ff9800", "London": "#43a047", "NY": "#1e88e5"}
SESSION_FILL_ALPHA = 0.12
SESSION_LINE_ALPHA = 0.35
```

and after `candle_data` (which ends at line 57):

```python
def session_box_data(week: pd.DataFrame) -> dict:
    """The session rectangles for one week, in the columns `quad` and `text` read.

    `end` is the run's last bar, so the right edge gets the same one-bar width a candle
    does; the label sits centred on the box's top edge.
    """
    rows = session_boxes(week)
    left = rows["start"].to_numpy()
    right = rows["end"].to_numpy() + np.timedelta64(5 * 60 * 10**6, "ns")
    color = [SESSION_COLORS[s] for s in rows["session"]]
    return {"left": left, "right": right,
            "top": rows["high"].to_numpy(), "bottom": rows["low"].to_numpy(),
            "fill": color, "line": color,
            "bx": left + (right - left) / 2.0, "by": rows["high"].to_numpy(),
            "label": list(rows["session"])}
```

- [ ] **Step 4: Create the source and the two underlay renderers**

In `build_app`, insert between the wick `fig.segment(...)` call (ends line 81) and `fig.add_tools(HoverTool(...))` (line 82), so the hover tool keeps naming only `bodies`:

```python
    # Session shading, under the candles: one source, one rectangle glyph, one text
    # glyph, ~15 rows per week. Not hoverable and not hit-tested.
    box_src = ColumnDataSource(data={"left": [], "right": [], "top": [], "bottom": [],
                                     "fill": [], "line": [], "bx": [], "by": [],
                                     "label": []})
    box_renderer = fig.quad(left="left", right="right", top="top", bottom="bottom",
                            fill_color="fill", fill_alpha=SESSION_FILL_ALPHA,
                            line_color="line", line_alpha=SESSION_LINE_ALPHA,
                            line_width=1, source=box_src, level="underlay",
                            name="session_boxes")
    session_text = fig.text(x="bx", y="by", text="label", text_color="line",
                            source=box_src, text_font_size="10px", text_alpha=0.8,
                            text_align="center", text_baseline="bottom", y_offset=2,
                            level="underlay", name="session_labels")
```

and add the three handles to `ctx` (the dict literal at lines 93–100), on the same line as `"bar_src"`:

```python
           "bar_src": bar_src, "box_src": box_src, "box_renderer": box_renderer,
           "session_text": session_text, "handle_src": handle_src, "handles": handles,
```

- [ ] **Step 5: Repaint on every week load**

In `_load_week`, add one line next to the candle assignment (line 324):

```python
    ctx["bar_src"].data = candle_data(week)
    ctx["box_src"].data = session_box_data(week)   # shading follows the candles
```

- [ ] **Step 6: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_level_annotator_app.py -q -W error::DeprecationWarning`
Expected: PASS, all of them (the existing classes included), no warnings.

- [ ] **Step 7: Commit**

```bash
git add scripts/level_annotator_app.py tests/test_level_annotator_app.py
git commit -m "feat(annotator): shade Asia/London/NY session ranges under the candles"
```

---

### Task 3: The Sessions toggle

**Files:**
- Modify: `scripts/level_annotator_app.py` (`build_app` button block ~108–126, new `_set_sessions`)
- Test: `tests/test_level_annotator_app.py` (`TestSessionBoxes`)

- [ ] **Step 1: Write the failing tests**

Append to the `TestSessionBoxes` class:

```python
    def test_the_toggle_starts_on_and_hides_both_box_renderers(self, wctx, app):
        assert wctx["sessions_toggle"].label == "Sessions"
        assert wctx["sessions_toggle"].active is True
        app._set_sessions(wctx, False)
        assert wctx["box_renderer"].visible is False
        assert wctx["session_text"].visible is False
        app._set_sessions(wctx, True)
        assert wctx["box_renderer"].visible is True

    def test_hiding_the_shading_leaves_levels_and_tools_alone(self, wctx, app):
        click(wctx, app, float(wctx["lo"]) + 1.0, "add")
        p0 = wctx["prices"][0]
        drag(wctx, app, p0, p0 + 2.0)          # a real level, moved by a real gesture
        before = (wctx["fig"].toolbar.active_drag, wctx["line_renderers"][0].visible)
        app._set_sessions(wctx, False)
        assert (wctx["fig"].toolbar.active_drag,
                wctx["line_renderers"][0].visible) == before
        assert wctx["prices"] == [pytest.approx(p0 + 2.0)]

    def test_clicking_the_button_runs_the_same_function(self, wctx, app):
        """The widget has to be wired, not just present: fire the event the way the
        server does, with the button already attached to the document."""
        from bokeh.events import ButtonClick
        btn = wctx["sessions_toggle"]
        btn.active = False
        wctx["doc"].callbacks.trigger_event(ButtonClick(model=btn))
        assert wctx["box_renderer"].visible is False
```

- [ ] **Step 2: Run them and watch them fail**

Run: `.venv/bin/python -m pytest tests/test_level_annotator_app.py -q -k "toggle or shading_leaves or clicking_the_button"`
Expected: FAIL with `KeyError: 'sessions_toggle'` and `AttributeError: module 'level_annotator_app' has no attribute '_set_sessions'`.

- [ ] **Step 3: Add the widget and its callback**

Extend the `bokeh.models` import (lines 23–24) to include `Toggle` (alphabetical, after `ResetTool`):

```python
from bokeh.models import (BoxZoomTool, Button, ColumnDataSource, DataRange1d, Div,
                          HoverTool, Label, PanTool, ResetTool, Toggle, WheelZoomTool)
```

In `build_app`, after the `rnd` button is wired (lines 114–115):

```python
    sessions = Toggle(label="Sessions", active=True, button_type="default")
    sessions.on_click(lambda ev: _set_sessions(ctx, sessions.active))
```

put it in the sidebar next to the week jump, by changing the layout line (line 126) from `column(rnd, info, status)` to:

```python
    layout = column(title, row(*buttons.values()), fig,
                    column(row(rnd, sessions), info, status),
                    sizing_mode="stretch_width")
```

and register it in `ctx` beside `"random_button"` (line 124):

```python
    ctx["random_button"], ctx["sessions_toggle"] = rnd, sessions
```

Add the function next to `_set_mode` (after line 166):

```python
def _set_sessions(ctx, on):
    """Show or hide the session shading. Nothing else changes: no tool, no level."""
    ctx["box_renderer"].visible = bool(on)
    ctx["session_text"].visible = bool(on)
```

- [ ] **Step 4: Run the tests**

Run: `.venv/bin/python -m pytest tests/test_level_annotator_app.py tests/test_annotation.py -q -W error::DeprecationWarning`
Expected: PASS

- [ ] **Step 5: Full regression**

Run: `.venv/bin/python -m pytest tests/ -q --ignore=tests/test_rl.py -p no:warnings`
Expected: PASS (one pre-existing skip in the RL suite is unrelated)

- [ ] **Step 6: Commit**

```bash
git add scripts/level_annotator_app.py tests/test_level_annotator_app.py
git commit -m "feat(annotator): Sessions toggle for the shading"
```

---

### Task 4: Look at it, then document it

The app tests prove the wiring; only a browser can prove the shading is legible. Task 6 of the annotator plan is the model for how far to go: **screenshot every claim**, because a check that reads only the status text once passed against a blank canvas.

**Files:**
- Modify: `README.md` (the annotator section)
- Modify: `docs/superpowers/plans/2026-12-08-session-shading.md` (this file — a notes section at the end)

- [ ] **Step 1: Clean the slate**

```bash
printf 'week_start,week_end,price,created_at\n' > annotations/drawn_levels.csv
```

- [ ] **Step 2: Launch the server in the background**

Use the Bash tool with `is_background: true` — a `nohup ... &` started inside a foreground call is killed when that call returns:

```bash
.venv/bin/bokeh serve scripts/level_annotator_app.py --port 5007 --allow-websocket-origin=localhost:5007
```

Open `http://localhost:5007/level_annotator_app`.

- [ ] **Step 3: Screenshot the default view**

`take_screenshot` to a file and read it. Expected: candles with three coloured translucent bands per day, orange then green then blue left to right, session names legible above each box, the drawn-level colour still readable over all three. If a band is unreadable, raise `SESSION_FILL_ALPHA` no higher than 0.18 rather than darkening the border, and re-screenshot.

- [ ] **Step 4: Click Random week and screenshot again**

Expected: a different week, still fully shaded, still fully drawn (this is the check that caught the `DataRange1d` blank canvas in the annotator's Task 6).

- [ ] **Step 5: Exercise the gestures over a box**

- Add mode: click inside a shaded box → status `drew <price>` and a CSV row at that price.
- Move mode: press on a level drawn inside a box, drag, release → status `moved <old> → <new>`, CSV repriced. The box must not be draggable and the chart must not pan.
- Delete mode: click the level → status `deleted <price>`.
- Hover a candle inside a box → the tooltip lists time and OHLC only.
- Toggle **Sessions** off and on → shading disappears and returns, candles and levels untouched.

Screenshot the drag mid-flight and after the release.

- [ ] **Step 6: Stop the server and confirm the tree is clean**

Kill the background terminal, then:

```bash
printf 'week_start,week_end,price,created_at\n' > annotations/drawn_levels.csv
git status --short
```

Expected: no new files beyond the ones this plan touches; `annotations/week_queue.json` stays ignored.

- [ ] **Step 7: Document it**

In `README.md`, in the "Annotating price levels by hand" section, add after the mode-button paragraph:

```markdown
Each trading day is shaded behind the candles for the three sessions — orange Asia
(06:00-16:00 HKT), green London (16:00-21:00), blue New York (21:00-06:00, running
through the HKT midnight). A box covers that session's high and low, its edges fixed to
the HKT clock rather than to summer/winter London or New York time. The **Sessions**
button hides the shading. Nothing about the boxes is stored: they are derived from the
price file, and only your drawn levels are.
```

- [ ] **Step 8: Write the notes section of this plan**

Append a `## Implementation notes` section describing any deviation from the code above (colour tweaks, a changed alpha, a renderer that had to be built in a different order) and exactly which of Steps 3–5 were confirmed by screenshot. Leave nothing claimed that was not looked at.

- [ ] **Step 9: Commit**

```bash
git add README.md docs/superpowers/plans/2026-12-08-session-shading.md
git commit -m "docs(annotator): session shading notes and verification"
```

---

## Self-Review

**Spec coverage (§9):** fixed HKT bands with the table in config and `_session_bucket` delegating — Task 1 Step 3; `session_boxes` returning one row per contiguous run with gap handling, midnight wrap and `start`/`end` at bar timestamps — Task 1 Step 4; the three runs a day, the midnight test, the gap test, the partition test and the unchanged-table guard — Task 1 Step 1; one source with a `quad` and a `text` at `level="underlay"`, colours and alphas as tabulated — Task 2 Steps 3–4; box edges equal to the session high/low — asserted independently of the function in Task 2 Step 1; boxes excluded from hover and from hit testing — Task 2 Step 1 and Step 4 (the hover tool is built before the boxes exist and never names them); repaint on week load — Task 2 Step 5; the `Toggle` that changes nothing else — Task 3; nothing persisted — no task writes a file, and Task 3 Step 1 asserts a level still round-trips with shading off; legibility in the browser — Task 4.

**Placeholders:** none. Every code step carries the code, every command carries its expected outcome.

**Type consistency:** `session_boxes` returns `session, start, end, low, high` and `session_box_data` reads exactly `rows["start"]`, `rows["end"]`, `rows["high"]`, `rows["low"]`, `rows["session"]`; the source columns the tests read (`left, right, top, bottom, fill, line, bx, by, label`) are the ones `build_app` binds; `ctx` keys used in tests (`box_src`, `box_renderer`, `session_text`, `sessions_toggle`, `lo`, `prices`, `line_renderers`, `week_start`, `week_end`, `bars`, `fig`, `doc`) are all created in Tasks 2–3. `SESSION_COLORS` is keyed by the same `Asia`/`London`/`NY` strings that `config.HKT_SESSION_BANDS` uses — note these are *display* names and differ in case from the lowercase `config.SESSIONS` keys, which this plan does not touch.
