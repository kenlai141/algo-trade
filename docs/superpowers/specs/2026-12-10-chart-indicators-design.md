# Chart Indicators (EMA / RSI) — Design

**Date:** 2026-12-10 · **Branch:** `feat/manual-backtest`
**Builds on:** `2026-12-10-manual-backtest-replay-design.md` (the replay app) and the
bar-position x axis added in 68d2ad3.

## 1. Purpose

The replay chart currently shows candles, trade markers and an equity curve. To judge a
level or a breakout by eye the user wants the usual overlays on the same bars they are
trading: an EMA of any window they choose, an RSI of any period, and later more indicators
of both kinds. Requested: *"allow user to add indicators to chart. custom window EMA.
custom RSI... there will be more indicators user can choose. some indicator will overlay,
some will be stack downwards."*

Indicators are **reading aids, not signals**. They never touch the trade model: no fill
price, no statistic and no CSV row may depend on whether an indicator is on the chart.

## 2. Chosen approach

Three pieces, each with one job:

1. **`alpharesearch/indicators.py`** — a pure registry (no Bokeh, no pandas-plotting) that
   says what each indicator is: its parameters, how to compute it, and whether it overlays
   the price or needs its own pane. Adding an indicator later is one entry here and nothing
   else.
2. **`render_frame()`** in the same module — the rule that an indicator is computed over
   *all* bars up to the cursor and only the on-screen slice is returned. This is where the
   bar-position axis and the warm-up depth are handled, so the app never has to.
3. **The app** — controls, renderer lifecycle, pane layout, persistence of the *settings
   list* only.

Rejected alternatives, with the reason:

- **Reuse `alpharesearch/features.py` as the indicator source.** Those columns are
  deliberately transformed for modelling — `rsi_14` is `RSI − 50`, `dist_ema_20_atr` is a
  difference divided by ATR. Plotting them would show a shifted, normalised series on a
  price axis. The raw primitives (`features.rsi`) *are* reused; the feature columns are not.
- **Compute over the drawn window only (300 warm-up + revealed).** An EMA(200) restarts from
  the first bar it sees, so its first ~200 values drift upward from the seed and the line is
  visibly wrong exactly where the user pans to inspect a level. Full-history compute costs
  1.2 ms for EMA(200) and 4.3 ms for RSI(14) over all 132,671 bars, so the cheaper-but-wrong
  option buys nothing.
- **Precompute indicators into the parquet cache.** They depend on a user-chosen period and
  on the cursor; a cache would go stale on every keystroke for no measurable gain.
- **Incremental (recursive) update per step.** Correct but stateful, and stateful is what
  creates "the line disagrees with the data" bugs. At 6 ms a recompute, the state is not
  worth having.

## 3. File layout

```
alpharesearch/indicators.py       NEW: registry + ema/rsi primitives + render_frame + settings file
alpharesearch/config.py           + MANUAL_INDICATORS_PATH
scripts/manual_backtest_app.py    controls, pane layout, per-step redraw, equity axis fix
tests/test_indicators.py          NEW: pure registry/render/persistence suite
tests/test_manual_backtest_app.py + TestIndicatorsOnChart, TestPaneGeometry, TestIndicatorRows,
                                    TestEquityOnTheBarAxis, TestRestoreAndHonesty
tests/conftest.py                 + zigzag_bars (bars that fall, which synth_week_bars does not)
.gitignore                        + manual_backtest/indicators.json
README.md                         "Indicators" subsection
docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md  §8 cross-reference
```

`alpharesearch/charting.py` is *not* touched: it owns candle geometry and axis labels, and
an indicator line is just `x` positions plus `y` values.

## 4. The registry

```python
KINDS = ("overlay", "pane")
PALETTE = ("#f2a93b", "#5b8def", "#ab47bc", "#26c6da", "#8d6e63", "#d4e157")

@dataclass(frozen=True)
class Param:
    name: str; label: str; default: float; lo: float; hi: float
    integer: bool = True                  # a window is a whole number of bars

@dataclass(frozen=True)
class Indicator:
    id: str                      # "ema" - the settings-file key
    label: str                   # "EMA" - what the dropdown shows
    kind: str                    # "overlay" | "pane"
    params: tuple[Param, ...]
    compute: Callable[..., dict[str, pd.Series]]   # (bars, **values) -> {series name: series}
    series: tuple[str, ...]      # the names compute() returns, in draw order
    y_range: tuple[float, float] | None = None     # pane only; None = autoscale
    guides: tuple[float, ...] = ()                 # pane only; horizontal reference lines

INDICATORS: dict[str, Indicator] = {}
def register(ind): ...
```

Two entries ship:

| id | kind | params | compute | pane extras |
|---|---|---|---|---|
| `ema` | overlay | period, default 200, 2–5000 | `{"ema": ema(close, period)}` | — |
| `rsi` | pane | period, default 14, 2–200 | `{"rsi": features.rsi(close, period)}` | `y_range=(0, 100)`, `guides=(30, 70)` |

`compute` returns a **dict of named series**, not one series, because the obvious next
entries (MACD = line/signal/histogram, Donchian = upper/lower/mid) are multi-line. One
shape for both cases keeps the app from growing a special path. `series` declares those names
on the entry, so drawing a line per series never has to run `compute` once just to find out what
it returns — and a registered entry that forgets it fails a registry test, not the browser.

`ema()` is the named helper the repo has never had: `close.ewm(span=n, adjust=False).mean()`,
matching the six inline uses in `features.py` and `regime.py` so a chart EMA and a feature
EMA cannot drift apart. `rsi()` is imported from `alpharesearch.features`, not reimplemented.

Colours come from `PALETTE`, consumed one entry per line drawn and in the user's list order, so
EMA 20 and EMA 200 are visibly different and so is the second line of the instance behind a
multi-series one. The list order is also the draw order.

**Validation** lives in `parse_params(ind, raw)`: values are coerced to float, rounded to
whole bars where the param is an integer window, and must fall inside `[lo, hi]`. Anything
else raises `ValueError` naming the parameter — the app turns that into a status line.

## 5. Drawing on a bar-position axis

`render_frame(bars, ind, params, warm_i, cursor)` computes over `bars[:cursor + 1]` and
returns `{"x": positions, **series}` where

```
x = np.arange(warm_i, cursor + 1) + 0.5
```

`+0.5` is the bar *centre*, the same convention as `_pos()` and the cursor rule, so a line
passes through the middle of the candles it belongs to instead of sitting half a bar early.
Every y array is the same length as x, with NaNs left in place: Bokeh breaks the line at a
NaN, which is the honest rendering of "not enough history yet".

That matters more than it sounds. `features.rsi` uses `wilder_smooth`, which sets
`min_periods=n`, so **RSI(14) is NaN for its first 14 bars** (indices 0-13; `diff()` spends
one) — and on a strictly rising series the down-average is zero and RSI is NaN *everywhere*.
The repo's own
`synth_week_bars` fixture only rises, so an RSI test written against it would pass while
drawing an empty pane. Tests therefore use a zig-zag fixture — `zigzag_bars`, added to
`tests/conftest.py` — and the all-NaN case is pinned as its own test so it stays documented
instead of becoming a bug report.

**Panes.** Each `kind == "pane"` instance gets its own `figure`:

- `x_range` is **the price chart's `x_range` object**, not a copy — one pan/zoom moves the
  price chart, every pane and the equity curve together, with no callback to keep in sync.
- `y_range` is `Range1d(*ind.y_range)` when the indicator declares one (RSI: 0–100, so the
  30/70 lines mean what they always mean regardless of the data in view), otherwise a
  `DataRange1d` that autoscales.
- `guides` are dashed horizontal lines.
- The x axis is **hidden** on every pane and on the equity curve. Time labels stay on the
  price chart, next to the bars they describe, and `_label_axis` needs no changes at all.
- Heights: `PRICE_H = 560`, `PANE_H = 150`, `PRICE_MIN_H = 280`; the price chart gives up
  `PANE_H` per pane and stops shrinking at `PRICE_MIN_H`, so a long stack scrolls the page
  rather than turning the candles into a sliver.

**Equity subplot.** It still has `x_axis_type="datetime"` while everything beside it is in
bar units — a defect left by 68d2ad3, fixed here: it takes the shared `x_range`, plots
`_pos(exit_ts)` instead of the raw timestamp, and its x axis is hidden. Consequence worth
knowing: the equity curve now shows the trades inside the visible window instead of
auto-ranging over all of them, which is the point of aligning the axes.

Its units are the ones the panel actually holds: the running sum of `ret_net` times 1e4,
titled **"Cumulative net return (bps)"**. `summarize()` reports the same quantity as
`net_bps`, so the last point on the curve is the number in the Stats div. The title it
arrived with ("Trade equity (net, log)") named neither the units nor the scale — nothing in
the app takes a log of anything.

## 6. When values are recomputed

On cursor movement (`step`, `decide`, `undo`), on a parameter change, on add/remove, and on
load. **Not** on zoom or pan: those change which of the already-computed points are on
screen, not their values, and the shared `x_range` does the work. Measured worst case over
the full 132,671-bar history: 1.2 ms EMA(200), 4.3 ms RSI(14).

Structural changes (add, remove, load) rebuild renderers and panes; a retune and a per-step
change only push new arrays into the existing `ColumnDataSource`s — the series an indicator
returns do not depend on its period, so there is nothing structural to rebuild, and the user's
zoom survives the edit. Neither ever recreates a figure.

## 7. Settings persistence

`manual_backtest/indicators.json`, git-ignored, written atomically (temp file +
`os.replace`, the `save_session` pattern):

```json
[{"id": "ema", "params": {"period": 200}},
 {"id": "rsi", "params": {"period": 14}}]
```

Values are never stored — only the request to compute them. `load_settings` raises
`MalformedIndicatorsError`; the app catches it, starts with no indicators and says so in the
status line, because a damaged preference file must not block trading (the `session.json`
rule, with a note added). An unknown `id` in the file is skipped with a note naming it, so a
registry entry removed later does not brick the app.

Two windows on one checkout share the file, and every structural change rewrites the whole
list, so a save names the text it last saw: if the file no longer holds it, the write is
refused, the other window's content becomes this window's baseline, and the status line says
the change was not saved. Refusing once beats silently destroying a setup never seen here,
and adopting their text beats wedging the writer shut.

## 8. Controls

A fourth row under the decision buttons:

```
Indicator [EMA   ▾]  period [200]  [+ Add]
EMA 200        ■ #f2a93b   period [200]  [×]
EMA 50         ■ #5b8def   period [50]   [×]
RSI 14         ■ #ab47bc   period [14]   [×]
```

- The dropdown lists every registry entry; changing it **rebuilds the parameter inputs** for
  that indicator, which is what lets a three-param MACD arrive without touching the app.
- `+ Add` appends an instance (the same indicator can be added twice with different
  periods), then persists and redraws.
- Each row edits its own period live; `×` removes that instance only.
- Bad input: status line, list and file untouched, chart unchanged.

## 9. Honesty constraints

- **No lookahead.** `render_frame` receives `bars[:cursor + 1]`; a bar after the cursor is
  not in the array it computes over. Pinned by spiking a future bar and asserting the drawn
  values are bit-identical.
- **Display only.** Adding, retuning or removing an indicator writes nothing to
  `trades.csv`/`session.json` and cannot change a fill: the same decision sequence with and
  without indicators produces identical trades.
- **Indicators follow the reveal.** A line never extends past the cursor bar, so it cannot
  preview where price is going.

## 10. Failure handling

| situation | behaviour |
|---|---|
| period blank / not a number / out of range | status line, nothing added or changed |
| unknown indicator id in `indicators.json` | that entry skipped, note names it, rest loads |
| `indicators.json` malformed, or not even decodable as text | treated as absent, note shown, app starts |
| indicator all-NaN in the visible window (short history, rising-only series) | empty line, no error, no axis distortion (fixed pane range keeps its scale) |
| no session started yet | indicator rows render against the loaded frame but draw nothing; controls still work so you can set up before starting |
| registry holds nothing at all | empty dropdown, `+ Add` disabled, page opens and the replay is unaffected |
| pane count large enough to hit `PRICE_MIN_H` | price chart stops shrinking; panes keep their height |

## 11. Testing

TDD, red first, in this order.

`tests/test_indicators.py` (pure):
- `ema` equals `ewm(span=n, adjust=False)` and `ema(close, 1) == close`; it matches the
  inline formula already used by `features._trend` for span 20/50/250.
- `rsi` is `features.rsi` — same object or identical output, so there is one implementation.
- `register`/`get`: unknown id raises naming the known ones; `KINDS` is only overlay/pane.
- `parse_params`: defaults applied, whole-number coercion, range violations and junk
  rejected with the parameter name in the message.
- `render_frame`: `x` equals `arange(warm_i, cursor+1) + 0.5`; every series is the same
  length; values past the cursor are absent; spiking a future bar changes nothing at or
  before the cursor; the value at `warm_i` equals the full-history value (not a
  window-restart value), which is the reason full-history compute exists.
- leading NaNs are preserved, not zero-filled; a rising-only frame gives an all-NaN RSI.
- `load_settings`/`save_settings` round trip; atomic (no `.tmp` left); malformed raises;
  unknown ids are skipped by the caller.
- **extensibility**: register a throwaway two-param pane indicator inside the test, render
  it through `render_frame`, and assert two series come back — proving a new indicator needs
  no app change.

`tests/test_manual_backtest_app.py::TestIndicatorsOnChart`:
- adding EMA puts one line renderer on the price chart whose x matches the candle centres;
- adding RSI creates a pane figure whose `x_range is ctx["fig"].x_range` (identity, not
  equality), with `y_range` 0–100 and two guide lines;
- two EMAs with different periods give two renderers and two palette colours;
- removing one drops its renderer/pane and rewrites the file;
- retuning a period replaces data in the existing renderer without adding one;
- `step` extends the line by one point and does not rebuild figures;
- pan does not recompute (a counter on `render_frame` stays put) but the shared range moves;
- price chart height shrinks by `PANE_H` per pane and never below `PRICE_MIN_H`;
- pane and equity x axes are hidden; the price chart still carries the only time labels;
- equity curve points are bar positions, not timestamps;
- reload restores the saved list before any step; malformed file starts clean with a note;
- indicators never write trades: `trades.csv` bytes unchanged across add/retune/remove, and
  a long/flat round trip gives the same fill prices with three indicators on as with none.

Full suite must stay green; the axis and warm-up tests from 5ac5456/68d2ad3 may not be
weakened.

**Manual sign-off (browser, screenshots):** EMA 20 + EMA 200 + RSI 14 over a weekend at 1h
(lines continuous across the collapsed gap, pane aligned when panning), RSI at 5m across the
daily break, a retuned period, and a reload restoring the three.

## 12. Not now

- The level annotator getting indicators. `indicators.py` and `render_frame` are app-agnostic
  so this is a UI-only follow-up.
- Pane hover tooltips and a value readout in the sidebar (the cursor's RSI number is genuinely
  useful; it is not what was asked for).
- Multi-param indicators (MACD, Bollinger, Donchian) and the colour/legend choices they force.
- Per-indicator visibility toggles, drag-reordering the stack, and crosshair sync between panes.
- Drawing indicator *events* (a cross, an overbought marker) as signals.
