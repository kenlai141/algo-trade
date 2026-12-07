# Interactive Level Annotator — Design

Date: 2026-12-07
Status: approved by user (both design parts); §9 session shading approved 2026-12-08
Deliverable: a local interactive candlestick chart where the user draws horizontal
price levels per calendar week, persisted to a CSV for later analysis.

## 1. Purpose

The research pipeline tests hypotheses defined by *programmatically derived* levels
(prior-day range, Asia high/low, EMA250, Fibonacci retracements). The user wants a
hand-annotation tool: view one random week of XAUUSD M5 at a time, click to mark the
price levels that stand out visually, and keep those levels on disk so a later study
can ask whether hand-drawn levels behave differently from derived ones.

Out of scope: any analysis of the levels beyond reading/writing them, any new feature
registration, any change to the existing studies or the `data_cache` artifacts.

## 2. Chosen approach

**Python + Bokeh server app.** Considered and rejected:

- *FastAPI + TradingView lightweight-charts* — best-in-class drawing UX, but adds a JS
  layer, an HTTP API and a vendored bundle to a repo that is otherwise pure Python.
- *Streamlit + Plotly* — fastest to scaffold, but Plotly has no native drag-to-adjust a
  line, which gives up the interaction the user explicitly chose.

Bokeh's Python-side tap and pan event callbacks are enough to build click-to-place and
drag-to-adjust directly, and persistence is a pandas call with no transport layer.
(Its `LineEditTool` looked like the ready-made answer for dragging, but it can only drag
vertices held in the *same* source as the line, and separating several levels in one
source with NaN breaks makes the renderer unhittable — measured in the browser, where no
level could be grabbed. The app therefore reads pointer positions itself.)

## 3. File layout

```
alpharesearch/annotation.py         pure logic, no Bokeh import — fully unit-tested
alpharesearch/market_structure.py   + `session_boxes`: the session shading's numbers
scripts/level_annotator_app.py      Bokeh document + tool wiring only
tests/test_annotation.py            TDD suite for the pure module
annotations/drawn_levels.csv        the levels (tracked in git)
annotations/week_queue.json         un-shown week cursor (git-ignored)
requirements.txt                    + bokeh, pinned
.gitignore                          + .superpowers/, annotations/week_queue.json
```

The split follows the existing invariant that computation lives in `alpharesearch/`
and `scripts/` holds thin entry points; it exists so the week-selection and CSV rules
are testable without starting a Bokeh server.

Launch: `.venv/bin/bokeh serve scripts/level_annotator_app.py --show`
→ `http://localhost:5006/level_annotator_app` (Bokeh names the URL after the file).

## 4. Data source and week definition

Bars come from `alpharesearch.data.load_bars()` against `XAUUSD_M5_HKT.csv` — the raw
CSV, not `data_cache/bars.parquet` — so the tool works whether or not the cache has
been rebuilt. `load_bars` already rejects `high < low` and non-positive prices.

A **week is an ISO calendar week of the HKT wall-clock bar timestamp**, which in
practice is Monday–Friday because FX is flat on weekends. This deliberately does *not*
use the research pipeline's NY-shifted `trading_day`, whose weeks straddle Friday
afternoons; a Mon–Fri block is what reads correctly on screen.

`week_start` / `week_end` are the timestamps of the first and last bar in that week.
A week enters the rotation only if it contains all 5 distinct trading dates, so the
user is never handed a 2-day stub.

## 5. Persistence

`annotations/drawn_levels.csv`, one row per drawn line:

| column | type | meaning |
|---|---|---|
| `week_start` | ISO datetime | first bar of the week the line was drawn in |
| `week_end` | ISO datetime | last bar of that week |
| `price` | float | the level |
| `created_at` | ISO datetime | when the user drew it |

Writes are immediate on every add / drag-release / delete — there is no save button to
forget. Each write goes to a temp file in the same directory followed by `os.replace`,
so an interrupted write cannot leave a half-written CSV. Deleting rewrites the file
without that row. `(week_start, week_end)` is the join key that scopes a week's lines.

Row identity: because the schema has no id column, a line is addressed by
`(week_start, price)`. Two lines at the same price in the same week are therefore the
same level — adding a duplicate is a no-op rather than a second row, which also keeps
drag and delete unambiguous.

## 6. UI and interaction

Candles are Bokeh `quad` bodies plus `segment` wicks, coloured by bar direction; hover
reports the bar datetime and OHLC. A week is ~1,380 M5 bars, navigated by zoom/pan.

Three mutually exclusive mode buttons, because placing, dragging and panning all want
the left mouse button and guessing intent would misfire:

- **Add line** (default) — one click creates a horizontal line at the clicked price and
  persists it.
- **Move line** — press within a few pixels of a level to take hold of it, drag, release
  to save. Only the pointer's height is read, so a drag can never tilt a level or shift
  its ends; the line previews under the cursor and the CSV is written once, on release.
  No drag tool is active in this mode, so the chart itself stays put while a level moves.
- **Delete line** — a click on a line removes it and rewrites the CSV.

Wheel zoom, box zoom and reset stay available in every mode, so the view is never
locked; panning by dragging is not available in Move mode, where the left button belongs
to the level — switch back to Add or Delete to drag the chart. Lines are labelled with
their price at the right edge.

Sidebar: **Random week** button, the current week's Monday, and a count of lines saved
for that week. The button draws from a queue of eligible weeks shuffled once at
startup, advancing without repeats until the queue empties, then reshuffling. The
cursor persists to `annotations/week_queue.json` so a restart doesn't re-show weeks.
The sidebar also has a **Sessions** switch that shades and unshades the Asia/London/NY
boxes described in §9; it changes no interaction.

## 7. Failure handling

- CSV absent → treated as zero lines; created on first write.
- CSV malformed → **refuse to start**, naming the path and offending row. Silently
  overwriting a file that may hold extensive annotation work is the one unacceptable
  failure.
- Price non-finite, or outside the plotted week's `[low, high]` widened by 10% of that
  week's range → rejected as a typo rather than persisted.
- No complete weeks in the data → startup error, not an empty chart.
- Two browser tabs share one CSV and can overwrite each other. Supported limitation:
  use one tab.

## 8. Testing

`tests/test_annotation.py` (pure module, no Bokeh):
- ISO week bucketing is correct across a year boundary.
- weeks missing a trading date are excluded from the rotation.
- the sampler yields every eligible week before any repeat, then reshuffles; seeded so
  the test is deterministic.
- append → load → delete round-trip preserves price precision, scopes lines to their
  own week, and leaves no temp files behind.
- absent CSV loads as empty; malformed CSV raises with path and row number.

Bokeh app: a smoke test asserting `build_doc()` produces the expected renderers and the
three tool modes with the right enabled flags. This catches Bokeh API drift at test
time instead of at launch. Actual drag feel is verified by hand in the browser.

## 9. Session shading (added 2026-12-08)

The chart shades the three trading sessions, so a drawn level can be read against the
market that printed it. Two decisions the user made: the boxes follow the **fixed HKT
clock** rather than the DST-aware `config.SESSIONS` windows, and they are **decoration
only — nothing about them is stored**.

**Definition.** Asia = 06:00–15:55, London = 16:00–20:55, NY = 21:00–05:55 HKT: the same
coarse split `market_structure._session_bucket` already uses for the see-saw test. The
three bands tile the 24 hours, so boxes never overlap and no bar is left unshaded. The
edges do not move with summer/winter time — a deliberate trade, because the axis the user
reads *is* HKT and one definition beats two that can disagree.

`alpharesearch/market_structure.py` gains `session_boxes(bars)`, returning one row per
*contiguous run* of a band with columns `session, start, end, low, high`. A run ends when
the band changes **or** when the next bar is not the next 5 minutes, so a data gap or a
closed weekend cannot fuse two sessions. Since the NY band wraps past midnight, one run
spans two HKT dates. `start` and `end` are the timestamps of the run's first and last bar;
the renderer adds the bar width, as `candle_data` does. The hour-to-band table moves to
`config.HKT_SESSION_BANDS` and `_session_bucket` reads it, so the study and the chart
cannot drift apart.

**Rendering.** One `quad` for the rectangles and one `text` for the names, both fed by a
single ~15-row `ColumnDataSource`, both drawn at `level="underlay"` so candles, wicks and
drawn levels paint on top:

| band | colour | fill alpha |
|---|---|---|
| Asia | `#ff9800` orange | 0.12 |
| London | `#43a047` green | 0.12 |
| NY | `#1e88e5` blue | 0.12 |

Border in the same hue at alpha 0.35. A box's top and bottom are its run's session high
and low; its left and right are the run's first bar and last bar plus one bar width.
The boxes are not hover renderers and are not hit-tested, so hovering still reports
candles only, and because Add/Move/Delete read the pointer's *coordinates* rather than
picking renderers, a box can never intercept a gesture meant for a level.

**Control.** A `Toggle` labelled **Sessions**, active by default, that flips `visible` on
those two renderers and nothing else. It is not a fourth mode: it must leave
`toolbar.active_drag` alone, and the chart must behave identically with shading off.

**Testing.** `session_boxes` is pure and unit-tested: three runs in a full day, the NY run
running across midnight, a gap splitting a run, box edges equal to the band's own
high/low, runs partitioning the bars with no overlap on real data, empty input, and the
unchanged hour-to-band table. The app tests assert the box source is repainted on a week
load, both renderers are underlays, the hover tool still lists only the candle bodies,
toggling hides the shading without disturbing a drawn level, and clicking the button
wires to the same function. Colour and legibility are checked in the browser with
screenshots.
