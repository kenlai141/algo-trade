# algo-trade

## Annotating price levels by hand

    .venv/bin/bokeh serve scripts/level_annotator_app.py --show

Opens `http://localhost:5006/level_annotator_app` with one random calendar week of XAUUSD
M5 candles. **Add line** mode: click the chart to draw a horizontal level. **Move line**
mode: press on a level, drag it up or down, release to save. **Delete line** mode: click a
level to remove it. **Random week** jumps to a week not yet shown; every eligible Mon-Fri
week appears once before the rotation reshuffles.

Candles are plotted one bar apart rather than one clock tick apart, so the overnight break and
the weekend take up no space. Axis labels follow the window you are looking at — day names
across a week, hour names once you zoom into a day.

Every change is written immediately to `annotations/drawn_levels.csv`
(`week_start, week_end, price, created_at`), one row per level, scoped to the week it was
drawn in. The CSV is the source of truth: reloading the page restores whatever it holds.

Load the levels in a study:

    from alpharesearch.annotation import load_levels, levels_for_week

Design: `docs/superpowers/specs/2026-12-07-level-annotator-design.md`. Use one browser tab
at a time - concurrent sessions share the CSV and can overwrite each other.

## Manual backtest replay

Start the server from the repo root (no cache build needed - it reads `XAUUSD_M5_HKT.csv`
directly, so install `requirements.txt` first):

    .venv/bin/bokeh serve scripts/manual_backtest_app.py --show

This opens `http://localhost:5006/manual_backtest_app` in a browser; if the browser doesn't
open on its own, go to that address. To serve without launching a browser, drop `--show`.

### Running a session

1. Enter a **Start** time (HKT, e.g. `2025-03-03 08:00`), pick a **Timeframe**
   (5m/15m/1h/1d) and a **Cost / side** in `$/oz` (default `0.19`, the COMEX MGC figure),
   then press **Load / Start**. The 300 bars before the start time are drawn as context, so
   the session opens on real price action instead of a single candle. The view frames the
   most recent 160 bars and the rest of that history is one pan to the left; none of it is
   tradeable or priced into a result - every fill stays at the bar under the cursor.
2. **Step ▶** reveals the next bar. **Long / Short / Flat** open, flip or close the single
   position at the bar you can currently see — no future bar is ever shown, so a decision
   can't use information it shouldn't have. Every fill is at the visible bar's close.
3. **Undo** reverses your last decision — the position, not the cursor, so the chart never
   shows a bar again that you have already seen. **Stop session** closes any open position
   and finalises.

Win rate and supporting stats (trades, win rate, net bps, profit factor, avg win/loss,
max drawdown, USD/lot) update live from your closed trades; profit factor shows `—` whenever
there are no losing trades to divide by.

### Continuous bars

About a third of the clock span in this data holds no bar at all — the market closes for an
hour each day and for the weekend. The chart therefore plots candles one *bar* apart, so
Friday's last bar sits directly against Monday's first and the daily break costs the same
width as any other bar. Labels adapt to the window: day names when several sessions are
visible, hour names across a day or two, a fixed stride when zoomed into one hour; a session
too short to name (the couple of Saturday bars) is skipped rather than printed over Monday.
The trade-off is that equal distance along the axis now means equal bar count, not equal time
— a 5m view and a 1h view of the same width cover very different amounts of clock time. Prices
and fills are unaffected: trades, levels and hover text all still carry real timestamps.
The equity curve below the chart was moved onto the same bar axis, so it lines up with the
candles it describes instead of stretching across the hours nothing traded.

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

### Files and resuming

Each closed round trip is written immediately to `manual_backtest/trades.csv` (`session_id,
cost_per_side, entry_ts, exit_ts, side, entry_px, exit_px, bars_held, exit_reason, ret_gross,
cost, ret_net, pnl_price, pnl_usd_1lot`). That file is tracked in git — hand-made results
belong in the repo. The cursor and open position persist to `manual_backtest/session.json`,
which is git-ignored: opening the page again resumes the unfinished session where you left
it (with no undo history).

Exit reasons are `manual`, `flip`, `session_end` and `end_of_data`. Pressing
**Load / Start** while a position is still open books it as `session_end` rather than
dropping it, and reaching the end of the data books it as `end_of_data`.

Design: `docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md`.
Use one browser tab at a time — concurrent sessions share the files and can overwrite
each other. If `trades.csv` is hand-edited into a malformed state, the app says
`not saved - ...` and refuses to overwrite it; fix the file, then reload.
