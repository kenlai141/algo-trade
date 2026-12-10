# algo-trade

## Annotating price levels by hand

    .venv/bin/bokeh serve scripts/level_annotator_app.py --show

Opens `http://localhost:5006/level_annotator_app` with one random calendar week of XAUUSD
M5 candles. **Add line** mode: click the chart to draw a horizontal level. **Move line**
mode: press on a level, drag it up or down, release to save. **Delete line** mode: click a
level to remove it. **Random week** jumps to a week not yet shown; every eligible Mon-Fri
week appears once before the rotation reshuffles.

Every change is written immediately to `annotations/drawn_levels.csv`
(`week_start, week_end, price, created_at`), one row per level, scoped to the week it was
drawn in. The CSV is the source of truth: reloading the page restores whatever it holds.

Load the levels in a study:

    from alpharesearch.annotation import load_levels, levels_for_week

Design: `docs/superpowers/specs/2026-12-07-level-annotator-design.md`. Use one browser tab
at a time - concurrent sessions share the CSV and can overwrite each other.

## Manual backtest replay

    .venv/bin/bokeh serve scripts/manual_backtest_app.py --show

Opens `http://localhost:5006/manual_backtest_app`. Enter a **Start** time (HKT, e.g.
`2025-03-03 08:00`), pick a **Timeframe** (5m/15m/1h/1d) and a **Cost / side** (default the
COMEX MGC figure), then **Load / Start**. **Step ▶** reveals the next bar; **Long / Short /
Flat** open, flip or close a single position at the bar you can currently see — no future
bar is ever shown, so a decision can't use information it shouldn't have. **Undo** reverses
the last decision; **Stop session** closes any open position and finalises.

Win rate and supporting stats (trades, net bps, profit factor, avg win/loss, max drawdown,
USD/lot) update live from your closed trades. Each closed round trip is written immediately
to `manual_backtest/trades.csv`; the cursor and open position persist to
`manual_backtest/session.json` so a reload resumes the session.

Design: `docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md`.
Use one browser tab at a time — concurrent sessions share the files and can overwrite
each other.
