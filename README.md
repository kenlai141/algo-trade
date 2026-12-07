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
