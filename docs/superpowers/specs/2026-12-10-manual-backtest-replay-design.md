# Manual Backtest Replay — Design

Date: 2026-12-10
Status: draft for user review
Deliverable: a local, interactive Bokeh app that replays XAUUSD M5 history one bar at a
time so the user can make discretionary trade decisions by eye, stop at any moment, and
read the resulting win rate and related statistics. A simplified TradingView "bar replay"
plus manual order entry.

## 1. Purpose

The research pipeline tests hypotheses that can be written as formulas (`order_backtest`,
the study scripts, the RL agent). Many real setups cannot: a trader reads the shape of a
move, the session it happens in, a level they recognise, and decides. This tool lets the
user replay history bar-by-bar, act on that judgement, and get honest feedback on how
those manual decisions performed — without seeing a single future bar.

In scope:
- Load local bars (`alpharesearch.data.load_bars`), optional timeframe resample.
- Choose a start time; reveal bars one at a time from there.
- Place a single net position (Flat / Long / Short), flipping or closing in one click.
- Stop the session at any time (or run out of data); any open position is closed.
- Persist every closed round trip to a CSV; compute win rate + supporting stats.
- Live readouts: current bar, position status, floating P&L, session statistics.

Out of scope:
- Any automatic strategy logic, stop/target engine, or signal generation — the human is
  the strategy.
- Multiple simultaneous or pyramided positions (single net position only).
- Live/paper trading against a broker; order-book depth; any data source but the local CSV.
- Changes to existing studies, the RL package, or the `data_cache` artifacts.

## 2. Chosen approach

**Standalone Bokeh server app + a pure logic module**, mirroring the level annotator
(`docs/superpowers/specs/2026-12-07-level-annotator-design.md`) exactly: a
Bokeh-server process drives a reactive candlestick chart, all trading rules live in a
Bokeh-free module so they are unit-tested without a browser, and a CSV on disk is the
source of truth for results.

Considered and rejected:
- **Replay mode inside `level_annotator_app.py`** — that file is already ~360 lines of
  event handling for a *level-drawing* tool; a *replay-decisioning* tool has a different
  lifecycle, and coupling them risks a just-shipped feature.
- **Offline self-contained HTML/JS player** (the `sr_spotcheck` HTML approach) — would
  force the P&L/win-rate maths into JavaScript, duplicating the Python conventions the
  studies rely on, and "write the CSV on every click" needs a Python process anyway.

The chart is the annotator's candle rendering (quad bodies + segment wicks, hover, WebGL),
and the trade record and statistics reuse the exact conventions of
`alpharesearch/order_backtest.py` so a manual result reads the same way as an automated one.

## 3. File layout

```
alpharesearch/manual_backtest.py    pure logic: state machine, fills, stats, CSV store — no Bokeh
alpharesearch/charting.py           candle_data() + bar_ticks(): shared OHLC->glyph and axis-label helpers
scripts/manual_backtest_app.py      Bokeh document + controls only
scripts/level_annotator_app.py      edits: import candle_data/UP/DOWN from alpharesearch.charting; same bar-position axis
alpharesearch/config.py             MANUAL_* paths, cost/timeframe constants
tests/test_manual_backtest.py       TDD suite for the pure module
tests/test_manual_backtest_app.py   app smoke tests (import-by-path harness)
manual_backtest/trades.csv          the closed trades (tracked in git)
manual_backtest/session.json        resumable cursor + open position (git-ignored working state)
README.md                           a "Manual backtest replay" usage section
```

`candle_data` (and the `UP`/`DOWN` colours) currently live inside
`level_annotator_app.py`; both apps need them, so they move to `alpharesearch/charting.py`
and both scripts import from there. This is the repo's standing rule — reference shared
code rather than copy it — and it is a pure move with no behaviour change, so the existing
annotator tests still cover it.

Launch: `.venv/bin/bokeh serve scripts/manual_backtest_app.py --show`
→ `http://localhost:5006/manual_backtest_app`.

## 4. Data, timeframe, and choosing where to start

Bars come from `load_bars()` against `XAUUSD_M5_HKT.csv` (naive HKT DatetimeIndex, one row
per 5-minute bar). `load_bars` already rejects `high < low` and non-positive prices, so the
replay starts from data the rest of the pipeline also trusts.

A **Timeframe** dropdown offers `5m` (raw), `15m`, `1h`, `1d`, resampled through the
existing `data.aggregate()` (`label="left", closed="left"`, so a bar's timestamp is its
window start). All cursor/index logic runs on the chosen frame; switching timeframe is done
at session start, not mid-session.

A **Start** text box takes an HKT wall-clock datetime, `YYYY-MM-DD` or
`YYYY-MM-DD HH:MM`. `resolve_start(bars, start)` returns the positional index of the first
bar at or after that time; a value outside the data's range, or unparseable, is reported in
the status line and the session simply does not start (no crash, no empty chart). Pressing
**Load / Start** snapshots that frame, sets the cursor to the start index, and reveals that
first bar.

## 5. The trade model and fills (the no-lookahead invariant)

A session holds an ordered `bars` frame and an integer `cursor` — the index of the newest
**revealed** bar. The chart, the fill prices, and the statistics may all read bars from the
session's chosen **start** up to the `cursor` and **nothing beyond** — bars before the start
are hidden too, so the replay never leaks even the pre-start past. This is the one invariant
the whole tool rests on.

**Reveal.** `step()` advances `cursor` by one (clamped to the last bar). When `cursor`
reaches the final bar the session auto-ends with reason `end_of_data`. Stepping is pure
viewing — it never creates a trade.

**Act.** Every decision fills at the **close of the currently revealed bar**, `close[cursor]`
— a price the user can plainly see on a completed candle, so no decision uses information
from a bar that has not yet printed. Allowed actions, on state `position ∈ {flat, long,
short}`:

| action | flat | long | short |
|---|---|---|---|
| **Long**  | open long | no-op | close short **and** open long (flip) |
| **Short** | open short | close long **and** open short (flip) | no-op |
| **Flat**  | no-op | close long | close short |

A flip is two events at the same fill price: the old position closes (booking a trade) and
a new one opens at `close[cursor]`. A "no-op" changes nothing and records nothing — it does
not touch the trade list or the undo stack.

A trade is a closed round trip: `{entry_ts, entry_px, exit_ts, exit_px, side, bars_held}`
with `entry_px = close[entry_index]`, `exit_px = close[exit_index]`,
`bars_held = exit_index - entry_index` (≥ 0). Opening and closing on the same revealed bar
is legal: it is a 0-bar trade that loses exactly its cost, which is a truthful outcome of a
needless click rather than a bug.

**Undo.** Before each state-changing action the session pushes a snapshot of its position
state (position, open trade, trade count). `undo()` restores the most recent snapshot,
reversing one trade decision. It does not undo bar reveals. An undo with nothing to undo is
a no-op.

**Stop.** `stop(reason="session_end")` closes any open position at `close[cursor]` (reason
`session_end`), marks the session ended, and leaves further actions disabled until a new
**Load / Start**. The end-of-data path is the same close, reason `end_of_data`. This is what
makes "stop at any moment" produce a well-defined, complete set of round trips.

## 6. Statistics

Computed over the **closed** trades of the session, in the same space as
`order_backtest.order_backtest()` (log returns net of cost):

- per trade, mirroring `order_backtest.record`:
  - `ret_gross = side * log(exit_px / entry_px)`
  - `cost     = cost_per_side/entry_px + cost_per_side/exit_px`  (two sides per round trip)
  - `ret_net  = ret_gross - cost`
  - `pnl_price   = side * (exit_px - entry_px)`  (signed move, USD/oz)
  - `pnl_usd_1lot = pnl_price * CONTRACT_OZ - 2 * cost_per_side * CONTRACT_OZ`  (one MGC contract)
- session summary:
  - `n_trades`
  - `win_rate = mean(ret_net > 0)`  ← the headline number the user asked for
  - `net_bps = sum(ret_net) * 1e4`
  - `avg_trade_net_bps`, `avg_win_bps`, `avg_loss_bps` (wins/losses split on `ret_net`)
  - `profit_factor = sum(win ret_net) / abs(sum(loss ret_net))`  (`nan` when there are no
    losing trades — undefined; `0.0` when there are no winners, straight from the numerator)
  - `max_drawdown` of the cumulative-`ret_net` trade equity, via `evaluation.max_drawdown`
  - `total_usd_1lot = sum(pnl_usd_1lot)`

`cost_per_side` is captured per session, so a stored trade is reproducible and comparable.
The default is `config.COST_PER_SIDE` = $0.19/oz per side (COMEX MGC: $1.90 per side per
contract / 10 oz), but it is editable at session start (see §8) so a "pure accuracy" pass
can set it to zero. There is **no** `r_multiple`: a manual trade carries no automatic risk
width, so R is undefined; the tool reports price/USD/return instead.

## 7. Persistence (CSV is the source of truth)

`manual_backtest/trades.csv`, one row per closed trade, columns:

```
session_id, cost_per_side, entry_ts, exit_ts, side, entry_px, exit_px,
bars_held, exit_reason, ret_gross, cost, ret_net, pnl_price, pnl_usd_1lot
```

Writes go through the same atomic pattern as `annotation._write_levels`: serialise to a temp
file in the same directory, then `os.replace`, so an interrupted write cannot truncate the
file. Prices are stored at full float precision. A closed trade is appended at the moment it
closes (flip, flat, stop, or end-of-data) — there is no save button to forget.

`manual_backtest/session.json` is the resumable working state (git-ignored, like the
annotator's `week_queue.json`): `session_id`, timeframe, `start_ts`, `cursor`,
`cost_per_side`, `ended`, and the `open_trade` (side, entry index/price/timestamp). On app
start, if this file exists the app offers to **resume** the last session — it reloads that
session's closed trades from the CSV by `session_id`, restores the cursor and any open
position, and continues. A **Load / Start** always begins a new `session_id` and appends.

Failure handling mirrors `annotation.load_levels`: an absent CSV is "no trades yet"; a
malformed CSV (bad structure, or non-finite `entry_px`/`exit_px`/`ret_net`) raises
`MalformedTradesError` naming the path and offending line and the app **refuses to start**,
because silently overwriting a file of recorded decisions is the one unrecoverable failure
here. Two browser tabs share one CSV/JSON and can overwrite each other: supported
limitation, use one tab.

## 8. UI and interaction

Bokeh `figure`, WebGL backend, sized like the annotator (~1180 × 620). The x axis is a
**bar position**, not a clock (see "Continuous bars" below). Rendered content is always
limited to bars `0 .. cursor`.

Candles reuse `charting.candle_data`. Drawn on top, only for revealed bars:
- a **cursor rule** (`Span`, vertical) marking the bar the user is standing on;
- **entry markers** (`scatter`): up-triangle for a long entry, down-triangle for a short,
  coloured `UP`/`DOWN`; **exit markers**: a cross at each exit price;
- a **trade line** (`segment`) joining each entry to its exit, so the taken trades are
  legible on the price axis;
- an optional **equity curve**: a small second `figure` under the chart plotting cumulative
  `ret_net` against the bar position of each exit. It shares the price chart's `x_range` object
  and prints no x axis of its own, so it stays aligned with the candles through every pan.

Controls, grouped by what they act on:

- **Session bar (top):** `Start` text box, `Timeframe` select, `Cost / side` text box
  (seeded `0.19`), `Load / Start` button. Editing any field is a setup action; it does not
  disturb a running session until `Load / Start` is pressed.
- **Replay bar:** `Step ▶` (reveal next bar). Enabled whenever a session is live.
- **Decision bar:** `Long`, `Short`, `Flat`, `Undo`, `Stop session`. The current position
  is shown as the active button. Disabled before a session starts and after it ends.
- **Indicator bar:** an `Indicator` select, one parameter box per parameter of the chosen
  indicator, `Add`; below it, one row per active instance (colour, name, its own boxes, `×`).
  Overlay-type indicators draw on the price chart, pane-type indicators stack downward. What
  they compute, what they cost and what they may never touch is specified in
  `2026-12-10-chart-indicators-design.md`.

Sidebar `Div` panels, refreshed after every action:
- **Bar:** time, O/H/L/C of the revealed bar, and its close price.
- **Position:** `FLAT`, or `LONG/SHORT @ <px>` with the floating P&L
  (`side * log(close[cursor]/entry_px)`) of the open trade.
- **Stats:** the §6 summary (n trades, win rate, net bps, profit factor, avg win/loss,
  max drawdown, total $/lot).
- **Status:** one-line feedback (`opened LONG @ 2031.40`, `can't start: date before first
  bar`, `session ended — end of data`, …), styled like the annotator's `_note`.

Wheel/box zoom and pan remain available; because a decision reads the **cursor**, not the
pointer, zooming the view can never change a fill price. Panning left to re-inspect is fine,
but the revealed set only ever grows (no un-revealing) to keep replay honest.

**View fitting.** On start and after every `step`, `x_range` is fit explicitly to the last
`MANUAL_LOOKBACK_BARS` drawn bars so the newest (cursor) bar sits near the right edge —
the TradingView-replay feel — while earlier trades stay reachable by panning left. The
annotator's lesson applies verbatim: assigning to a `DataRange1d` disables its auto-ranging
for good, so the range is computed and set by hand (`_fit_view` pattern), never left to
auto-range, and a NaN is never assigned.

**Warm-up history.** A session that opens on the single bar at its start time asks for a
decision with no context, so the chart also draws the `MANUAL_WARMUP_BARS` bars that precede
the start (`ReplaySession.plotted` = `bars[warm_i : cursor+1]`, where `warm_i =
max(0, start_i - MANUAL_WARMUP_BARS)`). This is display only and breaks no rule: those bars
are in the past, `visible` still begins at `start_i`, and every fill remains
`close[cursor]`, so no warm-up bar can be traded or priced into a return. `warm_i` is
derived from `start_i`, which `session.json` already stores, so resuming needs no new field
and an older cursor file still restores. The fitted window stays `MANUAL_LOOKBACK_BARS`, so
the chart opens framed on the run-up to the start and the rest of the warm-up is one pan
away; the number of bars in view is the same immediately before and after the start, which
is why the first `Step` does not jump.

**Continuous bars (bar-position x axis).** The market stands still at night and on the
weekend, and on a datetime axis that stillness is paid for in pixels: across this data 32 %
of the wall-clock span between the first and last bar holds no bar at all (132,671 M5 bars
in 196,115 five-minute slots). A weekend is a 50-hour hole; the daily break is a 1-hour one.
Both apps therefore plot bars one unit apart at their absolute position — `warm_i .. cursor`
in the replay, `0 .. len(week)-1` in the annotator — so Friday's last bar and Monday's first
bar sit side by side and the daily break costs the same single unit as any other bar. Real
timestamps are not lost: they stay in the hover text, in `trades.csv`/`drawn_levels.csv`, and
in the axis labels.

The cost is worth stating plainly: **equal distance along the axis now means equal bar count,
not equal time.** A 1h chart and a 5m chart zoomed to the same number of bars put the same
amount of trading under the cursor while covering very many more hours, and a period that
never traded is compressed rather than blank. Anything that measures *duration on screen* — a
session band, a time ruler, a "how long did that range last" glance — has to count bars and
map back through the index instead of subtracting positions.

Labels come from `charting.bar_ticks(index, start=..., min_gap=...)`, a pure, Bokeh-free
function over the visible slice of the `DatetimeIndex` that adapts to what that slice spans:
three or more sessions wide names the days (`Fri 28/02`), a day or two names the hours
(`08:00`, carrying the date at each day's open), and a zoom into one hour falls back to a
fixed stride. `min_gap` is the same window expressed in bars — the app computes it with
`min_label_gap(n_bars, fig.width)` from `LABEL_PX = 96`, the width of the longest label the
function prints — and it does four jobs: drop a session too short to name (the two-bar
Saturday stub that otherwise prints on top of Monday's open), space the survivors at least
`min_gap` apart, trim a label that would hang off either edge, and guarantee that at least
one label survives however wide the window is. Ticks reach Bokeh as a `FixedTicker` plus
`Axis.major_label_overrides`, a plain `{position: text}` dict — Bokeh 3.10 has no
`major_label_formatter`, so no CustomJS is involved. `_label_axis` runs on start, after every
`step`, and on `x_range.on_change("start"/"end")`, so a manual zoom or pan relabels; those
callbacks only *read* the range and write tick lists, so they cannot fight the hand-assigned
ranges above. Wicks move with the axis: `candle_data` supplies a `center` and both apps draw
`segment(x0="center", x1="center")`, because the old `left`-to-`right` segment was a diagonal
that only looked acceptable when the bars were wide.

## 9. Failure handling summary

- Start time unparseable or outside the data → status message, session not started.
- No timeframe bars after the start (e.g. a start on a weekend gap end) → resolve to the
  next valid bar; if none exists, status message, no session.
- Decision or step before a session exists, or after it ended → ignored (buttons disabled).
- `trades.csv` absent → empty; malformed → refuse to start, name path and line.
- `session.json` unreadable → treat as "no session to resume" and start fresh; never let a
  corrupt cursor file block a new session.
- End of data reached → auto-close open trade (`end_of_data`), disable controls, note it.
- Two tabs → last write wins; documented single-tab limitation.

## 10. Testing

`tests/test_manual_backtest.py` (pure module, no Bokeh), driven by small synthetic frames
built from `conftest.synth_week_bars` (values pinned so fills are exact):
- `resolve_start` snaps to the first bar at/after a date, honours `HH:MM`, and raises on
  out-of-range / unparseable input.
- fills use the **current revealed** close: go Long then Flat one step later exits at that
  later bar's close, never a future value.
- **no-lookahead**: a future bar spiked to an absurd price is invisible — `step` cannot pass
  `len(bars)-1`, and a trade's exit equals a revealed close.
- position state machine: flat→long opens; long→flat closes; long→short flips (exactly one
  closed trade booked and a new short open at the same price); no-op states change nothing.
- same-bar open+close is a 0-bar trade losing exactly its round-turn cost.
- `undo` reverses the last decision and restores the prior position; repeated undo unwinds;
  undo with no history is a no-op.
- warm-up: `plotted` is the `MANUAL_WARMUP_BARS` before the start plus every revealed bar,
  while `visible` stays exactly the revealed range; `warm_i` clamps to 0 when the start is
  early in the data; a decision still fills at `close[start_i]`, never inside the warm-up;
  spiking a bar after the cursor leaves `plotted` unchanged, and the paired test spiking a
  warm-up bar changes it, so the future test cannot pass on an empty slice; a resumed
  session draws the same warm-up; the count is bars, not wall clock, so a coarser timeframe
  simply reaches further back.
- `stop` / end-of-data close the open position at the current close with the right
  `exit_reason`.
- `summarize` matches hand-computed `win_rate`, `net_bps`, `avg_win_bps`, `avg_loss_bps`,
  `profit_factor` (incl. the no-losses and no-wins edges) and `max_drawdown`; `ret_net =
  ret_gross - cost` with cost = two sides.
- CSV append→load round trip preserves precision, scopes rows by `session_id`, and leaves no
  temp files; absent loads empty; malformed raises with path + line.
- session.json save→load round trip restores cursor, open trade, cost, and ended flag.

`tests/test_charting.py` (pure, no Bokeh) pins the shared geometry: `candle_data` in both
layouts — clock times when `pos` is `None`, one unit apart when it is given — with the
`center` column the wicks hang from, and `bar_ticks`/`min_label_gap` over hand-built indices:
day names when three or more sessions are visible, hour names for a day or two, a stride when
zoomed into one hour, a stub session yielding its label to the session behind it, a label that
would hang off the edge being dropped, spacing never below `min_gap`, never zero labels, and
`LABEL_PX` correctly converted from pixels to bars.

`tests/test_manual_backtest_app.py` (Bokeh, mirroring `test_level_annotator_app.py`'s
import-by-path harness):
- `build_app` produces the candle renderers, the cursor rule, the entry/exit marker sources,
  and the three button groups.
- buttons carry the right enabled flags before start, while live, and after stop.
- `init(doc, bars=...)` with a start time sets the cursor and reveals exactly one bar, while
  the candle source holds that bar plus the warm-up in front of it, and the fitted `x_range`
  spans `MANUAL_LOOKBACK_BARS` rather than the whole drawn range.
- importing the module does not read the 6 MB CSV (the `curdoc().session_context is None`
  guard), so the test suite stays fast.
- the bar-position axis: candles drawn at `warm_i .. cursor` exactly one unit apart, the
  cursor rule on `cursor + 0.5`, the fitted `x_range` measured in bars, every tick a position
  that is actually drawn and labelled with that bar's own timestamp, a `step` and a zoom both
  relabelling, markers and trade lines placed by position (a hand-edited CSV timestamp cannot
  raise), and labels spaced at least `min_label_gap` apart with the text left horizontal.
- the annotator's `TestBarIndexAxis` adds that the week is drawn across `[0, n]`, that its
  labels name real bars, and — the pin against the one place the new axis could quietly lose
  information — that `drawn_levels.csv` still stores real `week_start`/`week_end` timestamps.

Manual sign-off (not automated): drag-free clicking feel, WebGL legibility over a full
session, and the equity curve are checked by hand in the browser. The axis is checked there
too, with screenshots at 1h over a weekend and at 5m across the daily break, because "the
bars are contiguous" is a claim about pixels that no unit test can make on its own.

## 11. Config additions

```
MANUAL_DIR                = str(ROOT / "manual_backtest")
MANUAL_TRADES_PATH        = str(ROOT / "manual_backtest" / "trades.csv")   # tracked
MANUAL_SESSION_PATH       = str(ROOT / "manual_backtest" / "session.json") # git-ignored
MANUAL_COST_DEFAULT       = COST_PER_SIDE          # $0.19 / oz / side (MGC)
MANUAL_LOOKBACK_BARS      = 160                    # bars the fitted view holds (display only)
MANUAL_WARMUP_BARS        = 300                    # bars of history drawn before the start
MANUAL_INDICATORS_PATH    = str(ROOT / "manual_backtest" / "indicators.json") # git-ignored
MANUAL_TIMEFRAMES         = {"5m": None, "15m": "15min", "1h": "1h", "1d": "1D"}
```

`.gitignore` gains `manual_backtest/session.json` and `manual_backtest/indicators.json`.
`manual_backtest/trades.csv` is tracked
(started with a header row only), matching how `annotations/drawn_levels.csv` is handled.

## 12. Future (explicitly not now)

Auto-play at a fixed speed; marking discretionary levels on the replay chart; importing an
`order_backtest` run as a reference overlay; and multi-symbol / arbitrary-CSV loading. Each
is a clean extension once the core replay loop, trade model, and CSV store are proven.
