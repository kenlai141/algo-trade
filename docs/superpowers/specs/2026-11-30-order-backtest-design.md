# Path-Aware Order Backtester — Design Spec

**Date:** 2026-11-30
**Status:** Approved (design), pending implementation plan
**Scope:** Add a path-aware, order-based intraday backtester to the `alpharesearch`
package so level-triggered hypotheses — specifically **H11, the prior-day-high
breakout** — can be scored as a tradeable P&L net of cost, not only as an event study.

---

## 1. Problem and motivation

The existing engine, [`evaluation.backtest()`](../../alpharesearch/evaluation.py), is
fully vectorized on **close-to-close log returns**: `position[t]` (decided from data
`<= t`) is held at `t+entry_shift`, cost is charged on `|Δposition|`. It never reads
`high`/`low`, so it structurally **cannot** express:

- a stop/limit **entry at a price level** (H11 buys *through* yesterday's high),
- a **stop-loss** or an **R-multiple target**,
- **which of {stop, target} a bar hit first** (intra-bar path),
- an **R-multiple** per trade (net move ÷ initial risk).

H11 was scored `supported — high leg only` in the plan's event study
[`market_structure.prior_day_range()`](../../alpharesearch/market_structure.py), but that
is a forward-return event table, not a cost-aware trade. This spec adds the library
capability to turn it into a real backtest.

## 2. Locked decisions (from brainstorming)

1. **Intrabar fills — worst-case for us.** When one bar's range spans both stop and
   target, the **stop is assumed filled first**. Gap-through-stop fills at the bar **open**,
   not the stop price. Guarantees results are a *lower bound* on viability.
2. **Order scope — minimal H11 set, cleanly interfaced.** Stop-entry at a trigger level,
   fixed/ATR stop-loss, fixed/ATR/R target, `max_hold_bars` time exit, same-day-flat rule.
   `allow_short` supported. No trailing stops, no partial fills, no OCO beyond one position
   (extension points, not built).
3. **Deliverable — library + tests only.** New engine + pytest coverage. **Notebook wiring
   of H11 is a separate follow-up task** (the notebook is generated from
   `scripts/nb_build_part*.py`, not hand-edited).

## 3. Architecture

New module **`alpharesearch/order_backtest.py`**, added to `__init__.__all__`. Chosen over
extending `evaluation.py` (already ~779 lines, close-only contract load-bearing for ~23
report sections) and over a mutable `OrderEngine` class (heavier than the minimal scope and
out of step with the package's pure-function, DataFrame-in/out style).

The module imports reporting helpers (`sharpe`, `max_drawdown`, `turnover_per_day`,
`_align`) from `evaluation.py` and `atr` from `market_structure.py`. It does **not** modify
`backtest()`; the two execution models stay explicitly separate.

### 3.1 Public interface

```python
def order_backtest(bars, entries, *, stop_atr=None, stop_price=None,
                   target_atr=None, target_price=None, rr_target=None,
                   max_hold_bars=None, cost_per_side=config.COST_PER_SIDE,
                   flat_buffer=config.FLAT_BUFFER_BARS,
                   allow_short=False) -> dict
```

**Inputs** obey the raw HKT `DatetimeIndex` contract (length == 132,671):

- `bars` — prepared OHLC frame with `open/high/low/close`, `trading_day`, `bar_from_end`
  (present after `data.prepare()`). Per-bar ATR computed internally via
  `market_structure.atr(bars)` unless the caller passes one.
- `entries` — caller-built frame, index-aligned to `bars`, columns:
  - `signal` ∈ `{+1, -1, 0}` — `+1` = resting **buy-stop** at `level` this bar;
    `-1` requires `allow_short`.
  - `level` — the trigger **price** (e.g. prior-day-high), an order price not a close.

**Returns** a dict mirroring `backtest()`'s shape so existing `metrics()`/report plumbing is
reusable:

```
{"trades": DataFrame,   # one row per round trip
 "path":   DataFrame,   # per-bar: pos, ret, pnl_gross, cost, pnl_net, equity_net, is_trade
 "stats":  dict}        # sharpe / max_dd / turnover, via evaluation helpers
```

**`trades` table** (headline output): `entry_ts, exit_ts, side, entry_px, exit_px,`
`bars_held, exit_reason ∈ {stop, target, time, flat_close, eod}, ret_gross, cost,`
`ret_net, r_multiple`. `r_multiple` is the metric the current engine cannot produce and the
reason for this upgrade.

### 3.2 Why `entries` is a frame, not a level constant

H11's trigger is a per-bar *price* that changes daily (`prev_high`). Making the entry a
`(signal, level)` pair keeps the engine generic enough to express a fixed-level breakout
without a rewrite, while staying a pure DataFrame-in (no Order objects) — matching the
"minimal but cleanly interfaced" decision.

## 4. Fill algorithm (worst-case)

Single sequential pass, at most one open position (H11 is one event/day; a second concurrent
position is an extension point). Per bar `t`, in this exact order:

### 4.1 Manage an open position — exits first
For an open long entered at `e`, stop `s`, target `g` (`s < e < g`):

- **Both stop & target in-bar** (`low[t] <= s` and `high[t] >= g`): assume **stop fills
  first** → exit at `s`, reason `stop`. Core worst-case rule; the target-touch is unverifiable
  and ignored.
- **Only stop** (`low[t] <= s`): exit at `min(s, open[t])` — a gap below the stop fills at the
  open, worse than `s` (second worst-case rule).
- **Only target** (`high[t] >= g`): fill **at `g`** (a limit up-fill; a favorable gap-through
  is realistic and does not flatter the stop-loss ambiguity, so left honest).
- **Neither**: fall through to time/flat exits.

### 4.2 Time / session-flat exit (if still open)
- `bar_from_end[t] < flat_buffer` → exit at `close[t]`, reason `flat_close` (consistent with
  `signals.apply_intraday_flat`).
- `max_hold_bars` reached → exit at `close[t]`, reason `time`.
- Last bar of trading day (`bar_from_end[t] == 0`) still open → exit at `close[t]`, reason
  `eod` (no position ever crosses a day boundary).

### 4.3 Enter a new position (only if flat)
For `signal[t] == +1` with resting buy-stop at `level`:
- Filled only if `high[t] >= level`.
- **Entry price `= max(level, open[t])`** — a gap up through the stop fills at the open, worse
  than `level`.
- Never touches `level` (`high[t] < level`) → no fill; the resting order is cancelled at day
  end (H11 levels are per-day).
- **Same-bar stop check:** if the entry bar's `low[t] <= s` (stop derived from the fill price),
  the trade opens and immediately closes at `s` in the same bar, booking the loss — no free
  first-bar upside.

### 4.4 Risk / target geometry
For a long filled at `f` with entry-bar ATR `a`:
- `s = f - stop_atr*a` (or explicit `stop_price`); risk `R = f - s`.
- `g = f + target_atr*a`, or with `rr_target`: `g = f + rr_target*R`.
- **Exactly one target spec required**; conflicting or absent → `ValueError` at call time
  (fail-loudly contract, no silent default).

### 4.5 Cost & units
Each side in USD divided by its fill price, in log-return units (matches `backtest()` and
`signals.cost_in_returns`):

```
ret_net = side*log(exit_px/entry_px) - cost_per_side/entry_px - cost_per_side/exit_px
```

### 4.6 Path frame vs trades table
`path["pos"]` is `+1/-1/0` per held bar; `path["pnl_net"]` uses the **bar-by-bar
close-to-close mark** (so it reconciles with `trades` when summed). The `trades` table carries
the **actual fill-price** P&L. They differ by intra-bar slippage at entry/exit; documented:
the **fill engine is authoritative for trade stats**, the **path is for the equity curve and
turnover**.

## 5. Leak guards and config

### 5.1 Engine-side (defensive)
- Exits use only bars `<= t`; a future-bar favorable move must never pull an exit earlier or
  later (tested).
- Reuse `evaluation._align` to validate `signal`/`level`/OHLC against the `bars` index — a
  misaligned `entries` frame raises rather than silently becoming a flat book.
- **ATR frozen at the entry bar** for stop/target; never recomputed on later bars (risk width
  must reflect information available at entry).

### 5.2 H11 entry builder — new `prior_day_breakout_entries(bars)` in `market_structure.py`
- Reuses `prior_day_levels()`, already shifted one day so a bar never sees its own forming
  day's high (the load-bearing causality property — depended on, not re-derived).
- Emits `signal=+1` at the **first bar per trading day** whose `high >= prev_high` (matches
  H11's `brk_up`), `level = prev_high`; one event/day, order cancelled at day end.
- Guard test asserts `level[t]` equals the **prior** day's high, never the current day's
  running max (the classic breakout-lookahead off-by-one).

### 5.3 Config additions (`config.py`, no magic numbers inline — §0 rule)
```python
# ---- order-based (path-aware) backtest defaults ----
ORDER_STOP_ATR      = 1.0   # default stop distance (ATR units)
ORDER_TARGET_ATR    = 2.0   # default target distance (ATR units, ~2R)
ORDER_MAX_HOLD_BARS = 24    # 2h ceiling; still subject to flat-at-close
BREAKOUT_TRIGGER    = "prev_high"   # documents the H11 level source
```
Defaults live in config (not the signature) so the report can sweep stop/target geometry as a
named, logged set of trials that increments `config.TRIALS` honestly for the Deflated Sharpe.
`order_backtest()` defaults to these but accepts overrides.

### 5.4 Validation reuse
No new fold logic. The H11 out-of-sample test (a later notebook task) will call the existing
`purged_walk_forward()` and calibrate any data-chosen geometry on train only. This task
exposes `order_backtest`; it does **not** implement WF orchestration.

## 6. Test plan — `tests/test_order_backtest.py`

Uses session fixtures (`small`, `bars`) plus hand-built synthetic OHLC frames (edge cases
must be *constructed*, not hunted in real data). Four groups:

**A. Fill-resolution correctness (determinism guards)**
1. `test_stop_and_target_in_same_bar_takes_stop` — assert `exit_px==stop`, reason `stop`,
   `ret_net<0`. THE worst-case test.
2. `test_gap_through_stop_fills_at_open_not_stop` — fill at `open`, larger loss than stop.
3. `test_entry_bar_same_bar_stop` — opens and closes in one bar at the stop.
4. `test_buy_stop_gap_up_fills_at_open` — entry `= open` when open is above `level`.
5. `test_no_touch_no_fill` — `high < level` → `n_trades==0`.
6. `test_target_gap_honored_at_target` — documents the one intentionally-favorable case.

**B. Causality / leak guards**
7. `test_no_hindsight_exit` — stop-hit at `t`, huge favorable move at `t+1`; exit still at `t`.
8. `test_prior_day_breakout_entries_uses_prior_day_high` — `level[t]==` prior day high, `!=`
   current running max.
9. `test_atr_frozen_at_entry` — later bars with larger ATR don't widen the risk.

**C. Contract & reconciliation**
10. `test_rejects_misaligned_entries` — shifted index → `ValueError`, not a flat backtest.
11. `test_requires_exactly_one_target_spec` — zero or two target specs → `ValueError`.
12. `test_trades_reconcile_with_path` — `sum(path.pnl_net) ≈ sum(trades.ret_net)` within
    documented intra-bar-slippage tolerance.
13. `test_flat_at_close_no_position_crosses_day` — day-end open position closed at last bar.
14. `test_short_only_when_allowed` — `signal=-1`, `allow_short=False` → no short.

**D. Economic sanity (anti-noise control)**
15. `test_random_entries_lose_about_cost` — random entries, `stop=target` geometry; mean
    `ret_net ≈ -round_turn_cost`. The order-engine analogue of `test_ic_rejects_pure_noise`.

**Integration smoke**
16. `test_real_data_smoke` — `prior_day_breakout_entries(bars)` + `order_backtest` over the
    full sample returns a non-empty trades table with an `r_multiple` column. **No assertion on
    the sign of the result** — that's the notebook's job, not a unit test's.

**Coverage & pass bar**
- Every `exit_reason` branch hit by at least one test.
- `.venv/bin/python -m pytest tests/test_order_backtest.py -q` green, and the **full suite**
  stays green (only additions; no behavior change to `evaluation`/`market_structure`).

## 7. Out of scope
- Notebook section wiring for H11 (separate task; notebook is generated from
  `scripts/nb_build_part*.py`).
- Trailing stops, partial fills, multiple concurrent positions, limit-price entries.
- Walk-forward orchestration and the actual go/no-go verdict.

## 8. Files touched
- **Create:** `alpharesearch/order_backtest.py`, `tests/test_order_backtest.py`
- **Edit:** `alpharesearch/config.py` (§5.3 constants), `alpharesearch/market_structure.py`
  (`prior_day_breakout_entries`), `alpharesearch/__init__.py` (`order_backtest` in `__all__`)
