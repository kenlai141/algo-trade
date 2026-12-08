# Zone-based Support / Resistance — Design

**Status:** approved definition, awaiting spec review → then implementation plan.
**Date:** 2026-12-01
**Scope:** defines the project's canonical notion of support/resistance and the single
experiment that decides whether it is an edge. It **replaces** the prior S/R conception
(`level_distances` running-extreme channel and `level_clusters`) as *the* definition; those
primitives stay in the module but are reclassified as breakout/context features, not S/R.

---

## 1. The definition (canonical)

> A support/resistance level is a **price zone** created where the market **parked (a
> consolidation base) or turned (a sharp swing point)**, and it is tradable **only while it is
> simultaneously *fresh* (price has not returned into it since it formed) and *intact* (no candle
> has closed beyond it since it formed)**. When price breaks a zone, that zone is retired and the
> **newest** valid zone governing that price takes over.

That is the whole thesis. Everything below makes it computable and falsifiable.

Deliberately **excluded** (the user rejected them as part of the definition): momentum/"force" of
the departure, touch-count/strength accumulation, round numbers, volume/order-flow, and age decay.
Strength is *exactly and only* `fresh ∧ intact ∧ most-recent`.

## 2. Relationship to the existing code (what "replace" means)

- `market_structure.level_distances` — the 5-day running extreme of confirmed pivots — is kept
  (features/report §3 use its distance columns) but is **no longer presented as the S/R
  definition**. Notebook 02 §D and the report already prove its reversal edge is a
  local-extreme conditioning artifact.
- `market_structure.level_clusters` — congested price bands — is the same idea as the
  "consolidation base" origin **minus** the fresh/intact filter, and is known degenerate. The new
  definition's entire value proposition is the filter layered on top of congestion, so §5 tests
  the filter, not congestion itself.
- `config.BREAKOUT_TRIGGER = "prev_high"` and `prior_day_range` remain valid *breakout* studies;
  they are not claimed as S/R reaction edges.

## 3. Operational construction

Inputs: `bars` (M5, `datetime` index, `trading_day`), `atr = MS.atr(df, 14)`, `sw = MS.swings(df, k)`.

### 3.1 Origins (two kinds, unified as "a base")
- **Consolidation base:** a maximal run of bars `[a..b]` (length ≥ `base_min_bars`) whose
  `max(high[a..b]) − min(low[a..b]) ≤ base_width · ATR[b]`. Box `= [lo, hi]`.
- **Sharp pivot base:** a single confirmed swing bar (`sw.swing_high_mark==1` or
  `swing_low_mark==1`, i.e. `level_clusters`-style pivot from `_pivot_masks`) — the degenerate
  1-bar base. Box `= [tip − tol, tip]` (high) or `[tip, tip + tol]` (low).

Both are tested as **separate families** (`kind ∈ {base, pivot}`) so the experiment can report
which origin, if either, survives — per the earlier "compare both" answer.

### 3.2 Arming (causal, no lookahead)
A box is not a live zone until price **departs** it. The zone becomes *live at bar `d > b`*, the
first bar that **closes** outside `[lo, hi]` by ≥ `dep · ATR[d]`:
- depart **down** (`close < lo − dep·ATR`) ⇒ the box is a **supply / resistance** zone;
- depart **up** (`close > hi + dep·ATR`) ⇒ **demand / support** zone.

For a pivot base, "departure" is the move away from the tip; the zone arms at `pivot_index + k`
(the confirmation lag), matching `swings`' leak-free convention. A zone only exists for events at
bars strictly after `d`.

### 3.3 State per bar (for a zone)
- **fresh:** no bar in `(d, t]` has yet re-entered the box. The **first** re-entry is the event.
  - supply re-entry: `high[t] ≥ lo − tol` ; demand re-entry: `low[t] ≤ hi + tol`.
- **intact:** no bar in `(d, t]` has **closed** beyond the far edge — supply: `close ≤ hi`
  throughout (a `close > hi` **breaks** it); demand: `close ≥ lo` throughout (`close < lo` breaks).
  A wick crossing the far edge does **not** count as a break.
- A zone whose break happens before the first re-entry is **broken**, not fresh∧intact.

### 3.4 Supersession (newest wins)
At any bar several boxes may contain price. A bar's return is attributed to the **most-recently
armed, still-intact** zone covering that price. If a later departure/break invalidates an earlier
zone, the earlier one is dropped from the FRESH group (it appears only in the BROKEN group). This
encodes "when the sharp pivot breaks the pocket, we care about the new zone."

## 4. Event & metric

One row per zone-touch `(zone, t_touch)`:
- `side` = −1 for supply (expect fall), +1 for demand (expect rise).
- `fwd{h} = MS._fwd(close, h)` at `t_touch`; `follow{h} = fwd{h} · side` (negative ⇒ the zone held).
- **Tradability:** drop the event if `t_touch + h` crosses that day's
  `config.FLAT_BUFFER_BARS` boundary (same-day-flat mandate), identical to
  `sr_spotcheck.score_named`.
- Reported in **bps** against round-turn cost `config.COST_ROUNDTURN / mean(close)` ≈ 1.0 bps.
- Horizons: `h ∈ (3, 12)` = 15m (config.PRIMARY_HORIZON) and 60m (follow-through).

## 5. The control that decides it (the experiment)

The claim is *not* "price reacts at a congested band" (that is `level_clusters`, proven null). The
claim is "a **fresh ∧ intact ∧ newest** return reacts more than a used or broken one." So every
group is the **same conditioning event** — "price returned to a prior base/pivot" — and only the
filter differs:

| Group            | Definition                                                         | If the user is right |
|------------------|--------------------------------------------------------------------|----------------------|
| **FRESH∧INTACT** | first re-entry of a never-closed-through zone, newest governing it | strongest rejection  |
| **MITIGATED**    | a **2nd+** re-entry of the *same* zone (orders spent)              | weaker               |
| **BROKEN**       | a re-entry of a zone that had already closed through earlier       | ~none                |

Primary statistic: **within-zone, paired by `zone_id`** — touch #1 vs touch #2+ of the *same*
box. This is a cleaner match than any cross-day transplant: identical price, identical box, only
freshness differs. Secondary: the level-free "first new-day extreme" baseline (carried over from
`sr_spotcheck.extreme_baseline`) so a fresh-win is not just new-extreme momentum in disguise.

Significance & discipline:
- Report mean diff (bps), paired **t**, and n per group, per `kind` (base/pivot) and per horizon.
- **Multiple-comparison floor:** with 2 kinds × 2 horizons × 2 contrasts there are ~8 tests; the
  largest |t| expected under a true null is ≈ 2.3, so a lone `t≈2` is **not** evidence. State this.
- **Pre-registered verdict:** FRESH∧INTACT is called an edge only if it clears BOTH MITIGATED and
  BROKEN with paired `t > 2.5` AND pooled `follow3 > round-turn cost`. Anything else is recorded as
  a null, exactly like the named/pivot levels.

## 6. Code placement & interfaces (single implementation, notebook renders it)

- **`alpharesearch/market_structure.py`** — add the causal primitive
  `swing_zones(df, k=3, base_min_bars=3, base_width=0.5, dep=0.5, tol=0.25) -> pd.DataFrame`
  returning a per-zone table: `zone_id, kind, side, lo, hi, arm_pos, origin_pos`. Pure construction,
  no forward returns (leak-free), so a model could later consume it.
- **`scripts/sr_spotcheck.py`** — add `zone_events(...)`, `zone_control(...)` and a
  `--level-set zones` branch that builds the 3-group paired table, reusing the existing
  cost/`FLAT_BUFFER`/`extreme_baseline` code. `sr_spotcheck` remains the **single** owner of the
  placebo scoring (per the architecture note); the notebook renders its returned DataFrames.
- **`notebooks/02_market_structure_verification.ipynb` §D** — render the zone table next to the
  named/pivot tables (load-by-path, no reimplementation).
- **Tests** — `tests/test_market_structure.py`: causality (a zone never arms before its departure
  bar), break-on-close-not-wick, within-zone freshness ordering, supersession picks newest.

## 7. Parameters (defaults, all overridable)

| Knob            | Default                    | Meaning                                    |
|-----------------|----------------------------|--------------------------------------------|
| `k`             | 3                          | pivot confirmation lag (repo standard)     |
| `base_min_bars` | 3                          | min bars parked to call it a consolidation |
| `base_width`    | 0.5 · ATR                  | max range of the pocket                    |
| `dep`           | 0.5 · ATR                  | close beyond the box to arm the zone       |
| `tol`           | 0.25 · ATR                 | half-band / re-entry tolerance             |
| horizons        | (3, 12)                    | 15m / 60m                                  |
| break measure   | **close** beyond far edge  | wick-in allowed                            |
| touch measure   | **wick** reaches near edge | first entry counts                         |

## 8. Out of scope (YAGNI)

No momentum/force filter, no round numbers, no VWAP/volume, no touch-count strength, no age decay,
no multi-timeframe confluence, no live execution/paper trading. If the fresh/intact/newest filter
fails §5's bar, that is the result; we do not stack extra filters to rescue it.

## 9. Open questions for your review

1. Build the primitive in `market_structure.py`, or keep it entirely inside `sr_spotcheck.py` for
   now (faster to test, less "official" until it survives)?
2. Should a broken zone still be drawn in the HTML viewer (as the BROKEN control), or only the
   fresh/intact ones?
3. Confirm the pre-registered edge bar (`t > 2.5` on both contrasts **and** cost-clearing) is the
   standard you want, or looser/stricter.
