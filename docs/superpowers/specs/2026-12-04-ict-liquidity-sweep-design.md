# ICT Liquidity-Sweep Reversal — Design Spec

**Date:** 2026-12-04 · **Instrument:** XAUUSD M5 (naive HKT) · **Branch:** feat/rl-risk-shaping
**Study script:** `scripts/ict_liquidity_sweep_study.py` · **Tests:** `tests/test_ict_liquidity_sweep_study.py`

## 0. Framing and prior art

Hypothesis: when price **pierces an obvious liquidity pool** (equal highs / equal lows built
from swing pivots) and then **reclaims back inside it within two bars** (a stop-hunt / false
break), it **reverses** — fading that sweep has positive expected value net of cost.

This is deliberately *not* a re-run of completed work. The Asia-fade and prior-day studies
triggered on a bar that **closed** beyond a level (a true break) and found Gold **continued**
(drift), not reversed. The novelty here is the **false-break geometry**: the level is *swept*
(pierced via wick or a single close) but **not held** — price returns inside it — and the claim
is mean-reversion off that rejection. So the direction under test is the **opposite** of the
continuation study while the risk engine is the **same**.

Verification uses the repo's standing **two-stage, control-gated** design
(`important_decision_experience`: two-stage hypothesis verification). Stage 1 confirms the
mechanism against a simple base-rate control; Stage 2 constructs the trade and sweeps a bounded
grid where every scored cell increments `config.TRIALS`. A clean null is an acceptable,
publishable outcome.

## 1. Definitions (fixed, not searched)

> **Universal risk condition.** The risk unit `1R = 3 × ATR(300)` frozen at the entry bar — together
> with the cost model (`config.COST_PER_SIDE`, log-space bps), **stop-checked-before-target** worst-case
> resolution, and **forced flat at the trading-day end** — is not a study-local knob. It is the
> repo-wide standard for **every** hypothesis study (established by the continuation study and binding
> on all future ones), so EV, R-multiples and hit rates stay directly comparable across hypotheses.
> A new study may only change the *trigger* and the *reward multiple k*, never the risk unit.
>
> **Warm-up invariant (Asia must have data).** `ATR(300)` and `ATR(14)` are computed on the **continuous
> cross-day** M5 series, never reset per `trading_day`. A trading day is only 276 M5 bars < 300, so a
> per-day `ATR(300)` would be identically NaN and no Asia entry could ever carry a risk unit; computed
> globally it warms once at bar 300 (≈ 2025-01-03 07:55), so Asia entries are populated from the 2nd
> trading day and only the first day's ~60 Asia bars are warm-up NaN.

| Knob                          | Value                                                                                                                                                                            | Source / rationale                                                                                                                    |
|-------------------------------|----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------|
| Swing pivot                   | `market_structure.swings(bars, k=3)` → confirmed pivot stream                                                                                                                    | Reuses the leak-tested detector; `last_swing_high/last_swing_low` are knowable at `pivot_index + k`, never before.                    |
| Liquidity pool                | ≥ 2 confirmed same-side pivots whose prices lie within `τ = 0.25 · ATR(14)` of each other, formed within the trailing **one trading day** (≤ 276 bars) of the sweep bar          | ICT "equal highs/lows" = clustered stops. ATR-scaled tolerance is regime-aware.                                                       |
| Pool level                    | swept-high pool = the **max** pivot in the cluster (resistance); swept-low pool = the **min** pivot (support)                                                                    | The obvious resting-stop line beyond which liquidity sits.                                                                            |
| Causal gate                   | all constituent pivots of the pool must be **confirmed by the sweep bar** (`pivot_index + k ≤ sweep_bar`)                                                                        | No future information in level construction.                                                                                          |
| Sweep (bar `t`)               | a same-side pool is **taken**: high pool → `high[t] > pool_high`; low pool → `low[t] < pool_low` (strict)                                                                        | The raid that trips stops beyond the level.                                                                                           |
| Reclaim / confirm (bar `t+1`) | high pool → `close[t+1] < pool_high`; low pool → `close[t+1] > pool_low` (close back **inside**)                                                                                 | The false-break signature; `t+1` doubles as the reversal-bar confirmation.                                                            |
| Entry                         | **`open[t+2]`**, fading the sweep (high pool → short `side=-1`; low pool → long `side=+1`)                                                                                       | Signal completes at `close[t+1]`; fill next bar's open. Matches `open[t+1]` convention shifted by the 2-bar confirm.                  |
| One event per pool            | first qualifying sweep-reclaim per side per pool per trading day                                                                                                                 | Avoids same-level pile-on; mirrors prior studies' "one per side per day".                                                             |
| Risk unit **1R**              | `3 × ATR(300)` (Wilder, `M.atr(bars, 300)`), frozen at the **entry bar**                                                                                                         | **Universal condition across all hypothesis studies** (set by the continuation study) — not tunable per study; keeps EV/R comparable. |
| Stop                          | `entry ∓ 1R` (short → `entry + 1R`, long → `entry − 1R`)                                                                                                                         | Frozen bracket, not the sweep bar's extreme.                                                                                          |
| Target                        | `entry ± k·1R`, `k ∈ {2, 3}`                                                                                                                                                     | 1:2–1:3 reward.                                                                                                                       |
| Exit priority                 | **stop checked before target** on every bar (worst case)                                                                                                                         | Universal condition (see note above); mirrors `walk_continuation_trades` — a bar spanning both books the loss.                        |
| Holding                       | intraday only: resolve the bracket within the trading day, else **forced flat at the last bar of the day**; no entry if the fill bar is inside `FLAT_BUFFER_BARS = 6` of day end | User's "intraday-only, flat at day end".                                                                                              |
| Cost                          | `config.COST_PER_SIDE` per side; net EV in bps (log-return space), re-checked at `config.COST_STRESS_MULT = 2×`                                                                  | Repo MGC cost model — **universal across studies**, unchanged.                                                                        |
| Warm-up                       | skip any bar where `ATR(300)` or `ATR(14)` is NaN                                                                                                                                | No trade on an undefined risk unit / tolerance.                                                                                       |

## 2. Study object: the path-aware sweep-fade trade

For each qualifying sweep-reclaim event, construct one round trip per the §1 geometry and
record: `entry_i`, `side`, `entry_px`, `stop_px`, `target_px`, `exit_i`, `exit_px`,
`exit_reason ∈ {stop, target, flat_close}`, `hold_bars`, `ret_net` (log-return net of round-turn
cost), `r_multiple`, and `pool_side` (`high`/`low`). The bracket resolution reuses the exact
loop logic of `asia_break_continuation_study.walk_continuation_trades` with a new `hold='day'`
mode (cap `hi` at the entry bar's trading-day last index; flat at that close) instead of
`run`/`session`.

## 3. Stage 1 — mechanism (threshold-free, base-rate control)

Objective statistic (no target `k` committed): a symmetric **first-touch contest** on 1R.
For every sweep-fade event, over bars `entry_i …` until **either** +1R (favourable, reversal)
**or** −1R (adverse, failed) is touched first (stop-before-favourable on a spanning bar books
the adverse side), record the reversal-hit indicator. Report:

- **P(+1R before −1R | sweep-fade)** over all events, and
- the **unconditional base rate**: the same contest measured on a **deterministic matched control
  set** — bars on the same trading days that are neither a sweep-reclaim event nor within `276`
  bars (one day) of any active pool, entered at their open — **not** a Monte-Carlo or simulated
  price path, and
- a **two-proportion z-test** between the two.

Pre-registered Stage-1 gate (the falsifiable prior): the sweep-fade reversal probability must
exceed the base rate **and** reach z ≥ 2.0 (one-sided). Stage 2 always runs and is always reported,
but the overall `supported` verdict additionally requires this Stage-1 gate to pass — a mechanism
that fails Stage 1 cannot be declared tradeable regardless of a favourable Stage-2 cell. (User's
standing preference: a plain base-rate comparison, **not** Monte-Carlo / simulated counterfactuals.)

## 4. Stage 2 — tradability (bounded grid, honest trials)

The §1 bracket over `k ∈ {2, 3}` × pool side (both / high-only / low-only, reported for
transparency; combined is primary). The **primary** pre-registered cell is `k=2`, both sides,
combined, at 1× cost. Every scored variant increments `config.TRIALS` (the 2× cost stress is
scored but **not** counted, as in the continuation study).

Controls, all required to support a "tradeable" verdict (mirrors §6 of the continuation/fade
studies):

1. **Positive net EV** on the primary cell (`ev_net_bps > 0`) at both 1× and 2× cost.
2. **C1 — mode inversion (direction real):** the same events traded as **continuation** (follow
   the sweep, mirrored stop) must have EV ≤ the fade; if the fade does not beat the join, the
   "reversal" label is unearned.
3. **C2 — placebo (base rate):** the same §1 bracket walked on the **deterministic matched-control
   book** from §3 (non-event, same-day, side-assigned entries). The sweep-fade EV must exceed this
   control EV, so the edge is the sweep structure and not generic same-day intraday drift.
4. **Walk-forward sign consistency:** ≥ `config.STABILITY_MIN_SIGN_CONSISTENCY = 0.60` of purged
   folds keep the full-sample EV sign (via `fold_sign_consistency`).
5. **Deflated Sharpe:** `deflated_strategy_sharpe(trades)["dsr"] > 0.5` at the honest
   `config.TRIALS` (via the shared helper).

`supported` = ALL of the above; any failure → `supported = False` with the failing clause(s)
named, derived from the computed values (never a hard-coded verdict string).

## 5. Non-goals

- No change to `alpharesearch/features.py`, the SPECS registry, or `build_cache.py` — the study
  recomputes pivots/levels **in-memory from cached `bars.parquet`** (bars only). No cache rebuild.
- No modification to the shared helpers (`fold_sign_consistency`, `deflated_strategy_sharpe`) —
  they are **imported**, not edited, so the Asia-fade/continuation published numbers are untouched
  (and no re-run of those studies is required).
- No order-book / depth modelling; "liquidity" is proxied by swing-pivot clusters, as defined.
- No **hand-edited** notebook: the visual demo report is *generated* by the repo's builder +
  assembler pattern (`scripts/nb_build_ict_sweep.py` → `scripts/build_ict_sweep_notebook.py`,
  reusing `nb_lib.setup_cells()`), so each prose claim sits next to the code that computes its
  figure and the notebook can only disagree with the CLI if the study module itself changed. It
  drives every chart/table from `run()` output — **no hard-coded numbers or verdict**. Charts are
  matplotlib-only (no plotly, per the repo rule).

## 6. Reuse / integration joints

- Import from `asia_breakout_fade_study`: `load_frames`, `fold_sign_consistency`,
  `deflated_strategy_sharpe`.
- Import from `asia_break_continuation_study`: `add_atr300`, and the bracket-walk pattern
  (re-implemented as `walk_sweep_trades` with a `hold='day'` cap and the sweep-side geometry).
- `market_structure.swings`, `market_structure.atr` for pivots and ATR(14)/ATR(300).
- `config` for `COST_PER_SIDE`, `COST_STRESS_MULT`, `FLAT_BUFFER_BARS`, `BARS_PER_DAY`,
  `STABILITY_MIN_SIGN_CONSISTENCY`, `TRIALS`.
- Study script lives in `scripts/` (owns its scoring); its test imports it by path with
  `importlib` (`scripts/` is not a package), matching `tests/test_asia_break_continuation.py`.

## 7. Tests (unit, synthetic frames — no cache required)

1. **Pool construction causal:** two same-side confirmed pivots within τ → a pool; a pivot not
   yet confirmed (`pivot_index + k > t`) is **invisible** at `t`.
2. **τ boundary:** pivots just inside / outside `0.25·ATR` form / do not form a cluster.
3. **Sweep trigger:** `high[t]` strictly above the high pool qualifies; `==` does not (strict).
4. **Reclaim confirm:** `close[t+1]` back inside qualifies; a second close beyond (true break)
   does **not** (that is the continuation study's case).
5. **Entry timing:** fill at `open[t+2]`; fade sign (high pool → −1, low pool → +1).
6. **Bracket resolution:** stop-before-target on a spanning bar; target touch books `k·R`;
   day-end forces `flat_close`.
7. **Warm-up / flat guards:** NaN `ATR(300)` or entry inside `FLAT_BUFFER_BARS` of day end → no trade.
8. **One-per-pool-per-day:** duplicate same-side events collapse to the first.
9. **Inversion control:** `direction='join'` mirrors `side` and stop to the opposite pool extreme.
10. **No lookahead:** truncating the frame after the entry bar leaves every recorded field of a
    resolved trade unchanged (mirrors the repo's leak discipline).
11. **Base-rate control:** Stage-1 reversal probability is computed against the matched control
    set, not a simulation (assert the control path is exercised).
12. **Verdict derived:** with a synthetic book that fails a clause, `supported` is `False` and the
    failing clause is named (no unconditional verdict string).

## 8. Deliverables

- `docs/superpowers/specs/2026-12-04-ict-liquidity-sweep-design.md` (this file)
- `docs/superpowers/plans/2026-12-04-ict-liquidity-sweep.md` (implementation plan)
- `scripts/ict_liquidity_sweep_study.py`
- `tests/test_ict_liquidity_sweep_study.py`
- (after a run) `docs/ict-liquidity-sweep-results.md` — concise verdict record, numbers derived from output
- `scripts/nb_build_ict_sweep.py` (cell builder) + `scripts/build_ict_sweep_notebook.py` (assembler)
  → `notebooks/04_ict_liquidity_sweep.ipynb` — the generated visual report demoing Stage 1, the
  Stage-2 grid + controls, a representative traded day, and the derived verdict (built + executed
  **after** the real run; renders `run()` output, never fabricated numbers).
