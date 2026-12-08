# XAUUSD M5 Alpha Generation & Signal Formulation — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or execute inline. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a reusable alpha-research library and an executed Jupyter report that generates, filters, and validates intraday (5–15 min, same-day flat) trading signals for XAUUSD M5 data.

**Architecture:** A pure-pandas/numpy `alpharesearch` package exposes one wide, index-aligned feature frame built from a leak-free bar index. The notebook is a thin narrative layer that calls the package, caches the feature frame to parquet once, and renders 24 report sections across six parts (Structure → Features → Regimes → Signals → Validation → Conclusions). Every statistical decision (label definition, purge width, cost model, regime gate) is a named constant in `config.py`, never inline in the notebook.

**Tech Stack:** Python 3.13, pandas, numpy, scipy, statsmodels (ADF/KPSS/Newey-West), scikit-learn (Ridge, GaussianMixture), hmmlearn (HMM regimes), matplotlib/seaborn, jupyter + nbconvert, pytest.

---

## Section 0 — Locked Decisions

These are binding. An implementer must not re-decide them.

### 0.1 Data facts established by probe (do not re-derive)

| Fact                                | Value                                                                                        |
|-------------------------------------|----------------------------------------------------------------------------------------------|
| File                                | `XAUUSD_M5_HKT.csv`                                                                          |
| Rows                                | 132,671                                                                                      |
| Columns                             | `datetime, open, high, low, close, volume`                                                   |
| Range                               | 2025-01-02 06:00 → 2026-11-14 04:55                                                          |
| Timestamp timezone                  | HKT / `Asia/Hong_Kong` (UTC+8, no DST)                                                       |
| `volume`                            | **100% zeros** → no volume features permitted                                                |
| Trading days                        | 491                                                                                          |
| Bars per trading day                | min 12, median 276, max 277                                                                  |
| Dominant session shape              | first bar 06:00 (481 days), last bar 04:55 (425 days) / 05:55 (40 days, DST)                 |
| Inter-bar gaps                      | 5 min ×132,181; >1 h ×483 (day boundary + holidays)                                          |
| 5-min log-return σ                  | 0.00090                                                                                      |
| Annualised vol                      | 23.8% (√(276×252) scaling)                                                                   |
| Return autocorrelation lag1/2/12/48 | +0.0036 / −0.0069 / −0.0011 / +0.0037                                                        |
| Sign-flip rate                      | 0.5042 (≈ random walk at 1-bar scale)                                                        |
| Price min → max                     | 2618.498 → 5587.628 (+113% peak-to-trough, peak 2026-01-29; +48% net endpoint, −30% retrace) |

**Design consequence:** lag-1 autocorrelation of ~0.004 and a 50% sign-flip rate mean raw 5-bar returns are near-efficient (see [`docs/references.md`](../../references.md#random-walk--near-efficiency-baseline), random-walk baseline). Any edge must come from **conditional** structure (regime- or state-dependent), not unconditional linear predictability. The report must lead with this.

### 0.2 Trading-day convention

A **trading day** spans 06:00 HKT on date *D* through 05:55 HKT on date *D+1* (one full NY-to-NY cycle).

```python
trading_day = (ts.tz_localize("Asia/Hong_Kong") - pd.Timedelta(hours=6)).tz_localize(None).normalize()
```

Rationale: gold's economic close is NY 17:00. In HKT that is 05:00 (EST) or 04:00 (EDT). The −6 h shift places both inside the same calendar bucket and makes `groupby(trading_day)` produce exactly one bucket per session.

### 0.3 Session boundaries (DST-correct, derived via zoneinfo)

Never hard-code HKT clock ranges for London/NY — US/UK DST shifts them. Convert.

```python
from zoneinfo import ZoneInfo
HKT, NY, LDN = ZoneInfo("Asia/Hong_Kong"), ZoneInfo("America/New_York"), ZoneInfo("Europe/London")

SESSIONS = {
    "asia":      ("00:00", "08:00", LDN),  # Sydney/Tokyo, London pre-open
    "london_am": ("08:00", "10:30", LDN),  # London morning, incl. AM fix window
    "lbma_am":   ("10:30", "11:00", LDN),  # LBMA 10:30 London fixing
    "london_pm": ("11:00", "15:00", LDN),
    "lbma_pm":   ("15:00", "15:30", LDN),  # LBMA 15:00 London fixing
    "ny_am":     ("08:30", "11:30", NY),   # NY cash open + 08:30 US data releases
    "ny_pm":     ("11:30", "17:00", NY),
    "late_ny":   ("17:00", "22:00", NY),   # post-close drift into Asia
}
```

A bar's `session` label = the bucket containing its wall-clock time in the named zone. `lbma_*` buckets overlap `london_*`; assign `lbma_*` first so fix windows win.

### 0.4 Cost model — COMEX MGC micro gold futures

Tradable instrument: **COMEX MGC** (micro gold futures), 10 troy oz per contract, tick $0.10/oz = **$1.00 per contract per tick**. The old CFD-style half-spread model is replaced by an itemized per-side stack; every input is a named, overridable constant so the numbers can be swapped to a specific broker sheet without touching the pipeline.

```python
# --- contract physics -------------------------------------------------
CONTRACT_OZ       = 10.0                            # MGC: 10 troy oz
TICK_USD_PER_OZ   = 0.10                            # min price increment ($/oz)
TICK_VALUE_USD    = TICK_USD_PER_OZ * CONTRACT_OZ   # $1.00 per contract per tick

# --- per-side stack (representative retail-discount values) ----------
COMMISSION_USD    = 0.41    # broker commission, per contract per side
EXCHANGE_FEE_USD  = 0.47    # CME/Globex fee, per contract per side
NFA_FEE_USD       = 0.02    # NFA assessable fee, per side
SLIPPAGE_TICKS    = 1       # adverse ticks filled against us, per side
SLIPPAGE_USD      = SLIPPAGE_TICKS * TICK_VALUE_USD  # $1.00 per side

COST_PER_SIDE_CONTRACT   = COMMISSION_USD + EXCHANGE_FEE_USD + NFA_FEE_USD + SLIPPAGE_USD  # $1.90
COST_ROUNDTURN_CONTRACT  = 2 * COST_PER_SIDE_CONTRACT                                       # $3.80

# --- per-ounce (price-unit) equivalents: keep research in return space
COST_PER_SIDE    = COST_PER_SIDE_CONTRACT  / CONTRACT_OZ   # $0.19 / oz
COST_ROUNDTURN   = COST_ROUNDTURN_CONTRACT / CONTRACT_OZ   # $0.38 / oz
COST_STRESS_MULT = 2.0
```

At the sample median price of ~\$4,060, **\$0.38/oz round-turn ≈ 0.94 bps ≈ 0.10× a 5-min σ** (σ ≈ 9 bps) — about a tenth of one bar's standard deviation, and ≈ **0.06× the σ of a trade held at the primary 15m (3-bar) horizon**. Same structural verdict as before: cost is small against gross bar-to-bar noise but material against the thin expected return a real intraday signal earns, and that is what decides whether 5-minute holding is viable. Every backtest reports gross and net.

**Caveats tied to the futures instrument:**

- **Lot granularity.** MGC's minimum position is one whole contract = 10 oz ≈ \$40,600 notional at 4,060. Sub-lot sizing is not possible on the exchange; the `vol_target` layer (Task 8) still computes a continuous target, but a live desk must round to integer contracts and the resulting sizing noise is not modelled here.
- **Price series stays as XAUUSD spot proxy.** The pipeline continues to consume `XAUUSD_M5_HKT.csv`. The per-trade cost stack is now futures-based, but the price series itself has no futures basis, no contango, and no quarterly roll. Those are *carry* items, orthogonal to per-trade cost, and are excluded from the intraday edge test — flagged in §24 (Limitations).
- **Roll yield (out of §0.4 scope).** A live MGC strategy pays roughly the front-month annualised contango on notional held across a roll; a same-day-flat intraday edge as defined in §0.5/§0.6 never carries a position across the roll, so the roll cost does not enter the per-trade P&L. It enters capital budgeting and margin planning, which are out of scope for this research plan.
- **RL cost surface (reconciled).** `alpharesearch/rl/config.py` now imports its contract physics and per-side cost from this config (`CONTRACT_SIZE←CONTRACT_OZ`, `TICK_VALUE←TICK_VALUE_USD`, `COST_PER_SIDE←COST_PER_SIDE_CONTRACT = \$1.90`), so the two surfaces can no longer drift. They agree exactly: RL \$1.90/contract ÷ 10 oz = \$0.19/oz = `COST_PER_SIDE` here. Because the env divides rewards by `REWARD_SCALE_USD = TICK_VALUE`, the price-driven reward is contract-size-invariant; the only behavioural change to the agent is per-side friction moving from 1.5 to 1.9 tick-units (round-turn 3.0 → 3.8 ticks).

### 0.5 Execution timing (leak-free by construction)

- A signal computed from bars up to and including bar *t* **enters at `open[t+1]`**.
- Exits at `open[t+1+h]` for a horizon of *h* bars, or at the intraday close if the position would cross the day boundary.
- No new entries in the final `FLAT_BUFFER_BARS = 6` bars of a trading day; all open positions are closed at the last bar's close of that day.

### 0.6 Label definition

```python
HORIZONS = {"5m": 1, "10m": 2, "15m": 3, "30m": 6, "60m": 12}   # in 5-min bars
```

`label[t, h] = log(open[t+1+h] / open[t+1])`, set to `NaN` where `trading_day[t+1+h] != trading_day[t]` (intraday truncation — a label never straddles the close).

Primary target for all headline results: **`15m`** (h = 3). Others are reported as the decay curve.

### 0.7 Validation protocol

```python
N_FOLDS = 6              # walk-forward, expanding training window
MIN_TRAIN_DAYS = 90      # first fold starts after 90 trading days
PURGE_BARS = 12          # > max horizon (12) to remove label overlap
EMBARGO_BARS = 24        # 2 hours: guards against slow-varying feature leakage
```

### 0.8 Overfitting control

```python
SHARPE_ANNUAL_BARS = 276 * 252   # bars per year for 5-min scaling
```

Deflated Sharpe Ratio requires the number of independent trials actually run. `config.TRIALS` is **incremented by the notebook every time a new configuration is scored**, and DSR is computed from that counter. The reported trial count must be honest — it is the number of (feature × transform × horizon × threshold × regime) variants evaluated, typically several hundred.

Concrete accounting on the current cache (annotated inline at the increments in `scripts/nb_build_part4.py` / `nb_build_part5.py`; live-verified by an instrumented run): the §13 IC sweep seeds the counter with 94 features × 5 horizons = **470**, then §14 threshold selection **+2 (one `curve_threshold` sweep per tail — the signal path is direction-symmetric: long one tail, short the other, wired through `two_sided_band` + `hysteresis_band_dual`)**, §15 cap sensitivity +3, §16 multivariate +21 (3 schemes × 6 folds counted per fold, +3 outside the loop), §20 robustness +7 (cost stress ×3, threshold sweep ×4) → **470 + 2 + 3 + 21 + 7 = 500**, the number §21 prints. §16's per-fold counting deliberately over-counts (folds of one config are not independent trials); inflating `n_trials` only makes the DSR penalty harsher, never lighter.

### 0.9 Regime taxonomy

| Axis        | Method                                                          | Labels                                                                     |
|-------------|-----------------------------------------------------------------|----------------------------------------------------------------------------|
| Trend       | 1-bar-ahead-free ADX(14) on H1 + EMA(20/50) slope               | `trend_up`, `trend_down`, `trendless`                                      |
| Volatility  | Realized-vol percentile over trailing 20 trading days           | `vol_low` (<30pct), `vol_mid`, `vol_high` (>70pct), `vol_extreme` (>90pct) |
| Range state | NR/inside-bar compression: today's H1 range ÷ ATR(14)           | `compressed` (<0.6), `normal`, `expanded` (>1.4)                           |
| Time        | Session bucket (§0.3) + day-of-week                             | 8 sessions × 5 weekdays                                                    |
| Statistical | Gaussian-HMM (hmmlearn, 3 states, obs = [log ret, abs log ret]) | `state_0/1/2`, mapped to vol/trend by empirical mean                       |

Regime labels are **causal**: at bar *t* only data ≤ *t* may enter the label. HMM is the exception — it is fitted on the training fold only and applied forward; this must be stated in the notebook, not hidden.

### 0.10 Naming and layout

```
alpharesearch/
  __init__.py           # public re-exports, __all__
  config.py             # every constant from Section 0
  data.py               # load, trading_day, sessions, aggregate, features_frame cache
  market_structure.py   # bar anatomy, swings, levels, round numbers, gaps, opening range
  features.py           # ~40 features, 6 families
  stationarity.py       # ADF/KPSS, transforms, fractional differentiation
  feature_stability.py  # PSI/KS drift, fold-wise stability, collinearity/VIF
  regime.py             # taxonomy, HMM, hysteresis, transition matrix
  signals.py            # normalization, thresholding, hysteresis bands, sizing, synthesis
  evaluation.py         # IC + Newey-West, decay, purged WF, backtest, DSR, crowding proxies
tests/
  test_data.py test_market_structure.py test_features.py test_stationarity.py
  test_regime.py test_signals.py test_evaluation.py
notebooks/
  01_alpha_research_xauusd_m5.ipynb
docs/
  references.md             # shared bibliography, cross-referenced by plan + notebook
  superpowers/specs/        # design doc
data_cache/                   # parquet
```

**Index contract:** every series/frame returned by the package is indexed by the raw `DatetimeIndex` (naive, HKT wall clock) of the source CSV, length == 132,671, unless the function name ends in `_daily`, which is indexed by `trading_day`. Tests assert this.

### 0.11 Analysis at a glance

_A picture of the whole pipeline before the prose. Two coupled tracks: Tasks 1–10 build the_ `_alpharesearch` _library; Tasks 11–16 render it into the notebook report. Everything obeys the_ _Section 0 locks above. Every claim in these charts is a computed table in the Tasks that follow._

**Data → library → report**

```mermaid
flowchart TD
  CSV[("XAUUSD_M5_HKT.csv 132,671 bars · 491 days · volume=0")]
  subgraph S0["Section 0 - locked decisions"]
    direction LR
    TD["trading-day -6h NY→NY"]
    SSN["sessions DST-correct"]
    COST["cost 0.38 RT ≈ 0.10× 1-bar σ · MGC"]
    LBL["label = log open t+1 → t+1+h"]
    VAL["purged WF · 6 folds"]
  end
  T1["Task 1 config.py"] --> T2["Task 2 data.prepare()"]
  CSV --> T2
  S0 -. governs .-> T2
  T2 --> T3["Task 3 market_structure: swings/BOS/gaps/OR/prior-day/seesaw"]
  T2 --> T4["Task 4 ~95 features"]
  T4 --> T5["Task 5 stationarity gate"]
  T5 --> T6["Task 6 stability + redundancy"]
  T2 --> T7["Task 7 regime: HMM/trend/vol"]
  T6 --> T8["Task 8 signals: z → threshold → size"]
  T7 --> T8
  T3 -. event tables .-> T8
  T8 --> T9["Task 9 eval: IC / Newey-West / decay / DSR"]
  T9 --> T10["Task 10 backtest + cache builder"]
  T10 --> P1["Part I §1-5 data & structure"]
  P1 --> P2["Part II §6-9 features"] --> P3["Part III §10-12 regimes + rolling vol/trend/session charts"]
  P3 --> P4["Part IV §13-17 signals"] --> P5["Part V §18-21 validation"] --> P6["Part VI §22-24 verdict + fill §1"]
```

**The alpha funnel — how a candidate becomes a verdict**

```mermaid
flowchart TD
  A["95 engineered features"] --> B{"§7 stationarity ADF + KPSS"}
  B -->|killed| X["drop unit-root features"]
  B -->|kept 94| C{"§8 redundancy: Spearman cluster + VIF"}
  C -->|few independent bets| D{"§9 stability: sign-consist ≥ 0.6 · PSI < 0.25"}
  D -->|survivors| E["§13-15 signal: z-score → threshold → sizing"]
  E --> F["§17 purged walk-forward OOS: IC + net Sharpe per fold"]
  F --> G{"§22 trend-beta residual — more than being long gold?"}
  G --> H{"§21 DSR + placebo — survives trial count & timing luck?"}
  H -->|all gates clear| SUP["SUPPORTED"]
  H -->|any fails| REJ["REJECTED / INCONCLUSIVE"]
  BASE["random-walk null: lag-1 ρ ≈ +0.004 · sign-flip 0.50"] -. the null every row must beat .-> B
```

**Hypotheses → where they are tested**

| Hypothesis                         | mechanic            | table / section                           | §23 verdict                                         |
|------------------------------------|---------------------|-------------------------------------------|-----------------------------------------------------|
| H1 London-open continuation        | session open/close  | §13 IC, §2 (`ema_slope_20`)               | inconclusive                                        |
| H2 NY late-hour reversion          | session open/close  | §13 IC (`z_close_288`)                    | inconclusive                                        |
| H3 NR7 compression → expansion     | compression → range | §3, §13 (`squeeze`)                       | rejected                                            |
| H4 round-number rejection          | anchoring           | §3 `levels` (`is_at_round_50`)            | rejected                                            |
| H5 gap-fill                        | overnight gap       | §3 `gaps` (`gap_atr`)                     | rejected                                            |
| H6 VWAP reversion (trendless)      | mean reversion      | §13 (`z_vwap_288`)                        | no-feature (absent from gated set)                  |
| H7 trend-follow in vol_high        | trend × vol         | §13 (`adx_14_h1`)                         | rejected                                            |
| H8 post-LBMA drift                 | fixing-window drift | §2/§3 event                               | calendar (not IC-scored)                            |
| H9 day-of-week                     | calendar            | §2 seasonality                            | calendar (not IC-scored)                            |
| H10 efficiency-ratio regime switch | trend vs chop       | §13 (`efficiency_ratio_288`)              | inconclusive · [entry-timing regression](../../entry-timing-regression-results.md) |
| H11 prior-day-high breakout        | breakout vs reject  | §3 `prior_day_range` (level-matched null) | supported — **high leg only**, low leg wrong-signed · [entry-timing regression](../../entry-timing-regression-results.md) |
| H12 Asia↔NY extreme see-saw        | session extremes    | §2.1 `session_seesaw` (hour-matched null) | inconclusive — one leg marginal · [entry-timing regression](../../entry-timing-regression-results.md) |

_The discipline across H11/H12 is symmetric-null scoring: each directional test adds a_ `BASE` _row so a pattern is real only if it beats the drift at that same sample point, not against zero. These are_ _**per-hypothesis** verdicts (does the effect beat its matched null)_ _— **not** the strategy go/no-go: §23 can show H11 supported while the cost-aware walk-forward (§17/§21/§22) is still NO-GO._

---

## Task 1 — Scaffolding and config

**Files:**
- Create: `alpharesearch/__init__.py`, `alpharesearch/config.py`, `tests/conftest.py`, `pyproject.toml`

- [ ] **Step 1: Create `pyproject.toml`**

```toml
[project]
name = "alpharesearch"
version = "0.1.0"
requires-python = ">=3.13"

[tool.pytest.ini_options]
testpaths = ["tests"]
addopts = "-q -p no:cacheprovider"
```

- [ ] **Step 2: Create `alpharesearch/config.py`** with every constant from Section 0 verbatim (`DATA_PATH`, `TIMEZONE`, `TRADING_DAY_SHIFT`, `SESSIONS`, `CONTRACT_OZ`, `TICK_USD_PER_OZ`, `TICK_VALUE_USD`, `COMMISSION_USD`, `EXCHANGE_FEE_USD`, `NFA_FEE_USD`, `SLIPPAGE_TICKS`, `SLIPPAGE_USD`, `COST_PER_SIDE_CONTRACT`, `COST_ROUNDTURN_CONTRACT`, `COST_PER_SIDE`, `COST_ROUNDTURN`, `COST_STRESS_MULT`, `HORIZONS`, `PRIMARY_HORIZON`, `N_FOLDS`, `MIN_TRAIN_DAYS`, `PURGE_BARS`, `EMBARGO_BARS`, `FLAT_BUFFER_BARS`, `SHARPE_ANNUAL_BARS`, `WINSOR_PCT`, `ZSCORE_WINDOW`, `CACHE_DIR`).

- [ ] **Step 3: Create `tests/conftest.py`** exposing session-scoped fixtures so tests never re-read the 6 MB CSV:

```python
import pytest, pandas as pd
from alpharesearch.data import load_bars

@pytest.fixture(scope="session")
def bars():
    return load_bars()

@pytest.fixture(scope="session")
def small(bars):
    return bars.iloc[:5000].copy()
```

- [ ] **Step 4: Verify import works**

Run: `.venv/bin/python -c "import alpharesearch.config as c; print(round(c.COST_ROUNDTURN, 4))"`
Expected: `0.38` (MGC round-turn expressed per ounce; \$3.80 per contract / 10 oz)

---

## Task 2 — Data layer

**Files:**
- Create: `alpharesearch/data.py`
- Test: `tests/test_data.py`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pandas as pd
from alpharesearch.data import load_bars, add_trading_day, add_sessions, aggregate

def test_load_shape_and_columns(bars):
    assert bars.shape[0] == 132671
    assert list(bars.columns[:5]) == ["open", "high", "low", "close", "volume"]
    assert bars.index.is_monotonic_increasing

def test_no_negative_or_nan_ohlc(bars):
    assert bars[["open","high","low","close"]].notna().all().all()
    assert (bars["high"] >= bars[["open","close"]].max(axis=1)).all()
    assert (bars["low"]  <= bars[["open","close"]].min(axis=1)).all()

def test_trading_day_count(bars):
    assert add_trading_day(bars)["trading_day"].nunique() == 491

def test_trading_day_is_single_block(bars):
    """Each (trading_day, clock) pair appears at most once — proves the -6h shift
    did not split or double-assign a session."""
    d = add_trading_day(bars)
    key = list(zip(d["trading_day"], (d.index.time)))
    assert len(key) == len(set(key))

def test_sessions_cover_all_bars(bars):
    s = add_sessions(bars)
    assert s["session"].notna().all()
    assert set(s["session"].unique()) <= set(
        ["asia","london_am","lbma_am","london_pm","lbma_pm","ny_am","ny_pm","late_ny"])

def test_aggregate_ohlc_consistency(bars):
    h1 = aggregate(bars, "60min")
    assert len(h1) < len(bars)
    assert (h1["high"] >= h1["low"]).all()
```

- [ ] **Step 2: Run to confirm failure**

Run: `.venv/bin/python -m pytest tests/test_data.py -q`
Expected: FAIL — `ModuleNotFoundError: No module named 'alpharesearch.data'`

- [ ] **Step 3: Implement `alpharesearch/data.py`**

```python
from __future__ import annotations
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
from . import config

HKT = ZoneInfo(config.TIMEZONE)
NY  = ZoneInfo("America/New_York")
LDN = ZoneInfo("Europe/London")
_ZONES = {"America/New_York": NY, "Europe/London": LDN, "Asia/Hong_Kong": HKT}


def load_bars(path: str | None = None) -> pd.DataFrame:
    """Read the OHLCV CSV into a naive-HKT DatetimeIndex frame."""
    df = pd.read_csv(path or config.DATA_PATH, parse_dates=["datetime"])
    df = df.drop_duplicates("datetime").set_index("datetime").sort_index()
    df = df[["open", "high", "low", "close", "volume"]].astype("float64")
    # Data-integrity guard: a bar whose high < low is corrupt and would poison
    # every range-based feature. Fail loudly rather than silently emit NaNs.
    bad = df["high"] < df["low"]
    if bad.any():
        raise ValueError(f"{int(bad.sum())} bars have high < low")
    return df


def add_trading_day(df: pd.DataFrame) -> pd.DataFrame:
    """Assign the NY-to-NY session bucket via a -6h clock shift (spec §0.2)."""
    out = df.copy()
    local = out.index.tz_localize(HKT)
    out["trading_day"] = (local - pd.Timedelta(hours=config.TRADING_DAY_SHIFT)) \
                         .tz_localize(None).normalize()
    return out


def _wall_clock(index: pd.DatetimeIndex, zone: str) -> np.ndarray:
    return index.tz_localize(HKT).tz_convert(_ZONES[zone]).time


def add_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Label each bar with its dominant session. Fix windows win over the
    broader London bucket they overlap (spec §0.3)."""
    out = df.copy()
    labels = np.empty(len(out), dtype=object)
    labels[:] = np.nan
    # Ordered so that narrower/high-priority buckets overwrite broader ones.
    priority = ["lbma_am", "lbma_pm", "ny_am", "ny_pm", "london_am", "london_pm",
                "asia", "late_ny"]
    for name in priority:
        start, end, zone = config.SESSIONS[name]
        wc = _wall_clock(out.index, zone)
        z = _ZONES[zone]
        s = pd.Timestamp.combine(pd.Timestamp.now().date(), pd.Timestamp(start).time(), tzinfo=z)
        e = pd.Timestamp.combine(pd.Timestamp.now().date(), pd.Timestamp(end).time(), tzinfo=z)
        sm, em = s.hour * 60 + s.minute, e.hour * 60 + e.minute
        mins = np.array([t.hour * 60 + t.minute for t in wc])
        hit = (mins >= sm) & (mins < em) if sm < em else (mins >= sm) | (mins < em)
        sel = hit & pd.isna(labels)
        labels[sel] = name
    # Any residual bar (rare DST-fold artefacts) falls back to nearest bucket.
    labels[pd.isna(labels)] = "asia"
    out["session"] = labels
    out["session_min"] = np.array([t.hour * 60 + t.minute for t in _wall_clock(out.index, "Asia/Hong_Kong")])
    out["hour"] = out.index.hour
    out["dow"] = out.index.weekday
    return out


def aggregate(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample OHLCV. Gaps become short bars, not fabricated ones."""
    return df.resample(rule, label="left", closed="left").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum")).dropna(subset=["open"])


def bar_index(df: pd.DataFrame) -> pd.DataFrame:
    """Per-trading-day ordinal + count, needed for flat-at-close logic."""
    g = df.groupby("trading_day")
    out = pd.DataFrame(index=df.index)
    out["bar_of_day"] = g.cumcount()
    out["bars_in_day"] = g["close"].transform("size")
    out["bar_from_end"] = out["bars_in_day"] - out["bar_of_day"] - 1
    return out


def make_labels(df: pd.DataFrame, horizons: dict[str, int] | None = None) -> pd.DataFrame:
    """Forward open->open log returns, truncated at the trading-day boundary."""
    horizons = horizons or config.HORIZONS
    nxt_open = df["open"].shift(-1)
    day = df["trading_day"]
    out = pd.DataFrame(index=df.index)
    for name, h in horizons.items():
        exit_open = df["open"].shift(-(1 + h))
        exit_day = day.shift(-(1 + h))
        lab = np.log(exit_open / nxt_open)
        lab[exit_day != day] = np.nan          # straddles the close -> invalid
        lab[nxt_open.isna() | exit_open.isna()] = np.nan
        out[f"label_{name}"] = lab
    return out
```

- [ ] **Step 4: Run tests**

Run: `.venv/bin/python -m pytest tests/test_data.py -q`
Expected: PASS (7 passed). If `test_trading_day_count` reports ≠ 491, the shift is wrong — fix before continuing.

- [ ] **Step 5: Commit**

```bash
git add alpharesearch/config.py alpharesearch/data.py tests/test_data.py pyproject.toml
git commit -m "feat: data layer with NY-aligned trading day and DST-correct sessions"
```

---

## Task 3 — Market structure & price-action mechanics

**Files:**
- Create: `alpharesearch/market_structure.py`
- Test: `tests/test_market_structure.py`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pandas as pd
from alpharesearch import market_structure as ms

def test_bar_anatomy_bounds(small):
    a = ms.bar_anatomy(small)
    rng = (small.high - small.low).replace(0, np.nan)
    assert a["clv"].dropna().between(0, 1).all()
    assert (a["body_ratio"] <= 1 + 1e-12).all()
    assert (a["upper_wick_ratio"] + a["lower_wick_ratio"] + a["body_ratio"]
            .fillna(0)).dropna().le(1 + 1e-9).all()

def test_swings_are_local_extrema(small):
    sw = ms.swings(small, k=3)
    hi = sw["swing_high_mark"] == 1
    if hi.any():
        idx = sw.index[hi]
        for t in idx[:50]:
            i = sw.index.get_loc(t)
            assert small["high"].iloc[i] == small["high"].iloc[i-3:i+4].max()

def test_no_swing_labeling_lookahead(small):
    """A swing at bar i must be confirmable only k bars later, never at i."""
    k = 3
    sw = ms.swings(small, k=k)
    marks = sw["swing_high_mark"].values
    # full series: last k bars must be NaN/0 (unconfirmable)
    assert np.nansum(marks[-k:]) == 0

def test_round_number_levels_are_multiples(small):
    r = ms.round_number_proximity(small, step=50.0)
    assert set(np.unique(r["nearest_round"].dropna().values)) <= \
           set((np.arange(0, 8000, 50.0)))

def test_opening_range_width_positive(bars):
    import alpharesearch.data as d
    b = d.add_trading_day(bars)
    orng = ms.opening_range(b, minutes=30)
    assert (orng["or_high"] - orng["or_low"] >= 0).all()
    assert len(orng) == b["trading_day"].nunique()

def test_gap_sign(bars):
    import alpharesearch.data as d
    b = d.add_trading_day(bars)
    g = ms.daily_gaps(b)
    assert np.allclose(g["gap"].dropna(),
                       (g["open"] - g["prev_close"]).dropna())
```

- [ ] **Step 2: Run to confirm failure**

Run: `.venv/bin/python -m pytest tests/test_market_structure.py -q`
Expected: FAIL — module missing.

- [ ] **Step 3: Implement `market_structure.py`**

Components, each a pure function returning an index-aligned frame:

```python
def bar_anatomy(df) -> pd.DataFrame:
    """clv, body_ratio, upper_wick_ratio, lower_wick_ratio, range, range_z,
    bar_direction, indecision (doji) flag.  Zero-range bars -> NaN, never inf."""

def swings(df, k: int = 3) -> pd.DataFrame:
    """Rolling-window local extrema. swing_high_mark=1 at the *pivot* bar, but the
    column is only non-NaN once bar i+k exists -> set the trailing k bars to NaN.
    Also emit swing_high_price, broken_up (first close above the pivot high),
    broken_down, bars_since_swing."""

def market_structure_sequence(df, k: int = 3) -> pd.DataFrame:
    """HH/HL/LH/LL labelling of confirmed pivots, plus bos_up, bos_down
    (break of structure) and choch (change of character = first break against the
    prevailing pivot sequence). All causal, all shift-safe."""

def static_levels(df, lookback_bars: int = 288, tol_atr_mult: float = 0.25) -> pd.DataFrame:
    """Cluster past pivot prices into S/R bands; report distance from current close
    to nearest support and resistance, normalised by ATR(14)."""

def round_number_proximity(df, step: float = 50.0) -> pd.DataFrame:
    """nearest_round, dist_to_round_atr, is_at_round (|dist| < 0.15 ATR),
    round_level = round // 100 for the $100 grid."""

def opening_range(df, minutes: int = 30) -> pd.DataFrame:
    """Daily. or_high, or_low, or_width, or_width_atr, day_range/or_width ratio."""

def daily_gaps(df) -> pd.DataFrame:
    """Daily. open, prev_close, gap, gap_atr, gap_fill_frac (did price revisit
    prev_close intraday), gap_direction."""

def range_compression(df, k: int = 12) -> pd.DataFrame:
    """nr_k_bars (range is narrowest of last k), inside_bar, consecutive_inside,
    expansion_after (label for the follow-through test)."""

def atr(df, n: int = 14) -> pd.Series:
    """Wilder ATR on the native 5-min frame; true range = max(h-l,|h-pc|,|l-pc|)."""

def structure_summary(df) -> pd.DataFrame:
    """Aggregated, printable table of the empirical mechanics claims the notebook
    asserts: break-and-retest success rate, round-number rejection rate,
    NR7 expansion probability, gap-fill rate. Computed, never asserted."""
```

- [ ] **Step 4: Run tests** — `.venv/bin/python -m pytest tests/test_market_structure.py -q` → PASS.

- [ ] **Step 5: Commit** — `git commit -am "feat: market structure and price-action mechanics module"`

---

## Task 4 — Feature engineering

**Files:**
- Create: `alpharesearch/features.py`
- Test: `tests/test_features.py`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pandas as pd
from alpharesearch.features import build_features, FAMILY, FEATURE_SPECS

def test_every_feature_registered():
    assert len(FEATURE_SPECS) >= 40
    assert set(FEATURE_SPECS) == set(FAMILY)

def test_families_present():
    assert set(FAMILY.values()) >= {"trend","momentum","mean_reversion","volatility",
                                    "microstructure","session","structure"}

def test_no_future_information(small):
    """Changing only FUTURE bars must not alter any feature value at bar i."""
    f = build_features(small)
    cut = 3000
    mutated = small.copy()
    mutated.iloc[cut:, mutated.columns.get_loc("close")] *= 1.5
    f2 = build_features(mutated)
    common = f.columns.intersection(f2.columns)
    a, b = f.iloc[:cut][common], f2.iloc[:cut][common]
    same = np.isclose(a.values, b.values, equal_nan=True)
    assert same.all(), f"lookahead in: {common[~same.all(axis=0)]}"

def test_index_contract(bars):
    f = build_features(bars)
    assert len(f) == len(bars)
    assert f.index.equals(bars.index)

def test_all_finite_after_warmup(bars):
    f = build_features(bars)
    core = f.iloc[3000:]
    bad = core.columns[core.isna().all()]
    assert len(bad) == 0, f"permanently-NaN features: {list(bad)}"

def test_duplicate_columns_absent(bars):
    f = build_features(bars)
    assert not f.T.duplicated().any()
```

`test_no_future_information` is the single most important test in the project. It must pass before any downstream result is trusted.

- [ ] **Step 2: Run to confirm failure**

- [ ] **Step 3: Implement `features.py`**

`build_features(df) -> pd.DataFrame`, index-aligned, one column per entry in `FEATURE_SPECS: dict[str, str]` (name → one-line formula, used verbatim to render the notebook's feature dictionary table). `FAMILY: dict[str, str]` maps name → family.

Feature inventory (all causal, all on the native 5-min frame; rolling windows use `min_periods` equal to the window so warm-up NaNs are explicit):

**Trend** — `ema_ratio_20`, `ema_ratio_50`, `ema_slope_20`, `adx_14_h1`, `hma_dist`, `trend_strength_12`, `efficiency_ratio_288` (Kaufman ER over one day), `supertrend_dir`.

**Momentum** — `tsm_1`, `tsm_12`, `tsm_288`, `rsi_14`, `macd_hist`, `roc_accel`, `breakout_dist_h`, `breakout_dist_l`, `momentum_persistence` (fraction of last 12 same-sign bars).

**Mean reversion** — `z_vwap_288`, `z_close_288`, `dist_ema_20_atr`, `bollinger_pctb_20`, `rvi_short`, `rvi_long`, `dev_from_day_open`, `dev_from_prev_close_atr`, `keltner_pctb`.

**Volatility** — `rv_12`, `rv_288`, `rv_ratio`, `vol_of_vol_288`, `atr_pct`, `parkinson`, `garman_klass`, `range_z_288`, `gap_atr`, `realized_skew_288`, `realized_kurt_288`.

**Microstructure** (the volume-less substitute for order-flow) — `clv`, `body_ratio`, `upper_wick_ratio`, `lower_wick_ratio`, `signed_clv_sum_12`, `tick_dir_autocorr` (sign of 5-bar returns' autocorrelation proxy via `intra_bar_momentum`), `intra_bar_momentum` = (close−open)/(high−low).

**Structure** — `bos_up`, `bos_down`, `choch`, `bars_since_swing`, `dist_to_res_atr`, `dist_to_sup_atr`, `is_at_round_50`, `is_at_round_100`, `or_width_atr`, `nr_12`, `inside_bar`, `consecutive_inside`.

**Session / calendar** — one-hot `session_*` (8), `sin_tod`, `cos_tod` (cyclical HKT minute-of-day), `dow` one-hot (5), `is_first_bar_of_day`, `is_last_hour`, `mins_to_close`, `mins_from_open`, `days_since_high_252`.

Rule: **no feature may be added without an entry in `FEATURE_SPECS` and `FAMILY`.** `build_features` asserts `set(out.columns) == set(FEATURE_SPECS)`.

- [ ] **Step 4: Run tests** — expect PASS. If `test_no_future_information` fails, identify the offending columns via the assertion message, wrap them in an explicit `.shift()` and re-run. Do not weaken the test.

- [ ] **Step 5: Commit** — `git commit -am "feat: causal feature engineering across six families"`


---

## Task 5 — Stationarity & transform gate

**Files:**
- Create: `alpharesearch/stationarity.py`
- Test: `tests/test_stationarity.py`

Rationale: a feature with a unit root produces an in-sample IC that is aartifact of the +113% peak-to-trough price drift (≈ +48% net after the ≈ −30% retrace off the Jan-2026 high), not a signal. This gate is what stops the trend-beta masquerade.

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pandas as pd
from alpharesearch.stationarity import adf_p, kpss_p, is_stationary, transform, frac_diff

def test_detects_random_walk():
    rng = np.random.default_rng(0)
    rw = pd.Series(np.cumsum(rng.normal(size=4000)))
    assert adf_p(rw) > 0.05
    assert not is_stationary(rw)

def test_detects_white_noise():
    rng = np.random.default_rng(0)
    wn = pd.Series(rng.normal(size=4000))
    assert adf_p(wn) < 0.01
    assert is_stationary(wn)

def test_transform_returns_reduce_drift():
    px = pd.Series(np.linspace(100, 500, 4000))
    assert abs(adf_p(transform(px, "log_ret"))) < 0.05
    assert adf_p(px) > 0.05

def test_frac_diff_monotone_in_d():
    rng = np.random.default_rng(1)
    s = pd.Series(np.cumsum(rng.normal(size=2000)))
    assert frac_diff(s, 0.2).std() > frac_diff(s, 0.8).std()

def test_frac_diff_stationarises_at_reasonable_d():
    rng = np.random.default_rng(1)
    s = pd.Series(np.cumsum(rng.normal(size=3000)))
    assert is_stationary(frac_diff(s, 0.5))
```

- [ ] **Step 2: Run to confirm failure**

- [ ] **Step 3: Implement `stationarity.py`**

```python
from statsmodels.tsa.stattools import adfuller, kpss

def adf_p(s, maxlag: int = 20) -> float:
def kpss_p(s, regression: str = "c", nlags: str = "auto") -> float:

def is_stationary(s, alpha: float = 0.05) -> bool:
    """Conservative: ADF rejects unit root AND KPSS fails to reject stationarity.
    Disagreement -> not stationary."""

TRANSFORMS = {
    "none":       lambda s: s,
    "diff":       lambda s: s.diff(),
    "log_ret":    lambda s: np.log(s / s.shift(1)),
    "pct_change": lambda s: s.pct_change(),
    "zscore":     lambda s, w: (s - s.rolling(w).mean()) / s.rolling(w).std(),
    "rank":       lambda s, w: s.rolling(w).rank(pct=True),
    "atr_norm":   lambda s, atr: s / atr.replace(0, np.nan),
}

def apply_transform(s, kind: str, window: int, atr: pd.Series | None = None) -> pd.Series

def frac_diff(s, d: float, threshold: float = 1e-5) -> pd.Series:
    """Fixed-window fractional differentiation via the binomial-weight recursion
    w_k = -w_{k-1} (d - k + 1) / k, truncated where |w_k| < threshold."""

def select_transform(s, window, atr, candidates) -> tuple[str, dict]:
    """Return the transform that first achieves stationarity while maximising
    |Spearman IC| against the primary label. Persist the choice per feature so the
    notebook reports which transform was picked and why."""

def stationarity_report(feat: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Per-feature: raw ADF p, raw KPSS p, chosen transform, transformed ADF p,
    transformed KPSS p, stationary? , IC raw, IC transformed."""
```

- [ ] **Step 4: Run tests** — PASS. Note `kpss_p` emits a FutureWarning about the critical-value interpolation; suppress it locally in the function, not globally.

- [ ] **Step 5: Commit** — `git commit -am "feat: stationarity gate with fractional differentiation"`

---

## Task 6 — Feature stability & redundancy

**Files:**
- Create: `alpharesearch/feature_stability.py`
- Test: `tests/test_stability.py`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pandas as pd
from alpharesearch.feature_stability import psi, ks_drift, vif, cluster_redundant

def test_psi_zero_for_identical():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=5000))
    assert psi(a, a) < 1e-9

def test_psi_large_for_regime_shift():
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(size=5000))
    b = pd.Series(rng.normal(loc=3, scale=2, size=5000))
    assert psi(a, b) > 0.25

def test_vif_detects_collinearity():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000)
    d = pd.DataFrame({"a": x, "b": x * 2 + 1e-9, "c": rng.normal(size=2000)})
    v = vif(d)
    assert v["a"] > 100 and v["c"] < 5

def test_cluster_picks_representative():
    rng = np.random.default_rng(0)
    x = rng.normal(size=3000)
    d = pd.DataFrame({"a": x, "b": x + rng.normal(scale=0.01, size=3000),
                      "c": rng.normal(size=3000)})
    keep, dropped = cluster_redundant(d, thresh=0.9)
    assert "b" in dropped and "c" not in dropped
```

- [ ] **Step 2: Run to confirm failure**

- [ ] **Step 3: Implement**

```python
def psi(base: pd.Series, test: pd.Series, bins: int = 20) -> float:
    """Population Stability Index on quantile bins of `base`.
    Sum over bins of (p_test - p_base) * ln(p_test / p_base).
    Empty test bin -> substitute 1e-4 to avoid inf (document this)."""

def ks_drift(base: pd.Series, test: pd.Series) -> tuple[float, float]
def vif(df: pd.DataFrame) -> pd.Series
def cluster_redundant(df, thresh: float = 0.90) -> tuple[list[str], list[str]]:
    """Hierarchical clustering on |Spearman| distance, average linkage.
    Within each cluster keep the feature with the highest |univariate IC| against
    the primary label; drop the rest. Returns (kept, dropped)."""

def fold_stability(feat, labels, folds) -> pd.DataFrame:
    """Per feature x fold: IC mean, IC std, sign-consistency rate, PSI vs fold 0.
    A feature is KEPT only if sign-consistency >= 0.6 across folds and
    max PSI < 0.25. Emit the kill list with reasons."""

def forward_fill_safety(feat: pd.DataFrame, max_gap: int = 12) -> pd.DataFrame:
    """NaNs from session gaps may be ffill'd only up to max_gap bars; beyond that
    they stay NaN. Prevents a 3-hour holiday from inheriting a stale value."""
```

- [ ] **Step 4: Run tests** — PASS.

- [ ] **Step 5: Commit** — `git commit -am "feat: PSI/KS drift and collinearity screening"`

---

## Task 7 — Regime classification & filtering

**Files:**
- Create: `alpharesearch/regime.py`
- Test: `tests/test_regime.py`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pandas as pd
from alpharesearch.regime import vol_regime, trend_regime, hmm_regime, hysteresis, transitions

def test_vol_regime_monotone():
    rng = np.random.default_rng(0)
    s = pd.Series(np.abs(rng.normal(size=5000)))
    r = vol_regime(s, win=250)
    assert r.dropna().nunique() >= 3
    # high-vol days must have higher mean input than low-vol days
    assert s[r == "vol_high"].mean() > s[r == "vol_low"].mean()

def test_hysteresis_reduces_flips():
    s = pd.Series([0,1,0,1,0,1,0,1]*100)
    assert hysteresis(s, min_dwell=3).diff().fillna(0).abs().sum() < s.diff().fillna(0).abs().sum()

def test_hmm_train_only_no_lookahead(bars):
    """States assigned to bars inside the training window must not change when
    future bars are appended."""
    ...assert np.array_equal(r1.loc[train], r2.loc[train])

def test_transition_rows_sum_to_one():
    T = transitions(pd.Series(["a","a","b","b","a","c","c","a"]*30, dtype="object"))
    assert np.allclose(T.sum(axis=1).values, 1.0)
```

- [ ] **Step 2: Run to confirm failure**

- [ ] **Step 3: Implement `regime.py`**

```python
def vol_regime(close, win: int = 276*20, thresholds=(0.30, 0.70, 0.90)) -> pd.Series
def trend_regime(close, n: int = 14) -> pd.Series        # trend_up/down/trendless
def compression_regime(df, k: int = 12) -> pd.Series     # compressed/normal/expanded
def hmm_regime(ret, abs_ret, n_states: int = 3, train_mask=None) -> pd.Series:
    """hmmlearn GaussianHMM. Fit on train_mask only, decode forward.
    Map states to labels by sorting on mean(abs_ret) -> low/mid/high vol state,
    so state numbering is stable across folds (critical — raw HMM state ids are
    arbitrary and would silently scramble regime-conditional IC)."""
def hysteresis(labels: pd.Series, min_dwell: int = 12) -> pd.Series:
    """Hold a label for at least min_dwell bars. Removes regime whipsaw."""
def transitions(labels) -> pd.DataFrame                  # row-stochastic matrix
def regime_report(df, labels, feats) -> pd.DataFrame:
    """Per regime x feature: n_bars, mean forward return, IC, IC t-stat.
    The conditional-IC heatmap data."""
def marginal_filter_value(feats, labels, regimes, signal) -> pd.DataFrame:
    """Ablation: score with regime gate vs without, same bars. Report
    IC_gain, hit_rate_gain, sharpe_gain, and bars_retained."""
```

**Parallelisation note:** `hmm_regime` per fold and `regime_report` per feature are independent. Run these as concurrent background processes via `multiprocessing` inside the cache-building script, not inside the notebook kernel.

**Report hook (§10):** each of the three rule-based axes is also drawn as a rolling dual-panel chart in report §10 — realised vol with the 30/70/90 `vol_regime` percentile bands shaded, the ADX-gated EMA-slope `trend_regime` over an ADX-vs-threshold panel, and the `session_regime` clock over a zoomed recent window — so the reader sees each regime *through time*, not just its occupancy. The bands are derived from the same labels the conditional tests gate on (see Task 13).

- [ ] **Step 4: Run tests** — PASS.

- [ ] **Step 5: Commit** — `git commit -am "feat: regime taxonomy with HMM, hysteresis, ablation"`

---

## Task 8 — Signal synthesis & thresholding

**Files:**
- Create: `alpharesearch/signals.py`
- Test: `tests/test_signals.py`

- [ ] **Step 1: Write the failing tests**

```python
import numpy as np, pandas as pd
from alpharesearch.signals import zscore_causal, curve_threshold, hysteresis_band, \
                                 combine_ic_weighted, vol_target

def test_zscore_causal_no_lookahead():
    rng = np.random.default_rng(0)
    s = pd.Series(np.r_[rng.normal(size=2000), rng.normal(loc=50, size=500)])
    z = zscore_causal(s, 100)
    assert abs(z.iloc[1500]) < 10
    # mutating the tail must not move earlier values
    s2 = s.copy(); s2.iloc[1900:] = 999
    assert np.allclose(z.iloc[:1900].dropna(), zscore_causal(s2,100).iloc[:1900].dropna())

def test_curve_threshold_picks_positive_ev_knee():
    # synthetic: signal perfectly predicts return above the 80th percentile
    rng = np.random.default_rng(0)
    sig = pd.Series(rng.normal(size=8000))
    lab = pd.Series(np.where(sig > sig.quantile(0.8), 0.002, 0.0) + rng.normal(scale=1e-4, size=8000))
    th, tbl = curve_threshold(sig, lab, cost=0.0005)
    assert th >= sig.quantile(0.7)
    assert (tbl.loc[tbl["signal"] >= th, "ev_net"].mean() > 0)

def test_hysteresis_band_fewer_entries():
    rng = np.random.default_rng(0)
    s = pd.Series(rng.normal(size=6000))
    plain = (s > 0.5).astype(int)
    hyst  = hysteresis_band(s, enter=1.0, exit_=0.0)
    assert ((plain.diff() != 0).sum()) >= ((hyst.diff() != 0).sum())

def test_ic_weights_sum_to_one():
    w = combine_ic_weighted(pd.Series({"a": 0.1, "b": -0.2, "c": 0.05}))
    assert np.isclose(np.abs(w).sum(), 1.0)

def test_vol_target_scales_inverse():
    ret = pd.Series([0.001]*200)
    lowv  = pd.Series([0.0005]*200)
    highv = pd.Series([0.005]*200)
    assert vol_target(ret, lowv, target=0.001).iloc[-1] > vol_target(ret, highv, 0.001).iloc[-1]
```

- [ ] **Step 2: Run to confirm failure**

- [ ] **Step 3: Implement `signals.py`**

```python
def winsorize(s, p: float = 0.01) -> pd.Series           # causal rolling quantiles only
def zscore_causal(s, win: int) -> pd.Series
def rank_norm(s, win: int) -> pd.Series                  # rolling percentile, no full-sample rank

def curve_threshold(sig, label, cost: float, q-grid: np.ndarray = None) -> tuple[float, pd.DataFrame]:
    """E[forward return | signal percentile] curve. Sweep percentile thresholds,
    subtract `cost`, return the knee: the LOWEST threshold whose net conditional EV
    is positive AND whose bootstrap 95% CI excludes zero. Returns the table so the
    notebook plots it rather than asserting a z-cut."""

def hysteresis_band(sig, enter: float, exit_: float, side="long") -> pd.Series:
def hysteresis_band_dual(sig, enter_lo, exit_lo, enter_hi, exit_hi) -> pd.Series:
    """Long/short state machine; state only changes when the threshold is crossed in
    the exiting direction, which is what suppresses whipsaw turnover."""

def combine_ic_weighted(ic: pd.Series) -> pd.Series      # sign-preserving L1 normalisation
def combine_orthogonal(feats: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Sequential Gram-Schmidt on the demeaned feature matrix; each subsequent
    alpha is the residual after removing exposure to the earlier ones."""

def vol_target(position, realized_vol, target: float, cap: float = 1.0) -> pd.Series
def make_signal(feats, labels, spec: dict) -> pd.DataFrame:
    """spec = {family, feature(s), transform, horizon, regime_gate, threshold}
    -> DataFrame[raw_score, position, position_net_of_flat]"""
def apply_intraday_flat(position, bar_from_end, flat_buffer: int) -> pd.Series:
    """Zero out the final `flat_buffer` bars' entries and force-close after."""
```

- [ ] **Step 4: Run tests** — PASS.

- [ ] **Step 5: Commit** — `git commit -am "feat: threshold calibration, hysteresis, synthesis, sizing"`

---

## Task 9 — Evaluation core: IC, decay, purged WF, DSR

**Files:**
- Create: `alpharesearch/evaluation.py`
- Test: `tests/test_evaluation.py`

- [ ] **Step 1: Write the failing tests — including a synthetic edge the module must find, and a placebo it must reject**

```python
import numpy as np, pandas as pd
from alpharesearch.evaluation import ic_series, nw_tstat, decay_curve, \
    purged_walk_forward, sharpe, deflated_sharpe

def test_ic_finds_planted_signal():
    rng = np.random.default_rng(7)
    x = pd.Series(rng.normal(size=20000))
    y = x * 0.01 + pd.Series(rng.normal(size=20000))
    assert ic_series(x, y).mean() > 0.3

def test_ic_rejects_pure_noise():
    rng = np.random.default_rng(7)
    x = pd.Series(rng.normal(size=20000)); y = pd.Series(rng.normal(size=20000))
    s = ic_series(x, y)
    assert abs(s.mean()) < 0.02
    assert abs(nw_tstat(s)) < 3

def test_nw_tstat_smaller_than_naive_under_autocorr():
    rng = np.random.default_rng(3)
    e = pd.Series(np.convolve(rng.normal(size=30000), np.ones(20)/20, "same"))
    naive = e.mean() / (e.std() / np.sqrt(len(e)))
    assert abs(nw_tstat(e, lags=20)) < abs(naive)

def test_purged_no_overlap():
    folds = list(purged_walk_forward(np.arange(1000), n_folds=5, purge=12, embargo=24,
                                     min_train=200))
    for tr, te in folds:
        assert tr.max() + purge + embargo < te.min() or tr.max() < te.min()
        assert set(tr).isdisjoint(te)

def test_purged_labels_never_in_test():
    """A training label must not peek into the test window."""
    ...

def test_sharpe_scaling():
    r = pd.Series([0.0001]*2000)
    assert sharpe(r, annual_bars=276*252) > 0

def test_dsr_penalises_trials():
    z = pd.Series([0.0002]*5000)
    s = sharpe(z)
    assert deflated_sharpe(s, len(z), 276*252, n_trials=10) \
        > deflated_sharpe(s, len(z), 276*252, n_trials=1000)
```

- [ ] **Step 2: Run to confirm failure**

- [ ] **Step 3: Implement `evaluation.py`** (part 1 of 2)

```python
def ic_series(x: pd.Series, y: pd.Series, window: int = 2000, step: int = 250) -> pd.Series:
    """Rolling Spearman IC. NaN-pairwise-dropped. Window default 2000 bars (~7 days)."""

def nw_tstat(s: pd.Series, lags: int = None) -> float:
    """Newey-West HAC t-statistic of the mean, lags = floor(4*(n/100)^(2/9))."""

def decay_curve(sig, labels_by_horizon, max_lag: int = 20) -> pd.DataFrame:
    """Rows = entry lag (bars after signal timestamp before entry),
    cols = horizon. Cell = IC. Reveals both decay and how fast the edge dies."""

def sharpe(returns, annual_bars: int = 276*252, rf=0.0) -> float
def sortino(returns, annual_bars=276*252) -> float
def max_drawdown(equity: pd.Series) -> tuple[float, pd.Timestamp, pd.Timestamp]

def purged_walk_forward(index, n_folds, purge, embargo, min_train, expanding=True):
    """Yield (train_positions, test_positions). Splits on TRADING-DAY boundaries,
    not raw bar count, so a fold never starts mid-session. Purge removes the last
    `purge` bars of train adjacent to test; embargo removes `embargo` bars after."""

def deflated_sharpe(sr, n_obs, annual_bars, n_trials, skew=0.0, kurt=3.0) -> float:
    """Bailey & Lopez de Prado DSR.
    SR0 = sqrt(V[sr]) * ((1-EulerGamma) * Zinv(1 - 1/N) + EulerGamma * Zinv(1 - 1/(N*log 2)))
    DSR = Phi( (sr - SR0) * sqrt(n_obs - 1) / sqrt(1 - skew*sr + (kurt-1)/4 * sr^2) )
    where sr is per-bar (non-annualised) and V[sr] = (1 - skew*sr + (kurt-1)/4*sr^2)/(n_obs-1).
    Return the probability that the true SR exceeds zero after N trials."""
```

- [ ] **Step 4: Commit** — `git commit -am "feat: IC, Newey-West, decay, purged WF, deflated Sharpe"`

---

## Task 10 — Backtester, crowding proxies, cache builder

**Files:**
- Modify: `alpharesearch/evaluation.py` (append)
- Create: `scripts/build_cache.py`
- Test: extend `tests/test_evaluation.py`

- [ ] **Step 1: Write the failing tests**

```python
def test_backtest_zero_cost_matches_handcalc():
    """With cost=0, a known position path must produce exactly the summed returns."""
    pos = pd.Series([0,1,1,0,-1], dtype=float)
    px  = pd.Series([100.,101.,102.,103.,102.])
    r = backtest(pos, px, cost_per_side=0.0, entry_shift=0)
    assert np.isclose(r["pnl"].sum(), (1*1 + 1*1 + 0*(-1) + (-1)*(-1)))

def test_cost_is_charged_per_position_change():
    pos = pd.Series([0,1,1,1,0.], dtype=float); px = pd.Series([100.]*5)
    r = backtest(pos, px, cost_per_side=0.2, entry_shift=0)
    assert np.isclose(r["cost"].sum(), 0.4)          # one entry + one exit

def test_flat_at_close_leaves_no_night_exposure():
    """No bar in the first hour of day D may carry a position opened on D-1."""
    ...

def test_no_cache_rebuild_on_second_call():
    """build_cache writes parquet + a manifest; a second call is a no-op unless
    the CSV checksum changed."""
```

- [ ] **Step 2: Run to confirm failure**

- [ ] **Step 3: Implement the backtester**

```python
def backtest(position, close, cost_per_side, entry_shift=1, amount=None):
    """Bar-by-bar vectorised intraday backtest.
    - position[t] is the position HELD during bar t, decided with data <= t-1.
      Enforce by taking position.shift(entry_shift).
    - ret[t] = log(close[t]/close[t-1])
    - gross[t] = pos[t] * ret[t]
    - cost[t] = |pos[t] - pos[t-1]| * cost_per_side   (in price units, then
      normalised by price to stay return-compatible; document the units!)
    - Must not net a position across the trading-day boundary; force-close and
      reopen are two separate charges.
    Returns DataFrame[pnl_gross, cost, pnl_net, equity_gross, equity_net, pos, turnover]."""

def metrics(res, bars_per_day=276, days=None) -> dict:
    """n_trades, win_rate, avg_win, avg_loss, profit_factor, gross_sharpe,
    net_sharpe, net_sharpe_nw, max_dd, turnover_per_day, cost_drag_bps_per_day,
    best/worst day, holding-period stats."""

def capacity_stress(position, close, impact_bps_per_$m) -> pd.DataFrame:
    """Net Sharpe as a function of assumed participation."""

def crowding_proxies(feats, labels, position) -> pd.DataFrame:
    """Honest proxies, given no volume/positioning data:
    1. naive_similarity: |corr| of our net return stream vs each of ~12 textbook
       intraday rules (MA cross, RSI fade, Donchian break, Bollinger touch,
       session breakout, ...). High similarity => presumptively crowded.
    2. edge_vs_participation: net EV per trade as our trade count rises.
    3. benchmark_relative: does the signal add value over simply being long
       during the same hours? (the trend-beta control, §0.1 consequence)
    4. trend_family_degradation: IC of momentum features in the last 25% of the
       sample vs the first 75%."""
```

**Explicit disclosure required in code docstring and notebook:** true crowding measurement needs COT positioning, ETF flows, DXY, real yields, and tick-level bid/ask history. None are in this dataset. These are proxies, not crowding measurement.

```python
# scripts/build_cache.py
"""Compute features + labels + regimes once, align, persist to
data_cache/features.parquet + manifest.json (csv sha256, row count, feature list).
Runs the independent heavy blocks (HMM per fold, stationarity sweep, IC sweep)
in a ProcessPoolExecutor. Every notebook section then reads the parquet."""
```

- [ ] **Step 4: Run full suite** — `.venv/bin/python -m pytest -q` → all green.

- [ ] **Step 5: Build the cache** — `.venv/bin/python scripts/build_cache.py` → prints shape, elapsed, path.

- [ ] **Step 6: Commit** — `git commit -am "feat: cost-aware intraday backtester, crowding proxies, cache builder"`

---

## Task 11 — Notebook: Part I Structure (sections 1–5)

Notebook cells are built programmatically via a small `nbformat` builder script per part (`scripts/nb_build_part1.py` … part6), then assembled and executed. This keeps the notebook reproducible and avoids hand-editing JSON.

- **§1 Executive summary** — verdict table written *last* (see Task 16), placeholder cell retained.
- **§2 Data audit** — coverage, gap histogram, bars/day, session occupancy matrix, price + rolling-vol panel, intraday seasonality of |return| by HKT hour. State the zero-volume finding here and what it forecloses.
- **§3 Market structure & price action mechanics** — driven by `structure_summary()`: bar anatomy distribution, swing/BOS/CHoCH event counts, NR7 expansion probability, gap-fill rate, round-number reaction statistics at the $50/$100 grid, prior-day high/low breakout-vs-rejection follow-through scored as excess over a level-matched random-walk null (only the high-side breakout survives; see H11), opening-range width vs day range. **Every claim is a computed table.**
- **§4 Hypothesis catalog** — 12 falsifiable hypotheses. Table columns: `ID`, `Statement`, `Economic rationale`, `Feature(s)`, `Direction`, `Expected horizon`, `Regime predicted to matter`, `Falsification criterion`. Locked list:
  - H1 London-open continuation, H2 NY-close-of-day reversion, H3 NR7 compression → expansion breakout, H4 round-number rejection, H5 gap-fill, H6 deviation-from-VWAP mean reversion (conditional on trendless), H7 trend-following during `vol_high` only, H8 post-fix drift after LBMA, H9 day-of-week (Monday/Thursday) effects, H10 efficiency-ratio-based regime switch between H3/H6, H11 prior-day high breakout continuation - tested against a level-matched null, only the prior-day-HIGH breakout survives (excess +3.4 bps, t = 2.85, 71% follow-through), while the prior-day-LOW breakdown is wrong-signed once the at-level drift is netted and both rejections are ~noise (follow-through ≈ 0.5), H12 Asia↔NY daily-extreme see-saw (the day's high and low print in opposite sessions; session order carries direction).
- **§5 Evaluation design** — trading-day definition, entry/exit timing, label truncation, cost model, purge/embargo, the drift-confound warning and how the long/short-neutral benchmark handles it.

**Acceptance:** kernel executes with zero errors; all markdown assertions backed by a visible table or plot.

---

## Task 12 — Notebook: Part II Features (sections 6–9)

- **§6** Feature dictionary rendered from `FEATURE_SPECS`/`FAMILY`; coverage/NaN profile per feature.
- **§7** Stationarity gate — `stationarity_report()` table, count of features killed or transformed, the ADF/KPSS scatter, before/after distributions of a representative feature. Explicit: this is what prevents the +113% peak-to-trough drift (+48% net) from faking momentum alpha.
- **§8** Redundancy — correlation heatmap, clustered groups, VIF table, effective-dimensionality statement ("42 features reduce to N independent bets").
- **§9** Drift/stability — PSI vs fold-0 per feature, KS test, fold-wise IC sign-consistency, the kill list with reasons.

---

## Task 13 — Notebook: Part III Regimes (sections 10–12)

- **§10** Regime taxonomy — rule-based panels over price; HMM states, mapping rationale, per-state return/vol/range table. Also three rolling dual-panel charts, one per axis (vol with `vol_regime` 30/70/90 bands shaded, trend with the ADX-vs-cut=20 panel, session cycle over a last-15-day zoom), each shaded directly off the `regimes` labels so the picture cannot drift from the axis §12 gates on.
- **§11** Persistence — transition matrix, expected dwell time, flip counts before/after hysteresis.
- **§12** Conditional IC heatmaps (regime × feature) and `marginal_filter_value()` — which gates actually help. Regime-as-gate vs regime-as-feature ablation.

---

## Task 14 — Notebook: Part IV Signals (sections 13–17)

- **§13** Univariate IC + Newey-West t per feature per horizon; forest plot.
- **§14** Threshold calibration — E[return|percentile] curves with bootstrap CI, chosen knee, hysteresis band selection, turnover effect.
- **§15** Sizing — vol-target response, cap sensitivity.
- **§16** Multivariate — Ridge vs HistGradientBoosting on the surviving feature set; IC-weighted vs equal-weight vs orthogonalised combination.
- **§17** Purged walk-forward results — per-fold IC and net Sharpe, importance stability, cross-fold sign consistency.

---

## Task 15 — Notebook: Part V Validation (sections 18–21)

- **§18** Cost-aware intraday backtest, flat-at-close — gross/net equity, drawdown, per-session and per-regime attribution, trade histogram, verified zero overnight exposure.
- **§19** Alpha decay & crowding diagnostics — decay curve, half-life, rolling-IC trend, length sensitivity, `crowding_proxies()` table, and the explicit external-data disclosure.
- **§20** Robustness — parameter sensitivity grids (window × threshold × horizon), cost stress ×2 and ×3, subperiod stability, holiday-exclusion sensitivity.
- **§21** Deflated Sharpe using the honest `config.TRIALS` counter, plus a placebo/permuted-label control where the shuffled run must **fail** to produce a significant Sharpe. If the placebo passes, the pipeline is broken — say so.

---

## Task 16 — Notebook: Part VI Conclusions (22–24), execute, review

- **§22** Failure analysis — where it loses money: regimes, hours, cost sensitivity, the trend-beta decomposition.
- **§23** Verdict per hypothesis: supported / rejected / inconclusive, with the number that decided it. Go/no-go recommendation for a paper-trading stage.
- **§24** Limitations & required external data. Must state: (a) MGC lot granularity (integer contracts, ~\$40,600 notional each) is not modelled in the continuous `vol_target` sizing; (b) the XAUUSD spot proxy carries no futures basis/contango, so front-month **roll yield and carry are excluded** from the §0.4 per-trade cost and are out of scope for this intraday edge test; (c) margin/capital budgeting for a futures account is not modelled.
- Fill §1 with the real verdict.
- Execute: `.venv/bin/python -m nbconvert --to notebook --execute --inplace notebooks/01_alpha_research_xauusd_m5.ipynb --ExecutePreprocessor.timeout=900`
- Verify: no `error` outputs, all figures embedded, file renders.
- Dispatch `CodeReview` subagents at the three gates; fix everything flagged as blocking; re-run tests.

---

## Definition of Done

1. `.venv/bin/python -m pytest -q` fully green.
2. `test_no_future_information` passes — no leakage anywhere.
3. Notebook executes top-to-bottom with zero errors and embedded outputs.
4. Every quantitative claim in markdown traces to a printed table or plot.
5. Net-of-cost, purged walk-forward Sharpe and Deflated Sharpe both reported.
6. Long-bias/trend-beta confound explicitly quantified, not glossed.
7. §19 names the external data required for real crowding measurement.
8. A placebo test passes.

---

## References

The full bibliography lives in [`docs/references.md`](../../references.md) so it can be shared
across the plan, the notebook and the code docstrings without duplication. Each entry there is
anchored to the plan section / hypothesis / symbol it supports — random-walk baseline (§0.1),
round-number effects (H4), session effects (H1/H2/H8, §0.3), prior-day high/low breakout and
intraday-momentum effects (H11 - high-side continuation only, after the level-matched null), daily-extreme session see-saw (H12), Deflated Sharpe Ratio (§0.7/§0.8,
Task 9, §21), and the named method components (Tasks 4/5/7).

