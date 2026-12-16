# Data Model Reference — XAUUSD M5

Source of truth: [`alpharesearch/data.py`](../alpharesearch/data.py) and
[`alpharesearch/config.py`](../alpharesearch/config.py). This document describes the
schema those modules produce; it does not replace them. If code and this file disagree,
the code wins — update this file.

---

## 1. Index contract

Every frame returned by a function whose name does **not** end in `_daily` is indexed
by the **raw naive `DatetimeIndex`** of the source CSV — HKT (Asia/Hong_Kong) wall
clock, one row per 5-minute bar.

- Instrument: spot gold (XAUUSD)
- Bar interval: 5 minutes
- Timestamp semantics: bar **window start** (`label="left"`, `closed="left"`)
- Timezone: naive HKT. Session boundaries are converted through IANA zones, never by
  hard-coding UTC offsets (DST makes London 08:00 = 16:00 HKT in winter, 15:00 HKT in
  summer).

Source file: `XAUUSD_M5_HKT.csv` (`config.DATA_PATH`).

---

## 2. `bars` frame

Produced by [`data.prepare()`](../alpharesearch/data.py) — the pipeline
`load_bars → add_trading_day → add_sessions → bar_index`.

| Column         | Type                 | Meaning                                | Defined by        |
|----------------|----------------------|----------------------------------------|-------------------|
| `datetime`     | naive DatetimeIndex  | Bar start, HKT wall clock              | `load_bars`       |
| `open`         | float64              | Open price (entry reference)           | `load_bars`       |
| `high`         | float64              | High price                             | `load_bars`       |
| `low`          | float64              | Low price                              | `load_bars`       |
| `close`        | float64              | Close price                            | `load_bars`       |
| `volume`       | float64              | Tick volume                            | `load_bars`       |
| `trading_day`  | date                 | NY-to-NY session bucket                | `add_trading_day` |
| `session`      | Categorical(ordered) | One of 8 session buckets               | `add_sessions`    |
| `hour`         | int                  | HKT hour of day                        | `add_sessions`    |
| `minute`       | int                  | HKT minute of hour                     | `add_sessions`    |
| `tod_min`      | int                  | HKT minute of day (`hour*60 + minute`) | `add_sessions`    |
| `dow`          | int                  | Day of week, Mon=0 … Sun=6             | `add_sessions`    |
| `bar_of_day`   | int64                | Ordinal within `trading_day` (0-based) | `bar_index`       |
| `bars_in_day`  | int64                | Total bars in that `trading_day`       | `bar_index`       |
| `bar_from_end` | int64                | Bars remaining until day end           | `bar_index`       |

### Integrity rules (`load_bars`)
- Duplicate `datetime` rows are dropped, then sorted by index.
- A bar with `high < low` raises `ValueError` (would silently poison ATR / CLV /
  compression features).
- Any non-positive price in `open/high/low/close` raises `ValueError`.

---

## 3. Trading day

A trading day is **one NY-to-NY cycle**: `06:00 HKT` on day D through `05:55 HKT` on
day D+1. It is assigned by shifting the localized HKT clock back
`config.TRADING_DAY_SHIFT = 6` hours and normalizing to midnight
([`add_trading_day`](../alpharesearch/data.py)). All same-day-flat logic groups on
this column.

---

## 4. Sessions

Eight buckets, each defined as `(start, end, IANA zone)` in
[`config.SESSIONS`](../alpharesearch/config.py). Buckets overlap in wall-clock terms
(NY morning sits inside London afternoon), so assignment is **by priority — the first
bucket to claim a bar wins** ([`add_sessions`](../alpharesearch/data.py)). Narrow,
high-priority windows are claimed first so LBMA fix windows win over the broader
London buckets they overlap. With this ordering the eight buckets tile all 24 London
hours with no gap; unclaimed bars fall back to `asia`.

| Priority | Session     | Window      | Zone                          |
|----------|-------------|-------------|-------------------------------|
| 1        | `lbma_am`   | 10:30–11:00 | Europe/London                 |
| 2        | `lbma_pm`   | 15:00–15:30 | Europe/London                 |
| 3        | `ny_am`     | 08:30–11:30 | America/New_York              |
| 4        | `ny_pm`     | 11:30–17:00 | America/New_York              |
| 5        | `late_ny`   | 17:00–22:00 | America/New_York              |
| 6        | `london_am` | 08:00–10:30 | Europe/London                 |
| 7        | `london_pm` | 11:00–15:00 | Europe/London                 |
| 8        | `asia`      | 00:00–08:00 | Europe/London (also fallback) |

`session` is an **ordered** Categorical with category order given by
`config.SESSION_ORDER`:
`asia, london_am, lbma_am, london_pm, lbma_pm, ny_am, ny_pm, late_ny`.

---

## 5. `labels` frame

Produced by [`data.make_labels()`](../alpharesearch/data.py). One row per bar (same
index as `bars`), one column per horizon.

| Column      | Meaning                                                            |
|-------------|--------------------------------------------------------------------|
| `label_5m`  | Forward open→open $ difference in ATR units, 1 bar                 |
| `label_10m` | …over 2 bars                                                       |
| `label_15m` | …over 3 bars (**primary horizon**, `config.PRIMARY_HORIZON`)       |
| `label_30m` | …over 6 bars                                                       |
| `label_60m` | …over 12 bars                                                      |

Horizons (in 5-min bars) come from `config.HORIZONS`.

**Semantics & leak guards:**
- Entry is at `open[t+1]`, because a signal computed on bar `t` cannot be executed on
  bar `t`.
- Value is `(exit_open - entry_open) / atr14[t-1]` — a dollars-per-ounce difference
  normalised by `data.label_scale(df)` = `MS.atr(df, config.LABEL_ATR_N).shift(1)`.
  Not a log return: the tradable contract is COMEX MGC whose P&L is additive in $/oz
  against the fixed dollar cost stack, and the ATR divide keeps the target scale
  stationary while the price level roughly doubles across the sample
  (`notebooks/10_stationarity_demo.ipynb` §C–E carries the measurements).
- The normaliser is shifted one bar, so it is fully knowable at the decision time.
- A label whose exit crosses into the **next** trading day is set to `NaN`: the mandate
  is same-day open-and-close, so such a trade would never be taken. Also `NaN` when
  entry or exit price is unavailable, and over the first `LABEL_ATR_N + 1` bars while
  the ATR warms up.

---

## 6. Resampling

[`data.aggregate(df, rule)`](../alpharesearch/data.py) resamples OHLCV to any coarser
pandas rule (open=first, high=max, low=min, close=last, volume=sum), keeping
`label="left"`, `closed="left"`, and drops rows with no open.

---

## 7. Materialized artifacts

The cache builder [`scripts/build_cache.py`](../scripts/build_cache.py) writes these
to `config.CACHE_DIR` (`data_cache/`, **git-ignored**, regenerable). Each has a
`schemas`-style `sha256` recorded in `data_cache/manifest.json`.

| Artifact                      | Contents                                                          |
|-------------------------------|-------------------------------------------------------------------|
| `bars.parquet`                | Section 2 frame                                                   |
| `labels.parquet`              | Section 5 frame                                                   |
| `features.parquet`            | Raw causal feature frame                                          |
| `features_stationary.parquet` | Post–stationarity-gate features                                   |
| `regimes.parquet`             | vol / trend / compression / session / hmm labels + `*_h` + `*_f*` |
| `stationarity.parquet`        | ADF/KPSS gate results per feature                                 |
| `ic.parquet`                  | Information-coefficient per feature per horizon                   |
| `decay.parquet`               | Predictive-decay curves                                           |
| `fold_stability.parquet`      | Walk-forward IC stability + PSI per feature                       |
| `redundancy.parquet`          | Correlation-cluster dedup decisions                               |
| `manifest.json`               | Artifact hashes + fold metadata                                   |

---

## 8. Related config constants

For completeness, the data-driven constants downstream logic depends on
([`config.py`](../alpharesearch/config.py)):

- `TIMEZONE = "Asia/Hong_Kong"`, `TRADING_DAY_SHIFT = 6`
- `HORIZONS`, `PRIMARY_HORIZON = "15m"`, `MAX_HORIZON_BARS = 12`, `LABEL_ATR_N = 14`
  (label normaliser, §5)
- `FLAT_BUFFER_BARS = 6` — nothing held over the last 30 min of a day
- `BARS_PER_DAY = 276` — typical intraday bar count per trading day
