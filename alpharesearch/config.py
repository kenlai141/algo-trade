"""Project-wide constants. Every statistical decision lives here, never inline."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = str(ROOT / "XAUUSD_M5_HKT.csv")
CACHE_DIR = str(ROOT / "data_cache")

# ---------------------------------------------------------------- trading day
TIMEZONE = "Asia/Hong_Kong"
# A trading day runs 06:00 HKT on D through 05:55 HKT on D+1 (one NY-to-NY cycle).
# Shifting back 6h and normalising puts the whole session in one bucket.
TRADING_DAY_SHIFT = 6

# ----------------------------------------------------- sessions (spec section 0.3)
# (start, end, IANA zone). Narrow/high-priority buckets are assigned first so the
# LBMA fix windows win over the broader London buckets they overlap.
SESSIONS: dict[str, tuple[str, str, str]] = {
    "asia":      ("00:00", "08:00", "Europe/London"),
    "london_am": ("08:00", "10:30", "Europe/London"),
    "lbma_am":   ("10:30", "11:00", "Europe/London"),
    "london_pm": ("11:00", "15:00", "Europe/London"),
    "lbma_pm":   ("15:00", "15:30", "Europe/London"),
    "ny_am":     ("08:30", "11:30", "America/New_York"),
    "ny_pm":     ("11:30", "17:00", "America/New_York"),
    "late_ny":   ("17:00", "22:00", "America/New_York"),
}
SESSION_ORDER = ["asia", "london_am", "lbma_am", "london_pm", "lbma_pm",
                 "ny_am", "ny_pm", "late_ny"]

# ------------------------------------------------------------------- cost model
# Tradable instrument: COMEX MGC micro gold futures (10 troy oz/contract, tick
# $0.10/oz = $1.00/contract/tick). Per-side stack is itemised in contract dollars
# and reduced to per-price-ounce so the research pipeline stays in return space.
CONTRACT_OZ       = 10.0                            # MGC contract size (troy oz)
TICK_USD_PER_OZ   = 0.10                            # min price increment ($/oz)
TICK_VALUE_USD    = TICK_USD_PER_OZ * CONTRACT_OZ   # $1.00 per contract per tick

COMMISSION_USD    = 0.41    # broker commission, per contract per side (retail discount)
EXCHANGE_FEE_USD  = 0.47    # CME/Globex fee, per contract per side
NFA_FEE_USD       = 0.02    # NFA assessable fee, per side
SLIPPAGE_TICKS    = 1       # adverse ticks filled against us, per side
SLIPPAGE_USD      = SLIPPAGE_TICKS * TICK_VALUE_USD  # $1.00 per side

COST_PER_SIDE_CONTRACT  = COMMISSION_USD + EXCHANGE_FEE_USD + NFA_FEE_USD + SLIPPAGE_USD  # $1.90
COST_ROUNDTURN_CONTRACT = 2 * COST_PER_SIDE_CONTRACT                                       # $3.80

# Per-ounce (price-unit) equivalents -> backtest/eval stay in return-space (unchanged).
COST_PER_SIDE    = COST_PER_SIDE_CONTRACT  / CONTRACT_OZ   # $0.19 / oz
COST_ROUNDTURN   = COST_ROUNDTURN_CONTRACT / CONTRACT_OZ   # $0.38 / oz
COST_STRESS_MULT = 2.0

# ---------------------------------------------------------------------- horizons
# Keyed by name, valued in 5-minute bars.
HORIZONS: dict[str, int] = {"5m": 1, "10m": 2, "15m": 3, "30m": 6, "60m": 12}
PRIMARY_HORIZON = "15m"
MAX_HORIZON_BARS = max(HORIZONS.values())

# ---------------------------------------------------------------------- labels
# Normaliser for the supervised label: data.make_labels divides the forward open->open
# dollar difference by ATR(LABEL_ATR_N) frozen one bar before the signal bar
# (data.label_scale). MGC P&L is additive in $/oz against a fixed dollar cost stack, but
# a raw $ difference grows ~3x in scale as the price level doubles across the sample; the
# ATR divide keeps the target scale stationary without a rolling-sample-sigma leak, and
# the one-bar shift keeps the normaliser knowable at decision time. See
# notebooks/10_stationarity_demo.ipynb sections C-E for the measurement.
LABEL_ATR_N = 14

# ------------------------------------------------------------------ intraday rule
# Nothing is HELD over the last 6 bars (30 min) of a day: `backtest` forces the position
# level to zero there, so this is both a no-new-entries rule and an early exit. Enforcing
# the level rather than the entry is what makes the same-day-flat mandate hold for a
# position that was already open when the buffer started.
FLAT_BUFFER_BARS = 6

# ---------------------------------------------------------------- validation
N_FOLDS = 6
MIN_TRAIN_DAYS = 90        # first fold starts after 90 trading days
PURGE_BARS = MAX_HORIZON_BARS   # 12 > longest horizon, kills label overlap
EMBARGO_BARS = 24          # 2 hours against slow-varying feature leakage
IC_WINDOW = 2000           # ~7 trading days of 5-min bars
IC_STEP = 250

# ---------------------------------------------------------------- normalisation
WINSOR_PCT = 0.01
ZSCORE_WINDOW = 276 * 5    # one trading week of 5-min bars
RANK_WINDOW = 276 * 5
MAX_NAN_FFILL = 12         # do not carry a stale value across a long holiday

# ---------------------------------------------------------------- scaling
BARS_PER_DAY = 276
BARS_PER_YEAR = BARS_PER_DAY * 252
SHARPE_ANNUAL_BARS = BARS_PER_YEAR

# Incremented by the notebook each time a distinct configuration is scored, so the
# Deflated Sharpe Ratio is computed against the honest number of trials.
TRIALS = 0

# ------------------------------------------------------------------- modelling
REGIME_VOL_PERCENTILES = (0.30, 0.70, 0.90)
HMM_STATES = 3
HMM_MIN_DWELL = 12
REDUNDANCY_THRESH = 0.90
STABILITY_MIN_SIGN_CONSISTENCY = 0.60
STABILITY_MAX_PSI = 0.25

VOL_TARGET_PER_BAR = 0.0005    # scale positions so per-bar risk is constant
SIZE_CAP = 1.0

# ---- order-based (path-aware) backtest defaults, spec 2026-11-30 section 5.3 ----
# Defaults live here rather than in the function signature so the report can sweep
# stop/target geometry as a named, logged set of trials that increments config.TRIALS
# honestly for the Deflated Sharpe.
ORDER_STOP_ATR      = 1.0    # default stop distance, in ATR units
ORDER_TARGET_ATR    = 2.0    # default target distance, in ATR units (~2R)
ORDER_MAX_HOLD_BARS = 24     # 2h ceiling; still subject to flat-at-close
BREAKOUT_TRIGGER    = "prev_high"   # documents the H11 level source

# ------------------------------------------------------- interactive level annotator
# See docs/superpowers/specs/2026-12-07-level-annotator-design.md
ANNOTATIONS_DIR = str(ROOT / "annotations")
DRAWN_LEVELS_PATH = str(ROOT / "annotations" / "drawn_levels.csv")
WEEK_QUEUE_PATH = str(ROOT / "annotations" / "week_queue.json")
# A week enters the random rotation only if all five Mon-Fri dates printed bars.
WEEK_TRADING_DAYS = 5
# Stored precision, and the identity granularity: (week_start, price) names a level.
LEVEL_PRICE_DP = 3
LEVEL_SANDBOX_PCT = 0.10     # a click further than this fraction of the week range is a typo
DELETE_TOL_PCT = 0.004       # a click within this fraction of a level deletes it
# A level is a hairline, so a press counts as a grab within this many pixels of it.
LEVEL_GRAB_TOL_PX = 6

# ---------------------------------------------------------- manual backtest replay
# See docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md
MANUAL_DIR = str(ROOT / "manual_backtest")
MANUAL_TRADES_PATH = str(ROOT / "manual_backtest" / "trades.csv")     # tracked
MANUAL_SESSION_PATH = str(ROOT / "manual_backtest" / "session.json")  # git-ignored
MANUAL_INDICATORS_PATH = str(ROOT / "manual_backtest" / "indicators.json")  # git-ignored
MANUAL_COST_DEFAULT = COST_PER_SIDE   # $0.19 / oz / side (COMEX MGC), editable per session
MANUAL_LOOKBACK_BARS = 160            # bars the fitted view holds as you step (display only)
# Bars of history drawn before the start time. Purely display: a fill always happens at the
# cursor, which never sits before the start, so showing the past leaks nothing and the session
# does not open on a single candle.
MANUAL_WARMUP_BARS = 300
# tf label -> pandas resample rule passed to data.aggregate(); None keeps the raw M5 frame.
MANUAL_TIMEFRAMES = {"5m": None, "15m": "15min", "1h": "1h", "1d": "1D"}
# Reasons a manual trade can close.
MANUAL_EXIT_REASONS = ("manual", "flip", "session_end", "end_of_data")
