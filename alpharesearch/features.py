"""Causal feature engineering for XAUUSD M5.

Two hard rules, both enforced by tests:
  1. Nothing may reference bar t+1 or later. `test_no_future_information` mutates
     only the tail of the sample and asserts every earlier value is untouched.
  2. Every produced column must be declared in SPECS and vice versa; build_features
     asserts the two sets are identical, so a feature cannot ship undocumented.

Volume is identically zero in this feed, so there is no order-flow family. The
intra-bar decomposition in `_microstructure` is the substitute, and it is strictly
weaker: it records where within the bar's range price closed, not who was buying.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, data as D
from . import market_structure as MS

# name -> (family, formula)
SPECS: dict[str, tuple[str, str]] = {
    # ---- trend
    "ema_ratio_20": ("trend", "close/EMA20 - 1"),
    "ema_ratio_50": ("trend", "close/EMA50 - 1"),
    "ema250_slope": ("trend", "(EMA250 - EMA250[-12]) / ATR14"),
    "ema_slope_20": ("trend", "(EMA20 - EMA20[-12]) / ATR14"),
    "hma_dist": ("trend", "(close - HMA50) / ATR14"),
    "supertrend_dir": ("trend", "Supertrend(10, 3.0) direction in {-1, +1}"),
    "efficiency_ratio_288": ("trend", "|close - close[-288]| / sum|diff| over 288"),
    "trend_strength_12": ("trend", "mean(sign(diff(close))) over 12 bars"),
    "adx_14_h1": ("trend", "Wilder ADX(14) on COMPLETED H1 bars only"),
    "di_gap_h1": ("trend", "+DI minus -DI on completed H1 bars"),
    # ---- momentum
    "tsm_1": ("momentum", "log(close) - log(close[-1])"),
    "tsm_12": ("momentum", "log(close) - log(close[-12])"),
    "tsm_288": ("momentum", "log(close) - log(close[-288])  (one day)"),
    "rsi_14": ("momentum", "Wilder RSI(14) - 50"),
    "macd_hist": ("momentum", "(EMA12-EMA26) - EMA9 of that, / ATR14"),
    "roc_accel": ("momentum", "tsm_12 - tsm_12[-12]"),
    "breakout_dist_h": ("momentum", "(close - max(high) over prior 288) / ATR14"),
    "breakout_dist_l": ("momentum", "(close - min(low) over prior 288) / ATR14"),
    "momentum_persistence": ("momentum", "P(up bars) - P(down bars) over 12 bars"),
    "rsi_14_delta": ("momentum", "rsi_14 - rsi_14[-12]  (RSI change over one hour; makes divergence representable)"),
    # ---- mean reversion
    "dev_day_vwap_atr": ("mean_reversion", "(close - day-anchored VWAP) / ATR14"),
    "z_close_288": ("mean_reversion", "z of close vs rolling 288-bar mean/std"),
    "z_close_144": ("mean_reversion", "z of close vs rolling 144-bar mean/std"),
    "z_typical_288": ("mean_reversion", "z of (H+L+C)/3 vs rolling 288-bar mean/std"),
    "dist_ema_20_atr": ("mean_reversion", "(close - EMA20) / ATR14"),
    "dist_ema_250_atr": ("mean_reversion", "(close - EMA250) / ATR14"),
    "bollinger_pctb_20": ("mean_reversion", "%B of 20-bar 2-sigma Bollinger band"),
    "keltner_pctb": ("mean_reversion", "%B of Keltner band EMA20 +/- 2 ATR14"),
    "dev_from_day_open_atr": ("mean_reversion", "(close - first open of trading day) / ATR14"),
    "dev_from_prev_close_atr": ("mean_reversion", "(close - last close of prior day) / ATR14"),
    "rsi_reversion": ("mean_reversion", "50 - RSI(14); positive when oversold"),
    # ---- AR structure (rolling OLS AR(2) on gap-masked log returns; see _ar_structure)
    "ar_phi_1_72":    ("mean_reversion", "AR(2) lag-1 coefficient, rolling OLS on gap-masked log returns, 72-bar window"),
    "ar_phi_2_72":    ("mean_reversion", "AR(2) lag-2 coefficient, rolling OLS on gap-masked log returns, 72-bar window"),
    "ar_innov_z_72":  ("mean_reversion", "(r_t - c - phi1*r_{t-1} - phi2*r_{t-2}) / rolling std(e), 72-bar window"),
    "ar_phi_1_144":   ("mean_reversion", "AR(2) lag-1 coefficient, rolling OLS on gap-masked log returns, 144-bar window"),
    "ar_phi_2_144":   ("mean_reversion", "AR(2) lag-2 coefficient, rolling OLS on gap-masked log returns, 144-bar window"),
    "ar_innov_z_144": ("mean_reversion", "(r_t - c - phi1*r_{t-1} - phi2*r_{t-2}) / rolling std(e), 144-bar window"),
    # ---- volatility
    "rv_12": ("volatility", "std of log returns over 12 bars"),
    "rv_288": ("volatility", "std of log returns over 288 bars (1 day)"),
    "rv_ratio": ("volatility", "rv_12 / rv_288 - vol expansion signal"),
    "vol_of_vol_288": ("volatility", "std of rv_12 over 288 bars"),
    "atr_pct": ("volatility", "ATR14 / close"),
    "parkinson_288": ("volatility", "Parkinson high-low estimator over 288 bars"),
    "garman_klass_288": ("volatility", "Garman-Klass estimator over 288 bars"),
    "range_z_288": ("volatility", "z of bar range vs rolling 288-bar mean/std"),
    "realized_skew_288": ("volatility", "rolling 288-bar skew of log returns"),
    "realized_kurt_288": ("volatility", "rolling 288-bar excess kurtosis of log returns"),
    "vol_percentile_20d": ("volatility", "percentile rank of rv_288 over 20 days"),
    "range_atr": ("volatility", "(high - low) / ATR14"),
    "gap_atr": ("volatility", "today's opening gap / median day range, known at open"),
    "gap_abs": ("volatility", "today's opening gap in USD, known at open"),
    # ---- microstructure
    "clv": ("microstructure", "(close - low) / (high - low)  [volume is zero, this is the proxy]"),
    "body_ratio": ("microstructure", "|close - open| / (high - low)"),
    "upper_wick_ratio": ("microstructure", "(high - max(open,close)) / (high - low)"),
    "lower_wick_ratio": ("microstructure", "(min(open,close) - low) / (high - low)"),
    "intra_bar_momentum": ("microstructure", "(close - open) / (high - low)"),
    "is_doji": ("microstructure", "1 if body_ratio < 0.15"),
    "is_broadening": ("microstructure", "1 if both wicks > 0.35 of range"),
    "signed_clv_sum_12": ("microstructure", "sum of 2*CLV - 1 over 12 bars"),
    "signed_clv_sum_288": ("microstructure", "sum of 2*CLV - 1 over 288 bars"),
    "clv_mean_288": ("microstructure", "mean CLV over 288 bars"),
    "wick_pressure_12": ("microstructure", "mean(lower wick - upper wick) over 12 bars"),
    "bar_dir_autocorr": ("microstructure", "lag-1 autocorr of sign(return) over 36 bars"),
    # ---- market structure
    "structure_trend": ("structure", "HH/HL = +1, LH/LL = -1 on confirmed pivots"),
    "pivot_hh": ("structure", "1 when the latest confirmed pivot pair is a higher high"),
    "pivot_ll": ("structure", "1 when the latest confirmed pivot pair is a lower low"),
    "bos_up": ("structure", "close crosses above the standing confirmed swing high"),
    "bos_down": ("structure", "close crosses below the standing confirmed swing low"),
    "choch_up": ("structure", "structure_trend flips from -1 to +1"),
    "choch_down": ("structure", "structure_trend flips from +1 to -1"),
    "bars_since_swing_high": ("structure", "age in bars of the last confirmed swing high"),
    "bars_since_swing_low": ("structure", "age in bars of the last confirmed swing low"),
    "dist_to_res_atr": ("structure", "(running max confirmed swing high - close) / ATR14"),
    "dist_to_sup_atr": ("structure", "(close - running min confirmed swing low) / ATR14"),
    "channel_width_atr": ("structure", "(resistance - support) / ATR14"),
    "is_at_round_50": ("structure", "1 if |close - nearest $50| < 0.15 ATR"),
    "is_at_round_100": ("structure", "1 if |close - nearest $100| < 0.15 ATR"),
    "dist_to_round_atr": ("structure", "(close - nearest $50) / ATR14, signed"),
    "nr_7_bars": ("structure", "1 if this bar's range is the narrowest of the last 7"),
    "inside_bar": ("structure", "1 if high < prior high and low > prior low"),
    "consecutive_inside": ("structure", "length of the current inside-bar run"),
    "squeeze": ("structure", "1 if NR7 and range percentile < 0.20"),
    "range_pctile": ("structure", "percentile rank of bar range over 20 days"),
    "or_width_atr": ("structure", "opening-range width / its 20-day mean, prior days only"),
    # ---- prior-day range levels (spec 2026-12-06 §2a/§2b)
    "dist_prev_high_atr": ("structure", "(previous trading day high - close) / ATR14"),
    "dist_prev_low_atr": ("structure", "(close - previous trading day low) / ATR14"),
    "broke_prev_high_today": ("structure", "1 once today's running high has exceeded the prior day's high; latches within the day"),
    "broke_prev_low_today": ("structure", "1 once today's running low has broken below the prior day's low; latches within the day"),
    "prev_high_break_progress": ("structure", "within-day progress (0-1) since today's first prior-day-high take-out; 0 until it happens"),
    "prev_range_atr": ("structure", "(prior day high - prior day low) / ATR14"),
    "dist_prev_high_delta": ("structure", "dist_prev_high_atr - dist_prev_high_atr[-6], same trading day only"),
    # ---- session / calendar
    "sin_tod": ("session", "sin(2pi * HKT minute of day / 1440)"),
    "cos_tod": ("session", "cos(2pi * HKT minute of day / 1440)"),
    "is_first_bar_of_day": ("session", "1 on the day's first bar"),
    "is_last_hour": ("session", "1 in the final 60 min before the flat-at-close rule"),
    "mins_to_close": ("session", "minutes to the day's scheduled 06:00 HKT boundary / 1440"),
    "mins_from_open": ("session", "bars since day open * 5 / 1440"),
    "dist_to_year_high": ("session", "close / max(prior 252 daily closes) - 1"),
}
for _s in config.SESSION_ORDER:
    SPECS[f"session_{_s}"] = ("session", f"1 when the bar falls in the {_s} bucket (DST-correct)")
for _d in range(5):
    SPECS[f"dow_{_d}"] = ("session", f"1 on weekday {_d} (0 = Monday)")

FAMILY: dict[str, str] = {k: v[0] for k, v in SPECS.items()}
FEATURE_SPECS: dict[str, str] = {k: v[1] for k, v in SPECS.items()}


# --------------------------------------------------------------- primitives
# wilder_smooth and adx live in market_structure (regime.py needs ADX without
# importing this module). Aliased here so `features.adx` keeps resolving.
wilder_smooth = MS.wilder_smooth
adx = MS.adx


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    d = close.diff()
    up = wilder_smooth(d.clip(lower=0), n)
    dn = wilder_smooth((-d).clip(lower=0), n)
    rs = up / dn.replace(0, np.nan)
    return 100 - 100 / (1 + rs)


def supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0) -> pd.Series:
    """Direction only (+1/-1). Kept as an explicit loop because the bands ratchet:
    the prior bar's values are inputs, which is what makes it causal."""
    a = MS.true_range(df).ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    hl2 = ((df["high"] + df["low"]) / 2).to_numpy()
    av = a.to_numpy()
    upper = hl2 + mult * av
    lower = hl2 - mult * av
    close = df["close"].to_numpy()
    n = len(df)
    fu = np.full(n, np.inf)
    fl = np.full(n, -np.inf)
    dir_ = np.ones(n)
    for i in range(1, n):
        prev_u, prev_l = upper[i - 1], lower[i - 1]
        fu[i] = prev_u if (prev_u < fu[i - 1] or close[i - 1] > prev_u) else fu[i - 1]
        fl[i] = prev_l if (prev_l > fl[i - 1] or close[i - 1] < prev_l) else fl[i - 1]
        if close[i] > fu[i - 1]:
            dir_[i] = 1.0
        elif close[i] < fl[i - 1]:
            dir_[i] = -1.0
        else:
            dir_[i] = dir_[i - 1]
    return pd.Series(dir_, index=df.index)


def _c2c_return(close: pd.Series) -> pd.Series:
    """Log close-to-close return with halt/weekend gap bars zeroed.

    A nominal 5-min bar can span a halt (~65 min) or a weekend (~2 days).
    A plain `log(close).diff()` at that bar therefore represents an hour or
    48 h of drift+diffusion crammed into a 5-min slot. Every rolling window
    that measures per-bar persistence, moments or coefficient stability is
    contaminated by that one outlier. Zeroing the return at gap bars keeps
    rolling `min_periods` windows filled and preserves 5-min semantics.

    Only the FEATURE-SIDE return series is masked here. Path PnL in
    order_backtest / evaluation is deliberately NOT routed through this
    helper: a position genuinely earns the halt/weekend return.

    The set of gap-flagged bars coincides with `is_first_bar_of_day` for
    the standard XAUUSD feed (daily halt aligns with the 06:00 HKT boundary),
    but this helper keys on the actual index delta so ad-hoc mid-day halts
    are also caught.
    """
    r = np.log(close).diff()
    delta = close.index.to_series().diff()
    gap = (delta > pd.Timedelta(minutes=5)).to_numpy()
    r[gap] = 0.0
    return r


def realized_vol(close: pd.Series, n: int) -> pd.Series:
    return _c2c_return(close).rolling(n, min_periods=n).std()


def _rolling_ar2(y: pd.Series, window: int
                 ) -> tuple[pd.Series, pd.Series, pd.Series]:
    """Rolling causal AR(2) fit with intercept, on `y`.

    Returns `(phi1, phi2, e)`, all indexed like y, computed from the trailing
    `window` observations ending at bar t. The innovation at t is
    `y_t - c_t - phi1*y_{t-1} - phi2*y_{t-2}`, i.e. the in-sample residual
    under the same fit; the self-reference is 1/window and negligible at
    window >= 72.

    Solved in closed form via 2x2 normal equations on rolling covariances --
    ~50x faster than calling `statsmodels.AutoReg` per bar, so a full
    130k-bar sample runs in well under a second rather than under an hour.
    Degenerate windows (constant series, near-singular X'X) return NaN
    instead of blowing up.
    """
    y1 = y.shift(1)
    y2 = y.shift(2)
    W = window
    mp = W
    my  = y.rolling(W, min_periods=mp).mean()
    my1 = y1.rolling(W, min_periods=mp).mean()
    my2 = y2.rolling(W, min_periods=mp).mean()
    # Centered covariances via E[xy] - E[x]E[y]; the 1/W factor cancels in
    # the ratio, so biased vs unbiased moment conventions give the same phi.
    cy1y1 = (y1 * y1).rolling(W, min_periods=mp).mean() - my1 * my1
    cy2y2 = (y2 * y2).rolling(W, min_periods=mp).mean() - my2 * my2
    cy1y2 = (y1 * y2).rolling(W, min_periods=mp).mean() - my1 * my2
    cy1y  = (y1 * y ).rolling(W, min_periods=mp).mean() - my1 * my
    cy2y  = (y2 * y ).rolling(W, min_periods=mp).mean() - my2 * my
    det   = cy1y1 * cy2y2 - cy1y2 * cy1y2
    scale = (cy1y1 * cy2y2).abs()
    valid = (scale > 0) & (det.abs() > 1e-12 * scale)
    with np.errstate(divide="ignore", invalid="ignore"):
        phi1 = (cy2y2 * cy1y - cy1y2 * cy2y) / det
        phi2 = (cy1y1 * cy2y - cy1y2 * cy1y) / det
    phi1 = phi1.where(valid)
    phi2 = phi2.where(valid)
    c = my - phi1 * my1 - phi2 * my2
    e = y - c - phi1 * y1 - phi2 * y2
    return phi1, phi2, e


def _daily_to_bars(df: pd.DataFrame, daily: pd.Series) -> pd.Series:
    """Map a per-trading-day value onto that day's bars. Legal only when the value
    is knowable at or before the day's first bar."""
    return df["trading_day"].map(daily)


# ------------------------------------------------------------------ families
def _trend(df: pd.DataFrame, out: pd.DataFrame) -> None:
    c = df["close"]
    a = MS.atr(df, 14).replace(0.0, np.nan)
    ema20 = c.ewm(span=20, adjust=False).mean()
    ema50 = c.ewm(span=50, adjust=False).mean()
    out["ema_ratio_20"] = c / ema20 - 1
    out["ema_ratio_50"] = c / ema50 - 1
    # 250-span EMA on the M5 close ~= one trading day; its slope (12-bar difference, in ATR
    # units) is the trend direction the near-EMA leg follows in the displacement regime study.
    ema250 = c.ewm(span=250, adjust=False).mean()
    out["ema250_slope"] = (ema250 - ema250.shift(12)) / a
    out["ema_slope_20"] = (ema20 - ema20.shift(12)) / a
    out["hma_dist"] = (c - (2 * c.ewm(span=25, adjust=False).mean()
                            - c.ewm(span=50, adjust=False).mean())) / a
    out["supertrend_dir"] = supertrend(df, 10, 3.0)
    denom = c.diff().abs().rolling(288, min_periods=288).sum()
    out["efficiency_ratio_288"] = (c - c.shift(288)).abs() / denom.replace(0, np.nan)
    out["trend_strength_12"] = np.sign(c.diff()).rolling(12, min_periods=12).mean()

    # ADX on completed hourly bars only. aggregate() stamps the window start, so
    # without shift(1) an ffilled value would expose the unfinished hour that the
    # current bar sits inside.
    h1 = D.aggregate(df, "60min")
    adx_h1 = adx(h1, 14).shift(1)
    stamp = (df.index - pd.Timedelta(hours=1)).floor("60min")
    out["adx_14_h1"] = stamp.map(adx_h1["adx"]).to_numpy()
    out["di_gap_h1"] = stamp.map(adx_h1["plus_di"] - adx_h1["minus_di"]).to_numpy()


def _momentum(df: pd.DataFrame, out: pd.DataFrame) -> None:
    c = df["close"]
    a = MS.atr(df, 14).replace(0.0, np.nan)
    # Gap-masked per-bar return: halt/weekend boundaries produce a nominal
    # 5-min bar that actually spans hours. Zeroing the return at those bars
    # keeps every rolling moment below honest (see _c2c_return docstring).
    r = _c2c_return(c)
    out["tsm_1"] = r
    out["tsm_12"] = r.rolling(12, min_periods=12).sum()
    out["tsm_288"] = r.rolling(288, min_periods=288).sum()
    out["rsi_14"] = rsi(c, 14) - 50
    e12 = c.ewm(span=12, adjust=False).mean()
    e26 = c.ewm(span=26, adjust=False).mean()
    macd = e12 - e26
    out["macd_hist"] = (macd - macd.ewm(span=9, adjust=False).mean()) / a
    out["roc_accel"] = out["tsm_12"] - out["tsm_12"].shift(12)
    hh = df["high"].rolling(288, min_periods=288).max().shift(1)
    ll = df["low"].rolling(288, min_periods=288).min().shift(1)
    out["breakout_dist_h"] = (c - hh) / a
    out["breakout_dist_l"] = (c - ll) / a
    up = (out["tsm_1"] > 0).rolling(12, min_periods=12).mean()
    out["momentum_persistence"] = up - (1 - up)
    # RSI velocity (spec §2b). The level alone cannot express divergence -- price making a
    # new high while RSI makes a lower one -- because a tree reads one row per bar and cannot
    # difference a series itself. No day mask: RSI is one continuous Wilder recursion across
    # days, so a lookback that crosses the boundary is still measuring the same indicator.
    out["rsi_14_delta"] = out["rsi_14"] - out["rsi_14"].shift(12)


def _mean_reversion(df: pd.DataFrame, out: pd.DataFrame) -> None:
    c = df["close"]
    a = MS.atr(df, 14).replace(0.0, np.nan)
    tp = (df["high"] + df["low"] + c) / 3
    grp = df.groupby("trading_day", sort=False)
    count = grp.cumcount().add(1)
    # Day-anchored VWAP. With no volume this degenerates to the time-weighted mean
    # of typical price since the day's first bar, which is still the reference level
    # intraday desks quote against.
    out["dev_day_vwap_atr"] = (c - tp.groupby(df["trading_day"], sort=False).cumsum() / count) / a

    m = c.rolling(288, min_periods=288).mean()
    s = c.rolling(288, min_periods=288).std()
    out["z_close_288"] = (c - m) / s.replace(0, np.nan)
    m1 = c.rolling(144, min_periods=144).mean()
    s1 = c.rolling(144, min_periods=144).std()
    out["z_close_144"] = (c - m1) / s1.replace(0, np.nan)
    mt = tp.rolling(288, min_periods=288).mean()
    st = tp.rolling(288, min_periods=288).std()
    out["z_typical_288"] = (tp - mt) / st.replace(0, np.nan)
    e20 = c.ewm(span=20, adjust=False).mean()
    out["dist_ema_20_atr"] = (c - e20) / a
    out["dist_ema_250_atr"] = (c - c.ewm(span=250, adjust=False).mean()) / a
    ma20 = c.rolling(20, min_periods=20).mean()
    sd20 = c.rolling(20, min_periods=20).std()
    out["bollinger_pctb_20"] = (c - (ma20 - 2 * sd20)) / (4 * sd20).replace(0, np.nan)
    kt, kb = e20 + 2 * a, e20 - 2 * a
    out["keltner_pctb"] = (c - kb) / (kt - kb).replace(0, np.nan)
    out["dev_from_day_open_atr"] = (c - grp["open"].transform("first")) / a
    out["dev_from_prev_close_atr"] = (c - grp["close"].shift(1)) / a
    out["rsi_reversion"] = 50 - out["rsi_14"]


def _ar_structure(df: pd.DataFrame, out: pd.DataFrame) -> None:
    """Rolling AR(2) on gap-masked log returns.

    Two windows so the model sees persistence at intraday (72 = 6 h) and
    half-day (144 = 12 h) horizons. `phi1 < 0` = anti-persistence (mean
    reversion); `phi1 > 0` = momentum. `phi2` captures the oscillation
    component that AR(1) misses -- together they define the local linear
    structure the price is currently obeying.

    `ar_innov_z` is the standardized residual from the same fit -- a per-bar
    "surprise" signal against the local linear model. Because _c2c_return
    zeroes halt/weekend bars, the innovation is measured against 5-min
    dynamics, not against compressed multi-hour moves.

    Closed-form estimator: see _rolling_ar2. Sub-second runtime for the full
    ~130k-bar sample on both windows.
    """
    r = _c2c_return(df["close"])
    for W in (72, 144):
        phi1, phi2, e = _rolling_ar2(r, W)
        sigma_e = e.rolling(W, min_periods=W).std().replace(0, np.nan)
        out[f"ar_phi_1_{W}"] = phi1
        out[f"ar_phi_2_{W}"] = phi2
        out[f"ar_innov_z_{W}"] = e / sigma_e


def _volatility(df: pd.DataFrame, out: pd.DataFrame) -> None:
    c, h, l = df["close"], df["high"], df["low"]
    lr = _c2c_return(c)   # halt/weekend bars contribute zero, not a mega-move
    rv12 = realized_vol(c, 12)
    rv288 = realized_vol(c, 288)
    out["rv_12"] = rv12
    out["rv_288"] = rv288
    out["rv_ratio"] = rv12 / rv288.replace(0, np.nan)
    out["vol_of_vol_288"] = rv12.rolling(288, min_periods=288).std()
    out["atr_pct"] = MS.atr(df, 14) / c
    out["parkinson_288"] = np.sqrt(
        ((np.log(h / l) ** 2).rolling(288, min_periods=288).mean()) / (4 * np.log(2.0)))
    gk = 0.5 * np.log(h / l) ** 2 - (2 * np.log(2) - 1) * np.log(c / np.sqrt(h * l)) ** 2
    out["garman_klass_288"] = np.sqrt(gk.rolling(288, min_periods=288).mean().clip(lower=0))
    rng = h - l
    out["range_z_288"] = ((rng - rng.rolling(288, min_periods=288).mean())
                          / rng.rolling(288, min_periods=288).std().replace(0, np.nan))
    out["realized_skew_288"] = lr.rolling(288, min_periods=288).skew()
    out["realized_kurt_288"] = lr.rolling(288, min_periods=288).kurt()
    out["vol_percentile_20d"] = rv288.rolling(288 * 20, min_periods=288 * 5).rank(pct=True)
    out["range_atr"] = rng / MS.atr(df, 14).replace(0.0, np.nan)
    gaps = MS.daily_gaps(df)
    out["gap_atr"] = _daily_to_bars(df, gaps["gap_atr"])
    out["gap_abs"] = _daily_to_bars(df, gaps["gap"])


def _microstructure(df: pd.DataFrame, out: pd.DataFrame) -> None:
    an = MS.bar_anatomy(df)
    out["clv"] = an["clv"]
    out["body_ratio"] = an["body_ratio"]
    out["upper_wick_ratio"] = an["upper_wick_ratio"]
    out["lower_wick_ratio"] = an["lower_wick_ratio"]
    out["intra_bar_momentum"] = an["intra_bar_momentum"]
    out["is_doji"] = an["is_doji"]
    out["is_broadening"] = an["is_broadening"]
    signed = 2 * an["clv"] - 1
    out["signed_clv_sum_12"] = signed.rolling(12, min_periods=12).sum()
    out["signed_clv_sum_288"] = signed.rolling(288, min_periods=288).sum()
    out["clv_mean_288"] = an["clv"].rolling(288, min_periods=288).mean()
    out["wick_pressure_12"] = (an["lower_wick_ratio"] - an["upper_wick_ratio"]).rolling(
        12, min_periods=12).mean()
    sign = np.sign(_c2c_return(df["close"]).to_numpy())
    out["bar_dir_autocorr"] = pd.Series(sign, index=df.index).rolling(
        36, min_periods=36).apply(lambda x: float(np.corrcoef(x[:-1], x[1:])[0, 1])
                                  if np.std(x) > 0 else 0.0, raw=True)


def _structure(df: pd.DataFrame, out: pd.DataFrame) -> None:
    k = 3
    seq = MS.market_structure_sequence(df, k)
    lv = MS.level_distances(df, k)
    rn = MS.round_number_proximity(df)
    comp = MS.range_compression(df, k=7)
    sw = MS.swings(df, k)

    out["structure_trend"] = seq["structure_trend"]
    out["pivot_hh"] = seq["pivot_hh"]
    out["pivot_ll"] = seq["pivot_ll"]
    out["bos_up"] = seq["bos_up"]
    out["bos_down"] = seq["bos_down"]
    out["choch_up"] = seq["choch_up"]
    out["choch_down"] = seq["choch_down"]
    out["bars_since_swing_high"] = sw["bars_since_swing_high"]
    out["bars_since_swing_low"] = sw["bars_since_swing_low"]
    out["dist_to_res_atr"] = lv["dist_to_res_atr"]
    out["dist_to_sup_atr"] = lv["dist_to_sup_atr"]
    out["channel_width_atr"] = lv["channel_width_atr"]
    out["is_at_round_50"] = rn["is_at_round_50"]
    out["is_at_round_100"] = rn["is_at_round_100"]
    out["dist_to_round_atr"] = rn["dist_to_round_atr"]
    out["nr_7_bars"] = comp["nr_k_bars"]
    out["inside_bar"] = comp["inside_bar"]
    out["consecutive_inside"] = comp["consecutive_inside"]
    out["squeeze"] = comp["squeeze"]
    out["range_pctile"] = comp["range_pctile"]

    # The opening range is only defined once its 30 minutes have actually printed,
    # and the ratio uses PRIOR days, so shift(1) on the daily series.
    orng = MS.opening_range(df, minutes=30)
    rel = orng["or_width"] / orng["or_width"].rolling(20, min_periods=5).mean()
    out["or_width_atr"] = _daily_to_bars(df, rel.shift(1)).where(df["bar_of_day"] >= 6)

    # ---- prior-day range levels (spec 2026-12-06 §2a/§2b) --------------------------
    # These are the levels the one supported finding in this repo trades (prior-day-high
    # break continuation). `breakout_dist_h` above is a *rolling* 288-bar extreme that
    # slides continuously; yesterday's session ceiling is a different object that resets
    # at the day boundary. Shifting the daily max/min by one day means a session can only
    # ever see the session before it -- never its own running extreme, never a future one.
    gd = df.groupby("trading_day", sort=True)
    prev_hi = _daily_to_bars(df, gd["high"].max().shift(1))
    prev_lo = _daily_to_bars(df, gd["low"].min().shift(1))
    a14 = MS.atr(df, 14).replace(0.0, np.nan)
    out["dist_prev_high_atr"] = (prev_hi - df["close"]) / a14
    out["dist_prev_low_atr"] = (df["close"] - prev_lo) / a14

    # Latching take-out flags, built from the intraday running extreme so the flag says
    # "the level has been breached at some point up to now", not "is breached on this bar".
    took_hi = (gd["high"].cummax() > prev_hi) & prev_hi.notna()
    took_lo = (gd["low"].cummin() < prev_lo) & prev_lo.notna()
    out["broke_prev_high_today"] = took_hi.astype("float64").where(prev_hi.notna())
    out["broke_prev_low_today"] = took_lo.astype("float64").where(prev_lo.notna())

    # bar_of_day is day-relative, so subtracting the moment of the FIRST take-out gives the
    # age of the break within the session. The cumsum guard matters: `.where(took_hi)` alone
    # leaves a value at every breached bar, so ffill never propagates and the age collapses
    # to 0 everywhere the level is broken. Expressed as a fraction of the day rather than a
    # raw bar count: the unnormalised age is NaN on the ~60% of bars before any break, which
    # the stationarity gate (MAX_NAN_PCT) cannot keep; 0 means "not broken yet", the latching
    # flag above separates that from "broke at the last bar", and the day's length scales
    # out so holidays and short sessions age alike.
    bod = df["bar_of_day"]
    first_hit = took_hi & (took_hi.groupby(df["trading_day"]).cumsum() == 1)
    age = bod.where(first_hit).groupby(df["trading_day"]).ffill().rsub(bod.astype("float64"))
    bars_in_day = gd["bar_of_day"].transform("max") + 1
    out["prev_high_break_progress"] = (age / bars_in_day).fillna(0.0).where(prev_hi.notna())
    out["prev_range_atr"] = (prev_hi - prev_lo) / a14

    # Speed of approach (spec §2b), differenced in USD and divided by ATR ONCE. Differencing
    # the already-normalised distance instead would put the level over two different ATRs:
    # with price ~3000 and ATR ~10, that overnight-looking term has ~100x the variance of the
    # move itself, so the column would mostly report ATR drift rather than approach speed.
    # Masked to a same-day lookback because prev_high itself resets at the day boundary.
    gap_hi = prev_hi - df["close"]
    same_day_6 = df["trading_day"].eq(df["trading_day"].shift(6))
    out["dist_prev_high_delta"] = ((gap_hi - gap_hi.shift(6)) / a14).where(same_day_6)


def _session(df: pd.DataFrame, out: pd.DataFrame) -> None:
    ang = df["tod_min"].to_numpy() / 1440.0 * 2 * np.pi
    out["sin_tod"] = np.sin(ang)
    out["cos_tod"] = np.cos(ang)
    out["is_first_bar_of_day"] = (df["bar_of_day"] == 0).astype(float)
    out["is_last_hour"] = (df["bar_from_end"] <= 12).astype(float)
    # Distance to the *scheduled* session boundary (06:00 HKT on D+1). This is
    # wall-clock knowledge available in advance, not a peek at future data, which is
    # why it is derived from trading_day rather than from bars_in_day.
    boundary = df["trading_day"].to_numpy() \
        + np.timedelta64(1, "D") + np.timedelta64(config.TRADING_DAY_SHIFT, "h")
    out["mins_to_close"] = pd.Series(
        (pd.DatetimeIndex(boundary) - df.index).total_seconds() / 60.0,
        index=df.index) / 1440.0
    out["mins_from_open"] = df["bar_of_day"] * 5 / 1440.0

    for s in config.SESSION_ORDER:
        out[f"session_{s}"] = (df["session"].astype(str) == s).astype(float)
    for d in range(5):
        out[f"dow_{d}"] = (df["dow"] == d).astype(float)

    daily = df.groupby("trading_day")["close"].last()
    out["dist_to_year_high"] = df["close"] / _daily_to_bars(
        df, daily.shift(1).rolling(252, min_periods=60).max()) - 1


_REGISTRY = [_trend, _momentum, _mean_reversion, _ar_structure,
             _volatility, _microstructure, _structure, _session]

REQUIRED_COLS = ("trading_day", "session", "tod_min", "dow", "bar_of_day", "bar_from_end")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """All declared features, index-aligned with the input frame."""
    missing_cols = [c for c in REQUIRED_COLS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"missing {missing_cols}; build the frame with data.prepare()")

    out = pd.DataFrame(index=df.index)
    for fn in _REGISTRY:
        fn(df, out)

    absent = set(SPECS) - set(out.columns)
    undeclared = set(out.columns) - set(SPECS)
    if absent:
        raise AssertionError(f"declared but not produced: {sorted(absent)}")
    if undeclared:
        raise AssertionError(f"produced but not declared in SPECS: {sorted(undeclared)}")
    return out[list(SPECS)].astype("float64")
