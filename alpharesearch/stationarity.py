"""Stationarity testing and causal transforms.

Why this gate exists: XAUUSD rose ~113% over this sample. A feature that carries a
unit root (any price-level series, any cumulative sum) will show a large in-sample
correlation with a trending label purely because both drift upward. That is trend
beta, not alpha. Nothing should reach a model before this check has run on it.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from statsmodels.tsa.stattools import adfuller, kpss

from . import config


def _clean(s: pd.Series) -> np.ndarray:
    """statsmodels raises MissingDataError on inf, and dropna() alone does not remove
    it. Every entry point to a test must funnel through here."""
    return pd.Series(s).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(dtype=float)


def _condition(x: np.ndarray) -> np.ndarray:
    """ADF and KPSS statistics are invariant to scaling the series (every coefficient
    and residual scales together, and both statistics are ratios of squared scale), but
    statsmodels' internal autolag arithmetic is not: a feature whose magnitudes span
    many orders can produce an infinite lag count and raise OverflowError. Rescaling is
    therefore free in the statistic and expensive to skip."""
    scale = float(np.max(np.abs(x))) if x.size else 0.0
    if not np.isfinite(scale) or scale == 0.0:
        return x
    return x / scale


def adf_p(s: pd.Series, maxlag: int = 20) -> float:
    """Augmented Dickey-Fuller p-value for the unit-root null."""
    x = _condition(_clean(s))
    if len(x) < 100 or np.allclose(x, x[0]):
        return 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return float(adfuller(x, maxlag=min(maxlag, len(x) // 5), autolag="AIC")[1])
        except (ValueError, OverflowError):
            # unable to demonstrate a unit-root rejection -> conservative verdict
            return 1.0


def kpss_p(s: pd.Series, regression: str = "c", nlags: str = "auto") -> float:
    """KPSS p-value. Null is trend stationarity, so a HIGH p-value is the pass."""
    x = _condition(_clean(s))
    if len(x) < 100 or np.allclose(x, x[0]):
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            return float(kpss(x, regression=regression, nlags=nlags)[1])
        except (ValueError, OverflowError):   # nlags exceeds the sample
            return 0.0


def is_stationary(s: pd.Series, alpha: float = 0.05) -> bool:
    """Conservative conjunction: ADF must reject the unit root AND KPSS must fail to
    reject stationarity. When the two disagree the series is treated as
    non-stationary, because a false 'stationary' verdict is what produces a
    spurious trending alpha."""
    x = pd.Series(_clean(s))
    if len(x) < 200:
        return False
    return adf_p(x) < alpha and kpss_p(x) > alpha


# ------------------------------------------------------------------ transforms
def _zscore(s: pd.Series, window: int) -> pd.Series:
    m = s.rolling(window, min_periods=window).mean()
    sd = s.rolling(window, min_periods=window).std()
    return (s - m) / sd.replace(0, np.nan)


def _rank(s: pd.Series, window: int) -> pd.Series:
    return s.rolling(window, min_periods=window).rank(pct=True)


def _atr_norm(s: pd.Series, atr: pd.Series | None) -> pd.Series:
    if atr is None:
        return s
    return s / atr.replace(0, np.nan)


def _log_ret(s: pd.Series) -> pd.Series:
    """log(s_t / s_{t-1}), NaN where either level is not strictly positive.
    A feature that crosses zero (an ATR-ratio, a signed distance) is not a price, and
    letting the divide produce -inf silently poisons every downstream test."""
    prev = s.shift(1)
    ok = (s > 0) & (prev > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(s / prev).where(ok)


def apply_transform(s: pd.Series, kind: str, window: int = config.ZSCORE_WINDOW,
                    atr: pd.Series | None = None) -> pd.Series:
    """Causal transforms only: every rolling window looks backwards."""
    if kind == "none":
        return s.copy()
    if kind == "diff":
        return s.diff()
    if kind == "log_ret":
        return _log_ret(s)
    if kind == "pct_change":
        return s.pct_change()
    if kind == "zscore":
        return _zscore(s, window)
    if kind == "rank":
        return _rank(s, window)
    if kind == "atr_norm":
        return _atr_norm(s, atr)
    raise ValueError(f"unknown transform {kind!r}")


TRANSFORMS = ("none", "diff", "log_ret", "pct_change", "zscore", "rank", "atr_norm")

# Transforms that divide the series by its own lag: defined only for a level series
# that is almost always positive (price, volume). A signed or zero-crossing feature
# leaves them valid on perhaps a third of bars - see select_transform's guard.
RATIO_TRANSFORMS = ("log_ret", "pct_change")

# Fraction of values a candidate transform may leave undefined and still be
# selectable; also the budget a kept feature reports in nan_pct_after.
MAX_NAN_PCT = float(getattr(config, "STATIONARITY_MAX_NAN_PCT", 0.30))

# A ratio transform is only judged if this share of the series is strictly positive.
MIN_POSITIVE_SHARE = 0.95


# ----------------------------------------------------- fractional differentiation
def frac_diff_weights(d: float, threshold: float = 1e-6, max_w: int = 4000) -> np.ndarray:
    """Binomial weights w_k = -w_{k-1} (d - k + 1) / k, w_0 = 1, truncated once they
    fall below `threshold`. Truncation is what turns the infinite filter into a
    finite convolution.

    The full vector including w_0 is returned, newest-weight-first in index order:
    w[k] multiplies x[t-k]. Dropping w_0 is the classic mistake here - it turns the
    d=1 case into a sign flip instead of a difference.
    """
    w = [1.0]
    for k in range(1, max_w):
        nxt = -w[-1] * (d - k + 1) / k
        w.append(nxt)
        if abs(nxt) < threshold:
            break
    return np.array(w)


def frac_diff(s: pd.Series, d: float, threshold: float = 1e-6,
              max_w: int = 4000) -> pd.Series:
    """Differencing of order d in [0, 1]. d=1 is a plain difference, d=0 is the
    series itself; values in between remove the unit root while retaining the long
    memory that full differencing destroys.

    out[t] = sum_k w[k] * x[t-k], so bar t only ever sees bars <= t. The convolution
    is done in the frequency domain because a 4000-tap FIR over 100k bars is 4e8
    multiply-adds, which a Python loop cannot deliver.
    """
    from scipy.signal import fftconvolve

    x = s.to_numpy(dtype=float)
    if len(x) < 2:
        return pd.Series(np.full(len(x), np.nan), index=s.index)
    w = frac_diff_weights(d, threshold, max_w)
    n = min(len(w), len(x))          # a short history carries a truncated filter
    out = fftconvolve(x, w[:n], mode="full")[:len(x)]
    res = np.full(len(x), np.nan)
    res[n - 1:] = out[n - 1:]        # refuse to emit a value with incomplete memory
    return pd.Series(res, index=s.index)


def choose_d(s: pd.Series, ds=(0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
             alpha: float = 0.05, threshold: float = 1e-4) -> tuple[float, pd.Series]:
    """Smallest d that achieves stationarity, plus the transformed series. Returns
    d=1.0 unconditionally when even full differencing does not stationarise.

    `threshold` is looser than the function default: a 1e-6 cut needs ~4000 taps, and
    demanding that much history would leave every short series untestable. Taps below
    1e-4 move the filter by less than a basis point of the level."""
    for d in ds:
        t = frac_diff(s, d, threshold)
        if t.notna().sum() < 200:
            continue
        if is_stationary(t, alpha):
            return d, t
    return 1.0, frac_diff(s, 1.0, threshold)


# ------------------------------------------------------------------- reporting
def _ic(x: pd.Series, y: pd.Series) -> float:
    m = pd.concat([x, y], axis=1).dropna()
    if len(m) < 200 or m.iloc[:, 0].nunique() < 5:
        return np.nan
    return float(spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic)


def select_transform(s: pd.Series, window: int, atr: pd.Series | None,
                     label: pd.Series,
                     candidates: tuple[str, ...] = TRANSFORMS) -> tuple[str, pd.Series, dict]:
    """Pick the transform that is stationary AND has the strongest |Spearman IC|.

    Order matters: a transform that maximises IC but leaves a unit root is exactly
    the trap this module exists to avoid, so stationarity is a filter, not a term.
    Two further filters guard the candidates themselves (fix 2026-12-06): a ratio
    transform (log_ret/pct_change) is only judged for a series that is a level in
    disguise - strictly positive on >= MIN_POSITIVE_SHARE of its bars - because on a
    signed or sparse series it survives only on fragments yet can still win on IC and
    delete most of the feature (dist_to_year_high shipped kept=True at 91% NaN); and
    no candidate may leave more than MAX_NAN_PCT of the series undefined.
    When nothing is stationary, `stationary` is reported False and the caller must
    drop the feature.
    """
    x = s.replace([np.inf, -np.inf], np.nan)
    positive_share = float((x > 0).sum() / max(int(x.notna().sum()), 1))
    rows = {}
    for kind in candidates:
        if kind == "atr_norm" and atr is None:
            continue
        if kind in RATIO_TRANSFORMS and positive_share < MIN_POSITIVE_SHARE:
            continue
        t = apply_transform(s, kind, window, atr).replace([np.inf, -np.inf], np.nan)
        if t.notna().sum() < 500:
            continue
        if float(t.isna().mean()) > MAX_NAN_PCT:
            continue
        rows[kind] = {"ic": abs(_ic(t, label)), "stationary": is_stationary(t)}
    ok = {k: v for k, v in rows.items() if v["stationary"]}
    pool = ok or rows
    if not pool:
        return "none", s, {"transform": "none", "stationary": False, "ic": np.nan}
    best = max(pool, key=lambda k: (pool[k]["ic"] if np.isfinite(pool[k]["ic"]) else -1))
    transformed = apply_transform(s, best, window, atr).replace([np.inf, -np.inf], np.nan)
    return best, transformed, {
        "transform": best, "stationary": bool(ok),
        "ic": rows[best]["ic"], "candidates": rows}


def stationarity_row(name: str, s: pd.Series, label: pd.Series,
                     atr: pd.Series | None = None,
                     window: int = config.ZSCORE_WINDOW) -> dict:
    """One feature's row of the Section 7 table.

    Exposed as a function of a single column so `scripts/build_cache.py` can fan the sweep
    out over processes. The alternative - duplicating this body in the cache builder - means
    the cached table the notebook reads and the table `stationarity_report` produces are two
    implementations of one spec, and they will drift without either raising an error.
    """
    raw_adf, raw_kpss = adf_p(s), kpss_p(s)
    raw_stat = raw_adf < 0.05 and raw_kpss > 0.05
    kind, transformed, info = select_transform(s, window, atr, label)
    return {
        "feature": name,
        "adf_p_raw": round(raw_adf, 4),
        "kpss_p_raw": round(raw_kpss, 4),
        "raw_stationary": raw_stat,
        "transform": kind,
        "adf_p_after": round(adf_p(transformed), 4),
        "kpss_p_after": round(kpss_p(transformed), 4),
        "stationary_after": bool(info.get("stationary", False)),
        "ic_raw": round(_ic(s, label), 4),
        "ic_after": round(_ic(transformed, label), 4),
        "nan_pct_after": round(float(transformed.isna().mean()), 3),
        # kept is the conjunction of "a stationary transform exists" and the row
        # honouring the NaN budget - the two flags must never disagree
        "kept": bool(info.get("stationary", False))
        and float(transformed.isna().mean()) <= MAX_NAN_PCT,
    }


def stationarity_report(feat: pd.DataFrame, label: pd.Series,
                        atr: pd.Series | None = None,
                        window: int = config.ZSCORE_WINDOW) -> pd.DataFrame:
    """Per feature: raw stationarity, chosen transform, transformed p-values and IC.

    This table is the notebook's Section 7 output. `kept` is False when no candidate
    transform could make the feature stationary.
    """
    rows = [stationarity_row(n, feat[n], label, atr, window) for n in feat.columns]
    return pd.DataFrame(rows)


def apply_selected(feat: pd.DataFrame, report: pd.DataFrame,
                   atr: pd.Series | None = None,
                   window: int = config.ZSCORE_WINDOW) -> pd.DataFrame:
    """Rebuild the feature frame using each kept feature's selected transform."""
    out = pd.DataFrame(index=feat.index)
    sel = report.set_index("feature")
    for name in feat.columns:
        if not sel.loc[name, "kept"]:
            continue
        out[name] = apply_transform(feat[name], sel.loc[name, "transform"], window, atr)
    return out.replace([np.inf, -np.inf], np.nan)
