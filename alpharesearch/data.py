"""Loading, trading-day alignment, session labelling, resampling and labels.

The index contract for this whole package: every frame returned by a function whose
name does NOT end in `_daily` is indexed by the raw naive DatetimeIndex of the
source CSV (HKT wall clock), one row per 5-minute bar.
"""
from __future__ import annotations

from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from . import config

HKT = ZoneInfo(config.TIMEZONE)
_ZONES = {
    "Asia/Hong_Kong": HKT,
    "America/New_York": ZoneInfo("America/New_York"),
    "Europe/London": ZoneInfo("Europe/London"),
}


def load_bars(path: str | None = None) -> pd.DataFrame:
    """Read the OHLCV CSV into a naive-HKT DatetimeIndex frame."""
    df = pd.read_csv(path or config.DATA_PATH, parse_dates=["datetime"])
    df = df.drop_duplicates("datetime").set_index("datetime").sort_index()
    df = df[["open", "high", "low", "close", "volume"]].astype("float64")
    # A bar with high < low is corrupt and would silently poison every
    # range-based feature (ATR, CLV, compression). Fail loudly instead.
    bad = df["high"] < df["low"]
    if bad.any():
        raise ValueError(f"{int(bad.sum())} bars have high < low")
    if (df[["open", "high", "low", "close"]] <= 0).any().any():
        raise ValueError("non-positive price present")
    return df


def add_trading_day(df: pd.DataFrame) -> pd.DataFrame:
    """Assign the NY-to-NY session bucket via a -6h clock shift (spec 0.2)."""
    out = df.copy()
    local = out.index.tz_localize(HKT)
    out["trading_day"] = (
        (local - pd.Timedelta(hours=config.TRADING_DAY_SHIFT)).tz_localize(None).normalize()
    )
    return out


def _to_minutes(hhmm: str) -> int:
    hh, mm = hhmm.split(":")
    return int(hh) * 60 + int(mm)


def _wallclock_minutes(index: pd.DatetimeIndex, zone: str) -> np.ndarray:
    """Minute-of-day of each bar in the named zone's local wall clock.

    Going through the IANA zone rather than hard-coding HKT offsets is deliberate:
    London 08:00 is 16:00 HKT in winter and 15:00 HKT in summer. Hard-coding would
    shift every session label by an hour for part of the sample.
    """
    conv = index.tz_localize(HKT).tz_convert(_ZONES[zone])
    return (conv.hour * 60 + conv.minute).to_numpy()


def add_sessions(df: pd.DataFrame) -> pd.DataFrame:
    """Label each bar with its session bucket.

    Buckets overlap in wall-clock terms (NY morning sits inside London afternoon),
    so assignment is by priority and the first bucket to claim a bar wins. Order:
    fix windows, then the dominant NY session, then London, then Asia. With that
    ordering the eight buckets tile all 24 London hours with no gap.
    """
    out = df.copy()
    labels = np.empty(len(out), dtype=object)
    labels[:] = "asia"  # fallback so `session` is never NaN

    priority = ["lbma_am", "lbma_pm", "ny_am", "ny_pm", "late_ny",
                "london_am", "london_pm", "asia"]
    claimed = np.zeros(len(out), dtype=bool)
    for name in priority:
        start, end, zone = config.SESSIONS[name]
        mins = _wallclock_minutes(out.index, zone)
        sm, em = _to_minutes(start), _to_minutes(end)
        hit = (mins >= sm) & (mins < em) if sm < em else (mins >= sm) | (mins < em)
        take = hit & ~claimed
        labels[take] = name
        claimed |= take

    out["session"] = labels
    out["session"] = pd.Categorical(out["session"], categories=config.SESSION_ORDER, ordered=True)
    out["hour"] = out.index.hour
    out["minute"] = out.index.minute
    out["tod_min"] = out.index.hour * 60 + out.index.minute  # HKT minute of day
    out["dow"] = out.index.weekday
    return out


def aggregate(df: pd.DataFrame, rule: str) -> pd.DataFrame:
    """Resample OHLCV. label/closed left so a bar timestamp is its window start."""
    cols = [c for c in ("open", "high", "low", "close", "volume") if c in df.columns]
    out = df[cols].resample(rule, label="left", closed="left").agg(
        open=("open", "first"), high=("high", "max"), low=("low", "min"),
        close=("close", "last"), volume=("volume", "sum"))
    return out.dropna(subset=["open"])


def bar_index(df: pd.DataFrame) -> pd.DataFrame:
    """Per-trading-day ordinals, needed for the flat-at-close rule."""
    g = df.groupby("trading_day", sort=False)
    out = pd.DataFrame(index=df.index)
    out["bar_of_day"] = g.cumcount()
    out["bars_in_day"] = g["close"].transform("size")
    out["bar_from_end"] = out["bars_in_day"] - out["bar_of_day"] - 1
    return out


def make_labels(df: pd.DataFrame, horizons: dict[str, int] | None = None) -> pd.DataFrame:
    """Forward open->open log returns, truncated at the trading-day boundary.

    Entry is at `open[t+1]` because a signal on bar t cannot be executed on bar t.
    A label whose exit crosses into the next trading day is NaN: the mandate is
    same-day open and close, so such a trade would never be>> taken.
    """
    horizons = horizons or config.HORIZONS
    day = df["trading_day"]
    entry = df["open"].shift(-1)
    out = pd.DataFrame(index=df.index)
    for name, h in horizons.items():
        exit_px = df["open"].shift(-(1 + h))
        exit_day = day.shift(-(1 + h))
        lab = np.log(exit_px / entry)
        lab[(exit_day != day) | entry.isna() | exit_px.isna()] = np.nan
        out[f"label_{name}"] = lab
    return out


def prepare(path: str | None = None) -> pd.DataFrame:
    """load -> trading_day -> sessions -> bar_index, ready for feature building."""
    df = load_bars(path)
    df = add_trading_day(df)
    df = add_sessions(df)
    return pd.concat([df, bar_index(df)], axis=1)
