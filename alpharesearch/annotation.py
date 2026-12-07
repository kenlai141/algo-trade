"""Hand-drawn price levels: calendar-week enumeration, the level store, the rotation.

Pure logic for the interactive annotator. No Bokeh import, so every rule below is
unit-testable without a server. Spec:
docs/superpowers/specs/2026-12-07-level-annotator-design.md
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config


class MalformedLevelsError(ValueError):
    """The levels CSV cannot be trusted.

    Callers must NOT overwrite it in that state: it may hold hours of hand annotation,
    and silently replacing it is the one unrecoverable failure this tool has.
    """


def enumerate_weeks(bars: pd.DataFrame,
                    min_days: int = config.WEEK_TRADING_DAYS) -> pd.DataFrame:
    """Calendar (Mon-Sun) weeks that printed at least `min_days` weekday sessions.

    A week is a `W-SUN` bucket of the naive HKT bar timestamps, so it runs from the
    Monday 06:00 HKT open to the following Monday's early bars. Only Monday-Friday
    dates count toward completeness: the Friday session spills into small hours
    Saturday, and those tail bars must not read as a sixth trading day.

    Returns one row per eligible week with columns
    `monday`, `week_start`, `week_end`, `n_bars`, ordered by `monday`.
    """
    ts = pd.DataFrame({"week": bars.index.to_period("W-SUN"),
                       "day": bars.index.normalize(),
                       "ts": bars.index})
    weekdays = ts[ts["ts"].dt.day_of_week <= 4]
    out = ts.groupby("week", sort=True).agg(
        week_start=("ts", "min"), week_end=("ts", "max"), n_bars=("ts", "size"))
    out["n_days"] = weekdays.groupby("week")["day"].nunique()
    out = out[out["n_days"] >= min_days]
    out["monday"] = [p.start_time for p in out.index]
    return (out.drop(columns="n_days")
               .reset_index(drop=True)
               .sort_values("monday")
               .reset_index(drop=True))


LEVEL_COLUMNS = ["week_start", "week_end", "price", "created_at"]


def _empty_levels() -> pd.DataFrame:
    return pd.DataFrame({
        "week_start": pd.Series(dtype="datetime64[ns]"),
        "week_end": pd.Series(dtype="datetime64[ns]"),
        "price": pd.Series(dtype="float64"),
        "created_at": pd.Series(dtype="datetime64[ns]"),
    })


def load_levels(path: str | Path = config.DRAWN_LEVELS_PATH) -> pd.DataFrame:
    """Read the levels CSV. An absent file means no levels yet; a damaged one is fatal.

    Damaged input raises `MalformedLevelsError` rather than being repaired, because the
    only repair available is to overwrite, and overwriting is how an afternoon of
    hand-drawn levels would get silently destroyed.
    """
    p = Path(path)
    if not p.exists():
        return _empty_levels()
    try:
        raw = pd.read_csv(p)
    except pd.errors.ParserError as exc:
        raise MalformedLevelsError(f"{p}: cannot be parsed as CSV ({exc})") from exc
    missing = [c for c in LEVEL_COLUMNS if c not in raw.columns]
    if missing:
        raise MalformedLevelsError(f"{p}: missing column(s) {missing}; refusing to overwrite")
    out = raw[LEVEL_COLUMNS].copy()
    for col in ("week_start", "week_end", "created_at"):
        out[col] = pd.to_datetime(out[col], errors="coerce")
    out["price"] = pd.to_numeric(out["price"], errors="coerce").round(config.LEVEL_PRICE_DP)
    bad = out[["week_start", "week_end", "price"]].isna().any(axis=1)
    if bad.any():
        rows = (np.flatnonzero(bad.to_numpy()) + 2).tolist()   # +2: 1-based, plus header
        raise MalformedLevelsError(
            f"{p}: unusable values on line(s) {rows}; refusing to overwrite")
    return out.reset_index(drop=True)


def _write_levels(path: str | Path, frame: pd.DataFrame) -> None:
    """Replace the CSV atomically so an interrupted write cannot truncate it."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".drawn_levels.", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="") as fh:
            frame[LEVEL_COLUMNS].to_csv(fh, index=False, lineterminator="\n")
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def _key(price) -> float:
    """The identity granularity: levels are addressed by (week_start, rounded price)."""
    return round(float(price), config.LEVEL_PRICE_DP)


def _find(frame: pd.DataFrame, week_start, price):
    if frame.empty:
        return None
    hit = frame[(frame["week_start"] == pd.Timestamp(week_start))
                & (frame["price"] == _key(price))]
    return None if hit.empty else hit.index[0]


def append_level(path, week_start, week_end, price, created_at=None) -> pd.DataFrame:
    """Add one level. Drawing the same level twice is a no-op, not a duplicate row."""
    frame = load_levels(path)
    price = _key(price)
    if not np.isfinite(price):
        raise ValueError(f"price must be finite, got {price}")
    if _find(frame, week_start, price) is not None:
        return frame
    stamp = pd.Timestamp(created_at) if created_at is not None else pd.Timestamp.now().round("s")
    row = pd.DataFrame([{"week_start": pd.Timestamp(week_start),
                         "week_end": pd.Timestamp(week_end),
                         "price": price, "created_at": stamp}])
    out = pd.concat([frame, row], ignore_index=True)
    out = out.sort_values("price").reset_index(drop=True)
    _write_levels(path, out)
    return out


def update_level(path, week_start, old_price, new_price) -> pd.DataFrame:
    """Reprice a level, addressed by (week_start, old_price).

    Dragging onto a price that already has a level collapses the two instead of
    storing the same level twice.
    """
    frame = load_levels(path)
    i = _find(frame, week_start, old_price)
    if i is None:
        raise KeyError(f"no level at {old_price} in the week starting {week_start}")
    new_price = _key(new_price)
    if not np.isfinite(new_price):
        raise ValueError(f"price must be finite, got {new_price}")
    out = frame.copy()
    j = _find(out, week_start, new_price)
    if j is not None and j != i:
        out = out.drop(index=i)
    else:
        out.loc[i, "price"] = new_price
    out = out.sort_values("price").reset_index(drop=True)
    _write_levels(path, out)
    return out


def delete_level(path, week_start, price) -> pd.DataFrame:
    """Remove one level. Deleting an already-absent level is a no-op."""
    frame = load_levels(path)
    i = _find(frame, week_start, price)
    if i is None:
        return frame
    out = frame.drop(index=i).reset_index(drop=True)
    _write_levels(path, out)
    return out


def levels_for_week(path, week_start) -> pd.DataFrame:
    """This week's levels, cheapest first."""
    frame = load_levels(path)
    sel = frame[frame["week_start"] == pd.Timestamp(week_start)]
    return sel.sort_values("price").reset_index(drop=True)


def validate_price(price, week_low, week_high,
                   pct: float = config.LEVEL_SANDBOX_PCT) -> None:
    """Raise unless `price` could plausibly be a level the user meant to mark.

    A stray click far from the printed range is a mis-click, not a support level, and
    persisting it would put a phantom row in the analysis file.
    """
    price, lo, hi = float(price), float(week_low), float(week_high)
    if not np.isfinite(price) or price <= 0:
        raise ValueError(f"price must be finite and positive, got {price}")
    pad = pct * max(hi - lo, 1e-9)
    if not (lo - pad <= price <= hi + pad):
        raise ValueError(
            f"price {price} is more than {pct:.0%} outside the week range [{lo}, {hi}]")


def load_queue(path: str | Path = config.WEEK_QUEUE_PATH,
               weeks: pd.DataFrame | None = None, rng=None) -> list[str]:
    """Weeks still to be shown, as ISO monday strings.

    Entries for weeks that are no longer in the data are dropped, so a shorter CSV
    cannot make the rotation hand out a week that does not exist. When nothing valid is
    left the queue is reshuffled, which is what makes "no repeats, then start over"
    survive a restart.
    """
    known = {m.isoformat() for m in weeks["monday"]}
    p = Path(path)
    pending: list[str] = []
    if p.exists():
        try:
            pending = json.loads(p.read_text()).get("pending", [])
        except (json.JSONDecodeError, OSError) as exc:
            raise MalformedLevelsError(f"{p}: unreadable week queue ({exc})") from exc
    pending = [m for m in pending if m in known]
    return pending if pending else _refill(p, sorted(known), rng)


def _refill(path: Path, mondays: list[str], rng=None) -> list[str]:
    return _save_queue(path, _shuffled(mondays, rng))


def _shuffled(mondays: list[str], rng=None) -> list[str]:
    # permutation over positions, not shuffle over the list: numpy can silently leave a
    # list of strings untouched.
    rng = np.random.default_rng() if rng is None else rng
    return [mondays[i] for i in rng.permutation(len(mondays))]


def _save_queue(path: str | Path, pending: list[str]) -> list[str]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps({"pending": list(pending)}, indent=1))
    return list(pending)


def next_week(path: str | Path = config.WEEK_QUEUE_PATH,
              weeks: pd.DataFrame | None = None, rng=None) -> pd.Series:
    """Pop the next week to display; reshuffle the whole rotation once it empties."""
    pending = load_queue(path, weeks, rng=rng)
    monday = pending[0]
    _save_queue(path, pending[1:])
    hit = weeks[weeks["monday"] == pd.Timestamp(monday)]
    if hit.empty:                                  # defensive: load_queue filters this out
        raise KeyError(f"week {monday} is not in the enumerated weeks")
    return hit.iloc[0]
