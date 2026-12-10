"""User-selectable chart indicators: registry, primitives, parameter validation.

Pure module - no Bokeh, no document. The app asks for an indicator by id, gets its
parameters validated, and draws what `compute` returns. Adding an indicator is one
`register()` call here; nothing in the app changes. Spec:
docs/superpowers/specs/2026-12-10-chart-indicators-design.md

Values are never stored. Everything is recomputed from the bars it is given, which is what
keeps a replay honest: an indicator cannot use a bar the replay has not revealed.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .features import rsi as _wilder_rsi

KINDS = ("overlay", "pane")
# Consumed one entry per line drawn, in the user's list order, so neither two EMAs nor two
# MACDs can start on the same colour. Six entries: a longer setup wraps.
PALETTE = ("#f2a93b", "#5b8def", "#ab47bc", "#26c6da", "#8d6e63", "#d4e157")


def ema(close: pd.Series, span: int) -> pd.Series:
    """EMA on the close, the same recursion `features` uses inline (span, adjust=False)."""
    return close.ewm(span=int(span), adjust=False).mean()


def rsi(close: pd.Series, period: int) -> pd.Series:
    """Wilder RSI, 0-100. Delegates to the feature primitive so there is one definition.

    NaN for the first `period` bars (`wilder_smooth` sets `min_periods`), and NaN throughout
    for a series with no down bars. Both are correct: the indicator has no opinion yet.
    """
    return _wilder_rsi(close, int(period))


@dataclass(frozen=True)
class Param:
    name: str
    label: str
    default: float
    lo: float
    hi: float
    integer: bool = True


@dataclass(frozen=True)
class Indicator:
    id: str
    label: str
    kind: str
    params: tuple[Param, ...]
    compute: Callable[..., dict]
    series: tuple[str, ...] = ()                    # names compute() returns, in draw order
    y_range: tuple[float, float] | None = None      # pane only; None = autoscale
    guides: tuple[float, ...] = ()                  # pane only; horizontal reference lines


INDICATORS: dict[str, Indicator] = {}


def register(ind: Indicator) -> Indicator:
    if ind.kind not in KINDS:
        raise ValueError(f"indicator {ind.id} has kind {ind.kind!r}, expected one of {KINDS}")
    if not ind.params:
        raise ValueError(f"indicator {ind.id} declares no parameters")
    INDICATORS[ind.id] = ind
    return ind


def get(ind_id: str) -> Indicator:
    try:
        return INDICATORS[ind_id]
    except KeyError:
        raise ValueError(f"no such indicator {ind_id!r}; available: "
                         f"{', '.join(sorted(INDICATORS))}") from None


def parse_params(ind: Indicator, raw: dict) -> dict:
    """Coerce user text to the values `compute` wants, or say which one is wrong.

    Missing keys take their default, so a partially typed row still works; a value outside
    the range is refused rather than silently clamped, because a clamped 5000-bar EMA is not
    what the user asked to see.
    """
    out = {}
    for p in ind.params:
        v = raw.get(p.name, p.default)
        try:
            f = float(v)
        except (TypeError, ValueError):
            raise ValueError(f"{p.name} must be a number, got {v!r}") from None
        if not np.isfinite(f):
            raise ValueError(f"{p.name} must be a finite number, got {v!r}")
        if not p.lo <= f <= p.hi:
            raise ValueError(f"{p.name} must be between {p.lo:g} and {p.hi:g}, got {f:g}")
        out[p.name] = int(round(f)) if p.integer else f
    return out


def render_frame(bars: pd.DataFrame, ind: Indicator, params: dict,
                 warm_i: int, cursor: int) -> dict:
    """Compute over `bars[:cursor+1]`, return the drawn slice at bar-centre positions.

    The split is the whole point. Computing only what is drawn would restart an EMA at the
    left edge of the window and print a visibly wrong line exactly where the user pans to
    read a level; computing only up to the cursor is what keeps a replay indicator from
    seeing a bar that has not been revealed yet. `x` is `+ 0.5` because that is the candle
    centre on the bar-position axis (see `charting.candle_data`).

    NaNs are kept rather than dropped or zero-filled: Bokeh breaks the line at a NaN, which
    is the truthful picture of an indicator that has not warmed up.
    """
    series = ind.compute(bars.iloc[:cursor + 1], **params)
    x = np.arange(warm_i, cursor + 1) + 0.5
    out = {"x": x}
    for name, s in series.items():
        out[name] = np.asarray(s.to_numpy()[warm_i:cursor + 1], dtype=float)
    return out


register(Indicator(
    id="ema", label="EMA", kind="overlay",
    params=(Param("period", "period", 200, 2, 5000),),
    compute=lambda bars, period: {"ema": ema(bars["close"], period)},
    series=("ema",)))

register(Indicator(
    id="rsi", label="RSI", kind="pane",
    params=(Param("period", "period", 14, 2, 200),),
    compute=lambda bars, period: {"rsi": rsi(bars["close"], period)},
    series=("rsi",), y_range=(0, 100), guides=(30, 70)))


def listing() -> tuple[Indicator, ...]:
    """Registry order, which is the dropdown order and the colour order.

    A function, not a module-level tuple: a constant snapshot would silently omit whatever
    gets registered next, which is the entire point of this module.
    """
    return tuple(INDICATORS.values())


class MalformedIndicatorsError(ValueError):
    """The settings file exists but cannot be understood. The app degrades to "no
    indicators" and says so; it never rewrites the file behind the user's back."""


def load_settings(path) -> list[dict]:
    """[{"id", "params"}, ...] from disk. Absent means []. Unreadable raises.

    Order is the user's order and it is preserved: it is both the draw order and the colour
    assignment, so sorting or deduplicating here would change the chart.
    """
    p = Path(path)
    if not p.exists():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        raise MalformedIndicatorsError(f"{p}: {exc}") from None
    if not isinstance(raw, list):
        raise MalformedIndicatorsError(f"{p}: expected a list, got {type(raw).__name__}")
    for k, item in enumerate(raw):
        if not isinstance(item, dict) or "id" not in item or "params" not in item \
                or not isinstance(item["params"], dict):
            raise MalformedIndicatorsError(f"{p}: entry {k} is not {{id, params}}: {item!r}")
    return [{"id": str(i["id"]), "params": dict(i["params"])} for i in raw]


def settings_payload(items: list[dict]) -> str:
    """The exact text `save_settings` writes. A caller that wants to know whether the file still
    holds what it last saw has to predict that text, so the format belongs here and not there."""
    return json.dumps(items, indent=1)


def save_settings(items: list[dict], path, expected: str | None = None) -> bool:
    """Write the list atomically; say whether the file now holds it.

    With `expected` this is a compare-and-swap: the write is refused if the file holds anything
    else. Two browser tabs share this file, and the one left open from earlier would otherwise
    destroy a setup made in the other without a word. A file that is not there is never a
    conflict - there is nothing to lose - and `expected=None` keeps the plain overwrite that the
    first save of a session makes.

    A file that cannot even be decoded counts as "not what we last saw": refusing is the only
    answer that cannot destroy something, and the caller reads it as a conflict rather than an
    exception, so one bad byte never interrupts a replay.
    """
    p = Path(path)
    if expected is not None:
        try:
            current = p.read_text(encoding="utf-8")
        except FileNotFoundError:
            current = None          # nothing to overwrite, so nothing to conflict with
        except (OSError, UnicodeDecodeError):
            return False
        if current is not None and current != expected:
            return False
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(settings_payload(items), encoding="utf-8")
    os.replace(tmp, p)
    return True


def prune(items: list[dict]) -> tuple[list[dict], list[str]]:
    """Split into (usable, dropped ids). A stale id is skipped with a note, never fatal - which
    has to cover an entry with no id to be stale about, not only a named indicator that went
    away. `load_settings` rejects those, but this is a public helper for a hand-edited file."""
    kept, dropped = [], []
    for item in items:
        ident = item.get("id")
        if ident in INDICATORS:
            kept.append(item)
        else:
            dropped.append("<no id>" if ident is None else ident)
    return kept, dropped
