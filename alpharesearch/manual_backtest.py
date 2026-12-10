"""Manual bar-replay backtest: a discretionary decision state machine + trade stats.

Pure logic for scripts/manual_backtest_app.py. No Bokeh import, so every rule below is
unit-testable without a server. Spec:
docs/superpowers/specs/2026-12-10-manual-backtest-replay-design.md

The one invariant: a session may read bars from its start up to the cursor and nothing
beyond, and every fill is close[cursor]. That is what makes a manual replay honest. History
before the start may be *drawn* for context (`plotted`), but it is never priced or traded.
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data import aggregate
from .evaluation import max_drawdown


class MalformedTradesError(ValueError):
    """The trades CSV cannot be trusted; callers must not overwrite it."""


def resolve_timeframe(bars: pd.DataFrame, tf: str) -> pd.DataFrame:
    rule = config.MANUAL_TIMEFRAMES[tf]
    return bars if rule is None else aggregate(bars, rule)


def resolve_start(bars: pd.DataFrame, start) -> int:
    """Positional index of the first bar at/after `start` (naive HKT wall clock)."""
    ts = pd.to_datetime(start)                       # raises ValueError on junk input
    if len(bars) == 0:
        raise ValueError("no bars to start from")
    if ts < bars.index[0] or ts > bars.index[-1]:
        raise ValueError(f"{ts} is outside the data range "
                         f"[{bars.index[0]}, {bars.index[-1]}]")
    i = int(bars.index.searchsorted(ts, side="left"))
    return min(i, len(bars) - 1)


TRADE_COLUMNS = ["session_id", "cost_per_side", "entry_ts", "exit_ts", "side",
                 "entry_px", "exit_px", "bars_held", "exit_reason",
                 "ret_gross", "cost", "ret_net", "pnl_price", "pnl_usd_1lot"]


def _make_trade(session_id, cost_per_side, side, entry_i, exit_i, bars, reason):
    """One closed round trip. Mirrors order_backtest.record's return/cost definitions."""
    entry_px = float(bars["close"].iloc[entry_i])
    exit_px = float(bars["close"].iloc[exit_i])
    ret_gross = side * float(np.log(exit_px / entry_px))
    cost = cost_per_side / entry_px + cost_per_side / exit_px
    pnl_price = side * (exit_px - entry_px)
    pnl_usd = pnl_price * config.CONTRACT_OZ - 2 * cost_per_side * config.CONTRACT_OZ
    return {"session_id": session_id, "cost_per_side": cost_per_side,
            "entry_ts": bars.index[entry_i], "exit_ts": bars.index[exit_i],
            "side": int(side), "entry_px": entry_px, "exit_px": exit_px,
            "bars_held": int(exit_i - entry_i), "exit_reason": reason,
            "ret_gross": ret_gross, "cost": cost, "ret_net": ret_gross - cost,
            "pnl_price": pnl_price, "pnl_usd_1lot": pnl_usd}


def summarize(trades) -> dict:
    """Session statistics over CLOSED trades, in the same log-return space as the studies."""
    t = pd.DataFrame(list(trades))
    if t.empty:
        return {"n_trades": 0, "win_rate": float("nan"), "net_bps": 0.0,
                "avg_trade_net_bps": float("nan"), "avg_win_bps": float("nan"),
                "avg_loss_bps": float("nan"), "profit_factor": float("nan"),
                "max_drawdown": 0.0, "total_usd_1lot": 0.0}
    net = t["ret_net"].to_numpy(float)
    wins, losses = net[net > 0], net[net <= 0]
    dd, _, _ = max_drawdown(pd.Series(np.cumsum(net))) if len(net) >= 2 else (0.0, None, None)
    bps = lambda a: float(np.mean(a) * 1e4) if a.size else float("nan")
    if losses.size == 0 or float(losses.sum()) == 0.0:
        pf = float("nan")        # no real losing trades (spec §6): avoid 0/0 and x/0
    else:
        pf = float(wins.sum()) / abs(float(losses.sum()))
    return {"n_trades": int(len(net)), "win_rate": float((net > 0).mean()),
            "net_bps": float(net.sum() * 1e4), "avg_trade_net_bps": bps(net),
            "avg_win_bps": bps(wins), "avg_loss_bps": bps(losses),
            "profit_factor": pf, "max_drawdown": float(dd),
            "total_usd_1lot": float(t["pnl_usd_1lot"].sum())}


_SIDE_OF = {"flat": 0, "long": 1, "short": -1}


class ReplaySession:
    """One discretionary replay over a bar frame. All fills are close[cursor]."""

    def __init__(self, bars, start, *, cost_per_side=None, session_id=None, tf="5m"):
        self.bars = resolve_timeframe(bars, tf)
        if len(self.bars) == 0:
            raise ValueError("empty bar frame")
        self.tf = tf
        self.cost_per_side = (float(config.MANUAL_COST_DEFAULT)
                              if cost_per_side is None else float(cost_per_side))
        self.session_id = session_id or pd.Timestamp.now().strftime("ms%Y%m%d%H%M%S%f")
        self.cursor = resolve_start(self.bars, start)
        self.start_i = self.cursor
        self.start_ts = self.bars.index[self.cursor]
        self.position = "flat"
        self.open = None            # {side, entry_i, entry_px, entry_ts}
        self.trades = []            # closed round trips this session (list[dict])
        self._undo = []             # snapshots, newest last
        self.ended = False

    # ------------------------------------------------------------- reveal
    def step(self, n: int = 1) -> bool:
        if self.ended:
            return False
        self.cursor = min(self.cursor + n, len(self.bars) - 1)
        if self.cursor >= len(self.bars) - 1:
            self.stop("end_of_data")
            return False
        return True

    @property
    def visible(self) -> pd.DataFrame:
        """The tradeable range: every bar revealed since the start, and nothing before it."""
        return self.bars.iloc[self.start_i:self.cursor + 1]

    @property
    def warm_i(self) -> int:
        """First bar drawn for context. Derived, so a resumed session needs no extra state."""
        return max(0, self.start_i - config.MANUAL_WARMUP_BARS)

    @property
    def plotted(self) -> pd.DataFrame:
        """What the chart shows: `MANUAL_WARMUP_BARS` of history, then the revealed range.

        Display only. Prices still come from `visible` and fills from `close[cursor]`, so the
        warm-up can widen the eye-test but never the tradeable set.
        """
        return self.bars.iloc[self.warm_i:self.cursor + 1]

    @property
    def close(self) -> float:
        return float(self.bars["close"].iloc[self.cursor])

    # ------------------------------------------------------------- act
    def decide(self, action: str) -> bool:
        if self.ended or action not in _SIDE_OF:
            return False
        side = _SIDE_OF[action]
        if side == _SIDE_OF[self.position]:
            return False                               # no-op: same state
        self._undo.append(self._snapshot())
        if self.open is not None:                      # close whatever is open first
            reason = "flip" if side != 0 else "manual"
            self.trades.append(_make_trade(self.session_id, self.cost_per_side,
                                 self.open["side"], self.open["entry_i"], self.cursor,
                                 self.bars, reason))
            self.open = None
            self.position = "flat"
        if side != 0:                                  # then open the requested side
            self.open = {"side": side, "entry_i": self.cursor, "entry_px": self.close,
                         "entry_ts": self.bars.index[self.cursor]}
            self.position = "long" if side > 0 else "short"
        return True

    def floating(self) -> float:
        if self.open is None:
            return 0.0
        return self.open["side"] * float(np.log(self.close / self.open["entry_px"]))

    def stats(self) -> dict:
        return summarize(self.trades)

    # --------------------------------------------------------- undo (Task 6)
    def _snapshot(self) -> dict:
        return {"position": self.position,
                "open": dict(self.open) if self.open else None,
                "n_trades": len(self.trades)}

    def _restore(self, snap: dict) -> None:
        self.position = snap["position"]
        self.open = dict(snap["open"]) if snap["open"] else None
        del self.trades[snap["n_trades"]:]

    def undo(self) -> bool:
        if not self._undo:
            return False
        self._restore(self._undo.pop())
        return True

    # ------------------------------------------------------------- stop (Task 7)
    def stop(self, reason: str = "session_end") -> None:
        if self.open is not None:
            self.trades.append(_make_trade(self.session_id, self.cost_per_side,
                                 self.open["side"], self.open["entry_i"], self.cursor,
                                 self.bars, reason))
            self.open = None
            self.position = "flat"
        self.ended = True

    # --------------------------------------------------------- resume (Task 9)
    @classmethod
    def restore(cls, bars, state, trades) -> "ReplaySession":
        """Rebuild a session from a saved cursor/open state; no undo history is kept."""
        obj = cls.__new__(cls)
        obj.bars = resolve_timeframe(bars, state["tf"])
        obj.tf = state["tf"]
        obj.cost_per_side = float(state["cost_per_side"])
        obj.session_id = state["session_id"]
        obj.cursor = int(state["cursor"])
        obj.start_i = int(state.get("start_i", state["cursor"]))
        obj.start_ts = obj.bars.index[obj.start_i]
        obj.open = dict(state["open"]) if state.get("open") else None
        obj.position = ("flat" if obj.open is None
                        else ("long" if obj.open["side"] > 0 else "short"))
        obj.trades = list(trades)
        obj._undo = []
        obj.ended = bool(state["ended"])
        return obj


# --------------------------------------------------------- trades CSV store (Task 8)
def _empty_trades() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype="object") for c in TRADE_COLUMNS})


def load_trades(path=config.MANUAL_TRADES_PATH) -> pd.DataFrame:
    """Read the trades CSV. Absent -> empty; damaged -> raise (never overwrite real work)."""
    p = Path(path)
    if not p.exists():
        return _empty_trades()
    try:
        raw = pd.read_csv(p)
    except pd.errors.ParserError as exc:
        raise MalformedTradesError(f"{p}: cannot be parsed as CSV ({exc})") from exc
    missing = [c for c in TRADE_COLUMNS if c not in raw.columns]
    if missing:
        raise MalformedTradesError(f"{p}: missing column(s) {missing}; refusing to overwrite")
    out = raw[TRADE_COLUMNS].copy()
    for col in ("entry_ts", "exit_ts"):
        out[col] = pd.to_datetime(out[col], errors="coerce")
    bad = pd.to_numeric(out["entry_px"], errors="coerce").isna() | \
        pd.to_numeric(out["exit_px"], errors="coerce").isna() | \
        pd.to_numeric(out["ret_net"], errors="coerce").isna()
    if bad.any():
        rows = (np.flatnonzero(bad.to_numpy()) + 2).tolist()     # +2: header + 1-based
        raise MalformedTradesError(f"{p}: unusable prices on line(s) {rows}; refusing to overwrite")
    return out.reset_index(drop=True)


def _write_trades(path, frame: pd.DataFrame) -> None:
    """Replace the CSV atomically so an interrupted write cannot truncate it."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=".trades.", suffix=".csv")
    try:
        with os.fdopen(fd, "w", newline="") as fh:
            frame[TRADE_COLUMNS].to_csv(fh, index=False, lineterminator="\n")
        os.replace(tmp, p)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


def replace_session_trades(path, session_id, trades) -> pd.DataFrame:
    """Persist one session's closed trades, leaving every other session's rows untouched."""
    frame = load_trades(path)
    others = frame[frame["session_id"] != session_id]
    mine = pd.DataFrame(list(trades), columns=TRADE_COLUMNS)
    if not mine.empty:
        mine["session_id"] = session_id
    out = pd.concat([others, mine], ignore_index=True)
    out = out.sort_values(["session_id", "entry_ts"]).reset_index(drop=True)
    _write_trades(path, out)
    return out


# --------------------------------------------------------- session resume state (Task 9)
def save_session(session, path=config.MANUAL_SESSION_PATH) -> dict:
    state = {"session_id": session.session_id, "tf": session.tf,
             "cost_per_side": session.cost_per_side, "cursor": int(session.cursor),
             "start_i": int(session.start_i),
             "start_ts": pd.Timestamp(session.start_ts).isoformat(),
             "open": session.open, "ended": bool(session.ended)}
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, p)
    return state


def load_session(path=config.MANUAL_SESSION_PATH):
    """The resumable state, or None if absent/unreadable. A bad cursor file never blocks
    starting a fresh session, so unlike the trades CSV this degrades silently."""
    p = Path(path)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
