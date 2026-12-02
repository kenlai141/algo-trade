"""Asia prior-day breakout fade -> EMA100 path-aware event study (XAUUSD M5).

Spec: docs/superpowers/specs/2026-12-02-asia-breakout-fade-ema100-design.md

Hypothesis: during the Asia session, the first bar to CLOSE beyond the previous trading
day's high/low reverses toward a 100-period EMA of the M5 close. We fade that break
(short the up-break, long the down-break), enter at open[t+1], target the dynamic EMA100
touch, stop at the breakout bar's extreme, hold same-day-flat. Gated behind two matched
controls (non-Asia placebo C1, join-vs-fade inversion C2) per the repo's standing rule.

Returns DataFrames (not just prints) so a notebook renders the exact objects this checker
used; mirrors scripts/ema250_regime_study.py. This module owns the walker and controls; the
reusable statistics live in alpharesearch.evaluation.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from alpharesearch import config  # noqa: E402
from alpharesearch import data as D  # noqa: E402
from alpharesearch import evaluation as E  # noqa: E402
from alpharesearch import market_structure as M  # noqa: E402

EMA_SPAN = 100


def load_frames() -> pd.DataFrame:
    """The prepared bars frame (OHLC + trading_day + session + bar ordinals), read from
    cache when present else rebuilt. Deterministic and covered by the data leak tests."""
    p = Path(config.CACHE_DIR)
    if (p / "bars.parquet").exists():
        bars = pd.read_parquet(p / "bars.parquet").set_index("datetime").sort_index()
    else:
        bars = D.prepare()
    return bars


def add_prev_day_levels(bars: pd.DataFrame) -> pd.DataFrame:
    """Attach the *previous* trading day's high/low to every bar via groupby-shift. Causal:
    a day only ever sees the day before it, never its own or any future extreme."""
    out = bars.copy()
    g = out.groupby("trading_day", sort=True)
    # per-day extremes shifted by one day, then mapped back onto every bar of that day
    dh = g["high"].max().shift(1)
    dl = g["low"].min().shift(1)
    out["prev_high"] = out["trading_day"].map(dh)
    out["prev_low"] = out["trading_day"].map(dl)
    return out


def add_ema100(bars: pd.DataFrame, span: int = EMA_SPAN) -> pd.DataFrame:
    """M5 EMA of the close, span=100, adjust=False (a pure forward recursion -> causal)."""
    out = bars.copy()
    out["ema100"] = out["close"].ewm(span=span, adjust=False).mean()
    return out


def find_breakouts(bars: pd.DataFrame, session: str = "asia") -> pd.DataFrame:
    """One row per first Asia close-per-side-per-day strictly beyond the prior day's level.

    side is the FADE direction: -1 (short) after an up-break of prev_high,
    +1 (long) after a down-break of prev_low. Requires the prior level and a populated
    EMA100 (warm-up guard) and that the breakout bar is not already inside the flat window.

    Columns: day, brk_i (positional breakout bar), side (+/-1), stop_px (breakout extreme).
    """
    b = bars
    n = len(b)
    day = b["trading_day"].to_numpy()
    sess = b["session"].astype(str).to_numpy()
    h, l, c = b["high"].to_numpy(float), b["low"].to_numpy(float), b["close"].to_numpy(float)
    ph, pl = b["prev_high"].to_numpy(float), b["prev_low"].to_numpy(float)
    ema = b["ema100"].to_numpy(float)
    bfe = b["bar_from_end"].to_numpy()
    if session == "all":
        in_sess = np.ones(n, dtype=bool)
    elif session == "nonasia":
        in_sess = (sess != "asia") & (sess != "nan")
    else:
        in_sess = sess == session
    live = in_sess & np.isfinite(ph) & np.isfinite(pl) & np.isfinite(ema) \
        & (bfe >= config.FLAT_BUFFER_BARS)

    rows, seen = [], set()
    for i in range(n):
        if not live[i]:
            continue
        if c[i] > ph[i]:                                   # strict up-break -> fade short
            key = (day[i], -1)
            if key not in seen:
                seen.add(key)
                rows.append({"day": day[i], "brk_i": i, "side": -1, "stop_px": h[i]})
        elif c[i] < pl[i]:                                 # strict down-break -> fade long
            key = (day[i], +1)
            if key not in seen:
                seen.add(key)
                rows.append({"day": day[i], "brk_i": i, "side": +1, "stop_px": l[i]})
    return pd.DataFrame(rows, columns=["day", "brk_i", "side", "stop_px"])


def walk_fade_trades(bars: pd.DataFrame, breakouts: pd.DataFrame, *,
                     direction: str = "fade", cost_mult: float = 1.0) -> pd.DataFrame:
    """Resolve each trigger to one path-aware round trip. `direction` is documentary
    ('fade' is the hypothesis; the C2 inversion is fed in as flipped-side breakouts, so the
    walk rule is identical). Worst-case: the stop is checked before the target on every bar,
    so a bar spanning both books the loss. Entry at open[t+1]; never cross the day boundary;
    forced flat inside config.FLAT_BUFFER_BARS / at the last bar.

    Trade columns: brk_i, entry_i, side, entry_px, stop_px, exit_i, exit_px, exit_reason,
    ret_net, r_multiple, dist_ema_entry (ATR units, target-direction signed)."""
    if direction not in ("fade", "join"):
        raise ValueError("direction must be 'fade' or 'join'")
    b = bars
    n = len(b)
    o, h, l, c = (b[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    ema = b["ema100"].to_numpy(float)
    bfe = b["bar_from_end"].to_numpy()
    day = b["trading_day"].to_numpy()
    atr = M.atr(b, 14).to_numpy(float)
    cps = config.COST_PER_SIDE * cost_mult

    trades = []
    for r in breakouts.itertuples():
        side = float(r.side) if direction == "fade" else -float(r.side)
        bi = int(r.brk_i)
        ei = bi + 1
        if ei >= n or day[ei] != day[bi] or bfe[ei] < config.FLAT_BUFFER_BARS:
            continue                       # entry would cross the day or violate the flat rule
        fill = o[ei]
        stop = float(r.stop_px)
        if not np.isfinite(fill) or not np.isfinite(stop) or fill == stop:
            continue
        exit_i = exit_px = reason = None
        for j in range(ei, n):
            if day[j] != day[ei]:          # never carry past the trading day
                exit_i, exit_px, reason = j - 1, c[j - 1], "eod"
                break
            if side > 0:
                if l[j] <= stop:
                    exit_i, exit_px, reason = j, min(stop, o[j]), "stop"
                elif h[j] >= ema[j]:
                    exit_i, exit_px, reason = j, float(ema[j]), "target"
            else:
                if h[j] >= stop:
                    exit_i, exit_px, reason = j, max(stop, o[j]), "stop"
                elif l[j] <= ema[j]:
                    exit_i, exit_px, reason = j, float(ema[j]), "target"
            if exit_i is not None:
                break
            if bfe[j] < config.FLAT_BUFFER_BARS or bfe[j] == 0:
                exit_i, exit_px, reason = j, c[j], "flat_close"
                break
        if exit_i is None:
            exit_i, exit_px, reason = n - 1, c[n - 1], "eod"
        gross = side * float(np.log(exit_px / fill))
        cost = cps / fill + cps / exit_px
        risk = abs(fill - stop)
        r_mult = (side * (exit_px - fill) - 2 * cps) / risk if risk > 0 else np.nan
        da = (ema[ei] - fill) / atr[ei] if np.isfinite(atr[ei]) and atr[ei] > 0 else np.nan
        trades.append({"brk_i": bi, "entry_i": ei, "side": side, "entry_px": fill,
                       "stop_px": stop, "exit_i": exit_i, "exit_px": float(exit_px),
                       "exit_reason": reason, "ret_net": gross - cost, "r_multiple": r_mult,
                       "dist_ema_entry": da})
    cols = ["brk_i", "entry_i", "side", "entry_px", "stop_px", "exit_i", "exit_px",
            "exit_reason", "ret_net", "r_multiple", "dist_ema_entry"]
    return pd.DataFrame(trades, columns=cols)


def summarize(trades: pd.DataFrame, *, tag: str) -> dict:
    """Headline row: EV net of cost, hit-rate, EMA100-reach rate (the mechanism statistic),
    and mean entry distance to EMA100 (the §7 caveat guard). Empty -> n_trades=0, NaNs."""
    n = int(len(trades))
    if n == 0:
        return {"tag": tag, "n_trades": 0, "ev_net_bps": np.nan, "hit_rate": np.nan,
                "avg_r_multiple": np.nan, "ema100_reach_rate": np.nan,
                "mean_dist_to_ema100_at_entry": np.nan}
    tgt = (trades["exit_reason"] == "target")
    return {
        "tag": tag,
        "n_trades": n,
        "ev_net_bps": round(float(trades["ret_net"].mean()) * 1e4, 2),
        "hit_rate": round(float(tgt.mean()), 3),
        "avg_r_multiple": round(float(trades["r_multiple"].mean()), 3),
        "ema100_reach_rate": round(float(tgt.mean()), 3),
        "mean_dist_to_ema100_at_entry": round(float(trades["dist_ema_entry"].abs().mean()), 3),
    }


def fold_sign_consistency(bars: pd.DataFrame, trades: pd.DataFrame) -> tuple[float, int]:
    """Share of purged walk-forward folds whose EV keeps the full-sample sign. Trades are
    mapped to their entry-day; folds with too few trades (or a sample too short to split)
    are skipped and never dilute the count."""
    if trades.empty:
        return np.nan, 0
    day = bars["trading_day"].to_numpy()
    tday = pd.Series([day[int(i)] for i in trades["entry_i"]])
    overall = np.sign(float(trades["ret_net"].mean()))
    agree = folds = 0
    try:
        it = E.purged_walk_forward(bars["trading_day"])
        for f in it:
            fold_days = set(pd.Series(day)[f["test_pos"]])
            seg = trades[tday.isin(fold_days).to_numpy()]["ret_net"]
            if len(seg) < 5:
                continue
            folds += 1
            if overall != 0 and np.sign(float(seg.mean())) == overall:
                agree += 1
    except ValueError:
        return np.nan, 0        # not enough trading days to build any fold
    return (round(agree / folds, 3) if folds else np.nan), folds


def deflated_strategy_sharpe(trades: pd.DataFrame) -> dict:
    """Deflated Sharpe of the per-trade net-return stream at the honest config.TRIALS. The
    book is sparse events, so the trade-level (not per-bar) SR is the honest deflation unit."""
    if trades.empty or len(trades) < 20:
        return {"sharpe_trade": np.nan, "dsr": np.nan, "n_trials": config.TRIALS}
    r = trades["ret_net"].to_numpy(float)
    sd = float(r.std())
    if sd == 0:
        return {"sharpe_trade": np.nan, "dsr": np.nan, "n_trials": config.TRIALS}
    sr = float(r.mean()) / sd
    return {"sharpe_trade": round(sr, 4),
            "dsr": round(E.deflated_sharpe(sr, len(r), max(config.TRIALS, 1)), 4),
            "n_trials": config.TRIALS}


def _fade_variant(bars, *, session, direction, cost_mult, count=True):
    """Trigger -> walk -> summarize one scored variant. The C2 join inversion is expressed by
    flipping the trigger side and keeping the (identical) walk rule, so fade/join share code."""
    bk = find_breakouts(bars, session=session)
    if direction == "join" and len(bk):
        bk = bk.assign(side=-bk["side"])
    tr = walk_fade_trades(bars, bk, direction="fade", cost_mult=cost_mult)
    if count:
        config.TRIALS += 1
    return tr, summarize(tr, tag=f"{session}/{direction}")


def run(bars: pd.DataFrame | None = None, cost_mult: float = 1.0) -> dict:
    """Headline (Asia fade) + C1 (non-Asia fade) + C2 (Asia join), walk-forward sign
    consistency and a Deflated Sharpe, and the §6 all-clauses verdict on the combined book."""
    if bars is None:
        bars = add_ema100(add_prev_day_levels(load_frames()))
    elif "prev_high" not in bars.columns or "ema100" not in bars.columns:
        bars = add_ema100(add_prev_day_levels(bars))

    tr_head, s_head = _fade_variant(bars, session="asia", direction="fade", cost_mult=cost_mult)
    tr_c1, s_c1 = _fade_variant(bars, session="nonasia", direction="fade", cost_mult=cost_mult)
    tr_c2, s_c2 = _fade_variant(bars, session="asia", direction="join", cost_mult=cost_mult)

    headline = pd.DataFrame([s_head, s_c1, s_c2])
    if len(tr_head):
        per_side = pd.DataFrame([
            summarize(tr_head[tr_head["side"] == s],
                      tag=f"asia/fade/{'short' if s < 0 else 'long'}") for s in (-1, 1)])
    else:
        per_side = pd.DataFrame([s_head])

    wfrac, wfolds = fold_sign_consistency(bars, tr_head)
    dsr = deflated_strategy_sharpe(tr_head)

    def _gt(a, b):          # a materially beats b, treating a NaN/empty b as "no obstacle"
        return (b != b) or ((a if a == a else float("-inf")) > b)

    passed = bool(
        s_head["n_trades"] > 0
        and (s_head["ev_net_bps"] == s_head["ev_net_bps"] and s_head["ev_net_bps"] > 0)
        and _gt(s_head["ev_net_bps"], s_c1["ev_net_bps"])
        and _gt(s_head["ev_net_bps"], s_c2["ev_net_bps"])
        and (wfrac == wfrac and wfrac >= config.STABILITY_MIN_SIGN_CONSISTENCY)
        and (dsr["dsr"] == dsr["dsr"] and dsr["dsr"] > 0.5)
    )
    verdict = {"supported": passed, "fold_sign_consistency": wfrac, "n_folds": wfolds,
               "dsr": dsr, "n_trials": config.TRIALS}
    return {"headline": headline, "c1_nonasia": s_c1, "c2_join": s_c2, "per_side": per_side,
            "trades": tr_head, "verdict": verdict}


def _report(out: dict) -> None:
    pd.set_option("display.width", 120)
    print("=" * 96)
    print("ASIA PRIOR-DAY BREAKOUT FADE -> EMA100  (path-aware event study, net of cost)")
    print("=" * 96)
    print(out["headline"].to_string(index=False))
    print("\nper-side (transparency only, not a gate):")
    print(out["per_side"].to_string(index=False))
    v = out["verdict"]
    print(f"\nVERDICT: supported = {v['supported']}")
    print(f"  fold EV sign-consistency {v['fold_sign_consistency']} over {v['n_folds']} folds "
          f"(need >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
    print(f"  deflated Sharpe {v['dsr']} at {v['n_trials']} trials")
    print(f"  C1 non-Asia EV = {out['c1_nonasia']['ev_net_bps']} bps "
          f"(Asia must exceed this to earn the 'Asia' label)")
    print(f"  C2 join-the-break EV = {out['c2_join']['ev_net_bps']} bps "
          f"(fade must exceed this to earn 'reversal')")


def main():
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cost-mult", type=float, default=1.0)
    a = ap.parse_args()
    _report(run(cost_mult=a.cost_mult))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
