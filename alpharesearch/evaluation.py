"""Statistical evaluation: IC, decay, purged walk-forward, costs, deflation.

Order of operations matters more here than anywhere else in the package. A rolling
IC computed with an overlapping label, a backtest that charges cost on levels instead
of changes, or a Sharpe deflated by an invented trial count will all produce numbers
that look fine and mean nothing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

from . import config


# ----------------------------------------------------------------------- IC
def ic_series(x: pd.Series, y: pd.Series, window: int = config.IC_WINDOW,
              step: int = config.IC_STEP, min_obs: int = 400) -> pd.Series:
    """Rolling Spearman rank correlation, sampled every `step` bars.

    Rank rather than Pearson: M5 return distributions are fat-tailed (this module's
    own kurtosis feature exists for that reason), so a Pearson IC is dominated by a
    handful of gap bars.
    """
    m = pd.concat([x.rename("x"), y.rename("y")], axis=1).dropna()
    if len(m) < window:
        return pd.Series(dtype=float)
    out = {}
    for end in range(window, len(m) + 1, step):
        seg = m.iloc[end - window:end]
        if seg["x"].nunique() < 5:
            continue
        out[seg.index[-1]] = float(spearmanr(seg["x"], seg["y"]).statistic)
    return pd.Series(out, dtype=float)


def nw_tstat(s: pd.Series, lags: int | None = None) -> float:
    """Newey-West HAC t-statistic of the mean.

    Rolling ICs sampled at `step` < `window` overlap heavily, so the naive t-statistic
    overstates significance by roughly sqrt(overlap). HAC correction is mandatory,
    not optional, for this number to mean anything.

    `lags` defaults to the Harris-McCoy / Newey-West rule 4(n/100)^(2/9), which is chosen
    from the *length of the series being tested*. When that series is itself a sequence of
    overlapping rolling statistics, the dependence extends to about window/step observations
    and the default rule under-corrects - pass `lags` explicitly in that case. `ic_by_column`
    does; a caller who does not is reporting an inflated t.
    """
    x = pd.Series(s).dropna().to_numpy(dtype=float)
    n = len(x)
    if n < 10:
        return np.nan
    if lags is None:
        lags = int(np.floor(4 * (n / 100.0) ** (2.0 / 9.0)))
    e = x - x.mean()
    g0 = float(e @ e) / n
    gl = g0
    for l in range(1, lags + 1):
        if l >= n:
            break
        w = 1 - l / (lags + 1)
        gl += 2 * w * float(e[l:] @ e[:-l]) / n
    se = np.sqrt(max(gl, 1e-30) / n)
    return float(x.mean() / se)


def ic_by_column(feats: pd.DataFrame, label: pd.Series, win: int = config.ZSCORE_WINDOW,
                 standardise: bool = True, window: int = config.IC_WINDOW,
                 step: int = config.IC_STEP, min_obs: int = 400) -> pd.DataFrame:
    """Univariate IC scan across every feature, one row each.

    `window`/`step`/`min_obs` are explicit rather than **kwargs because a keyword the
    signature swallows and the body never forwards is worse than no keyword at all: the
    caller believes they changed the estimator and the table reports the default instead.

    The HAC lag count is set to the overlap window/step, since consecutive entries of the
    returned IC series share that many bars by construction.
    """
    from . import signals as S
    rows = []
    lags = max(int(np.ceil(window / max(step, 1))), 1)
    for name in feats.columns:
        x = S.zscore_causal(feats[name], win) if standardise else feats[name]
        ic = ic_series(x, label, window=window, step=step, min_obs=min_obs)
        if ic.empty:
            rows.append({"feature": name, "ic_mean": np.nan, "ic_std": np.nan,
                         "ic_t_nw": np.nan, "ic_positive_share": np.nan, "n_windows": 0})
            continue
        rows.append({
            "feature": name,
            "ic_mean": round(float(ic.mean()), 4),
            "ic_std": round(float(ic.std()), 4),
            "ic_t_nw": round(nw_tstat(ic, lags=lags), 2),
            "ic_positive_share": round(float((ic > 0).mean()), 3),
            "n_windows": len(ic),
        })
    return pd.DataFrame(rows).sort_values("ic_t_nw", key=lambda s: s.abs(),
                                          ascending=False, na_position="last")


def decay_curve(sig: pd.Series, labels: pd.DataFrame, max_lag: int = 20,
                step: int = 1) -> pd.DataFrame:
    """IC as a function of (delay between signal and entry, holding horizon).

    The delay axis is the one people forget. If the edge dies by lag 2, the signal is
    competing on speed it does not have; if it survives to lag 6, entry timing is
    forgiving and slippage assumptions matter far less.
    """
    from . import signals as S
    z = S.zscore_causal(sig)
    rows = []
    for lag in range(0, max_lag + 1, step):
        shifted = z.shift(lag) if lag else z
        rec = {"entry_lag_bars": lag}
        for col in labels.columns:
            m = pd.concat([shifted, labels[col]], axis=1).dropna()
            rec[col] = round(float(spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic), 4) \
                if len(m) > 500 else np.nan
        rows.append(rec)
    return pd.DataFrame(rows)


def signal_half_life(sig: pd.Series) -> float:
    """Bars for the signal's autocorrelation to fall to 0.5, via AR(1)."""
    from . import signals as S
    x = S.zscore_causal(sig).dropna()
    if len(x) < 500:
        return np.nan
    a, b = x.to_numpy()[:-1], x.to_numpy()[1:]
    rho = float(np.corrcoef(a, b)[0, 1])
    if not (0 < rho < 1):
        return np.nan
    return float(np.log(0.5) / np.log(rho))


# ------------------------------------------------------------------- metrics
def sharpe(returns: pd.Series, annual_bars: int = config.SHARPE_ANNUAL_BARS) -> float:
    r = pd.Series(returns).dropna()
    if len(r) < 30:
        return np.nan
    sd = float(r.std())
    return float(r.mean() / sd * np.sqrt(annual_bars)) if sd > 0 else np.nan


def sortino(returns: pd.Series, annual_bars: int = config.SHARPE_ANNUAL_BARS) -> float:
    r = pd.Series(returns).dropna()
    dn = r[r < 0]
    if len(dn) < 10:
        return np.nan
    return float(r.mean() / dn.std() * np.sqrt(annual_bars))


def max_drawdown(equity: pd.Series) -> tuple[float, pd.Timestamp, pd.Timestamp]:
    """Peak-to-trough drawdown of a CUMULATIVE LOG-RETURN curve, as a simple fraction.

    `backtest` builds equity as a cumsum of log returns, so it starts at zero and goes
    negative. The usual `e/e.cummax() - 1` is wrong there twice over: it divides by a
    peak that is legitimately zero (a flat strategy yields an all-NaN drawdown, or a
    crash in idxmin), and it is not scale-consistent with the rest of the P&L. On a log
    curve the drawdown is the difference from the running peak, exponentiated back to a
    fraction.
    """
    e = pd.Series(equity).dropna()
    if len(e) < 2:
        return np.nan, pd.NaT, pd.NaT
    peak = e.cummax()
    dd = e - peak
    if not np.isfinite(dd).any() or float(dd.abs().max()) == 0.0:
        return 0.0, e.index[0], e.index[0]
    trough = dd.idxmin()
    peak_t = e.loc[:trough].idxmax()
    return float(np.expm1(dd.min())), peak_t, trough


def turnover_per_day(pos: pd.Series, trading_day: pd.Series, bars_per_day: float = 276):
    chg = pos.diff().abs().fillna(pos.abs())
    return float(chg.groupby(trading_day).sum().mean())


# ------------------------------------------------------- purged walk-forward
def purged_walk_forward(trading_day: pd.Series, n_folds: int = config.N_FOLDS,
                        purge: int = config.PURGE_BARS,
                        embargo: int = config.EMBARGO_BARS,
                        min_train_days: int = config.MIN_TRAIN_DAYS,
                        expanding: bool = True):
    """Yield dict(train_pos, test_pos, ...) splitting on TRADING-DAY boundaries.

    Splitting on raw bar counts would put a fold edge in the middle of a session, so
    a model could be trained on the afternoon of a day it is being tested on. Days are
    the atomic unit.

    purge: bars dropped from the END of train - a label there extends into test.
    embargo: bars dropped from the START of test - protects against features whose
        slow rolling windows still straddle the boundary.
    """
    td = pd.Series(trading_day).to_numpy()
    days = np.unique(td)
    n_days = len(days)
    usable = n_days - min_train_days
    if usable < n_folds:
        raise ValueError(f"only {usable} days available after the {min_train_days}-day burn-in")
    fold_len = max(1, usable // n_folds)
    first = np.searchsorted(td, days, side="left")
    last = np.searchsorted(td, days, side="right")

    for f in range(n_folds):
        tr_end_i = min_train_days + f * fold_len
        te_end_i = min_train_days + (f + 1) * fold_len
        if f == n_folds - 1:
            te_end_i = n_days                      # last fold absorbs the remainder
        te_end_i = min(te_end_i, n_days)
        if tr_end_i >= n_days or te_end_i <= tr_end_i:
            break
        train_start = 0 if expanding else max(0, tr_end_i - 120)
        # the floor must be in BARS: train_start is a day ordinal, and comparing the two
        # leaves the clamp inert whenever purge is smaller than a day's bar count
        train_end_bar = max(first[tr_end_i - 1] + 1 - purge, first[train_start])
        train_pos = np.arange(first[train_start], train_end_bar)
        test_pos = np.arange(first[tr_end_i] + embargo, last[te_end_i - 1])
        if len(train_pos) < 1000 or len(test_pos) < 200:
            continue
        yield {
            "fold": f,
            "train_pos": train_pos,
            "test_pos": test_pos,
            "train_days": (days[train_start], days[tr_end_i - 1]),
            "test_days": (days[tr_end_i], days[te_end_i - 1]),
            "n_train": len(train_pos),
            "n_test": len(test_pos),
        }


# --------------------------------------------------------- deflated Sharpe
def deflated_sharpe(sr_bar: float, n_obs: int, n_trials: int,
                    skew: float = 0.0, kurt: float = 3.0) -> float:
    """Probability the true Sharpe exceeds the expected maximum of `n_trials` draws.

    Bailey & Lopez de Prado. sr_bar must be the PER-BAR (non-annualised) Sharpe; the
    annualisation constant cancels out of SR0 only if the same one is used on both
    sides, and mixing them is the usual way this statistic gets faked.

    With hundreds of (feature x transform x horizon x threshold x regime) combinations
    scored, the expected maximum Sharpe of pure noise is substantial. This is the
    number that says whether the result beat it.

    The expected maximum of N draws is
        SR0 = sigma_SR * [(1-gamma) Z(1-1/N) + gamma Z(1-1/(N*e))]
    where gamma is Euler-Mascheroni and e is Euler's number. BOTH quantiles depend on N.
    Substituting the Gumbel mode Z(1/(2 ln 2)) for the second term - which is what a
    shortcut looks like - freezes it at -0.586, so the hurdle stops growing with the trial
    count and a marginal result reads as ~98% credible after 100,000 attempts where the
    published formula says ~20%. That inverts the entire purpose of the statistic.
    """
    if not np.isfinite(sr_bar) or n_obs < 20 or n_trials < 1:
        return np.nan
    var_sr = (1 - skew * sr_bar + (kurt - 1) / 4.0 * sr_bar ** 2) / (n_obs - 1)
    if var_sr <= 0:
        return np.nan
    sd_sr = np.sqrt(var_sr)
    gamma = 0.5772156649
    if n_trials > 1:
        z1 = norm.ppf(1 - 1.0 / n_trials)
        z2 = norm.ppf(1 - 1.0 / (n_trials * np.e))
    else:
        z1 = z2 = 0.0
    sr0 = sd_sr * ((1 - gamma) * z1 + gamma * z2)
    denom = np.sqrt(np.maximum(1 - skew * sr_bar + (kurt - 1) / 4.0 * sr_bar ** 2, 1e-12))
    return float(norm.cdf((sr_bar - sr0) * np.sqrt(n_obs - 1) / denom))


# ------------------------------------------------------------------ backtest
def _align(name: str, s, index: pd.Index) -> pd.Series:
    """Refuse to guess what an index mismatch means.

    `pd.Series(position, index=close.index)` silently reindexes: pass a position series
    keyed on a shifted or truncated index and every label misses, every value becomes NaN,
    `fillna(0)` turns it into a flat book, and the backtest reports a zero-return strategy
    with no error. That is the worst possible failure mode for a research harness, because
    it looks like a null result rather than a bug.
    """
    if isinstance(s, pd.Series):
        if not s.index.equals(index):
            raise ValueError(
                f"{name} index does not match close's; align it explicitly "
                "(reindex/astype) so a mismatch cannot silently become a flat backtest")
        return s
    arr = np.asarray(s)
    if len(arr) != len(index):
        raise ValueError(f"{name} has {len(arr)} values for {len(index)} bars")
    return pd.Series(arr, index=index)


def backtest(position: pd.Series, close: pd.Series, cost_per_side: float,
             entry_shift: int = 1, trading_day: pd.Series | None = None,
             bar_from_end: pd.Series | None = None,
             flat_buffer: int = config.FLAT_BUFFER_BARS) -> pd.DataFrame:
    """Bar-by-bar intraday backtest in log-return units.

    position[t] is the position *decided* using data up to and including bar t. It is
    entered at t+entry_shift, and entry_shift < 1 is rejected rather than merely discouraged:
    a signal that earns its own bar's return is not a small optimism bias, it is the whole
    edge of a momentum feature manufactured out of the label itself.

    Cost is charged on |change in position| divided by price, so it is expressed in
    the same log-return units as the P&L. USD cost divided by price is the correct
    conversion for a spot FX/metal contract; charging it as a raw return would make
    cost vanish as price rose.

    Flat-at-close: `bar_from_end < flat_buffer` forces the held position to zero over the
    last bars of every session. The buffer is enforced here rather than left to the caller
    because the mandate is same-day flat, and a strategy that only flattens when someone
    remembers to call `apply_intraday_flat` does not have that mandate.
    """
    if entry_shift < 1:
        raise ValueError(f"entry_shift must be >= 1, got {entry_shift}: a position cannot be "
                         "entered on the same bar whose close decided it")
    pos = _align("position", position, close.index).astype(float).fillna(0.0)
    held = pos.shift(entry_shift).fillna(0.0)

    if trading_day is not None:
        first = (~_align("trading_day", trading_day, close.index).duplicated()).to_numpy()
        held[first] = 0.0
    if bar_from_end is not None:
        bfe = _align("bar_from_end", bar_from_end, close.index)
        held[bfe < flat_buffer] = 0.0   # nothing held into the closing buffer

    r = np.log(close).diff().fillna(0.0)
    gross = held * r
    chg = held.diff().fillna(held.abs()).abs()
    cost = chg * (cost_per_side / close)
    out = pd.DataFrame(index=close.index)
    out["pos"] = held
    out["ret"] = r
    out["pnl_gross"] = gross
    out["cost"] = cost
    out["pnl_net"] = gross - cost
    out["turnover"] = chg
    out["equity_gross"] = out["pnl_gross"].cumsum()
    out["equity_net"] = out["pnl_net"].cumsum()
    out["is_trade"] = (held != 0).astype(float)
    return out


def trades_from_positions(pos: pd.Series, close: pd.Series,
                          trading_day: pd.Series,
                          cost: pd.Series | float = 0.0) -> pd.DataFrame:
    """Collapse a position path into individual round trips, gross and net of cost.

    The entry reference is the bar BEFORE the first held bar, because that is what the
    backtester actually earned: `held = pos.shift(1)`, so the first held bar contributes
    log(c[start]/c[start-1]). Measuring from c[start] silently drops that bar from every
    trade, and the per-trade table then fails to reconcile with the equity curve - which
    is the only check a reader has that both are describing the same strategy.

    `cost` is either the backtest's own per-bar cost column (return units, paired with the
    *held* path from `res["pos"]`) or a scalar round-turn cost. Given a column, each trade is
    billed the share of the two bars' turnover that belongs to it: at a direct flip the
    backtester charges |(+1) - (-1)| = 2 units on one bar, and taking the whole bar at both
    ends would bill the flip twice and make the trade table exceed the curve it summarises.
    Attributing `min(|change|, |this trade's level|)` splits it evenly, which reconciles the
    two views exactly - the point of having both.

    A scalar is charged once per trade.

    A trade is only collapsed while the position is *identical*, so this expects a discrete
    {-1, 0, 1} path. Feed it a vol-targeted continuous path and every size change becomes a
    new "trade" and the trade statistics degenerate into per-bar counts.
    """
    p = pos.fillna(0.0).to_numpy()
    c = close.to_numpy(dtype=float)
    d = trading_day.to_numpy()
    per_bar = isinstance(cost, pd.Series)
    cvec = (pd.Series(cost).reindex(pos.index).fillna(0.0).to_numpy(dtype=float)
            if per_bar else np.full(len(p), float(cost)))
    # the backtest's own per-bar turnover, so a bar's cost can be apportioned by units
    chg = np.abs(np.diff(p, prepend=0.0))

    def _billed(bar: int, units: float) -> float:
        if bar >= len(cvec) or units <= 0 or chg[bar] <= 0:
            return 0.0
        return float(cvec[bar]) * units / float(chg[bar])

    rows = []
    i = 0
    n = len(p)
    while i < n:
        if p[i] == 0:
            i += 1
            continue
        side, start = p[i], i
        j = i
        while j + 1 < n and p[j + 1] == side and d[j + 1] == d[start]:
            j += 1
        base = c[start - 1] if start > 0 and d[start - 1] == d[start] else c[start]
        gross = float(np.log(c[j] / base)) * side
        if per_bar:
            opened = abs(p[start] - (p[start - 1] if start > 0 else 0.0))
            closed = abs(p[j + 1] - p[j]) if j + 1 < n else 0.0
            paid = (_billed(start, min(opened, abs(p[start])))
                    + _billed(j + 1, min(closed, abs(p[j]))))
        else:
            paid = float(cvec[start])
        rows.append({"entry": start, "exit": j, "side": side,
                     "bars": j - start + 1,
                     "ret_gross": gross,
                     "ret_net": gross - paid,
                     "cost": paid,
                     "day": d[start]})
        i = j + 1
    return pd.DataFrame(rows)


def metrics(res: pd.DataFrame, trading_day: pd.Series,
            close: pd.Series | None = None,
            annual_bars: int = config.SHARPE_ANNUAL_BARS) -> dict:
    """Trade-level and path-level summary of one `backtest` result.

    `close` is required for the per-trade return: a trade's P&L is the price move it
    actually rode, so collapsing a position path without the price series would make
    the win rate and profit factor meaningless. When it is not supplied, trade
    statistics are reported as NaN rather than computed from a placeholder.

    The headline win_rate / avg_trade_bps / profit_factor are NET of the cost the run
    actually charged, taken from its own `cost` column, because that is the mandate this whole
    package works under; the gross versions sit beside them so the per-trade cost drag is
    visible rather than implied. There is deliberately no cost parameter here: a summary that
    re-derives its own cost can disagree with the curve it is summarising, and it would do so
    quietly - which cost model is 'right' is decided once, in `backtest`.
    """
    if close is None:
        t = pd.DataFrame({"ret_net": [], "ret_gross": [], "bars": [], "cost": []})
    else:
        if "cost" not in res.columns:
            raise ValueError("res has no 'cost' column: build it with backtest(), so the "
                             "per-trade cost is the one actually charged rather than assumed")
        t = trades_from_positions(res["pos"], close, trading_day, cost=res["cost"])
    net = res["pnl_net"]
    gross = res["pnl_gross"]
    daily = net.groupby(trading_day).sum()
    eq = res["equity_net"]
    dd, pk, tr = max_drawdown(eq)
    has = len(t) > 0
    rn = t["ret_net"] if has else pd.Series(dtype=float)
    rg = t["ret_gross"] if has else pd.Series(dtype=float)
    win = float((rn > 0).mean()) if has else np.nan
    gw = float(rn[rn > 0].sum()) if has else np.nan
    gl = abs(float(rn[rn <= 0].sum())) if has else np.nan
    ggw = float(rg[rg > 0].sum()) if has else np.nan
    ggl = abs(float(rg[rg <= 0].sum())) if has else np.nan
    return {
        "n_trades": int(len(t)),
        "win_rate": round(win, 3),
        "avg_trade_bps": round(float(rn.mean() * 1e4), 2) if has else np.nan,
        "profit_factor": round(gw / gl, 2) if gl and gl > 0 else np.nan,
        "win_rate_gross": round(float((rg > 0).mean()), 3) if has else np.nan,
        "avg_trade_gross_bps": round(float(rg.mean() * 1e4), 2) if has else np.nan,
        "profit_factor_gross": round(ggw / ggl, 2) if ggl and ggl > 0 else np.nan,
        "gross_sharpe": round(sharpe(gross, annual_bars), 2),
        "net_sharpe": round(sharpe(net, annual_bars), 2),
        "net_sortino": round(sortino(net, annual_bars), 2),
        "max_drawdown": round(dd, 4),
        "dd_peak": pk, "dd_trough": tr,
        "turnover_per_day": round(turnover_per_day(res["pos"], trading_day), 2),
        "avg_holding_bars": round(float(t["bars"].mean()), 1) if has else np.nan,
        "cost_drag_bps_per_day": round(float(res["cost"].groupby(trading_day).sum().mean() * 1e4), 2),
        "days_positive": round(float((daily > 0).mean()), 3),
        "best_day_bps": round(float(daily.max() * 1e4), 1),
        "worst_day_bps": round(float(daily.min() * 1e4), 1),
        "bars_with_position": round(float((res["pos"] != 0).mean()), 3),
    }


# ------------------------------------------------------------- capacity stress
def capacity_stress(position: pd.Series, close: pd.Series,
                    impact_bps_per_musd: float,
                    sizes_musd: tuple[float, ...] = (1, 5, 10, 25, 50, 100, 250),
                    trading_day: pd.Series | None = None,
                    annual_bars: int = config.SHARPE_ANNUAL_BARS) -> pd.DataFrame:
    """Net Sharpe and per-trade edge as the book scales, under a linear-impact model.

    Capacity is the question a Sharpe ratio never answers: the same signal that earns
    1.5 on a $1m book may be underwater at $100m because moving the market against
    yourself grows with size. This sweeps an assumed notional and charges each unit of
    turnover an extra `impact_bps_per_musd * size` on top of the fixed spread/slippage
    cost, then re-runs the same return construction as `backtest`.

    Units (this is where capacity models usually lie, so it is stated):
      - returns are log-return units, exactly as `backtest` produces them;
      - impact is quoted in basis points of price per $m of notional, i.e. a linear
        (not square-root) market-impact curve. Linear is the conservative choice for a
        single liquid instrument over a handful of bars; note that a realised
        square-root law would flatten the curve and flatter the large sizes;
      - one position unit == one contract-equivalent notionally equal to `size` $m, so
        `|change in position|` is the number of units traded and each pays the impact.

    `impact_bps_per_musd` must be positive; a zero value collapses the sweep to the
    fixed-cost-only case and is rejected rather than silently returning a flat line.

    Returns one row per size: DataFrame[size_musd, impact_bps_roundturn, total_cost_bps,
    gross_sharpe, net_sharpe, sharpe_drop, cost_drag_bps_per_day, avg_trade_bps,
    is_profitable]. `total_cost_bps` grows strictly with size by construction; net
    Sharpe is not guaranteed to be pointwise monotone (impact rides turnover, which
    correlates with the return distribution), but it falls far below gross as the book
    scales - which is the crossing the reader is meant to see.
    """
    if impact_bps_per_musd <= 0:
        raise ValueError("impact_bps_per_musd must be > 0; a zero impact assumption makes "
                         "capacity infinite and the whole diagnostic meaningless")
    pos = _align("position", position, close.index).astype(float).fillna(0.0)
    held = pos.shift(1).fillna(0.0)
    r = np.log(close).diff().fillna(0.0)
    gross = held * r
    chg = held.diff().fillna(held.abs()).abs()
    if trading_day is None:
        trading_day = pd.Series(0, index=close.index)
    else:
        trading_day = _align("trading_day", trading_day, close.index)
    gross_sharpe = sharpe(gross, annual_bars)
    fixed = chg * (config.COST_PER_SIDE / close)      # the cost `backtest` would charge
    rows = []
    for size in sizes_musd:
        impact_roundturn = 2.0 * impact_bps_per_musd * size / 1e4   # entry + exit, return units
        cost = fixed + chg * (impact_bps_per_musd * size / 1e4)
        net = gross - cost
        ns = sharpe(net, annual_bars)
        n_tr = int((held != 0).sum())
        rows.append({
            "size_musd": float(size),
            "impact_bps_roundturn": round(impact_roundturn * 1e4, 2),
            "total_cost_bps": round(float(cost.sum() * 1e4), 2),
            "gross_sharpe": round(gross_sharpe, 2),
            "net_sharpe": round(ns, 2) if ns == ns else np.nan,
            "sharpe_drop": round(gross_sharpe - ns, 2) if ns == ns else np.nan,
            "cost_drag_bps_per_day": round(float(cost.groupby(trading_day).sum().mean() * 1e4), 2),
            "avg_trade_bps": round(float(net.sum() / n_tr * 1e4), 2) if n_tr else np.nan,
            "is_profitable": bool(ns == ns and ns > 0),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------- trend-beta decomposition
def trend_beta_decomposition(net: pd.Series, close: pd.Series,
                             held: pd.Series | None = None) -> pd.DataFrame:
    """How much of the P&L is just being long gold?

    Regress the strategy's per-bar net return on the market's own log return. Beta is
    the directional exposure the strategy accidentally holds, and the residual is the
    only part that can honestly be called selection skill. Gold rose ~113% in this
    sample, so any long-leaning signal earns that drift for free; reporting the
    strategy without this line is the single easiest way to fool yourself.

    The regression carries an intercept, so `beta` is purely directional exposure and
    the intercept is the return earned at zero market exposure (Jensen alpha). Doing
    this without an intercept, or mixing np.cov (ddof=1) with np.var (ddof=0), makes
    beta come out at 1.00005 for an exactly-always-long book; the residual is then not
    dust but a real spurious series, and its Sharpe prints as a hundred.

    The residual Sharpe is reported as a hard zero when the residual is numerically
    indistinguishable from the input. For an always-long strategy the regression is
    exact, so the residual is pure float noise (std ~1e-16) and dividing the mean by
    it would invent a large Sharpe for a strategy with no alpha at all. `sharpe()` is
    not called on that series: it returns NaN for zero variance, and NaN in an
    'alpha = 0' row reads as a bug rather than a refusal.
    """
    drift = np.log(close).diff().fillna(0.0)
    x = pd.concat([net.rename("y"), drift.rename("b")], axis=1).dropna()
    if len(x) < 500 or float(x["b"].std()) == 0:
        return pd.DataFrame()
    y = x["y"].to_numpy(dtype=float)
    b = x["b"].to_numpy(dtype=float)
    design = np.column_stack([np.ones(len(b)), b])
    intercept, beta = (float(v) for v in np.linalg.lstsq(design, y, rcond=None)[0])
    resid = y - design @ [intercept, beta]
    resid = pd.Series(resid, index=x.index)
    fitted = pd.Series(intercept + beta * b, index=x.index)
    r2 = 1.0 if float(y.var()) == 0 else float(1.0 - (resid.var() / y.var()))
    degenerate = float(resid.std()) <= 1e-10 * float(y.std())
    ann = config.SHARPE_ANNUAL_BARS
    alpha_sharpe = 0.0 if degenerate else round(sharpe(resid), 2)
    rows = [
        {"component": "strategy net", "value": round(sharpe(x["y"]), 2),
         "annual_return_pct": round(float(y.mean() * ann * 100), 1)},
        {"component": "trend beta (beta x market drift)", "value": round(sharpe(fitted), 2),
         "annual_return_pct": round(float(fitted.mean() * ann * 100), 1)},
        {"component": "alpha after removing trend beta", "value": alpha_sharpe,
         "annual_return_pct": 0.0 if degenerate else round(float(resid.mean() * ann * 100), 1)},
        {"component": "jensen alpha (intercept)", "value": np.nan,
         "annual_return_pct": round(intercept * ann * 100, 1)},
        {"component": "beta coefficient", "value": round(beta, 3), "annual_return_pct": np.nan},
        {"component": "r2 vs market drift", "value": round(r2, 3), "annual_return_pct": np.nan},
    ]
    return pd.DataFrame(rows)


# --------------------------------------------------------- crowding diagnostics
# Each rule is declared with the features it consumes, so a renamed or dropped
# feature removes that rule from the diagnostic instead of silently turning it into
# a constant zero series - which, correlated against itself, would report as a
# perfectly uncrowded strategy.
NAIVE_RULES: dict[str, tuple[str, ...]] = {
    "ma_cross_20_50": ("ema_ratio_20", "ema_ratio_50"),
    "rsi_oversold_long": ("rsi_14",),
    "donchian_breakout": ("breakout_dist_h", "breakout_dist_l"),
    "bollinger_fade": ("bollinger_pctb_20",),
    "keltner_fade": ("keltner_pctb",),
    "vwap_fade": ("dev_day_vwap_atr",),
    "prevclose_fade": ("dev_from_prev_close_atr",),
    "dayopen_momentum": ("dev_from_day_open_atr",),
    "supertrend_follow": ("supertrend_dir",),
    "adx_trend_follow": ("di_gap_h1", "adx_14_h1"),
    "nr7_breakout": ("tsm_1", "squeeze"),
    "bos_follow": ("bos_up", "bos_down"),
    "clv_follow": ("signed_clv_sum_12",),
    "asia_drift": ("session_asia", "session_ny_am"),
}


def naive_rules(feats: pd.DataFrame) -> dict[str, pd.Series]:
    """A battery of textbook intraday rules.

    If our signal's return stream correlates strongly with one of these, the edge is
    presumptively crowded - we are doing something a thousand other desks also do.
    Rules whose inputs are not present are omitted, and the caller can diff against
    `NAIVE_RULES` to see which.
    """
    f = feats
    out = {}

    def col(name):
        return f[name].astype(float) if name in f.columns else None

    for name, need in NAIVE_RULES.items():
        if any(n not in f.columns for n in need):
            continue
        if name == "ma_cross_20_50":
            v = np.sign(col("ema_ratio_20") - col("ema_ratio_50"))
        elif name == "rsi_oversold_long":
            v = -np.sign(col("rsi_14") - 50)
        elif name == "donchian_breakout":
            v = np.sign(col("breakout_dist_h") - col("breakout_dist_l"))
        elif name == "bollinger_fade":
            v = -(col("bollinger_pctb_20") - 0.5)
        elif name == "keltner_fade":
            v = -(col("keltner_pctb") - 0.5)
        elif name == "vwap_fade":
            v = -np.sign(col("dev_day_vwap_atr"))
        elif name == "prevclose_fade":
            v = -np.sign(col("dev_from_prev_close_atr"))
        elif name == "dayopen_momentum":
            v = np.sign(col("dev_from_day_open_atr"))
        elif name == "supertrend_follow":
            v = col("supertrend_dir")
        elif name == "adx_trend_follow":
            v = np.sign(col("di_gap_h1")) * (col("adx_14_h1") > 20)
        elif name == "nr7_breakout":
            v = np.sign(col("tsm_1")) * col("squeeze")
        elif name == "bos_follow":
            v = col("bos_up") - col("bos_down")
        elif name == "clv_follow":
            v = np.sign(col("signed_clv_sum_12"))
        else:  # asia_drift
            v = col("session_asia") - col("session_ny_am")
        out[name] = pd.Series(v, index=f.index).astype(float).fillna(0.0)
    return out


def crowding_proxies(net: pd.Series, feats: pd.DataFrame, position: pd.Series,
                     label: pd.Series, trading_day: pd.Series) -> pd.DataFrame:
    """Proxies only. See the disclosure in `crowding_disclosure`.

    1. similarity to each naive rule's position path
    2. edge erosion as participation (trade count) rises
    3. trend-family IC in the last quartile vs the first three
    """
    rows = []
    rules = naive_rules(feats)
    ours = position
    for name, p in rules.items():
        pair = pd.concat([ours, p], axis=1).dropna()
        if pair.iloc[:, 0].std() == 0 or pair.iloc[:, 1].std() == 0:
            sim = 0.0
        else:
            sim = float(np.corrcoef(pair.iloc[:, 0], pair.iloc[:, 1])[0, 1])
        rows.append({"proxy": "naive_rule_similarity", "name": name,
                     "value": round(abs(sim), 3),
                     "note": "|corr| of position paths; >0.7 means we trade like a textbook rule"})

    daily_tr = pd.Series(1.0, index=position.index).where(position != 0, 0.0) \
        .groupby(trading_day).sum()
    vol = daily_tr.rank(pct=True)
    net_day = net.groupby(trading_day).sum()
    hi = net_day[vol > 0.8]
    lo = net_day[vol <= 0.2]
    rows.append({"proxy": "edge_in_high_activity_days", "name": "EV per day, top vs bottom quintile",
                 "value": round(float(hi.mean() * 1e4), 2) if len(hi) else np.nan,
                 "note": f"low-activity days {round(float(lo.mean() * 1e4), 2)} bps/day"})

    from . import features as F
    from . import signals as S
    mom = [c for c in feats.columns if F.FAMILY.get(c) == "momentum"]
    if mom:
        # one joint frame, then sliced: two independent positional slices of two series that
        # may have different lengths would silently compare different bars
        pair = pd.concat([S.zscore_causal(feats[mom[0]]).rename("x"),
                          label.rename("y")], axis=1).dropna()
        n = len(pair)

        def _era(a, b):
            seg = pair.iloc[a:b]
            if len(seg) < 1000 or seg["x"].nunique() < 5:
                return np.nan
            return float(spearmanr(seg["x"], seg["y"]).statistic)

        # a plain rank correlation per era rather than a rolling IC: the last quarter of a
        # short evaluation slice is routinely smaller than IC_WINDOW, which would report a
        # decay proxy of NaN and read as "no evidence of crowding"
        first, last = _era(0, n // 2), _era(3 * n // 4, n)
        rows.append({"proxy": "momentum_family_decay", "name": mom[0],
                     "value": round(last, 4) if last == last else np.nan,
                     "note": f"IC first half {round(first, 4) if first == first else np.nan}"})
    return pd.DataFrame(rows)


def crowding_disclosure() -> str:
    return (
        "MEASUREMENT LIMIT - read before using any number above.\n"
        "True crowding is a statement about how many other participants hold the same\n"
        "position. That cannot be derived from one asset's OHLC series. This dataset has\n"
        "no volume (identically zero), no bid/ask history, no futures positioning and no\n"
        "cross-asset panel. What is reported above are similarity and erosion proxies, which\n"
        "bound the concern but do not settle it.\n"
        "\n"
        "Data required to measure crowding properly:\n"
        "  - CFTC Commitments of Traders, gold futures (weekly, leveraged vs producer)\n"
        "  - ETF creations/redemptions and AUM for GLD, IAU, and the major SPMs\n"
        "  - tick-level bid/ask history to observe realised spread behaviour under stress\n"
        "  - LBMA fixing volumes and the OTC interdeal benchmark\n"
        "  - DXY and 10y TIPS real yield, as the macro co-holder of the same trade\n"
        "  - broker flow/imbalance data if a retail-heavy cohort is being traded against\n"
    )


# ------------------------------------------------------------------- placebo
def placebo_ic(signal: pd.Series, label: pd.Series, trading_day: pd.Series,
               n_shifts: int = 120) -> dict:
    """Rotate the signal by whole trading days against a fixed label.

    Rotating (rather than shuffling bar-by-bar) preserves each series' autocorrelation
    and volatility clustering, so the null distribution has the same serial structure as
    the real test. A shuffled iid null is far too easy to beat and makes almost anything
    look significant.

    If the real IC sits inside the placebo distribution, there is no edge - and the
    report should print that outcome rather than bury it.
    """
    from . import signals as S
    z = S.zscore_causal(signal)
    days = np.unique(pd.Series(trading_day).to_numpy())
    bounds = np.searchsorted(pd.Series(trading_day).to_numpy(), days, side="left")
    pair = pd.concat([z.rename("x"), label.rename("y")], axis=1).dropna()
    real = float(spearmanr(pair["x"], pair["y"]).statistic) if len(pair) > 500 else np.nan
    nulls = []
    for b in bounds[1:1 + n_shifts]:
        m = pd.concat([z.shift(b), label], axis=1).dropna()
        if len(m) < 1000:
            continue
        nulls.append(float(spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic))
    nulls = np.abs(np.array(nulls, dtype=float))
    return {
        "real_ic": round(real, 4),
        "placebo_mean_abs_ic": round(float(nulls.mean()), 4) if len(nulls) else np.nan,
        "placebo_p95_abs_ic": round(float(np.quantile(nulls, 0.95)), 4) if len(nulls) else np.nan,
        "n_placebos": int(len(nulls)),
        "percentile_exceeded": round(float((nulls >= abs(real)).mean()), 3) if len(nulls) else np.nan,
        "passes_5pct": bool((nulls >= abs(real)).mean() < 0.05) if len(nulls) else False,
    }
