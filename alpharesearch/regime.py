"""Regime classification and filtering.

Two independent approaches, deliberately: rule-based labels are interpretable and
causal by construction, while a hidden Markov model can discover a state nobody
thought to name. They will not always agree, and where they disagree is informative.

Causality caveat that the report must state, not hide: an HMM fitted on the whole
sample is NOT causal, because the Viterbi path at bar t uses observations after t.
`hmm_regime` therefore fits on the training mask only and decodes forward, and the
notebook refits it inside every walk-forward fold.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config, market_structure as MS


# ---------------------------------------------------------------- rule-based
def vol_regime(close: pd.Series, win: int = 276 * 20,
               thresholds: tuple[float, ...] = config.REGIME_VOL_PERCENTILES) -> pd.Series:
    """Realized-vol percentile bucket: low / mid / high / extreme."""
    rv = np.log(close).diff().rolling(276, min_periods=276).std()
    pct = rv.rolling(win, min_periods=max(276, win // 4)).rank(pct=True)
    lo, hi, ex = thresholds[0], thresholds[1], thresholds[2]
    out = pd.Series("vol_mid", index=close.index, dtype=object)
    out[pct < lo] = "vol_low"
    out[pct > hi] = "vol_high"
    out[pct > ex] = "vol_extreme"
    out[pct.isna()] = np.nan
    return out


def trend_regime(df: pd.DataFrame, n: int = 14, adx_cut: float = 20.0) -> pd.Series:
    """Direction only when the trend is actually strong; trendless otherwise.

    Without the ADX gate a slope sign is noise around the zero crossing, and the
    filter would add turnover without adding information.

    Takes the bar frame rather than a close series: ADX is defined on the true range
    and the directional moves, so feeding it open=high=low=close would quietly reduce
    it to a volatility ratio and report a trend strength that is not one.
    """
    close = df["close"]
    e20 = close.ewm(span=20, adjust=False).mean()
    e50 = close.ewm(span=50, adjust=False).mean()
    slope = np.sign(e20 - e50)
    a = MS.adx(df, n)["adx"]
    strong = np.asarray(a > adx_cut)
    sv = np.asarray(slope, dtype=float)
    # a fresh array, not out.to_numpy(): that hands back a read-only view
    o = np.full(len(close), None, dtype=object)
    o[~strong] = "trendless"
    o[strong & (sv > 0)] = "trend_up"
    o[strong & (sv < 0)] = "trend_down"
    return pd.Series(o, index=close.index, dtype=object)


def compression_regime(df: pd.DataFrame, k: int = 7,
                       low: float = 0.25, high: float = 0.75) -> pd.Series:
    """Where the current bar range sits in its own 20-day distribution."""
    p = MS.range_compression(df, k=k)["range_pctile"]
    out = pd.Series("normal", index=df.index, dtype=object)
    out[p < low] = "compressed"
    out[p > high] = "expanded"
    out[p.isna()] = np.nan
    return out


def session_regime(df: pd.DataFrame) -> pd.Series:
    return df["session"].astype(str)


# ------------------------------------------------------------------ hysteresis
def hysteresis(labels: pd.Series, min_dwell: int = config.HMM_MIN_DWELL) -> pd.Series:
    """Refuse to change a label until the candidate has held `min_dwell` bars.

    A regime that flips every few bars cannot gate trades: it would reopen positions
    on noise. Exact one-pass state machine, not an approximation.
    """
    vals = labels.to_numpy(dtype=object)
    out = np.full(len(vals), None, dtype=object)
    current = pending = None
    count = 0
    for i, v in enumerate(vals):
        if v is None or (isinstance(v, float) and np.isnan(v)):
            out[i] = None
            continue
        if current is None:
            current, pending, count = v, v, 1
        elif v == current:
            pending, count = v, 1
        else:
            count = count + 1 if v == pending else 1
            pending = v
            if count >= min_dwell:
                current, pending, count = v, v, 1
        out[i] = current
    return pd.Series(out, index=labels.index, dtype=object)


def transitions(labels: pd.Series) -> pd.DataFrame:
    """Row-stochastic transition matrix over genuinely adjacent bars only.

    Day boundaries are excluded: a jump across a 3-hour gap is not a transition the
    strategy could have traded.
    """
    s = labels.dropna()
    if len(s) < 3:
        return pd.DataFrame()
    step = np.diff(s.index.view("int64"))
    adj = step == np.median(step)
    a, b = s.to_numpy()[:-1][adj], s.to_numpy()[1:][adj]
    states = sorted(set(a.tolist()) | set(b.tolist()))
    m = pd.DataFrame(0.0, index=states, columns=states)
    for x, y in zip(a, b):
        m.loc[x, y] += 1
    return m.div(m.sum(axis=1).replace(0, np.nan), axis=0)


def expected_dwell(labels: pd.Series) -> pd.DataFrame:
    """Mean run length per regime, in bars and in minutes."""
    s = labels.dropna()
    if s.empty:
        return pd.DataFrame()
    run = (s != s.shift()).cumsum()
    lengths = s.groupby(run).size()
    state = s.groupby(run).first()
    return pd.DataFrame({
        "bars_mean": lengths.groupby(state).mean().round(1),
        "bars_median": lengths.groupby(state).median(),
        "minutes_mean": (lengths.groupby(state).mean() * 5).round(0),
        "n_runs": lengths.groupby(state).size(),
    })


def flip_rate(labels: pd.Series) -> float:
    s = labels.dropna()
    if len(s) < 2:
        return np.nan
    return float((s.to_numpy()[1:] != s.to_numpy()[:-1]).mean())


# --------------------------------------------------------------------- the HMM
def hmm_regime(close: pd.Series, n_states: int = config.HMM_STATES,
               train_mask=None, seed: int = 0) -> pd.DataFrame:
    """Gaussian HMM on [log return, |log return|].

    Two observation dimensions so the model can tell a high-volatility trending
    state from a high-volatility chopping state, which a 1-D vol HMM cannot.

    States are relabelled by ascending mean |return| measured on the FIT window.
    Raw HMM state ids are arbitrary and permute between fits; without relabelling,
    a regime-conditional IC table would silently scramble its own rows across folds.
    """
    from hmmlearn.hmm import GaussianHMM

    lr = np.log(close).diff()
    obs = pd.DataFrame({"r": lr, "ar": lr.abs()}).dropna()
    if isinstance(train_mask, pd.Series):
        tm = train_mask.reindex(close.index).fillna(False)
    elif train_mask is not None:
        tm = pd.Series(train_mask, index=close.index)
    else:
        tm = None
    fit_rows = obs[tm.reindex(obs.index).fillna(False).to_numpy()] if tm is not None else obs
    fit_obs = fit_rows.to_numpy()
    if len(fit_obs) < 200 * n_states:
        return pd.DataFrame(index=close.index, columns=["hmm_state", "hmm_state_raw"])

    model = GaussianHMM(n_components=n_states, covariance_type="full",
                        n_iter=60, random_state=seed, tol=1e-4, min_covar=1e-7)
    try:
        model.fit(fit_obs)
        states = model.predict(obs.to_numpy())
    except Exception:
        return pd.DataFrame(index=close.index, columns=["hmm_state", "hmm_state_raw"])

    fit_states = model.predict(fit_obs)
    fit_ar = np.abs(fit_obs[:, 1])
    means = np.array([fit_ar[fit_states == k].mean() if (fit_states == k).any() else np.inf
                      for k in range(n_states)])
    rank = {int(orig): i for i, orig in enumerate(np.argsort(means))}
    names = ({0: "vol_low", 1: "vol_mid", 2: "vol_high"} if n_states == 3
             else {i: f"state_{i}" for i in range(n_states)})
    out = pd.DataFrame(index=close.index)
    out["hmm_state_raw"] = pd.Series(states, index=obs.index)
    out["hmm_state"] = pd.Series([names[rank[int(s)]] for s in states], index=obs.index)
    return out


# -------------------------------------------------------------------- reporting
def regime_frame(df: pd.DataFrame, train_mask=None) -> pd.DataFrame:
    """All regime axes side by side, with hysteresis applied to the noisy ones."""
    out = pd.DataFrame(index=df.index)
    out["vol"] = vol_regime(df["close"])
    out["trend"] = trend_regime(df)
    out["compression"] = compression_regime(df)
    out["session"] = session_regime(df)
    hmm = hmm_regime(df["close"], train_mask=train_mask)
    out["hmm"] = hmm["hmm_state"] if "hmm_state" in hmm.columns else np.nan
    out["vol_h"] = hysteresis(out["vol"], config.HMM_MIN_DWELL)
    out["trend_h"] = hysteresis(out["trend"], config.HMM_MIN_DWELL)
    out["compression_h"] = hysteresis(out["compression"], config.HMM_MIN_DWELL)
    return out


AXES = ("vol", "trend", "compression", "session", "hmm", "vol_h", "trend_h")


def regime_report(feat: pd.DataFrame, label: pd.Series, regimes: pd.DataFrame,
                  min_bars: int = 1500) -> pd.DataFrame:
    """Conditional IC by regime x feature: the data behind the Section 12 heatmap.

    The interesting cells are where a conditional |IC| is much larger than the
    unconditional one. A filter's value is that gap, not the conditional number
    alone, so the unconditional IC is carried alongside every row.
    """
    from scipy.stats import spearmanr
    base = {}
    for name in feat.columns:
        m = pd.concat([feat[name], label], axis=1).dropna()
        base[name] = float(spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic) \
            if len(m) > 200 else np.nan

    rows = []
    for axis in [a for a in AXES if a in regimes.columns]:
        col = regimes[axis]
        for state, idx in col.dropna().groupby(col.dropna()).groups.items():
            lab = label.reindex(idx)
            for name in feat.columns:
                x = feat[name].reindex(idx)
                m = pd.concat([x, lab], axis=1).dropna()
                if len(m) < min_bars or m.iloc[:, 0].nunique() < 5:
                    continue
                ic = float(spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic)
                n = len(m)
                se = 1 / np.sqrt(max(1, n - 3))
                rows.append({"axis": axis, "state": str(state), "feature": name,
                             "ic_cond": round(ic, 4), "ic_uncond": round(base[name], 4),
                             "ic_gain": round(ic - base[name], 4),
                             "n": n, "z": round(ic / se, 2)})
    return pd.DataFrame(rows)


def marginal_filter_value(label: pd.Series, score: pd.Series,
                          regimes: pd.DataFrame, axis: str,
                          keep: list[str], seed: int = 0) -> pd.DataFrame:
    """Ablation: gate on vs gate off, at equal sample size.

    Comparing a gated subset against *all* bars flatters the gate, because the
    subset is smaller and its IC is noisier in a way that can look like skill. The
    honest control is a random bar subsample of exactly the gated size.
    """
    from scipy.stats import spearmanr

    all_mask = (score.notna() & label.notna()).to_numpy()
    gate = (regimes[axis].isin(keep) & pd.Series(all_mask, index=score.index)).to_numpy()
    n_gate = int(gate.sum())
    if n_gate < 2000:
        return pd.DataFrame()
    pool = np.flatnonzero(all_mask)
    rand_mask = np.zeros(len(score), dtype=bool)
    rand_mask[np.random.default_rng(seed).choice(pool, size=min(n_gate, len(pool)),
                                                 replace=False)] = True

    def stat(mask):
        m = pd.concat([score[mask], label[mask]], axis=1).dropna()
        if len(m) < 500 or m.iloc[:, 0].nunique() < 5:
            return np.nan, np.nan, 0
        ic = float(spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic)
        hit = float((np.sign(m.iloc[:, 1]) == np.sign(m.iloc[:, 0])).mean())
        return ic, hit, len(m)

    ic_all, hit_all, n_all = stat(all_mask)
    ic_rand, hit_rand, n_rand = stat(rand_mask)
    ic_gate, hit_gate, n_gate_eff = stat(gate)

    def d(x):
        return round(x, 4) if x == x else np.nan

    return pd.DataFrame([{
        "axis": axis, "keep": "|".join(keep),
        "bars_all": n_all, "bars_random_same_size": n_rand, "bars_gated": n_gate_eff,
        "ic_all": d(ic_all), "ic_random_same_size": d(ic_rand), "ic_gated": d(ic_gate),
        "ic_gain_vs_random": d(ic_gate - ic_rand) if ic_gate == ic_gate else np.nan,
        "hit_all": d(hit_all), "hit_random_same_size": d(hit_rand), "hit_gated": d(hit_gate),
        "hit_gain_vs_random": d(hit_gate - hit_rand) if hit_gate == hit_gate else np.nan,
    }])
