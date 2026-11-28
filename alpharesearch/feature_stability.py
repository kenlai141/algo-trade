"""Feature redundancy and distributional drift.

A 95-feature frame built from one price series is not 95 independent bets; it is
perhaps eight. Modelling all of them as if they were independent inflates apparent
significance and makes the walk-forward Sharpe mean nothing. This module measures
the effective dimensionality and kills features whose distribution moves between
folds, which is drift rather than signal.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, spearmanr

from . import config


def psi(base: pd.Series, test: pd.Series, bins: int = 20) -> float:
    """Population Stability Index on quantile bins of `base`.

    Empty test bins are floored at 1e-4 rather than dropped: dropping them silently
    understates drift, and PSI is meant to be a conservative alarm.
    """
    b = pd.Series(base).dropna().to_numpy(dtype=float)
    t = pd.Series(test).dropna().to_numpy(dtype=float)
    if len(b) < bins * 5 or len(t) < bins * 5:
        return np.nan
    edges = np.quantile(b, np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    if len(edges) < 3:
        return np.nan
    edges[0], edges[-1] = -np.inf, np.inf
    pb, _ = np.histogram(b, edges)
    pt, _ = np.histogram(t, edges)
    pb = pb / pb.sum()
    pt = pt / pt.sum()
    pb = np.clip(pb, 1e-4, None)
    pt = np.clip(pt, 1e-4, None)
    return float(np.sum((pt - pb) * np.log(pt / pb)))


def ks_drift(base: pd.Series, test: pd.Series) -> tuple[float, float]:
    a = pd.Series(base).dropna()
    b = pd.Series(test).dropna()
    if len(a) < 50 or len(b) < 50:
        return np.nan, np.nan
    r = ks_2samp(a, b)
    return float(r.statistic), float(r.pvalue)


def vif(df: pd.DataFrame) -> pd.Series:
    """Variance Inflation Factor per column. >10 is a collinearity problem;
    >100 means the column is a linear copy of another."""
    x = df.dropna().to_numpy(dtype=float)
    names = list(df.columns)
    out = {}
    for i, nm in enumerate(names):
        others = np.delete(x, i, axis=1)
        y = x[:, i]
        if others.shape[1] == 0 or np.allclose(y.std(), 0):
            out[nm] = np.nan
            continue
        A = np.column_stack([np.ones(len(y)), others])
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        resid = y - A @ beta
        ss_res = float(np.sum(resid ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else np.nan
        if not np.isfinite(r2):
            out[nm] = np.nan
        else:
            out[nm] = np.inf if r2 >= 1 - 1e-10 else 1 / (1 - r2)
    return pd.Series(out, dtype=float)


def cluster_redundant(df: pd.DataFrame, label: pd.Series | None = None,
                      thresh: float = config.REDUNDANCY_THRESH
                      ) -> tuple[list[str], list[str], pd.DataFrame]:
    """Group features whose |Spearman rho| exceeds `thresh`, keep one per group.

    The representative is the member with the highest |univariate IC| against
    `label`, so the surviving column is the informative one rather than an
    arbitrary alphabetical pick.
    """
    from scipy.cluster.hierarchy import fcluster, linkage
    from scipy.spatial.distance import squareform

    cols = list(df.columns)
    if len(cols) < 2:
        return cols, [], pd.DataFrame(columns=["cluster", "kept", "dropped"])
    # copy=True: pandas may hand back a read-only view, and fill_diagonal writes
    c = np.array(df.corr(method="spearman").abs().fillna(0).to_numpy(), dtype=float)
    np.fill_diagonal(c, 1.0)
    dist = 1 - c
    dist = (dist + dist.T) / 2
    np.fill_diagonal(dist, 0.0)
    Z = linkage(squareform(dist, checks=False), method="average")
    groups = fcluster(Z, t=1 - thresh, criterion="distance")

    ics = {}
    if label is not None:
        for nm in cols:
            m = pd.concat([df[nm], label], axis=1).dropna()
            ics[nm] = abs(float(spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic)) \
                if len(m) > 100 else -1.0
    else:
        ics = {nm: 0.0 for nm in cols}

    kept, dropped, rows = [], [], []
    for g in np.unique(groups):
        members = [cols[i] for i in range(len(cols)) if groups[i] == g]
        rep = max(members, key=lambda m: ics[m])
        rest = [m for m in members if m != rep]
        kept.append(rep)
        dropped.extend(rest)
        rows.append({"cluster": int(g), "size": len(members), "kept": rep,
                     "dropped": ", ".join(rest) if rest else "",
                     "max_abs_rho": round(float(np.nanmax(c[
                         [cols.index(m) for m in members]][:,
                         [cols.index(m) for m in members]])), 3)})
    return kept, dropped, pd.DataFrame(rows)


def forward_fill_safety(feat: pd.DataFrame, max_gap: int = config.MAX_NAN_FFILL
                        ) -> pd.DataFrame:
    """Bridge NaNs created by inter-session gaps, but never across a long holiday.

    A 3-hour break should not inherit a stale z-score, and a NaN run that spans a
    weekend must stay NaN rather than become a constant the model latches onto.
    """
    out = {}
    for name in feat.columns:
        s = feat[name]
        run_end = s.notna().cumsum()
        run_len = s.isna().groupby(run_end).transform("size")
        filled = s.ffill()
        keep = run_len <= max_gap
        out[name] = filled.where(keep & filled.notna(), np.nan)
    return pd.DataFrame(out, index=feat.index)


def fold_stability(feat: pd.DataFrame, label: pd.Series, folds: list[tuple],
                   base_slice: slice | None = None) -> pd.DataFrame:
    """Per-feature drift and IC-consistency across walk-forward folds.

    `folds` is a list of (train_positions, test_positions) integer index arrays from
    evaluation.purged_walk_forward. A feature is kept only if the sign of its IC is
    consistent across folds and its distribution has not materially moved.
    """
    rows = []
    ics_by_feat = {c: [] for c in feat.columns}
    psi_by_feat = {c: [] for c in feat.columns}
    base = feat.iloc[base_slice or slice(0, len(feat) // 4)]
    for _, test in folds:
        if len(test) < 200:
            continue
        sub = feat.iloc[test]
        lab = label.iloc[test]
        for name in feat.columns:
            m = pd.concat([sub[name], lab], axis=1).dropna()
            if len(m) > 200 and m.iloc[:, 0].nunique() > 5:
                ics_by_feat[name].append(
                    float(spearmanr(m.iloc[:, 0], m.iloc[:, 1]).statistic))
            else:
                ics_by_feat[name].append(np.nan)
            psi_by_feat[name].append(psi(base[name], sub[name]))

    for name in feat.columns:
        ic = np.array(ics_by_feat[name], dtype=float)
        ps = np.array(psi_by_feat[name], dtype=float)
        ok = ~np.isnan(ic)
        consist = float(np.mean(np.sign(ic[ok]) == np.sign(np.nanmean(ic[ok])))) if ok.any() else 0.0
        rows.append({
            "feature": name,
            "ic_mean": round(float(np.nanmean(ic)), 4) if ok.any() else np.nan,
            "ic_std": round(float(np.nanstd(ic)), 4) if ok.sum() > 1 else np.nan,
            "ic_t": round(float(np.nanmean(ic) / (np.nanstd(ic) / np.sqrt(ok.sum())))
                          if ok.sum() > 2 and np.nanstd(ic) > 0 else np.nan, 2),
            "sign_consistency": round(consist, 2),
            "psi_max": round(float(np.nanmax(ps)), 3) if np.isfinite(ps).any() else np.nan,
            "n_folds_ic": int(ok.sum()),
        })
    out = pd.DataFrame(rows)
    out["kept"] = ((out["sign_consistency"] >= config.STABILITY_MIN_SIGN_CONSISTENCY)
                   & (out["psi_max"].fillna(1) < config.STABILITY_MAX_PSI)
                   & (out["n_folds_ic"] >= max(2, len(folds) - 1)))
    out["reason"] = np.where(out["kept"], "", np.where(
        out["sign_consistency"] < config.STABILITY_MIN_SIGN_CONSISTENCY,
        "IC sign unstable across folds", "distribution drift (PSI)"))
    return out


def effective_dimensions(feat: pd.DataFrame, keep_ratio: float = 0.90) -> dict:
    """PCA on the correlation matrix: how many bets is this frame actually making?"""
    x = feat.dropna()
    if x.shape[1] < 2 or len(x) < 100:
        return {"n_features": feat.shape[1], "n_components_90pct": np.nan}
    x = (x - x.mean()) / x.std().replace(0, np.nan)
    x = x.dropna(axis=1)
    corr = np.corrcoef(x.to_numpy().T)
    ev = np.linalg.eigvalsh(np.nan_to_num(corr))[::-1]
    ev = np.clip(ev, 0, None)
    share = np.cumsum(ev) / ev.sum()
    return {
        "n_features": int(x.shape[1]),
        "n_components_90pct": int(np.searchsorted(share, keep_ratio) + 1),
        "pc1_variance": round(float(ev[0] / ev.sum()), 3),
        "pc1_pc2_ratio": round(float(ev[0] / ev[1]) if ev[1] > 0 else np.inf, 2),
    }
