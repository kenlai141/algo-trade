"""Part II - Features (§6-9): dictionary, stationarity gate, redundancy, drift/stability.

All heavy passes were done once in build_cache.py; the notebook reads the persisted frames
(`stat`, `redundancy`, `fold_stability`, `gated`) so a section cannot silently re-run an
estimator with different arguments than the section next to it.
"""
from nb_lib import md, code


def part2():
    return [
        md("""## §6 Feature dictionary

Every feature is registered in `FEATURE_SPECS` (name → formula) and `FAMILY` (name → group).
No feature enters the model without both, so the table below *is* the feature set — there is no
hidden column. The NaN profile matters: a feature that is mostly NaN late in the sample was
killed by the warm-up or a divide-by-zero, and cannot be trusted at the edges.
"""),
        code('''fam = pd.Series(F.FAMILY)
spec = pd.Series(F.FEATURE_SPECS, name="formula")
dic = pd.DataFrame({"family": fam, "formula": spec})
dic["present_in_gated"] = [c in gated.columns for c in dic.index]
print(f"{len(dic)} registered features across {dic['family'].nunique()} families:")
print(dic["family"].value_counts().to_string())
dic.head(20)'''),
        code('''# NaN profile: warm-up vs structural missingness, on the raw feature frame
nanp = (feat.isna().mean() * 100).sort_values(ascending=False)
prof = pd.DataFrame({"nan_pct": nanp.round(1)}).head(15)
print("features with the highest overall NaN share (expect large values only for long windows):")
prof
print(f"\\nfeatures fully populated after warm-up (<1% NaN): {int((feat.isna().mean() < 0.01).sum())}/{feat.shape[1]}")'''),

        md("""## §7 Stationarity gate

This is the anti-trend-beta-masquerade section. A feature with a unit root carries the +113%
peak-to-trough price drift (≈ +48% net after the ≈ −30% retrace off the Jan-2026 high), so its
in-sample IC is a *price-trend artifact*, not a signal. For each feature we
run ADF (reject ⇒ stationary) and KPSS (fail-to-reject ⇒ stationary) on the raw series, pick the
mildest transform from `TRANSFORMS` that makes it stationary, and only then score it. The gate is
what turns "momentum alpha" back into "gold went up".
"""),
        code('''# stat was produced by build_cache: raw vs transformed unit-root tests + chosen transform
print(f"gate result: {int(stat['kept'].sum())}/{len(stat)} features survived; "
      f"{(stat['transform'] != 'none').sum() if 'transform' in stat else 'n/a'} "
      "required a transform")
print("\\ntransforms chosen (count):")
print(stat["transform"].value_counts().to_string())
killed = stat.index[~stat["kept"].astype(bool)].tolist()
print(f"\\nkilled outright: {killed}")'''),
        code('''# the scatter that makes the gate visible: raw ADF p vs raw KPSS p. Points in the
# top-left "both agree stationary" box pass untransformed; the rest are transformed or cut.
fig, ax = plt.subplots(figsize=(6, 6))
adf, kps = stat["adf_p_raw"].clip(0, 1), stat["kpss_p_raw"].clip(0, 1)
colors = np.where(stat["kept"].astype(bool), "#0f766e", "#b91c1c")
ax.scatter(adf, kps, c=colors, s=28, alpha=0.8)
ax.axhline(0.05, color="grey", ls="--", lw=1); ax.axvline(0.05, color="grey", ls="--", lw=1)
ax.set_xlabel("ADF p (raw): high = unit root present")
ax.set_ylabel("KPSS p (raw): low = unit root present")
ax.set_title("stationarity gate: green = kept, red = killed")
plt.tight_layout(); plt.show()'''),
        code('''# before/after a transform, on the feature most tempted to fake momentum: a price-level proxy
cand = [c for c in stat.index if "ratio" in c or "dist" in c]
rep = cand[0] if cand else stat.index[0]
row = stat.loc[rep]
raw = feat[rep].dropna()
aft = gated[rep].dropna() if rep in gated.columns else raw
fig, ax = plt.subplots(1, 2, figsize=(12, 3.2))
ax[0].plot(raw.index, raw.values, lw=0.5, color="#b91c1c")
ax[0].set_title(f"{rep}: raw (ADF p={row['adf_p_raw']:.3f})")
ax[1].plot(aft.index, aft.values, lw=0.5, color="#0f766e")
ax[1].set_title(f"{rep}: {row['transform']} (ADF p={row['adf_p_after']:.3f})")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()'''),
        code('''# did the gate actually lower spurious IC? compare raw-IC vs transformed-IC across features
ic_delta = (stat["ic_after"].abs() - stat["ic_raw"].abs())
print(f"features whose |IC| FELL after stationarisation: {int((ic_delta < 0).sum())}/{len(stat)}")
print(f"mean |IC| raw {stat['ic_raw'].abs().mean():.4f} -> transformed {stat['ic_after'].abs().mean():.4f}")
print("A large drop is the drift-confound being removed, not alpha lost — a feature that only "
      "predicted because it rode the trend should lose IC here.")'''),

        md("""## §8 Redundancy & effective dimensionality

95 engineered features are not 95 independent bets. Highly correlated features duplicate the same
exposure and inflate the trial count without adding information. We cluster on |Spearman| distance,
keep the highest-|IC| representative per cluster, and report how many *independent* bets actually
remain (PCA effective dimensionality).
"""),
        code('''# redundancy was clustered in build_cache against the primary label
red = load("redundancy")
print(f"{len(red)} clusters on the gated frame; representatives kept, duplicates dropped")
red.sort_values("size", ascending=False).head(20)'''),
        code('''# subsample for an O(94^2) correlation heatmap that renders legibly
sub = gated.sample(min(6000, len(gated)), random_state=0).dropna(axis=1, how="all")
corr = sub.corr(method="spearman")
fig, ax = plt.subplots(figsize=(11, 9))
im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
ax.set_xticks(range(len(corr))); ax.set_yticks(range(len(corr)))
lab_sz = max(1, len(corr) // 60)
ax.set_xticklabels(corr.index, rotation=90, fontsize=6 if len(corr) > 40 else 8)
ax.set_yticklabels(corr.index, fontsize=6 if len(corr) > 40 else 8)
fig.colorbar(im, fraction=0.04); ax.set_title("Spearman correlation, gated features (subsampled)")
plt.tight_layout(); plt.show()'''),
        code('''# VIF on the cluster representatives only — VIF on raw duplicates is meaningless (→ ∞)
reps = [c for c in red["kept"].dropna().tolist() if c in gated.columns]
reps = reps[:30]   # keep the regression well-conditioned and fast
v = FS.vif(gated[reps].dropna()) if reps else pd.Series(dtype=float)
print(f"cluster representatives scored: {len(reps)}; VIF > 10 indicates residual collinearity:")
print(v.sort_values(ascending=False).head(12).round(2).to_string() if len(v) else "n/a")'''),
        code('''# effective dimensionality straight from the manifest (PCA on the gated frame)
man = __import__("json").loads((CACHE / "manifest.json").read_text())
ed = man["effective_dimensions"]
print(f"gated features: {ed['n_features']}")
print(f"PCs for 90% variance: {ed['n_components_90pct']}")
print(f"PC1 variance share: {ed['pc1_variance']:.3f} | PC1/PC2 ratio: {ed['pc1_pc2_ratio']:.2f}")
print(f"-> {ed['n_features']} engineered features reduce to roughly {ed['n_components_90pct']} "
      f"independent bets. The honest trial count for the Deflated Sharpe (§21) is built from the "
      f"distinct (feature x transform x horizon x threshold x regime) configs actually scored, "
      f"not from {ed['n_features']}.")'''),

        md("""## §9 Drift & temporal stability

A feature that only works in one era is a curve fit. `fold_stability` scores each feature's rolling
IC **per walk-forward fold**: the mean, its spread, the sign-consistency across folds, and the PSI
of its distribution versus fold 0. A feature is kept only if sign-consistency ≥ 0.6 and max PSI
< 0.25. The kill list with reasons is printed — this is where quiet instability is made loud.
"""),
        code('''fs = load("fold_stability")
print(f"stability verdict: {int(fs['kept'].astype(bool).sum())}/{len(fs)} features kept "
      f"across folds")
print("\\nkill list (reason):")
kl = fs.loc[~fs["kept"].astype(bool), ["feature", "sign_consistency", "psi_max", "reason"]]
kl.sort_values("sign_consistency").head(25)'''),
        code('''fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
sc = fs["sign_consistency"].dropna()
ax[0].hist(sc, bins=20, color="#1d4ed8", alpha=0.85)
ax[0].axvline(config.STABILITY_MIN_SIGN_CONSISTENCY, color="red", ls="--")
ax[0].set_title("fold-wise IC sign-consistency (line = 0.60 keep threshold)")
ax[0].set_xlabel("share of folds with the same IC sign")
pm = fs["psi_max"].dropna()
ax[1].hist(pm, bins=20, color="#b3261e", alpha=0.85)
ax[1].axvline(config.STABILITY_MAX_PSI, color="black", ls="--")
ax[1].set_title("max PSI vs fold 0 (line = 0.25 drift threshold)")
ax[1].set_xlabel("PSI")
plt.tight_layout(); plt.show()'''),
    ]
