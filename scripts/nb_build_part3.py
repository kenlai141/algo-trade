"""Part III - Regimes (§10-12): taxonomy, persistence, conditional value.

The `regimes` frame carries the rule-based axes (vol/trend/compression/session) plus the
statistical HMM. The HMM here is the full-sample descriptive fit; §17 uses the per-fold
(hmm_fN) fits so the walk-forward never sees a state label derived from future bars.
"""
from nb_lib import md, code


def part3():
    return [
        md("""## §10 Regime taxonomy

Four causal axes plus a statistical one, per the design: **trend** (ADX/EMA), **volatility**
(realised-vol percentile), **range state** (NR compression), **time** (session), and the
**Gaussian-HMM** over [log return, |log return|]. The premise from §0 is that raw 5-min returns
are near-efficient, so the only place an edge can live is *conditional* — a feature that is
worthless on average but reliable inside one state.

**HMM caveat, stated not hidden:** the HMM is fitted per training fold and applied forward; the
full-sample `hmm` column here is descriptive only. Raw HMM state ids are arbitrary across fits, so
states are re-mapped by mean |return| (low/mid/high-vol) to keep numbering stable — otherwise a
regime-conditional IC would silently scramble between folds.
"""),
        code('''for axis in ["trend", "vol", "compression", "hmm"]:
    if axis in regimes.columns:
        vc = regimes[axis].value_counts()
        print(f"[{axis}] state occupancy:")
        print(vc.to_string())
        print()'''),
        code('''# per-state forward return / movement, on the primary label - which states actually pay?
lab = LABEL.reindex(regimes.index)
mv = np.log(bars["close"]).diff().abs().reindex(regimes.index)
rows = []
for axis in ["trend", "vol", "compression", "hmm"]:
    if axis not in regimes.columns:
        continue
    g = pd.DataFrame({"lab": lab, "mv": mv, "s": regimes[axis]}).dropna()
    for s, sub in g.groupby("s"):
        rows.append({"axis": axis, "state": s, "n": len(sub),
                     "mean_fwd_ret_bps": round(sub["lab"].mean() * 1e4, 3),
                     "mean_abs_move_bps": round(sub["mv"].mean() * 1e4, 2)})
pd.DataFrame(rows)'''),
        code('''# a regime panel over price: shade the vol-high state so the reader sees it is not random
fig, ax = plt.subplots(figsize=(13, 4))
ax.plot(bars.index, bars["close"], lw=0.4, color="#333")
hi = regimes["vol"] == "vol_high"
ax.fill_between(bars.index, bars["close"].min(), bars["close"].max(),
                where=hi.reindex(bars.index).fillna(False), color="#b3261e", alpha=0.15,
                step="mid", label="vol_high regime")
ax.legend(loc="upper left"); ax.set_title("vol_high regime overlaid on price")
plt.tight_layout(); plt.show()'''),
        code('''# rolling realised-volatility through time, with the vol_regime bands shaded in.
# The three band edges are the exact 30/70/90 rolling percentiles regime.vol_regime uses to
# bucket vol_low/mid/high/extreme, so the shaded zones ARE the axis every conditional test gates on.
lr = np.log(bars["close"]).diff()
ANN = np.sqrt(config.SHARPE_ANNUAL_BARS)
rv = lr.rolling(config.BARS_PER_DAY, min_periods=config.BARS_PER_DAY).std() * ANN * 100
win = config.BARS_PER_DAY * 20
mp = max(config.BARS_PER_DAY, win // 4)
lo = rv.rolling(win, min_periods=mp).quantile(0.30)
hi = rv.rolling(win, min_periods=mp).quantile(0.70)
ex = rv.rolling(win, min_periods=mp).quantile(0.90)
cap = float(np.nanpercentile(rv.dropna(), 99))
rv_s = rv.rolling(win, min_periods=config.BARS_PER_DAY).mean()
fig, ax = plt.subplots(2, 1, figsize=(13, 6.5), sharex=True,
                       gridspec_kw={"height_ratios": [1, 1.6]})
ax[0].plot(bars.index, bars["close"], lw=0.5, color="#7a5c00")
ax[0].set_yscale("log"); ax[0].set_ylabel("close (USD, log)")
ax[0].set_title("XAUUSD M5 - price (top) vs annualised realised volatility with vol_regime bands (bottom)")
ax[1].fill_between(rv.index, 0, lo, color="#2e7d32", alpha=0.10, step="mid", label="vol_low")
ax[1].fill_between(rv.index, lo, hi, color="#f9a825", alpha=0.14, step="mid", label="vol_mid")
ax[1].fill_between(rv.index, hi, ex, color="#ef6c00", alpha=0.16, step="mid", label="vol_high")
ax[1].fill_between(rv.index, ex, cap, color="#b3261e", alpha=0.20, step="mid", label="vol_extreme")
ax[1].plot(rv.index, rv.clip(upper=cap), lw=0.4, color="#616161", alpha=0.7, label="1-day RV")
ax[1].plot(rv_s.index, rv_s, lw=1.4, color="#1d4ed8", label="20-day mean RV")
ax[1].set_ylim(0, cap); ax[1].set_ylabel("ann. vol (%)")
ax[1].legend(loc="upper left", fontsize=8, ncol=3); ax[1].grid(alpha=0.2)
print(f"bands = 30/70/90 rolling percentiles of 1-day RV (win={win} bars): median edges "
      f"lo={lo.median():.0f}% hi={hi.median():.0f}% ex={ex.median():.0f}%; y-cap {cap:.0f}% "
      f"clips the Feb-2026 spike. Current 20-day mean RV: {rv_s.iloc[-1]:.0f}%.")
plt.tight_layout(); plt.show()'''),

        md("""## §11 Persistence & whipsaw

A regime that flips every bar is noise wearing a label. We measure the transition matrix, the
expected dwell time, and the raw flip rate, then show what the `hysteresis` minimum-dwell filter
does to them. A gate that cannot hold a state for a dozen bars cannot gate a 15-minute trade.
"""),
        code('''axis = "trend" if "trend" in regimes.columns else regimes.columns[0]
raw = regimes[axis].dropna()
T = R.transitions(raw)
print(f"row-stochastic transition matrix for [{axis}] (row = from, col = to):")
print(T.round(3).to_string())
print(f"\\nexpected dwell (bars) per state:")
print(R.expected_dwell(raw).round(1).to_string())
print(f"\\nraw flip rate: {R.flip_rate(raw):.4f}")'''),
        code('''# hysteresis: enforce a minimum dwell and show the flip rate fall
dwell = config.HMM_MIN_DWELL
sm = R.hysteresis(raw, min_dwell=dwell)
pair = pd.DataFrame({"raw_flip": raw != raw.shift(), "smooth_flip": sm != sm.shift()})
print(f"flips before hysteresis: {int(pair['raw_flip'].sum())}   "
      f"after min_dwell={dwell}: {int(pair['smooth_flip'].sum())}")
fig, ax = plt.subplots(2, 1, figsize=(13, 5), sharex=True)
ax[0].plot(raw.index, pd.factorize(raw)[0], lw=0.4, color="#b91c1c")
ax[0].set_title(f"raw {axis} states")
ax[1].plot(sm.index, pd.factorize(sm)[0], lw=0.8, color="#0f766e")
ax[1].set_title(f"hysteresis {axis} states (min_dwell={dwell}) - fewer, longer holds")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()'''),

        md("""## §12 Conditional IC & the marginal value of a gate

Two questions. First: does a feature's IC change across regimes (the conditional-IC heatmap)?
Second, and harder: does adding a regime gate actually *improve* the signal versus an ungated
run on the same bars — or does it just cut the sample? `marginal_filter_value` is an ablation:
gated vs ungated vs a random same-size control, so a gate that only helps by shrinking n is
caught.
"""),
        code('''# conditional-IC heatmap: top stable features x regime states
fs_tbl = load("fold_stability")
top = fs_tbl.loc[fs_tbl["kept"].astype(bool)].sort_values("ic_mean",
      key=lambda s: s.abs(), ascending=False)["feature"].head(12).tolist()
top = [c for c in top if c in gated.columns]
rr = R.regime_report(gated[top], LABEL, regimes[["trend", "vol", "compression"]], min_bars=1500)
pivot = rr.pivot_table(index="feature", columns=["axis", "state"], values="ic_cond")
fig, ax = plt.subplots(figsize=(12, 5.5))
im = ax.imshow(pivot.fillna(0).values, cmap="RdBu_r", vmin=-0.15, vmax=0.15, aspect="auto")
ax.set_xticks(range(len(pivot.columns)))
ax.set_xticklabels([f"{a}\\n{s}" for a, s in pivot.columns], rotation=0, fontsize=7)
ax.set_yticks(range(len(pivot))); ax.set_yticklabels(pivot.index, fontsize=8)
fig.colorbar(im, fraction=0.03); ax.set_title("conditional IC (feature x regime state)")
plt.tight_layout(); plt.show()'''),
        code('''# marginal value of each regime axis as a GATE, on the strongest stable feature
if top:
    sig = S.zscore_causal(gated[top[0]], config.ZSCORE_WINDOW)
    out = []
    for axis, keep in [("trend", ["trend_up"]), ("trend", ["trend_down"]),
                       ("vol", ["vol_high"]), ("compression", ["compressed"])]:
        if axis in regimes.columns:
            out.append(R.marginal_filter_value(LABEL, sig, regimes, axis=axis, keep=keep))
    mv = pd.concat(out, ignore_index=True)
    cols = [c for c in ["axis", "keep", "bars_gated", "ic_all", "ic_gated",
                        "ic_gain_vs_random", "hit_gain_vs_random"] if c in mv.columns]
    print(f"gate = strongest stable feature [{top[0]}]. ic_gain_vs_random > 0 means the regime "
          "adds value beyond just selecting fewer bars.")
    mv[cols]
else:
    print("no stable features survived to test a gate")'''),
        code('''# regime-as-feature vs regime-as-gate: report where gating helps and where it only shrinks n
print("Read the ablation above with the §0 prior in mind: a positive ic_gain_vs_random is a real "
      "conditional edge; a positive ic_gain but ~zero ic_gain_vs_random means the gate just cut "
      "the sample and flattered the metric. Only gates that beat the same-size random control are "
      "carried into §17.")'''),
    ]
