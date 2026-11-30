"""Part IV - Signals (§13-17): univariate IC, threshold calibration, sizing, multivariate,
purged walk-forward.

This is where the deflated-Sharpe trial counter (config.TRIALS) is incremented: every distinct
(feature x transform x horizon x threshold x regime) configuration scored here is a trial, and §21
prices the headline result against that honest count. Under-scoring trials is how a hunt turns into
a false positive.
"""
from nb_lib import md, code


def part4():
    return [
        md("""## §13 Univariate skill: IC and Newey-West significance, per horizon

Rank correlation (IC) of each gated feature against the forward label, averaged over rolling
windows, with a **Newey-West HAC** t-statistic. Naive t-stats on overlapping rolling ICs are
inflated by the overlap; HAC corrects it. This is also the first trial accounting — 94 features ×
5 horizons is ~470 configurations, and the Deflated Sharpe must know that.
"""),
        code('''ic_tbl = load("ic")
# every (feature x horizon) scored is a trial the DSR must pay for
config.TRIALS += len(ic_tbl)   # running accumulator; §21's DSR reads the final value (500)
prim = ic_tbl[ic_tbl["horizon"] == config.PRIMARY_HORIZON].copy()
prim = prim.sort_values("ic_t_nw", key=lambda s: s.abs(), ascending=False)
print(f"scored {len(ic_tbl)} feature-horizon configs (config.TRIALS now = {config.TRIALS})")
print(f"primary horizon [{config.PRIMARY_HORIZON}]: features with |NW t| > 3: "
      f"{int((prim['ic_t_nw'].abs() > 3).sum())}/{len(prim)}")
prim[["feature", "ic_mean", "ic_t_nw", "ic_positive_share", "n_windows"]].head(20)'''),
        code('''# forest plot: IC with a rough +/-1.96*se band, primary horizon, top features by |t|
top = prim.head(22)
fig, ax = plt.subplots(figsize=(8, 7))
y = range(len(top))[::-1]
se = top["ic_std"].fillna(top["ic_std"].median()).values / np.sqrt(top["n_windows"].clip(lower=1).values)
ax.errorbar(top["ic_mean"], list(y), xerr=1.96 * se, fmt="o", color="#1d4ed8", ecolor="#93c5fd", ms=5)
ax.axvline(0, color="black", lw=1)
ax.set_yticks(list(y)); ax.set_yticklabels(top["feature"], fontsize=8)
ax.set_xlabel(f"rolling Spearman IC vs {config.PRIMARY_HORIZON} label")
ax.set_title("univariate IC, primary horizon (error bars are indicative, NW t in table is exact)")
plt.tight_layout(); plt.show()'''),
        code('''# IC decay across horizons for the strongest feature - does the edge persist or die fast?
best = prim.iloc[0]["feature"]
wide = ic_tbl[ic_tbl["feature"] == best].set_index("horizon")[["ic_mean", "ic_t_nw"]]
wide = wide.reindex(list(config.HORIZONS))
print(f"decay of [{best}] across horizons:")
print(wide.round(4).to_string())
fig, ax = plt.subplots(figsize=(7, 3.5))
ax.plot(wide.index, wide["ic_mean"].abs(), marker="o", color="#b3261e")
ax.set_ylabel("|IC|"); ax.set_xlabel("horizon"); ax.set_title(f"[{best}] IC decay by horizon")
plt.tight_layout(); plt.show()'''),

        md("""## §14 Threshold calibration: trade where EV is positive *net of cost*, on both tails

We do not pick a z-cut by eye, and we do not assume the trade direction. `score_direction` learns the
polarity from the rank correlation, then `curve_threshold` is run on **each tail independently** - the
upper tail traded with that sign, the lower tail against it - because a fade feature's edge lives in
the opposite tail from a trend feature's, and searching only the upper tail quietly makes every
negatively-predictive feature untradeable. Each run bins the signal by percentile, computes E[forward
return | bin] **net of the cost actually charged**, and bootstraps a 95% CI by trading-day blocks (so
one volatile week cannot fake a positive tail), returning the *knee*: the most permissive cut whose
net conditional EV clears zero. The two knees are wired through `two_sided_band` (which orders them so
each exit sits strictly inside its entry) and `hysteresis_band_dual` (one long/short state machine with
a neutral band between). Both tail sweeps count as trials for the Deflated Sharpe. The curve is plotted
with both knees so the choice is visible, not asserted.
"""),
        code('''feat_choice = best if best in gated.columns else prim.iloc[0]["feature"]
sig = S.zscore_causal(gated[feat_choice], config.ZSCORE_WINDOW)
cost = config.COST_ROUNDTURN / CLOSE
# direction is estimated, not assumed: learn the polarity, then search both tails (upper with
# that sign, lower against it) so a fade feature still trades the tail that actually pays.
d = S.score_direction(sig, LABEL)
sgn = d if d != 0 else 1
th_hi, ev_hi = S.curve_threshold(sig, LABEL, cost=cost, region="upper", sign=sgn, day=TRADING_DAY)
th_lo, ev_lo = S.curve_threshold(sig, LABEL, cost=cost, region="lower", sign=-sgn, day=TRADING_DAY)
# two independent tail sweeps = two configurations the DSR must pay for
config.TRIALS += 2
print(f"[{feat_choice}] estimated score direction: {d:+d}"
      + ("" if d != 0 else "  (too weak to sign; book defaults to long-upper/short-lower)"))
print(f"  upper-tail knee (traded {'long' if sgn > 0 else 'short'}): z >= "
      f"{th_hi if th_hi == th_hi else 'NONE (no net-positive upper tail)'}")
print(f"  lower-tail knee (traded {'short' if sgn > 0 else 'long'}): z <= "
      f"{th_lo if th_lo == th_lo else 'NONE (no net-positive lower tail)'}")
print("A NONE is a valid, honest result: that tail has no net-positive EV after cost.")
ev_hi.tail(12)[["pct_lo", "pct_hi", "sig_mid", "n", "ev_gross_bps", "cost_bps", "ev_net_bps",
                "ci95_lo_bps", "coverage"]]'''),
        code('''fig, ax = plt.subplots(figsize=(9, 4.5))
pl = ev_hi.dropna(subset=["ev_net_bps"])
ax.plot(pl["sig_mid"], pl["ev_gross_bps"], marker=".", ms=5, lw=0.6, color="#94a3b8", label="gross EV")
ax.plot(pl["sig_mid"], pl["ev_net_bps"], marker="o", ms=3, lw=1.0, color="#1d4ed8", label="net EV if long")
ax.plot(pl["sig_mid"], -pl["ev_gross_bps"] - pl["cost_bps"], marker="o", ms=3, lw=1.0,
        color="#b3261e", label="net EV if short")
ax.axhline(0, color="black", lw=1)
if th_hi == th_hi:
    ax.axvline(th_hi, color="#1d4ed8", ls="--", lw=1,
               label=f"upper knee z={th_hi:.2f} ({'long' if sgn > 0 else 'short'})")
if th_lo == th_lo:
    ax.axvline(th_lo, color="#b3261e", ls="--", lw=1,
               label=f"lower knee z={th_lo:.2f} ({'short' if sgn > 0 else 'long'})")
ax.set_xlabel("signal z-score bin (midpoint)"); ax.set_ylabel("E[forward ret] (bps)")
ax.set_title(f"[{feat_choice}] net-of-cost EV by tail - where does each side pay?")
ax.legend(fontsize=8); plt.tight_layout(); plt.show()'''),
        code('''# One long/short state machine from both knees. two_sided_band orders the four thresholds so
# each exit sits strictly inside its entry; a tail with no knee is disabled at +/-inf, so the
# machine degrades to long-only / short-only rather than to noise. Orienting by the estimated
# sign is what lets a fade feature trade its profitable tail instead of being untradeable.
bth = S.two_sided_band(th_hi, th_lo, ev_hi, bins=1)
if all(np.isnan(x) for x in bth):
    # neither tail cleared net-of-cost: keep a symmetric default book so §15-§21 follow one
    # concrete strategy end-to-end (mirrors the long-only default this section used before).
    ent_hi, ex_hi, ent_lo, ex_lo = 1.0, 0.0, -1.0, 0.0
    band_src = "symmetric default (no net-positive knee on either tail)"
else:
    ent_hi, ex_hi, ent_lo, ex_lo = bth
    band_src = "calibrated two-sided band"
band = S.hysteresis_band_dual(sig, ent_hi, ex_hi, ent_lo, ex_lo) * sgn
def flips(x): return int((x.diff().fillna(0) != 0).sum())
long_share, short_share = float((band > 0).mean()), float((band < 0).mean())
print(f"band source: {band_src}")
print(f"book: long in the {'upper' if sgn > 0 else 'lower'} tail, short in the other")
print(f"position share: long {long_share:.1%} / short {short_share:.1%} / "
      f"flat {1 - long_share - short_share:.1%}")
print(f"flips/day: {flips(band) / bars['trading_day'].nunique():.1f}")'''),

        md("""## §15 Sizing: volatility targeting

A constant-notional intraday book takes unequal risk across regimes. `vol_target` scales the
position so per-bar risk is roughly constant, capped at `SIZE_CAP`. We show the sizing response and
the cap's sensitivity — an uncapped vol target quietly levers up in the quiet hours, which is where
cost hurts most.
"""),
        code('''rv = np.log(bars["close"]).diff().ewm(span=config.BARS_PER_DAY).std()
unit = band.reindex(rv.index).fillna(0.0)
sized = S.vol_target(unit, rv, target=config.VOL_TARGET_PER_BAR, cap=config.SIZE_CAP)
print(f"position units before cap: mean abs {unit.abs().mean():.3f}")
print(f"vol-targeted, capped     : mean abs {sized.abs().mean():.3f}, "
      f"saturated at cap {float((sized.abs() >= config.SIZE_CAP - 1e-9).mean()):.1%} of bars")
fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
ax[0].plot(bars.index, unit, lw=0.5, color="#94a3b8"); ax[0].set_title("raw band position")
ax[1].plot(bars.index, sized, lw=0.5, color="#0f766e"); ax[1].set_title("vol-targeted, capped")
for a in ax: a.axis("off")
plt.tight_layout(); plt.show()'''),
        code('''# cap sensitivity: does the strategy depend on leverage we would not actually get?
for cap in [0.5, 1.0, 2.0]:
    s = S.vol_target(unit, rv, target=config.VOL_TARGET_PER_BAR, cap=cap)
    res = E.backtest(s, CLOSE, config.COST_PER_SIDE, trading_day=TRADING_DAY,
                     bar_from_end=bars["bar_from_end"])
    print(f"cap={cap}: net Sharpe {E.metrics(res, TRADING_DAY, CLOSE)['net_sharpe']}")
config.TRIALS += 3'''),

        md("""## §16 Multivariate: does combining add anything over the best single feature?

Three combination schemes (IC-weighted, equal-weight, orthogonalised) plus two supervised learners
(Ridge, HistGradientBoosting) on the surviving feature set, all evaluated **out-of-sample per fold**.
A multivariate model that cannot beat the best univariate IC after a proper purged split is not
adding information — it is adding overfitting surface.
"""),
        code('''from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor

fs_tbl = load("fold_stability")
keep = [c for c in fs_tbl.loc[fs_tbl["kept"].astype(bool), "feature"]
        if c in gated.columns][:30]
print(f"multivariate feature set: {len(keep)} stability-surviving gated features")

def _oos_ic(pred, y):
    m = pd.concat([pred, y], axis=1).dropna()
    return float(m.corr(method="spearman").iloc[0, 1]) if len(m) > 500 else np.nan'''),
        code('''rows = []
for f in FOLDS:
    tr, te = f["train"], f["test"]
    Xtr = gated[keep].iloc[tr].fillna(0.0); ytr = LABEL.iloc[tr]
    Xte = gated[keep].iloc[te].fillna(0.0); yte = LABEL.iloc[te]
    ok = ytr.notna()
    ridge = Ridge(alpha=10.0).fit(Xtr[ok], ytr[ok])
    r_pred = pd.Series(ridge.predict(Xte), index=Xte.index)
    hgb = HistGradientBoostingRegressor(max_depth=3, max_iter=150, learning_rate=0.05,
                                        random_state=0).fit(Xtr[ok], ytr[ok])
    h_pred = pd.Series(hgb.predict(Xte), index=Xte.index)
    # IC-weighted blend fit on train-fold ICs only
    ictr = E.ic_by_column(gated[keep].iloc[tr], ytr, window=config.IC_WINDOW,
                          step=config.IC_STEP).set_index("feature")["ic_mean"]
    comb = gated[keep].iloc[te].fillna(0).mul(np.sign(ictr), axis=1).sum(axis=1)
    rows.append({"fold": f["fold"],
                 "ridge_ic": round(_oos_ic(r_pred, yte), 4),
                 "hgb_ic": round(_oos_ic(h_pred, yte), 4),
                 "icw_ic": round(_oos_ic(comb, yte), 4)})
    # 3 schemes counted once per fold (3 x 6 folds = 18), plus the 3 counted outside the loop
    # above: the 470 (§13) -> 500 (§21) gap is 2 (§14, one tail sweep each) + 3 (§15) + 21 (§16) + 7 (§20).
    # Deliberate over-count - folds of one config are not independent trials, and inflating
    # n_trials only makes the DSR penalty harsher, never lighter.
    config.TRIALS += 3
wf = pd.DataFrame(rows)
print(wf.to_string(index=False))
print(f"\\nmean OOS IC -> Ridge {wf['ridge_ic'].mean():.4f} | HGB {wf['hgb_ic'].mean():.4f} | "
      f"IC-weighted {wf['icw_ic'].mean():.4f}")
print(f"best univariate (in-sample, {feat_choice}) was {prim.iloc[0]['ic_mean']:.4f} - compare "
      f"carefully: that number is IN-SAMPLE, these are out-of-sample.")'''),

        md("""## §17 Purged walk-forward results

The only Sharpe that counts is out-of-sample on a purged, embargoed, trading-day-aligned split.
Per fold we report the test IC and the net-of-cost Sharpe of the chosen two-sided signal (the §14
long/short band), plus cross-fold sign consistency. A result that lives in one fold is a curve fit
and is labelled as such.
"""),
        code('''# net Sharpe per fold for the calibrated single-feature signal (two-sided hysteresis band)
rows = []
for f in FOLDS:
    te = f["test"]
    idx = gated.index[te]
    p = band.reindex(idx)
    res = E.backtest(p, CLOSE.reindex(idx), config.COST_PER_SIDE,
                     trading_day=TRADING_DAY.reindex(idx),
                     bar_from_end=bars["bar_from_end"].reindex(idx))
    m = E.metrics(res, TRADING_DAY.reindex(idx), CLOSE.reindex(idx))
    icw = _oos_ic(sig.reindex(idx), LABEL.reindex(idx))
    rows.append({"fold": f["fold"], "oos_ic": round(icw, 4),
                 "net_sharpe": m["net_sharpe"], "gross_sharpe": m["gross_sharpe"],
                 "win_rate": m["win_rate"], "n_trades": m["n_trades"],
                 "max_dd": m["max_drawdown"]})
wfr = pd.DataFrame(rows)
print(wfr.to_string(index=False))
sign_cons = float((np.sign(wfr["oos_ic"]) == np.sign(wfr["oos_ic"].iloc[0])).mean())
print(f"\\ncross-fold IC sign consistency: {sign_cons:.0%}  "
      f"| folds with net Sharpe > 0: {int((wfr['net_sharpe'] > 0).sum())}/{len(wfr)}")
if sign_cons < 0.6:
    print("WARNING: unstable sign across folds - treat as no reproducible edge.")'''),
        code('''# Ridge coefficient stability across folds - a feature whose sign flips is not robust
coefs = {}
for f in FOLDS:
    tr = f["train"]
    Xtr = gated[keep].iloc[tr].fillna(0.0); ytr = LABEL.iloc[tr]
    ok = ytr.notna()
    r = Ridge(alpha=10.0).fit(Xtr[ok], ytr[ok])
    coefs[f["fold"]] = pd.Series(r.coef_, index=keep)
C = pd.DataFrame(coefs)
stability = pd.DataFrame({"mean_coef": C.mean(axis=1).round(4),
                          "sign_consistency": (np.sign(C).mean(axis=1).abs()).round(2)})
print("most stable Ridge weights across folds:")
print(stability.sort_values("sign_consistency", ascending=False).head(12))'''),
    ]
