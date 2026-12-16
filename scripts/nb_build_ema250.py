"""EMA250 displacement-regime study notebook cells (XAUUSD M5).

Companion report to ../scripts/ema250_regime_study.py - the one committed gated hypothesis
study that shipped without its own notebook (the design spec reserved the slot). Gated like
the ICT notebook: Stage-1 shape evidence (EV by signed distance band), the Stage-2 bounded
grid, the best cell's matched controls (mode-inversion + day-rotation placebo + trend-beta),
and a fully *derived* verdict from the spec §5 clause list - the script itself only prints.
Every number is read from EMA.run() / EMA.cell_controls(); none is typed in.
"""
from nb_lib import md, code


def ema250_cells():
    return [
        md("""## §A Hypothesis & posture

**Hypothesis:** anchor on the M5 EMA250. While price sits *near* it (within K x ATR14),
**trend-follow** in the direction of the EMA's slope; once price has *stretched too far*
(|dist| >= K), **fade** the displacement back toward the EMA. One dual-mode position, two
regimes, one anchor.

**Posture: a gated falsification test** (design:
`docs/superpowers/specs/2026-12-01-ema250-regime-design.md`). Stage 1 asks whether the *shape*
exists at all (does EV flip sign across the bands?); Stage 2 trades the position over a
bounded hour x horizon x K grid, every scored cell incrementing `config.TRIALS`. The controls
that can kill the claim: a **mode-inversion** (flip near/far - if it scores as well, the
assignment is not the edge) and a **trend-beta decomposition** (gold rose ~113% in this sample;
a net-long book earns that drift for free).

Unlike the other gated studies, the runner *prints* rather than emitting a verdict dict, so
§E derives it here from the spec's clause list - same bar, same inputs, no hand-assertion.

**Units note:** `data.make_labels` now targets forward $ differences in ATR14 units
(docs/data_model.md §5), so every `*_bps` figure below is 1e4 x label units - per myriad
of ATR, not price bps - and the cost hurdle is the MGC round-turn divided by the same ATR
normaliser (`ema250_regime_study._round_turn_label_cost`), mirroring `make_signal(scale=...)`.
A single ATR was ~3.9 mid-sample, so one round-turn ≈ 1000 on this scale.
"""),
        code('''# one implementation shared with the CLI checker: load the study module by path.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("ema250_study", ROOT / "scripts" / "ema250_regime_study.py")
EMA = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(EMA)

bars_e, feats_e, labels_e = EMA.load_frames()
out = EMA.run(quiet=True)          # stage-1 band table + stage-2 grid + best-cell controls + dsr
print(f"bars {bars_e.shape}  features {feats_e.shape}  labels {labels_e.shape}")
print(f"scored grid cells = {len(out['grid'])}   config.TRIALS now = {config.TRIALS}")
print(f"anchor: {EMA.DIST_COL} = (close - EMA250)/ATR14, slope: {EMA.SLOPE_COL}, "
      f"K grid = {EMA.DEFAULT_KS}")'''),

        md("""## §B Stage 1 — does the *shape* exist? (EV by signed distance band)

Mean forward return (bps) of each signed distance-from-EMA250 band. The hypothesis predicts a
specific pattern: **positive EV in the far-short tail** (stretched above -> fade down),
**negative EV in the far-long tail** (stretched below -> fade up), and middle bands following
`sign(dist)` (trend). A flat or monotone-noisy table kills the idea before any position is built.
"""),
        code('''band = out["band"]
_left = lambda s: float(s.split(",")[0].strip("[]()"))          # band labels like "[-inf,-3)"
piv = band.pivot_table(index="dist_band", columns="horizon", values="mean_fwd_bps", sort=False)
piv = piv.iloc[pd.Series([_left(s) for s in piv.index], index=piv.index).argsort()]
print(piv.to_string())
fig, ax = plt.subplots(figsize=(8, 4))
piv["30m"].plot.bar(ax=ax, color=["#b3261e" if v < 0 else "#047857" for v in piv["30m"]])
ax.axhline(0, color="#374151", lw=1)
ax.set_ylabel("mean fwd EV, 30m (bps)"); ax.set_xlabel("signed distance from EMA250 (ATR)")
ax.set_title("Stage 1 shape: fade the tails, ride the middle?")
plt.tight_layout(); plt.show()'''),

        md("""## §C Stage 2 — the bounded grid, net of cost

Every scored (K x horizon x entry-hour) cell, net of the MGC round-turn. The headline
configuration is `K = 2.0`. Reported as a K x horizon surface averaged over all entry hours -
if the surface has no positive region, no hour-window cherry-picking can rescue it.
"""),
        code('''grid = out["grid"]
print(f"scored cells = {len(grid)}   best net EV = {grid['ev_net_bps'].max():.2f} bps   "
      f"median = {grid['ev_net_bps'].median():.2f} bps")
surf = grid.pivot_table(index="K_atr", columns="horizon", values="ev_net_bps", aggfunc="mean")
fig, ax = plt.subplots(figsize=(7, 4.5))
im = ax.imshow(surf.values, cmap="RdYlGn", aspect="auto",
               vmin=-surf.abs().values.max(), vmax=surf.abs().values.max())
ax.set_xticks(range(len(surf.columns)), surf.columns)
ax.set_yticks(range(len(surf.index)), surf.index)
ax.set_xlabel("horizon"); ax.set_ylabel("K (ATR stretch)")
for i in range(surf.shape[0]):
    for j in range(surf.shape[1]):
        ax.text(j, i, f"{surf.values[i, j]:.1f}", ha="center", va="center", fontsize=8)
fig.colorbar(im, label="mean EV net (bps)")
ax.set_title("Stage 2: EV surface over all entry hours")
plt.tight_layout(); plt.show()'''),

        md("""## §D The winning cell and the controls that decide it

The best grid cell, then its three matched controls from the spec: the **mode-inversion**
(same machinery, near/far flipped), the **day-rotation placebo** (is the real IC outside the
null built by rotating the position across whole days?) and the **trend-beta decomposition**
(net P&L split into beta x market drift + residual alpha). Then a bar chart of the realized
dual-mode position over one representative trading day.
"""),
        code('''b = out["best"]; c = out["controls"]
print(f"best cell: K={b['K_atr']} h={b['horizon']} entry_hour={b['entry_hour']}HKT "
      f"n={int(b['n_trades'])}   EV_net={b['ev_net_bps']:.2f} bps")
print(f"  inversion EV  = {c['inversion_ev_net_bps']} bps  (hypothesis must beat its own flip)")
print(f"  day-rotation placebo exceeded p95? {c['placebo_exceeds_p95']}   "
      f"fold sign-consistency {c['fold_sign_consistency']} over {c['n_folds']} folds")
print(f"  deflated Sharpe: {out['dsr']}")
tags = ["hypothesis\\n(best cell)", "inversion\\n(near/far flipped)"]
vals = [b["ev_net_bps"], c["inversion_ev_net_bps"]]
fig, ax = plt.subplots(figsize=(6, 3.8))
bars_ = ax.bar(tags, vals, color=["#2563eb", "#9ca3af"])
ax.bar_label(bars_, fmt="%.2f", padding=2)
ax.axhline(0, color="#374151", lw=1)
ax.set_ylabel("EV net (bps)"); ax.set_title("Best cell vs its mode-inversion control")
plt.tight_layout(); plt.show()'''),
        code('''# Position over one representative day - built here from the same constructor the grid used.
import numpy as np
pos = EMA.dual_mode_position(feats_e[EMA.DIST_COL], feats_e[EMA.SLOPE_COL], float(b["K_atr"]))
day = bars_e["trading_day"]
u = pd.Series(day).unique()
d0 = u[len(u) // 2]                                     # middle day of the sample
seg = pd.Series(day) == d0
ema250 = bars_e["close"].ewm(span=250, adjust=False).mean()
from alpharesearch import market_structure as _MS
atr14 = _MS.atr(bars_e, 14)             # same ATR14 the dist feature is normalised by
x = np.arange(int(seg.sum()))
fig, ax = plt.subplots(figsize=(11, 4.6))
ax.plot(x, bars_e.loc[seg, "close"].values, color="#111827", lw=1.2, label="close")
ax.plot(x, ema250[seg].values, color="#2563eb", lw=1.2, ls="--", label="EMA250")
atr_band = atr14[seg] * float(b["K_atr"])
ax.fill_between(x, (ema250[seg] - atr_band).values, (ema250[seg] + atr_band).values,
                color="#d1d5db", alpha=0.4, label=f"near zone (K={b['K_atr']:g} ATR)")
p = pos[seg].values
ax.fill_between(x, 0, 1, where=p > 0, color="#047857", alpha=0.25, step="mid", label="long (trend)")
ax.fill_between(x, 0, 1, where=p < 0, color="#b3261e", alpha=0.25, step="mid", label="short / fade")
ax.set_ylim(0, 1); ax.set_yticks([0, 1], ["flat/short", "long"])
ax.set_title(f"Dual-mode position, {pd.Timestamp(d0).date()} (illustrative geometry)")
ax.legend(fontsize=8, ncol=3, loc="best")
plt.tight_layout(); plt.show()'''),

        md("""## §E Derived verdict (spec §5 clause list)

The pre-registered bar: the winning cell must clear **all** of — cost (net EV > 0, and still > 0
at 2x cost), the day-rotation placebo, fold sign consistency >= `STABILITY_MIN_SIGN_CONSISTENCY`,
Deflated Sharpe > 0.5 at the honest trial count — and must **out-score its own mode-inversion
(an inversion match means the hypothesis is unsupported even if raw EV is positive)**. Each row
below is computed from the tables above; the cost-stress row re-scores the same cell at 2x.
"""),
        code('''# Verdict derived, not asserted: re-score the winning cell at 2x cost, then AND the clauses.
s2 = EMA.cell_controls(bars_e, feats_e, labels_e, float(b["K_atr"]),
                       str(b["horizon"]), int(b["entry_hour"]),
                       cost_mult=config.COST_STRESS_MULT)
clauses = {
    "net EV > 0 (best cell)": bool(b["ev_net_bps"] > 0),
    f"survives {config.COST_STRESS_MULT}x cost": bool(s2["ev_net_bps"] > 0),
    "beats mode-inversion": bool(b["ev_net_bps"] > c["inversion_ev_net_bps"]),
    "day-rotation placebo (outside p95)": bool(c["placebo_exceeds_p95"]),
    f"fold sign consistency >= {config.STABILITY_MIN_SIGN_CONSISTENCY}":
        float(c["fold_sign_consistency"]) == float(c["fold_sign_consistency"])
        and c["fold_sign_consistency"] >= config.STABILITY_MIN_SIGN_CONSISTENCY,
    f"deflated Sharpe > 0.5": bool(out["dsr"]["dsr"] == out["dsr"]["dsr"]
                                   and out["dsr"]["dsr"] > 0.5),
}
for k, ok in clauses.items():
    print(f"  {'PASS' if ok else 'FAIL'}  {k}")
supported = all(clauses.values())
print(f"\\nVERDICT (derived): supported = {supported}")
print(f"  (2x-cost EV {s2['ev_net_bps']} bps | dsr {out['dsr']['dsr']} at "
      f"{out['dsr']['n_trials']} trials | beta row above shows how much of the P&L is "
      f"just gold's drift)")'''),
        code('''# The beta split in one line: how much of the net P&L is trend beta, how much is alpha.
bt = c["beta"].set_index("component")
print(f"strategy net {bt.loc['strategy net', 'value']} | "
      f"beta x drift {bt.loc['trend beta (beta x market drift)', 'value']} | "
      f"alpha after beta {bt.loc['alpha after removing trend beta', 'value']}")
print("\\nReproduce: .venv/bin/python scripts/ema250_regime_study.py   "
      "(design: docs/superpowers/specs/2026-12-01-ema250-regime-design.md; the rule-based "
      "screening line this study grew out of: notebooks/01_alpha_research_xauusd_m5.ipynb §23)")'''),
    ]
