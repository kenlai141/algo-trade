"""GBT prior-level signal study notebook cells (XAUUSD M5).

Companion report to ../scripts/gbt_signal_study.py - the model study whose null lives in
docs/gbt-prior-level-results.md. Renders the verdict machinery itself: the full-frame reward grid
(k in {2, 3}) and its derived gate clauses, the matched controls (mode-inversion, shuffled-label
null, 2x cost stress), the EMA250 confirmatory ablation (`--ema250-confirm`: with vs without the
trend-filter columns), and one representative scored trade drawn on the bars. Every number is read
from GBT.run() / GBT.ema250_confirm(); none is typed in. Matplotlib only.
"""
from nb_lib import md, code


def gbt_cells():
    return [
        md("""## §A Hypothesis & posture

**Hypothesis:** prior highs/lows are decision-relevant levels, and the *interaction* of a level
being taken with its context (compression, session, range width) carries EV no single feature
expresses. A gradient-boosted tree is the tool because it can write "yesterday's high was just
taken AND the range was compressed AND it is London" as one split. The score is a forecast; the
trade is the universal 3×ATR(300) bracket, so EV and R-multiples stay comparable to every prior
study in the repo.

**Posture: a model study behind the full gate battery** (design:
`docs/superpowers/specs/2026-12-06-gbt-prior-level-signal-design.md`). `X` is the stationarity-kept
`SPECS ∩ kept` frame (never the parquet wholesale), `y` is the 60m forward open→open log return, and
the score is the out-of-fold prediction z-scored on the train window only. The primary cell must
clear **all** of: positive net EV (1x), still positive at 2x cost, beat its own **mode-inversion**
control, beat a **shuffled-label null**, keep fold EV sign consistency ≥ 0.60, and clear Deflated
Sharpe > 0.5 at the honest trial count. §D adds the **EMA250 confirmatory control** the spec
pre-registered (spec §4.8).
"""),
        code('''# one implementation shared with the CLI checker and the results doc: load by path.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("gbt_study", ROOT / "scripts" / "gbt_signal_study.py")
GBT = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(GBT)

out = GBT.run(bars=bars, horizon="60m")   # per-fold fit -> OOS score -> bracket -> gates -> verdict
v = out["verdict"]
grid = out["grid"]
ctrl = out["controls"]
prim = grid.iloc[0]
X = GBT._feature_matrix(bars)             # SPECS ∩ kept frame the model actually sees
print(f"feature matrix cols = {X.shape[1]}   "
      f"EMA250 present = {[c for c in ('ema250_slope', 'dist_ema_250_atr') if c in X.columns]}")
print(f"primary trades (k={GBT.PRIMARY_K:g}) = {int(prim['n_trades'])}   trials counted = {v['n_trials']}")
print(f"\\nVERDICT supported = {v['supported']}")
for label, cond in [("EV > 0 (1x cost)", prim['ev_net_bps'] > 0),
                    ("EV > 0 (2x cost)", v['ev_stressed_bps'] > 0),
                    ("beats mode-inversion", prim['ev_net_bps'] > v['mode_inversion_bps']),
                    ("beats shuffled-null", prim['ev_net_bps'] > v['shuffled_null_bps']),
                    (f"fold sign consistency >= {config.STABILITY_MIN_SIGN_CONSISTENCY}",
                     v['fold_sign_consistency'] >= config.STABILITY_MIN_SIGN_CONSISTENCY),
                    ("deflated Sharpe > 0.5", v['dsr']['dsr'] > 0.5)]:
    print(f"  {'PASS' if cond else 'FAIL'}  {label}")'''),

        md("""## §B The reward grid (60m, both sides, 1× cost)

`HistGradientBoostingRegressor` with fixed hyperparameters (no search, `early_stopping` on a tail
slice of the train window only), fitted strictly per fold and scored out-of-fold. k ∈ {2, 3} are
pre-registered sensitivity, not a knob to hunt: a genuine edge should hold across both. The setup
counts each scored cell into `config.TRIALS`, so the Deflated Sharpe below is honest.
"""),
        code('''print("primary grid:")
print(grid.to_string(index=False))
fig, ax = plt.subplots(figsize=(6.5, 4))
_colors = ["#b3261e" if t == f"primary/k{GBT.PRIMARY_K:g}" else "#6b7280" for t in grid["tag"]]
_b = ax.bar(grid["tag"], grid["ev_net_bps"].fillna(0), color=_colors)
ax.bar_label(_b, fmt="%.2f", padding=2)
ax.axhline(0, color="#374151", lw=1)
ax.set_ylabel("EV net of cost (bps)")
ax.set_title("GBT prior-level: reward grid (60m, 1x cost)")
plt.tight_layout(); plt.show()'''),

        md("""## §C Matched controls - the clauses that decide it

Same engine, three books plus the cost stress: the model (**primary**), **mode-inversion** (trade
the *opposite* side on identical geometry - if it earns more, the learned direction is backwards),
and the **shuffled-label null** (retrain on permuted targets - if *that* trades as well, what
looked like signal is leakage or luck). The 2× cost stress is the third judge.
"""),
        code('''print("controls table:")
print(ctrl.to_string(index=False))
print(f"\\ncost stress ({config.COST_STRESS_MULT}x) primary EV = {v['ev_stressed_bps']} bps  (from run())")
_c = ctrl.set_index("tag")
fig, ax = plt.subplots(figsize=(7, 4))
_cols = {f"primary/k{GBT.PRIMARY_K:g}": "#b3261e", "inversion": "#7c3aed",
         "shuffled_null": "#6b7280"}
_b = ax.bar(_c.index, _c["ev_net_bps"].fillna(0),
            color=[_cols.get(t, "#6b7280") for t in _c.index])
ax.bar_label(_b, fmt="%.2f", padding=2)
ax.axhline(0, color="#374151", lw=1)
ax.set_ylabel("EV net of cost (bps)")
ax.set_title("Primary vs its controls")
plt.tight_layout(); plt.show()
print(f"\\nprimary = {prim['ev_net_bps']} bps | mode-inversion = {v['mode_inversion_bps']} bps | "
      f"shuffled-null = {v['shuffled_null_bps']} bps")'''),

        md("""## §D EMA250 confirmatory control (spec §4.8)

The `dist_ema_250_atr` / `ema250_slope` trend-filter columns **now ship in the rebuilt cache**
(`build_cache.py --force`): both are in `SPECS` and both survive the stationarity gate, so they are
already in `X` and the control can no longer *add* them - it runs as an **ablation**. `--ema250-confirm`
fits the primary battery three ways (full `X`; `X` minus both EMA250 columns; `X` minus
`dist_ema_250_atr` alone) and flags a *setup flip* when a reward cell's net-EV sign changes versus
full `X`.
"""),
        code('''rep = GBT.ema250_confirm(bars=bars, horizon="60m")
print(f"EMA250 cols present in X: {rep['present']}\\n")
for nm in ("with_all", "without_pair", "without_dist"):
    print(f"{nm.replace('_', ' ').upper()}:")
    print(rep[nm]["grid"].to_string(index=False))
    print()
print("setup sign-flips vs baseline (per k):")
any_flip = False
for f in rep["flips"]:
    print(f"  {f['config']:14s} k={f['k']:g}: with {f['ev_with_bps']:+6.2f}bps -> "
          f"without {f['ev_without_bps']:+6.2f}bps  {'FLIP' if f['sign_flip'] else 'same'}")
    any_flip = any_flip or f["sign_flip"]
print(f"\\nverdicts (supported / DSR): " +
      ", ".join(f"{k}={d['v']}" for k, d in rep["supported"].items()))
print("\\nRESULT:", "dist_ema_250_atr FLIPS at least one setup" if any_flip else
      "no setup flips - the EMA250 trend filter is NOT decisive")'''),
        code('''# with vs without, per k, side by side. The trade books are identical, not merely close.
_cmp = pd.DataFrame({
    "with_all": GBT._ev_by_k(rep["with_all"]),
    "without_pair": GBT._ev_by_k(rep["without_pair"]),
    "without_dist": GBT._ev_by_k(rep["without_dist"]),
}).rename_axis("k")
print(_cmp.to_string())
fig, ax = plt.subplots(figsize=(7, 4))
_idx = [str(i) for i in _cmp.index]
_w = np.arange(len(_cmp))
ax.bar(_w - 0.25, _cmp["with_all"], width=0.25, label="with EMA250", color="#b3261e")
ax.bar(_w, _cmp["without_pair"], width=0.25, label="without both", color="#6b7280")
ax.bar(_w + 0.25, _cmp["without_dist"], width=0.25, label="without dist", color="#2563eb")
ax.set_xticks(_w, [f"k={i:g}" for i in _cmp.index])
ax.axhline(0, color="#374151", lw=1)
ax.set_ylabel("EV net of cost (bps)")
ax.set_title("EMA250 ablation: identical EV bars => the trend filter contributes nothing")
ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
print("\\nNote: the three configs' per-config DSR (see rep['supported']) shrinks monotonically "
      "because run() increments the shared config.TRIALS each call - that is a trial-count "
      "artifact, NOT a change in the (identical) trade books. The trade identity is the evidence.")'''),

        md("""## §E One representative scored trade, drawn on the bars

The resolved bracket with the largest |R| from the primary k-book: the entry `open[t+1]`, the frozen
1R = 3×ATR(300) stop, the k·R target, and the exit. Illustrative of the geometry - the statistics
live in §B-§D.
"""),
        code('''b2 = bars if "atr300" in bars.columns else GBT.add_atr300(bars)
tr = out["trades"]
if len(tr):
    row = tr.loc[tr["r_multiple"].abs().idxmax()]
    ci = int(row["brk_i"]); ei = int(row["entry_i"]); xi = int(row["exit_i"])
    lo = max(0, ci - 26); hi = min(len(b2), xi + 5)
    seg = b2.iloc[lo:hi]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(seg.index, seg["high"], color="#9ca3af", lw=0.7, label="high")
    ax.plot(seg.index, seg["low"], color="#9ca3af", lw=0.7, label="low")
    ax.plot(seg.index, seg["close"], color="#111827", lw=1.2, label="close")
    ax.axhline(row["entry_px"], color="#2563eb", ls="--", lw=1, label=f"entry {row['entry_px']:.2f}")
    ax.axhline(row["stop_px"], color="#b3261e", ls=":", lw=1.2, label=f"stop {row['stop_px']:.2f}")
    ax.axhline(row["target_px"], color="#047857", ls=":", lw=1.2, label=f"target {row['target_px']:.2f}")
    if lo <= ci < hi:
        ax.scatter([seg.index[ci - lo]], [b2["close"].iloc[ci]], marker="x", s=90,
                   color="#7c3aed", zorder=6, label="signal bar")
    ax.scatter([seg.index[xi - lo]], [row["exit_px"]], marker="o", s=80,
               color={"target": "#047857", "stop": "#b3261e"}.get(row["exit_reason"], "#6b7280"),
               zorder=6, label=f"exit ({row['exit_reason']})")
    ax.set_title(f"Representative trade: side={int(row['side'])}, {row['exit_reason']}, "
                 f"R={row['r_multiple']:.2f}, hold={int(row['hold_bars'])} bars")
    ax.legend(fontsize=8, ncol=2, loc="best")
    plt.tight_layout(); plt.show()
else:
    print("no trades resolved - nothing to draw.")'''),

        md("""## §F Robustness & derived verdict

Purged walk-forward EV sign consistency, Deflated Sharpe on the per-trade stream at the honest
`config.TRIALS`, and the all-clauses verdict - all emitted by the study's own `run()` and carried in
`v` from §A (deflated at the primary's trial count, before the ablation re-ran the battery), not
re-implemented here.
"""),
        code('''print(f"walk-forward EV sign consistency: {v['fold_sign_consistency']} over {v['n_folds']} folds "
      f"(gate >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
print(f"deflated strategy Sharpe: {v['dsr']}")
print(f"cost-stressed ({config.COST_STRESS_MULT}x) primary EV = {v['ev_stressed_bps']} bps")
print(f"EMA250 ablation decisive? {'yes - a setup flipped' if any_flip else 'no - trade books identical'}")
print(f"\\nVERDICT supported = {v['supported']}")
print("\\nWhat the null says: the tree rediscovered nothing. Both k lose net of cost, the "
      "mode-inversion book out-earns the real one (the learned sign is backwards), and the "
      "shuffled-label null books no better either - neither the real nor the permuted target "
      "yields a positive edge to separate from noise. The EMA250 trend "
      "filter changes nothing (removing dist_ema_250_atr leaves the book byte-identical), "
      "confirming the momentum/trend-distance axes are diluted across ~110 features rather than "
      "carrying the prior-level interaction. The one SUPPORTED edge remains the pure price-action "
      "prior-day-high continuation (notebook 03 §H). "
      "Reproduce: .venv/Scripts/python scripts/gbt_signal_study.py --ema250-confirm "
      "(results doc: docs/gbt-prior-level-results.md).")'''),
    ]
