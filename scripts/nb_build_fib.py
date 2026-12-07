"""Fibonacci intraday-Asia retracement continuation study notebook cells (XAUUSD M5).

Companion report to ../scripts/fib_continuation_study.py - the gated study whose null lives in
docs/fib-continuation-results.md. Renders the verdict machinery itself: the ADX x k variant grid
and its stage-1 testability gate, the matched-controls table (the primary is beaten by its own
mirror and dies at 2x cost), one representative pocket event drawn on the bars, and the fully
derived verdict. Every number is read from FIB.run(bars); none is typed in. Matplotlib only.
"""
from nb_lib import md, code


def fib_cells():
    return [
        md("""## §A Hypothesis & posture

**Hypothesis:** after a **confirmed intraday Asia impulse** (an opposite-kind pivot pair from
`market_structure.swings`), a trend-confirmed resumption out of the **50-61.8% "golden pocket"**
retracement continues in the impulse direction - but only when a **prior-day** ADX/EMA250 gate
agrees. Enter at the bar after confirmation, risk = 3×prior-day ATR(300), target k·R, stop checked
before target, flat by the trading day's end.

**Posture: a gated falsification test** (design:
`docs/superpowers/specs/2026-12-07-fib-continuation-design.md`, plan:
`docs/superpowers/plans/2026-12-07-fib-continuation.md`). The primary cell (ADX 25, k = 2) must
clear **all** of: testable (>= 20 events), positive net EV (and still positive at 2x cost), beat a
**mode-inversion** control (C1 - the mirrored side), beat a deterministic **base-rate placebo**
(C2 - trend-gated non-event bars), keep its EV sign across >= 60% of purged walk-forward folds, and
clear Deflated Sharpe > 0.5 at the honest trial count. The ADX {20, 25, 30} x k {2, 3} grid is
**logged sensitivity, not an alternative shot at a pass**.
"""),
        code('''# one implementation shared with the CLI checker: load the study module by path.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("fib_study", ROOT / "scripts" / "fib_continuation_study.py")
FIB = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(FIB)

bars2 = FIB.add_refs(bars)             # prior-day EMA250/ATR/slope refs + causal hourly ADX
out = FIB.run(bars=bars2)              # impulses -> events -> walks -> controls -> WF/DSR -> verdict
v = out["verdict"]
imp = FIB.asia_impulses(bars2, k=FIB.SWING_K)
ev = FIB.find_fib_events(bars2, imp, adx_gate=FIB.PRIMARY_ADX)
# carry the impulse's pivot prices onto the event so §D can draw the pocket band

ev = ev.merge(imp[["start_i", "end_i", "lo_px", "hi_px"]], on=["start_i", "end_i"], how="left")

prim = out["grid"].loc[out["grid"]["tag"] == f"adx{FIB.PRIMARY_ADX:g}/k{FIB.PRIMARY_K:g}"].iloc[0]
ctrl = out["controls"].set_index("cut")
print(f"asia impulses = {len(imp)}   primary events = {v['n_events_primary']}   "
      f"primary trades = {int(prim['n_trades'])}   trials counted = {v['n_trials']}")
print(f"VERDICT supported = {v['supported']}")
for k, cond in [("testable (>= 20 events)", v["testable"]),
                ("EV > 0 (1x cost)", prim["ev_net_bps"] > 0),
                ("EV > 0 (2x cost)", v["ev_stressed_bps"] > 0),
                ("beats C1 mode-inversion",
                 prim["ev_net_bps"] > ctrl.loc["inversion", "ev_net_bps"]),
                ("beats C2 placebo",
                 prim["ev_net_bps"] > ctrl.loc["placebo", "ev_net_bps"]),
                (f"fold sign consistency >= {config.STABILITY_MIN_SIGN_CONSISTENCY}",
                 v["fold_sign_consistency"] >= config.STABILITY_MIN_SIGN_CONSISTENCY),
                ("deflated Sharpe > 0.5", v["dsr"]["dsr"] > 0.5)]:
    print(f"  {'PASS' if cond else 'FAIL'}  {k}")'''),

        md("""## §B Stage-1 testability & the ADX x k grid

Every ADX arm clears the >= 20-trade Deflated-Sharpe floor, so a null here is a **real edge verdict**,
not an insufficient-sample abstention. The grid is pre-registered sensitivity: ADX 20/25/30 are
*competing* trend-strength hypotheses, not a knob to search. A genuine signal should hold across the
grid; a null shows signs that scatter with no monotone structure.
"""),
        code('''print("stage-1 frequency / testability:")
print(out["stage1"].to_string(index=False))
print("\\nvariant grid (adx x k, 1x cost, both sides):")
print(out["grid"].to_string(index=False))
fig, ax = plt.subplots(figsize=(7.5, 4))
_g = out["grid"]
_colors = ["#b3261e" if t == f"adx{FIB.PRIMARY_ADX:g}/k{FIB.PRIMARY_K:g}" else "#6b7280"
           for t in _g["tag"]]
_b = ax.bar(_g["tag"], _g["ev_net_bps"].fillna(0), color=_colors)
ax.bar_label(_b, fmt="%.2f", padding=2)
ax.axhline(0, color="#374151", lw=1)
ax.set_ylabel("EV net of cost (bps)")
ax.set_title("Fibonacci pocket continuation: primary (red) vs ADX x k sensitivity")
plt.tight_layout(); plt.show()'''),

        md("""## §C Matched controls - the two clauses that decide it

Same trigger engine, three books: the hypothesis (**primary**, ADX 25 / k 2), **C1 mode-inversion**
(the *opposite* side on identical geometry - if it earns more, the directional read is backwards),
and **C2 placebo** (deterministic trend-gated non-event bars - the same-session base rate). The
cost stress (2x) is the third judge. The primary must beat C1 and C2 **and** stay positive at 2x.
"""),
        code('''c = out["controls"]
print(c.to_string(index=False))
fig, ax = plt.subplots(figsize=(7, 4))
_cols = {"primary": "#b3261e", "inversion": "#7c3aed", "placebo": "#6b7280"}
_b = ax.bar(c["cut"], c["ev_net_bps"].fillna(0), color=[_cols[x] for x in c["cut"]])
ax.bar_label(_b, fmt="%.2f", padding=2)
ax.axhline(0, color="#374151", lw=1)
ax.set_ylabel("EV net of cost (bps)")
ax.set_title("Primary vs its controls (ADX 25 / k 2)")
plt.tight_layout(); plt.show()
print(f"\\nprimary EV = {prim['ev_net_bps']} bps, cost-stressed ({config.COST_STRESS_MULT}x) = "
      f"{v['ev_stressed_bps']} bps")
print(f"C1 inversion = {v['mode_inversion_bps']} bps  (primary must exceed this) | "
      f"C2 placebo = {v['placebo_bps']} bps")
print(f"flat_share = {prim['flat_share']}  (day-end cap: how little of the book the bracket resolved)")'''),

        md("""## §D One representative event, drawn on the bars

The resolved trade with the largest |R|: the confirmed impulse leg (its low/high pivots), the
**golden pocket** band between the 50% and 61.8% retracements, the resumption bar that confirmed it,
and the 3×ATR bracket (entry at the next open, stop, k·R target) to its exit. Illustrative of the
geometry - the statistics live in §B-§C.
"""),
        code('''tr = out["trades"]
if len(tr):
    row = tr.loc[tr["r_multiple"].abs().idxmax()]
    ci = int(row["brk_i"])
    erow = ev.loc[ev["confirm_i"] == ci]
    erow = erow.iloc[0] if len(erow) else None
    lo = max(0, ci - 26); hi = min(len(bars2), int(row["exit_i"]) + 5)
    seg = bars2.iloc[lo:hi]
    fig, ax = plt.subplots(figsize=(11, 4.8))
    ax.plot(seg.index, seg["high"], color="#9ca3af", lw=0.7, label="high")
    ax.plot(seg.index, seg["low"], color="#9ca3af", lw=0.7, label="low")
    ax.plot(seg.index, seg["close"], color="#111827", lw=1.2, label="close")
    if erow is not None:
        R = float(erow["R"]); up = float(erow["impulse_dir"]) > 0
        if up:
            shallow, deep = float(erow["hi_px"]) - 0.50 * R, float(erow["hi_px"]) - 0.618 * R
        else:
            shallow, deep = float(erow["lo_px"]) + 0.50 * R, float(erow["lo_px"]) + 0.618 * R
        ax.axhspan(min(shallow, deep), max(shallow, deep), color="#f59e0b", alpha=0.18,
                   label="golden pocket 50-61.8%")
        for pi, lbl in ((int(erow["start_i"]), "impulse start"), (int(erow["end_i"]), "impulse extreme")):
            if lo <= pi < hi:
                ax.scatter([seg.index[pi - lo]], [bars2["close"].iloc[pi]], marker="^", s=70,
                           color="#d97706", zorder=5)
    ax.axhline(row["entry_px"], color="#2563eb", ls="--", lw=1, label=f"entry {row['entry_px']:.2f}")
    ax.axhline(row["stop_px"], color="#b3261e", ls=":", lw=1.2, label=f"stop {row['stop_px']:.2f}")
    ax.axhline(row["target_px"], color="#047857", ls=":", lw=1.2, label=f"target {row['target_px']:.2f}")
    if lo <= ci < hi:
        ax.scatter([seg.index[ci - lo]], [bars2["close"].iloc[ci]], marker="x", s=90,
                   color="#7c3aed", zorder=6, label="resumption confirm")
    ax.scatter([seg.index[int(row["exit_i"]) - lo]], [row["exit_px"]], marker="o", s=80,
               color={"target": "#047857", "stop": "#b3261e"}.get(row["exit_reason"], "#6b7280"),
               zorder=6, label=f"exit ({row['exit_reason']})")
    ax.set_title(f"Representative event: side={int(row['side'])}, {row['exit_reason']}, "
                 f"R={row['r_multiple']:.2f}, hold={int(row['hold_bars'])} bars")
    ax.legend(fontsize=8, ncol=2, loc="best")
    plt.tight_layout(); plt.show()
else:
    print("no trades resolved - nothing to draw.")'''),

        md("""## §E Robustness & derived verdict

Purged walk-forward EV sign consistency, Deflated Sharpe on the per-trade stream at the honest
`config.TRIALS`, the 2x cost stress, and the all-clauses verdict - all emitted by the study's own
`run()`, not re-implemented here.
"""),
        code('''print(f"walk-forward EV sign consistency: {v['fold_sign_consistency']} over {v['n_folds']} folds "
      f"(gate >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
print(f"deflated strategy Sharpe: {v['dsr']}")
print(f"cost-stressed ({config.COST_STRESS_MULT}x) primary EV = {v['ev_stressed_bps']} bps")
print(f"\\nVERDICT supported = {v['supported']}  (testable = {v['testable']}, "
      f"primary events = {v['n_events_primary']})")
print("\\nWhat the null says: the Fibonacci pocket adds nothing over a plain trend-gated Asia long. "
      "The primary's thin EV is inside the round-turn wedge (negative at 2x), the DSR is ~0.1, the "
      "grid signs scatter with ADX, and the C1 mirror (opposite side) actually out-earns the real "
      "book. This is the repo's third failed price-LEVEL claim (after S/R extraction and the GBT "
      "prior-level baseline): the retracement is conditioning on a local extreme, not a Fibonacci "
      "ratio. A first pass reported supported=True, but that was a same-day EMA-slope lookahead - "
      "fixed in commit 5d5be85 (the trend gate was reading its own day's close). The one SUPPORTED "
      "edge remains the pure price-action prior-day-high continuation (notebook 03 §H). "
      "Reproduce: .venv/Scripts/python scripts/fib_continuation_study.py "
      "(results doc: docs/fib-continuation-results.md).")'''),
    ]
