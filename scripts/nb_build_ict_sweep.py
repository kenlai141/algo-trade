"""ICT liquidity-sweep study notebook cells (XAUUSD M5).

Visual demo report companion to ../scripts/ict_liquidity_sweep_study.py. Unlike the descriptive
asia-poke notebook, this is a **gated two-stage** study, so the notebook renders the verdict
machinery itself: the Stage-1 reversal-vs-base-rate contest, the Stage-2 EV grid + matched controls,
one representative traded day, and the fully derived verdict. Every figure is driven from
ICT.run(bars) so the notebook cannot disagree with the CLI checker. Matplotlib only (no plotly).
"""
from nb_lib import md, code


def ict_sweep_cells():
    return [
        md("""## §A Hypothesis & posture

**Hypothesis:** when price *pierces* an equal-high/low liquidity pool (built from confirmed swing
pivots) and **reclaims** back inside within two bars (a stop-hunt / false break), it **reverses** —
fading the sweep has positive expected value net of MGC cost.

This is the **opposite direction** to the completed Asia-fade / continuation studies (which found
gold *continues*), reusing the **same risk engine** (1R = 3×ATR(300), same cost model).

**Posture: a gated falsification test.** Stage 1 checks the mechanism (reversal rate vs a
deterministic base rate); Stage 2 checks tradability (EV grid behind inversion + placebo +
walk-forward + Deflated Sharpe). A clean **null is a valid, publishable outcome**. Every number
below is read from `run()` — none is typed in.
"""),
        code('''# one implementation shared with the CLI checker: load the study module by path.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("ict_sweep", ROOT / "scripts" / "ict_liquidity_sweep_study.py")
ICT = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(ICT)

out = ICT.run(bars=bars)          # prep -> pools -> sweeps+control -> stage1 -> stage2 -> verdict
v = out["verdict"]
print(f"sweep events = {len(out['sweeps']):>4}   trades resolved = {len(out['trades']):>4}"
      f"   trials counted = {v['n_trials']}")
print(f"VERDICT supported = {v['supported']}")
for _r in v["reasons"]:
    print("  - failed: " + _r)'''),

        md("""## §B Stage 1 — does the sweep actually reverse? (mechanism vs base rate)

A threshold-free **first-touch contest** on 1R: for each event (and each matched-control bar) did
price reach **+1R favourable** (reversal) before **−1R adverse**? The event reversal rate is compared
against an **unconditional base rate** measured on same-day, non-event, no-standing-pool bars — a
plain comparison, **not** a Monte-Carlo. Pre-registered gate: `p_event > p_base` **and** one-sided
`z >= 2.0`.
"""),
        code('''s1 = out["stage1"]
_vals = [s1["p_base"], s1["p_event"]]
fig, ax = plt.subplots(figsize=(6.5, 4))
_b = ax.bar(["base rate\\n(matched control)", "sweep-fade\\n(events)"],
            [x if x == x else 0.0 for x in _vals], color=["#9ca3af", "#2563eb"])
for _r, val in zip(_b, _vals):
    ax.text(_r.get_x() + _r.get_width() / 2, val, f"{val:.1%}" if val == val else "n/a",
            ha="center", va="bottom", fontsize=11)
ax.set_ylim(0, 1.0); ax.set_ylabel("P(+1R before -1R)")
ax.set_title(f"Stage 1: reversal rate  (z={s1['z']:.2f}, passed={s1['passed']})")
plt.tight_layout(); plt.show()
print(f"p_event={s1['p_event']} (n={s1['n_event']})   p_base={s1['p_base']} (n={s1['n_base']})"
      f"   z={s1['z']}   gate_passed={s1['passed']}")'''),

        md("""## §C Stage 2 — is it tradable net of cost? (grid + matched controls)

Primary cell = **fade, k=2, both sides, 1x cost**. Every scored variant incremented
`config.TRIALS` (the 2x cost stress is scored but not counted). Controls: **C1** inversion (fade
must beat the join/continuation) and **C2** placebo (fade must beat the base-rate control book).
"""),
        code('''print("stage-2 grid (k=2 primary, k=3):")
print(out["grid"].to_string(index=False))
print("\\nmatched controls (geometry k=2): fade vs join (C1) vs base-rate book (C2):")
print(out["controls"].to_string(index=False))
print("\\nper-side transparency (reported, not a gate):")
print(out["per_side"].to_string(index=False))'''),
        code('''g = out["grid"]
fig, ax = plt.subplots(figsize=(7, 4))
_b = ax.bar(list(g["tag"]), g["ev_net_bps"].fillna(0), color=["#1e3a8a", "#3b82f6"])
ax.bar_label(_b, fmt="%.1f", fontsize=9, padding=2)
ax.axhline(0, color="#6b7280", lw=1)
ax.set_ylabel("EV net of cost (bps)"); ax.set_title("Stage 2: net EV by reward multiple")
plt.tight_layout(); plt.show()'''),

        md("""## §D One traded day, drawn on the bars

A representative event (largest |R|): the frozen entry/stop/target bracket and the exit, over the
local price action. Illustrative of the **geometry** only — the statistics live in §B-§C.
"""),
        code('''tr = out["trades"]
if len(tr):
    row = tr.loc[tr["r_multiple"].abs().idxmax()]
    lo = max(0, int(row["entry_i"]) - 10); hi = min(len(bars), int(row["exit_i"]) + 5)
    seg = bars.iloc[lo:hi]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.plot(seg.index, seg["high"], color="#9ca3af", lw=0.8, label="high")
    ax.plot(seg.index, seg["low"], color="#9ca3af", lw=0.8, label="low")
    ax.plot(seg.index, seg["close"], color="#111827", lw=1.2, label="close")
    ax.axhline(row["entry_px"], color="#2563eb", ls="--", lw=1, label=f"entry {row['entry_px']:.2f}")
    ax.axhline(row["stop_px"], color="#b3261e", ls=":", lw=1.2, label=f"stop {row['stop_px']:.2f}")
    ax.axhline(row["target_px"], color="#047857", ls=":", lw=1.2, label=f"target {row['target_px']:.2f}")
    ax.scatter([seg.index[int(row["entry_i"]) - lo]], [row["entry_px"]], marker="^", s=90,
               color="#2563eb", zorder=5, label=f"{'long' if row['trade_side'] > 0 else 'short'}")
    ax.scatter([seg.index[int(row["exit_i"]) - lo]], [row["exit_px"]], marker="o", s=80,
               color={"target": "#047857", "stop": "#b3261e"}.get(row["exit_reason"], "#6b7280"),
               zorder=5, label=f"exit ({row['exit_reason']})")
    ax.set_title(f"Representative fade: {row['exit_reason']}, R={row['r_multiple']:.2f}, "
                 f"hold={int(row['hold_bars'])} bars")
    ax.legend(fontsize=8, ncol=2, loc="best"); plt.tight_layout(); plt.show()
else:
    print("no trades resolved on this sample - nothing to draw (a null is expected).")'''),

        md("""## §E Robustness & derived verdict

Walk-forward EV sign consistency across purged folds, Deflated Sharpe at the honest trial count,
then the **fully derived** verdict (`supported` + every failing clause named). This paragraph is
read from `run()`, never asserted by hand.
"""),
        code('''print(f"walk-forward EV sign consistency: {v['fold_sign_consistency']} over {v['n_folds']} folds "
      f"(gate >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
print(f"deflated strategy Sharpe: {v['dsr']}")
print(f"\\nVERDICT supported = {v['supported']}")
print("all clauses passed" if not v["reasons"] else "failing clauses:")
for _r in v["reasons"]:
    print("  - " + _r)
print(f"\\nconfig.TRIALS after this run = {v['n_trials']}. "
      "A null is an acceptable outcome given gold's demonstrated continuation drift.")'''),
    ]
