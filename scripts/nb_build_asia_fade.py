"""Asia prior-day breakout FADE -> EMA100 study notebook cells (XAUUSD M5).

Companion report to ../scripts/asia_breakout_fade_study.py - the gated study that shipped
without its own notebook (its null is documented only in docs/asia-breakout-fade-results.md).
Renders the verdict machinery itself: the headline-vs-controls table, the mechanism statistic
(EMA100 reach rate vs entry distance) that explains WHY the geometry cannot express the
hypothesis, one representative fade drawn on the bars, and the fully derived verdict.
Every number is read from FADE.run(bars); none is typed in. Matplotlib only.
"""
from nb_lib import md, code


def asia_fade_cells():
    return [
        md("""## §A Hypothesis & posture

**Hypothesis:** when the first **Asia-session** bar (00:00-08:00 London) *closes* strictly
beyond yesterday's high or low, that break is a false move: **fade it** (short the up-break,
long the down-break), entering at the next bar's open, **targeting the dynamic M5 EMA100** as
the reversion magnet, stopped at the breakout bar's extreme, flat by the trading day's end.

**Posture: a gated falsification test** (design:
`docs/superpowers/specs/2026-12-02-asia-breakout-fade-ema100-design.md`). The headline must
clear **all** of: positive net EV (and still positive at 2x cost), beat a **non-Asia fade**
control (C1 - is this an Asia effect at all?), beat a **join-the-break** control (C2 - mirrored
geometry; does the move actually extend?), keep its EV sign across >= 60% of purged
walk-forward folds, and clear Deflated Sharpe > 0.5 at the honest trial count.

This is the *reversal* direction of the prior-day-level axis; its sibling
(`notebooks/03_asia_poke_london_sweep.ipynb` §H) tests the continuation direction - and that
one, not this one, is what the data supported.
"""),
        code('''# one implementation shared with the CLI checker: load the study module by path.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("asia_fade_study", ROOT / "scripts" / "asia_breakout_fade_study.py")
FADE = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(FADE)

out = FADE.run(bars=bars)              # triggers -> walks -> controls -> WF/DSR -> verdict
v = out["verdict"]
brk = FADE.find_breakouts(FADE.add_ema100(FADE.add_prev_day_levels(bars)), session="asia")
print(f"asia breakout triggers = {len(brk)}   headline trades = {len(out['trades'])}"
      f"   trials counted = {v['n_trials']}")
print(f"VERDICT supported = {v['supported']}")
for k, cond in [("EV > 0 (1x cost)", out["headline"].iloc[0]["ev_net_bps"] > 0),
                ("EV > 0 (2x cost)", v["ev_stressed_bps"] > 0),
                ("beats C1 non-Asia fade",
                 out["headline"].iloc[0]["ev_net_bps"] > out["c1_nonasia"]["ev_net_bps"]),
                ("beats C2 join-the-break",
                 out["headline"].iloc[0]["ev_net_bps"] > out["c2_join"]["ev_net_bps"]),
                (f"fold sign consistency >= {config.STABILITY_MIN_SIGN_CONSISTENCY}",
                 v["fold_sign_consistency"] >= config.STABILITY_MIN_SIGN_CONSISTENCY),
                ("deflated Sharpe > 0.5", v["dsr"]["dsr"] > 0.5)]:
    print(f"  {'PASS' if cond else 'FAIL'}  {k}")'''),

        md("""## §B Headline vs controls

Three books, one trigger engine: the hypothesis (**asia/fade**), the **non-Asia placebo** (C1 -
same rule outside the Asia window; if it scores higher, "Asia" carries no edge), and
**join-the-break** (C2 - mirrored geometry: enter with the break, stop at the opposite extreme,
2R continuation target; if joining beats fading, the *direction* itself is wrong).
"""),
        code('''hl = out["headline"]
print(hl.to_string(index=False))
print("  note: in the asia/join row, ema100_reach_rate is the 2R continuation-reach rate,")
print("  not an EMA100 touch - the join has no EMA100 target.")
fig, ax = plt.subplots(figsize=(7, 4))
_b = ax.bar(list(hl["tag"]), hl["ev_net_bps"].fillna(0),
            color=["#b3261e" if t == "asia/fade" else "#6b7280" for t in hl["tag"]])
ax.bar_label(_b, fmt="%.2f", padding=2)
ax.axhline(0, color="#374151", lw=1)
ax.set_ylabel("EV net of cost (bps)")
ax.set_title("Fade the Asia break vs its controls")
plt.tight_layout(); plt.show()'''),

        md("""## §C Why the geometry fails - the mechanism statistics

Two numbers decide the story before the sign even matters: how many fades actually **reach**
the EMA100 target, and how far the EMA100 sat from the entry (in ATRs). A reversion magnet
~4 ATR away behind a very tight breakout-bar stop means the position is stopped out long
before the reversion can pay - the trade cannot express the hypothesis it was built from.
"""),
        code('''tr = out["trades"]
if len(tr):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].hist(tr["dist_ema_entry"].dropna(), bins=30, color="#2563eb", alpha=0.8)
    axes[0].axvline(tr["dist_ema_entry"].median(), color="#b3261e", ls="--",
                    label=f"median {tr['dist_ema_entry'].median():.1f} ATR")
    axes[0].set_xlabel("|EMA100 - entry| at entry (ATR)")
    axes[0].set_title("Distance to the reversion target")
    axes[0].legend(fontsize=8)
    _re = tr["exit_reason"].value_counts(normalize=True)
    axes[1].bar(_re.index, _re.values, color=["#b3261e", "#047857", "#6b7280"][:len(_re)])
    axes[1].set_ylabel("share of trades")
    axes[1].set_title(f"Exit reasons (target-reach = {hl.iloc[0]['ema100_reach_rate']:.1%})")
    plt.tight_layout(); plt.show()
    print(tr["exit_reason"].value_counts().to_string())
print(f"\\nmean entry distance to EMA100 = {hl.iloc[0]['mean_dist_to_ema100_at_entry']} ATR, "
      f"EMA100 reach rate = {hl.iloc[0]['ema100_reach_rate']}, "
      f"avg R = {hl.iloc[0]['avg_r_multiple']}")
print("per-side (transparency, not a gate):")
print(out["per_side"].to_string(index=False))'''),

        md("""## §D One representative fade, drawn on the bars

The fade with the largest |R|: entry at the bar after the close-beyond, the breakout bar's
extreme as the stop, and the *dynamic* EMA100 as the moving target, over the Asia-session price
action. Illustrative of the geometry - the statistics live in §B-§C.
"""),
        code('''tr = out["trades"]
if len(tr):
    row = tr.loc[tr["r_multiple"].abs().idxmax()]
    lo = max(0, int(row["brk_i"]) - 6); hi = min(len(bars), int(row["exit_i"]) + 4)
    bb = FADE.add_ema100(FADE.add_prev_day_levels(bars))
    seg = bb.iloc[lo:hi]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    ax.plot(seg.index, seg["high"], color="#9ca3af", lw=0.8, label="high")
    ax.plot(seg.index, seg["low"], color="#9ca3af", lw=0.8, label="low")
    ax.plot(seg.index, seg["close"], color="#111827", lw=1.2, label="close")
    ax.plot(seg.index, seg["ema100"], color="#7c3aed", lw=1.4, label="EMA100 (target)")
    ax.axhline(row["entry_px"], color="#2563eb", ls="--", lw=1, label=f"entry {row['entry_px']:.2f}")
    ax.axhline(row["stop_px"], color="#b3261e", ls=":", lw=1.2, label=f"stop {row['stop_px']:.2f}")
    ax.scatter([seg.index[int(row["brk_i"]) - lo]],
               [bb["close"].iloc[int(row["brk_i"])]], marker="x", s=90, color="#d97706",
               zorder=5, label="breakout close (trigger)")
    ax.scatter([seg.index[int(row["exit_i"]) - lo]], [row["exit_px"]], marker="o", s=80,
               color={"target": "#047857", "stop": "#b3261e"}.get(row["exit_reason"], "#6b7280"),
               zorder=5, label=f"exit ({row['exit_reason']})")
    ax.set_title(f"Representative fade: {row['exit_reason']}, R={row['r_multiple']:.2f}, "
                 f"hold={int(row['exit_i']) - int(row['entry_i'])} bars")
    ax.legend(fontsize=8, ncol=2, loc="best")
    plt.tight_layout(); plt.show()
else:
    print("no trades resolved - nothing to draw.")'''),

        md("""## §E Robustness & derived verdict

Purged walk-forward EV sign consistency, Deflated Sharpe on the per-trade stream at the honest
`config.TRIALS`, the 2x cost stress, and the all-clauses verdict - all emitted by the study's
own `run()`, not re-implemented here.
"""),
        code('''print(f"walk-forward EV sign consistency: {v['fold_sign_consistency']} over {v['n_folds']} folds "
      f"(gate >= {config.STABILITY_MIN_SIGN_CONSISTENCY})")
print(f"deflated strategy Sharpe: {v['dsr']}")
print(f"cost-stressed ({config.COST_STRESS_MULT}x) headline EV = {v['ev_stressed_bps']} bps")
print(f"\\nVERDICT supported = {v['supported']}")
print("\\nWhat the null says (and what to do with it): the fade loses on every clause that "
      "matters, while the mirrored join (C2) scores positive - the Asia break *extends*, it "
      "does not revert. The continuation direction was then tested as its own pre-registered "
      "study: scripts/asia_break_continuation_study.py "
      "(notebooks/03_asia_poke_london_sweep.ipynb §H). "
      "Reproduce: .venv/bin/python scripts/asia_breakout_fade_study.py "
      "(--cost-mult 2 for the stress; results doc: docs/asia-breakout-fade-results.md).")'''),
    ]
