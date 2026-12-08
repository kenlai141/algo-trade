"""Entry-time regression notebook cells (XAUUSD M5).

Companion report to ../scripts/entry_timing_regression.py - the shared ML harness that regresses
the *best low-volatility entry time* per setup (H10/H11/H12/gbt/ema250) and reports, reward-only,
whether a learned entry timing captures upside versus fixed/oracle/random comparators.

Every table is read from ``R.run(study, lam=PRIMARY_LAM)`` loaded by path - none is typed in. The
harness is run ONCE for all five studies in the first cell (the in-kernel ``config.TRIALS``
accumulator then mirrors the CLI ``--all`` exactly); later cells only RENDER the stored DataFrames,
so re-running never double-counts the deflator. Matplotlib only.

Reward-only, NO stop: every number bounds UPSIDE and is NOT a tradeable P&L (spec section 7c).
"""
from nb_lib import md, code


# Study prose for each section header. The three MATURE setups reuse an existing event producer;
# H10/H12 INVENT a discrete setup where today there is only a feature / a descriptive statistic and
# are reported APART from the mature ones, never pooled (spec section 7d).
MATURE = {
    "gbt": ("Prior-level break, ANY session - the raw level break (NOT the GBT model's own output), "
            "so entry timing is not fed a second learned signal."),
    "h11": ("Asia-session prior-day-range break, continuation side - the mature hand-specified Asia "
            "break-continuation event (notebook 03)."),
    "ema250": ("Dual-mode EMA250 regime run-heads - the first bar in a day where "
               "`dual_mode_position(dist, slope, K=2)` turns non-zero; side = position sign."),
}
NEW_RULE = {
    "h10": ("`efficiency_ratio_288` crossing UP through ER_HI while `volpct < H10_VOL_MAX` (a low-vol "
            "trend onset). **NEW discrete rule (section 7d)** - invented for this study, reported apart, "
            "never pooled with the mature setups."),
    "h12": ("See-saw: fade the Asia-session move at the day's first NY bar. **NEW discrete rule "
            "(section 7d)** - reported apart, never pooled with the mature setups."),
}


def _section(title, blurb):
    return md(f"## {title}\n\n{blurb}\n\nLearned vs fixed/oracle/random entry timing, reward-only:")


def entry_timing_cells():
    cells = [
        md("""## §A Hypothesis & posture

**Hypothesis:** for a given intraday setup, the *timing* of the entry is itself predictable, and the
best entry moment tends to land where local volatility is relatively small (enter into compression,
ahead of expansion). We test this as a **supervised regression** whose target is the day's best entry
offset, `argmax_e [ reward-only MFE_R(e) - λ·volpct(e) ]` (1R = 3×ATR(300), day-end capped), learned
from features available **at the setup bar only** (no lookahead).

**Posture: the NULL is pre-registered** (design `docs/superpowers/specs/2026-12-08-entry-timing-regression-design.md`, sections 0 and 7). This is a *new experiment type* that sits alongside - and does
**not** replace - each setup's existing verdict. The reward axis is **reward-only (no stop)**: every
number bounds upside and none of it is a tradeable P&L. `argmax` over a near-random-walk day is largely
"where the day's extreme happened", so a clean null (`predicted ≈ fixed ≈ random`, or DSR ≤ 0.5) is the
honest, expected, publishable outcome - the value is the *ceiling diagnostic* plus whether any of that
ceiling is reachable by a leak-free rule. Verdict gates (all five, section 5): predicted beats fixed AND
random AND 0 (at 1× and 2× cost); Deflated Sharpe > 0.5 at honest `config.TRIALS`; purged fold EV-sign
≥ 0.60; and predicted enters at LOWER `volpct` than random.
"""),
        code('''# One implementation shared with the CLI: load the harness by path and run all five at the primary
# lambda ONCE. config.TRIALS is a process-global deflator already imported by the setup cells, so the
# harness and this notebook bump the SAME counter -- mirroring the CLI `--all` run. render_study() only
# reads stored DataFrames, so no cell re-runs a study.
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location("entry_timing_regression",
                                     ROOT / "scripts" / "entry_timing_regression.py")
R = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(R)

_t0 = config.TRIALS
RES = {s: R.run(s, lam=R.PRIMARY_LAM) for s in R.STUDIES}
print(f"reward-only (NO stop): every number below bounds UPSIDE and is NOT a tradeable P&L.")
print(f"config.TRIALS {_t0} -> {config.TRIALS} across the five runs (a full study adds the label arm + "
      f"two model heads; an insufficient-event study adds only its label arm).")
print("\\nheadline (primary lambda):")
for s in R.STUDIES:
    v = RES[s]["verdict"]
    if "reason" in v:
        print(f"  {s:7s}  ->  {v['reason']}  (n_events={v.get('n_events')})")
    else:
        print(f"  {s:7s}  supported={str(v['supported']):5s}  fold_sign={v['fold_sign_consistency']}  "
              f"dsr={v['dsr'].get('dsr')}  ev_stressed={v['dsr'].get('ev_stressed_bps')}bps  "
              f"n_trials={v['n_trials']}  model_fails={v.get('model_fails')}")

def render_study(st):
    """Pretty-print one study's stored run: three tables + the derived verdict + an EV bar chart.
    The comparator order predicted/fixed_naive/oracle/random is the whole story -- a learned edge
    needs the red (predicted) bar clearly ABOVE both fixed and random AND a lower entry volpct."""
    o = RES[st]
    v = o["verdict"]
    print(f"== ENTRY-TIME REGRESSION: {st}  lam={o['lam']:g}  "
          f"(reward-only, NO stop -- upside ceiling, not P&L) ==")
    for sec in ("label_diag", "model_metrics", "comparators"):
        df = o[sec]
        print(f"\\n[{sec}]")
        if df is not None and len(df):
            print(df.to_string(index=False))
        else:
            print("  (empty -- study abstained, insufficient events for a scored run)")
    print(f"\\nVERDICT: supported = {v.get('supported')}  ->  {v}")
    comp = o["comparators"]
    if comp is not None and len(comp):
        cols = {"predicted": "#b3261e", "fixed_naive": "#2563eb",
                "oracle": "#047857", "random": "#6b7280"}
        fig, ax = plt.subplots(figsize=(7, 3.4))
        b = ax.barh(comp["comparator"], comp["ev_net_bps"].fillna(0),
                    color=[cols.get(x, "#6b7280") for x in comp["comparator"]])
        ax.bar_label(b, fmt="%.2f", padding=3)
        ax.axvline(0, color="#374151", lw=1)
        ax.set_xlabel("reward-only EV net of cost (bps) -- upside ceiling, NOT P&L")
        ax.set_title(f"{st}: learned vs fixed/oracle/random entry timing")
        plt.tight_layout(); plt.show()'''),
    ]

    # Mature setups first, then the two NEW-RULE setups, kept in separate groups (section 7d).
    labels = ["§B", "§C", "§D", "§E", "§F"]
    ordered = [("gbt", MATURE), ("h11", MATURE), ("ema250", MATURE),
               ("h10", NEW_RULE), ("h12", NEW_RULE)]
    for lab, (study, table) in zip(labels, ordered):
        cells.append(_section(f"{lab} {study}", table[study]))
        cells.append(code(f'render_study("{study}")'))

    cells.append(md("""## §G Cross-study summary - the predicted-vs-fixed-vs-random gap

The single most informative view, restricted to the **three MATURE setups** (gbt, H11, ema250) that
produced enough events: the reward-only EV of the **learned** entry timing next to the **fixed-naive**
and **random-placebo** comparators. A real timing edge is predicted clearly above both; a null is three
bars at roughly the same height. This is an *upside envelope*, not P&L (section 7c). Per section 7d the
two **new-rule** setups (H10, H12) are deliberately NOT pooled into this cross-study figure - each stands
alone in its own section (§E, §F) because their discrete event rule is invented here.
"""))
    cells.append(code('''# Cross-study gap of the reward-only EV for the MATURE setups only (section 7d: never pool the
# invented-rule H10/H12 with these). The gap (or its absence) between predicted and the two no-skill
# comparators IS the result; entry volpct is shown so the "low-vol timing" claim is visible.
_MATURE_ORDER = ("gbt", "h11", "ema250")
_rows = []
for s in _MATURE_ORDER:
    comp = RES[s]["comparators"]
    if comp is None or not len(comp):
        continue
    ev = comp.set_index("comparator")["ev_net_bps"]
    vol = comp.set_index("comparator")["mean_entry_volpct"]
    _rows.append({"study": s, "predicted_bps": ev.get("predicted"), "fixed_bps": ev.get("fixed_naive"),
                  "random_bps": ev.get("random"), "pred_entry_volpct": vol.get("predicted"),
                  "rand_entry_volpct": vol.get("random"), "supported": RES[s]["verdict"]["supported"]})
print("(new-rule setups H10/H12 excluded from this pooled view per section 7d; see sections E and F)")
if _rows:
    summ = pd.DataFrame(_rows)
    print("reward-only EV gap (bps) -- NOT P&L:")
    print(summ.to_string(index=False))
    x = np.arange(len(summ)); w = 0.26
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(x - w, summ["predicted_bps"].fillna(0), w, color="#b3261e", label="predicted")
    ax.bar(x,      summ["fixed_bps"].fillna(0),      w, color="#2563eb", label="fixed-naive")
    ax.bar(x + w,  summ["random_bps"].fillna(0),     w, color="#6b7280", label="random")
    ax.set_xticks(x); ax.set_xticklabels(summ["study"])
    ax.axhline(0, color="#374151", lw=1); ax.legend(fontsize=8)
    ax.set_ylabel("reward-only EV net of cost (bps, NOT P&L)")
    ax.set_title("MATURE setups: predicted vs fixed vs random (reward-only ceiling)")
    plt.tight_layout(); plt.show()
else:
    print("no study produced a comparator table (every setup abstained on insufficient events).")'''))

    cells.append(md("""## §H Reading this report - the null framing (spec §0, §7)

**This experiment pre-registers the NULL, not a win.** Three things a reader must not mistake:

1. **Reward-only ≠ tradeable P&L (§7c).** No stop is applied anywhere. `ev_net_bps` and the reach
   columns are *upside envelopes* - how much of a day's favourable excursion a given entry timing
   could touch - never a book you could run. The bracket studies (notebooks 03-09) hold the P&L role.
2. **The oracle column is a ceiling, not a target (§0).** `argmax_e MFE_R(e)` over a near-random-walk
   day is largely "where the day's extreme happened". The open question is whether *any* of that
   ceiling is reachable by a leak-free model that only sees bars ≤ `setup_i`.
3. **H10 and H12 invent a discrete setup (§7d)** where today there is only a feature / a descriptive
   statistic; their rules are pre-registered (single quantile, one-run-per-day) and reported **apart
   from** the three mature setups (gbt, H11, ema250), never pooled. `1R` uses the **entry-bar**
   ATR(300)[e] (§7f), so absolute R here is not directly comparable to the fib/continuation tables.

A `supported = True` here would be the repo's *first* learned timing edge - and it is still only an
upside statement, not a strategy, until a bracketed (stop-aware) backtest confirms it. Reproduce:
`.venv/Scripts/python.exe scripts/entry_timing_regression.py --all`
(results doc: `docs/entry-timing-regression-results.md`).
"""))
    return cells
