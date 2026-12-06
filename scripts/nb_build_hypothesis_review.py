"""Hypothesis-review notebook cells: every non-RL study, re-run in one kernel.

Companion to scripts/build_hypothesis_review_notebook.py. Covers the five committed
non-RL analyses - Asia fade, Asia continuation, EMA250 dual-mode regime, ICT liquidity
sweep, Asia-poke descriptive - plus a recap of the H1-H12 screening table. Every number
is recomputed here from the study modules' own `run()` (loaded by path), so the report
cannot drift from the CLIs; nothing is typed in except quotes explicitly labelled as the
documented prior result. Matplotlib only, matching the other notebooks.
"""
from nb_lib import md, code


def hypothesis_review_cells():
    return [
        md("""## §A What this review covers, and the one caveat about shared state

Five committed analyses answer the repo's non-RL hypotheses. Four are **gated** - a verdict
is *derived* by code from pre-registered clauses (positive after-cost EV, a matched control
it must beat, purged walk-forward sign consistency, Deflated Sharpe, a 2x cost stress); the
fifth is **descriptive** frequency work that gates nothing.

| Study | Question | Runner |
|---|---|---|
| Asia fade -> EMA100 | does an Asia break of yesterday's high/low *revert* to the EMA100? | `scripts/asia_breakout_fade_study.py` |
| Asia continuation | does the same break *continue* in a fixed 3xATR(300) bracket? | `scripts/asia_break_continuation_study.py` |
| EMA250 dual-mode | follow the trend near the EMA250, fade it when stretched too far | `scripts/ema250_regime_study.py` |
| ICT liquidity sweep | does a sweep-and-reclaim of an equal-high/low pool reverse? | `scripts/ict_liquidity_sweep_study.py` |
| Asia poke / London sweep | how often do these levels get poked/swept at all? | `scripts/asia_poke_london_sweep_study.py` |

**Caveat - shared trial counter.** `alpharesearch.config.TRIALS` is a global multiplicative
penalty in the Deflated Sharpe. Each CLI run counts only its own trials; this kernel runs all
studies in sequence, so from here on every `dsr` printed is deflated against the *cumulative*
count - stricter than the CLI, never friendlier. The trial counter after each section is
printed as we go.
"""),
        code('''import time as _time

# All study modules loaded by path - the same objects the CLI checkers run, so this
# notebook and the CLIs cannot disagree (same pattern as the ICT notebook's builder).
import importlib.util as _ilu

def _load_module(name, rel):
    spec = _ilu.spec_from_file_location(name, ROOT / rel)
    m = _ilu.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m

Fade = _load_module("fade_study", "scripts/asia_breakout_fade_study.py")
Cont = _load_module("cont_study", "scripts/asia_break_continuation_study.py")
ICT  = _load_module("ict_sweep",  "scripts/ict_liquidity_sweep_study.py")
EMA  = _load_module("ema250",     "scripts/ema250_regime_study.py")
POKE = _load_module("asia_poke",  "scripts/asia_poke_london_sweep_study.py")

# gates that decide "supported", read from config rather than hard-coded
GATE_WFRAC = config.STABILITY_MIN_SIGN_CONSISTENCY
GATE_DSR   = 0.5
print(f"5 study modules loaded | gates: fold sign-consistency >= {GATE_WFRAC}, "
      f"DSR > {GATE_DSR}, cost stress {config.COST_STRESS_MULT}x")
print(f"config.TRIALS at start = {config.TRIALS}")'''),

        md("""## §B Prior-day break, fade side - Asia -> EMA100 *(gated)*

**Hypothesis:** the first Asia bar to *close* strictly beyond yesterday's high/low is a false
break; fade it, targeting the dynamic M5 EMA100, stopped at the breakout bar's extreme.
Controls: C1 non-Asia fade (is this an Asia effect at all?), C2 join-the-break (mirrored
geometry - does the move actually extend?). Verdict below is derived by the study's own
`run()`; see `docs/asia-breakout-fade-results.md`.
"""),
        code('''_t0 = _time.perf_counter()
out_fade = Fade.run(bars=bars)
_v = out_fade["verdict"]
print(f"[fade] {len(out_fade['trades'])} headline trades, "
      f"trials now {config.TRIALS}  ({_time.perf_counter()-_t0:.0f}s)")
print("headline vs controls:")
print(out_fade["headline"].to_string(index=False))'''),
        code('''_v = out_fade["verdict"]
print(f"VERDICT (derived): supported = {_v['supported']}")
print(f"  fold sign-consistency {_v['fold_sign_consistency']} over {_v['n_folds']} folds "
      f"(gate >= {GATE_WFRAC})   deflated Sharpe {_v['dsr']['dsr']} at {_v['n_trials']} trials")
print(f"  2x-cost headline EV = {_v['ev_stressed_bps']} bps (must stay > 0)")
print("per-side (transparency, not a gate):")
print(out_fade["per_side"].to_string(index=False))'''),

        md("""## §C Prior-day break, continuation side - join, 3xATR(300) bracket *(gated)*

**Hypothesis:** flip the direction of §B - *join* the Asia break of the prior-day level, risk
a frozen 1R = 3xATR(300), target k x R (k in {2,3}); two hold modes: `run` (carry across days)
and `session` (flat at Asia end). Controls: C1 geometry-mirrored fade, C2 non-Asia placebo.
This is the repo's first *supported* session result - with the discounts the interpretation
cell spells out. Design: `docs/superpowers/specs/2026-12-03-asia-break-continuation-design.md`.
"""),
        code('''_t0 = _time.perf_counter()
out_cont = Cont.run(bars=bars)
print(f"[continuation] {len(out_cont['trades'])} primary trades, "
      f"trials now {config.TRIALS}  ({_time.perf_counter()-_t0:.0f}s)")
print("variant grid (primary = asia/join/k2/run):")
print(out_cont["grid"].to_string(index=False))'''),
        code('''_v = out_cont["verdict"]
print("matched controls (primary geometry):")
print(out_cont["controls"].to_string(index=False))
print(f"\\nVERDICT (derived): supported = {_v['supported']}")
print(f"  fold sign-consistency {_v['fold_sign_consistency']} over {_v['n_folds']} folds"
      f"   deflated Sharpe {_v['dsr']['dsr']} at {_v['n_trials']} trials")
print(f"  2x-cost primary EV = {_v['ev_stressed_bps']} bps")
print("per-side (transparency, not a gate):")
print(out_cont["per_side"].to_string(index=False))'''),
        code('''# §B and §C share the same trigger - put the two headline EVs side by side. The
# continuation study re-derives the fade leg itself, so this is one trigger definition,
# two directions, no cross-study stitching.
_r = out_cont["controls"].set_index("tag")
print("same Asia-break trigger, join vs fade (both from the continuation study's engine):")
print(f"  join/k2/run EV = {_r.loc['asia/join/k2/run', 'ev_net_bps']:>7} bps   "
      f"(fade/k2/run EV = {_r.loc['asia/fade/k2/run', 'ev_net_bps']:>7} bps)")
print(f"  non-Asia join placebo EV = {_r.loc['nonasia/join/k2/run', 'ev_net_bps']} bps "
      f"-> generic continuation, not an Asia-only effect")'''),

        md("""## §D EMA250 displacement regime - dual-mode follow/fade *(gated)*

**Hypothesis:** near the M5 EMA250 follow the slope's trend; once price has stretched more
than K x ATR away, fade it back. Stage 1 checks the *shape* (EV by signed distance band);
Stage 2 trades the dual-mode position over a bounded (hour x horizon x K) grid, each scored
cell incrementing `config.TRIALS`. A winning cell must clear cost, a day-rotation placebo,
walk-forward sign consistency and Deflated Sharpe - plus two controls that can kill the
claim: a mode-inversion (flip near/far) and a trend-beta decomposition.
Design: `docs/superpowers/specs/2026-12-01-ema250-regime-design.md`.
"""),
        code('''_t0 = _time.perf_counter()
_barsE, _featsE, _labelsE = EMA.load_frames()
out_ema = EMA.run(quiet=True)
print(f"[ema250] grid scored, trials now {config.TRIALS}  ({_time.perf_counter()-_t0:.0f}s)")
print("STAGE 1 - mean forward EV (bps) by signed distance-from-EMA250 band:")
print(out_ema["band"].pivot_table(index="dist_band", columns="horizon",
                                  values="mean_fwd_bps", sort=False).to_string())'''),
        code('''_g = out_ema["grid"]
print(f"STAGE 2 - {len(_g)} scored cells; top 10 by net EV:")
print(_g.sort_values("ev_net_bps", ascending=False).head(10).to_string(index=False))
_b = out_ema["best"]
_c = out_ema["controls"]
print(f"\\nbest cell: K={_b['K_atr']} h={_b['horizon']} entry_hour={_b['entry_hour']}HKT "
      f"n={int(_b['n_trades'])} EV_net={_b['ev_net_bps']:.2f} bps")
print(f"  inversion (flip near/far) EV = {_c['inversion_ev_net_bps']} bps "
      f"- hypothesis must beat its own inversion")
print(f"  day-rotation placebo exceeded p95? {_c['placebo_exceeds_p95']}"
      f"   | fold sign-consistency {_c['fold_sign_consistency']} over {_c['n_folds']} folds")
print(f"  deflated Sharpe {out_ema['dsr']['dsr']} at {out_ema['dsr']['n_trials']} trials")
print("  trend-beta decomposition:")
print(_c["beta"].to_string(index=False))'''),
        code('''# Verdict bar from spec §5, derived here (the EMA study prints, it does not emit a
# verdict dict like the others). Cost stress = re-score the winning cell at 2x cost.
_s = EMA.cell_controls(_barsE, _featsE, _labelsE, float(_b["K_atr"]),
                       str(_b["horizon"]), int(_b["entry_hour"]),
                       cost_mult=config.COST_STRESS_MULT)
_ema_pass = {
    "net EV > 0 (best cell)": _b["ev_net_bps"] > 0,
    f"survives {config.COST_STRESS_MULT}x cost": _s["ev_net_bps"] > 0,
    "beats mode-inversion": _b["ev_net_bps"] > _c["inversion_ev_net_bps"],
    "placebo (day-rotation)": bool(_c["placebo_exceeds_p95"]),
    f"fold sign consistency >= {GATE_WFRAC}":
        float(_c["fold_sign_consistency"]) == float(_c["fold_sign_consistency"])   # NaN-safe (NaN fails)
        and _c["fold_sign_consistency"] >= GATE_WFRAC,
    f"deflated Sharpe > {GATE_DSR}": out_ema["dsr"]["dsr"] > GATE_DSR,
}
for _k, _ok in _ema_pass.items():
    print(f"  {'PASS' if _ok else 'FAIL'}  {_k}")
print(f"\\nVERDICT (derived): supported = {all(_ema_pass.values())} "
      f"(2x-cost EV {_s['ev_net_bps']} bps)")'''),

        md("""## §E ICT liquidity-sweep reversal *(gated, two-stage)*

**Hypothesis:** a bar that *pierces* an equal-high/low liquidity pool (clustered confirmed
swing pivots) and reclaims back inside within two bars is a stop-hunt; fade it in a frozen
1R = 3xATR(300) bracket. Stage 1 tests the mechanism - first-touch reversal probability vs a
deterministic matched-control base rate; Stage 2 tests tradability - the EV grid behind a
mode-inversion (C1) and a base-rate placebo book (C2). `supported` additionally requires the
Stage-1 gate to pass. Design: `docs/superpowers/specs/2026-12-04-ict-liquidity-sweep-design.md`.
"""),
        code('''_t0 = _time.perf_counter()
out_ict = ICT.run(bars=bars)
_v = out_ict["verdict"]
print(f"[ict] {len(out_ict['sweeps'])} sweep events, {len(out_ict['trades'])} trades, "
      f"trials now {config.TRIALS}  ({_time.perf_counter()-_t0:.0f}s)")
_s1 = out_ict["stage1"]
print("STAGE 1 - mechanism: first-touch P(+1R before -1R), events vs base rate:")
print(f"  event p={_s1['p_event']} (n={_s1['n_event']})  base p={_s1['p_base']} "
      f"(n={_s1['n_base']})  z={_s1['z']}  gate passed={_s1['passed']}")'''),
        code('''print("STAGE 2 - variant grid (primary = fade/k2):")
print(out_ict["grid"].to_string(index=False))
print("\\nmatched controls (fade vs C1 join vs C2 base-rate book):")
print(out_ict["controls"].to_string(index=False))
_v = out_ict["verdict"]
print(f"\\nVERDICT (derived): supported = {_v['supported']}")
for _r in _v["reasons"]:
    print("  - failed: " + _r)
if not _v["reasons"]:
    print("  (all clauses cleared)")
print(f"  fold sign-consistency {_v['fold_sign_consistency']} over {_v['n_folds']} folds"
      f"   deflated Sharpe {_v['dsr']['dsr']} at {_v['n_trials']} trials")'''),

        md("""## §F Asia poke / London sweep *(descriptive - nothing is gated here)*

Frequency facts behind §B/§C: how often the Asia session pokes the prior day's high/low, how
often London sweeps both Asia extremes in one day, and whether "the open sits near the level
-> the level gets poked" actually conditions. Crude EVs are printed as magnitudes only - the
gated versions of these ideas are §B and §C. Runner: `scripts/asia_poke_london_sweep_study.py`.
"""),
        code('''_pb = POKE.add_prev_day_levels(bars)
_t = POKE.build_day_table(_pb)
_t["year"] = [pd.Timestamp(d).year for d in _t.index]
_p = POKE.poke_stats(_t); _s = POKE.sweep_stats(_t)
_n = len(_t)
print(f"trading days = {_n}")
print("PART 1 - Asia pokes prior-day levels (intrabar, strict):")
print(pd.DataFrame({"days": [_n]*3,
                    "rate": [_p["poke_up"].mean(), _p["poke_dn"].mean(),
                             (_p["poke_up"] | _p["poke_dn"]).mean()]},
                   index=["poke prev HIGH", "poke prev LOW", "poke either"]).round(3))
print(f"  ANY bar closes beyond either level: {_p['anyclose_either'].mean():.3f}")'''),
        code('''print("does London sweep BOTH Asia extremes in the same day?")
print(_s.round(3).to_string())'''),
        code('''print("'open close to the level -> it gets poked', conditioned on open distance (ATR):")
for _lev, _dist, _poke, _hold in [("prev_high", "open_dist_ph_atr", "poke_up", "close_above"),
                                  ("prev_low", "open_dist_pl_atr", "poke_dn", "close_below")]:
    _buckets = pd.cut(_p[_dist], [-np.inf, 0.25, 0.5, 1.0, 2.0, np.inf],
                      labels=["<=0.25", "0.25-0.5", "0.5-1", "1-2", ">2"])
    _tab = (pd.DataFrame({"open_dist_atr_bucket": _buckets,
                          "poked": _p[_poke].astype(float),
                          "close_held": _p[_hold].astype(float)})
            .groupby("open_dist_atr_bucket", observed=True)
            .agg(n=("poked", "size"), poke_rate=("poked", "mean"),
                 close_hold_rate=("close_held", "mean")))
    print(f"\\nAsia open vs {_lev}: (base poke rate over all days = {_p[_poke].mean():.3f})")
    print(_tab.round(3).to_string())'''),

        md("""## §G The screening line - H1-H12 from the main alpha-research plan

The five analyses above are the *event-study* line. Before them, 12 hypotheses were screened
mostly through IC and market-structure summaries (notebook 01, `market_structure.py`,
`features.py` - not single-purpose runners, so they are quoted, not re-run here; the verdicts
below are the ledger in `docs/superpowers/plans/2026-11-28-xauusd-alpha-research.md`):

| ID | Hypothesis | Documented verdict |
|---|---|---|
| H1 | London-open continuation | inconclusive |
| H2 | NY late-hour reversion | inconclusive |
| H3 | NR7 compression -> expansion | rejected |
| H4 | round-number rejection | rejected |
| H5 | gap-fill | rejected |
| H6 | VWAP reversion (trendless) | no feature survived the gate |
| H7 | trend-follow in `vol_high` | rejected |
| H8 | post-LBMA drift | calendar (not IC-scored) |
| H9 | day-of-week | calendar (not IC-scored) |
| H10 | efficiency-ratio regime switch | inconclusive |
| H11 | prior-day-high breakout | **supported - high leg only** (+3.4 bps excess, t = 2.85, 71% follow-through; low leg wrong-signed) |
| H12 | Asia<->NY extreme see-saw | inconclusive - one leg marginal |

The one screening *positive* (H11's high-side continuation) points the same way as §C: breaks
of salient recent levels **extend**, they don't revert. The fade/continuation pair (§B/§C) and
the ICT sweep (§E) are exactly that question run through the full gated engine.
"""),

        md("""## §H Combined verdict table - every number recomputed in this kernel

The four gated studies' verdicts, pulled from their own `verdict` dicts (§D's is derived from
the spec's clause list). `trials_at_verdict` is the cumulative in-kernel counter - higher than
any single CLI's, so the DSRs shown are *more* deflated than the published docs'.
"""),
        code('''def _ev(df, tag):
    """net EV of one tagged row; NaN if the book is empty (an absent control must not
    silently read as zero in the summary table)."""
    _r = df[df["tag"] == tag]
    return round(float(_r["ev_net_bps"].iloc[0]), 2) if len(_r) else float("nan")


_rows = [
    {"study": "asia fade -> EMA100", "supported": bool(out_fade["verdict"]["supported"]),
     "EV_bps": _ev(out_fade["headline"], "asia/fade"),
     "fold_consistency": out_fade["verdict"]["fold_sign_consistency"],
     "dsr": out_fade["verdict"]["dsr"]["dsr"], "trials_at_verdict": out_fade["verdict"]["n_trials"]},
    {"study": "asia break continuation", "supported": bool(out_cont["verdict"]["supported"]),
     "EV_bps": _ev(out_cont["grid"], "asia/join/k2/run"),
     "fold_consistency": out_cont["verdict"]["fold_sign_consistency"],
     "dsr": out_cont["verdict"]["dsr"]["dsr"], "trials_at_verdict": out_cont["verdict"]["n_trials"]},
    {"study": "ema250 dual-mode", "supported": all(_ema_pass.values()),
     "EV_bps": round(float(_b["ev_net_bps"]), 2),
     "fold_consistency": _c["fold_sign_consistency"],
     "dsr": out_ema["dsr"]["dsr"], "trials_at_verdict": config.TRIALS},
    {"study": "ict liquidity sweep", "supported": bool(out_ict["verdict"]["supported"]),
     "EV_bps": _ev(out_ict["grid"], "fade/k2"),
     "fold_consistency": out_ict["verdict"]["fold_sign_consistency"],
     "dsr": out_ict["verdict"]["dsr"]["dsr"], "trials_at_verdict": out_ict["verdict"]["n_trials"]},
]
_summary = pd.DataFrame(_rows)
print(_summary.to_string(index=False))'''),
        md("""### Reading the table

- **One supported hypothesis:** the Asia-break *continuation* (§C). Its `supported = True` is
  derived by the study's own clause list, and it is the repo's only gated positive. Read the
  three discounts in notebook 03 §H before getting excited: much of the edge is overnight
  carry (the session-flat mode is roughly half), the non-Asia placebo is also positive (a
  generic break-continuation effect, not an Asia anomaly), and per-trade EV is thin.
- **Three clean nulls** (§B fade, §D EMA250, §E ICT sweep) - each failing on after-cost EV
  and/or its matched control, not on harness technicalities. §E is the most interesting null:
  unlike §B, its direction controls *passed* (the fade out-signs both the join and the base
  rate) - the reversal lean is weakly real but untradeable at $0.38/round-turn.
- **Consistency:** with the screening line (§G), where every reversal-shaped hypothesis was
  rejected or inconclusive and the single positive was again *continuation*. The data keeps
  saying gold extends from salient levels rather than reverting from them, at M5, net of cost.

**Bottom line:** of the non-RL hypotheses reviewed, the only one worth reading further is
**prior-day-break continuation** (§C, notebook 03 §H) - and as a research finding, not a
live strategy.
"""),

        md("""## §I Reproduce

```bash
# individual studies (each counts only its own trials):
.venv/bin/python scripts/asia_breakout_fade_study.py
.venv/bin/python scripts/asia_break_continuation_study.py
.venv/bin/python scripts/ema250_regime_study.py
.venv/bin/python scripts/ict_liquidity_sweep_study.py
.venv/bin/python scripts/asia_poke_london_sweep_study.py
# this notebook, from the repo root:
.venv/bin/python scripts/build_hypothesis_review_notebook.py --execute
```
"""),
    ]
