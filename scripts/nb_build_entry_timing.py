"""Entry-time regression notebook cells (XAUUSD M5).

Companion report to ../scripts/entry_timing_regression.py - the shared ML harness that regresses
the *best low-volatility entry time* per setup (H10/H11/H12/gbt/ema250) and reports, reward-only,
whether a learned entry timing captures upside versus fixed/oracle/random comparators.

Every table is read from ``R.run(study, lam=PRIMARY_LAM)`` loaded by path - none is typed in. The
harness is run ONCE for all five studies in the first cell (the in-kernel ``config.TRIALS``
accumulator then mirrors the CLI ``--all`` exactly); later cells only RENDER the stored DataFrames,
so re-running never double-counts the deflator. Matplotlib only.

Section H is the one exception to "render only": it re-sweeps the harness's OWN event adapters and
risk definition (``R.ADAPTERS``, ``R._suffix_extremes``, 1R = 3*ATR(300) at the entry bar) to bin a
different yardstick -- did the entry touch +2R at all, with the day-end leg of the return thrown
away -- and gates itself by reproducing each study's ``fixed_naive`` row at offset 1.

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
number bounds upside and none of it is a tradeable P&L - with one deliberate exception, section H.2,
which puts a -1R stop back on the same entries to show what those touch rates are worth. `argmax` over
a near-random-walk day is largely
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

    cells.append(md("""## §H The +2R touch, binned by entry time (day-end return removed)

Every EV above is a *mean return*: a missed target still gets paid whatever the rest of the trading
day drifted to, because `reward_only_trades` closes a non-touching entry at the day-end close. This
section throws that away and asks the narrower yes/no: **entering at this bar, does the path touch
+2R (`k = PRIMARY_K`) before the day's last bar?** Nothing else counts -- no stop (section H.2 puts one
back), no day-end return.
The unit is unchanged (1R = 3xATR(300) read AT the entry bar, spec section 7f), so this is the same
`reach_2R` column of sections B-F, just cut by the entry bar's HKT hour instead of by comparator.

Two readings caveats, both of which change what a row means:

1. **The hour profile is partly a clock.** A 2R run needs room, and the trading day ends 05:55 HKT,
   so an entry at 03:00 has ~17 bars left and an entry at 08:00 has ~240. The `bars_left` column and
   the equal-runway cut (>= 150 bars, ~12.5h) exist to separate "which hour is good" from "how much
   of the day is left in it".
2. **`n` counts (event, entry-bar) slots, not independent events.** Consecutive slots of one event
   share nearly the same path, so the standard errors implied by the z column are optimistic. The
   honest sample size is the event count (gbt 451, h11 237, h12 483, ema250 1, h10 0).

Unlike sections B-G, nothing in this section is learned: no feature matrix, no model, no fold split,
no seed. The tables are a deterministic read of the bar path, so they should reproduce byte-for-byte
on any machine -- the divergence to watch for when re-executing this notebook is in the ML arms.

The first cell's gate is not decoration: at offset 1 the sweep must reproduce each study's own
`fixed_naive` `reach_2R` and `mean_MFE_R`, so a bin that drifted from the harness fails loudly.
"""))
    cells.append(code('''# One row per (event, legal entry bar): the event definitions, the day window, the flat tail and
# the risk unit all come from the harness itself, never re-derived here. The day-index arrays are
# hoisted out of the per-event loop on purpose -- recomputing them per event makes the sweep
# quadratic in bars.
eb = R.add_entry_volpct(R._load_bars())
_op, _hi, _lo = (eb[c].to_numpy(float) for c in ("open", "high", "low"))
_at, _bf = eb["atr300"].to_numpy(float), eb["bar_from_end"].to_numpy()
_hr = eb.index.hour.to_numpy()
_de_idx, _ds_idx = R._day_end_index(eb), R._day_start_index(eb)

_rows, _nev, EVENTS = [], {}, {}
for _st in R.STUDIES:
    _ev = R.ADAPTERS[_st](eb)
    EVENTS[_st] = _ev.reset_index(drop=True)
    _ns = 0
    for _r in _ev.itertuples():
        _si, _sd = int(_r.setup_i), float(_r.side)
        _de = int(_de_idx[_si])
        _smax, _smin = R._suffix_extremes(_hi, _lo, int(_ds_idx[_si]), _de)
        _e = np.arange(_si + 1, _de + 1)
        if not len(_e):
            continue
        _e = _e[(_bf[_e] >= config.FLAT_BUFFER_BARS) & np.isfinite(_at[_e]) & np.isfinite(_op[_e])]
        _rk = R.RISK_ATR_MULT * _at[_e]
        _e, _rk = _e[_rk > 0], _rk[_rk > 0]
        if not len(_e):
            continue
        _mf = (np.maximum(0.0, (_smax[_e] - _op[_e]) / _rk) if _sd > 0
               else np.maximum(0.0, (_op[_e] - _smin[_e]) / _rk))
        _rows.append(pd.DataFrame({"study": _st, "hour": _hr[_e], "side": _sd,
                                   "offset": _e - _si, "left": _de - _e, "mfe_r": _mf,
                                   "hit": _mf >= R.PRIMARY_K}))
        _ns += len(_e)
    _nev[_st] = (len(_ev), _ns)
SLOTS = pd.concat(_rows, ignore_index=True)
SLOTS["obin"] = pd.cut(SLOTS["offset"], bins=[0, 1, 6, 13, 25, 49, 97, int(1e9)],
                       labels=["+1 bar", "2-6", "7-12", "13-24", "25-48", "49-96", "97+"],
                       right=True)
print(f"success = touch +{R.PRIMARY_K:g}R (1R = {R.RISK_ATR_MULT:g}xATR({R.ATR_N}) at the entry bar). "
      f"No stop, no day-end return.")
for _st in R.STUDIES:
    _e, _s = _nev[_st]
    _sub = SLOTS[SLOTS["study"] == _st]
    if len(_sub):
        _pool = round(100 * float(_sub["hit"].mean()), 1)
        print(f"  {_st:7s} {_e:5d} events -> {_s:8,d} entry slots   pooled hit {_pool}%")
    else:
        print(f"  {_st:7s} {_e:5d} events -> no legal entry slot (study abstains)")

# Gate against sections B-F: the offset-1 slice of this sweep IS the fixed-naive comparator.
_chk = []
for _st in R.STUDIES:
    _cp = RES[_st]["comparators"]
    if _cp is None or not len(_cp):
        _chk.append({"study": _st, "note": "abstained - no comparator table to check against"})
        continue
    _fx = _cp.set_index("comparator").loc["fixed_naive"]
    _one = SLOTS[(SLOTS["study"] == _st) & (SLOTS["offset"] == 1)]
    _chk.append({"study": _st, "n_slots": len(_one), "n_fixed_naive": int(_fx["n"]),
                 "hit2R_bins": round(100 * float(_one["hit"].mean()), 1),
                 "reach_2R_fixed": round(100 * float(_fx["reach_2R"]), 1),
                 "mfe_bins": round(float(_one["mfe_r"].mean()), 3),
                 "mean_MFE_R_fixed": float(_fx["mean_MFE_R"])})
_cd = pd.DataFrame(_chk)
print(_cd.to_string(index=False))
for _c in _chk:
    if "hit2R_bins" in _c:
        assert abs(_c["hit2R_bins"] - _c["reach_2R_fixed"]) < 0.2, _c
        assert abs(_c["mfe_bins"] - _c["mean_MFE_R_fixed"]) < 0.01, _c
print("offset-1 slice reproduces the fixed_naive reach_2R / mean_MFE_R of sections B-F (0.2pp / 0.01R).")'''))
    cells.append(code('''# The binned statistics. Per study: hit rate by entry hour, the same hours restricted to slots with
# a long runway left (so hours are compared on equal terms), and the coarse HKT band rollup.
_RUNWAY = 150


def _hour_table(df, floor=None):
    d = df if floor is None else df[df["left"] >= floor]
    if not len(d):
        return None
    g = d.groupby("hour").agg(n=("hit", "size"), hit2R=("hit", "mean"),
                              hit3R=("mfe_r", lambda x: (x >= 3).mean()),
                              mean_mfe_r=("mfe_r", "mean"), med_mfe_r=("mfe_r", "median"),
                              bars_left=("left", "mean"))
    base = float(d["hit"].mean())
    g["vs_pool_pp"] = (100 * g["hit2R"] - 100 * base).round(1)
    g["z"] = ((g["hit2R"] - base) / np.sqrt(base * (1 - base) / g["n"])).round(1)
    for _c in ("hit2R", "hit3R"):
        g[_c] = (100 * g[_c]).round(1)
    g[["mean_mfe_r", "med_mfe_r"]] = g[["mean_mfe_r", "med_mfe_r"]].round(2)
    g["bars_left"] = g["bars_left"].round(0)
    return g


_present = [s for s in R.STUDIES if (SLOTS["study"] == s).any()]
for _st in _present:
    _sub = SLOTS[SLOTS["study"] == _st]
    _pool = round(100 * float(_sub["hit"].mean()), 1)
    print(f"== {_st}: hit +2R by entry hour (HKT). Pooled base {_pool}% over {len(_sub):,} slots "
          f"({_nev[_st][0]} events).")
    print(_hour_table(_sub).to_string())
    _b = _sub.assign(band=[MS._session_bucket(int(x)) for x in _sub["hour"]]).groupby("band").agg(
        n=("hit", "size"), hit2R=("hit", "mean"), mean_mfe_r=("mfe_r", "mean"))
    _b["hit2R"] = (100 * _b["hit2R"]).round(1)
    _b["mean_mfe_r"] = _b["mean_mfe_r"].round(2)
    print(f"coarse HKT bands (Asia 06:00-15:55, London 16:00-20:55, NY else). NOTE: the harness's "
          f"own `asia` label is London-clock 03:00-08:00 = HKT 10:00-15:55, so this is not that session.")
    print(_b.reindex(["Asia", "London", "NY"]).to_string())
    _g2 = _hour_table(_sub, floor=_RUNWAY)
    if _g2 is None:
        print(f"no slot has >= {_RUNWAY} bars of day left - the setup sits late in the trading day, "
              f"so the equal-runway cut is empty by construction.")
    else:
        _lr0 = _sub[_sub["left"] >= _RUNWAY]
        _p2 = round(100 * float(_lr0["hit"].mean()), 1)
        print(f"equal runway: only slots with >= {_RUNWAY} bars (~{5 * _RUNWAY / 60:.0f}h) of the "
              f"day still left, {len(_lr0):,} slots, pooled base in that subset {_p2}%.")
        print(_g2.to_string())

print("hit +2R by bars since the setup (long-runway slots only, i.e. freshness vs the clock):")
_lr = SLOTS[SLOTS["left"] >= _RUNWAY]
print((100 * _lr.pivot_table(index="study", columns="obin", values="hit", aggfunc="mean",
                             observed=True)).round(1).to_string())
print("slot counts:")
print(_lr.pivot_table(index="study", columns="obin", values="hit", aggfunc="size",
                      observed=True).to_string())

fig, _ax = plt.subplots(1, 2, figsize=(12.5, 4.2), sharey=True)
for _a, _f, _t in ((_ax[0], None, "all entry slots"),
                   (_ax[1], _RUNWAY, f">= {_RUNWAY} bars of day left")):
    for _st in _present:
        _g = _hour_table(SLOTS[SLOTS["study"] == _st], floor=_f)
        if _g is None:
            continue
        _a.plot(_g.index, _g["hit2R"], marker="o", ms=3.5, lw=1.4, label=_st)
    _a.set_xlabel("entry hour (HKT)"); _a.set_ylim(0, 70)
    _a.set_title(f"share of entries touching +2R before day end -- {_t}")
    _a.legend(fontsize=8)
_ax[0].set_ylabel("hit +2R (% of entry slots)")
plt.tight_layout(); plt.show()'''))

    cells.append(md("""### §H.2 The same entries with the stop back on

The tables above have **no stop**, on purpose (spec §7c), which makes them touch rates and not win
rates. A `+2R` touch here may be a path that first went 1R adverse and recovered -- a real bracket
would have closed it at a loss long before the target. This cell adds exactly one barrier (-1R stop
against the same +2R target, same events, same entry at `setup_i + 1`, same 1R) and resolves a
same-bar double touch **against** the trade, so the comparison is a floor.

Why the honest break-even is not 50%: with a 2R target and a 1R stop, `EV_R = p(2-c) - (1-p)(1+c) =
3p - 1 - c`, so the break-even win rate is `(1 + c)/3` -- about **34%** once the round-turn cost `c`
is included, not a coin flip. A driftless path between barriers sitting at +2 and -1 also reaches the
far one exactly a third of the time by geometry, so anything near 33% is no edge at all.

This is a simplified first-passage walk, not [`alpharesearch/order_backtest.py`](../../alpharesearch/order_backtest.py):
same-day flat, bar-level touches, no gap handling. It exists to bound what the stop does to the §H
numbers; the authoritative bracketed P&L for these setups stays in the stop-aware studies
(notebooks 03-09).
"""))
    cells.append(code('''# Same events the sweep used (EVENTS from the cell above), one barrier added.
_bo, _bh, _bl, _bc = (eb[x].to_numpy(float) for x in ("open", "high", "low", "close"))
_bat, _bbf = eb["atr300"].to_numpy(float), eb["bar_from_end"].to_numpy()
_cps = config.COST_PER_SIDE
_br = []
for _st in R.STUDIES:
    for _r in EVENTS[_st].itertuples():
        _si, _sd = int(_r.setup_i), float(_r.side)
        _e, _de = _si + 1, int(_de_idx[_si])
        if _e > _de or _bbf[_e] < config.FLAT_BUFFER_BARS or not np.isfinite(_bo[_e]):
            continue
        _rk = R.RISK_ATR_MULT * _bat[_e]
        if not _rk > 0:
            continue
        _f = _bo[_e]
        _tg, _sp = _f + _sd * R.PRIMARY_K * _rk, _f - _sd * _rk
        _hit, _ex = "flat_close", _bc[_de]
        for _j in range(_e, _de + 1):
            _s = (_bl[_j] <= _sp) if _sd > 0 else (_bh[_j] >= _sp)
            _t = (_bh[_j] >= _tg) if _sd > 0 else (_bl[_j] <= _tg)
            if _s:
                _hit, _ex = "stop", _sp
                break
            if _t:
                _hit, _ex = "target", _tg
                break
        _mx = float(np.max(_bh[_e:_de + 1])) if _sd > 0 else float(np.min(_bl[_e:_de + 1]))
        _touch = bool((_mx >= _tg) if _sd > 0 else (_mx <= _tg))
        _br.append({"study": _st, "hit": _hit, "touch": _touch,
                    "touch_via_stop": bool(_touch and _hit != "target"),
                    "cost_r": 2 * _cps / _rk,
                    "r_mult": (_sd * (_ex - _f) - 2 * _cps) / _rk,
                    "ret_net": _sd * float(np.log(_ex / _f)) - _cps / _f - _cps / _ex})
BR = pd.DataFrame(_br)

_g = BR.groupby("study").agg(n=("hit", "size"), n_touch=("touch", "sum"),
                             touch_nostop=("touch", "mean"),
                             win_bracket=("hit", lambda x: (x == "target").mean()),
                             stopout=("hit", lambda x: (x == "stop").mean()),
                             timeout=("hit", lambda x: (x == "flat_close").mean()),
                             n_via=("touch_via_stop", "sum"), mean_r=("r_mult", "mean"),
                             cost_r=("cost_r", "mean"),
                             ev_bps=("ret_net", lambda x: float(np.mean(x)) * 1e4))
for _c in ("touch_nostop", "win_bracket", "stopout", "timeout"):
    _g[_c] = (100 * _g[_c]).round(1)
_g["via_stop_pct"] = (100 * _g["n_via"] / _g["n_touch"]).round(1)
_g["breakeven_win"] = (100 * (1 + _g["cost_r"]) / 3).round(1)
_g["ev_bps"] = _g["ev_bps"].round(2)
_g[["mean_r", "cost_r"]] = _g[["mean_r", "cost_r"]].round(3)
print(f"target +{R.PRIMARY_K:g}R vs stop -1R, 1R = {R.RISK_ATR_MULT:g}xATR({R.ATR_N}) at the entry "
      f"bar, ties against the trade, cost ${_cps:.2f}/side")
print("via_stop_pct = of the trades that DO reach +2R, the share that pass through the stop first")
print(_g.to_string(index=False))

# Gate: the no-stop column must be the offset-1 hit rate of the sweep above, on the same n -- proof
# the two arms are the same trades and only the stop differs.
for _st in _g.index:
    _one = SLOTS[(SLOTS["study"] == _st) & (SLOTS["offset"] == 1)]
    _a, _b = float(_g.loc[_st, "touch_nostop"]), round(100 * float(_one["hit"].mean()), 1)
    assert _a == _b and int(_g.loc[_st, "n"]) == len(_one), (_st, _a, _b)
print("gate passed: touch_nostop == the sweep's offset-1 hit rate, same n, for every scored study.")

for _st in _g.index:
    _p = float(_g.loc[_st, "win_bracket"]) / 100
    _cr = float(_g.loc[_st, "cost_r"])
    _mr = float(_g.loc[_st, "mean_r"])
    _nt = int(_g.loc[_st, "n_touch"])
    _nv = int(_g.loc[_st, "n_via"])
    _vp = float(_g.loc[_st, "via_stop_pct"])
    print(f"  {_st}: 3p - 1 - c = {3 * _p - 1 - _cr:+.3f} R vs measured {_mr:+.3f} R (the gap is the "
          f"day-end flat exits) | {_nv} of {_nt} touches ({_vp}%) dip through the stop first")

_fig, _ax = plt.subplots(figsize=(7.8, 3.6))
_x = np.arange(len(_g))
_ax.bar(_x - 0.2, _g["touch_nostop"], 0.4, color="#047857", label="+2R touched, no stop (tables above)")
_ax.bar(_x + 0.2, _g["win_bracket"], 0.4, color="#b3261e", label="win rate with a -1R stop")
_ax.plot(_x, _g["breakeven_win"], "kD", ms=6, label="break-even win rate = (1+cost_R)/3")
_ax.set_xticks(_x)
_ax.set_xticklabels(_g.index)
_ax.set_ylabel("% of trades")
_ax.set_title("a +2R touch is not a win: the same entries with and without the stop")
_ax.legend(fontsize=8)
plt.tight_layout(); plt.show()'''))

    cells.append(md("""## §I Reading this report - the null framing (spec §0, §7)

**This experiment pre-registers the NULL, not a win.** Four things a reader must not mistake:

1. **Reward-only ≠ tradeable P&L (§7c).** No stop is applied in sections B-G. `ev_net_bps` and the reach
   columns are *upside envelopes* - how much of a day's favourable excursion a given entry timing
   could touch - never a book you could run. The bracket studies (notebooks 03-09) hold the P&L role.
   Section H.2 is the one place a stop comes back on, as a bounded illustration of what an envelope is
   worth, not as a replacement for those bracket studies.
2. **The oracle column is a ceiling, not a target (§0).** `argmax_e MFE_R(e)` over a near-random-walk
   day is largely "where the day's extreme happened". The open question is whether *any* of that
   ceiling is reachable by a leak-free model that only sees bars ≤ `setup_i`.
3. **H10 and H12 invent a discrete setup (§7d)** where today there is only a feature / a descriptive
   statistic; their rules are pre-registered (single quantile, one-run-per-day) and reported **apart
   from** the three mature setups (gbt, H11, ema250), never pooled. `1R` uses the **entry-bar**
   ATR(300)[e] (§7f), so absolute R here is not directly comparable to the fib/continuation tables.
4. **A +2R touch is not a win rate, and the fitted arm is not portable.** Roughly a third of the
   touches in section H pass through where a -1R stop would have closed the trade (section H.2), and
   the break-even win rate at a 2R:1R payoff is (1+cost_R)/3 ~ 34%, not 50%. Separately: sections B-G
   fit models, and re-executing this notebook on a different machine has been observed to change the
   fitted predictions enough to flip H11's `supported` while every deterministic row - including all of
   section H - reproduced exactly. See `docs/entry-timing-regression-results.md`,
   "Reproducibility across machines".

A `supported = True` here would be the repo's *first* learned timing edge - and it is still only an
upside statement, not a strategy, until a bracketed (stop-aware) backtest confirms it. Reproduce:
`.venv/Scripts/python.exe scripts/entry_timing_regression.py --all`
(results doc: `docs/entry-timing-regression-results.md`).
"""))
    return cells
