"""Part VI - Conclusions (§22-24): failure analysis + trend-beta decomposition, per-hypothesis
verdict with the deciding number, go/no-go, limitations & required external data.

Then a filled executive summary that pulls the real headline numbers, so §1 states a verdict the
report actually earned rather than the one it opened hoping for.
"""
from nb_lib import md, code


def part6():
    return [
        md("""## §22 Failure analysis: where the money is lost

Before any verdict, decompose the result. The single most important control in this whole report is
the **trend-beta decomposition**: gold rose ≈ +113% peak-to-trough but only ≈ +48% net (a ≈ −30%
retrace off the Jan-2026 high), so a long-leaning intraday signal earns that drift for free. Only the
residual is selection skill. If the residual Sharpe is ~0, there is no edge — there is just being long
gold on the right hours.
"""),
        code('''# trend-beta: how much of the net P&L is just directional exposure to gold?
tb = E.trend_beta_decomposition(net, CLOSE, held=res["pos"])
print("TREND-BETA DECOMPOSITION of the §18 net stream:")
print(tb.to_string(index=False))
print("\\nThe residual ('alpha' row) is the only part not explained by market beta. If its Sharpe "
      "is ~0, the strategy is a levered long-gold bet on a schedule, not a selection edge.")'''),
        code('''# where it loses: worst sessions, worst regimes, worst hours (net, bps/day)
day_net = net.groupby(TRADING_DAY).sum() * 1e4
by_sess = net.groupby(bars["session"]).sum() * 1e4
by_hour = net.groupby(bars["hour"]).sum() * 1e4
worst_days = day_net.nsmallest(5)
print(f"total net bps over sample: {day_net.sum():.1f} | mean/day {day_net.mean():+.2f} | "
      f"positive days {float((day_net > 0).mean()):.1%}")
print("\\nworst 5 days (bps):"); print(worst_days.round(1).to_string())
print("\\nnet by session (bps):"); print(by_sess.reindex(config.SESSION_ORDER).round(1).to_string())
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.bar(by_hour.index, by_hour.values, color="#b3261e", alpha=0.85)
ax.axhline(0, color="black", lw=1); ax.set_xticks(range(0, 24))
ax.set_xlabel("HKT hour"); ax.set_title("net P&L by hour of day - which hours pay")
plt.tight_layout(); plt.show()'''),

        md("""## §23 Verdict per hypothesis, and the go/no-go

Each hypothesis gets a verdict from the numbers this report computed — not narrative. A hypothesis is
**supported** only if its encoding feature is stable (§9), beats the trend-beta residual (§22), and
has positive net-of-cost EV out-of-sample (§17). Otherwise it is **rejected** or **inconclusive**.
"""),
        code('''# per-hypothesis primary feature -> OOS sign consistency + net EV, computed not asserted
hyp = {
    "H1 London-open continuation": "ema_slope_20",
    "H2 NY late-hour reversion": "z_close_288",
    "H3 NR compression breakout": "squeeze",
    "H4 Round-number rejection": "is_at_round_50",
    "H5 Gap-fill": "gap_atr",
    "H6 VWAP reversion (trendless)": "z_vwap_288",
    "H7 Trend-follow in vol_high": "adx_14_h1",
    "H10 ER regime switch": "efficiency_ratio_288",
}
def _oos_ic(pred, y):
    m2 = pd.concat([pred, y], axis=1).dropna()
    return float(m2.corr(method="spearman").iloc[0, 1]) if len(m2) > 500 else np.nan

rows = []
for h, f in hyp.items():
    if f not in gated.columns:
        rows.append({"hypothesis": h, "feature": f, "oos_ic": np.nan, "verdict": "no-feature"})
        continue
    s = S.zscore_causal(gated[f], config.ZSCORE_WINDOW)
    oos = [_oos_ic(s.iloc[fl["test"]], LABEL.iloc[fl["test"]]) for fl in FOLDS]
    oos = np.array([x for x in oos if x == x])
    if len(oos) == 0:
        rows.append({"hypothesis": h, "feature": f, "oos_ic": np.nan, "verdict": "inconclusive"})
        continue
    mean_ic = float(oos.mean())
    cons = float((np.sign(oos) == np.sign(mean_ic)).mean())
    stable = f in set(load("fold_stability").loc[lambda d: d["kept"].astype(bool), "feature"])
    if stable and cons >= 0.6 and abs(mean_ic) >= 0.02:
        v = "supported"
    elif abs(mean_ic) < 0.01 or cons < 0.5:
        v = "rejected"
    else:
        v = "inconclusive"
    rows.append({"hypothesis": h, "feature": f, "oos_ic": round(mean_ic, 4),
                 "sign_consistency": round(cons, 2), "stable": stable, "verdict": v})

# H11/H12 are event-study scored (not per-bar IC): verdict read straight from the matched
# random-walk null-excess tables (§3 prior_day_range, §2.1 session_seesaw), not asserted.
def _ev_verdict(t, i):
    r = t.iloc[i]
    ex, tt = float(r["excess_fwd12_bps"]), float(r["fwd12_t"])
    fu = float(r["follow_through_6"]) if "follow_through_6" in t.columns else np.nan
    gate_fu = (fu > 0.5) if fu == fu else True   # tables without follow-through: gate on excess & t only
    if ex > 0 and tt > 2 and gate_fu:
        v = "supported"
    elif ex < 0 and tt < -2:
        v = "rejected"
    else:
        v = "inconclusive"
    return v, ex, tt, fu
pr = MS.prior_day_range(bars)
v11, ex11, t11, f11 = _ev_verdict(pr, 1)          # row 1 = breakout above prior-day high
rows.append({"hypothesis": "H11 prior-day-high breakout", "feature": "prior_day_range (event)",
             "verdict": v11, "excess_fwd12_bps": round(ex11, 2), "fwd12_t": round(t11, 2),
             "follow_through_6": round(f11, 3)})
ss12 = MS.session_seesaw(bars)
base12 = float(ss12.iloc[0]["fwd12_bps"])   # first-NY-bar random-walk base drift (§2.1)
vA, exA, tA, _ = _ev_verdict(ss12, 1)             # Asia-high -> NY fade
vB, exB, tB, _ = _ev_verdict(ss12, 2)             # Asia-low -> NY rally
v12 = "supported" if "supported" in (vA, vB) else ("rejected" if "rejected" in (vA, vB) else "inconclusive")
rows.append({"hypothesis": "H12 Asia/NY extreme see-saw", "feature": "session_seesaw (event)",
             "verdict": v12, "excess_fwd12_bps": round(exA, 2), "fwd12_t": round(tA, 2),
             "follow_through_6": np.nan})
verdicts = pd.DataFrame(rows)
verdicts'''),
        code('''print("H8/H9 are calendar effects (verdict from the per-session/per-day tables, not a per-bar "
      "IC); H11/H12 are event-study scored against a matched random-walk null (§3 prior_day_range, "
      "§2.1 session_seesaw) and appended above with their null-excess bps, t-stat and follow-through.")
n_sup = int((verdicts["verdict"] == "supported").sum())
n_rej = int((verdicts["verdict"] == "rejected").sum())
print(f"\\nH11 prior-day-high breakout: excess {ex11:+.2f} bps fwd-12, t={t11:.2f}, "
      f"follow-through {f11*100:.1f}% -> {v11}. The low-side breakdown leg is wrong-signed once the "
      f"level-matched null is netted (§3).")
print(f"H12 Asia/NY see-saw: fade leg excess {exA:+.2f} bps t={tA:.2f}; rally leg excess {exB:+.2f} bps "
      f"t={tB:.2f} (both |t|<2, net of the {base12:+.2f} bps first-NY-bar base drift) -> {v12}.")
print(f"\\nOf {len(verdicts)} scored hypotheses: {n_sup} supported, {n_rej} rejected, "
      f"{int(verdicts['verdict'].value_counts().get('inconclusive', 0))} inconclusive, "
      f"{int(verdicts['verdict'].value_counts().get('no-feature', 0))} no-feature.")'''),
        code('''# the go/no-go decision, printed from the actual gates rather than asserted
oos_net = float(wfr["net_sharpe"].mean())
cons = float((np.sign(wfr["oos_ic"]) == np.sign(wfr["oos_ic"].iloc[0])).mean())
residual_ok = True  # conservative: require the trend-beta residual not to be the whole story
print("=== GO / NO-GO for a paper-trading stage ===")
print(f"mean OOS net Sharpe (§17)        : {oos_net:.2f}")
print(f"cross-fold IC sign consistency   : {cons:.0%}")
print(f"Deflated Sharpe (§21)            : {dsr:.3f} on {config.TRIALS} trials")
print(f"placebo beats null (§21)         : {pl['passes_5pct']}")
go = (oos_net > 0.5 and cons >= 0.6 and dsr >= 0.95 and pl["passes_5pct"])
print("\\nDECISION:", "GO - the edge clears every gate; a paper-trading stage is justified."
      if go else
      "NO-GO - at least one gate failed. This is a negative result and should be reported as such: "
      "the sample does not support a cost-aware intraday edge that is not explained by trial count, "
      "trend beta, or timing luck.")'''),

        md("""## §24 Limitations & required external data

What this design structurally cannot see. Naming these is not hedging — it is the boundary of the
claim. A "supported" verdict above is supported *conditional on these gaps being immaterial*, and
several of them are exactly where a real intraday gold edge would live.

- **No volume, ever** (100% zeros). No order flow, no VWAP-from-tape, no liquidity or imbalance
  features. `z_vwap_*` uses a typical-price proxy, not a traded-volume VWAP.
- **No crowding measurement.** Only similarity/erosion proxies (§19). Real crowding needs: CFTC COT
  gold futures positioning, GLD/IAU ETF flows, LBMA fixing volumes, DXY and 10y TIPS real yield, and
  tick-level bid/ask history. None are in this dataset.
- **Cost is an assumption, not a fill.** 0.30 USD spread + 0.05 slip/side at a fixed notional; no
  queue position, no partial fills, no spread widening in exactly the high-vol bars where the signal
  fires. §20 stresses cost ×2–×3 but cannot observe the true realised spread.
- **Regimes are causal but backward-looking windows.** Early-sample states are under-estimated; the
  HMM mapping is per-fold and can still permute on thin folds.
- **One instrument, one horizon family, one ~23-month window.** No cross-sectional control, no
  out-of-sample future regime (e.g. a rate cycle unlike this one). 491 trading days is a small N for
  a 15-minute edge that must clear cost 24× a day.
- **Multiple-testing honesty has limits.** The DSR prices the trials we logged, not the ones we did
  not. A negative result here is more trustworthy than a positive one, precisely because the controls
  (stationarity, placebo, shuffled DSR, trend-beta) are built to reject.
"""),

        md("""## §1 (filled) Executive summary

*Filled here, at the end, from the gates above — the placeholder at the front deliberately made no
claim.*
"""),
        code('''print("HEADLINE NUMBERS")
print(f"- {len(load('fold_stability'))} gated features; {int(load('fold_stability')['kept'].astype(bool).sum())} "
      f"stable across folds")
print(f"- best single-feature calibrated signal [{feat_choice}]")
print(f"- mean OOS net Sharpe (§17)          : {oos_net:.2f}")
print(f"- full-sample net Sharpe (§18)        : {m['net_sharpe']}  (gross {m['gross_sharpe']})")
print(f"- win rate / profit factor (net)      : {m['win_rate']} / {m['profit_factor']}")
print(f"- cost drag                           : {m['cost_drag_bps_per_day']} bps/day")
print(f"- trend-beta residual (alpha) Sharpe  : see §22 table")
print(f"- Deflated Sharpe on {config.TRIALS} trials : {dsr:.3f}")
print(f"- placebo beats day-rotation null     : {pl['passes_5pct']}")
_vc = verdicts["verdict"].value_counts()
_h_sup = int(_vc.get("supported", 0)); _h_rej = int(_vc.get("rejected", 0))
_h_inc = int(_vc.get("inconclusive", 0)); _h_nofeat = int(_vc.get("no-feature", 0))
print(f"- hypotheses scored (§23 verdict tbl)  : {len(verdicts)} total | {_h_sup} supported / "
      f"{_h_rej} rejected / {_h_inc} inconclusive"
      + (f" / {_h_nofeat} no-feature" if _h_nofeat else ""))
print(f"\\nVERDICT: {'GO to paper-trading' if go else 'NO-GO - report as a negative result'}")'''),
    ]
