"""Market-structure extraction verification notebook cells.

Companion to the main research report. It isolates the evidence about the `market_structure`
primitives - a numeric self-check panel, two annotated price charts, and the placebo control that
decides whether any extracted support/resistance level carries information - so the report itself
stays focused on results and this material is not duplicated across notebooks (see the
cross-reference in §3 of the report).

§D does not reimplement the control. It loads `scripts/sr_spotcheck.py` by path, the same way the
shared setup cells load `build_cache.py`, so the notebook and the command-line checker can only
ever disagree if the file itself changed between runs.
"""
from nb_lib import md, code


def verification_cells():
    return [
        md("""## §A Extraction self-check

Before any structure number is trusted, this panel verifies the primitives are extracted
*correctly and causally*: pivots are true window extrema, a BOS-up is a genuine cross of the
standing high, mutating only future bars cannot move a confirmed level, round levels are exact
multiples, and `gap == open - prev_close`. The final `assert` aborts the notebook on any FAIL -
a mechanic we cannot verify is a mechanic we do not use.
"""),
        code('''# each check is an independent property; the panel, not a bare assert, is what the reader audits
_k = 3
_sw = MS.swings(bars, k=_k)
_hi = bars.index[(_sw["swing_high_mark"] == 1)]
_mid = bars.index.get_loc(_hi[len(_hi) // 2])
_seq = MS.market_structure_sequence(bars, k=_k)
_bev = _seq.index[_seq["bos_up"] > 0]
_cut = len(bars) // 2
_mut = bars.copy(); _mut.iloc[_cut:, _mut.columns.get_loc("high")] *= 1.5
_mut.iloc[_cut:, _mut.columns.get_loc("low")] *= 1.5
_sw2 = MS.swings(_mut, k=_k)
_rn = MS.round_number_proximity(bars, step=50.0)
_g = MS.daily_gaps(bars)
_or = MS.opening_range(bars, minutes=30)
_days = bars["trading_day"].drop_duplicates().tolist()
_i = len(_days) // 2
_prev_hi = bars.loc[bars["trading_day"] == _days[_i - 1], "high"].max()
_got_hi = MS.prior_day_levels(bars).loc[bars["trading_day"] == _days[_i], "prev_high"].iloc[0]
_pdr = MS.prior_day_range(bars)
_checks = {
    "pivot is window max": bars["high"].iloc[_mid] == bars["high"].iloc[_mid-_k:_mid+_k+1].max(),
    "pivot freq sane": 0.01 < (_sw["swing_high_mark"] == 1).mean() < 0.35,
    "BOS-up is real cross": bool((_sw["last_swing_high"].shift(1).reindex(_bev) < bars["close"].reindex(_bev)).all()),
    "swings causal (no peek)": bool(np.allclose(_sw["last_swing_high"].iloc[:_cut], _sw2["last_swing_high"].iloc[:_cut], equal_nan=True)),
    "round is x50 multiple": bool(np.allclose(_rn["nearest_round"].dropna() % 50, 0)),
    "round share sane": 0.0 < _rn["is_at_round_50"].mean() < 0.6,
    "gap == open-prev_close": bool(np.allclose(_g["gap"].dropna(), (_g["open"] - _g["prev_close"]).dropna())),
    "gap fill frac in [0,2]": bool(_g["gap_fill_frac"].dropna().between(0, 2.0).all()),
    "OR width non-negative": bool((_or["or_high"] >= _or["or_low"]).all()),
    "OR one row per day": abs(len(_or) - bars["trading_day"].nunique()) < 40,
    "summary returns 8 tables": set(MS.structure_summary(bars.iloc[:5000])) == {"events","compression","gaps","opening_range","break_retest","prior_day_range","seesaw","levels"},
    "seesaw returns 3 rows": len(MS.session_seesaw(bars)) == 3,
    "prior-day level = prev day max": bool(np.isclose(_prev_hi, _got_hi)),
    "prior-day range = 4 events + null": len(_pdr) == 5,
    "prior-day null excess = 0": abs(float(_pdr.set_index("event").loc["BASE at prior-day level (random-walk null)", "excess_fwd12_bps"])) < 1e-9,
    "prior-day follow-through in [0,1]": bool(_pdr["follow_through_6"].dropna().between(0, 1).all()),
}
_chk = pd.DataFrame({"check": list(_checks), "passed": list(_checks.values())})
print("MARKET-STRUCTURE EXTRACTION SELF-CHECK")
print(_chk.to_string(index=False))
_nfail = int((~_chk["passed"]).sum())
print(f"\\n{int(_chk['passed'].sum())}/{len(_chk)} checks passed")
assert _nfail == 0, f"{_nfail} structure-extraction checks FAILED - do not trust the structure tables"'''),

        md("""## §B Structure illustration

One representative trading day, annotated with what the module detected: confirmed swing
pivots (triangles), break-of-structure events (hollow arrows), the $50 round-number grid (grey
dotted lines) and the 30-minute opening range (gold). If the markers sit on the actual extrema
and crosses, the extraction is visually confirmed - the numeric panel above is the assertion,
this is the picture of it.

**This proves placement, not predictive value.** That a pivot is correctly detected says nothing
about whether price reacts *because* it is there; §D is the control that tests the claim, and no
level drawn here should be read as support or resistance until it has been through it.
"""),
        code('''# pick a full-length day near the middle so the window is dense, not a holiday stub
_sizes = bars.groupby("trading_day").size()
_full = _sizes[_sizes >= 240].index
_day = _full[len(_full) // 2]
d = bars[bars["trading_day"] == _day]
_k = 3
sw = MS.swings(d, k=_k)
seq = MS.market_structure_sequence(d, k=_k)
rn = MS.round_number_proximity(d, step=50.0)
orr = MS.opening_range(bars, minutes=30).loc[_day]

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(d.index, d["high"], lw=0.5, color="#9ca3af", label="high")
ax.plot(d.index, d["low"], lw=0.5, color="#9ca3af", label="low")
ax.plot(d.index, d["close"], lw=1.0, color="#111827", label="close")
# opening-range window (first 30 min) and its price band
x_or = d.index[min(5, len(d) - 1)]
ax.axvspan(d.index[0], x_or, color="#f59e0b", alpha=0.14, zorder=0, label="opening range (first 30m)")
ax.axhspan(orr["or_low"], orr["or_high"], color="#f59e0b", alpha=0.08, zorder=0)
# $50 round-number grid
for r in sorted(rn["nearest_round"].dropna().unique()):
    ax.axhline(r, color="#cbd5e1", lw=0.7, ls=":", zorder=0)
# swing pivots
hi_m = (sw["swing_high_mark"] == 1).to_numpy()
lo_m = (sw["swing_low_mark"] == 1).to_numpy()
ax.scatter(d.index[hi_m], d["high"].to_numpy()[hi_m], marker="v", s=52, color="#b3261e", zorder=5, label="swing high")
ax.scatter(d.index[lo_m], d["low"].to_numpy()[lo_m], marker="^", s=52, color="#0f766e", zorder=5, label="swing low")
# break-of-structure events
bu = (seq["bos_up"] > 0).to_numpy()
bd = (seq["bos_down"] > 0).to_numpy()
ax.scatter(d.index[bu], d["high"].to_numpy()[bu], marker="^", s=30, facecolors="none", edgecolors="#16a34a", linewidths=1.4, zorder=6, label="BOS up")
ax.scatter(d.index[bd], d["low"].to_numpy()[bd], marker="v", s=30, facecolors="none", edgecolors="#dc2626", linewidths=1.4, zorder=6, label="BOS down")
ax.set_title(f"Market structure detected on {_day.date()} (XAUUSD M5, HKT) - {len(d)} bars")
ax.set_ylabel("price (USD)"); ax.legend(loc="best", ncol=4, fontsize=8)
fig.autofmt_xdate(); plt.tight_layout(); plt.show()
print(f"swing highs={int(hi_m.sum())}, swing lows={int(lo_m.sum())}, "
      f"BOS up={int(bu.sum())}, BOS down={int(bd.sum())}, "
      f"round levels in play={int(rn['nearest_round'].nunique())}")'''),

        md("""## §C Prior-day range reaction

The `prior_day_range` indicator on one trading day: yesterday's high and low drawn as
horizontal levels, with the first bar that breaks above / below and the first bar that touches
then closes back inside (a rejection) marked. It is the picture behind the report's §3
prior-day-range table - a breakout that keeps trading beyond the level is a continuation, a
touch that snaps back is a rejection.

Whether the *level* is what makes that reaction worth trading, as opposed to the day simply
printing a new extreme, is decided in §D - read the two together.
"""),
        code('''# one day, prior-day high/low as levels, first breakout and first rejection marked
_sizes = bars.groupby("trading_day").size()
_full = _sizes[_sizes >= 240].index
_day = _full[len(_full) // 2]
d = bars[bars["trading_day"] == _day]
_lvl = MS.prior_day_levels(bars).loc[d.index[0]]
ph_, pl_ = float(_lvl["prev_high"]), float(_lvl["prev_low"])
brk_up = d.index[d["close"] > ph_]
rej_hi = d.index[(d["high"] >= ph_) & (d["close"] < ph_)]
brk_dn = d.index[d["close"] < pl_]
rej_lo = d.index[(d["low"] <= pl_) & (d["close"] > pl_)]

fig, ax = plt.subplots(figsize=(14, 5))
ax.plot(d.index, d["close"], lw=1.0, color="#111827", label="close")
ax.axhline(ph_, color="#b3261e", ls="--", lw=1.2, label=f"prior-day high {ph_:.0f}")
ax.axhline(pl_, color="#0f766e", ls="--", lw=1.2, label=f"prior-day low {pl_:.0f}")
if len(brk_up):
    ax.scatter(brk_up[0], ph_, marker="^", s=95, color="#16a34a", zorder=6, label="first breakout above")
if len(rej_hi):
    ax.scatter(rej_hi[0], ph_, marker="v", s=95, facecolors="none", edgecolors="#dc2626", linewidths=1.8, zorder=6, label="first rejection at high")
if len(brk_dn):
    ax.scatter(brk_dn[0], pl_, marker="v", s=95, color="#dc2626", zorder=6, label="first breakdown below")
if len(rej_lo):
    ax.scatter(rej_lo[0], pl_, marker="^", s=95, facecolors="none", edgecolors="#16a34a", linewidths=1.8, zorder=6, label="first rejection at low")
ax.set_title(f"Prior-day range reaction on {_day.date()} (XAUUSD M5, HKT) - {len(d)} bars")
ax.set_ylabel("price (USD)"); ax.legend(loc="best", ncol=3, fontsize=8)
fig.autofmt_xdate(); plt.tight_layout(); plt.show()
print(f"prior-day high={ph_:.2f}, prior-day low={pl_:.2f}; "
      f"bars above high={len(brk_up)} (first touch rejected {len(rej_hi)}x), "
      f"bars below low={len(brk_dn)} (first touch rejected {len(rej_lo)}x)")'''),

        md("""## §D Level placebo control

§A–§C establish that levels are *extracted* correctly. This section asks the only question that
matters for a trade: does price react because a level is there, or because the bar that reached a
level is, by construction, a bar sitting at a local extreme? Those two hypotheses give the same
sign, so the only way to separate them is to score the levels against a benchmark that has the
conditioning and not the location.

This section exists because the naive event study said **+11.6pp of reversal at t=+32** on the
pivot stream in §B. That number was wrong, and the placebo is what proves it. Both controls below
run over every full trading day in the cache, computed by
[`../scripts/sr_spotcheck.py`](../scripts/sr_spotcheck.py) - loaded here rather than copied, so
the report cannot drift from the checker.

- **Cross-day transplant** (§B's levels): each day's level *offsets from its own open* are
  re-sourced from a different day via `np.roll`, a guaranteed derangement. Same event geometry,
  unrelated price location.
- **Within-day paired placebo** (§C's levels): prior-day extremes are jittered ±10–45 USD and the
  round grid is rebuilt on a shifted lattice. Because the placebo is scored on the *same day*,
  that day's drift, range and volatility cancel, so the level must beat a wrong-price-everything-
  else-identical benchmark on the identical tape.
- **Level-free baselines**: `any bar at the day's running high`, and `the first bar beyond the
  open`. Neither contains a level, so they measure the conditioning alone.

Events are scored on the **first touch** only, and dropped if the forward window would cross
`config.FLAT_BUFFER_BARS` - a touch that cannot be closed same-day is not a trade, so counting it
would score an edge that is untradeable by construction.
"""),
        code('''# loaded by path exactly as the setup cells load build_cache: one implementation of the
# control, shared by the CLI checker and this notebook
import importlib.util as _ilu

_srspec = _ilu.spec_from_file_location("sr_spotcheck", ROOT / "scripts" / "sr_spotcheck.py")
SR = _ilu.module_from_spec(_srspec)
_srspec.loader.exec_module(SR)

_first, _last = SR.day_spans(bars)
_atr = MS.atr(bars, 14).to_numpy()
_full_days = int(sum(1 for a, b in zip(_first, _last) if b - a >= SR.BARS_PER_DAY))
print(f"placebo control on {len(bars):,} bars / {_full_days} full trading days, seed {SR.SEED}")
print(f"pivot levels: >= {SR.MIN_PIVOTS} confirmed pivots per 0.5 ATR band over "
      f"{SR.LOOKBACK_DAYS} days, scored {SR.HORIZON} bars out")
print(f"named levels: prior-day high/low + $50/$100 grid, scored "
      f"{', '.join(str(h) + ' bars' for h in SR.NAMED_HORIZONS)} out")
print(f"dropped where the forward window crosses the last "
      f"{config.FLAT_BUFFER_BARS * 5} min (config.FLAT_BUFFER_BARS)")'''),
        md("""### D.1 Pivot-cluster levels (§B) vs a cross-day transplant

The `real levels` row is the number that once justified a support/resistance feature. Read it
against the row below it."""),
        code('''_piv_recs, PIVOT_TAB = SR.placebo_control(
    bars, MS.swings(bars, k=SR.PIVOT_LAG), _atr, _first, _last,
    SR.MIN_PIVOTS, SR.LOOKBACK_DAYS, SR.SEED)'''),
        md("""The transplanted levels score *the same or better*, and so does a control that has no
level in it at all (`any bar at the day's running high`). The reversal was never the level's. It
is the mean reversion of a local extremum, which every bar at a running high has for free.

### D.2 Named levels (§C and the report's H4/H11) vs a within-day placebo

Prior-day extremes and the round grid are the two families whose distance from the open is
large enough to be a decision rather than a formality, so they get the sharper control."""),
        code('''_named_sc, NAMED_TAB = SR.named_control(bars, SR.named_levels(bars, _first, _last, _atr, SR.SEED))
_gen_tab, EXTREME_TAB = SR.extreme_baseline(bars, _named_sc)
SR.summarise_named(_named_sc)'''),
        code('''# the control is only a control if it covers the same days and the same families as the claim.
# Structural checks only - the numbers above are findings, and a finding must never be asserted
# into permanence: if a real level effect ever appeared, these checks still pass and the table
# above is what changes.
assert len(NAMED_TAB) == _named_sc["family"].nunique(), "a level family was built but not scored"
assert (NAMED_TAB["pairs"] >= 50).all(), "a family has too few paired days to control for"
assert NAMED_TAB["paired_t"].notna().all(), "a family has no placebo comparison"
_touched = (NAMED_TAB["touched_real"] > 0).all() and (NAMED_TAB["touched_placebo"] > 0).all()
assert _touched, "a placebo level was never touched, so it tested nothing"
assert len(EXTREME_TAB) == len(NAMED_TAB), "the level-free baseline is missing a family"
assert len(PIVOT_TAB) == 3 and PIVOT_TAB["n"].notna().all(), "pivot control lost a row"
_paired_1to1 = ((_named_sc["variant"] == "real").sum()
                == (_named_sc["variant"] == "placebo").sum())
assert _paired_1to1, "real and placebo events must be 1:1 or the pairing means nothing"
print(f"PLACEBO PANEL OK: {len(NAMED_TAB)} named families + pivot stream, "
      f"{int(NAMED_TAB['pairs'].sum())} real-vs-placebo day pairs, "
      f"{int(PIVOT_TAB['n'].iloc[0])} pivot levels transplanted")'''),
        code('''# the same result as a picture: does any family clear its own placebo, let alone break-even cost?
_cost_bps = config.COST_ROUNDTURN / float(bars["close"].mean()) * 1e4
_y = np.arange(len(NAMED_TAB))
fig, ax = plt.subplots(figsize=(9, 4))
ax.axvspan(-_cost_bps, _cost_bps, color="#f59e0b", alpha=0.18, zorder=0,
           label=f"break-even round turn ({_cost_bps:.1f} bps)")
ax.barh(_y + 0.19, NAMED_TAB["follow3_real"], height=0.36, color="#b3261e",
        label="real level")
ax.barh(_y - 0.19, NAMED_TAB["follow3_placebo"], height=0.36, color="#9ca3af",
        label="same construction at a price nobody watches")
ax.axvline(0, color="#111827", lw=0.8)
ax.set_yticks(_y)
ax.set_yticklabels([f"{f}  (t={t:+.2f})" for f, t in zip(NAMED_TAB["family"], NAMED_TAB["paired_t"])],
                   fontsize=9)
ax.invert_yaxis()
ax.set_xlabel("side-signed 15m return after the first touch (bps); negative = the level held")
ax.set_title("Named levels vs their within-day placebo - no family separates, "
             f"max |t| = {NAMED_TAB['paired_t'].abs().max():.2f}")
ax.legend(fontsize=8, loc="upper right")
plt.tight_layout(); plt.show()'''),
        md("""### D.3 Verdict, and what it forbids

Both controls come back null. With six named families the largest |t| a *true* null already
produces is ~2.0, and no family clears it against its placebo or against the level-free
new-extreme event. The pooled follow-through sits inside the round-turn cost band in the chart.

So, as a rule for this repo: **no level-based number may be quoted without its placebo row.**
That binds the report's §3 `levels` and `prior_day_range` tables and hypotheses **H4**
(round-number rejection) and **H11** (prior-day-high breakout) in §4 and §23. What survives here
is plain breakout momentum - it is real on the days that print a new extreme, and it needs no
support/resistance machinery to trade, so it must not be credited to the level that happens to
sit where the breakout occurred.

Reproduce this section standalone: `.venv/Scripts/python.exe scripts/sr_spotcheck.py --level-set
both`.
"""),
        md("""### D.4 Zone S/R (fresh / unbroken / newest)

The user's own definition (spec `2026-12-01-zone-support-resistance-design.md`): a zone where
price parked or turned, tradable only while fresh and never-broken, newest governing after a
break. The test pairs touch #1 against touch #2+ **of the same box** - identical price, identical
box, only freshness differs. If the fresh mean is not clearly more negative (paired t < -2.5)
than mitigated and broken, this family joins the others as a documented null - a correctly drawn
zone is not a zone price respects. `swing_zones` builds the boxes; `SR.zone_control` owns the
scoring, so the notebook and the CLI checker cannot drift.
"""),
        code('''# zone S/R table rendered from sr_spotcheck.zone_control's returned DataFrames (not stdout),
# so the verdict is derivable and the numbers stay the single-source-of-truth from the CLI.
zones = MS.swing_zones(bars, k=SR.PIVOT_LAG)
_z_ev, _z_gm, _z_pr = SR.zone_control(bars, zones, quiet=True)
_cost = config.COST_ROUNDTURN / float(bars["close"].mean()) * 1e4
_zt = _z_ev.dropna(subset=["follow3"])
ZONE_GM, ZONE_PR = _z_gm, _z_pr
ZONE_FRESH_MEAN = _zt[_zt["group"] == "fresh"].groupby("kind")["follow3"].mean()
print(f"zones built: {len(zones)} ({int((zones['kind']=='base').sum())} base, "
      f"{int((zones['kind']=='pivot').sum())} pivot)")
display(ZONE_GM)
display(ZONE_PR)
print(f"cost={_cost:.1f} bps; fresh means (negative=held):")
print(ZONE_FRESH_MEAN.round(1).to_string())
print("")
print("-> an edge needs fresh < -cost AND paired (fresh - mitigated) t < -2.5 AND fresh < broken.")
print("   Read the contrast t sign: a POSITIVE t means mitigated rejected harder than fresh,")
print("   the opposite of the thesis. Reproduce: scripts/sr_spotcheck.py --level-set zones")'''),
    ]
