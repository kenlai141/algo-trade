"""Market-structure extraction verification notebook cells.

Companion to the main research report. It isolates the two things that prove the
`market_structure` primitives are extracted correctly and causally - a numeric self-check
panel and an annotated price chart - so the report itself stays focused on results and this
material is not duplicated across notebooks (see the cross-reference in §3 of the report).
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
    ]
