"""Asia-poke / London-sweep study notebook cells (XAUUSD M5).

Companion visual report for ../scripts/asia_poke_london_sweep_study.py. It presents the two
hypotheses the study checks, illustrates them on a representative trading day, and renders the
result tables as charts where the picture beats the numbers:

  H1  Did the Asia session poke the prior trading day's high/low? Conditioned on how close the
      Asia OPEN sat to that level (range position). Reported as intrabar touch vs the stricter
      close-through, and for the single Asia OPENING BAR.
  H2  Did the London session sweep BOTH Asia-session extremes the same day?

Every number comes from the study module loaded by path (as §D of the verification notebook loads
sr_spotcheck.py), so the notebook and the CLI checker cannot drift. Charts are matplotlib only
(no plotly, per the repo rule)."""
from nb_lib import md, code


def asia_poke_cells():
    return [
        md("""## §A Asia poke of prior-day H/L, and the London double-sweep

Two descriptive hypotheses about where the day attacks the *previous* day's extremes
(XAUUSD M5, London-clock sessions). This is a **frequency / conditioning** study, not a gated
signal: no placebo, walk-forward or Deflated-Sharpe battery, so nothing here is a validated edge.

- **H1** — the Asia session (00:00–08:00 London) pokes the prior day's high or low. Sharper form:
  *if the Asia open sits close to the prior-day high, that high gets poked* (and vice-versa for the
  low).
- **H2** — the London session (08:00–15:00 London) sweeps **both** the Asia-session high and low
  on the same day.

Two definitions are reported side by side throughout, because they answer different questions:
**reach** = the bar's high/low *wicks* beyond the level; **close** = the bar *closes* beyond it.
"""),
        code('''# load the study module by path - one implementation shared with the CLI checker, so the
# notebook can only disagree with scripts/asia_poke_london_sweep_study.py if that file changed.
import importlib.util as _ilu

_spec = _ilu.spec_from_file_location("asia_poke_study",
                                     ROOT / "scripts" / "asia_poke_london_sweep_study.py")
APOP = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(APOP)

bl = APOP.add_prev_day_levels(bars)          # attach prior-day high/low causally
t = APOP.build_day_table(bl)                 # one row per trading day
t["year"] = [pd.Timestamp(d).year for d in t.index]
p = APOP.poke_stats(t)                        # Asia poke of prior-day levels
s = APOP.sweep_stats(t)                       # London sweep of both Asia extremes
s["year"] = t["year"]
n = len(t)
print(f"trading days = {n}   bars = {len(bars):,}   {bars.index.min()} -> {bars.index.max()}")
print(f"median prev-day range = ${(t['prev_high'] - t['prev_low']).median():.1f}"
      f"   median per-bar ATR14 = ${t['atr_day'].median():.2f}")'''),

        md("""## §B H1 base rates — poke vs close-through (whole Asia session)

For each trading day, did any **Asia bar** reach or close beyond the prior day's high (low)? The
gap between the two bars is how often Asia wicks the level but fails to hold a close through it.
"""),
        code('''_up_reach = p["poke_up"].mean();      _dn_reach = p["poke_dn"].mean()
_up_close = p["anyclose_above"].mean(); _dn_close = p["anyclose_below"].mean()
_x = np.arange(2); _w = 0.36
fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(_x - _w/2, [_up_reach, _dn_reach], _w, color="#93c5fd", label="reach (wick) beyond level")
ax.bar(_x + _w/2, [_up_close, _dn_close], _w, color="#1d4ed8", label="close beyond level")
for i in range(2):
    ax.text(_x[i] - _w/2, _up_reach if i == 0 else _dn_reach, f"{(_up_reach if i==0 else _dn_reach):.0%}",
            ha="center", va="bottom", fontsize=9)
    ax.text(_x[i] + _w/2, _up_close if i == 0 else _dn_close, f"{(_up_close if i==0 else _dn_close):.0%}",
            ha="center", va="bottom", fontsize=9)
ax.set_xticks(_x); ax.set_xticklabels(["prior-day HIGH", "prior-day LOW"])
ax.set_ylim(0, 0.45); ax.set_ylabel(f"share of {n} trading days")
ax.set_title("H1: Asia pokes the prior day's level")
ax.legend(fontsize=9)
plt.tight_layout(); plt.show()
print(f"poke either side (reach): {(p['poke_up'] | p['poke_dn']).mean():.1%}"
      f"   close through either: {p['anyclose_either'].mean():.1%}")'''),

        md("""## §C H1 sharper form — the Asia **opening bar** is the cleanest test

The first bar of the trading day (bar_of_day == 0, ~00:00 London) is one independent event per day.
Its reach-vs-close gap is the classic **overnight gap-and-reject**: the open bar frequently *tags* a
prior-day level but snaps back without closing through it. Note the strong up-bias (prior-high poked
~3× more than the low) — this sample of gold drifts up.
"""),
        code('''aob = APOP.asia_open_bar_probs(bl)          # one row; independent events (1/day)
a = aob.iloc[0]
_lbls = ["wick > prevH", "close > prevH", "wick < prevL", "close < prevL"]
_vals = [a["p_high_reach_prev_high"], a["p_close_above_prev_high"],
         a["p_low_reach_prev_low"], a["p_close_below_prev_low"]]
_cols = ["#93c5fd", "#1d4ed8", "#6ee7b7", "#047857"]
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(_lbls, _vals, color=_cols)
for i, v in enumerate(_vals):
    ax.text(i, v, f"{v:.1%}", ha="center", va="bottom", fontsize=10)
ax.set_ylim(0, max(_vals) * 1.3); ax.set_ylabel("share of days (Asia opening bar)")
ax.set_title("H1: Asia OPENING bar beyond prior-day level — reach vs close")
plt.tight_layout(); plt.show()
print(f"days = {int(a.name) if hasattr(a,'name') else n}")
print(a.round(4).to_string())'''),

        md("""## §D H1 conditioning — *how far the open sits from the level* drives the poke

The literal statement of the hypothesis: **if the Asia open is close to the prior-day high, that
high gets poked** (and vice-versa for the low). The conditioning variable is the **relative
position of the opening bar** — its distance from each prior-day level. It is shown two ways and
for **both** levels:

- **§D.1** position as a % of the prior day's range (0% = on the prior high, 100% = on the prior low)
- **§D.2** absolute distance from the level as a % of the prior day's range, for the **high** *and* **low**
- **§D.3** the **reverse** conditioning — given a poke *did* happen, how far the open was from the level

§D.1–§D.2 come out as a **near/far cliff**, not a gentle gradient; §D.3 shows why a near-open is
high-*precision* but low-*recall* (most pokes still originate from mid-range opens that travel to it).
"""),
        code('''# ---- D.1 Asia open position as % of the prior-day range -> whole-session poke of the HIGH ----
_rng = t["prev_high"] - t["prev_low"]
_pos = (t["prev_high"] - t["asia_open"]) / _rng * 100.0      # % below prior high (0 = on it)
_band = pd.cut(_pos, [-np.inf, 0, 40, 60, 100, np.inf],
               labels=["<0 (open>H)", "0-40%", "40-60%", "60-100%", ">100 (open<L)"])
_cond = pd.DataFrame({"band": _band, "poke": p["poke_up"].astype(float),
                      "hold": p["close_above"].astype(float)}).groupby("band", observed=True).agg(
    n=("poke", "size"), poke_up_rate=("poke", "mean"), close_hold_rate=("hold", "mean"))
ORDER = ["<0 (open>H)", "0-40%", "40-60%", "60-100%", ">100 (open<L)"]
_cond = _cond.reindex(ORDER).dropna(subset=["n"])
_x = np.arange(len(_cond))
fig, ax = plt.subplots(figsize=(9, 4.4))
b = ax.bar(_x, _cond["poke_up_rate"].fillna(0), color=["#1e3a8a", "#2563eb", "#93c5fd", "#dbeafe", "#bfdbfe"])
ax.bar_label(b, labels=[f"{v:.0%}" for v in _cond["poke_up_rate"].fillna(0)], fontsize=9, padding=2)
ax.axhline(p["poke_up"].mean(), ls="--", color="#6b7280", lw=1,
           label=f"unconditional poke rate {p['poke_up'].mean():.0%}")
for xi, ni in zip(_x, _cond["n"]):
    ax.text(xi, 0.02, f"n={int(ni)}", ha="center", fontsize=8, color="#374151")
ax.set_xticks(_x); ax.set_xticklabels(_cond.index, fontsize=9)
ax.set_ylim(0, 1.12); ax.set_ylabel("P(Asia pokes prior-day HIGH)")
ax.set_title("D.1: Asia open position in prior-day range -> poke rate (the cliff)")
ax.legend(fontsize=8, loc="upper right")
plt.tight_layout(); plt.show()
print(_cond.assign(n=_cond["n"].astype(int)).round(3).to_string())'''),
        code('''# ---- D.2 distance of the open from EACH level as % of prior range -> poke of that level ----
# |open - level| / (prev_high - prev_low) * 100 (0 = open exactly on the level). Both sides.
_rng2 = t["prev_high"] - t["prev_low"]
_dph = (t["asia_open"] - t["prev_high"]).abs() / _rng2 * 100.0
_dpl = (t["asia_open"] - t["prev_low"]).abs() / _rng2 * 100.0
_DB = [-np.inf, 5, 10, 20, 40, np.inf]
_DL = ["<=5%", "5-10%", "10-20%", "20-40%", ">40%"]
_th = p.assign(b=pd.cut(_dph, _DB, labels=_DL)).groupby("b", observed=True).agg(
    n=("poke_up", "size"), poke_rate=("poke_up", "mean")).reindex(_DL)
_tl = p.assign(b=pd.cut(_dpl, _DB, labels=_DL)).groupby("b", observed=True).agg(
    n=("poke_dn", "size"), poke_rate=("poke_dn", "mean")).reindex(_DL)
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
for ax, tab, ttl, uncond, col in [
        (axes[0], _th, "open distance from prev HIGH -> poke HIGH", p["poke_up"].mean(), "#2563eb"),
        (axes[1], _tl, "open distance from prev LOW -> poke LOW", p["poke_dn"].mean(), "#047857")]:
    bars = ax.bar(_DL, tab["poke_rate"].fillna(0), color=col)
    ax.bar_label(bars, labels=[f"{v:.0%}" for v in tab["poke_rate"].fillna(0)], fontsize=9, padding=2)
    for xi, nn in zip(range(len(_DL)), tab["n"]):
        ax.text(xi, 0.03, f"n={int(nn)}", ha="center", fontsize=7, color="#374151")
    ax.axhline(uncond, ls="--", color="#6b7280", lw=1, label=f"unconditional {uncond:.0%}")
    ax.set_ylim(0, 1.12); ax.set_xlabel("|open - level| as % of prior range"); ax.set_ylabel("P(poke that level)")
    ax.set_title(ttl, fontsize=10); ax.legend(fontsize=8, loc="upper right")
plt.tight_layout(); plt.show()
print(f"median |Asia open - prev_high| = {_dph.median():.0f}% of prior range; "
      f"median |Asia open - prev_low| = {_dpl.median():.0f}% of prior range")
print("distance from prev_high:"); print(_th.assign(n=_th["n"].astype(int)).round(3).to_string())
print("distance from prev_low:");  print(_tl.assign(n=_tl["n"].astype(int)).round(3).to_string())'''),
        md("""### §D.3 The reverse view — given a poke happened, how far was the open?

§D.2 reads *forward*: P(poke │ open is near) ≈ 90–100%. This reads *backward*: the distribution of
open distance **among days that actually poked** each level, as a % of the prior day's range. A poke
day opens far nearer its level than a random day (median ~18% vs ~47–58% of range), but it is **not**
usually a right-on-the-level event — only ~15% of poke days open within 5% of range of the level,
because near-open days are themselves rare. Overlaid histograms compare poked vs not-poked days; the
dashed line is the poked median.
"""),
        code('''# ---- D.3 reverse view: given a poke happened, how far was the open (% of prior range)? ----
_rng3 = t["prev_high"] - t["prev_low"]
_dph3 = (t["asia_open"] - t["prev_high"]).abs() / _rng3 * 100.0
_dpl3 = (t["asia_open"] - t["prev_low"]).abs() / _rng3 * 100.0
fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))
for ax, side, dist, poke, col in [
        (axes[0], "HIGH", _dph3, p["poke_up"], "#2563eb"),
        (axes[1], "LOW",  _dpl3, p["poke_dn"], "#047857")]:
    bins = np.arange(0, 80.5, 2.5)
    ax.hist(dist[~poke].dropna(), bins=bins, alpha=0.55, color="#9ca3af", label="no poke")
    ax.hist(dist[poke].dropna(),  bins=bins, alpha=0.70, color=col, label="poke")
    med = float(dist[poke].median())
    ax.axvline(med, ls="--", color="#b3261e", lw=1.4, label=f"poke median {med:.0f}%")
    ax.set_xlabel("|open - prev_" + side + "| as % of prior range"); ax.set_ylabel("days")
    ax.set_title("open distance when Asia poked prev_" + side, fontsize=10)
    ax.legend(fontsize=8)
plt.tight_layout(); plt.show()
for side, dist, poke in [("HIGH", _dph3, p["poke_up"]), ("LOW", _dpl3, p["poke_dn"])]:
    d = dist[poke].dropna(); q = d.quantile([.1, .25, .5, .75, .9])
    print(f"when Asia poked prev_{side} (n={len(d)}): p10={q[.1]:.0f} p25={q[.25]:.0f} "
          f"median={q[.5]:.0f} p75={q[.75]:.0f} p90={q[.9]:.0f} % of prior range; "
          f"within 5% {(d <= 5).mean():.0%}, within 10% {(d <= 10).mean():.0%}")'''),

        md("""## §E H2 — London sweeping **both** Asia extremes the same day

London's median range (~11 ATR) dwarfs Asia's (~7.5), so taking at least one Asia extreme is the
norm; the interesting case is a clean **double-sweep** (both high and low), roughly 1 day in 4.
Stable across years, so not a regime artefact of one stretch.
"""),
        code('''_out = np.array([s["sweep_both"].mean(), (s["sweep_hi"] & ~s["sweep_lo"]).mean(),
                 (~s["sweep_hi"] & s["sweep_lo"]).mean(), s["sweep_none"].mean()])
_names = ["BOTH swept", "high only", "low only", "neither (L inside A)"]
fig, ax = plt.subplots(figsize=(7.5, 4))
b = ax.bar(_names, _out, color=["#b3261e", "#f59e0b", "#f59e0b", "#9ca3af"])
ax.bar_label(b, fmt="%.0f%%", labels=[f"{v:.0%}" for v in _out], fontsize=10, padding=2)
ax.set_ylabel(f"share of {n} trading days"); ax.set_ylim(0, 0.5)
ax.set_title("H2: London vs the Asia-session range")
plt.tight_layout(); plt.show()
_by = s.groupby("year")["sweep_both"].agg(["size", "mean"])
print(_by.round(3).rename(columns={"size": "days", "mean": "sweep_both_rate"}).to_string())'''),

        md("""## §F Three randomly chosen days

**Three** days drawn at random (seeded, so reproducible) from the double-sweep pool, each showing
every element at once: the prior day's high/low (dashed), the Asia window (blue shading), the Asia
session range (dotted), and a London session (amber shading) that **swept both** Asia extremes. The
annotation confirms the definitions are being applied to the right bars; §C–§E are the statistics.
"""),
        code('''# ---- F: 3 randomly-picked double-sweep days (seeded for reproducibility) ----
_cands = [d for d in t.index if s.at[d, "sweep_both"] and t.at[d, "n_asia"] >= 40
          and t.at[d, "n_london"] >= 40]
_prng = np.random.default_rng(20261203)
_picks = [_cands[i] for i in _prng.choice(len(_cands), size=3, replace=False)]

def _plot_day(day):
    d = bl[bl["trading_day"] == day]
    ph_, pl_ = float(t.at[day, "prev_high"]), float(t.at[day, "prev_low"])
    ah_, al_ = float(t.at[day, "asia_high"]), float(t.at[day, "asia_low"])
    lmin = D._wallclock_minutes(d.index, "Europe/London")
    asia_mask = (d["session"].astype(str) == "asia").to_numpy()
    lon_mask = (lmin >= 480) & (lmin < 900)
    fig, ax = plt.subplots(figsize=(12, 9))  # 4:3 aspect ratio
    for ts, r in d.iterrows():
        up = r["close"] >= r["open"]
        col = "#16a34a" if up else "#dc2626"
        ax.plot([ts, ts], [r["low"], r["high"]], color=col, lw=0.5, zorder=2)
        ax.plot([ts, ts], [r["open"], r["close"]], color=col, lw=2.4, zorder=3)
    ax.axhline(ph_, color="#b3261e", ls="--", lw=1.3, label=f"prior-day high {ph_:.0f}")
    ax.axhline(pl_, color="#0f766e", ls="--", lw=1.3, label=f"prior-day low {pl_:.0f}")
    ax.axhline(ah_, color="#1e3a8a", ls=":", lw=1.1, label=f"Asia high {ah_:.0f}")
    ax.axhline(al_, color="#1e3a8a", ls=":", lw=1.1, alpha=0.6, label=f"Asia low {al_:.0f}")
    if asia_mask.any():
        ax.axvspan(d.index[asia_mask].min(), d.index[asia_mask].max(), color="#93c5fd", alpha=0.10, zorder=0)
    if lon_mask.any():
        ax.axvspan(d.index[lon_mask].min(), d.index[lon_mask].max(), color="#f59e0b", alpha=0.10, zorder=0)
    _lon = d.index[lon_mask]
    swept_h = [ts for ts in _lon if d.loc[ts, "high"] > ah_]
    swept_l = [ts for ts in _lon if d.loc[ts, "low"] < al_]
    if swept_h:
        ax.scatter([swept_h[0]], [ah_], marker="^", s=110, color="#16a34a", zorder=6, label="London sweeps Asia high")
    if swept_l:
        ax.scatter([swept_l[0]], [al_], marker="v", s=110, color="#dc2626", zorder=6, label="London sweeps Asia low")
    ax.set_title(f"Asia poke + London double-sweep on {pd.Timestamp(day).date()} (XAUUSD M5) - {len(d)} bars")
    ax.set_ylabel("price (USD)"); ax.legend(loc="best", ncol=3, fontsize=8)
    fig.autofmt_xdate(); plt.tight_layout(); plt.show()
    print(f"day {pd.Timestamp(day).date()}: prior H/L = {ph_:.1f}/{pl_:.1f}, Asia H/L = {ah_:.1f}/{al_:.1f}, "
          f"London swept both = {bool(s.at[day, 'sweep_both'])}")

print(f"{len(_cands)} double-sweep candidates; 3 random picks: "
      f"{[str(pd.Timestamp(dd).date()) for dd in _picks]}")
for _day in _picks:
    _plot_day(_day)'''),

        md("""## §G Verdict

**Both hypotheses are directionally true as frequencies, but neither is a validated edge.**

- **H1 (poke) — confirmed, and the driver is proximity.** The Asia opening bar reaches a prior-day
  level ~13% of days but *closes* through it only ~6% — the gap-and-reject. Conditioned on the open
  sitting in the top 40% of the prior range the intrabar poke is 40–100%; once the open is below 40%
  into the range the poke collapses to <4%. Measured as distance from the level in % of the prior
  range (§D.2) the same cliff holds for **both** levels: an open within 5% of range of a level pokes it
  ~90–100% of the time, while the median open sits ~47% of range below the prior high and ~58% above
  the prior low — so the near-miss setup is real but uncommon. The dominant, high-hit configuration is
  the **opening gap beyond the level** (~17% of days, ~79% held through the session), not the intrabar
  re-test.
- **H1 has no fade edge.** Up-pokes mostly *hold* (Asia closes back inside the prior high only ~24%
  of the time), matching the earlier [Asia breakout-fade null result](asia-breakout-fade-results.md):
  the break continues, it does not reverse.
- **H2 (double-sweep) — ~23% of days**, stable 2025 vs 2026, and *slightly less* likely when Asia had
  already poked the prior levels (20% vs 27%), so there is no evidence an Asia fake-out "loads the
  spring" for London.

The after-cost toy EVs from the CLI run (`poke_fade` ≈ −$5.8/oz, `sweep_fade` ≈ −$1.7/oz) are
negative, consistent with the repo's standing finding that these session levels carry no exploitable
edge net of the MGC $3.80 round-turn. **Descriptive only** — nothing here clears the purged
walk-forward / DSR / matched-control battery, and per-bar rates are autocorrelated within a day (use
the per-day figures above for independent events).

Reproduce: `.venv/Scripts/python.exe scripts/asia_poke_london_sweep_study.py`
"""),

        md("""## §H Follow-up — does the poke pay to **trade**? (join vs fade, fixed 3×ATR(300) bracket)

§A–§G are *descriptive*. This section is the committed **gated** study
(`scripts/asia_break_continuation_study.py`): Asia closes beyond the prior day's level → **join**
the break, risk a frozen 1R = 3×ATR(300), target 2R/3R; two holding modes — **run** (carry across
the day) and **session** (flat at the Asia-session end) — scored against a geometry-mirrored **fade**
control (C1) and a **non-Asia placebo** (C2), with purged walk-forward sign-consistency, Deflated
Sharpe and a 2× cost stress. Same module loaded by path, so the notebook cannot drift from the CLI.
"""),
        code('''# ---- H: run the committed continuation study (no args -> identical to the CLI report) ----
_spec_h = _ilu.spec_from_file_location("asia_break_cont_study",
                                        ROOT / "scripts" / "asia_break_continuation_study.py")
ACST = _ilu.module_from_spec(_spec_h)
_spec_h.loader.exec_module(ACST)
_h = ACST.run()
print("variant grid (primary = asia/join/k2/run):"); print(_h["grid"].to_string(index=False))
print("matched controls (primary geometry A/2R):"); print(_h["controls"].to_string(index=False))
print("per-side (transparency only):"); print(_h["per_side"].to_string(index=False))'''),
        code('''# ---- H: after-cost EV by variant (join-vs-fade is the headline asymmetry) ----
_rows = pd.concat([_h["grid"], _h["controls"].iloc[1:]], ignore_index=True)   # drop duplicated primary
_short = [_rows.at[i, "tag"].replace("asia/join/", "join ").replace("asia/fade/", "FADE ")
          .replace("nonasia/join/", "nonAsia ").replace("/k", " ").replace("/run", " run")
          .replace("/session", " sess") for i in range(len(_rows))]
_vals = _rows["ev_net_bps"].fillna(0).to_numpy()
fig, ax = plt.subplots(figsize=(10, 4.6))
bb = ax.bar(_short, _vals, color=["#16a34a" if v > 0 else "#dc2626" for v in _vals])
ax.bar_label(bb, labels=[f"{v:+.1f}" for v in _vals], fontsize=9, padding=2)
ax.axhline(0, color="#374151", lw=1)
ax.set_ylabel("after-cost EV (bps / trade)")
ax.set_title("§H: join vs fade, run vs session, Asia vs non-Asia (all net of MGC cost)")
plt.xticks(rotation=20, ha="right", fontsize=8)
plt.tight_layout(); plt.show()'''),
        code('''# ---- H: the pre-registered 5-clause verdict ----
_v = _h["verdict"]
print(f"supported = {_v['supported']}")
print(f"  fold EV sign-consistency {_v['fold_sign_consistency']} over {_v['n_folds']} folds "
      f"(need >= {ACST.config.STABILITY_MIN_SIGN_CONSISTENCY})")
print(f"  deflated Sharpe {_v['dsr']}")
print(f"  cost-stressed ({ACST.config.COST_STRESS_MULT}x) primary EV = {_v['ev_stressed_bps']} bps")
print(f"  trials counted = {_v['n_trials']}")
'''),

        md("""### §H interpretation — the repo's first *supported* session result, with three discounts

The join book clears every pre-registered clause (positive after-cost EV, beats both the fade and
non-Asia controls, ≥60% fold sign-consistency, DSR > 0.5, survives 2× cost). So, matching §G, **the
Asia break pays to *continue*, not to fade** — the fade control runs clearly negative while the
join runs positive. Read the magnitude honestly:

1. **Most of the edge is overnight carry, not the Asia session.** The gated *run* variant (~+7 bps)
   is the only mode that holds across the day boundary; the strictly intraday *session-flat* mode is
   roughly **half** as large. If you must be flat by session end, the edge thins a lot.
2. **It is a generic break-continuation effect, not clearly Asia-specific.** The non-Asia placebo is
   also positive; Asia *wins* the comparison but is not special in isolation.
3. **The edge is thin (~0.2R / single-digit bps per trade)** and DSR, while above the bar, is not
   overwhelming. That both the long and short sides pay is the one reassuring point against a pure
   trend-beta explanation.

**This is a research finding, not a live strategy.** Reproduce: `.venv/Scripts/python.exe scripts/asia_break_continuation_study.py`
"""),
    ]
