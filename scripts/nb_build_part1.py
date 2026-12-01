"""Part I - Structure (§1-5): executive summary, data audit, market mechanics,
hypothesis catalog, evaluation design.

Cells return strings that run in the assembled kernel, where setup_cells() has already
loaded bars/feat/gated/labels/regimes/stat and imported the package under short names.
Every markdown claim in §2-§3 is backed by a table or plot produced in the cell beside it.
"""
from nb_lib import md, code


def part1():
    return [
        md("""## §1 Executive summary

*This verdict is written last, in §23, after every gate has run.* It is deliberately left
here as a placeholder rather than a hypothesis dressed as a conclusion: the numbers below
in the report decide it, not the other way round.

What this report is testing, in one line: **does a cost-aware, strictly intraday edge exist
in XAUUSD M5 that survives a stationarity gate, purged walk-forward validation, a trend-beta
control, and a deflated-Sharpe penalty for the number of things we tried?**

Three findings established before a single signal is scored, from §0 of the design:

- the 5-minute return series is near a random walk (lag-1 autocorrelation ≈ +0.004, sign-flip
  rate ≈ 0.50), so any edge must be **conditional** on regime or state, not unconditional;
- the round-turn cost (0.40 USD ≈ 1.0 bps at the ~4060 sample median) is ≈ **0.11×** the σ of a single
  5-minute log return (≈ 9.0 bps) - about a tenth of one bar's standard deviation, and ≈ 0.06× the σ of
  a trade held the primary 15m (3-bar) horizon; small against bar-to-bar noise but material against the
  thin expected return a real intraday signal earns, so the cost model still bites;
- gold rose ≈ +113% peak-to-trough (2618 → 5588, peaking Jan-2026) but only ≈ +48% net across the
  sample (a ≈ −30% retrace off that high), so every long-leaning result is reported against a
  trend-beta decomposition (§22) that asks how much of it is just "being long gold".
"""),

        md("""## §2 Data audit

Coverage, integrity, session shape and the one structural limitation that shapes the whole
feature set: **volume is identically zero**, so no order-flow or liquidity feature exists and
`microstructure` here means bar anatomy, not tape.
"""),
        code('''# coverage + integrity, one table
span = bars.index
gaps = pd.Series(span).diff().dropna()
rep = {
    "rows": len(bars),
    "first": str(span.min()), "last": str(span.max()),
    "trading_days": int(bars["trading_day"].nunique()),
    "bars_per_day_min": int(bars.groupby("trading_day").size().min()),
    "bars_per_day_med": float(bars.groupby("trading_day").size().median()),
    "bars_per_day_max": int(bars.groupby("trading_day").size().max()),
    "n_5min_gaps": int((gaps == pd.Timedelta("5min")).sum()),
    "n_gaps_gt_1h": int((gaps > pd.Timedelta("1h")).sum()),
    "volume_all_zero": bool((bars["volume"] == 0).all()),
    "price_min": float(bars["close"].min()), "price_max": float(bars["close"].max()),
    "sample_drift_pct": round(float(bars["close"].iloc[-1] / bars["close"].iloc[0] - 1) * 100, 1),
}
pd.DataFrame([rep]).T.rename(columns={0: "value"})'''),
        code('''# OHLC integrity: no NaN, high>=max(o,c), low<=min(o,c), no high<low
ohlc = bars[["open", "high", "low", "close"]]
audit = pd.DataFrame({
    "nan": ohlc.isna().sum(),
    "check": ["", "", "", ""],
})
viol_hi = int((bars["high"] < bars[["open", "close"]].max(axis=1)).sum())
viol_lo = int((bars["low"] > bars[["open", "close"]].min(axis=1)).sum())
viol_hl = int((bars["high"] < bars["low"]).sum())
print(f"bars with high < max(open,close): {viol_hi}")
print(f"bars with low  > min(open,close): {viol_lo}")
print(f"bars with high < low            : {viol_hl}")
print("integrity:", "CLEAN" if (viol_hi + viol_lo + viol_hl + int(ohlc.isna().sum().sum())) == 0 else "VIOLATED")'''),
        code('''# inter-bar gap histogram (session boundaries and holidays, not missing 5-min ticks)
gap_bins = pd.cut(gaps / pd.Timedelta(minutes=5),
                  bins=[0, 1, 12, 24, 48, 100000],
                  labels=["5min", "10-60min", "1-2h", "2-4h", ">4h"])
print("gap size distribution (bars):")
print(gap_bins.value_counts().sort_index().to_frame("n_gaps"))
print("\\nlongest 6 gaps (hours):",
      [round(x.total_seconds() / 3600, 1) for x in gaps.nlargest(6)])'''),
        code('''# session occupancy: rows = session bucket, cols = weekday (0=Mon). DST-correct labels.
occ = pd.crosstab(bars["session"], bars["dow"])
occ = occ.reindex(config.SESSION_ORDER).fillna(0).astype(int)
occ.index.name = "session x dow"
print("bar count per session x weekday:")
occ'''),
        code('''fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
ax[0].plot(bars.index, bars["close"], lw=0.4, color="#333")
ax[0].set_title("XAUUSD close (HKT), full sample")
r = np.log(bars["close"]).diff()
rv = r.rolling(276 * 20).mean().mul(1e4)   # realised vol proxy, bps/bar
ax[1].plot(bars.index, rv, lw=0.6, color="#b3261e")
ax[1].set_title("rolling 20-day mean |log return| (bps) - volatility regime drift")
for a in ax:
    a.set_xlim(bars.index.min(), bars.index.max())
plt.tight_layout(); plt.show()'''),
        code('''# intraday seasonality of absolute return by HKT hour (does time-of-day carry risk?)
r1 = np.log(bars["close"]).diff().abs()
seas = r1.groupby(bars["hour"]).agg(["mean", "count"])
seas["mean_bps"] = seas["mean"] * 1e4
fig, ax = plt.subplots(figsize=(10, 3.5))
ax.bar(seas.index, seas["mean_bps"], color="#1d4ed8", alpha=0.8)
ax.set_xticks(range(0, 24))
ax.set_xlabel("HKT hour"); ax.set_ylabel("mean |log ret| (bps)")
ax.set_title("intraday seasonality of realised movement (flat = no time-of-day effect)")
plt.tight_layout(); plt.show()
print("peak hour:", int(seas['mean_bps'].idxmax()), "bps:", round(seas['mean_bps'].max(), 2),
      "| trough hour:", int(seas['mean_bps'].idxmin()),
      "bps:", round(seas['mean_bps'].min(), 2))'''),

        md("""### §2.1 The daily high/low see-saw (H12)

Time-of-day does more than scale volatility - it decides *which session prints the day's
extreme*. Bucketing each day's high-hour and low-hour into Asia (06-15 HKT), London (16-20)
and NY (21-05), the two extremes are strongly associated and land in *opposite* sessions far
more often than the diagonal: one of Asia or NY makes the high, the other makes the low, with
London rarely holding either. That see-saw is hypothesis **H12**; the directional test (does
knowing the high already printed in Asia predict the low later, net of cost) lives in §13-§17 -
this cell is the descriptive evidence that motivated it.
"""),
        code('''# Asia<->NY extreme see-saw: which session prints the day high, which prints its low
_sizes = bars.groupby("trading_day").size()
_bd = bars[bars["trading_day"].isin(_sizes[_sizes >= 200].index)]
g = _bd.groupby("trading_day")
hi_ts = g["high"].idxmax(); lo_ts = g["low"].idxmin()
hh = pd.DataFrame({"h": hi_ts.dt.hour, "l": lo_ts.dt.hour})
def _sess(h):
    if 6 <= h <= 15: return "Asia"
    if 16 <= h <= 20: return "London"
    return "NY"
hh["hs"] = hh["h"].map(_sess); hh["ls"] = hh["l"].map(_sess)
order = ["Asia", "London", "NY"]
p_high = hh["hs"].value_counts(normalize=True).reindex(order).fillna(0) * 100
p_low = hh["ls"].value_counts(normalize=True).reindex(order).fillna(0) * 100
ct = pd.crosstab(hh["hs"], hh["ls"]).reindex(index=order, columns=order).fillna(0)
n = int(ct.values.sum())
_r = ct.sum(axis=1).values[:, None]; _c = ct.sum(axis=0).values[None, :]
_exp = _r * _c / n
chi2 = float(((ct.values - _exp) ** 2 / _exp).sum())
cramv = float(np.sqrt(chi2 / (n * (min(ct.shape) - 1))))
p_low_first = float((lo_ts < hi_ts).mean())

fig, ax = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw={"width_ratios": [1, 1.4]})
x = np.arange(3); w = 0.38
ax[0].bar(x - w/2, p_high, w, color="#b3261e", label="day HIGH here")
ax[0].bar(x + w/2, p_low, w, color="#0f766e", label="day LOW here")
ax[0].set_xticks(x); ax[0].set_xticklabels(order); ax[0].set_ylabel("% of days")
ax[0].set_title("which session prints the daily extreme"); ax[0].legend(fontsize=8)
ax[1].imshow(ct.values, cmap="Reds", aspect="auto")
ax[1].set_xticks(x); ax[1].set_xticklabels(order); ax[1].set_yticks(x); ax[1].set_yticklabels(order)
ax[1].set_xlabel("LOW session"); ax[1].set_ylabel("HIGH session")
ax[1].set_title("high-session x low-session counts (mass off-diagonal = see-saw)")
for i in range(3):
    for j in range(3):
        ax[1].text(j, i, f"{int(ct.values[i, j])}", ha="center", va="center",
                   color="white" if ct.values[i, j] > ct.values.max() * 0.5 else "#333")
plt.tight_layout(); plt.show()
print(f"modal high hour {int(hh['h'].mode().iloc[0])}:00 HKT, modal low hour {int(hh['l'].mode().iloc[0])}:00 HKT")
print(f"P(low prints before high) = {p_low_first:.3f}")
print(f"see-saw: high in NY -> low in Asia {ct.loc['NY','Asia']/ct.loc['NY'].sum():.0%}; "
      f"high in Asia -> low in NY {ct.loc['Asia','NY']/ct.loc['Asia'].sum():.0%}")
print(f"Cramer's V (high-session vs low-session) = {cramv:.3f}  (0=independent, 1=perfect)")'''),
        md("""The see-saw is only a hypothesis once it is *directional and causal*. `session_seesaw` samples
one observation per trading day at that day's **first NY bar** - by then the day's high-so-far and
low-so-far are known, so conditioning on where they printed uses no future information. If the
not-yet-printed extreme really appears in the opposite session, a day whose high was made in Asia
should drift **down** through NY, and a day whose low was made in Asia should rally **up**. The
BASE row (all first-NY bars, unconditional) is the random-walk null at this hour; `excess_fwd12_bps`
and `fwd12_t` are the score.
"""),
        code('''print("H12 directional forward-return test - scored against the first-NY-bar base rate (the time-of-day null)")
MS.session_seesaw(bars)'''),

        md("""## §3 Market structure & price-action mechanics

Every "price action" claim traders make is a *falsifiable empirical statement*. `structure_summary`
computes them from the data rather than asserting them: break-and-retest success, round-number
reaction, NR-style compression → expansion, and gap-fill rates. If a mechanic does not show up
here, it does not get used as a feature rationale later.

**Read the swing rows carefully.** `Confirmed swing high` / `Confirmed swing low` show large
forward reversion (|t| ≈ 65) because a pivot *is by construction* the local extremum of its
confirmation window — that reversion is definitional, not a tradable edge, and it is excluded from
feature rationale. The genuinely informative rows are BOS / CHoCH / NR7 / round-number / gap, whose
forward returns are measured from the confirmation bar onward.
"""),
        md("""The extraction self-check and the annotated structure illustration live in the
companion [`02_market_structure_verification.ipynb`](02_market_structure_verification.ipynb),
which asserts the same primitives (pivots are true window extrema, BOS is a genuine cross, swings
are causal, round levels are exact multiples) before drawing the graph. This report stays on results.

**Its §D applies to the two level tables below.** `levels` and `prior_day_range` are the only rows
in §3 whose signal is claimed to come from a *price location*, and companion §D shows that claim
does not survive a matched placebo: transplanted levels score the same, a within-day jittered level
scores the same, and neither beats the level-free event of "the day printed a new extreme". Read
the level rows as breakout timing, not as support/resistance, and do not carry them into a feature
rationale without that control.
"""),
        code('''ss = MS.structure_summary(bars)'''),
        code('''print("EVENT STUDY - mean forward return (bps) and hit-rate after each structure event, "
      "at horizons of 3/6/12 bars (a bar is 5 min):")
ss["events"]'''),
        code('''print("COMPRESSION -> EXPANSION: P(next bar range > 1.5 ATR) and forward movement, "
      "narrow-range bar vs the base rate")
ss["compression"]'''),
        code('''# a middle ss[...] would be computed and discarded, so each table is its own cell's last expression
print("OPENING RANGE - the first 30 minutes of each trading day vs the full day")
ss["opening_range"]'''),
        code('''print("BREAK & RETEST mechanics - after a BOS-up, does price revisit the broken level, and does it hold?")
ss["break_retest"]'''),
        code('''print("PRIOR-DAY RANGE - when price reaches yesterday's high/low, does it BREAK THROUGH (continuation) "
      "or get REJECTED (reversal)? The BASE row is the day's first touch of yesterday's level (the "
      "random-walk null); excess_fwd12_bps = each event's fwd-12 over that null. follow_through_6 = "
      "share the reaction stuck 6 bars later (breakout: still beyond the level; rejection: still not "
      "broken through. PLACEBO-CONTROLLED: the BASE row is ~0 and companion notebook 02 §D shows "
      "the continuation belongs to the new-extreme event, not to yesterday's level sitting there.")
ss["prior_day_range"]'''),
        code('''print("DAILY GAPS by size bucket - the gap-fill claim, tested not asserted")
ss["gaps"]'''),
        code('''print("STATIC LEVELS - clustered historical pivots; reversal_rate = does price bounce "
      "off the band when it returns? PLACEBO-CONTROLLED: companion notebook 02 §D shows a "
      "transplanted day's levels score the same, so read this as local-extreme reversion.")
ss["levels"]'''),
        code('''# bar anatomy distribution - how much of each 5-min bar is body vs wick (indecision proxy)
an = MS.bar_anatomy(bars)
desc = an[["body_ratio", "upper_wick_ratio", "lower_wick_ratio", "clv"]].describe().round(3)
print("bar anatomy summary statistics (zero-range bars are NaN by construction):")
desc
print()
fig, ax = plt.subplots(figsize=(9, 3.5))
ax.hist(an["clv"].dropna(), bins=60, color="#0f766e", alpha=0.85)
ax.set_title("close-location-value distribution: 0.5 = bar midpoint, >0.5 = closed near high")
ax.set_xlabel("CLV"); plt.tight_layout(); plt.show()'''),

        md("""## §4 Hypothesis catalog

Twelve falsifiable hypotheses, fixed before testing. Each carries the feature(s) that encode it,
the direction expected, the horizon it should live at, the regime predicted to gate it, and the
**falsification criterion** — the single number that would make us reject it. A hypothesis with
no kill criterion is not a hypothesis.

| ID | Statement | Economic rationale | Feature(s) | Dir | Horizon | Regime gate | Falsified if |
|----|-----------|--------------------|------------|-----|---------|-------------|--------------|
| H1 | London-open continuation | Institutional flow at LDN fix persists [Andersen & Bollerslev 1997; Ito & Hashimoto 2006] | `ema_slope_20`, `tsm_1` | + | 15m | `trend_up`/`down` | cond. IC ≤ 0 in-gate |
| H2 | NY late-hour reversion | End-of-day de-risking reverses intraday move | `dev_from_day_open_atr`, `z_close_288` | − | 15m | `vol_mid` | net EV ≤ cost |
| H3 | NR compression → expansion breakout | Energy stored in a narrow range releases directionally | `nr_12`, `squeeze`, `breakout_dist_h` | + | 30m | `compressed` | expansion prob ≤ base |
| H4 | Round-number rejection | Resting interest at $50/$100 grid repels price [Giannakis 1998; Birz & Wu 2006] | `is_at_round_50`, `is_at_round_100` | − | 15m | any | reversal_rate ≤ base |
| H5 | Gap-fill | Open gaps mean-revert toward prior close | `gap_atr` | − | 60m | any | fill rate ≈ 0 |
| H6 | Deviation-from-VWAP reversion (trendless) | In an efficient range, stretched price reverts | `z_vwap_288` | − | 15m | `trendless` | cond. IC ≤ 0 in-gate |
| H7 | Trend-follow only in high vol | Breakouts carry only when expansion supports them | `adx_14_h1`, `efficiency_ratio_288` | + | 30m | `vol_high` | net Sharpe ≤ 0 gated |
| H8 | Post-LBMA-fix drift | Fix-printing induces a short directional drift [Neely & Wicker 2001] | `session_lbma_*` fwd ret | + | 15m | any | fwd t ≤ 2 |
| H9 | Day-of-week (Mon/Thu) | Weekly flow scheduling biases specific days | `dow` | ± | 15m | any | t ≤ 2 across days |
| H10 | ER regime-switch between H3/H6 | Efficiency ratio tells trend from range | `efficiency_ratio_288` | gate | 15m | n/a | gated ≤ ungated IC |
| H11 | Prior-day high breakout continuation | A close through yesterday's high anchors continuation [George & Hwang 2010; Gao et al. 2018] | `prior_day_range` (breakout/rejection flags) | + | 60m | any | follow_through_6 ≈ 0.5 / fwd t ≤ 2 |
| H12 | Asia↔NY extreme see-saw | Daily high/low split across opposite sessions; session order carries direction [Andersen et al. 2007; Ito & Hashimoto 2006] | `hour`, `session`, day-extreme flags | ± | 60m | any | Cramér's V ≈ 0 / no fwd edge |

§12 tests the *regime gates*; §13–§17 score the *features*; §23 returns a verdict per row.

Bracketed sources above are short-form; the full bibliography lives in
[`../docs/references.md`](../docs/references.md) (session / round-number / intraday-periodicity /
prior-day-breakout sections), cross-referenced rather than duplicated here.
"""),

        md("""## §5 Evaluation design

The rules that make a number trustworthy. These are constants in `config.py`, restated here so
a reader can see them without opening source.

- **Trading day:** 06:00 HKT on D → 05:55 HKT on D+1 (one NY-to-NY cycle); `groupby(trading_day)`
  yields exactly one bucket per session (§2 confirms the count).
- **Entry:** a signal at bar *t* enters at `open[t+1]`; nothing is entered or held inside the
  final `FLAT_BUFFER_BARS` of a day, so same-day-flat is enforced in the backtester, not by memory.
- **Label:** `label_h[t] = log(open[t+1+h] / open[t+1])`, NaN where it would straddle the close.
- **Cost:** `COST_ROUNDTURN` = 0.40 USD, charged on |Δposition| ÷ price so it stays in return units.
- **Validation:** purged walk-forward on *trading-day* boundaries, `N_FOLDS` expanding windows,
  purge = longest horizon, embargo = 24 bars. Splitting on days, not bars, prevents training on the
  afternoon of a day you also test on.
- **Drift confound:** every headline result is reported against a trend-beta decomposition; the
  sample rose ≈ +113% peak-to-trough but only ≈ +48% net (≈ −30% retrace off the Jan-2026 high), so
  "being long" is the null, not the finding.
"""),
        code('''# the one number that decides whether intraday holding is viable: cost in units of sigma
sigma5 = float(np.log(bars["close"]).diff().std())
cost_ret = config.COST_ROUNDTURN / float(bars["close"].median())
print(f"5-min log-return sigma      : {sigma5:.5f}  ({sigma5*1e4:.1f} bps)")
print(f"round-turn cost in ret units: {cost_ret:.5f}  ({cost_ret*1e4:.1f} bps)")
print(f"cost / sigma                : {cost_ret / sigma5:.2f}x")
print(f"-> a trade must beat a {cost_ret/sigma5:.2f}-sigma move just to break even; the primary "
      f"horizon is {config.PRIMARY_HORIZON} (h={config.HORIZONS[config.PRIMARY_HORIZON]} bars)")'''),
        code('''# show the fold boundaries that §17 respects, straight from the manifest
pd.DataFrame([{
    "fold": f["fold"], "n_train": f["n_train"], "n_test": f["n_test"],
    "train_end": str(f["train_days"][-1])[:10], "test_start": str(f["test_days"][0])[:10],
    "test_end": str(f["test_days"][-1])[:10],
} for f in FOLDS])'''),
    ]
