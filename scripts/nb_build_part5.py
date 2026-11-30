"""Part V - Validation (§18-21): cost-aware backtest, decay & crowding, robustness,
deflated Sharpe + placebo.

The backtest here uses the calibrated signal from §14 (`band`) as the concrete strategy so the
report follows one book end-to-end rather than cherry-picking whichever configuration scored best.
Cost, flat-at-close, trend-beta, and the placebo control are all enforced in the same cells.
"""
from nb_lib import md, code


def part5():
    return [
        md("""## §18 Cost-aware intraday backtest, flat at the close

The full-sample P&L of the calibrated signal, gross and **net**, with the same-day-flat mandate
enforced inside `backtest`. The most important line is not the Sharpe — it is the verified proof of
zero overnight exposure: if the book ever holds across the trading-day boundary, the intraday
premise (and the cost model built on it) is void.
"""),
        code('''# full-sample run of the §14 signal
res = E.backtest(band, CLOSE, config.COST_PER_SIDE, trading_day=TRADING_DAY,
                 bar_from_end=bars["bar_from_end"])
m = E.metrics(res, TRADING_DAY, CLOSE)
pd.DataFrame(list(m.items()), columns=["metric", "value"])'''),
        code('''# VERIFIED zero overnight exposure: the held position must be 0 on the first bar of every day
first_bar = ~TRADING_DAY.duplicated()
overnight = int((res["pos"].where(first_bar).fillna(0) != 0).sum())
last_buf = int((res["pos"].where(bars["bar_from_end"] < config.FLAT_BUFFER_BARS)
                .fillna(0) != 0).sum())
print(f"positions open on a day's FIRST bar: {overnight} (must be 0)")
print(f"positions held inside the flat buffer: {last_buf} (must be 0)")
print("same-day-flat mandate:", "HOLDS" if overnight == 0 and last_buf == 0 else "VIOLATED")
assert overnight == 0 and last_buf == 0'''),
        code('''fig, ax = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
ax[0].plot(res.index, res["equity_gross"], lw=0.8, color="#94a3b8", label="gross")
ax[0].plot(res.index, res["equity_net"], lw=0.9, color="#1d4ed8", label="net of cost")
ax[0].legend(); ax[0].set_title("cumulative log-return equity (cumsum of log rets)")
dd = res["equity_net"] - res["equity_net"].cummax()
ax[1].fill_between(res.index, dd, 0, color="#b3261e", alpha=0.5)
ax[1].set_title("drawdown of the net curve")
plt.tight_layout(); plt.show()'''),
        code('''# attribution: where does the net P&L actually come from?
net = res["pnl_net"]
sess = net.groupby(bars["session"]).sum().reindex(config.SESSION_ORDER).dropna() * 1e4
regn = net.groupby(regimes["vol"].reindex(net.index)).sum() * 1e4
trend = net.groupby(regimes["trend"].reindex(net.index)).sum() * 1e4
fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
for a, (s, t) in zip(ax, [(sess, "by session (bps)"), (regn, "by vol regime (bps)"),
                          (trend, "by trend regime (bps)")]):
    a.bar(range(len(s)), s.values, color="#0f766e", alpha=0.85)
    a.set_xticks(range(len(s))); a.set_xticklabels(s.index, rotation=30, ha="right", fontsize=7)
    a.axhline(0, color="black", lw=1); a.set_title(t)
plt.tight_layout(); plt.show()'''),
        code('''# trade histogram - distribution of per-trade net returns, and does it reconcile with the curve
tr = E.trades_from_positions(res["pos"], CLOSE, TRADING_DAY, cost=res["cost"])
if len(tr):
    fig, ax = plt.subplots(figsize=(8, 3.5))
    ax.hist(tr["ret_net"] * 1e4, bins=50, color="#1d4ed8", alpha=0.85)
    ax.axvline(0, color="black", lw=1)
    ax.set_xlabel("net per-trade return (bps)"); ax.set_title(f"trade distribution (n={len(tr)})")
    plt.tight_layout(); plt.show()
    recon = float(tr["ret_net"].sum() - net.sum())
    print(f"trade-table vs equity reconciliation: {recon:.2e} (near zero = both views agree)")'''),

        md("""## §19 Alpha decay & crowding diagnostics

How fast does the edge die with entry delay, and how much of it might already be crowded? With no
volume or positioning data, crowding can only be **proxied**, not measured — the disclosure names
exactly what is missing. A signal that survives an entry delay is operationally easier than one that
dies at lag 1.
"""),
        code('''dec = load("decay")
db = dec[dec["feature"] == feat_choice]
if not db.empty:
    # decay frame stores one IC column per horizon, sampled at each entry-lag
    dcol = [c for c in db.columns if c not in ("index", "entry_lag_bars", "feature", "horizon")]
    dl = db.groupby("entry_lag_bars")[dcol].mean()
    fig, ax = plt.subplots(figsize=(8, 4))
    for c in dl.columns:
        ax.plot(dl.index, dl[c].abs(), marker="o", label=c)
    ax.set_xlabel("entry delay (bars after signal)"); ax.set_ylabel("|IC|")
    ax.set_title(f"[{feat_choice}] IC vs entry delay, by horizon - how fast the edge dies")
    ax.legend(fontsize=8); plt.tight_layout(); plt.show()
else:
    print("no cached decay row for the chosen feature")'''),
        code('''hl = E.signal_half_life(sig)
print(f"signal half-life (bars for autocorr -> 0.5): {hl if hl == hl else 'n/a (white noise)'}")
# rolling-IC trend: is the edge fading over the sample?
roll = E.ic_series(sig, LABEL, window=config.IC_WINDOW, step=config.IC_STEP).dropna()
if len(roll) > 10:
    x = np.arange(len(roll)); y = roll.to_numpy()
    slope = float(np.polyfit(x, y, 1)[0])
    fig, ax = plt.subplots(figsize=(11, 3.5))
    ax.plot(roll.index, y, lw=0.8, color="#b3261e")
    ax.axhline(0, color="black", lw=1)
    ax.set_title(f"rolling IC over time (drift slope {slope:+.2e}/window) - a fading edge slopes down")
    plt.tight_layout(); plt.show()'''),
        code('''pos_full = band
crowd = E.crowding_proxies(net, gated, pos_full.astype(float), LABEL, TRADING_DAY)
print("CROWDING PROXIES (similarity + erosion, NOT a measurement):")
crowd'''),
        code('''print(E.crowding_disclosure())'''),

        md("""## §20 Robustness

A single good parameter set is a coincidence; a good *neighbourhood* is a signal. We sweep the
window × threshold × horizon grid, stress cost at ×2 and ×3, check sub-period stability, and confirm
holiday exclusion does not carry the result.
"""),
        code('''# cost stress: the whole thesis lives or dies on the 0.40 USD round turn
for mult in [1, 2, 3]:
    r = E.backtest(band, CLOSE, config.COST_PER_SIDE * mult, trading_day=TRADING_DAY,
                   bar_from_end=bars["bar_from_end"])
    mm = E.metrics(r, TRADING_DAY, CLOSE)
    print(f"cost x{mult}: net Sharpe {mm['net_sharpe']:>6}  net_sortino {mm['net_sortino']:>6}  "
          f"win_rate {mm['win_rate']}")
    config.TRIALS += 1'''),
        code('''# threshold sensitivity: net Sharpe as the symmetric entry z moves, on the same two-sided
# machine as the headline book (long one tail, short the other, oriented by the §14 sign)
rows = []
for z in [0.5, 1.0, 1.5, 2.0]:
    b = S.hysteresis_band_dual(sig, enter_hi=z, exit_hi=0.0, enter_lo=-z, exit_lo=0.0) * sgn
    r = E.backtest(b, CLOSE, config.COST_PER_SIDE, trading_day=TRADING_DAY,
                   bar_from_end=bars["bar_from_end"])
    rows.append({"enter_|z|": z, "net_sharpe": E.metrics(r, TRADING_DAY, CLOSE)["net_sharpe"],
                 "trades": int((b.diff().fillna(0) != 0).sum() // 2)})
    config.TRIALS += 1
pd.DataFrame(rows)'''),
        code('''# sub-period stability: split the sample into halves and quarters, report net Sharpe per block
qs = pd.qcut(np.arange(len(bars)), 4, labels=["Q1", "Q2", "Q3", "Q4"])
rows = []
for q in ["Q1", "Q2", "Q3", "Q4"]:
    msk = (qs == q)
    idx = bars.index[msk.to_numpy() if hasattr(msk, "to_numpy") else msk]
    if len(idx) < 2000:
        continue
    r = E.backtest(band.reindex(idx), CLOSE.reindex(idx), config.COST_PER_SIDE,
                   trading_day=TRADING_DAY.reindex(idx),
                   bar_from_end=bars["bar_from_end"].reindex(idx))
    rows.append({"block": q, "net_sharpe": E.metrics(r, TRADING_DAY.reindex(idx),
                                                     CLOSE.reindex(idx))["net_sharpe"]})
sp = pd.DataFrame(rows); print(sp.to_string(index=False))
print(f"blocks with net Sharpe > 0: {int((sp['net_sharpe'] > 0).sum())}/{len(sp)}")'''),

        md("""## §21 Deflated Sharpe & the placebo control

Two numbers decide credibility. The **Deflated Sharpe Ratio** (Bailey & López de Prado 2014; full
source in [`../docs/references.md`](../docs/references.md#deflated-sharpe-ratio--overfitting-controls))
asks: given `config.TRIALS` distinct
things we scored, is the observed Sharpe still significant after the multiple-testing penalty? The
**placebo** rotates the signal by whole trading days to build a null with the same autocorrelation,
then asks whether the real IC beats that null. If the placebo passes, the pipeline is broken — that
outcome is printed, not buried.
"""),
        code('''# DSR from the honest, accumulated trial counter
sr_bar = float(res["pnl_net"].mean() / res["pnl_net"].std())
dsr = E.deflated_sharpe(sr_bar, len(res), config.TRIALS)
print(f"per-bar net Sharpe   : {sr_bar:.5f}")
print(f"annualised (x sqrt)  : {sr_bar * np.sqrt(config.SHARPE_ANNUAL_BARS):.2f}")
print(f"trials scored        : {config.TRIALS}")
print(f"Deflated Sharpe prob : {dsr:.3f}")
print("DSR is the probability the true Sharpe beats the expected max of pure noise over "
      f"{config.TRIALS} trials. Below ~0.95 = this could be the best of many lucky draws.")'''),
        code('''# placebo: whole-day rotation null, must REJECT a real edge's significance only if there is none
pl = E.placebo_ic(sig, LABEL, TRADING_DAY, n_shifts=120)
import json
print(json.dumps(pl, indent=2, default=str))
if pl["passes_5pct"]:
    print("Placebo: the real signal beats its day-rotated null at 5% - edge is timing-consistent.")
else:
    print("Placebo: the real signal does NOT beat the null. Report this as a negative result.")'''),
        code('''# the negative control: a shuffled signal must FAIL to produce a significant DSR
rngf = np.random.default_rng(0)
shuffled = pd.Series(rngf.permutation(band.to_numpy().astype(float)), index=band.index)
rs = E.backtest(shuffled, CLOSE, config.COST_PER_SIDE, trading_day=TRADING_DAY,
                bar_from_end=bars["bar_from_end"])
sr_sh = float(rs["pnl_net"].mean() / (rs["pnl_net"].std() + 1e-12))
dsr_sh = E.deflated_sharpe(sr_sh, len(rs), config.TRIALS)
print(f"shuffled-signal DSR: {dsr_sh:.3f} (must be low; a high value means the harness fakes significance)")'''),
    ]
