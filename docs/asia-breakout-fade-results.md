# Asia Prior-Day Breakout Fade → EMA100 — Negative Finding (2026-12-02)

**Status:** Accepted null result. The Asia-session fade of a prior-day high/low break does **not**
reverse to the EMA100 out-of-sample on XAUUSD M5 net of cost — on this sample the break **continues**.
Design: [asia-breakout-fade-ema100-design.md](superpowers/specs/2026-12-02-asia-breakout-fade-ema100-design.md) ·
Plan: [asia-breakout-fade-ema100.md](superpowers/plans/2026-12-02-asia-breakout-fade-ema100.md) ·
Runner: [`scripts/asia_breakout_fade_study.py`](../scripts/asia_breakout_fade_study.py)

The hypothesis and the exact trade definition (fade the first Asia bar to close strictly beyond
yesterday's high/low, enter `open[t+1]`, target the dynamic M5 EMA100, stop at the breakout bar's
extreme, same-day-flat) live in §1–§3 of the spec and are implemented verbatim in the runner —
not restated here.

## Setup

| Item            | Value                                                                                                                                          |
|-----------------|------------------------------------------------------------------------------------------------------------------------------------------------|
| Data            | `data_cache/bars.parquet` — 132,671 bars, 491 trading days, XAUUSD M5 (naive HKT)                                                              |
| Anchor          | `ema100 = close.ewm(span=100, adjust=False).mean()` (computed inline, no cache rebuild)                                                        |
| Prior-day level | `groupby(trading_day).high.max().shift(1)` / `.low.min().shift(1)` — strictly causal                                                           |
| Session         | `bars["session"] == "asia"` (00:00–08:00 London); C1 control uses every non-Asia bucket                                                        |
| Trigger         | First bar per side per day to **close** strictly beyond the level; entry `open[t+1]`                                                           |
| Exit            | Target = dynamic EMA100 touch; stop = breakout bar's extreme; stop checked before target                                                       |
| Cost            | `COST_ROUNDTURN` = $0.38/round-turn; re-checked at `COST_STRESS_MULT = 2×`                                                                     |
| Intraday        | flat inside `FLAT_BUFFER_BARS = 6` (30 min) of day end; never cross the trading day                                                            |
| Controls        | C1 non-Asia placebo · C2 join-the-break (mirrored geometry: opposite-extreme stop, 2R continuation)                                            |
| Validation      | 6-fold purged walk-forward EV sign-consistency (`STABILITY_MIN_SIGN_CONSISTENCY = 0.60`) + Deflated Sharpe (`> 0.5`) at honest `config.TRIALS` |

## Results (`scripts/asia_breakout_fade_study.py`, combined book)

| Cut                    | n   | EV net (bps) | target-reach rate | avg R  | mean entry dist→EMA100 (ATR) |
|------------------------|-----|--------------|-------------------|--------|------------------------------|
| asia/fade (hypothesis) | 234 | **−0.54**    | 0.107             | −2.108 | 4.27                         |
| nonasia/fade (C1)      | 440 | +0.51        | 0.084             | −1.813 | 4.88                         |
| asia/join (C2)         | 237 | **+0.71**    | 0.329*            | −0.398 | 4.27                         |

\*For the join row, "target-reach" is the **2R continuation**-reach rate (the join has no EMA100 target).

*Numbers re-run 2026-12-08 on the current cache/config (EVs net of the $0.38/oz round-turn); the null
conclusion is unchanged from the original 2026-12-02 write-up.*

Per-side (transparency, not a gate): asia/fade/short = −0.92 bps (146), asia/fade/long = +0.09 bps (88).

**Verdict: `supported = False`** — every §6 clause fails, each for a real reason:

1. **Cost:** headline fade EV is negative, and worse under 2× cost (−1.54 bps).
2. **C1 (Asia-specificity):** non-Asia fades score *higher* (+0.51 vs −0.54 bps) — "Asia" carries no special edge; if anything it is the worst window.
3. **C2 (reversal):** **joining** the break (+0.71 bps, 33% of 2R continuation) *beats* fading it. The direction is wrong — the move extends rather than reverting to the EMA.
4. Fold EV sign-consistency (0.667 over 6 folds) is the only clause that nominally clears, but on a negative-EV stream — agreement on the wrong sign.
5. **Deflated Sharpe:** 0.093 at 3 trials — under the `> 0.5` bar.

## Interpretation

1. **The mechanism contradicts the premise.** The EMA100 sits **~4.3 ATR** from entry while the
   breakout-bar stop is very tight, so the fade is stopped out long before a reversion completes —
   only **10.7%** of trades ever reach the EMA100. The trade geometry can't express the hypothesis
   profitably even before the sign is considered.
2. **The break continues.** C2 is the decisive control: a correctly-constructed join (enter *with*
   the break, opposite-extreme stop, 2R continuation target) has **positive** EV and beats the fade
   by ~1.2 bps. Prior-day breaks in the Asia session behave like genuine range extensions, not
   liquidity sweeps that mean-revert.
3. **Not an Asia effect.** The fade is the *worst* window in Asia (−0.54 bps) and mildly positive
   elsewhere (+0.51 bps) — the exact opposite of "Asia is where these breaks reverse." Whatever
   weak structure exists is generic intraday behaviour, not the proposed Asian-session reversal.
4. **Consistent with the project's prior nulls.** This mirrors the zone S/R finding (extracted
   levels carry no reversal edge — the "reversal" was local-extreme conditioning) and the RL result
   (no per-bar edge survives ~0.11× -of-sigma costs). Every leakage guard (causal prev-day levels,
   `open[t+1]` entry, stop-before-target worst case, purged walk-forward) was held to the same
   standard as the rest of the repo; the null is a finding, not a harness failure.

## Before retrying (if ever)

- **Flip the direction.** The C2 evidence says the break *extends*; a continuation rule (join, or
  a breakout-confirmation entry) is where any residual edge would live — but the ~0.5–0.7 bps
  EV is inside cost noise, so treat it as a fresh pre-registered hypothesis, not a poked bear.
- **Re-anchor the target.** EMA100 at 8h lookback is too far for an 8h Asia session; a nearer
  anchor or an R-based target changes the reach-rate arithmetic — each variant is a new logged trial.
- **Wider stop.** The tight breakout-bar extreme stop is what makes avg R deeply negative; a
  structural stop (e.g. ATR-buffered) trades hit-rate for ruin — sweep it as logged trials only.

## Reproduce

```powershell
.venv/Scripts/python.exe scripts/asia_breakout_fade_study.py
# 2x cost stress on the headline:
.venv/Scripts/python.exe scripts/asia_breakout_fade_study.py --cost-mult 2
# tests:
.venv/Scripts/python.exe -m pytest tests/test_asia_breakout_fade.py -v
```
