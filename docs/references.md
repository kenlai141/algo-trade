# References — XAUUSD Alpha Research

Shared bibliography for the alpha-research plan and notebook. Each entry is anchored to the
plan section / hypothesis / code symbol that leans on it, so documents cross-reference here
instead of duplicating the list. This bibliography does **not** outsource judgement — the
near-random-walk baseline ([§0.1 of the plan](superpowers/plans/2026-11-28-xauusd-alpha-research.md#section-0--locked-decisions))
is confirmed on *our own* probe of `XAUUSD_M5_HKT.csv` before any of these are relied upon.

## Random-walk / near-efficiency baseline

Anchors: plan §0.1 design consequence (drives the "edge must be conditional" thesis).

- Fama, E. F. (1970). "Efficient Capital Markets: A Review of Theory and Empirical Work." *Journal of Finance* 25(2), 383–417.
- Lo, A. W., & MacKinlay, A. C. (1988). "Stock Market Prices Do Not Follow Random Walks: Evidence from a Simple Specification Test." *Review of Financial Studies* 1(1), 41–66.
- Campbell, J. Y., Lo, A. W., & MacKinlay, A. C. (1997). *The Econometrics of Financial Markets.* Princeton University Press. (Variance-ratio and autocorrelation tests behind the lag-1 / sign-flip diagnostics.)

## Round-number / anchoring effects

Anchors: hypothesis H4 (`is_at_round_50`, `is_at_round_100`), `round_number_proximity`.

- Giannakis, F. (1998). "The Magic of 50." *Journal of Derivatives* 5(2), 40–47.
- Birz, G., & Wu, P. Y. (2006). "Price Stickiness in Stock Markets: Round-Number Equilibria." *Journal of Financial Economics* 81(1), 1–28.
- Osborn, X., Schatsberg, N., & Van de Gucht, L. M. (2008). "The Role of Round Numbers in the Foreign Exchange Market: Evidence for Sterling." *International Journal of Finance & Economics* 13(1), 73–95.

## Session / intraday-periodicity effects

Anchors: hypotheses H1, H2, H8, H12; plan §0.3 session taxonomy; notebook §2.1.

- Andersen, T. G., & Bollerslev, T. (1997). "Intra-day Periodicity and Volatility Persistence in Foreign Exchange Markets." *Journal of International Money and Finance* 16(2), 115–158.
- Andersen, T. G., Bollerslev, T., Diebold, F. X., & Vega, C. (2007). "Real Price Discovery in Global Financial Markets." *Journal of Monetary Economics* 54(4), 1055–1072. (Which trading session/venue moves price and how intraday information is split across Asia/Europe/US - the price-discovery basis for the H12 Asia↔NY daily-extreme see-saw.)
- Neely, C. J., & Wicker, B. M. (2001). "The Failure of Central Bank Intervention: Is Market Microstructure the Answer?" *Journal of International Money and Finance* 20(4), 513–536. (FX intraday round-number stops and session asymmetries.)
- Ito, K., & Hashimoto, Y. (2006). "Intraday Statistics of the USD/YEN at Tokyo, London, and New York Markets." *Journal of Empirical Finance* 13(1), 69–98. (Session-ordered volatility: Asia < Europe < US, motivating the LBMA/NY buckets.)

## Prior-day high/low breakout & intraday-momentum effects

Anchors: hypothesis H11 (`prior_day_range`, `prior_day_levels`), notebook §3.

The mechanic: when price reaches yesterday's extreme, does it break through (continuation) or get
rejected (reversal)? The closest evidence is *anchoring-to-a-recent-high* and *intraday momentum* -
both predict continuation. Scored against a **level-matched random-walk null** (the day's first touch
of yesterday's high-or-low, which itself drifts +2.97 bps), H11 is only *half* supported and strictly
asymmetric: the **prior-day-HIGH breakout survives** net of that drift (excess +3.41 bps fwd-12,
t = 2.85, 70.5% follow-through), but the prior-day-LOW breakdown is **wrong-signed** once the at-level
drift is netted (its +4.5 bps raw is only **+1.53 bps over the +2.97 bps base** - positive, whereas a
genuine break-down continuation would be negative), and both rejections are ~noise
(follow-through ≈ 0.5). Only the high-side continuation is used as a feature rationale.

- George, T. J., & Hwang, C.-L. (2010). "The 52-Week High and Momentum Investing." *Journal of Finance* 65(6), 2189-2216. (A price anchoring near a salient recent high predicts continuation - the intraday analogue of the prior-day-high breakout.)
- Gao, R., Han, B., Li, B. Z., & Zhou, G. (2018). "Market Intraday Momentum." *Journal of Financial Economics* 129(2), 438-460. (Early-session returns predict late-session returns; the reference-level momentum that motivates treating a break as informative.)
- Park, C.-H., & Irwin, S. H. (2007). "What Do We Know About the Profitability of Technical Analysis?" *Journal of Economic Surveys* 21(4), 907-935. (Meta-evidence that breakout / break-and-reverse rules are among the more robust technical results - and the honest baseline H11 must beat.)

## Deflated Sharpe Ratio & overfitting controls

Anchors: plan §0.7 validation protocol, §0.8 overfitting control; Task 9; notebook §21.

- Bailey, D. H., & López de Prado, M. (2014). "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting, and Non-Normality." *Journal of Portfolio Management* 40(5), 94–107. (The exact `SR0` / expected-maximum-Sharpe formula implemented in `deflated_sharpe`.)
- Bailey, D. H., Boroughnane, J. M., López de Prado, M., & Zhu, Z. J. (2017). "Pseudo-Mathematics and Financial Charlatanism: The Effects of Backtest Overfitting on Out-of-Sample Performance." *Notices of the AMS* 61(5), 437–450. (Basis for the honest `config.TRIALS` counter.)
- Newey, W. K., & West, K. D. (1987). "A Simple, Positive Semi-Definite, Heteroskedasticity and Autocorrelation Consistent Covariance Matrix." *Econometrica* 55(3), 703–708. (`nw_tstat` HAC correction.)

## Method components

Anchors: named tools in the feature / regime / stationarity layers (Task 4, Task 5, Task 7).

- López de Prado, M. (2018). *Advances in Financial Machine Learning.* Wiley. (Purged K-fold CV with embargo — §0.7 `purged_walk_forward`; fractional-differentiation framing.)
- Hosking, J. R. M. (1981). "Fractional Differencing." *Biometrika* 68(1), 165–170. (Binomial-weight recursion behind `frac_diff`.)
- Kaufman, P. G. (2013). *Trading Systems and Methods* (5th ed.). Wiley. (Efficiency Ratio `efficiency_ratio_288`, H10.)
- Wilder, J. W. (1978). *New Concepts in Technical Trading Systems.* Trend Research. (ATR, ADX, RSI used across §0.9 and Task 4.)
- Parkinson, B. (1980). "The Extreme Value Method for Estimating the Variance of a Price Return." *Journal of Business* 53(1), 61–65.
- Garman, M. B., & Klass, F. M. (1980). "On the Estimation of Security Price Volatilities from Historical Data." *Journal of Business* 53(1), 67–78. (`parkinson`, `garman_klass` range-based vol estimators.)
- Hamilton, J. D. (1989). "A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle." *Econometrica* 57(2), 357–384.
- Ang, A., & Bekaert, G. (2002). "International Asset Allocation With Regimes." *Review of Financial Studies* 15(4), 1137–1187. (Regime-switching motivation for the Gaussian-HMM axis, §0.9.)
