# Causal S&P 500 pre-earnings announcement premium and monthly OpEx / quad-witching calendar: falsification

**Verdict: NO-GO.** None of the 17 pre-registered causal tests survives Benjamini-Hochberg FDR (smallest q = 0.227). The pre-earnings run-up is gone out of sample even with perfect (oracle) knowledge of the earnings date, and the expected-earnings-window premium that remains is small, unstable by year, and does not beat SPY after 10 bps/side. OpEx-week returns were *weaker*, not stronger, than other weeks in 2021-2026, and the post-OpEx week was *stronger*, not weaker, so the classic post-OpEx weakness trade loses money.

$0 live capital, $0 BigQuery, $0 paid APIs, zero downloads. Script: `research/pre_earnings_opex_falsification.py`.

Reproduce:

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/pre_earnings_opex_falsification.py

## Data (all cached, gitignored)

- Current S&P 500 list (503 listings, 500 issuers after dropping GOOG, FOX, NWS), Yahoo daily OHLCV + adjusted close, and SEC EDGAR 8-K Item 2.02 acceptance timestamps: `data/spl106/`, `data/spl105/` (loader reused from `research/sp500_pead_scale_falsification.py`). 23,180 raw Item 2.02 filings, 22,776 earnings events after collapsing filings within 5 days.
- SPY / QQQ / IWM daily bars 2008-06-02 to 2026-12-24: `data/spl117/yahoo_*.json.gz`.
- FRED DGS3MO: `data/spl117/DGS3MO.csv.gz`.
- Scratch output `data/spl124/` is 108 KB.

Reaction day T = the first session that trades on the release: same day for before-open and intraday filings, next session for after-close filings (acceptance time in ET).

## 1. Pre-earnings announcement premium (S&P 500, 2016-2026, OOS 2021-01-04 to 2026-12-24)

### Strictly causal predicted dates

For each issuer event, the predicted date is the reaction date of the same issuer's event 330-400 calendar days earlier (closest to 364) **plus 364 days**, moved forward to the next trading day if it falls on a weekend or holiday. The prior-year date is public roughly a year before the trade, so the prediction uses no future information. 410 events since mid-2016 had no prior-year match (new listings, fiscal-calendar changes) and are excluded from causal sleeves only.

| Sample | Events | Median abs error (trading days) | Exact | Within ±1 | Within ±2 | Within ±5 | Predicted >2 days late | Predicted >2 days early |
|---|---|---|---|---|---|---|---|---|
| 2016-06 to 2026-12 | 20,501 | 1 | 48.2% | 62.8% | 71.4% | 93.2% | 7.4% | 21.3% |
| IS 2016-2020 | 8,456 | 1 | 44.4% | 58.8% | 67.7% | 91.6% | 7.7% | 24.6% |
| OOS 2021-2026 | 12,045 | 0 | 50.9% | 65.6% | 74.0% | 94.3% | 7.1% | 18.9% |

The naive cadence rule is decent but not a published earnings calendar: about 26% of OOS predictions miss by more than 2 trading days, mostly early (the actual release came later).

### Event study: mean excess return over SPY, same window (month-clustered bootstrap 95% CI)

| Sleeve | Window | IS n | IS excess | OOS n | OOS excess [95% CI] | OOS p | OOS by year 2021 / 2022 / 2023 / 2024 / 2025 / 2026 |
|---|---|---|---|---|---|---|---|
| C1 causal run-up | open pred-10 to close pred-2 | 8,469 | +0.21% [-0.01, +0.44] | 12,012 | +0.23% [-0.09, +0.55] | 0.163 | -0.08 / +0.53 / -0.20 / +0.58 / +0.01 / +0.52 |
| C2 causal run-up | open pred-10 to close pred-1 | 8,469 | +0.26% [+0.05, +0.51] | 12,012 | +0.23% [-0.11, +0.59] | 0.193 | -0.13 / +0.56 / -0.16 / +0.76 / -0.14 / +0.48 |
| C3 causal run-up | open pred-5 to close pred-2 | 8,443 | +0.10% [-0.02, +0.22] | 12,038 | +0.12% [-0.04, +0.28] | 0.149 | +0.02 / +0.28 / -0.11 / +0.34 / -0.02 / +0.23 |
| C4 causal run-up | open pred-5 to close pred-1 | 8,443 | +0.15% [+0.02, +0.29] | 12,038 | +0.12% [-0.07, +0.33] | 0.200 | -0.04 / +0.32 / -0.07 / +0.51 / -0.16 / +0.18 |
| C5 causal full window | open pred-5 to close pred+2 | 8,443 | +0.44% [+0.23, +0.67] | 12,038 | +0.30% [-0.02, +0.66] | 0.063 | +0.01 / +0.48 / +0.18 / +0.63 / -0.48 / +0.95 |
| O1 ORACLE (non-causal) | open actual-5 to close actual-1 | 9,570 | +0.17% [+0.04, +0.31] | 12,231 | +0.11% [-0.08, +0.31] | 0.245 | -0.16 / +0.33 / +0.02 / +0.51 / -0.17 / +0.15 |
| O2 ORACLE (non-causal) | open actual-5 to close actual+1 | 9,570 | +0.47% [+0.26, +0.68] | 12,231 | +0.34% [+0.05, +0.66] | 0.026 | -0.08 / +0.61 / +0.34 / +0.89 / -0.48 / +0.75 |

Reading:

- **Pure pre-earnings run-up: gone.** Even the oracle, which knows the exact date, earns only +0.11% over SPY OOS (CI spans 0), and that is before costs; a 10 bps/side round trip costs 0.20%. The causal versions (+0.12% to +0.23%) are statistically indistinguishable from zero and negative in 2021, 2023 and 2025. The IS run-up was itself small (+0.10% to +0.26%) and significant only for windows ending at pred-1.
- **Date-prediction noise is not what kills the run-up.** Dropping causal trades whose holding window reaches the actual reaction session (10-15% of trades, where the prediction was late) leaves C1 at +0.23% [-0.12, +0.59] and C4 at +0.10% [-0.10, +0.31].
- **Full expected-earnings window: a weak remnant that lives in the announcement itself.** The oracle window that includes the announcement (O2) is +0.34% [+0.05, +0.66] OOS, and the causal C5 is +0.30% [-0.02, +0.66]. Both are negative in 2025 (-0.48%) and swing from year to year. C5 trades whose window ends before the actual reaction average -0.04%, so whatever is left is announcement-day return, i.e. the binary earnings gap the run-up sleeves were designed to avoid. Oracle sleeves are diagnostics only and are excluded from FDR.

### Calendar-time portfolios (equal weight, 10% single-name cap, idle cash in DGS3MO, costs per side)

| Sleeve | Period | Cost/side | CAGR | Sharpe | SPY CAGR / Sharpe | Sharpe - SPY [95% CI] | (Port - SPY) Sharpe [95% CI] | Avg invested | Beta |
|---|---|---|---|---|---|---|---|---|---|
| C1 | OOS | 5 bps | 12.9% | 0.57 | 13.7% / 0.64 | -0.07 [-0.51, +0.36] | -0.05 [-0.87, +0.74] | 96% | 0.91 |
| C1 | OOS | 10 bps | 9.5% | 0.40 | 13.7% / 0.64 | -0.24 [-0.67, +0.20] | -0.36 [-1.17, +0.43] | 96% | 0.91 |
| C2 | OOS | 5 bps | 11.9% | 0.52 | 13.7% / 0.64 | -0.12 [-0.54, +0.28] | -0.13 [-0.90, +0.62] | 98% | 0.93 |
| C2 | OOS | 10 bps | 8.8% | 0.36 | 13.7% / 0.64 | -0.27 [-0.69, +0.11] | -0.42 [-1.16, +0.31] | 98% | 0.93 |
| C3 | OOS | 5 bps | 9.2% | 0.42 | 13.7% / 0.64 | -0.22 [-0.79, +0.35] | -0.36 [-1.15, +0.42] | 77% | 0.71 |
| C3 | OOS | 10 bps | 3.8% | 0.10 | 13.7% / 0.64 | -0.54 [-1.11, +0.02] | -0.81 [-1.62, -0.00] | 77% | 0.71 |
| C4 | OOS | 5 bps | 8.5% | 0.36 | 13.7% / 0.64 | -0.28 [-0.82, +0.32] | -0.40 [-1.18, +0.48] | 83% | 0.79 |
| C4 | OOS | 10 bps | 3.8% | 0.10 | 13.7% / 0.64 | -0.53 [-1.08, +0.01] | -0.78 [-1.54, +0.02] | 83% | 0.79 |
| C5 | OOS | 5 bps | 17.8% | 0.75 | 13.7% / 0.64 | +0.11 [-0.39, +0.59] | +0.33 [-0.43, +1.08] | 94% | 0.91 |
| C5 | OOS | 10 bps | 14.0% | 0.59 | 13.7% / 0.64 | -0.05 [-0.58, +0.47] | +0.07 [-0.71, +0.88] | 94% | 0.91 |
| O1 ORACLE | OOS | 5 bps | 11.2% | 0.51 | 13.7% / 0.64 | -0.13 [-0.70, +0.40] | -0.20 [-1.10, +0.65] | 87% | 0.81 |
| O1 ORACLE | OOS | 10 bps | 6.3% | 0.24 | 13.7% / 0.64 | -0.39 [-0.97, +0.11] | -0.62 [-1.52, +0.18] | 87% | 0.81 |
| O2 ORACLE | OOS | 5 bps | 20.1% | 0.83 | 13.7% / 0.64 | +0.19 [-0.40, +0.76] | +0.45 [-0.38, +1.30] | 94% | 0.90 |
| O2 ORACLE | OOS | 10 bps | 15.9% | 0.66 | 13.7% / 0.64 | +0.02 [-0.61, +0.57] | +0.19 [-0.64, +1.01] | 94% | 0.90 |
| C5 | IS | 10 bps | 16.2% | 0.77 | 15.1% / 0.78 | -0.01 [-0.54, +0.43] | +0.11 [-0.67, +0.86] | 87% | 0.91 |
| C1 | IS | 10 bps | 13.3% | 0.67 | 15.1% / 0.78 | -0.11 [-0.48, +0.38] | -0.15 [-0.93, +0.77] | 89% | 0.93 |

T-bill CAGR: 1.1% IS, 3.5% OOS. Every run-up portfolio trails SPY OOS at both cost levels. C5 beats SPY only at 5 bps/side, and its Sharpe advantage CI spans zero; at 10 bps/side it is level with SPY on CAGR and below it on Sharpe. Even the oracle announcement window (O2) only ties SPY's Sharpe at 10 bps/side (+0.02 [-0.61, +0.57]).

**Survivorship:** the universe is the *current* S&P 500, so companies that were dropped from the index (often after poor performance) are missing, and names are included before they joined. This biases long-only event returns upward, which makes the negative result stronger, not weaker. It could flatter C5/O2 slightly.

## 2. Monthly OpEx and quad-witching (SPY, QQQ, IWM, 2010-2026, OOS 2021-01-04 to 2026-12-24)

204 monthly expirations. Third-Friday expirations moved to Thursday for Good Friday: 2014-04-17, 2019-04-18, 2022-04-14, 2025-04-17 (Good Fridays 2010-2026 computed and checked: 2010-04-02, 2011-04-22, 2012-04-06, 2013-03-29, 2014-04-18, 2015-04-03, 2016-03-25, 2017-04-14, 2018-03-30, 2019-04-19, 2020-04-10, 2021-04-02, 2022-04-15, 2023-04-07, 2024-03-29, 2025-04-18, 2026-04-03). One more shift: 2026-06-19 is both the third Friday and Juneteenth (market closed), so expiration was 2026-06-18.

Windows:
- **A OpEx-week drift:** first trading day open of expiration week to expiration close, vs the same span in non-expiration weeks. **A2** robustness: prior close to expiration close.
- **B Post-OpEx week:** expiration close to the close of the last trading day of the following week, vs non-expiration week-end close to the following week-end close.
- **M** post-OpEx next session (expiration close to next close), diagnostic.
- **Q** quad-witching (Mar/Jun/Sep/Dec) OpEx weeks vs regular monthly OpEx weeks; **QB** post-quad week vs post-regular-OpEx week.

### Window comparisons (difference in mean return, Welch t, bootstrap 95% CI)

| ETF | Window | IS diff (t) | OOS treat vs control | OOS diff [95% CI] | OOS t (p) | Full 2010-2026 diff (t) |
|---|---|---|---|---|---|---|
| SPY | A OpEx week | -0.01% (-0.06) | -0.24% vs +0.39% | -0.63% [-1.23, -0.03] | -2.08 (0.040) | -0.23% (-1.42) |
| SPY | A2 OpEx week, prior close | -0.07% (-0.30) | -0.19% vs +0.41% | -0.60% [-1.22, +0.04] | -1.85 (0.068) | -0.25% (-1.38) |
| SPY | B Post-OpEx week | -0.08% (-0.34) | +0.71% vs +0.13% | +0.59% [-0.01, +1.19] | +1.97 (0.051) | +0.16% (+0.87) |
| SPY | M Post-OpEx next day | -0.04% (-0.39) | +0.22% vs +0.08% | +0.15% [-0.12, +0.44] | +1.04 (0.299) | +0.03% (+0.32) |
| SPY | Q Quad vs regular OpEx week | +0.33% (+0.90) | -0.13% vs -0.30% | +0.17% [-0.91, +1.31] | +0.29 (0.775) | +0.27% (+0.86) |
| SPY | QB Post-quad vs post-regular | -0.49% (-1.08) | +0.59% vs +0.78% | -0.18% [-1.25, +0.95] | -0.32 (0.748) | -0.38% (-1.07) |
| QQQ | A OpEx week | -0.07% (-0.30) | -0.26% vs +0.43% | -0.69% [-1.52, +0.11] | -1.63 (0.107) | -0.29% (-1.35) |
| QQQ | A2 OpEx week, prior close | -0.13% (-0.49) | -0.23% vs +0.46% | -0.69% [-1.53, +0.18] | -1.56 (0.122) | -0.33% (-1.43) |
| QQQ | B Post-OpEx week | +0.19% (+0.75) | +0.78% vs +0.16% | +0.63% [-0.14, +1.36] | +1.61 (0.111) | +0.34% (+1.61) |
| QQQ | M Post-OpEx next day | +0.07% (+0.60) | +0.30% vs +0.12% | +0.18% [-0.19, +0.57] | +0.94 (0.349) | +0.11% (+1.07) |
| QQQ | Q Quad vs regular OpEx week | +0.44% (+0.98) | +0.42% vs -0.60% | +1.02% [-0.52, +2.56] | +1.23 (0.226) | +0.64% (+1.57) |
| QQQ | QB Post-quad vs post-regular | -0.64% (-1.38) | +0.47% vs +0.94% | -0.47% [-1.74, +1.00] | -0.65 (0.521) | -0.58% (-1.48) |
| IWM | A OpEx week | -0.02% (-0.07) | -0.43% vs +0.25% | -0.68% [-1.42, +0.06] | -1.81 (0.073) | -0.25% (-1.22) |
| IWM | A2 OpEx week, prior close | -0.09% (-0.34) | -0.34% vs +0.32% | -0.66% [-1.43, +0.11] | -1.65 (0.102) | -0.29% (-1.28) |
| IWM | B Post-OpEx week | +0.09% (+0.32) | +0.74% vs -0.03% | +0.77% [+0.04, +1.53] | +2.03 (0.044) | +0.33% (+1.45) |
| IWM | M Post-OpEx next day | -0.01% (-0.09) | +0.15% vs +0.05% | +0.10% [-0.23, +0.45] | +0.55 (0.581) | +0.03% (+0.25) |
| IWM | Q Quad vs regular OpEx week | +0.49% (+1.08) | -0.72% vs -0.28% | -0.45% [-1.69, +0.97] | -0.64 (0.523) | +0.16% (+0.41) |
| IWM | QB Post-quad vs post-regular | -0.71% (-1.30) | +0.28% vs +0.97% | -0.68% [-2.03, +0.63] | -1.00 (0.320) | -0.70% (-1.64) |

OOS counts: 72 OpEx weeks vs 240 non-OpEx weeks (A); 72 post-OpEx weeks vs 239 controls (B); 24 quad vs 48 regular. IS counts: 132 vs 442.

The OOS pattern is the **opposite** of the textbook one: OpEx weeks underperformed other weeks by about 0.6-0.7%, and the week after OpEx outperformed by about 0.6-0.8%. In 2010-2020 every one of these differences is within ±0.2% with |t| < 0.8 (quad splits aside), so the OOS pattern is not a continuation of an in-sample effect. It is a 72-observation pattern that fails FDR.

OOS OpEx-week mean return by year (A): SPY 2021 -0.44%, 2022 -1.09%, 2023 +0.48%, 2024 -0.12%, 2025 +0.15%, 2026 -0.43%. OOS post-OpEx week mean return by year (B): SPY 2021 +0.92%, 2022 +1.13%, 2023 -0.05%, 2024 +0.84%, 2025 +1.12%, 2026 +0.34%.

### Calendar-time strategies (cash in DGS3MO when out, 2 bps/side)

| Strategy | Period | CAGR | Sharpe | SPY CAGR / Sharpe | Sharpe - SPY [95% CI] | Time in market |
|---|---|---|---|---|---|---|
| SPY long OpEx week, Monday open | OOS | -1.1% | -0.58 | 13.7% / 0.64 | -1.22 [-1.99, -0.53] | 23% |
| SPY long OpEx week, prior close | OOS | -0.5% | -0.47 | 13.7% / 0.64 | -1.10 [-1.86, -0.31] | 23% |
| SPY short post-OpEx week (classic weakness) | OOS | -5.8% | -1.18 | 13.7% / 0.64 | -1.82 [-3.07, -0.63] | 23% |
| SPY long quad-witching weeks only | OOS | +2.4% | -0.20 | 13.7% / 0.64 | -0.83 [-1.71, +0.01] | 8% |
| QQQ long OpEx week, Monday open | OOS | -1.6% | -0.45 | 13.7% / 0.64 | -1.09 [-1.81, -0.37] | 23% |
| QQQ short post-OpEx week | OOS | -6.8% | -0.94 | 13.7% / 0.64 | -1.58 [-2.86, -0.38] | 23% |
| QQQ long quad-witching weeks only | OOS | +4.6% | 0.19 | 13.7% / 0.64 | -0.45 [-1.39, +0.38] | 8% |
| IWM long OpEx week, Monday open | OOS | -3.4% | -0.61 | 13.7% / 0.64 | -1.25 [-2.06, -0.47] | 23% |
| IWM short post-OpEx week | OOS | -6.3% | -0.92 | 13.7% / 0.64 | -1.56 [-2.72, -0.38] | 23% |
| IWM long quad-witching weeks only | OOS | -0.1% | -0.53 | 13.7% / 0.64 | -1.17 [-2.03, -0.35] | 8% |
| SPY long OpEx week, Monday open | IS | +2.7% | 0.33 | 13.9% / 0.81 | -0.47 [-1.06, +0.09] | 23% |
| SPY short post-OpEx week | IS | -2.8% | -0.38 | 13.9% / 0.81 | -1.19 [-2.14, -0.22] | 23% |

Results at 1 bp/side are within 0.3 percentage points of CAGR of the 2 bp rows. Every OpEx calendar strategy loses to SPY OOS, and the Sharpe-difference CI is below zero for all long-OpEx-week and short-post-OpEx strategies. SPY long OpEx week (Monday open) OOS yearly returns vs SPY: 2021 -5.6% vs +28.7%, 2022 -11.8% vs -18.2%, 2023 +9.5% vs +26.2%, 2024 +1.9% vs +24.9%, 2025 +4.4% vs +17.7%, 2026 -3.3% vs +9.8%.

A post-hoc *long* post-OpEx week would have made money OOS, but it is the reverse of the pre-registered hypothesis, it is absent in 2010-2020, and it is not counted as a finding.

## 3. Multiple testing and verdict

BH FDR across the 17 pre-registered causal tests, using OOS two-sided bootstrap p-values (5 causal earnings event-study sleeves + 4 OpEx windows x 3 ETFs). Oracle sleeves, A2 and M are diagnostics and excluded.

| Test | OOS p | BH q |
|---|---|---|
| Earnings C1 run-up pred-10 to pred-2 | 0.163 | 0.308 |
| Earnings C2 run-up pred-10 to pred-1 | 0.193 | 0.309 |
| Earnings C3 run-up pred-5 to pred-2 | 0.149 | 0.308 |
| Earnings C4 run-up pred-5 to pred-1 | 0.200 | 0.309 |
| Earnings C5 full window pred-5 to pred+2 | 0.063 | 0.227 |
| SPY OpEx week | 0.042 | 0.227 |
| SPY post-OpEx week | 0.055 | 0.227 |
| SPY quad vs regular | 0.772 | 0.775 |
| SPY post-quad vs post-regular | 0.775 | 0.775 |
| QQQ OpEx week | 0.080 | 0.227 |
| QQQ post-OpEx week | 0.106 | 0.257 |
| QQQ quad vs regular | 0.219 | 0.310 |
| QQQ post-quad vs post-regular | 0.524 | 0.606 |
| IWM OpEx week | 0.070 | 0.227 |
| IWM post-OpEx week | 0.039 | 0.227 |
| IWM quad vs regular | 0.535 | 0.606 |
| IWM post-quad vs post-regular | 0.295 | 0.386 |

Smallest q = 0.227. **0 of 17 survive.** The two raw p < 0.05 results (SPY OpEx week, IWM post-OpEx week) point opposite to the hypothesized direction and do not carry into portfolios that beat SPY.

**Hard verdict: NO-GO** for both the causal pre-earnings premium and the OpEx / quad-witching calendar effects.

## Caveats and unanswered questions

- Predicted dates use a naive prior-year + 364-day rule. A published earnings calendar (for example, company-confirmed dates released 2-4 weeks ahead) would be more accurate, but the oracle shows the pre-announcement run-up is absent even with perfect dates, so better dates would not rescue the run-up sleeves. A confirmed calendar could matter only for the announcement-inclusive window.
- Earnings timing is inferred from 8-K acceptance timestamps; a few releases are announced by press release before the 8-K.
- Current S&P 500 membership survivorship (discussed above). Point-in-time membership was not used.
- OpEx tests use daily bars only; intraday expiration-day pinning and OpEx-day effects are not tested. Single-stock options expiration and VIX expiration are not separated.
- Costs assume 5/10 bps per side for single stocks and 1/2 bps per side for ETFs; short post-OpEx ignores borrow fees (immaterial for SPY-class ETFs, and the trade already loses).
