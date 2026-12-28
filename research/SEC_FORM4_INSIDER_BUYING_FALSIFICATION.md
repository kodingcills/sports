# SEC Form 4 open-market cluster insider buying: falsification

**Verdict: NO-GO.** Across all five pre-registered sleeves, strictly post-filing entries into Form 4 open-market cluster, strong-cluster, C-suite, opportunistic-cluster, and S&P 500 / large-cap insider buys do not earn a statistically or economically meaningful excess return over SPY out of sample (2021-01-01 through 2026-09-30 filings, prices through 2026-12-24). The best OOS 20-day excess over SPY is +0.62% per event (strong cluster, open t+1), with a month-clustered 95% CI of [-0.63%, +1.74%]. Every calendar-time portfolio trails SPY on Sharpe after 15 bps/side costs, every Portfolio - SPY spread is negative, and the smallest Benjamini-Hochberg q-value across the OOS family is 0.79. Survivorship bias makes the observed numbers optimistic, not pessimistic: 18-22% of OOS qualifying events have no Yahoo price because the issuer later delisted, and imputing those at -20% or -50% turns every sleeve clearly negative.

$0 live capital, $0 BigQuery, $0 paid APIs.

Reproduce:

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sec_form4_insider_buying_falsification.py

## Data and design

- **Insider trades:** official SEC quarterly Form 3/4/5 bulk datasets, 2015q1 through 2026q3 (2026q4 is not yet published; the SEC index lists 2026q3 as the latest, with 2026q2/q3 under the newer /files/datastandardsinnovation/ path). Each ZIP was deleted right after extracting Form 4 (DOCUMENT_TYPE == '4') non-derivative rows with TRANS_CODE == 'P' and TRANS_ACQUIRED_DISP_CD == 'A': 359,648 purchase rows.
- **Filters:** dropped 38,419 rows flagged as 10b5-1 (AFF10B5ONE true, or a 10b5-1 footnote attached to the transaction row), rows with missing/zero price or shares, rows worth under $1,000, filings dated before the trade, preferred/warrant/note/right/bond securities, and issuers whose names indicate ETFs, funds, closed-end funds, or SPACs/acquisition corps. 246,825 clean rows remain. 2015-2017 rows are used only for the routine-insider lookback.
- **Owners:** REPORTINGOWNER joined per accession. Co-filing pure 10%-owner affiliates on one accession are collapsed into one insider group, and each transaction's dollar value is counted once even when a filing lists several reporting owners.
- **Signal time:** every signal is dated by FILING_DATE, never TRANS_DATE. Entry is the first trading day strictly after FILING_DATE (open t+1), plus close t+1 and open t+2, which are guaranteed to be after the filing even if it was accepted after the close.
- **Prices:** Yahoo Finance daily OHLCV for the 4,193 candidate issuer tickers (CIK mapped to the current SEC ticker when the issuer is still listed, otherwise the modal symbol on its filings). SPY, IWM and FRED DGS3MO come from data/spl117/. The current S&P 500 list comes from data/spl106/.
- **Liquidity:** Form 4 transaction price >= $5 (used instead of Yahoo's split-adjusted close, which reverse splits inflate for penny stocks) and trailing 20-day average dollar volume >= $5M, measured at the close before entry. ADV >= $20M is reported as a robustness cut.
- **Episodes:** a sleeve triggers on an issuer filing date when its window condition holds, and re-triggers only after 14 calendar days without a trigger for that issuer and sleeve.

Pre-registered sleeves:

1. **Cluster buy:** >= 2 distinct insiders filed purchases within 14 calendar days, total >= $100k. Holds of 20 and 60 trading days.
2. **Strong cluster:** >= 3 distinct insiders within 14 days, total >= $250k.
3. **C-suite:** CEO/CFO/President open-market purchases >= $250k within 14 days (single filing or cluster).
4. **Opportunistic cluster:** cluster buy counting only non-routine insiders. Routine follows Cohen-Malloy-Pomorski: the insider bought the same issuer in the same calendar month in each of the 3 preceding years.
5. **S&P 500 / large-cap:** cluster or C-suite events where the issuer is in the current S&P 500 or has ADV >= $50M/day.

Episode counts, 2018-2026: cluster 12,997 (3,991 issuers), strong cluster 5,856 (2,497), C-suite 4,065 (1,876), opportunistic cluster 12,797 (3,983). Only 1.5% of owner rows are routine, so sleeve 4 is almost the same as sleeve 1.

## Survivorship audit

Yahoo returns no history for delisted tickers (404), and for 104 reused tickers it returns only the new listing with no bars (for example DENN, AL, AMWD, whose original issuers were taken private). Those count as missing.

| Sleeve | OOS events, Form 4 price >= $5 | OOS events missing price | OOS issuers missing | S&P 500 OOS events missing |
|---|---:|---:|---:|---:|
| Cluster >= 2 | 5,987 | 21.9% | 21.7% | 0.0% |
| Strong cluster >= 3 | 2,722 | 21.9% | 21.1% | 0.0% |
| C-suite >= $250k | 2,084 | 18.3% | 18.8% | 0.0% |
| Opportunistic cluster | 5,889 | 21.7% | 21.8% | 0.0% |

Across all 4,193 candidate tickers, 3,154 returned history, 935 returned 404, and 104 returned no bars. Missing events are almost all issuers absent from the current SEC ticker map (1,241 of 1,309 missing OOS cluster events).

Sensitivity, OOS, open t+1. Missing events with Form 4 price >= $5 are added back with an imputed stock return of 0%, -20%, or -50%. "All missing" assumes every missing event would have passed the liquidity screen, which is pessimistic because missing names skew small. "Liquidity-adjusted" assumes missing events pass ADV >= $5M at the same rate as priced events (about 54% for clusters).

| Sleeve / hold | Observed excess vs SPY | All missing @0% | @-20% | @-50% | Liq-adj @0% | Liq-adj @-20% | Liq-adj @-50% |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cluster 20d | +0.08% | -0.30% | -7.17% | -17.46% | -0.16% | -4.54% | -11.09% |
| Cluster 60d | -0.57% | -1.36% | -8.22% | -18.52% | -1.07% | -5.44% | -12.00% |
| Strong cluster 20d | +0.62% | +0.03% | -6.73% | -16.86% | +0.24% | -4.14% | -10.69% |
| Strong cluster 60d | -0.11% | -0.99% | -7.74% | -17.87% | -0.68% | -5.05% | -11.61% |
| C-suite 20d | +0.33% | +0.02% | -4.60% | -11.53% | +0.08% | -3.58% | -9.08% |
| C-suite 60d | -0.76% | -1.14% | -5.76% | -12.68% | -1.06% | -4.73% | -10.22% |
| Opportunistic 20d | +0.11% | -0.27% | -7.07% | -17.27% | -0.13% | -4.48% | -10.99% |
| Opportunistic 60d | -0.53% | -1.33% | -8.13% | -18.32% | -1.04% | -5.38% | -11.90% |
| S&P 500 / large-cap 20d | +0.43% | n/a (missing names mostly not large-cap) | | | +0.13% | -3.94% | -10.05% |
| S&P 500 / large-cap 60d | -0.34% | | | | -0.83% | -4.90% | -11.01% |

The current S&P 500 subset has 0 missing OOS events (575 distinct OOS cluster/C-suite events), so it is the cleanest survivorship-free read. It is still survivorship-biased toward current members, and it shows no edge either (see sleeve 5).

## Event study, OOS 2021-2026, open t+1, ADV >= $5M

Mean excess return per event, with month-clustered bootstrap 95% CIs (2,000 draws). Gross of costs.

| Sleeve | Hold | N | Excess vs SPY [95% CI] | Excess vs IWM [95% CI] | one-sided p (vs SPY) | BH q |
|---|---|---:|---|---|---:|---:|
| Cluster >= 2 | 20d | 2,505 | +0.08% [-0.92%, +1.12%] | +0.47% [-0.23%, +1.12%] | 0.448 | 0.805 |
| Cluster >= 2 | 60d | 2,505 | -0.57% [-2.34%, +1.32%] | +0.41% [-1.06%, +1.74%] | 0.752 | 0.805 |
| Strong cluster >= 3 | 20d | 1,167 | +0.62% [-0.63%, +1.74%] | +0.95% [+0.02%, +1.81%] | 0.152 | 0.790 |
| Strong cluster >= 3 | 60d | 1,167 | -0.11% [-2.32%, +2.11%] | +0.94% [-1.09%, +2.86%] | 0.518 | 0.805 |
| C-suite >= $250k | 20d | 1,272 | +0.33% [-0.67%, +1.31%] | +0.78% [+0.10%, +1.41%] | 0.264 | 0.790 |
| C-suite >= $250k | 60d | 1,272 | -0.76% [-2.40%, +0.91%] | +0.09% [-1.25%, +1.46%] | 0.805 | 0.805 |
| Opportunistic cluster | 20d | 2,483 | +0.11% [-0.92%, +1.16%] | +0.50% [-0.17%, +1.22%] | 0.414 | 0.805 |
| Opportunistic cluster | 60d | 2,483 | -0.53% [-2.33%, +1.24%] | +0.44% [-1.01%, +1.72%] | 0.691 | 0.805 |
| S&P 500 / large-cap | 20d | 1,416 | +0.42% [-0.49%, +1.30%] | +0.73% [-0.02%, +1.45%] | 0.170 | 0.790 |
| S&P 500 / large-cap | 60d | 1,416 | -0.35% [-2.31%, +1.57%] | +0.61% [-1.16%, +2.27%] | 0.658 | 0.805 |

Round-trip costs are 0.10% at 5 bps/side and 0.30% at 15 bps/side. At 15 bps/side, no sleeve's net excess over SPY is positive by more than +0.32%, and none is significant. Two 20-day excesses over IWM have CIs barely above zero before costs (strong cluster, C-suite). Neither survives costs plus BH, and IWM is the easier benchmark because small caps lagged SPY over 2021-2026.

ADV >= $20M cut, OOS open t+1, excess vs SPY: cluster 20d +0.47% [-0.57%, +1.59%], 60d -0.64%; strong cluster 20d +0.32%, 60d -0.57%; C-suite 20d +0.29%, 60d -0.41%; opportunistic 20d +0.49%, 60d -0.59%.

In-sample 2018-2020, the 60-day cluster excess vs SPY was +4.08% (p = 0.012), but the CI crosses zero and it did not repeat OOS (-0.57%). The 20-day in-sample excess was negative for every sleeve.

### Entry-lag decay, OOS excess vs SPY

| Sleeve / hold | open t+1 | close t+1 | open t+2 |
|---|---:|---:|---:|
| Cluster 20d | +0.08% | -0.11% | -0.11% |
| Cluster 60d | -0.57% | -0.85% | -0.86% |
| Strong cluster 20d | +0.62% | +0.33% | +0.36% |
| Strong cluster 60d | -0.11% | -0.52% | -0.47% |
| C-suite 20d | +0.33% | -0.08% | -0.05% |
| C-suite 60d | -0.76% | -1.00% | -0.95% |
| Opportunistic 20d | +0.11% | -0.07% | -0.07% |
| Opportunistic 60d | -0.53% | -0.82% | -0.82% |
| S&P 500 / large-cap 20d | +0.42% | +0.07% | +0.09% |
| S&P 500 / large-cap 60d | -0.35% | -0.64% | -0.64% |

The small 20-day excess at open t+1 shrinks by about 0.2-0.4 points by close t+1 and stays flat to open t+2. Whatever drift exists is concentrated in the first session after filing and is smaller than round-trip costs.

### Yearly OOS excess vs SPY, open t+1

| Sleeve / hold | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|
| Cluster 20d | +0.03% | -0.86% | -1.05% | -1.03% | +2.39% | +0.66% |
| Cluster 60d | -4.58% | +2.10% | -3.01% | -1.07% | +3.25% | -1.68% |
| Strong cluster 20d | +0.06% | -0.13% | +0.48% | -1.41% | +3.02% | +1.26% |
| Strong cluster 60d | -5.02% | +3.37% | -0.27% | -1.60% | +1.49% | -0.10% |
| C-suite 20d | +0.78% | -0.68% | +0.22% | -0.16% | +2.19% | -0.46% |
| C-suite 60d | -2.45% | -0.21% | -1.83% | -0.84% | +1.50% | -1.31% |
| Opportunistic 20d | +0.03% | -0.87% | -0.96% | -0.99% | +2.46% | +0.68% |
| Opportunistic 60d | -4.58% | +2.19% | -2.86% | -1.07% | +3.26% | -1.69% |
| S&P 500 / large-cap 20d | +1.18% | -0.44% | -0.27% | -0.21% | +1.16% | +0.96% |
| S&P 500 / large-cap 60d | -1.35% | +0.88% | -3.22% | +1.23% | +0.27% | -0.30% |

2025 is the only broadly positive year. No sleeve is positive in most years at 60 days.

## Calendar-time portfolios, OOS 2021-2026

Equal-weight across active names, single-name weight capped at 10%, idle cash in T-bills (DGS3MO), open t+1 entry. SPY OOS: CAGR +13.65%, excess Sharpe 0.64. IWM OOS: CAGR +6.67%, Sharpe 0.25.

| Sleeve / hold | CAGR 5 bps/side | CAGR 15 bps/side | Sharpe 15 bps | Max DD 15 bps | Portfolio - SPY ann. (Sharpe) | Portfolio - IWM ann. (Sharpe) | Beta vs SPY | Alpha vs SPY ann. |
|---|---:|---:|---:|---:|---|---|---:|---:|
| Cluster 20d | +8.63% | +4.58% | 0.17 | -50.6% | -6.62% (-0.38) | -1.35% (-0.10) | 1.06 | -7.26% |
| Cluster 60d | +6.82% | +5.52% | 0.20 | -38.9% | -5.80% (-0.38) | -0.53% (-0.06) | 1.15 | -7.45% |
| Strong cluster 20d | +11.07% | +7.75% | 0.29 | -48.0% | -3.59% (-0.19) | +1.69% (0.11) | 1.00 | -3.56% |
| Strong cluster 60d | +9.33% | +7.92% | 0.29 | -40.0% | -3.27% (-0.19) | +2.00% (0.17) | 1.16 | -5.00% |
| C-suite 20d | +14.08% | +10.51% | 0.39 | -40.8% | -1.34% (-0.08) | +3.93% (0.26) | 1.01 | -1.50% |
| C-suite 60d | +6.54% | +5.15% | 0.19 | -41.3% | -6.19% (-0.41) | -0.92% (-0.09) | 1.15 | -7.86% |
| Opportunistic 20d | +8.96% | +4.91% | 0.18 | -50.0% | -6.29% (-0.36) | -1.02% (-0.08) | 1.06 | -6.93% |
| Opportunistic 60d | +6.86% | +5.57% | 0.20 | -39.0% | -5.75% (-0.37) | -0.47% (-0.05) | 1.16 | -7.42% |
| S&P 500 / large-cap 20d | +14.47% | +10.87% | 0.40 | -37.8% | -0.91% (-0.05) | +4.36% (0.29) | 1.05 | -1.41% |
| S&P 500 / large-cap 60d | +12.33% | +10.92% | 0.40 | -35.7% | -0.84% (-0.06) | +4.44% (0.40) | 1.18 | -2.78% |

At 5 bps/side, the C-suite 20d and S&P 500 / large-cap 20d portfolios edge SPY on CAGR (+14.08% and +14.47% vs +13.65%). Both still have lower Sharpe than SPY (0.52 and 0.53 vs 0.64), and both fall below SPY at 15 bps/side. Block-bootstrap Sharpe differences vs SPY at 15 bps are negative for every sleeve; the least negative is S&P 500 / large-cap at -0.23 [-0.71, +0.26]. Delayed entries are worse: at 15 bps/side, S&P 500 / large-cap 20d CAGR is +8.42% from close t+1 and +7.61% from open t+2.

Yearly OOS returns, 15 bps/side, open t+1 (portfolio / SPY / IWM):

| Sleeve / hold | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| Cluster 20d | +19.7% / +28.7% / +14.5% | -36.2% / -18.2% / -20.5% | +3.0% / +26.2% / +16.8% | +9.9% / +24.9% / +11.4% | +28.3% / +17.7% / +12.7% | +17.7% / +9.8% / +10.1% |
| Strong cluster 20d | +20.1% / +28.7% / +14.5% | -35.7% / -18.2% / -20.5% | +17.9% / +26.2% / +16.8% | +6.6% / +24.9% / +11.4% | +31.6% / +17.7% / +12.7% | +22.1% / +9.8% / +10.1% |
| C-suite 20d | +27.6% / +28.7% / +14.5% | -33.3% / -18.2% / -20.5% | +33.8% / +26.2% / +16.8% | +19.2% / +24.9% / +11.4% | +19.5% / +17.7% / +12.7% | +11.7% / +9.8% / +10.1% |
| S&P 500 / large-cap 20d | +34.4% / +28.7% / +14.5% | -30.4% / -18.2% / -20.5% | +15.0% / +26.2% / +16.8% | +17.7% / +24.9% / +11.4% | +11.3% / +17.7% / +12.7% | +31.2% / +9.8% / +10.1% |
| S&P 500 / large-cap 60d | +31.7% / +28.7% / +14.5% | -24.6% / -18.2% / -20.5% | +20.8% / +26.2% / +16.8% | +23.0% / +24.9% / +11.4% | +15.8% / +17.7% / +12.7% | +8.6% / +9.8% / +10.1% |

The portfolios behave like high-beta small/mid-cap equity baskets: they lose more than SPY in 2022 and beat it in some later years, with no stable excess.

## Verdict

**NO-GO.** No pre-registered sleeve shows OOS excess over SPY with a CI above zero, none survives BH FDR (minimum q = 0.79 across the primary open t+1 family, 0.87 across all entries), the calendar-time portfolios trail SPY after realistic costs, and survivorship adjustment makes the results worse. The mild positive excess over IWM at 20 days is small, not significant after costs, and comes with beta above 1.

## Caveats and unanswered questions

- Form 4 bulk data end at 2026-09-30, so 2026 Q4 filings are not included.
- Filing timestamps are dates only. open t+1 is used as the primary entry, and close t+1 / open t+2 are the fully guaranteed post-filing entries.
- Delisted-issuer prices are unavailable for free, so the survivorship correction is an imputation sensitivity, not observed returns. Some acquisitions happen at a premium, so -20%/-50% is a stress case rather than an expectation.
- Yahoo histories can be wrong for reused tickers. About 3-4% of events have an issuer name that does not match the Yahoo name, mostly renames (for example HWM, APA), and these were not removed.
- The S&P 500 membership list is the current one.
- Not tested: insider sales / net insider buying, 10b5-1 plan purchases as a separate sleeve, option-exercise-linked buys, and sector- or size-neutral benchmarks beyond SPY and IWM.

