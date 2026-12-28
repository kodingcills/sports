# SEC Schedule 13D Initial Activist Filings: Falsification (2018-2026)

**Verdict: NO-GO.**

Buying after an initial Schedule 13D is public does not produce a tradable edge over SPY out of sample (2021-01-04 to 2026-12-24). In the stocks a retail account can actually trade (price >= $5 and 20-day average dollar volume >= $1M), the excess return is significantly negative at every horizon: -1.84% at 5 days, -3.85% at 20 days and -9.16% at 60 days, with every month-clustered 95% CI entirely below zero. The matching calendar-time portfolios lose 20-36% a year after 15 bps/side and trail SPY by 1.4 to 2.1 Sharpe points. The unfiltered "all initial 13D" sleeves look positive only because of a handful of sub-$1 penny-stock prints. Their medians are negative, winsorizing turns the means negative, and dropping the ten best portfolio days cuts the 20-day portfolio CAGR from 81.8% to 13.7% (SPY: 13.7%). No pre-registered event-study sleeve survives Benjamini-Hochberg FDR (smallest q = 0.95 across 24 OOS tests). Adverse imputation of missing/delisted targets makes every sleeve worse.

Script: `research/sec_13d_activist_falsification.py`. Results JSON is written to `data/spl122/results.json` (gitignored).

## Data and design

- **Filings:** 10,877 initial `SC 13D` / `SCHEDULE 13D` headers (SEC quarterly index 2018Q1-2026Q4), parsed from each filing's SEC header. The subject company is the `SUBJECT COMPANY` CIK in the header, not the index-row CIK. 10,876 fall in the acceptance-date window 2018-01-01 to 2026-12-24 (one accepted in 2017). Amendments (`13D/A`) were not used. A leftover amendment-header pull was stopped and its partial file deleted.
- **Periods:** IS = acceptance dates 2018-2020 (3,554 events). Held-out OOS = 2021-01-04 to 2026-12-24 (7,322 events).
- **Entry clock (acceptance datetime, ET):**
  - Accepted on a trading day before 09:30 ET: enter at the same-day open (t0). 1,316 events.
  - Accepted 09:30-16:00 ET (2,368), after 16:00 ET (7,154), or on a non-trading day (38): enter at the next trading day open (t+1 open).
  - Delayed entries: t+1 close and t+2 open, where t+1 is the first trading day strictly after the acceptance date.
  - Look-ahead audit: 0 non-pre-open events entered on or before the acceptance date, 0 pre-open events entered on a different date, and 0 t+1 entries on or before the acceptance date.
- **Horizons:** 5, 20 and 60 trading sessions. An open entry is measured from the entry open to the close of session h-1 after entry. A close entry is measured from the entry close to the close h sessions later. SPY and IWM are measured over the same window. If a price series ends before the exit (delisting or acquisition), the last available close is used and the event is flagged as truncated.
- **CIK to ticker:** SEC `company_tickers.json` first (6,554 events), then `data/spl120/issuer_ticker_map.csv` (2,709). 1,613 events are unmapped.
- **Prices:** `data/spl120/prices.lzma`, cached Yahoo JSON in `data/spl105`/`spl106`, and extra Yahoo histories for mapped tickers missing from those caches. The extra histories were compacted to `data/spl122/yahoo_extra_compact.lzma` (14.3 MB) and the raw 198 MB JSONL was deleted. SPY, IWM and DGS3MO come from `data/spl117/`.
- **Duplicates:** a later filing on the same subject within 5 calendar days is dropped (1,940 events). Non-equity instruments are dropped (63 events).
- **Costs:** event returns are gross. Portfolios pay 15 or 30 bps per side on turnover. Idle cash earns DGS3MO (lagged one day).

## Coverage and survivorship

| Period | Events | Unmapped CIK | Mapped, no price at entry | Ticker reused by another issuer | Priced |
|---|---|---|---|---|---|
| All 2018-2026 | 10,876 | 1,613 (14.8%) | 2,883 (26.5%) | 569 (5.2%) | 5,811 (53.4%) |
| IS 2018-2020 | 3,554 | 611 (17.2%) | 1,271 (35.8%) | 200 (5.6%) | 1,472 (41.4%) |
| OOS 2021-2026 | 7,322 | 1,002 (13.7%) | 1,612 (22.0%) | 369 (5.0%) | 4,339 (59.3%) |

Mapped share is 85.2% overall. Most "mapped, no price" events come from the Form 4 issuer map (2,411 of 2,883). These are mostly delisted issuers whose Yahoo history is gone (404). "Ticker reused" means the Yahoo name for the mapped ticker shares no word with the 13D subject name, so the history belongs to a later issuer. These events are treated as missing.

Missing events cannot be screened on price or liquidity. For the liquidity sleeves, missing events are assumed to pass the screen at the same rate as priced events in the same class. The "all missing" column instead assumes every missing event would have passed.

OOS, causal open, excess vs SPY:

| Sleeve / hold | Observed | Missing events in class | Pass rate | Missing imputed -5% | -10% | -20% | -20%, all missing |
|---|---|---|---|---|---|---|---|
| All initial 5d | +1.13% | 2,449 | 1.00 | -1.48% | -3.52% | -7.60% | |
| All initial 20d | +0.06% | 2,449 | 1.00 | -2.46% | -4.50% | -8.59% | |
| All initial 60d | -1.35% | 2,449 | 1.00 | -4.20% | -6.24% | -10.32% | |
| Price>=$5, ADV>=$1M 5d | -1.84% | 2,449 | 0.40 | -3.24% | -5.28% | -9.36% | -13.49% |
| Price>=$5, ADV>=$1M 20d | -3.85% | 2,449 | 0.40 | -4.78% | -6.82% | -10.90% | -14.77% |
| Price>=$5, ADV>=$1M 60d | -9.16% | 2,449 | 0.40 | -8.82% | -10.86% | -14.95% | -18.13% |
| Price>=$5, ADV>=$5M 20d | -4.63% | 2,449 | 0.25 | -5.24% | -7.28% | -11.36% | -16.79% |
| Repeat filer 20d | +0.97% | 491 | 1.00 | -1.99% | -4.06% | -8.19% | |
| First-time filer 20d | -0.17% | 1,958 | 1.00 | -2.58% | -4.61% | -8.68% | |
| Repeat filer, liquid 20d | -1.08% | 491 | 0.49 | -3.19% | -5.26% | -9.39% | -12.96% |
| Non-SPAC 20d | +0.07% | 2,160 | 0.99 | -2.31% | -4.23% | -8.06% | |
| Non-SPAC, liquid 20d | -3.91% | 2,160 | 0.40 | -4.77% | -6.67% | -10.49% | -14.37% |

Imputation is applied to the stock return, and excess is measured against SPY over the same window. Even the mildest -5% imputation turns every non-negative observed mean negative.

## Pre-registered sleeves

- **A** All initial 13Ds, equal-weight.
- **B** Price >= $5 and ADV20 >= $1M.
- **C** Price >= $5 and ADV20 >= $5M.
- **D** Repeat / known-activist filer: at least one FILED BY CIK has >= 3 prior initial 13D filings with a strictly earlier acceptance timestamp.
- **E** First-time / one-off filer: fewer than 3 prior initial 13Ds.
- **F** Repeat filer and liquid (B).
- **G** Non-SPAC operating companies. SPACs are flagged by subject name (acquisition / blank check / SPAC / merger corp: 423 events) or by a pre-entry close of $9.50-$10.60 with 20-day daily volatility < 1% (47 events).
- **H** Non-SPAC and liquid (B).
- **I** SPAC only, reported as a diagnostic and excluded from the FDR family.

Price and ADV20 are measured at the last close strictly before the causal entry session. Price is the split-adjusted Yahoo close, so older prices of stocks that later reverse-split are inflated. The ADV filter carries most of the liquidity screen.

### OOS 2021-2026, causal entry, excess vs SPY

| Sleeve | Hold | N | Excess vs SPY [95% month-cluster CI] | Median | Winsor 1/99 | Excess vs IWM |
|---|---|---|---|---|---|---|
| All initial 13D | 5d | 3552 | +1.13% [-0.49, +3.11] | -0.92% | -0.71% | +1.24% |
| All initial 13D | 20d | 3552 | +0.06% [-2.62, +3.46] | -3.54% | -2.81% | +0.52% |
| All initial 13D | 60d | 3552 | -1.35% [-5.90, +4.29] | -9.26% | -7.09% | +0.19% |
| Price>=$5 & ADV20>=$1M | 5d | 1423 | -1.84% [-2.63, -1.03] | -0.99% | -1.99% | -1.69% |
| Price>=$5 & ADV20>=$1M | 20d | 1423 | -3.85% [-5.85, -1.75] | -3.64% | -4.64% | -3.20% |
| Price>=$5 & ADV20>=$1M | 60d | 1423 | -9.16% [-11.51, -6.62] | -8.88% | -10.73% | -7.48% |
| Price>=$5 & ADV20>=$5M | 5d | 872 | -1.69% [-2.77, -0.54] | -1.11% | -1.90% | -1.57% |
| Price>=$5 & ADV20>=$5M | 20d | 872 | -4.63% [-6.66, -2.51] | -3.90% | -4.98% | -3.84% |
| Price>=$5 & ADV20>=$5M | 60d | 872 | -9.34% [-11.96, -6.80] | -7.93% | -9.85% | -7.56% |
| Repeat filer (>=3 prior) | 5d | 697 | +0.94% [-0.06, +1.98] | +0.04% | +0.68% | +1.02% |
| Repeat filer (>=3 prior) | 20d | 697 | +0.97% [-1.19, +3.52] | -0.81% | +0.32% | +1.36% |
| Repeat filer (>=3 prior) | 60d | 697 | -3.43% [-6.05, -0.80] | -3.89% | -4.15% | -1.79% |
| First-time / <3 prior filer | 5d | 2855 | +1.17% [-0.86, +3.78] | -1.30% | -1.04% | +1.30% |
| First-time / <3 prior filer | 20d | 2855 | -0.17% [-3.36, +3.80] | -4.38% | -3.47% | +0.32% |
| First-time / <3 prior filer | 60d | 2855 | -0.84% [-6.31, +5.83] | -11.04% | -7.44% | +0.67% |
| Repeat filer & ADV>=$1M, price>=$5 | 5d | 340 | +0.06% [-0.88, +0.95] | -0.11% | +0.06% | +0.17% |
| Repeat filer & ADV>=$1M, price>=$5 | 20d | 340 | -1.08% [-3.04, +1.11] | -1.35% | -1.55% | -0.65% |
| Repeat filer & ADV>=$1M, price>=$5 | 60d | 340 | -3.79% [-6.87, -0.51] | -3.33% | -4.55% | -2.24% |
| Non-SPAC | 5d | 3478 | +1.16% [-0.47, +3.40] | -0.95% | -0.70% | +1.28% |
| Non-SPAC | 20d | 3478 | +0.07% [-2.59, +3.50] | -3.72% | -2.84% | +0.54% |
| Non-SPAC | 60d | 3478 | -1.26% [-5.84, +4.83] | -9.71% | -7.10% | +0.27% |
| Non-SPAC & ADV>=$1M, price>=$5 | 5d | 1401 | -1.85% [-2.67, -0.96] | -1.01% | -2.00% | -1.69% |
| Non-SPAC & ADV>=$1M, price>=$5 | 20d | 1401 | -3.91% [-5.95, -1.83] | -3.78% | -4.70% | -3.25% |
| Non-SPAC & ADV>=$1M, price>=$5 | 60d | 1401 | -9.23% [-11.84, -6.77] | -8.99% | -10.83% | -7.52% |
| SPAC only (diagnostic) | 5d | 74 | -0.59% [-1.40, +0.30] | -0.30% | -0.63% | -0.75% |
| SPAC only (diagnostic) | 20d | 74 | -0.72% [-2.70, +1.30] | -0.58% | -0.79% | -0.44% |
| SPAC only (diagnostic) | 60d | 74 | -5.22% [-9.05, -1.79] | -1.37% | -4.99% | -3.80% |

N counts priced events after the duplicate and non-equity filters. The best raw one-sided p-value in the family is 0.039 (repeat filer, 5d, +0.94%, CI spans zero), which gives BH q = 0.95. Every other q is >= 0.95.

By OOS year, the liquid (B) 20-day excess vs SPY is 2021 -3.60%, 2022 +1.29%, 2023 -3.13%, 2024 -3.69%, 2025 -7.85%, 2026 -5.33%.

### IS 2018-2020, causal entry, excess vs SPY

| Sleeve | Hold | N | Excess vs SPY [95% month-cluster CI] | Median | Winsor 1/99 | Excess vs IWM |
|---|---|---|---|---|---|---|
| All initial 13D | 5d | 1217 | +2.84% [-0.56, +9.37] | -0.33% | +0.01% | +2.88% |
| All initial 13D | 20d | 1217 | +6.31% [+0.71, +15.83] | -0.75% | +1.41% | +6.17% |
| All initial 13D | 60d | 1217 | +10.37% [+1.24, +21.95] | -2.68% | +4.95% | +9.44% |
| Price>=$5 & ADV20>=$1M | 5d | 482 | +0.60% [-0.28, +1.52] | +0.01% | +0.44% | +0.67% |
| Price>=$5 & ADV20>=$1M | 20d | 482 | +1.40% [-0.82, +3.72] | +0.44% | +1.05% | +1.30% |
| Price>=$5 & ADV20>=$1M | 60d | 482 | +2.83% [-1.50, +7.88] | -1.19% | +2.47% | +2.03% |
| Price>=$5 & ADV20>=$5M | 5d | 294 | +0.21% [-0.90, +1.59] | -0.17% | -0.02% | +0.20% |
| Price>=$5 & ADV20>=$5M | 20d | 294 | +1.89% [-0.65, +4.65] | +1.10% | +1.77% | +1.77% |
| Price>=$5 & ADV20>=$5M | 60d | 294 | +3.13% [-1.77, +8.17] | -1.05% | +2.73% | +2.20% |
| Repeat filer (>=3 prior) | 5d | 158 | +1.09% [-0.88, +2.82] | +0.38% | +1.12% | +1.11% |
| Repeat filer (>=3 prior) | 20d | 158 | +2.55% [-1.20, +5.80] | +0.50% | +2.21% | +1.92% |
| Repeat filer (>=3 prior) | 60d | 158 | +5.75% [-1.16, +12.23] | +0.72% | +5.61% | +3.30% |
| First-time / <3 prior filer | 5d | 1059 | +3.11% [-0.84, +10.40] | -0.52% | -0.15% | +3.14% |
| First-time / <3 prior filer | 20d | 1059 | +6.87% [+0.52, +17.59] | -1.16% | +1.25% | +6.81% |
| First-time / <3 prior filer | 60d | 1059 | +11.06% [+0.51, +23.77] | -3.63% | +5.63% | +10.35% |
| Repeat filer & ADV>=$1M, price>=$5 | 5d | 83 | +0.10% [-1.04, +1.43] | +0.43% | -0.07% | +0.14% |
| Repeat filer & ADV>=$1M, price>=$5 | 20d | 83 | +3.07% [-0.59, +7.05] | +0.37% | +2.33% | +2.54% |
| Repeat filer & ADV>=$1M, price>=$5 | 60d | 83 | +2.17% [-4.72, +9.27] | -2.20% | +2.28% | +0.54% |
| Non-SPAC | 5d | 1210 | +2.86% [-0.60, +9.08] | -0.33% | +0.01% | +2.89% |
| Non-SPAC | 20d | 1210 | +6.25% [+0.57, +15.59] | -0.82% | +1.31% | +6.12% |
| Non-SPAC | 60d | 1210 | +10.44% [+0.96, +22.37] | -2.67% | +5.00% | +9.53% |
| Non-SPAC & ADV>=$1M, price>=$5 | 5d | 479 | +0.60% [-0.23, +1.60] | -0.02% | +0.45% | +0.68% |
| Non-SPAC & ADV>=$1M, price>=$5 | 20d | 479 | +1.40% [-0.85, +3.72] | +0.40% | +1.06% | +1.32% |
| Non-SPAC & ADV>=$1M, price>=$5 | 60d | 479 | +2.82% [-1.69, +7.78] | -1.16% | +2.45% | +2.02% |

IS looked mildly positive, but only in the mean. The all-initial IS medians were already negative, and IS price coverage is only 41%, so IS is the most survivorship-biased slice. OOS reversed the liquid sleeves outright.

### Delayed entries, OOS

| Sleeve | Entry | 5d | 20d | 60d |
|---|---|---|---|---|
| All initial 13D | t+1 close | +1.21% [-0.52, +3.34], med -0.99% | +2.17% [-2.67, +10.02], med -3.46% | +3.58% [-5.59, +17.99], med -9.07% |
| All initial 13D | t+2 open | +5.09% [-0.01, +12.24], med -0.91% | +11.57% [-2.03, +35.60], med -3.59% | +22.28% [-4.25, +71.17], med -9.21% |
| Price>=$5 & ADV20>=$1M | t+1 close | -1.45% [-2.35, -0.45], med -1.04% | -3.74% [-5.70, -1.60], med -3.30% | -9.07% [-11.57, -6.47], med -8.10% |
| Price>=$5 & ADV20>=$1M | t+2 open | -1.51% [-2.37, -0.69], med -0.91% | -3.77% [-5.64, -1.66], med -3.37% | -9.04% [-11.51, -6.46], med -8.26% |
| Price>=$5 & ADV20>=$5M | t+1 close | -1.09% [-2.26, +0.31], med -1.07% | -4.35% [-6.35, -2.37], med -3.36% | -9.09% [-11.73, -6.32], med -7.25% |
| Price>=$5 & ADV20>=$5M | t+2 open | -1.29% [-2.44, -0.22], med -0.91% | -4.47% [-6.33, -2.44], med -3.52% | -9.11% [-11.72, -6.40], med -7.73% |
| Repeat filer (>=3 prior) | t+1 close | +0.25% [-0.53, +1.08], med -0.36% | +0.52% [-1.64, +3.15], med -1.11% | -3.62% [-6.60, -0.69], med -4.19% |
| Repeat filer (>=3 prior) | t+2 open | +0.34% [-0.49, +1.24], med -0.24% | +0.63% [-1.54, +3.38], med -0.98% | -3.53% [-6.47, -0.39], med -4.12% |
| Repeat filer & ADV>=$1M, price>=$5 | t+1 close | -0.35% [-1.14, +0.50], med -0.33% | -1.50% [-3.52, +0.51], med -1.41% | -3.71% [-7.22, +0.23], med -3.79% |
| Repeat filer & ADV>=$1M, price>=$5 | t+2 open | -0.30% [-1.07, +0.53], med -0.28% | -1.43% [-3.52, +0.70], med -1.34% | -3.51% [-7.13, +0.71], med -3.72% |
| Non-SPAC & ADV>=$1M, price>=$5 | t+1 close | -1.46% [-2.42, -0.47], med -1.07% | -3.78% [-5.66, -1.74], med -3.43% | -9.15% [-11.64, -6.57], med -8.38% |
| Non-SPAC & ADV>=$1M, price>=$5 | t+2 open | -1.52% [-2.37, -0.66], med -0.92% | -3.81% [-5.67, -1.76], med -3.50% | -9.12% [-11.64, -6.56], med -8.39% |

Waiting longer does not help. The large t+2 open means in the unfiltered sleeves come with negative medians and CIs that span zero. They are the same penny-stock tail.

### Where the filing reaction goes (diagnostic)

The excess move from the prior close to the causal entry open is +1.30% [+0.81, +1.88] OOS for all initial 13Ds and +1.29% [+0.71, +1.92] for the liquid sleeve. For non-pre-open filings this move happens before anyone can trade on the filing. It is the classic announcement jump, and it is gone by the first tradable bar. Liquid targets then drift down relative to SPY.

## Calendar-time portfolios

Rules: equal weight across active names, 10% single-name cap, idle cash in DGS3MO, daily rebalance to target weights, costs on turnover. Open entries earn open-to-close on the entry day. Close entries start the next session. Sharpe is excess of T-bills. The Sharpe difference vs SPY uses a 21-day block bootstrap (2,000 draws).

OOS 2021-01-04 to 2026-12-24, causal entry, 15 bps/side. SPY over the same window: CAGR 13.7%, Sharpe 0.64, MaxDD -24.5%. SPY by year: 2021 +28.7%, 2022 -18.2%, 2023 +26.2%, 2024 +24.9%, 2025 +17.7%, 2026 +9.8%.

| Sleeve | Hold | CAGR | Sharpe | Sharpe - SPY [95% CI] | MaxDD | 30 bps CAGR / Sharpe | Avg invested | CAGR ex top-10 days | Yearly 2021..2026 |
|---|---|---|---|---|---|---|---|---|---|
| All initial 13D | 5d | +101.6% | 0.81 | +0.17 [-0.55, +0.92] | -61.0% | +71.5% / 0.70 | 0.91 | -14.9% | +18.8 -26.9 +34.3 +541.0 +640.4 +17.9 |
| All initial 13D | 20d | +81.8% | 1.12 | +0.49 [-0.17, +1.16] | -47.2% | +72.7% / 1.04 | 1.00 | +13.7% | +57.9 -2.6 +27.3 +128.8 +284.4 +105.0 |
| All initial 13D | 60d | +96.9% | 1.49 | +0.86 [+0.25, +1.48] | -41.0% | +93.5% / 1.46 | 1.00 | +30.8% | +41.1 +62.2 +32.8 +122.7 +438.5 +55.6 |
| Price>=$5 & ADV20>=$1M | 5d | -34.8% | -1.49 | -2.13 [-3.06, -1.23] | -94.5% | -39.3% / -1.74 | 0.47 | -45.8% | +21.2 -49.3 -13.4 -16.0 -56.5 -59.8 |
| Price>=$5 & ADV20>=$1M | 20d | -35.6% | -1.21 | -1.85 [-2.64, -1.13] | -94.6% | -39.1% / -1.38 | 0.99 | -45.2% | -0.2 -31.6 -3.9 -34.4 -59.3 -58.4 |
| Price>=$5 & ADV20>=$1M | 60d | -23.0% | -0.98 | -1.62 [-2.29, -1.05] | -85.2% | -24.5% / -1.05 | 1.00 | -30.1% | +3.1 -40.8 -1.2 -14.0 -36.2 -36.2 |
| Price>=$5 & ADV20>=$5M | 5d | -22.0% | -1.16 | -1.80 [-2.95, -0.78] | -83.0% | -25.3% / -1.36 | 0.29 | -33.1% | +18.2 -16.0 +0.0 -3.9 -47.4 -54.6 |
| Price>=$5 & ADV20>=$5M | 20d | -35.7% | -1.23 | -1.87 [-2.64, -1.12] | -94.2% | -38.5% / -1.36 | 0.88 | -45.2% | -6.6 -38.6 +15.0 -23.6 -58.0 -66.0 |
| Price>=$5 & ADV20>=$5M | 60d | -19.6% | -0.75 | -1.38 [-2.05, -0.77] | -80.8% | -21.2% / -0.82 | 1.00 | -27.5% | +5.9 -41.2 +13.3 -6.8 -38.2 -32.8 |
| Repeat filer (>=3 prior) | 5d | +12.5% | 0.68 | +0.04 [-0.92, +1.04] | -18.8% | +8.7% / 0.43 | 0.23 | +3.4% | +5.3 +0.9 +4.1 +17.2 +32.8 +17.5 |
| Repeat filer (>=3 prior) | 20d | +17.3% | 0.57 | -0.07 [-0.95, +0.71] | -45.7% | | 0.80 | -1.7% | +23.5 -17.5 +5.9 +17.6 +23.6 +64.8 |
| Repeat filer (>=3 prior) | 60d | +5.3% | 0.19 | -0.44 [-1.10, +0.20] | -51.1% | | 1.00 | -5.4% | -1.2 -31.2 +14.3 +19.4 +17.1 +24.9 |
| First-time filer | 5d | +94.9% | 0.74 | +0.10 [-0.65, +0.87] | -64.0% | | 0.81 | -25.3% | -5.7 -29.2 +43.3 +640.9 +634.5 +2.5 |
| First-time filer | 20d | +98.9% | 1.07 | +0.43 [-0.23, +1.14] | -49.3% | | 1.00 | +11.6% | +63.3 +3.4 +36.1 +167.8 +382.1 +102.9 |
| First-time filer | 60d | +121.6% | 1.49 | +0.85 [+0.22, +1.53] | -42.7% | | 1.00 | +35.8% | +50.3 +90.5 +38.9 +170.9 +559.6 +61.3 |
| Repeat filer, liquid | 5d | +3.5% | 0.03 | -0.60 [-1.56, +0.39] | -8.7% | | 0.11 | -0.4% | +5.5 -0.9 -0.4 +11.8 +3.9 +1.4 |
| Repeat filer, liquid | 20d | -1.3% | -0.21 | -0.85 [-1.70, -0.04] | -43.1% | | 0.44 | -8.9% | +20.5 -25.8 -12.1 +0.6 +18.7 -1.7 |
| Repeat filer, liquid | 60d | -3.8% | -0.16 | -0.79 [-1.44, -0.18] | -63.2% | | 0.96 | -12.7% | +16.1 -42.6 -3.3 +1.5 +17.5 +3.1 |
| Non-SPAC | 20d | +82.3% | 1.11 | +0.47 [-0.21, +1.16] | -47.8% | +73.1% / 1.03 | 1.00 | +12.9% | +56.2 -2.2 +23.8 +132.5 +290.4 +108.6 |
| Non-SPAC | 60d | +99.8% | 1.50 | +0.86 [+0.24, +1.51] | -41.1% | +96.4% / 1.46 | 1.00 | +31.4% | +40.9 +66.7 +31.9 +126.3 +463.3 +56.8 |
| Non-SPAC, liquid | 5d | -34.5% | -1.48 | -2.12 [-3.03, -1.14] | -94.5% | -39.0% / -1.72 | 0.46 | -45.6% | +22.7 -49.3 -13.1 -16.0 -56.3 -59.6 |
| Non-SPAC, liquid | 20d | -36.6% | -1.25 | -1.89 [-2.68, -1.17] | -95.0% | -40.1% / -1.41 | 0.99 | -46.1% | -1.7 -30.9 -8.3 -34.5 -60.6 -59.0 |
| Non-SPAC, liquid | 60d | -23.4% | -0.99 | -1.63 [-2.33, -1.07] | -85.8% | -24.9% / -1.06 | 1.00 | -30.5% | +3.4 -41.0 -3.2 -14.3 -36.8 -36.3 |
| SPAC only | 20d | +4.2% | 0.13 | -0.51 [-1.40, +0.27] | -7.0% | | 0.10 | -1.6% | +1.0 -1.5 +14.9 +5.9 +2.9 +2.5 |
| SPAC only | 60d | +0.9% | -0.27 | -0.91 [-1.82, -0.09] | -17.5% | | 0.27 | -5.3% | -2.4 -12.6 +9.3 +7.3 +2.1 +3.1 |

IS 2018-2020 portfolios at 15 bps (SPY CAGR 14.0%, Sharpe 0.62): liquid B 20d CAGR +20.6%, Sharpe 0.68. Liquid C 20d +20.1%, Sharpe 0.71. All initial 20d +165%, Sharpe 1.68, again driven by penny-stock spikes. The liquid IS edge was small and did not survive OOS.

### Why the unfiltered portfolios look spectacular

The portfolio BH check flags the all-initial, first-time and non-SPAC 60-day portfolios (q = 0.048). That result is not tradable:

- The best single portfolio day in the all-initial 5-day book is 2025-08-26, at +306.9%. It comes from ZPTA, a $0.01 stock that printed +4,900% that day. Other top days are ZPTA again (2025-08-28, +1,900%), MGTI at $0.0001 (2024-11-13, +1,000%) and SSM at $0.23 (2024-06-18, +867%).
- Removing the ten best days drops the all-initial 20-day CAGR from 81.8% to 13.7%, equal to SPY. Removing the thirty best days drops the 60-day CAGR from 96.9% to 6.4%.
- The event-study median for all initial 13Ds is negative at every horizon (-0.92%, -3.54%, -9.26%). The 1/99 winsorized means are -0.71%, -2.81% and -7.09%.
- These are sub-$1 OTC-style names with bad ticks and no realistic capacity. Every sleeve restricted to price >= $5 and ADV >= $1M loses heavily.

## Verdict

**NO-GO.**

- Tradable targets (price >= $5, ADV >= $1M or >= $5M) underperform SPY significantly OOS at 5, 20 and 60 days, at the causal open and at the delayed t+1 close and t+2 open entries.
- Their portfolios lose 20-36% a year after costs, with Sharpe differences vs SPY of -1.4 to -2.1 and CIs entirely below zero.
- Repeat-activist filers do slightly better than one-off filers, but not significantly. Once liquidity is required, repeat filers are flat to negative (20d -1.08%, CI [-3.04, +1.11]).
- The unfiltered positive means and portfolio CAGRs come from illiquid penny stocks and bad prints. They disappear in medians, winsorized means and top-day removal.
- No event-study sleeve survives BH FDR (min q = 0.95). Survivorship imputation at -5%/-10%/-20% makes every sleeve worse.

## Limitations and open questions

- 41% of OOS events (47% overall) have no usable price, mostly delisted targets. The imputation is a stress test, not observed returns. Some delistings are acquisitions at a premium, so -20% is harsh, but the liquid sleeves are already negative before imputation.
- Yahoo prices are split-adjusted, so the $5 price screen is imperfect for names that later reverse-split. The dollar-volume screen is the more reliable part.
- Shorting 13D targets is not tested as a strategy. The negative liquid drift is large, but borrow availability and fees on small caps are unknown, and the missing delisted names would matter for a short book in the opposite direction.
- 13D amendments, 13G-to-13D conversions and activist campaign outcomes (board seats, sales) are not tested. Amendments were deliberately not downloaded to stay within the disk budget.

## Reproduction

```
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sec_13d_activist_falsification.py
```

$0 live capital, $0 BigQuery, $0 paid APIs.
