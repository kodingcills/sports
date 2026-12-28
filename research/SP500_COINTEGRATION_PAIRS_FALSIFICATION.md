# S&P 500 Within-Sector Distance and Cointegration Pairs: Falsification

**Verdict: NO-GO.**

None of the 160 pre-registered sleeves clears the joint bar of an OOS excess-Sharpe 95% CI above zero **and** a Benjamini-Hochberg q < 0.05. Eight Engle-Granger sleeves do have an OOS CI above zero under the institutional full short-proceeds rebate, but they are one narrow corner of the grid (quarterly cohorts, formation-window Z, stop-loss on), their smallest BH q is 0.50, and the best of them earns only about **1.5 percentage points a year over T-bills** on committed capital (5.07% CAGR vs 3.51% for T-bills, 2021-2026). Under the small-retail assumption of 0% interest on short proceeds, no sleeve has an OOS CI above zero. Classic GGR distance pairs, including the textbook exit at convergence or at the end of the 6-month window, do not beat T-bills out of sample.

Script: `research/sp500_cointegration_pairs_falsification.py`
Reproduce: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/sp500_cointegration_pairs_falsification.py`

Cost: $0 live capital, $0 BigQuery, $0 paid APIs, zero downloads. Scratch in `data/spl131/` (gitignored).

## Data audit

- Universe: current S&P 500 list cached in `data/spl106/universe.json`, 500 listings, all 500 with cached Yahoo daily OHLCV in `data/spl106/` or `data/spl105/`. Real GICS sectors are present, so no correlation fallback was needed: Industrials 83, Financials 77, Information Technology 76, Health Care 60, Consumer Discretionary 48, Consumer Staples 33, Utilities 30, Real Estate 29, Materials 23, Energy 22, Communication Services 19. The list is already one listing per issuer (GOOGL, FOXA, NWSA only), so no dual-class pair can dominate.
- Calendar: SPY sessions 2015-06-01 to 2026-12-24 (2,911 days), SPY from `data/spl117/yahoo_SPY.json.gz`. DGS3MO from `data/spl117/DGS3MO.csv.gz`, prior-day value, /252.
- No missing closes or opens inside any listing's history. Every `adjclose/close` factor is in (0, 1].
- **Adjusted open check.** Execution uses `adjopen = open * adjclose / close`. On the KDP corporate action of 2018-07-10 the raw close drops from 123.66 to 22.19, but adjusted open is 16.72 against a prior adjusted close of 16.24. On the GEN action of 2020-02-03 the raw close drops from 28.42 to 17.15, while adjusted open is 14.41 against a prior adjusted close of 14.17. The same-day factor keeps adjusted open continuous.
- **DHR spin-off artifact fixed.** Yahoo records the 2016-07-05 Fortive spin-off as a 1319:1000 split in `adjclose` (fake +61%). Pre-spin adjusted history was rescaled, as in earlier S&P 500 studies; after the fix, adjusted open on 2016-07-05 is 64.99 against a prior adjusted close of 65.12.
- Other >50% adjusted moves (AMD 2016, energy March 2020, PCG 2019, GL April 2024 short-seller drop, MRNA August 2026, etc.) are real price moves and were left unchanged.
- **Survivorship.** The universe is the current S&P 500. For dollar-neutral pairs the bias is smaller than for long-only studies, but it is not zero: pairs in which one firm went bankrupt, was acquired, or was dropped from the index are missing, and those are exactly the pairs most likely to diverge and never converge. That omission flatters pairs trading, so it strengthens a NO-GO rather than weakening it. Stocks are eligible for a formation window only if they have a full 252-day history, so recent IPOs enter late. Median eligible names per formation: 480. Median same-sector candidate pairs: about 12,977.

## Design (causal)

- Formation window: trailing 252 trading days `[t-252, t-1]`. Trading window: the next 126 trading days. Cohort starts every 126 trading days (non-overlapping, classic) and every 63 trading days (quarterly, overlapping). The first trading day with a full formation window is **2016-05-31**, so the in-sample period is 2016-05-31 to 2020-12-31. OOS is 2021-01-04 to 2026-12-24. 22 cohorts at step 126, 43 at step 63.
- **GGR distance:** each stock's adjusted close is divided by its value on the first formation day (normalized total-return index starting at 1). Same-sector pairs are ranked by sum of squared deviations. Top-20, Top-50, and Top-50 with disjoint tickers (greedy, no stock reused).
- **Engle-Granger:** on formation log adjusted closes, `y = a + beta x + e`, both directions, keep the direction with the more negative ADF(1) t-statistic, and require `0.5 <= beta <= 2.0`. ADF(1): `delta e_t = rho e_{t-1} + gamma delta e_{t-1} + u_t`, t-stat of rho, computed in vectorized numpy. Top-20 and Top-50 most negative t. Median pairs passing the beta filter: about 7,500. The GGR Top-20 and EG Top-20 overlap by 0-2 pairs per cohort, so the two methods pick different pairs.
- **Spread and Z:** GGR spread = difference of normalized indices, continued from the formation start. EG spread = formation residual `log y - a - beta log x`. Z uses the formation-window mean and std (classic) or a causal rolling 60-day mean and std ending at the signal close.
- **Execution:** signal at close `t`, fill at the **t+1 adjusted open**. The close of the last formation day can open a trade at the first trading open. Entry when `|Z| > 2.0` (also 1.5): short the rich leg, long the cheap leg. GGR legs are dollar-neutral 50/50. EG legs are beta-neutral, `|w_dep| = 1/(1+beta)`, `|w_ind| = beta/(1+beta)`, 100% gross. Exit at the next open after the spread crosses `Z = 0`, after the max hold (20 or 40 trading days), or at the open after the cohort's last close. Stop-loss variant: exit when `|Z| > 4.0`, and do not re-enter until `|Z|` falls back below the entry threshold. Positions are share-based, so weights drift between entry and exit.
- Timing was checked on a sample pair (HAS/TJX, cohort starting 2022-03-02): entries and the zero-crossing exit land on the interval that starts at the next open, the stop fires on the next open after `|Z| > 4`, gross exposure at entry is 1.00, and the short leg is `beta/(1+beta)`.
- **Capital:** committed-capital basis is primary. Every selected pair slot gets `1/K` of capital for the whole trading window, and an idle slot earns DGS3MO. With overlapping quarterly cohorts, all live slots are equal-weighted. Fully-invested basis (capital spread only over open pairs) is also reported.
- **Costs:** 5 bps per side on each leg traded (primary), 10 bps stress. Short borrow 50 bps/yr (primary), 100 bps/yr stress.
- **Financing:** institutional case: all cash, including short proceeds, earns DGS3MO. Small-retail case: short proceeds earn 0%. Sharpe is excess over DGS3MO. 95% CI: 20-day circular block bootstrap, 2,000 draws. One-sided p: bootstrap share of non-positive mean excess. BH across all 160 sleeves, separately for institutional and retail.

Pre-registered grid (160): 5 selections (GGR20, GGR50, GGR50 disjoint, EG20, EG50) x 2 cohort steps (126, 63) x 2 Z normalizations (formation, rolling 60d) x 2 entry thresholds (2.0, 1.5) x 2 max holds (20, 40) x 2 stop settings.

## Results

Benchmarks: T-bills CAGR 3.51% OOS and 1.22% IS. SPY total return 13.93% OOS and 15.70% IS.

Median across sleeves in each family, committed capital, primary costs, institutional rebate unless noted:


| Selection | Step | IS Sharpe (inst) | OOS Sharpe (inst) | OOS Sharpe (retail) | OOS CAGR (inst) | OOS CI>0 count |
|---|---|---|---|---|---|---|
| EG20 | 63 | 0.83 | 0.39 | 0.07 | 4.50% | 4 / 16 |
| EG20 | 126 | 0.79 | -0.07 | -0.32 | 3.23% | 0 / 16 |
| EG50 | 63 | 0.71 | 0.04 | -0.34 | 3.58% | 4 / 16 |
| EG50 | 126 | 0.80 | -0.31 | -0.67 | 2.55% | 0 / 16 |
| GGR20 | 63 | 0.14 | 0.25 | -0.41 | 3.86% | 0 / 16 |
| GGR20 | 126 | 0.39 | 0.24 | -0.29 | 3.90% | 0 / 16 |
| GGR50 | 63 | 0.35 | 0.24 | -0.58 | 3.78% | 0 / 16 |
| GGR50 | 126 | 0.40 | 0.32 | -0.40 | 3.90% | 0 / 16 |
| GGR50disjoint | 63 | 0.69 | 0.16 | -0.62 | 3.69% | 0 / 16 |
| GGR50disjoint | 126 | 0.69 | 0.39 | -0.32 | 4.06% | 0 / 16 |


Across all 160 sleeves the median OOS institutional excess Sharpe is 0.23 and the median OOS retail excess Sharpe is -0.40. 78% of sleeves have a positive OOS institutional Sharpe, but almost all of that is a small excess over T-bills with a CI that spans zero. Smallest BH q: 0.500 institutional, 0.998 retail.

### Classic GGR distance, 6-month cohorts, formation Z, entry |Z| > 2

| Sleeve | IS Sharpe inst | OOS Sharpe inst [95% CI] | OOS CAGR | OOS Sharpe retail | Stress OOS Sharpe inst |
|---|---|---|---|---|---|
| `GGR20|step126|form|z2.0|h20|nostop` | 0.44 | 0.14 [-0.57, 0.95] | 3.77% | -0.37 | 0.07 |
| `GGR20|step126|form|z2.0|h20|stop` | 0.24 | 0.17 [-0.53, 0.90] | 3.70% | -0.32 | 0.10 |
| `GGR20|step126|form|z2.0|h40|nostop` | 0.51 | -0.08 [-0.78, 0.66] | 3.33% | -0.61 | -0.15 |
| `GGR20|step126|form|z2.0|h40|stop` | 0.32 | 0.15 [-0.52, 0.90] | 3.69% | -0.37 | 0.08 |
| `GGR50|step126|form|z2.0|h20|nostop` | 0.43 | 0.49 [-0.26, 1.31] | 4.23% | -0.20 | 0.39 |
| `GGR50|step126|form|z2.0|h20|stop` | 0.06 | 0.43 [-0.30, 1.20] | 3.85% | -0.28 | 0.33 |
| `GGR50|step126|form|z2.0|h40|nostop` | 0.50 | 0.19 [-0.57, 0.94] | 3.79% | -0.53 | 0.09 |
| `GGR50|step126|form|z2.0|h40|stop` | 0.09 | 0.23 [-0.53, 0.96] | 3.70% | -0.50 | 0.13 |
| `GGR50disjoint|step126|form|z2.0|h20|nostop` | 0.62 | 0.35 [-0.38, 1.06] | 4.03% | -0.35 | 0.25 |
| `GGR50disjoint|step126|form|z2.0|h20|stop` | 0.75 | 0.04 [-0.79, 0.81] | 3.54% | -0.58 | -0.05 |
| `GGR50disjoint|step126|form|z2.0|h40|nostop` | 0.60 | 0.27 [-0.46, 0.98] | 3.93% | -0.45 | 0.17 |
| `GGR50disjoint|step126|form|z2.0|h40|stop` | 0.89 | 0.09 [-0.79, 0.90] | 3.59% | -0.58 | -0.00 |


Every classic distance sleeve has an OOS CI spanning zero. The best of them, GGR50 with a 20-day max hold and no stop, has OOS Sharpe 0.49 [-0.26, 1.31] and CAGR 4.23%, about 0.7 points over T-bills, and its retail Sharpe is -0.20.

The pre-registered exits cap holds at 20 or 40 days. Textbook GGR holds until the spread crosses zero or the trading window ends. That version was run as a diagnostic only (not in the BH family):

| Diagnostic sleeve | IS Sharpe inst | OOS Sharpe inst [95% CI] | OOS CAGR inst | OOS Sharpe retail | Gross (0 cost) OOS Sharpe inst | Gross OOS CAGR | Utilization |
|---|---|---|---|---|---|---|---|
| `GGR20|step126|form|z2.0|hold-to-convergence|nostop` | 0.40 | -0.07 [-0.78, 0.64] | 3.34% | -0.63 | 0.01 | 3.50% | 64.00% |
| `GGR20|step126|form|z2.0|hold-to-convergence|stop` | 0.18 | 0.09 [-0.56, 0.78] | 3.62% | -0.45 | 0.17 | 3.71% | 38.20% |
| `GGR20|step63|form|z2.0|hold-to-convergence|nostop` | 0.03 | 0.14 [-0.64, 0.96] | 3.74% | -0.55 | 0.24 | 3.91% | 65.50% |
| `GGR20|step63|form|z2.0|hold-to-convergence|stop` | -0.11 | 0.16 [-0.53, 0.87] | 3.66% | -0.53 | 0.26 | 3.76% | 39.00% |
| `GGR50|step126|form|z2.0|hold-to-convergence|nostop` | 0.39 | 0.21 [-0.52, 1.04] | 3.84% | -0.54 | 0.32 | 4.01% | 65.40% |
| `GGR50|step126|form|z2.0|hold-to-convergence|stop` | -0.05 | 0.22 [-0.53, 0.94] | 3.70% | -0.56 | 0.33 | 3.80% | 38.70% |
| `GGR50|step63|form|z2.0|hold-to-convergence|nostop` | 0.09 | 0.29 [-0.49, 1.15] | 3.88% | -0.59 | 0.41 | 4.06% | 65.50% |
| `GGR50|step63|form|z2.0|hold-to-convergence|stop` | -0.03 | 0.26 [-0.55, 1.06] | 3.69% | -0.68 | 0.39 | 3.80% | 39.30% |
| `GGR50disjoint|step126|form|z2.0|hold-to-convergence|nostop` | 0.43 | 0.22 [-0.52, 0.94] | 3.87% | -0.52 | 0.33 | 4.06% | 69.10% |
| `GGR50disjoint|step126|form|z2.0|hold-to-convergence|stop` | 0.65 | 0.08 [-0.72, 0.84] | 3.57% | -0.62 | 0.18 | 3.67% | 37.00% |
| `GGR50disjoint|step63|form|z2.0|hold-to-convergence|nostop` | 0.40 | 0.25 [-0.56, 1.05] | 3.85% | -0.64 | 0.38 | 4.03% | 68.90% |
| `GGR50disjoint|step63|form|z2.0|hold-to-convergence|stop` | 0.65 | 0.11 [-0.71, 0.89] | 3.59% | -0.76 | 0.23 | 3.69% | 37.70% |
| `EG20|step126|form|z2.0|hold-to-convergence|nostop` | 0.74 | -0.44 [-1.13, 0.28] | 1.35% | -0.72 | -0.40 | 1.54% | 70.50% |
| `EG20|step126|form|z2.0|hold-to-convergence|stop` | 0.21 | 0.53 [-0.26, 1.32] | 4.75% | 0.30 | 0.57 | 4.84% | 32.60% |
| `EG20|step63|form|z2.0|hold-to-convergence|nostop` | 0.72 | 0.03 [-0.65, 0.67] | 3.54% | -0.34 | 0.08 | 3.72% | 68.50% |
| `EG20|step63|form|z2.0|hold-to-convergence|stop` | 0.32 | 0.89 [0.15, 1.61] | 5.26% | 0.59 | 0.93 | 5.35% | 34.70% |
| `EG50|step126|form|z2.0|hold-to-convergence|nostop` | 0.59 | -0.53 [-0.99, 0.23] | -1.22% | -0.69 | -0.51 | -1.31% | 69.60% |
| `EG50|step126|form|z2.0|hold-to-convergence|stop` | 0.52 | 0.43 [-0.45, 1.26] | 4.24% | 0.09 | 0.48 | 4.32% | 33.50% |
| `EG50|step63|form|z2.0|hold-to-convergence|nostop` | 0.45 | -0.32 [-0.88, 0.58] | 1.83% | -0.58 | -0.29 | 1.88% | 67.80% |
| `EG50|step63|form|z2.0|hold-to-convergence|stop` | 0.44 | 0.90 [0.18, 1.67] | 4.81% | 0.50 | 0.96 | 4.90% | 34.10% |


With the textbook exit, distance pairs earn 3.3-3.9% a year OOS against 3.51% for T-bills, and every retail Sharpe is below -0.45. Even at zero cost the best distance diagnostic has gross OOS CAGR 4.06%. The distance anomaly is not there in 2021-2026 S&P 500 sectors after next-open execution.

### The eight sleeves with an OOS CI above zero

All eight are Engle-Granger, quarterly cohorts, formation-window Z, stop-loss on. Best: `EG20|step63|form|z2.0|h20|stop`.

| Item | IS 2016-05-31 to 2020-12-31 | OOS 2021-01-04 to 2026-12-24 |
|---|---|---|
| CAGR, institutional, committed | 1.85% | 5.07% |
| CAGR, retail, committed | - | 4.56% |
| Vol | 1.58% | 1.71% |
| Excess Sharpe, institutional | 0.40 | 0.89 [0.13, 1.65] |
| Excess Sharpe, retail | 0.28 | 0.60, CI spans 0 (p = 0.063) |
| Max drawdown | -2.0% | -1.7% |
| Correlation to SPY | 0.09 | 0.08 |
| Average capital utilization | 30.9% | 29.9% |
| Average live slots | 38.9 | 40 |
| Annual turnover (traded notional / equity) | 12.2x | 10.9x |
| Fully-invested basis, institutional | CAGR 2.89%, Sharpe 0.31 | CAGR 7.62%, Sharpe 0.68, vol 6.03%, MaxDD -6.3% |

OOS calendar-year total returns, institutional committed: 2021 +1.51%, 2022 +5.40%, 2023 +5.74%, 2024 +6.53%, 2025 +7.76%, 2026 +3.43% (through Dec 24). Average DGS3MO by year: 2021 0.04%, 2022 2.09%, 2023 5.28%, 2024 5.18%, 2025 4.21%, 2026 3.91%. So 2023-2026 returns are close to T-bills: the institutional excess is roughly +0.5, +1.4 and +3.5 points in 2023, 2024 and 2025, and about -0.5 points in 2026. In-sample years: 2016 (from May 31) +2.18%, 2017 +0.08%, 2018 +0.79%, 2019 +2.41%, 2020 +3.06%, against average T-bill rates of 0.32%, 0.95%, 1.97%, 2.11% and 0.36%. 2017 and 2018 lagged T-bills.

Why the Sharpe looks high while the money is small: committed capital is only about 30% deployed, so volatility is 1.7%. On a fully-invested basis the same trades return 7.62% with 6.0% vol, Sharpe 0.68. The excess over T-bills on committed capital is about 1.5 points a year.

The same EG pairs without the stop lose the result: `EG20|step63|form|z2.0|h20|nostop` OOS institutional Sharpe 0.18 [-0.60, 0.89], CAGR 4.00%. The stop cuts utilization from 58% to 30% and cuts the divergent trades that do not revert. With 6-month cohorts the same EG20 stop sleeve has OOS Sharpe 0.46 with a CI spanning zero. So the positive CI depends on the stop, the quarterly refresh, and the formation Z together.

### Robustness of those eight sleeves

The gate for robustness was CI > 0 and q < 0.05. No sleeve met it, but the eight CI-positive sleeves were checked anyway. Bootstrap CIs here use a separate seed, so they differ slightly from the main table.

| Sleeve | Inst OOS Sharpe [CI] | Retail OOS Sharpe [CI] | t+1 close inst | t+1 close retail | Stress 10bps + 100bp borrow, retail | Drop top-3 pairs, inst | Top-3 share of OOS excess |
|---|---|---|---|---|---|---|---|
| `EG20|step63|form|z2.0|h20|stop` | 0.89 [0.12, 1.62] | 0.60 [-0.11, 1.34] | 1.08 [0.32, 1.83] | 0.79 [0.04, 1.50] | 0.56 [-0.21, 1.27] | 0.66 [-0.09, 1.38] | 24.60% |
| `EG20|step63|form|z2.0|h40|stop` | 0.85 [0.09, 1.61] | 0.56 [-0.18, 1.30] | 1.06 [0.31, 1.81] | 0.76 [0.02, 1.51] | 0.52 [-0.21, 1.26] | 0.66 [-0.08, 1.39] | 22.30% |
| `EG20|step63|form|z1.5|h20|stop` | 0.79 [0.01, 1.54] | 0.47 [-0.29, 1.23] | 0.85 [0.06, 1.64] | 0.52 [-0.24, 1.31] | 0.42 [-0.36, 1.21] | 0.57 [-0.16, 1.36] | 28.40% |
| `EG20|step63|form|z1.5|h40|stop` | 0.75 [-0.02, 1.50] | 0.42 [-0.37, 1.23] | 0.93 [0.13, 1.77] | 0.59 [-0.24, 1.39] | 0.37 [-0.41, 1.12] | 0.56 [-0.23, 1.34] | 26.60% |
| `EG50|step63|form|z2.0|h20|stop` | 0.88 [0.11, 1.65] | 0.49 [-0.27, 1.25] | 0.84 [0.03, 1.61] | 0.44 [-0.36, 1.25] | 0.43 [-0.35, 1.23] | 0.73 [-0.04, 1.53] | 18.40% |
| `EG50|step63|form|z2.0|h40|stop` | 0.88 [0.10, 1.60] | 0.48 [-0.30, 1.21] | 0.94 [0.22, 1.69] | 0.53 [-0.25, 1.28] | 0.42 [-0.37, 1.19] | 0.74 [-0.01, 1.48] | 17.20% |
| `EG50|step63|form|z1.5|h20|stop` | 0.77 [-0.01, 1.53] | 0.35 [-0.42, 1.13] | 0.80 [0.06, 1.58] | 0.37 [-0.46, 1.15] | 0.29 [-0.50, 1.09] | 0.62 [-0.17, 1.38] | 20.50% |
| `EG50|step63|form|z1.5|h40|stop` | 0.75 [-0.02, 1.50] | 0.33 [-0.50, 1.08] | 0.80 [-0.03, 1.58] | 0.36 [-0.43, 1.20] | 0.26 [-0.53, 1.04] | 0.60 [-0.17, 1.40] | 20.50% |


- **Delayed execution (signal at close t, fill at close t+1):** the institutional result survives and is slightly higher for the best sleeve (1.08). It is not a bid-ask-bounce artifact of the next open.
- **Retail rebate:** every retail CI spans zero at primary costs. The best retail Sharpe is 0.60 [-0.11, 1.34]. At 10 bps/side and 100 bps borrow, retail stays insignificant.
- **Drop top-3 contributing pairs:** the best sleeve falls to 0.66 and its CI crosses zero. Top contributors repeatedly include pairs with LUV (CMI/LUV, PNR/LUV, PWR/LUV). Top-3 share of summed OOS slot excess is 17-28%. Only 222 of 754 distinct EG20 pair identities had positive OOS excess contribution.
- **IS vs OOS:** IS institutional Sharpe of the best sleeve is 0.40, and IS CAGR 1.85% vs T-bills 1.22%. The OOS window is the stronger one. An edge that is weak in-sample and appears only in one corner of the OOS grid is not a stable result, and the IS excess Sharpe CI was not distinguishable from zero in the gross diagnostic (IS gross Sharpe 0.45 [-0.48, 1.28]).

### Decision

**NO-GO.** The joint pre-registered criterion fails. The only CI-positive corner is small in dollars (about 1.5 points a year over T-bills on committed capital), fails BH (q = 0.50), fails the retail short-proceeds case, loses its CI when the top three pairs are removed, and is weaker in-sample. Classic within-sector distance pairs do not beat cash out of sample, before or after the textbook exit is restored.

## Unanswered questions

- Point-in-time S&P 500 membership, including delisted and acquired names. Survivorship removes broken pairs and flatters the strategy, so it cannot rescue the NO-GO.
- Intraday or bid-ask effects beyond daily opens. The t+1 close check argues against a next-open bounce explanation for the EG corner.
- Whether a pairs book sized on fully-invested capital, with leverage, changes the dollar outcome. Fully-invested OOS CAGR of the best sleeve is 7.62% with 6.0% vol, still only about 4 points over T-bills, and it inherits the same multiple-testing and concentration problems.
- Historical borrow availability on the short legs. Not modeled beyond 50-100 bps/yr; failures would only hurt.

## Tests left

- This family is closed. Retuning the stop, cohort step, or Z window on the same 2021-2026 sample would be overfitting the corner that already failed BH.
- A point-in-time membership panel is not on disk, and survivorship bias runs in favor of pairs trading, so it is not a path to a GO.

## Appendix: all 160 pre-registered sleeves

Committed capital, primary costs. Sorted by OOS institutional excess Sharpe.

| Sleeve | IS Sharpe inst | IS CAGR | OOS Sharpe inst [95% CI] | OOS p | BH q | OOS CAGR | OOS vol | OOS MaxDD | Corr SPY | Util | OOS Sharpe retail | Retail q |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `EG20|step63|form|z2.0|h20|stop` | 0.40 | 1.85% | 0.89 [0.13, 1.65] | 0.011 | 0.500 | 5.07% | 1.71% | -1.67% | 0.08 | 29.87% | 0.60 | 0.998 |
| `EG50|step63|form|z2.0|h20|stop` | 0.54 | 1.83% | 0.88 [0.08, 1.62] | 0.014 | 0.500 | 4.66% | 1.27% | -1.11% | 0.10 | 29.27% | 0.49 | 0.998 |
| `EG50|step63|form|z2.0|h40|stop` | 0.49 | 1.80% | 0.88 [0.11, 1.62] | 0.013 | 0.500 | 4.73% | 1.36% | -1.12% | 0.10 | 32.21% | 0.48 | 0.998 |
| `EG20|step63|form|z2.0|h40|stop` | 0.42 | 1.90% | 0.85 [0.12, 1.54] | 0.012 | 0.500 | 5.12% | 1.83% | -1.63% | 0.07 | 32.86% | 0.56 | 0.998 |
| `EG20|step63|form|z1.5|h20|stop` | 0.04 | 1.29% | 0.79 [0.01, 1.58] | 0.025 | 0.500 | 5.15% | 2.01% | -1.36% | 0.07 | 39.04% | 0.47 | 0.998 |
| `EG50|step63|form|z1.5|h20|stop` | 0.44 | 1.80% | 0.77 [0.02, 1.53] | 0.023 | 0.500 | 4.73% | 1.56% | -1.35% | 0.10 | 38.19% | 0.35 | 0.998 |
| `EG50|step63|form|z1.5|h40|stop` | 0.49 | 1.89% | 0.75 [0.01, 1.49] | 0.024 | 0.500 | 4.76% | 1.62% | -1.34% | 0.08 | 40.97% | 0.33 | 0.998 |
| `EG20|step63|form|z1.5|h40|stop` | 0.16 | 1.50% | 0.75 [0.02, 1.51] | 0.023 | 0.500 | 5.13% | 2.10% | -1.58% | 0.06 | 41.65% | 0.42 | 0.998 |
| `GGR50disjoint|step126|roll60|z2.0|h20|nostop` | 0.50 | 2.16% | 0.60 [-0.08, 1.23] | 0.037 | 0.509 | 4.20% | 1.13% | -1.03% | 0.15 | 37.93% | 0.02 | 0.998 |
| `GGR50disjoint|step126|roll60|z1.5|h20|nostop` | 0.76 | 2.82% | 0.55 [-0.19, 1.25] | 0.075 | 0.509 | 4.31% | 1.44% | -1.15% | 0.14 | 56.65% | -0.13 | 0.998 |
| `GGR50disjoint|step126|roll60|z1.5|h20|stop` | 0.84 | 2.62% | 0.52 [-0.18, 1.19] | 0.075 | 0.509 | 4.25% | 1.38% | -1.07% | 0.14 | 54.62% | -0.16 | 0.998 |
| `GGR50disjoint|step126|roll60|z2.0|h20|stop` | 0.40 | 1.80% | 0.52 [-0.14, 1.22] | 0.065 | 0.509 | 4.09% | 1.09% | -0.92% | 0.15 | 36.36% | -0.05 | 0.998 |
| `EG20|step126|form|z1.5|h40|stop` | 0.26 | 1.83% | 0.49 [-0.25, 1.25] | 0.109 | 0.509 | 4.78% | 2.54% | -2.32% | 0.04 | 39.44% | 0.24 | 0.998 |
| `EG20|step126|form|z2.0|h40|stop` | 0.27 | 1.81% | 0.49 [-0.29, 1.27] | 0.098 | 0.509 | 4.64% | 2.25% | -2.48% | 0.04 | 30.78% | 0.27 | 0.998 |
| `GGR50|step126|form|z2.0|h20|nostop` | 0.43 | 2.05% | 0.49 [-0.26, 1.31] | 0.124 | 0.509 | 4.23% | 1.44% | -1.57% | 0.09 | 56.22% | -0.20 | 0.998 |
| `GGR50disjoint|step126|roll60|z2.0|h40|nostop` | 0.57 | 2.36% | 0.48 [-0.22, 1.14] | 0.087 | 0.509 | 4.16% | 1.34% | -1.47% | 0.13 | 49.02% | -0.16 | 0.998 |
| `GGR20|step126|roll60|z2.0|h20|stop` | 0.29 | 1.68% | 0.48 [-0.28, 1.33] | 0.112 | 0.509 | 4.20% | 1.42% | -1.29% | 0.06 | 36.72% | 0.03 | 0.998 |
| `GGR50|step63|form|z2.0|h20|nostop` | 0.19 | 1.55% | 0.47 [-0.39, 1.31] | 0.132 | 0.509 | 4.09% | 1.20% | -1.10% | 0.07 | 55.55% | -0.33 | 0.998 |
| `EG20|step126|form|z2.0|h20|stop` | 0.20 | 1.63% | 0.46 [-0.35, 1.24] | 0.120 | 0.509 | 4.50% | 2.12% | -2.01% | 0.05 | 27.84% | 0.25 | 0.998 |
| `GGR50disjoint|step126|roll60|z2.0|h40|stop` | 0.65 | 2.25% | 0.46 [-0.20, 1.15] | 0.096 | 0.509 | 4.10% | 1.29% | -1.46% | 0.13 | 46.72% | -0.17 | 0.998 |
| `EG50|step126|form|z2.0|h40|stop` | 0.56 | 1.99% | 0.44 [-0.41, 1.28] | 0.150 | 0.509 | 4.24% | 1.63% | -1.51% | 0.05 | 31.99% | 0.11 | 0.998 |
| `GGR50disjoint|step126|roll60|z1.5|h40|nostop` | 0.74 | 2.83% | 0.43 [-0.30, 1.14] | 0.124 | 0.509 | 4.19% | 1.56% | -1.78% | 0.13 | 64.36% | -0.29 | 0.998 |
| `GGR50disjoint|step126|roll60|z1.5|h40|stop` | 0.86 | 2.70% | 0.43 [-0.33, 1.18] | 0.125 | 0.509 | 4.17% | 1.50% | -1.59% | 0.13 | 62.05% | -0.28 | 0.998 |
| `GGR50|step126|form|z2.0|h20|stop` | 0.06 | 1.27% | 0.43 [-0.30, 1.20] | 0.116 | 0.509 | 3.85% | 0.80% | -0.57% | 0.06 | 32.41% | -0.28 | 0.998 |
| `GGR50|step126|roll60|z1.5|h20|stop` | 0.35 | 1.75% | 0.42 [-0.26, 1.12] | 0.127 | 0.509 | 4.08% | 1.34% | -1.20% | 0.06 | 54.07% | -0.27 | 0.998 |
| `GGR50|step126|roll60|z2.0|h20|stop` | 0.44 | 1.79% | 0.41 [-0.29, 1.16] | 0.138 | 0.509 | 3.96% | 1.08% | -0.92% | 0.09 | 36.52% | -0.18 | 0.998 |
| `EG20|step63|roll60|z1.5|h20|nostop` | 0.83 | 4.15% | 0.41 [-0.27, 1.10] | 0.117 | 0.509 | 4.74% | 3.02% | -3.27% | 0.16 | 56.40% | 0.08 | 0.998 |
| `EG20|step63|roll60|z1.5|h20|stop` | 0.96 | 4.08% | 0.41 [-0.27, 1.11] | 0.126 | 0.509 | 4.68% | 2.88% | -2.83% | 0.17 | 54.04% | 0.08 | 0.998 |
| `EG20|step63|roll60|z2.0|h20|nostop` | 0.87 | 4.06% | 0.41 [-0.31, 1.09] | 0.142 | 0.509 | 4.49% | 2.41% | -2.35% | 0.14 | 38.26% | 0.13 | 0.998 |
| `EG20|step63|roll60|z2.0|h40|nostop` | 0.87 | 4.18% | 0.41 [-0.36, 1.17] | 0.152 | 0.509 | 4.67% | 2.87% | -3.55% | 0.11 | 49.84% | 0.10 | 0.998 |
| `GGR50|step63|form|z2.0|h20|stop` | 0.17 | 1.34% | 0.40 [-0.40, 1.16] | 0.177 | 0.509 | 3.78% | 0.68% | -0.74% | 0.06 | 32.46% | -0.43 | 0.998 |
| `GGR50disjoint|step63|form|z2.0|h20|nostop` | 0.55 | 2.46% | 0.38 [-0.37, 1.15] | 0.161 | 0.509 | 3.99% | 1.24% | -1.14% | 0.09 | 59.06% | -0.45 | 0.998 |
| `GGR20|step63|form|z1.5|h20|nostop` | 0.14 | 1.49% | 0.38 [-0.45, 1.26] | 0.185 | 0.509 | 4.14% | 1.64% | -2.20% | 0.09 | 67.62% | -0.34 | 0.998 |
| `GGR50|step126|form|z1.5|h40|stop` | 0.17 | 1.37% | 0.38 [-0.32, 1.08] | 0.148 | 0.509 | 3.87% | 0.95% | -0.62% | 0.06 | 46.25% | -0.45 | 0.998 |
| `GGR20|step126|roll60|z2.0|h40|stop` | 0.20 | 1.56% | 0.38 [-0.36, 1.17] | 0.166 | 0.509 | 4.12% | 1.62% | -1.67% | 0.05 | 45.93% | -0.11 | 0.998 |
| `EG20|step126|form|z1.5|h20|stop` | 0.10 | 1.43% | 0.37 [-0.31, 1.05] | 0.147 | 0.509 | 4.43% | 2.45% | -2.10% | 0.04 | 37.00% | 0.12 | 0.998 |
| `GGR50|step126|roll60|z1.5|h20|nostop` | 0.40 | 1.96% | 0.37 [-0.37, 1.13] | 0.169 | 0.509 | 4.06% | 1.47% | -1.52% | 0.06 | 56.04% | -0.29 | 0.998 |
| `GGR50disjoint|step63|form|z1.5|h20|nostop` | 0.56 | 2.51% | 0.37 [-0.41, 1.17] | 0.184 | 0.509 | 4.00% | 1.31% | -1.36% | 0.10 | 69.64% | -0.55 | 0.998 |
| `EG20|step63|roll60|z2.0|h40|stop` | 1.18 | 4.68% | 0.37 [-0.40, 1.15] | 0.179 | 0.509 | 4.50% | 2.73% | -3.19% | 0.12 | 46.92% | 0.07 | 0.998 |
| `GGR50|step126|roll60|z1.5|h40|stop` | 0.32 | 1.72% | 0.36 [-0.28, 1.01] | 0.142 | 0.509 | 4.04% | 1.43% | -1.12% | 0.05 | 61.16% | -0.37 | 0.998 |
| `GGR20|step126|roll60|z1.5|h20|stop` | 0.43 | 2.03% | 0.36 [-0.39, 1.11] | 0.169 | 0.509 | 4.13% | 1.72% | -1.64% | 0.07 | 54.64% | -0.18 | 0.998 |
| `GGR20|step63|roll60|z2.0|h20|stop` | -0.15 | 1.00% | 0.35 [-0.50, 1.12] | 0.226 | 0.509 | 3.92% | 1.19% | -1.26% | 0.07 | 36.55% | -0.19 | 0.998 |
| `GGR50disjoint|step126|form|z2.0|h20|nostop` | 0.62 | 2.68% | 0.35 [-0.38, 1.06] | 0.181 | 0.509 | 4.03% | 1.50% | -1.57% | 0.10 | 59.72% | -0.35 | 0.998 |
| `GGR20|step126|roll60|z1.5|h40|stop` | 0.34 | 1.87% | 0.34 [-0.36, 1.07] | 0.170 | 0.509 | 4.14% | 1.84% | -1.83% | 0.06 | 61.30% | -0.23 | 0.998 |
| `EG50|step126|form|z2.0|h20|stop` | 0.55 | 1.95% | 0.33 [-0.53, 1.23] | 0.218 | 0.509 | 4.03% | 1.54% | -1.58% | 0.05 | 28.96% | 0.01 | 0.998 |
| `GGR50|step126|roll60|z2.0|h40|stop` | 0.45 | 1.84% | 0.33 [-0.39, 1.02] | 0.188 | 0.509 | 3.92% | 1.23% | -1.05% | 0.07 | 45.93% | -0.32 | 0.998 |
| `GGR20|step63|roll60|z2.0|h40|stop` | -0.06 | 1.13% | 0.33 [-0.55, 1.18] | 0.209 | 0.509 | 3.95% | 1.34% | -1.79% | 0.06 | 46.56% | -0.27 | 0.998 |
| `EG20|step63|roll60|z2.0|h20|stop` | 1.20 | 4.65% | 0.33 [-0.40, 1.05] | 0.183 | 0.509 | 4.27% | 2.33% | -2.45% | 0.15 | 36.44% | 0.06 | 0.998 |
| `GGR50disjoint|step126|form|z1.5|h20|nostop` | 0.65 | 2.77% | 0.32 [-0.45, 1.07] | 0.190 | 0.509 | 4.02% | 1.60% | -1.74% | 0.09 | 70.11% | -0.44 | 0.998 |
| `EG20|step63|form|z1.5|h20|nostop` | 0.63 | 3.71% | 0.31 [-0.42, 1.05] | 0.211 | 0.509 | 4.46% | 3.11% | -2.52% | 0.09 | 68.86% | -0.08 | 0.998 |
| `GGR20|step63|roll60|z1.5|h40|stop` | 0.16 | 1.48% | 0.31 [-0.42, 0.99] | 0.210 | 0.509 | 3.98% | 1.52% | -1.41% | 0.06 | 60.86% | -0.38 | 0.998 |
| `GGR50|step126|roll60|z1.5|h40|nostop` | 0.40 | 1.98% | 0.30 [-0.40, 1.05] | 0.202 | 0.509 | 3.98% | 1.54% | -1.71% | 0.06 | 63.38% | -0.42 | 0.998 |
| `GGR20|step63|roll60|z1.5|h20|stop` | 0.26 | 1.63% | 0.30 [-0.46, 1.03] | 0.211 | 0.509 | 3.95% | 1.44% | -1.55% | 0.08 | 53.73% | -0.33 | 0.998 |
| `GGR20|step126|roll60|z1.5|h40|nostop` | 0.40 | 2.10% | 0.29 [-0.48, 1.08] | 0.238 | 0.509 | 4.10% | 2.02% | -3.40% | 0.07 | 63.79% | -0.26 | 0.998 |
| `GGR20|step63|form|z1.5|h20|stop` | 0.14 | 1.35% | 0.29 [-0.46, 1.07] | 0.229 | 0.509 | 3.80% | 1.00% | -0.93% | 0.06 | 42.95% | -0.44 | 0.998 |
| `GGR50disjoint|step63|form|z2.0|h40|nostop` | 0.52 | 2.37% | 0.29 [-0.55, 1.11] | 0.254 | 0.509 | 3.88% | 1.30% | -1.46% | 0.08 | 63.86% | -0.57 | 0.998 |
| `GGR50|step63|roll60|z1.5|h20|stop` | 0.54 | 1.93% | 0.28 [-0.50, 1.09] | 0.221 | 0.509 | 3.84% | 1.16% | -1.71% | 0.10 | 53.51% | -0.51 | 0.998 |
| `GGR20|step126|form|z1.5|h40|stop` | 0.33 | 1.60% | 0.28 [-0.43, 1.01] | 0.227 | 0.509 | 3.87% | 1.29% | -0.97% | 0.07 | 45.69% | -0.32 | 0.998 |
| `GGR20|step63|form|z1.5|h40|nostop` | 0.15 | 1.52% | 0.27 [-0.52, 1.10] | 0.255 | 0.509 | 3.97% | 1.69% | -1.85% | 0.09 | 71.90% | -0.46 | 0.998 |
| `GGR50|step63|form|z2.0|h40|nostop` | 0.22 | 1.61% | 0.27 [-0.51, 1.12] | 0.248 | 0.509 | 3.85% | 1.26% | -1.34% | 0.06 | 60.49% | -0.57 | 0.998 |
| `GGR50|step126|form|z1.5|h40|nostop` | 0.37 | 1.96% | 0.27 [-0.51, 1.04] | 0.259 | 0.509 | 3.94% | 1.58% | -1.40% | 0.08 | 71.82% | -0.52 | 0.998 |
| `GGR50disjoint|step126|form|z2.0|h40|nostop` | 0.60 | 2.60% | 0.27 [-0.46, 0.98] | 0.233 | 0.509 | 3.93% | 1.56% | -1.78% | 0.08 | 64.48% | -0.45 | 0.998 |
| `GGR50|step63|form|z1.5|h20|nostop` | 0.24 | 1.66% | 0.26 [-0.57, 1.14] | 0.272 | 0.509 | 3.85% | 1.29% | -1.57% | 0.08 | 67.02% | -0.64 | 0.998 |
| `GGR20|step126|roll60|z2.0|h20|nostop` | 0.45 | 2.12% | 0.26 [-0.58, 1.14] | 0.272 | 0.509 | 3.92% | 1.56% | -2.93% | 0.05 | 38.47% | -0.17 | 0.998 |
| `GGR50|step63|roll60|z1.5|h40|stop` | 0.41 | 1.79% | 0.26 [-0.48, 0.98] | 0.252 | 0.509 | 3.83% | 1.23% | -1.54% | 0.08 | 60.70% | -0.59 | 0.998 |
| `GGR50|step126|roll60|z2.0|h20|nostop` | 0.49 | 2.06% | 0.26 [-0.59, 1.09] | 0.270 | 0.509 | 3.81% | 1.17% | -1.68% | 0.07 | 38.08% | -0.31 | 0.998 |
| `GGR20|step63|roll60|z1.5|h40|nostop` | 0.27 | 1.72% | 0.26 [-0.58, 1.06] | 0.254 | 0.509 | 3.93% | 1.64% | -2.15% | 0.06 | 63.57% | -0.42 | 0.998 |
| `GGR20|step126|roll60|z1.5|h20|nostop` | 0.42 | 2.12% | 0.26 [-0.50, 1.08] | 0.243 | 0.509 | 3.99% | 1.92% | -3.04% | 0.07 | 56.73% | -0.25 | 0.998 |
| `GGR50disjoint|step63|form|z2.0|h20|stop` | 0.73 | 1.77% | 0.26 [-0.52, 1.07] | 0.255 | 0.509 | 3.69% | 0.71% | -0.67% | 0.10 | 31.82% | -0.53 | 0.998 |
| `EG50|step126|form|z1.5|h40|stop` | 0.65 | 2.26% | 0.26 [-0.56, 1.09] | 0.278 | 0.509 | 4.00% | 1.92% | -2.26% | 0.03 | 40.44% | -0.10 | 0.998 |
| `GGR50disjoint|step63|roll60|z2.0|h40|nostop` | 0.66 | 2.48% | 0.25 [-0.46, 0.97] | 0.246 | 0.509 | 3.79% | 1.12% | -1.86% | 0.13 | 49.41% | -0.52 | 0.998 |
| `GGR50|step126|form|z1.5|h20|nostop` | 0.43 | 2.08% | 0.25 [-0.56, 1.06] | 0.285 | 0.509 | 3.89% | 1.54% | -1.61% | 0.10 | 67.56% | -0.52 | 0.998 |
| `GGR50|step63|form|z1.5|h40|nostop` | 0.19 | 1.56% | 0.24 [-0.52, 1.05] | 0.275 | 0.509 | 3.83% | 1.33% | -1.42% | 0.06 | 71.54% | -0.69 | 0.998 |
| `GGR50|step63|form|z2.0|h40|stop` | 0.09 | 1.29% | 0.24 [-0.58, 1.05] | 0.274 | 0.509 | 3.68% | 0.72% | -1.00% | 0.06 | 36.32% | -0.64 | 0.998 |
| `GGR50|step63|roll60|z1.5|h20|nostop` | 0.56 | 2.15% | 0.24 [-0.53, 1.05] | 0.271 | 0.509 | 3.81% | 1.26% | -1.82% | 0.10 | 55.71% | -0.53 | 0.998 |
| `GGR20|step63|form|z1.5|h40|stop` | 0.14 | 1.35% | 0.24 [-0.50, 1.03] | 0.263 | 0.509 | 3.75% | 1.04% | -1.15% | 0.06 | 46.34% | -0.52 | 0.998 |
| `GGR20|step63|form|z2.0|h20|nostop` | 0.14 | 1.48% | 0.23 [-0.57, 1.13] | 0.286 | 0.509 | 3.87% | 1.55% | -2.53% | 0.09 | 56.21% | -0.40 | 0.998 |
| `GGR20|step63|roll60|z2.0|h40|nostop` | 0.18 | 1.52% | 0.23 [-0.61, 1.08] | 0.296 | 0.509 | 3.85% | 1.45% | -2.55% | 0.05 | 49.26% | -0.36 | 0.998 |
| `GGR50|step126|form|z2.0|h40|stop` | 0.09 | 1.29% | 0.23 [-0.53, 0.96] | 0.275 | 0.509 | 3.70% | 0.84% | -0.69% | 0.05 | 35.94% | -0.50 | 0.998 |
| `GGR20|step126|roll60|z2.0|h40|nostop` | 0.35 | 1.96% | 0.23 [-0.61, 1.09] | 0.288 | 0.509 | 3.91% | 1.77% | -3.45% | 0.04 | 48.60% | -0.25 | 0.998 |
| `GGR20|step126|form|z1.5|h20|stop` | 0.38 | 1.65% | 0.22 [-0.47, 0.95] | 0.269 | 0.509 | 3.79% | 1.24% | -0.97% | 0.07 | 42.63% | -0.36 | 0.998 |
| `GGR50|step126|roll60|z2.0|h40|nostop` | 0.45 | 2.03% | 0.22 [-0.54, 1.00] | 0.284 | 0.509 | 3.80% | 1.32% | -1.94% | 0.05 | 48.19% | -0.42 | 0.998 |
| `GGR20|step63|roll60|z2.0|h20|nostop` | 0.11 | 1.40% | 0.22 [-0.65, 1.08] | 0.295 | 0.509 | 3.79% | 1.28% | -1.84% | 0.06 | 38.27% | -0.30 | 0.998 |
| `GGR50disjoint|step63|roll60|z2.0|h20|nostop` | 0.62 | 2.34% | 0.22 [-0.49, 0.94] | 0.262 | 0.509 | 3.72% | 0.97% | -1.38% | 0.16 | 38.04% | -0.46 | 0.998 |
| `GGR50disjoint|step63|roll60|z2.0|h40|stop` | 0.80 | 2.36% | 0.22 [-0.51, 0.92] | 0.285 | 0.509 | 3.74% | 1.07% | -1.76% | 0.14 | 47.01% | -0.54 | 0.998 |
| `GGR20|step63|roll60|z1.5|h20|nostop` | 0.35 | 1.82% | 0.21 [-0.54, 0.98] | 0.306 | 0.509 | 3.84% | 1.56% | -2.14% | 0.08 | 55.99% | -0.41 | 0.998 |
| `EG50|step63|form|z1.5|h20|nostop` | 0.53 | 2.94% | 0.21 [-0.53, 0.93] | 0.302 | 0.509 | 4.06% | 2.66% | -2.87% | 0.08 | 67.62% | -0.23 | 0.998 |
| `EG20|step63|roll60|z1.5|h40|stop` | 1.02 | 4.33% | 0.21 [-0.51, 0.97] | 0.284 | 0.509 | 4.14% | 3.16% | -4.25% | 0.12 | 61.13% | -0.13 | 0.998 |
| `GGR50|step126|form|z1.5|h20|stop` | 0.22 | 1.42% | 0.20 [-0.51, 0.95] | 0.294 | 0.509 | 3.69% | 0.92% | -0.89% | 0.06 | 42.86% | -0.59 | 0.998 |
| `GGR50|step63|roll60|z1.5|h40|nostop` | 0.46 | 2.01% | 0.20 [-0.56, 1.01] | 0.288 | 0.509 | 3.77% | 1.33% | -1.60% | 0.08 | 63.33% | -0.63 | 0.998 |
| `GGR20|step126|form|z1.5|h20|nostop` | 0.47 | 2.37% | 0.19 [-0.57, 0.95] | 0.301 | 0.509 | 3.90% | 2.07% | -2.80% | 0.13 | 66.32% | -0.37 | 0.998 |
| `GGR50|step63|roll60|z2.0|h40|stop` | 0.38 | 1.69% | 0.19 [-0.61, 1.02] | 0.332 | 0.509 | 3.72% | 1.10% | -1.15% | 0.09 | 46.40% | -0.54 | 0.998 |
| `GGR20|step63|form|z2.0|h20|stop` | 0.05 | 1.27% | 0.19 [-0.60, 0.96] | 0.306 | 0.509 | 3.68% | 0.91% | -0.97% | 0.06 | 32.73% | -0.44 | 0.998 |
| `GGR50|step126|form|z2.0|h40|nostop` | 0.50 | 2.20% | 0.19 [-0.57, 0.94] | 0.304 | 0.509 | 3.79% | 1.50% | -1.56% | 0.08 | 60.68% | -0.53 | 0.998 |
| `EG20|step63|form|z2.0|h20|nostop` | 0.83 | 4.53% | 0.18 [-0.60, 0.89] | 0.323 | 0.509 | 4.00% | 2.89% | -2.43% | 0.09 | 58.31% | -0.18 | 0.998 |
| `GGR50|step63|roll60|z2.0|h40|nostop` | 0.41 | 1.87% | 0.17 [-0.67, 1.05] | 0.323 | 0.509 | 3.71% | 1.17% | -1.14% | 0.08 | 49.01% | -0.56 | 0.998 |
| `GGR20|step126|form|z2.0|h20|stop` | 0.24 | 1.48% | 0.17 [-0.53, 0.90] | 0.315 | 0.509 | 3.70% | 1.14% | -0.98% | 0.06 | 32.18% | -0.32 | 0.998 |
| `GGR20|step63|form|z2.0|h40|stop` | -0.02 | 1.20% | 0.17 [-0.54, 0.95] | 0.322 | 0.509 | 3.67% | 0.94% | -0.82% | 0.06 | 36.27% | -0.50 | 0.998 |
| `GGR50|step63|form|z1.5|h40|stop` | 0.21 | 1.40% | 0.17 [-0.55, 0.92] | 0.322 | 0.509 | 3.64% | 0.81% | -1.05% | 0.05 | 46.40% | -0.82 | 0.998 |
| `GGR50disjoint|step63|roll60|z1.5|h20|nostop` | 0.80 | 2.85% | 0.16 [-0.59, 0.89] | 0.350 | 0.518 | 3.70% | 1.19% | -1.77% | 0.14 | 56.19% | -0.66 | 0.998 |
| `EG50|step63|form|z2.0|h20|nostop` | 0.60 | 3.13% | 0.16 [-0.57, 0.93] | 0.327 | 0.509 | 3.87% | 2.45% | -2.73% | 0.08 | 57.33% | -0.26 | 0.998 |
| `EG20|step63|roll60|z1.5|h40|nostop` | 0.87 | 4.36% | 0.16 [-0.60, 0.89] | 0.322 | 0.509 | 3.99% | 3.31% | -5.33% | 0.10 | 64.00% | -0.18 | 0.998 |
| `GGR50disjoint|step63|roll60|z1.5|h20|stop` | 0.88 | 2.59% | 0.16 [-0.55, 0.90] | 0.332 | 0.509 | 3.68% | 1.13% | -1.58% | 0.14 | 54.03% | -0.67 | 0.998 |
| `EG20|step63|form|z1.5|h40|nostop` | 0.59 | 3.59% | 0.15 [-0.57, 0.89] | 0.333 | 0.509 | 3.98% | 3.30% | -3.50% | 0.04 | 73.13% | -0.24 | 0.998 |
| `GGR20|step126|form|z2.0|h40|stop` | 0.32 | 1.57% | 0.15 [-0.52, 0.90] | 0.331 | 0.509 | 3.69% | 1.18% | -0.85% | 0.06 | 35.57% | -0.37 | 0.998 |
| `GGR50disjoint|step63|form|z1.5|h40|nostop` | 0.47 | 2.29% | 0.15 [-0.64, 0.94] | 0.363 | 0.524 | 3.71% | 1.36% | -1.40% | 0.07 | 73.84% | -0.80 | 0.998 |
| `GGR20|step126|form|z1.5|h40|nostop` | 0.42 | 2.26% | 0.15 [-0.56, 0.83] | 0.341 | 0.510 | 3.81% | 2.12% | -2.75% | 0.13 | 70.28% | -0.43 | 0.998 |
| `EG20|step63|form|z2.0|h40|nostop` | 0.84 | 4.54% | 0.14 [-0.54, 0.85] | 0.334 | 0.509 | 3.92% | 3.07% | -2.81% | 0.05 | 62.97% | -0.22 | 0.998 |
| `GGR20|step126|form|z2.0|h20|nostop` | 0.44 | 2.28% | 0.14 [-0.57, 0.95] | 0.339 | 0.510 | 3.77% | 1.95% | -2.93% | 0.13 | 55.20% | -0.37 | 0.998 |
| `GGR50disjoint|step63|roll60|z1.5|h40|stop` | 0.87 | 2.60% | 0.13 [-0.61, 0.92] | 0.363 | 0.524 | 3.67% | 1.22% | -1.91% | 0.12 | 61.34% | -0.74 | 0.998 |
| `EG50|step126|form|z1.5|h20|stop` | 0.61 | 2.18% | 0.13 [-0.68, 0.97] | 0.360 | 0.524 | 3.74% | 1.86% | -2.38% | 0.04 | 37.77% | -0.21 | 0.998 |
| `EG50|step63|form|z1.5|h40|nostop` | 0.50 | 2.85% | 0.13 [-0.62, 0.87] | 0.379 | 0.537 | 3.85% | 2.85% | -3.55% | 0.03 | 72.13% | -0.32 | 0.998 |
| `GGR50disjoint|step63|form|z2.0|h40|stop` | 0.79 | 1.84% | 0.12 [-0.68, 0.99] | 0.399 | 0.551 | 3.59% | 0.74% | -0.75% | 0.12 | 35.29% | -0.72 | 0.998 |
| `GGR20|step63|form|z2.0|h40|nostop` | 0.14 | 1.49% | 0.11 [-0.66, 0.93] | 0.377 | 0.537 | 3.68% | 1.59% | -2.55% | 0.09 | 60.84% | -0.56 | 0.998 |
| `GGR50disjoint|step63|roll60|z2.0|h20|stop` | 0.64 | 2.04% | 0.10 [-0.62, 0.79] | 0.394 | 0.551 | 3.60% | 0.93% | -1.27% | 0.16 | 36.46% | -0.58 | 0.998 |
| `GGR50|step63|roll60|z2.0|h20|stop` | 0.43 | 1.71% | 0.10 [-0.64, 0.88] | 0.400 | 0.551 | 3.60% | 0.95% | -1.05% | 0.11 | 36.49% | -0.57 | 0.998 |
| `GGR50disjoint|step126|form|z2.0|h40|stop` | 0.89 | 1.98% | 0.09 [-0.79, 0.90] | 0.421 | 0.564 | 3.59% | 0.89% | -0.73% | 0.09 | 34.94% | -0.58 | 0.998 |
| `GGR50disjoint|step126|form|z1.5|h40|nostop` | 0.48 | 2.33% | 0.08 [-0.73, 0.81] | 0.421 | 0.564 | 3.63% | 1.65% | -1.77% | 0.07 | 74.24% | -0.71 | 0.998 |
| `GGR50disjoint|step63|roll60|z1.5|h40|nostop` | 0.73 | 2.73% | 0.08 [-0.68, 0.83] | 0.426 | 0.564 | 3.60% | 1.28% | -2.11% | 0.11 | 63.87% | -0.80 | 0.998 |
| `GGR50|step63|form|z1.5|h20|stop` | 0.31 | 1.47% | 0.08 [-0.66, 0.85] | 0.430 | 0.564 | 3.56% | 0.78% | -1.08% | 0.06 | 42.82% | -0.87 | 0.998 |
| `EG50|step63|form|z2.0|h40|nostop` | 0.59 | 3.11% | 0.07 [-0.67, 0.80] | 0.427 | 0.564 | 3.67% | 2.62% | -3.18% | 0.04 | 62.01% | -0.35 | 0.998 |
| `GGR50|step63|roll60|z2.0|h20|nostop` | 0.50 | 1.98% | 0.07 [-0.75, 0.86] | 0.453 | 0.584 | 3.57% | 1.02% | -1.09% | 0.10 | 38.21% | -0.58 | 0.998 |
| `EG20|step126|roll60|z2.0|h40|nostop` | 1.03 | 5.48% | 0.06 [-0.66, 0.82] | 0.421 | 0.564 | 3.67% | 3.42% | -3.61% | 0.07 | 49.70% | -0.19 | 0.998 |
| `GGR50disjoint|step126|form|z2.0|h20|stop` | 0.75 | 1.85% | 0.04 [-0.79, 0.81] | 0.452 | 0.584 | 3.54% | 0.86% | -0.67% | 0.09 | 31.44% | -0.58 | 0.998 |
| `EG50|step63|roll60|z2.0|h40|nostop` | 0.82 | 3.47% | 0.00 [-0.77, 0.72] | 0.490 | 0.627 | 3.49% | 2.47% | -3.02% | 0.10 | 50.37% | -0.36 | 0.998 |
| `GGR50disjoint|step63|form|z1.5|h20|stop` | 0.71 | 1.81% | -0.00 [-0.86, 0.79] | 0.513 | 0.646 | 3.50% | 0.79% | -0.96% | 0.12 | 41.01% | -0.90 | 0.998 |
| `EG50|step63|roll60|z2.0|h20|nostop` | 0.82 | 3.29% | -0.01 [-0.71, 0.72] | 0.501 | 0.636 | 3.47% | 2.03% | -2.10% | 0.16 | 38.49% | -0.33 | 0.998 |
| `EG50|step63|roll60|z1.5|h20|stop` | 0.95 | 3.48% | -0.01 [-0.71, 0.69] | 0.524 | 0.646 | 3.45% | 2.46% | -2.17% | 0.15 | 54.84% | -0.40 | 0.998 |
| `EG20|step126|roll60|z2.0|h20|nostop` | 1.02 | 5.21% | -0.02 [-0.73, 0.68] | 0.518 | 0.646 | 3.40% | 2.91% | -3.49% | 0.09 | 38.01% | -0.25 | 0.998 |
| `EG50|step63|roll60|z1.5|h20|nostop` | 0.87 | 3.73% | -0.03 [-0.72, 0.66] | 0.525 | 0.646 | 3.40% | 2.57% | -2.29% | 0.15 | 56.94% | -0.42 | 0.998 |
| `EG50|step63|roll60|z2.0|h40|stop` | 1.01 | 3.40% | -0.04 [-0.80, 0.73] | 0.536 | 0.654 | 3.38% | 2.35% | -2.98% | 0.11 | 47.87% | -0.40 | 0.998 |
| `EG20|step126|roll60|z2.0|h40|stop` | 1.29 | 5.82% | -0.04 [-0.76, 0.69] | 0.543 | 0.658 | 3.31% | 3.26% | -3.76% | 0.09 | 46.85% | -0.29 | 0.998 |
| `EG20|step126|roll60|z1.5|h20|nostop` | 0.86 | 4.84% | -0.07 [-0.75, 0.66] | 0.553 | 0.666 | 3.20% | 3.55% | -3.89% | 0.11 | 56.35% | -0.34 | 0.998 |
| `EG20|step126|roll60|z2.0|h20|stop` | 1.38 | 6.04% | -0.07 [-0.82, 0.66] | 0.575 | 0.685 | 3.26% | 2.81% | -3.12% | 0.11 | 36.29% | -0.29 | 0.998 |
| `EG50|step63|roll60|z2.0|h20|stop` | 1.07 | 3.39% | -0.08 [-0.86, 0.66] | 0.586 | 0.685 | 3.33% | 1.95% | -2.06% | 0.16 | 36.86% | -0.40 | 0.998 |
| `GGR20|step126|form|z2.0|h40|nostop` | 0.51 | 2.47% | -0.08 [-0.78, 0.66] | 0.589 | 0.685 | 3.33% | 1.99% | -3.42% | 0.13 | 59.43% | -0.61 | 0.998 |
| `GGR50disjoint|step126|form|z1.5|h20|stop` | 0.86 | 2.03% | -0.08 [-0.91, 0.69] | 0.581 | 0.685 | 3.42% | 0.97% | -0.98% | 0.07 | 40.75% | -0.79 | 0.998 |
| `EG20|step126|roll60|z1.5|h20|stop` | 1.00 | 4.90% | -0.08 [-0.78, 0.59] | 0.591 | 0.685 | 3.16% | 3.41% | -3.65% | 0.12 | 54.01% | -0.35 | 0.998 |
| `EG20|step126|roll60|z1.5|h40|stop` | 0.99 | 5.03% | -0.14 [-0.93, 0.65] | 0.624 | 0.718 | 2.91% | 3.72% | -4.03% | 0.07 | 61.16% | -0.42 | 0.998 |
| `EG20|step126|roll60|z1.5|h40|nostop` | 0.94 | 5.37% | -0.17 [-0.94, 0.58] | 0.673 | 0.769 | 2.75% | 3.85% | -4.44% | 0.06 | 63.84% | -0.46 | 0.998 |
| `EG50|step126|roll60|z2.0|h40|nostop` | 1.04 | 4.39% | -0.18 [-0.93, 0.51] | 0.682 | 0.774 | 2.91% | 2.93% | -3.15% | 0.07 | 50.41% | -0.49 | 0.998 |
| `GGR50disjoint|step126|form|z1.5|h40|stop` | 0.77 | 1.96% | -0.22 [-0.99, 0.55] | 0.716 | 0.801 | 3.28% | 0.99% | -0.80% | 0.06 | 43.72% | -0.96 | 0.998 |
| `EG20|step126|form|z1.5|h20|nostop` | 0.61 | 3.98% | -0.23 [-0.93, 0.49] | 0.743 | 0.825 | 2.48% | 4.01% | -4.06% | 0.08 | 70.31% | -0.54 | 0.998 |
| `GGR50disjoint|step63|form|z1.5|h40|stop` | 0.64 | 1.77% | -0.24 [-1.07, 0.54] | 0.701 | 0.790 | 3.30% | 0.83% | -0.88% | 0.11 | 44.09% | -1.16 | 0.998 |
| `EG50|step63|roll60|z1.5|h40|stop` | 0.95 | 3.57% | -0.24 [-1.00, 0.45] | 0.750 | 0.825 | 2.78% | 2.78% | -3.73% | 0.08 | 62.25% | -0.63 | 0.998 |
| `EG50|step126|form|z2.0|h20|nostop` | 0.60 | 3.29% | -0.25 [-0.96, 0.50] | 0.753 | 0.825 | 2.67% | 3.02% | -4.65% | 0.07 | 59.14% | -0.60 | 0.998 |
| `EG50|step126|roll60|z2.0|h40|stop` | 1.18 | 4.22% | -0.27 [-1.02, 0.47] | 0.771 | 0.833 | 2.68% | 2.86% | -3.11% | 0.09 | 48.15% | -0.56 | 0.998 |
| `EG50|step63|roll60|z1.5|h40|nostop` | 0.87 | 3.78% | -0.28 [-0.97, 0.48] | 0.770 | 0.833 | 2.64% | 2.89% | -3.96% | 0.07 | 64.76% | -0.68 | 0.998 |
| `EG20|step126|form|z1.5|h40|nostop` | 0.63 | 4.13% | -0.30 [-1.03, 0.47] | 0.777 | 0.834 | 2.07% | 4.29% | -5.78% | 0.04 | 74.51% | -0.61 | 0.998 |
| `EG50|step126|form|z1.5|h40|nostop` | 0.58 | 3.28% | -0.31 [-1.00, 0.39] | 0.802 | 0.838 | 2.33% | 3.49% | -5.45% | 0.02 | 73.63% | -0.69 | 0.998 |
| `EG50|step126|form|z2.0|h40|nostop` | 0.63 | 3.37% | -0.32 [-1.02, 0.40] | 0.791 | 0.838 | 2.39% | 3.27% | -4.93% | 0.03 | 63.93% | -0.67 | 0.998 |
| `EG50|step126|form|z1.5|h20|nostop` | 0.64 | 3.47% | -0.32 [-1.02, 0.40] | 0.790 | 0.838 | 2.41% | 3.22% | -4.46% | 0.06 | 69.16% | -0.70 | 0.998 |
| `EG20|step126|form|z2.0|h20|nostop` | 0.67 | 4.27% | -0.33 [-1.08, 0.42] | 0.796 | 0.838 | 2.15% | 3.78% | -4.81% | 0.08 | 59.90% | -0.61 | 0.998 |
| `EG20|step126|form|z2.0|h40|nostop` | 0.71 | 4.46% | -0.35 [-1.09, 0.39] | 0.821 | 0.848 | 1.97% | 4.02% | -5.00% | 0.04 | 64.55% | -0.64 | 0.998 |
| `EG50|step126|roll60|z2.0|h20|nostop` | 1.00 | 4.07% | -0.38 [-1.16, 0.38] | 0.827 | 0.848 | 2.58% | 2.31% | -2.68% | 0.12 | 38.14% | -0.67 | 0.998 |
| `EG50|step126|roll60|z1.5|h20|stop` | 1.04 | 4.20% | -0.38 [-1.18, 0.37] | 0.827 | 0.848 | 2.35% | 2.82% | -3.62% | 0.12 | 54.88% | -0.72 | 0.998 |
| `EG50|step126|roll60|z1.5|h20|nostop` | 0.96 | 4.36% | -0.40 [-1.18, 0.35] | 0.859 | 0.869 | 2.25% | 2.92% | -3.35% | 0.11 | 56.93% | -0.75 | 0.998 |
| `EG50|step126|roll60|z2.0|h20|stop` | 1.26 | 4.24% | -0.41 [-1.24, 0.41] | 0.848 | 0.864 | 2.52% | 2.26% | -2.91% | 0.13 | 36.65% | -0.70 | 0.998 |
| `EG50|step126|roll60|z1.5|h40|stop` | 1.00 | 4.16% | -0.48 [-1.25, 0.22] | 0.907 | 0.912 | 1.75% | 3.42% | -4.52% | 0.05 | 62.32% | -0.81 | 0.998 |
| `EG50|step126|roll60|z1.5|h40|nostop` | 0.96 | 4.45% | -0.52 [-1.31, 0.20] | 0.918 | 0.918 | 1.59% | 3.49% | -4.94% | 0.04 | 64.66% | -0.85 | 0.998 |

