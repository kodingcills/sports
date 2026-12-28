# SEC Form 13F-HR Hedge-Fund Copying Falsification

**Verdict: NO-GO.** 0 of 27 pre-registered sleeves clear the bar on the held-out OOS window (2023-01-01 to 2026-12-24) at 10 bps/side. Several long-only consensus sleeves have an OOS excess Sharpe over T-bills whose 95% CI is above 0, but that only reflects equity beta. None beats SPY or QQQ with a CI above 0. The smallest BH q for "beats SPY" is 0.435. The best point estimate is top-10 by summed portfolio weight, conviction-weighted: OOS Sharpe 1.28 vs SPY 0.94, difference +0.34 [-0.14, +0.77], and vs QQQ +0.24 [-0.23, +0.67].

$0 live capital, $0 BigQuery, $0 paid APIs. Script: `research/sec_13f_hedge_fund_copying_falsification.py`. Results: `data/spl141/results.json` (gitignored).

## 1. Data and roster

Quarterly 13F-HR information tables were pulled from SEC EDGAR (`data.sec.gov/submissions` + filing directories) with User-Agent `TiffanyMcCormickResearch tmccormick1104@gmail.com`, paced at <= 5 req/s. 727 original 13F-HR filings were parsed. 36 13F-HR/A amendments and 2 13F-NT notices were excluded. Raw XML was parsed into `data/spl141/holdings.csv.gz` and deleted. `data/spl141/` is 3.8 MB.

All 20 roster funds were famous, established 13F filers well before 2018.

| Fund | CIK(s) | 13F-HR quarters | First | Last |
|---|---|---|---|---|
| Berkshire Hathaway | 0001067983 | 37 | 2017-09-30 | 2026-09-30 |
| Pershing Square | 0001336528, 0002026053 | 37 | 2017-09-30 | 2026-09-30 |
| Appaloosa | 0001656456 | 37 | 2017-09-30 | 2026-09-30 |
| Baupost Group | 0001061768 | 37 | 2017-09-30 | 2026-09-30 |
| Third Point | 0001040273 | 37 | 2017-09-30 | 2026-09-30 |
| Greenlight Capital | 0001079114 | 26 | 2017-09-30 | 2023-12-31 |
| Lone Pine Capital | 0001061165 | 37 | 2017-09-30 | 2026-09-30 |
| Viking Global Investors | 0001103804 | 37 | 2017-09-30 | 2026-09-30 |
| Coatue Management | 0001135730 | 37 | 2017-09-30 | 2026-09-30 |
| Tiger Global Management | 0001167483 | 37 | 2017-09-30 | 2026-09-30 |
| Maverick Capital | 0000934639 | 37 | 2017-09-30 | 2026-09-30 |
| ValueAct Holdings | 0001418814 | 37 | 2017-09-30 | 2026-09-30 |
| Akre Capital Management | 0001112520 | 37 | 2017-09-30 | 2026-09-30 |
| TCI Fund Management | 0001647251 | 37 | 2017-09-30 | 2026-09-30 |
| Duquesne Family Office | 0001536411 | 37 | 2017-09-30 | 2026-09-30 |
| Scion Asset Management | 0001649339 | 28 | 2018-12-31 | 2025-09-30 |
| Soros Fund Management | 0001029160 | 37 | 2017-09-30 | 2026-09-30 |
| Glenview Capital Management | 0001138995 | 37 | 2017-09-30 | 2026-09-30 |
| Starboard Value | 0001517137 | 37 | 2017-09-30 | 2026-09-30 |
| Elliott Management | 0001048445, 0001791786 | 37 | 2017-09-30 | 2026-09-30 |

Roster notes:
- **Elliott** filed under Elliott Management Corp (0001048445) through 2019-Q4. From 2020-Q1 it filed under Elliott Investment Management L.P. (0001791786). In the 2020 overlap the old CIK filed 1-row, zero-value placeholders, so the larger filing is kept.
- **Pershing Square** LP filed 13F-NT for 2026-Q2 and 2026-Q3 because its holdings moved into the report of its parent, Pershing Square Inc. (0002026053). The parent's original 13F-HR filings are used for those two quarters. During 2025-Q2 to 2026-Q1 the parent also filed 1-row duplicates, and the LP filing is kept.
- **Greenlight** stopped filing after 2023-Q4 and **Scion** filed 2018-Q4 through 2025-Q3. Both stay in the roster for the quarters they filed. A fund that does not file a quarter is simply absent from that quarter's consensus.
- Quarter counts include 2017-Q3, which is used only as the prior quarter for the 2017-Q4 changes.

Holdings filters: common-equity longs only. Rows with `putCall` = Put/Call (1,786) and principal-amount rows (1,400) are dropped, as are 1,237 rows with preferred/note/warrant titles. Multiple rows for the same CUSIP within a filing (different other-manager splits) are summed. **Weights are `value / sum(value)` within each filing**, so the SEC change from thousands to whole dollars (visible here from the 2022-Q4 filings onward) cannot distort anything.

## 2. CUSIP -> ticker mapping and price coverage

Mapping order:
1. OpenFIGI public mapping (ID_CUSIP), US composite ticker.
2. A manual alias table for issuers OpenFIGI no longer links to a US composite. Most are acquired or renamed names, e.g. Canadian Pacific -> CP, Liberty Global C -> LBTYK, Seagate Holdings -> STX, Altaba -> AABA, Activision -> ATVI.
3. Other OpenFIGI listings whose ticker exists in the price cache.
4. Normalized issuer-name match against cached Yahoo names and SEC `company_tickers.json`.

Across all roster holdings from 2017-Q4 on:
- **98.2% of dollar weight** and **91.1% of positions** map to a ticker.
- **89.3% of dollar weight** and **76.2% of positions** have usable daily prices.

Dollar-weighted priced coverage by period year: 2018 78.7%, 2019 83.5%, 2020 87.7%, 2021 88.5%, 2022 89.0%, 2023 92.4%, 2024 97.2%, 2025 96.3%, 2026 96.0%.

Price sources, in priority order:
- `data/spl105` + `data/spl106`: S&P 500 Yahoo daily files.
- Bounded Yahoo downloads compacted into `data/spl141/yahoo_missing_compact.lzma` and `yahoo_alias_compact.lzma`: 172 still-available tickers missing from the cache, e.g. JD, SE, SHOP, SPOT, NU, CP, SU, TEVA, ASML, LBTYK.
- `data/spl120/prices.lzma` and `data/spl122/yahoo_extra_compact.lzma`.

Any series with fewer than 30 rows is rejected. Several cached or downloaded tickers now return only 1-2 rows from Yahoo, e.g. EA, QRVO, WBD, LBRDK, KVUE, ROKU.

**Survivorship audit.** The unpriced weight is dominated by names that were later acquired or taken private and whose Yahoo history is gone:
- Liberty Broadband LBRDK, Altaba AABA, Qorvo QRVO, Howard Hughes HHC, Allergan AGN, United Technologies UTX, Twitter TWTR, Arconic ARNC, Activision ATVI, Symantec SYMC, Kenvue KVUE, DowDuPont DWDP, Hess HES, Cerner CERN, Citrix CTXS, Electronic Arts EA, WBD.

Top-50 consensus positions with a usable price at the entry open:
- **85.7% in IS quarters** (2017-Q4 to 2022-Q3 filings).
- **96.8% in OOS quarters** (2022-Q4 onward).
- 97.4% mapped to a ticker overall.

Unpriced slots are dropped without substitution, and the rest are renormalized. Dropping acquired names removes positions that were often bought out at a premium, which biases long sleeves *down*. Dropping failures biases them up. Because OOS coverage is about 97%, this cannot plausibly flip the OOS verdict. The IS period is more affected.

## 3. Timing: strict post-filing entry

- **Quarterly sleeves** rebalance at the open of the first trading day strictly after the **last** roster 13F-HR filing for that quarter (max `filingDate` + 1 open). The first rebalance is 2018-02-16, for 2017-Q4.
- **Event sleeve** enters at `filingDate` + 1 open and holds 63 trading days.
- 20 filings were accepted after 17:30 ET and so carry the next business day's `filingDate`. `filingDate` is therefore never earlier than acceptance, and `filingDate` + 1 open is always after publication.
- No sleeve uses quarter-end holdings dates.

| Quarter | Last roster filing | Rebalance open | Funds filing | Top-50 consensus priced at entry |
|---|---|---|---|---|
| 2017-12-31 | 2018-02-15 | 2018-02-16 | 19 | 39/50 |
| 2018-03-31 | 2018-05-15 | 2018-05-16 | 19 | 40/50 |
| 2018-06-30 | 2018-08-14 | 2018-08-15 | 19 | 39/50 |
| 2018-09-30 | 2018-11-15 | 2018-11-16 | 19 | 39/50 |
| 2018-12-31 | 2019-02-14 | 2019-02-15 | 20 | 42/50 |
| 2019-03-31 | 2019-05-15 | 2019-05-16 | 20 | 45/50 |
| 2019-06-30 | 2019-08-14 | 2019-08-15 | 20 | 45/50 |
| 2019-09-30 | 2019-11-14 | 2019-11-15 | 20 | 45/50 |
| 2019-12-31 | 2020-02-14 | 2020-02-18 | 20 | 42/50 |
| 2020-03-31 | 2020-05-15 | 2020-05-18 | 20 | 46/50 |
| 2020-06-30 | 2020-08-17 | 2020-08-18 | 20 | 46/50 |
| 2020-09-30 | 2020-11-16 | 2020-11-17 | 20 | 46/50 |
| 2020-12-31 | 2021-02-16 | 2021-02-17 | 20 | 46/50 |
| 2021-03-31 | 2021-05-18 | 2021-05-19 | 20 | 41/50 |
| 2021-06-30 | 2021-08-16 | 2021-08-17 | 20 | 41/50 |
| 2021-09-30 | 2021-11-15 | 2021-11-16 | 20 | 43/50 |
| 2021-12-31 | 2022-02-14 | 2022-02-15 | 20 | 42/50 |
| 2022-03-31 | 2022-05-16 | 2022-05-17 | 20 | 43/50 |
| 2022-06-30 | 2022-08-15 | 2022-08-16 | 20 | 43/50 |
| 2022-09-30 | 2022-11-14 | 2022-11-15 | 20 | 44/50 |
| 2022-12-31 | 2023-02-14 | 2023-02-15 | 20 | 47/50 |
| 2023-03-31 | 2023-05-15 | 2023-05-16 | 20 | 49/50 |
| 2023-06-30 | 2023-08-14 | 2023-08-15 | 20 | 48/50 |
| 2023-09-30 | 2023-11-14 | 2023-11-15 | 20 | 49/50 |
| 2023-12-31 | 2024-02-14 | 2024-02-15 | 20 | 50/50 |
| 2024-03-31 | 2024-05-15 | 2024-05-16 | 19 | 50/50 |
| 2024-06-30 | 2024-08-14 | 2024-08-15 | 19 | 50/50 |
| 2024-09-30 | 2024-11-14 | 2024-11-15 | 19 | 49/50 |
| 2024-12-31 | 2025-02-14 | 2025-02-18 | 19 | 49/50 |
| 2025-03-31 | 2025-05-15 | 2025-05-16 | 19 | 48/50 |
| 2025-06-30 | 2025-08-15 | 2025-08-18 | 19 | 47/50 |
| 2025-09-30 | 2025-11-14 | 2025-11-17 | 19 | 48/50 |
| 2025-12-31 | 2026-02-18 | 2026-02-19 | 18 | 48/50 |
| 2026-03-31 | 2026-05-15 | 2026-05-18 | 18 | 48/50 |
| 2026-06-30 | 2026-08-14 | 2026-08-17 | 18 | 49/50 |
| 2026-09-30 | 2026-11-16 | 2026-11-17 | 18 | 50/50 |

**Sanity sample: 10 random fund-quarters.** Top-holding weights are 4-25%, the signature of concentrated books, with no 1000x unit artifacts. Within-filing weights sum to 1. Every rebalance open is after the filing date.

| Fund | Quarter | filingDate | Quarter rebalance open (max filing + 1) | # positions | Top-3 holdings (within-filing weight) |
|---|---|---|---|---|---|
| SCION | 2021-12-31 | 2022-02-14 | 2022-02-15 | 6 | BMY 25.1%, FNF 22.8%, GD 22.4% |
| TIGER | 2025-06-30 | 2025-08-14 | 2025-08-18 | 50 | META 16.3%, MSFT 9.6%, SE 7.5% |
| TCI | 2022-09-30 | 2022-11-14 | 2022-11-15 | 10 | GOOG 17.6%, MSFT 16.2%, CNI 13.9% |
| THIRDPOINT | 2023-12-31 | 2024-02-14 | 2024-02-15 | 29 | PCG 15.8%, MSFT 11.5%, AMZN 9.7% |
| PS | 2021-12-31 | 2022-02-14 | 2022-02-15 | 6 | LOW 25.0%, HLT 18.6%, CMG 18.4% |
| DUQUESNE | 2025-06-30 | 2025-08-15 | 2025-08-18 | 65 | NTRA 13.3%, TEVA 6.8%, INSM 5.8% |
| VALUEACT | 2023-12-31 | 2024-02-14 | 2024-02-15 | 14 | CRM 18.4%, NSIT 16.0%, EXPE 12.9% |
| APPALOOSA | 2018-03-31 | 2018-05-15 | 2018-05-16 | 52 | MU 19.2%, META 10.3%, BABA 7.7% |
| COATUE | 2020-12-31 | 2021-02-16 | 2021-02-17 | 76 | DIS 7.5%, PYPL 6.0%, TSLA 5.7% |
| SOROS | 2024-03-31 | 2024-05-15 | 2024-05-16 | 135 | GOOGL 8.8%, AER 6.7%, AEL 4.2% |

Simulator check: a SPY buy-and-hold entered at the 2018-02-16 open reproduces the adjusted open-to-end SPY return exactly (2.1141x), with entry turnover of 1.0.

## 4. Sleeves (27 pre-registered)

- **F1 Consensus (14):**
  - Top K in {10, 20, 30, 50} by number of roster funds holding the stock, equal-weight (`ew`) and weighted by holder count (`cw`).
  - Top K in {10, 20, 30} by sum of within-filing weights across funds, `ew` and weighted by summed weight (`cw`).
  - Ties are broken by summed weight, then holder count, then ticker.
- **F2 Initiations (5):**
  - Quarterly: top K in {10, 20} by number of funds newly initiating, meaning 0 shares in the prior quarter. Top K by largest positive QoQ increase in summed weight.
  - Event-driven: every case where a stock enters a fund's top-10 from 0 shares in the prior quarter. Entry is at that fund's `filingDate` + 1 open, held 63 trading days, equal-weight across active events. 565 events, 470 tradable at entry.
- **F3 Long-short and crowding fade (6):**
  - Long top-K new initiations / short top-K full exits, K in {10, 20}.
  - Long top-K weight increases / short top-K weight cuts, K in {10, 20}.
  - Crowding fade: long 50% SPY / short 50% top-20 most-held.
  - Crowding fade: long 50% of the 20 lowest-weight single-holder names / short 50% top-20 most-held.
  - L/S books are dollar-neutral at 0.5/0.5. Short proceeds earn 0%.
- **F4 Single-fund replication (2):** equal-weight fund-of-funds, where each fund holds its own top-5 or top-10 positions, entered at the quarterly post-filing rebalance.

Costs are 10 bps/side primary and 20 bps/side stress. Uninvested cash earns DGS3MO. A held name whose price series ends before the sample end is liquidated at its last close.

Statistics:
- Stationary block bootstrap, mean block 21 days, 2,000 draws, on OOS daily returns.
- Sharpe is excess over DGS3MO. Sharpe differences are vs SPY, QQQ and RSP (equal-weight S&P 500).
- BH FDR is applied across all 27 sleeves, both for excess Sharpe > 0 and for Sharpe difference vs SPY > 0.

Benchmarks, excess Sharpe over T-bills:

| | IS 2018-2022 CAGR / Sharpe | OOS 2023-2026 CAGR / Sharpe |
|---|---|---|
| SPY | 9.3% / 0.46 | 19.6% / 0.94 [0.16, 1.86] |
| QQQ | 12.1% / 0.52 | 27.5% / 1.04 |
| RSP | 8.9% / 0.43 | 13.4% / 0.64 |
| T-bills | | 4.65% / yr |

## 5. Results (OOS 2023-01-01 to 2026-12-24, 10 bps/side)

| Sleeve | IS Sharpe | OOS CAGR | OOS Sharpe [95% CI] | Δ vs SPY [CI] | Δ vs QQQ [CI] | Δ vs RSP [CI] | BH q (Sharpe>0) | BH q (ΔSPY>0) | β SPY / QQQ | SPY α %/yr (t) | Turnover/yr | OOS Sharpe ex-top-5 | Slot price cov. |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F1_count_top10_ew | 0.44 | 31.0% | 1.09 [0.19, 2.03] | +0.15 [-0.31, +0.60] | +0.06 [-0.35, +0.49] | +0.45 [-0.41, +1.33] | 0.043 | 0.721 | 1.29 / 0.96 | 6.2 (1.11) | 0.94 | 0.71 | 97.5% |
| F1_count_top10_cw | 0.40 | 33.2% | 1.16 [0.27, 2.08] | +0.22 [-0.25, +0.65] | +0.12 [-0.26, +0.53] | +0.52 [-0.33, +1.38] | 0.043 | 0.569 | 1.30 / 0.97 | 7.8 (1.37) | 0.90 | 0.72 | 97.5% |
| F1_count_top20_ew | 0.41 | 26.9% | 0.97 [0.12, 1.92] | +0.02 [-0.40, +0.40] | -0.07 [-0.48, +0.31] | +0.32 [-0.46, +1.06] | 0.055 | 0.978 | 1.32 / 0.99 | 2.6 (0.54) | 1.20 | 0.76 | 94.9% |
| F1_count_top20_cw | 0.39 | 29.5% | 1.06 [0.19, 2.01] | +0.12 [-0.27, +0.45] | +0.03 [-0.34, +0.36] | +0.42 [-0.36, +1.17] | 0.043 | 0.721 | 1.31 / 0.99 | 4.7 (0.99) | 1.08 | 0.81 | 94.9% |
| F1_count_top30_ew | 0.29 | 21.2% | 0.77 [-0.08, 1.71] | -0.18 [-0.67, +0.26] | -0.27 [-0.78, +0.19] | +0.12 [-0.69, +0.85] | 0.094 | 0.998 | 1.31 / 0.98 | -1.9 (-0.39) | 1.17 | 0.59 | 93.0% |
| F1_count_top30_cw | 0.30 | 24.6% | 0.89 [0.01, 1.83] | -0.05 [-0.52, +0.33] | -0.14 [-0.59, +0.26] | +0.25 [-0.55, +0.98] | 0.059 | 0.998 | 1.31 / 0.99 | 0.8 (0.17) | 1.06 | 0.65 | 93.0% |
| F1_count_top50_ew | 0.26 | 21.7% | 0.84 [-0.08, 1.83] | -0.10 [-0.62, +0.33] | -0.20 [-0.77, +0.31] | +0.20 [-0.52, +0.84] | 0.084 | 0.998 | 1.23 / 0.89 | -0.8 (-0.20) | 1.22 | 0.74 | 90.9% |
| F1_count_top50_cw | 0.28 | 24.2% | 0.92 [0.03, 1.89] | -0.02 [-0.50, +0.37] | -0.11 [-0.62, +0.33] | +0.28 [-0.48, +0.97] | 0.059 | 0.998 | 1.26 / 0.92 | 0.9 (0.23) | 1.10 | 0.75 | 90.9% |
| F1_sumw_top10_ew | 0.59 | 34.0% | 1.27 [0.40, 2.24] | +0.33 [-0.10, +0.75] | +0.24 [-0.20, +0.69] | +0.63 [-0.12, +1.41] | 0.043 | 0.435 | 1.20 / 0.86 | 9.5 (1.84) | 1.00 | 1.10 | 95.0% |
| F1_sumw_top10_cw | 0.53 | 34.7% | 1.28 [0.40, 2.23] | +0.34 [-0.14, +0.77] | +0.24 [-0.23, +0.67] | +0.64 [-0.16, +1.43] | 0.043 | 0.435 | 1.21 / 0.87 | 10.0 (1.84) | 0.92 | 1.16 | 95.0% |
| F1_sumw_top20_ew | 0.43 | 27.2% | 1.15 [0.27, 2.11] | +0.21 [-0.16, +0.60] | +0.12 [-0.40, +0.70] | +0.51 [-0.18, +1.18] | 0.043 | 0.569 | 1.09 / 0.76 | 5.3 (1.45) | 0.81 | 0.96 | 94.7% |
| F1_sumw_top20_cw | 0.43 | 29.7% | 1.22 [0.31, 2.17] | +0.27 [-0.11, +0.63] | +0.18 [-0.31, +0.67] | +0.57 [-0.14, +1.26] | 0.043 | 0.435 | 1.13 / 0.80 | 6.8 (1.74) | 0.75 | 1.07 | 94.7% |
| F1_sumw_top30_ew | 0.47 | 26.6% | 1.19 [0.32, 2.18] | +0.25 [-0.12, +0.61] | +0.15 [-0.37, +0.72] | +0.55 [-0.06, +1.17] | 0.043 | 0.459 | 1.05 / 0.73 | 5.3 (1.76) | 0.92 | 1.07 | 93.9% |
| F1_sumw_top30_cw | 0.46 | 29.1% | 1.25 [0.38, 2.23] | +0.30 [-0.04, +0.63] | +0.21 [-0.27, +0.71] | +0.61 [-0.06, +1.26] | 0.043 | 0.435 | 1.10 / 0.77 | 6.7 (2.05) | 0.81 | 1.13 | 93.9% |
| F2_newinit_top10_q | 0.02 | 12.7% | 0.40 [-0.54, 1.43] | -0.54 [-1.35, +0.16] | -0.64 [-1.38, +0.02] | -0.24 [-1.26, +0.65] | 0.294 | 0.998 | 1.46 / 1.12 | -9.4 (-0.94) | 3.68 | 0.20 | 84.2% |
| F2_weightinc_top10_q | 0.01 | 11.9% | 0.41 [-0.53, 1.36] | -0.53 [-1.19, +0.03] | -0.63 [-1.30, -0.02] | -0.23 [-1.12, +0.56] | 0.281 | 0.998 | 1.21 / 0.87 | -8.3 (-1.28) | 3.19 | -0.01 | 88.3% |
| F2_newinit_top20_q | 0.11 | 14.9% | 0.49 [-0.41, 1.46] | -0.45 [-1.09, +0.09] | -0.54 [-1.18, -0.01] | -0.15 [-1.01, +0.59] | 0.241 | 0.998 | 1.34 / 1.01 | -6.9 (-0.90) | 3.69 | 0.26 | 82.8% |
| F2_weightinc_top20_q | 0.26 | 13.3% | 0.47 [-0.42, 1.39] | -0.47 [-1.05, +0.01] | -0.57 [-1.17, +0.00] | -0.17 [-0.95, +0.53] | 0.241 | 0.998 | 1.25 / 0.91 | -7.7 (-1.37) | 2.94 | 0.18 | 87.8% |
| F3_LS_newinit_vs_exits_top10 | -0.05 | -3.3% | -0.47 [-1.43, 0.54] | -1.41 [-2.61, -0.33] | -1.51 [-2.62, -0.47] | -1.11 [-2.45, +0.13] | 0.929 | 0.998 | 0.11 / 0.14 | -8.4 (-1.16) | 3.79 | -0.66 | 84.2% |
| F3_LS_weightinc_vs_cuts_top10 | -1.02 | 5.1% | 0.09 [-0.87, 1.05] | -0.85 [-2.11, +0.32] | -0.94 [-2.12, +0.19] | -0.55 [-1.92, +0.63] | 0.540 | 0.998 | 0.08 / 0.08 | -0.4 (-0.10) | 3.04 | -0.18 | 88.3% |
| F3_LS_newinit_vs_exits_top20 | -0.47 | -1.6% | -0.63 [-1.51, 0.25] | -1.57 [-2.71, -0.55] | -1.66 [-2.71, -0.69] | -1.27 [-2.51, -0.19] | 0.985 | 0.998 | 0.06 / 0.08 | -6.6 (-1.44) | 3.72 | -0.91 | 82.8% |
| F3_LS_weightinc_vs_cuts_top20 | -0.89 | 4.1% | -0.05 [-1.18, 0.99] | -0.99 [-2.34, +0.24] | -1.09 [-2.42, +0.15] | -0.69 [-2.08, +0.55] | 0.641 | 0.998 | 0.08 / 0.08 | -1.4 (-0.43) | 2.89 | -0.08 | 87.8% |
| F3_crowdfade_short_top20crowded_long_SPY | -0.32 | -1.6% | -1.09 [-2.08, -0.18] | -2.04 [-3.67, -0.57] | -2.13 [-3.83, -0.56] | -1.73 [-3.25, -0.42] | 0.985 | 0.998 | -0.15 / -0.15 | -3.9 (-1.55) | 0.72 | -1.23 | n/a |
| F3_crowdfade_long_uncrowded20_short_top20crowded | -0.24 | -7.0% | -0.78 [-1.68, 0.03] | -1.72 [-2.94, -0.63] | -1.81 [-3.14, -0.66] | -1.42 [-2.50, -0.42] | 0.985 | 0.998 | -0.03 / -0.08 | -10.5 (-1.49) | 2.34 | -1.52 | 61.9% |
| F4_fund_of_funds_top5 | 0.38 | 22.9% | 1.01 [0.16, 1.97] | +0.07 [-0.22, +0.33] | -0.02 [-0.53, +0.46] | +0.37 [-0.18, +0.91] | 0.048 | 0.765 | 1.07 / 0.75 | 1.9 (0.77) | 0.97 | 0.83 | 89.9% |
| F4_fund_of_funds_top10 | 0.35 | 22.2% | 1.00 [0.18, 1.94] | +0.06 [-0.24, +0.32] | -0.03 [-0.52, +0.46] | +0.36 [-0.18, +0.87] | 0.048 | 0.765 | 1.05 / 0.72 | 1.7 (0.69) | 0.92 | 0.83 | 87.0% |
| F2_event_top10_fresh_init_63d | 0.22 | 13.6% | 0.52 [-0.31, 1.41] | -0.43 [-1.01, +0.10] | -0.52 [-1.24, +0.18] | -0.13 [-0.68, +0.41] | 0.196 | 0.998 | 1.06 / 0.72 | -5.3 (-0.95) | 4.73 | 0.29 | n/a |

Year by year, OOS total returns:

| Sleeve | 2023 | 2024 | 2025 | 2026 YTD | OOS Sharpe @20bps | OOS MaxDD | Top-5 contributors |
|---|---|---|---|---|---|---|---|
| F1_count_top10_ew | +65.0% | +45.2% | +23.3% | -1.4% | 1.09 | -26.3% | MSFT, META, AMZN, TSM, V |
| F1_count_top10_cw | +69.7% | +44.5% | +22.5% | +3.8% | 1.15 | -26.3% | MSFT, AMZN, META, TSM, V |
| F1_count_top20_ew | +50.5% | +38.3% | +29.4% | -4.6% | 0.95 | -24.7% | MSFT, GOOGL, META, NVDA, AMZN |
| F1_count_top20_cw | +56.6% | +39.7% | +27.9% | -0.3% | 1.05 | -24.0% | MSFT, AMZN, META, TSM, V |
| F1_count_top30_ew | +46.7% | +37.2% | +25.1% | -15.0% | 0.75 | -26.2% | MSFT, GOOGL, GOOG, META, NVDA |
| F1_count_top30_cw | +53.0% | +38.4% | +25.0% | -9.7% | 0.88 | -24.4% | MSFT, AMZN, META, TSM, V |
| F1_count_top50_ew | +47.6% | +37.9% | +21.9% | -12.2% | 0.83 | -23.8% | KKR, VRT, MSFT, GOOGL, GOOG |
| F1_count_top50_cw | +52.2% | +39.2% | +22.9% | -9.4% | 0.91 | -23.0% | MSFT, AMZN, META, TSM, V |
| F1_sumw_top10_ew | +58.6% | +43.0% | +32.5% | +6.3% | 1.26 | -23.3% | META, MSFT, GOOG, AAPL, AMZN |
| F1_sumw_top10_cw | +57.2% | +41.2% | +35.0% | +8.8% | 1.27 | -23.0% | MSFT, AMZN, META, GOOG, AAPL |
| F1_sumw_top20_ew | +45.4% | +42.2% | +22.2% | +2.7% | 1.14 | -21.8% | AAPL, META, MSFT, GRBK, GOOG |
| F1_sumw_top20_cw | +47.8% | +40.6% | +26.8% | +6.4% | 1.21 | -21.7% | MSFT, AMZN, META, AAPL, GOOG |
| F1_sumw_top30_ew | +39.8% | +39.3% | +28.1% | +2.2% | 1.18 | -20.4% | AAPL, MSFT, META, CMG, GRBK |
| F1_sumw_top30_cw | +43.8% | +39.5% | +30.0% | +5.6% | 1.24 | -21.0% | MSFT, AMZN, META, AAPL, GOOG |
| F2_newinit_top10_q | +60.5% | +44.0% | +11.1% | -37.4% | 0.37 | -52.9% | ARM, SHOP, SNOW, AMZN, NVDA |
| F2_weightinc_top10_q | +30.2% | +17.6% | +23.4% | -17.3% | 0.38 | -29.9% | META, AMZN, MSFT, NTRA, GOOG |
| F2_newinit_top20_q | +45.9% | +37.3% | +10.3% | -21.6% | 0.46 | -33.5% | TSLA, META, SHOP, AMD, ARM |
| F2_weightinc_top20_q | +33.2% | +8.5% | +21.0% | -6.1% | 0.44 | -28.5% | AMZN, NVDA, META, MSFT, CRM |
| F3_LS_newinit_vs_exits_top10 | +14.2% | +7.9% | +3.2% | -31.2% | -0.52 | -43.3% | ARM, AMZN, SOFI, SHOP, SNOW |
| F3_LS_weightinc_vs_cuts_top10 | +7.8% | -0.4% | +15.2% | -1.5% | 0.02 | -10.8% | AMZN, UPST, NTRA, GEV, NFLX |
| F3_LS_newinit_vs_exits_top20 | +4.4% | +6.9% | -2.9% | -13.5% | -0.70 | -22.7% | TSLA, ARM, SHOP, TEAM, AMD |
| F3_LS_weightinc_vs_cuts_top20 | +4.2% | -5.0% | +9.4% | +8.1% | -0.14 | -10.4% | AMZN, UPST, CRM, BA, RUN |
| F3_crowdfade_short_top20crowded_long_SPY | -6.5% | -4.1% | -3.5% | +8.2% | -1.12 | -14.7% | RIVN, XYZ, ZM, FLUT, CRWD |
| F3_crowdfade_long_uncrowded20_short_top20crowded | -15.9% | -8.5% | +1.3% | -3.8% | -0.81 | -34.0% | PEPG, JOBY, API, NUVB, VIPS |
| F4_fund_of_funds_top5 | +32.8% | +31.1% | +24.9% | +4.3% | 1.00 | -20.2% | AMZN, MSFT, META, GME, NVDA |
| F4_fund_of_funds_top10 | +36.6% | +27.0% | +21.8% | +4.8% | 0.99 | -19.7% | MSFT, AMZN, META, NVDA, GOOG |
| F2_event_top10_fresh_init_63d | +19.0% | +3.8% | -2.1% | +37.3% | 0.47 | -24.4% | DOCN, META, NFLX, SOFI, OVV |
| SPY | +26.2% | +24.9% | +17.7% | +9.8% | | | |
| QQQ | +54.9% | +25.6% | +20.8% | +11.4% | | | |
| RSP | +13.7% | +12.8% | +11.2% | +15.5% | | | |

## 6. Interpretation

- **Consensus longs are concentrated mega-cap growth beta.** Count-ranked consensus has SPY beta 1.23-1.32 and QQQ beta 0.89-0.99. Summed-weight consensus has SPY beta 1.05-1.21. Its top contributors are MSFT, AMZN, META, AAPL and GOOG. The OOS excess Sharpe CIs above 0 (smallest BH q 0.043) only show that equities beat T-bills. They are not evidence of copying alpha.
- **No sleeve beats SPY or QQQ with CI > 0.** The best is summed-weight top-10 conviction-weighted: +0.34 [-0.14, +0.77] vs SPY and +0.24 [-0.23, +0.67] vs QQQ. Its SPY alpha is +10.0%/yr (t = 1.84). Removing its top-5 contributors leaves Sharpe 1.16, still above SPY's 0.94 as a point estimate only. In 2026 YTD it returned +8.8% vs SPY +9.8%.
- **The IS period does not support the OOS point estimates.** In IS, summed-weight top-10 EW had Sharpe 0.59 vs SPY 0.46, and the count top-10 had 0.44. The OOS outperformance is concentrated in the 2023-2025 mega-cap rally.
- **Fresh initiations and conviction increases lag badly.** Quarterly initiation and weight-increase sleeves have OOS Sharpe 0.40-0.49 and trail SPY by -0.45 to -0.54. They lost 6-37% in 2026 YTD. The event-driven top-10 fresh-initiation sleeve has Sharpe 0.52 [-0.31, 1.41], -0.43 vs SPY.
- **Long-short and crowding fade lose.** All four L/S sleeves have OOS Sharpe between -0.63 and +0.09. Both crowding-fade controls are negative: short the top-20 crowded vs long SPY is -1.09 [-2.08, -0.18]. Crowded hedge-fund names kept winning, so fading them lost money.
- **Costs barely matter for quarterly consensus** (turnover about 0.8-1.2x/yr; 20 bps changes Sharpe by <= 0.02). They matter more for initiation sleeves (turnover 3-4.7x/yr), which already trail SPY at 10 bps.
- Break-even costs vs zero return are very high for long-only equity sleeves (900-1,900 bps/side) because they earn the equity premium. That figure is not evidence of edge.

## 7. Limitations and open questions

- Survivorship in prices: about 3% of OOS top-50 consensus slots and about 14% of IS slots lack prices, mostly acquired names. See the audit in section 2.
- 13F shows long US-listed equity only. It excludes shorts, non-US listings, and confidential treatment.
- The roster is 20 famous funds. Copying the aggregate of all 13F filers, or a point-in-time "best manager" selection, was not tested.
- Position changes are measured quarter over quarter at the report dates, so intra-quarter trades are invisible.
- Taxes on quarterly turnover are not modeled.

## 8. Verdict

**NO-GO.** 0/27 sleeves meet OOS excess-Sharpe CI > 0 AND beat SPY and QQQ with CI > 0 AND BH q < 0.05 at 10 bps/side. The conditional robustness checks (20 bps, +3-day delay) were therefore not triggered. The 20 bps results are shown anyway and are essentially unchanged.
