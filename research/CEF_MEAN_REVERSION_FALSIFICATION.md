# US Closed-End Fund Mean-Reversion, December Tax-Loss / January Rebound, and Within-Sector Reversal: Falsification

**Verdict: NO-GO.** None of the 76 pre-registered sleeves clears the bar of an OOS excess-Sharpe 95% CI above 0 **and** Benjamini-Hochberg q < 0.05. The smallest BH q is 0.676. Only one sleeve has an OOS CI above 0: within-sector long/short reversal, rebalanced every 5 days on a 60-day lookback (`REV_ls_reb5_lb60`). Its OOS Sharpe is 0.86 [0.05, 1.68], p = 0.021, q = 0.676. It fails on every other check: in-sample Sharpe -0.08, full-sample Sharpe 0.24 [-0.21, 0.67], OOS Sharpe 0.01 at 20 bps/side, and 49% of its OOS log growth comes from 2022.

$0 live capital, $0 BigQuery, $0 paid APIs. Script: `research/cef_mean_reversion_falsification.py`.

Reproduce:
```
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/cef_mean_reversion_falsification.py
```

## Setup

- **Data:** Real Yahoo Finance daily `open`, `close`, `adjclose` (total return including distributions) for 35 CEFs and 5 ETFs, 2009-01-02 to 2026-12-24. DGS3MO comes from `data/spl117`. The cached Yahoo JSONs were trimmed to 2009+ to stay inside the disk budget.
- **Universe:**
  - Muni (benchmark MUB): NEA, NAD, NVG, NZF, NUV, VMO, VGM, MUA
  - Credit/HY/multi-sector (benchmark HYG): PDI, PTY, PCN, GOF, HYT, BKT, EFR, DSU
  - US equity/covered-call (benchmark SPY): USA, GAB, ADX, CET, RVT, BST, EOS, ETY, EXG, EOI, EVT, ETV, BDJ, CII
  - Utility/REIT/infra (benchmark 50% XLU + 50% VNQ): UTF, UTG, RQI, RNP, DNP
- **Sample:** 2010-01-04 to 2026-12-24. In-sample (IS) is 2010-2020. Held-out out-of-sample (OOS) is 2021-01-04 to 2026-12-24.
- **Execution / anti-lookahead:** Every signal is computed at the day t close and traded at the **day t+1 open**. The adjusted open is `open * adjclose / close`. Checks on that ratio:
  - `adjclose/close` equals 1.0 on the last day for every ticker.
  - It never falls by more than 0.1% in a day. The tiny decreases that do occur are 6-decimal rounding.
  - The identity (1 + overnight) * (1 + intraday) = (1 + close-to-close) holds with max error 0.
  - Engine check: buying SPY at a close and holding reproduces SPY adjclose returns to 2e-16. A 10 bps cost on entry produces a 9.98 bps drag.
  - Splits (including the BKT and DSU 1:3 reverse splits and the XLU 2:1) are already adjusted in Yahoo open/close, with no jumps.
  - No missing days after inception, no bad opens. PDI starts 2012-05-25 and BST starts 2014-10-29; both are excluded until they have history.
- **Stale-open caveat:** The Yahoo open equals the prior close on 6-24% of days for CEFs (for example BKT 24%, DSU 22%, NUV 20%), versus 1-5% for the ETFs. Some of these are stale or indicative opens. Where that happens, a "t+1 open" fill partly behaves like a t-close fill and can carry some bid-ask bounce. The t+1 close robustness check covers this.
- **Costs:**
  - 10 bps/side primary, charged on traded notional. 20 bps/side stress for all sleeves; 30 bps/side for diagnostics.
  - Short borrow: 100 bps/yr on sector-ETF hedges (50/200 sensitivity). 250 bps/yr on individual CEF shorts in the L/S reversal sleeves (500 stress).
  - Cash and short proceeds earn DGS3MO. Sharpe is excess over DGS3MO.
- **Statistics:** 20-day circular block bootstrap, 2,000 draws, for the Sharpe 95% CI and a one-sided p-value on mean excess return. BH FDR is applied across all 76 pre-registered sleeves on OOS p-values.

## Pre-registered sleeves (76)

1. **CEF-vs-benchmark z-score mean reversion (32):**
   - Spread: raw log spread, or beta-adjusted cumulative residual using a trailing 120d beta lagged one day.
   - Z window: 20d or 60d. Entry: Z < -1.5 or Z < -2.0. Exit: Z >= 0, or max hold of 20d or 40d.
   - Modes: hedged (long CEF / short sector benchmark, beta-scaled for the beta spread) and long-only.
   - Sizing: equal weight across active positions, 10% single-name cap.
   - After a max-hold exit, a CEF cannot re-enter until its Z recovers to >= -threshold.
2. **December tax-loss to January rebound (32):**
   - Signal: Dec 10 or Dec 15 close (last trading day on or before).
   - Selection: negative YTD total return, or bottom half of YTD within sector.
   - Universe: all CEFs, or muni + credit only.
   - Entry: next trading day open. Exit: Jan 20 or Jan 31 close.
   - Modes: long-only (T-bills otherwise) and hedged vs the sector benchmark.
3. **Within-sector reversal (12):**
   - Rebalance: every 5 or every 20 trading days. Lookback: 5, 20 or 60 days.
   - Trade: long bottom-2 / short top-2 per sector, entered at the t+1 open.
   - Modes: long-only losers hedged with the sector ETF, and full L/S with 250 bps/yr CEF borrow.

## Benchmarks

| Benchmark | IS CAGR | IS Sharpe | OOS CAGR | OOS Sharpe [95% CI] | OOS MaxDD |
|---|---|---|---|---|---|
| SPY | 13.89% | 0.81 | 13.65% | 0.64 [-0.05, 1.34] | -24.5% |
| EW CEF basket (monthly rebalanced, 10 bps) | 10.90% | 0.80 | 5.58% | 0.23 [-0.66, 1.13] | -24.8% |
| DGS3MO T-bills | 0.56% | n/a | 3.52% | n/a | n/a |

## Results

### 1. Z-score mean reversion: NO-GO
- **Hedged (market-neutral), 16 sleeves:** OOS Sharpe ranges from **-1.05 to -0.38**. IS Sharpe ranges from -0.22 to 0.21. Once the sector beta is hedged out, the relative-discount proxy does not mean-revert enough to pay 10 bps/side plus 100 bps/yr borrow. Several hedged sleeves have OOS CIs entirely below 0.
- **Long-only, 16 sleeves:** OOS Sharpe ranges from **0.06 to 0.27**, and every CI spans 0. Correlation to SPY is 0.70-0.80, so these sleeves are mostly CEF market beta held part of the time. The best one, `MR_longonly_raw_z60_e2.0_h40`, has OOS Sharpe 0.27 [-0.50, 1.15] and CAGR 5.84%. That is about the same as the passive EW CEF basket (Sharpe 0.23, CAGR 5.58%) and far below SPY (0.64). At 20 bps/side it falls to 0.08.

### 2. December tax-loss to January rebound: NO-GO
- **Portfolio level:** OOS Sharpe ranges from -0.03 to 0.52, and every CI spans 0. The best is `DEC_hedged_dec15_bottom_all_jan31` at 0.52 [-0.42, 1.37].
- **Why the Sharpe overstates it:** These sleeves sit in T-bills for about 10.5 months a year. Their OOS CAGR is only 3.4-4.8%, against 3.52% for T-bills, so the excess is at most about 1.3 pp/yr.
- **Event level:** The hedged January windows do show a small positive tilt OOS. The best hedged sleeves average about +0.6 to +0.8 pp excess per event, positive in 4-5 of 6 OOS events. But there are only 6 OOS events, the tilt is smaller than in IS (IS hedged means up to +2.0 pp), and a round trip costs 0.4% at 10 bps/side on a hedged book.
- **Tradability:** With one trade a year and roughly 1 pp of gross excess, this cannot be a standalone edge.

### 3. Within-sector reversal: NO-GO
- **Long losers hedged with the sector ETF (avoids CEF shorts):** OOS Sharpe ranges from -0.13 to 0.45. The best, `REV_losers_hedged_reb5_lb60`, is 0.45 [-0.42, 1.35], with correlation 0.63 to SPY.
- **Full L/S:**
  - Short lookbacks lose: lb5 and lb20 at 5-day rebalancing have OOS Sharpe -0.57 and -0.31.
  - 60d lookback: reb5 has OOS Sharpe **0.86 [0.05, 1.68]** (p = 0.021, q = 0.676) and reb20 has 0.63 [-0.16, 1.33].

**Adversarial checks on `REV_ls_reb5_lb60`** (run as diagnostics even though the sleeve failed BH):

| Check | IS Sharpe | OOS Sharpe |
|---|---|---|
| Primary (t+1 open, 10 bps/side, 250 bps CEF borrow) | -0.08 | 0.86 [0.05, 1.68] |
| t+1 close entry | -0.32 | 0.49 [-0.27, 1.24] |
| 20 bps/side | -0.89 | 0.01 |
| 30 bps/side | -1.65 | -0.81 |
| 500 bps/yr CEF borrow | -0.44 | 0.49 |
| Drop top-2 contributors (PCN, UTF) | -0.11 | 0.53 [-0.20, 1.25] |
| Zero cost, zero borrow (gross) | 1.11 | 2.10 |
| 5 bps/side | 0.33 | 1.30 |
| Same-close execution (exposed to bid-ask bounce) | 0.09 | 0.97 |
| Full sample 2010-2026 | 0.24 [-0.21, 0.67] | |

- **Year concentration:** OOS calendar returns are 2021 -2.8%, **2022 +30.2%**, 2023 +12.3%, 2024 +6.8%, 2025 +1.3%, 2026 +11.7%. 2022 contributes **49%** of OOS log growth. Excluding 2022, the OOS Sharpe is 0.33.
- **Sector breakdown (OOS Sharpe):** muni 0.63 [-0.06, 1.37], credit 0.58 [-0.19, 1.34], equity 0.17 [-0.53, 0.87], utility/REIT 0.62 [-0.13, 1.38]. No sector is significant on its own. Credit and utility/REIT made +47-48% in 2022.
- **Turnover and costs:** Turnover is about 58x per year, so 10 bps/side costs roughly 5.8%/yr. The gross reversal is real (gross OOS Sharpe 2.10), but it is a high-turnover effect that retail CEF spreads consume. It was also weaker in IS (gross IS Sharpe 1.11, net -0.08).
- **Borrow:** Shorting individual CEFs is often hard to borrow or impossible at retail brokers. At 500 bps/yr the OOS Sharpe drops to 0.49.

## Multiple testing
- 76 pre-registered sleeves. Smallest OOS BH q = **0.676**.
- Sleeves with OOS CI > 0: 1 (`REV_ls_reb5_lb60`), and it fails BH and every robustness check.

## Caveats and unanswered questions
- **Survivorship bias:** The universe is today's liquid CEFs. CEFs that were merged, liquidated, or converted are missing. This biases long-only results upward, which makes the long-only NO-GO stronger. For L/S and hedged sleeves the direction is unclear, but those already fail.
- **Discount proxy:** We have no NAV history, so the "discount" is a price-vs-sector-ETF proxy. True discount z-scores from issuer or CEF Connect NAV could behave differently. Given the hedged proxy sleeves are all negative OOS, and true discounts mean-revert slowly, this is low priority.
- **Execution prices:** Yahoo opens are sometimes stale (see above). Actual retail fills at the open in thin CEFs would likely be worse than the modeled 10 bps/side, not better.
- **Capacity and borrow:** Hard-to-borrow CEF shorts and locate availability were not modeled beyond the borrow fee grid.

## Capital and cost
$0 live capital, $0 BigQuery, $0 paid APIs. `data/spl128` holds about 2.7 MB of cached Yahoo JSONs and results (gitignored).

## Full sleeve tables

Sharpe is excess over DGS3MO. Yearly columns are calendar total returns.

### Table A. Z-score mean reversion (32 sleeves)
| Sleeve | IS CAGR | IS Sharpe [95% CI] | OOS CAGR | OOS vol | OOS Sharpe [95% CI] | OOS p | BH q | OOS MaxDD | corr SPY | OOS Sharpe @20bps | OOS yearly 2021/22/23/24/25/26 (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `MR_hedged_raw_z20_e1.5_h20` | -0.13% | -0.05 [-0.54, 0.45] | -2.02% | 5.5% | -0.98 [-1.78, -0.15] | 0.989 | 0.992 | -17.4% | 0.12 | -2.58 | -2.1 / -0.4 / -4.1 / 6.4 / -0.7 / -10.4 |
| `MR_longonly_raw_z20_e1.5_h20` | 8.24% | 0.62 [0.02, 1.44] | 3.70% | 10.4% | 0.07 [-0.81, 1.00] | 0.425 | 0.681 | -19.1% | 0.78 | -0.43 | 13.3 / -9.2 / 5.5 / 17.1 / 4.3 / -6.4 |
| `MR_hedged_raw_z20_e1.5_h40` | 0.68% | 0.05 [-0.40, 0.56] | -2.15% | 5.6% | -0.97 [-1.76, -0.13] | 0.989 | 0.992 | -18.0% | 0.12 | -2.46 | -1.7 / 0.1 / -4.7 / 5.1 / -0.4 / -10.6 |
| `MR_longonly_raw_z20_e1.5_h40` | 9.19% | 0.67 [0.05, 1.54] | 3.95% | 10.6% | 0.09 [-0.78, 0.98] | 0.415 | 0.681 | -19.5% | 0.79 | -0.37 | 15.0 / -7.9 / 5.3 / 17.4 / 3.3 / -7.0 |
| `MR_hedged_raw_z20_e2.0_h20` | 1.38% | 0.15 [-0.29, 0.72] | -0.23% | 5.0% | -0.71 [-1.60, 0.15] | 0.946 | 0.992 | -15.2% | 0.14 | -1.94 | -0.8 / 2.2 / -2.5 / 7.0 / 2.5 / -9.0 |
| `MR_longonly_raw_z20_e2.0_h20` | 6.69% | 0.53 [-0.03, 1.44] | 4.20% | 9.1% | 0.12 [-0.79, 1.01] | 0.379 | 0.676 | -15.5% | 0.72 | -0.26 | 10.1 / -6.2 / 5.6 / 15.6 / 7.6 / -5.9 |
| `MR_hedged_raw_z20_e2.0_h40` | 1.81% | 0.21 [-0.24, 0.79] | -0.11% | 5.2% | -0.65 [-1.50, 0.24] | 0.925 | 0.992 | -14.2% | 0.13 | -1.77 | -0.5 / 1.5 / -3.2 / 6.6 / 2.5 / -7.0 |
| `MR_longonly_raw_z20_e2.0_h40` | 7.63% | 0.59 [-0.02, 1.53] | 4.42% | 9.5% | 0.14 [-0.69, 1.01] | 0.366 | 0.676 | -16.3% | 0.73 | -0.21 | 11.5 / -7.2 / 5.8 / 17.1 / 6.4 / -5.1 |
| `MR_hedged_raw_z60_e1.5_h20` | 0.13% | -0.02 [-0.44, 0.48] | -1.36% | 5.2% | -0.91 [-1.72, -0.10] | 0.989 | 0.992 | -13.0% | 0.13 | -1.92 | -1.5 / -3.5 / -2.7 / 6.6 / 0.4 / -7.0 |
| `MR_longonly_raw_z60_e1.5_h20` | 5.36% | 0.41 [-0.15, 1.20] | 4.70% | 9.8% | 0.16 [-0.72, 1.04] | 0.355 | 0.676 | -17.2% | 0.78 | -0.14 | 8.5 / -7.7 / 9.1 / 13.4 / 6.6 / -0.4 |
| `MR_hedged_raw_z60_e1.5_h40` | 0.81% | 0.07 [-0.35, 0.59] | -0.31% | 5.4% | -0.67 [-1.44, 0.14] | 0.940 | 0.992 | -11.9% | 0.14 | -1.46 | -0.8 / -1.5 / -1.0 / 7.2 / 2.0 / -7.2 |
| `MR_longonly_raw_z60_e1.5_h40` | 6.98% | 0.51 [-0.09, 1.30] | 5.35% | 10.6% | 0.22 [-0.61, 1.06] | 0.314 | 0.676 | -17.9% | 0.80 | -0.02 | 10.7 / -9.9 / 13.2 / 16.8 / 7.5 / -3.8 |
| `MR_hedged_raw_z60_e2.0_h20` | 1.34% | 0.15 [-0.28, 0.71] | 0.72% | 4.9% | -0.54 [-1.42, 0.35] | 0.893 | 0.992 | -12.5% | 0.15 | -1.32 | 0.4 / 4.0 / -0.2 / 5.2 / 3.2 / -7.7 |
| `MR_longonly_raw_z60_e2.0_h20` | 3.98% | 0.33 [-0.22, 1.10] | 5.25% | 9.0% | 0.23 [-0.67, 1.05] | 0.289 | 0.676 | -13.1% | 0.72 | -0.01 | 7.6 / -0.1 / 10.1 / 9.5 / 9.1 / -4.1 |
| `MR_hedged_raw_z60_e2.0_h40` | 1.57% | 0.17 [-0.24, 0.78] | 1.38% | 5.1% | -0.38 [-1.19, 0.49] | 0.810 | 0.992 | -12.1% | 0.15 | -1.03 | 0.7 / 4.6 / 1.4 / 6.9 / 1.4 / -6.3 |
| `MR_longonly_raw_z60_e2.0_h40` | 5.59% | 0.42 [-0.17, 1.23] | 5.84% | 10.0% | 0.27 [-0.50, 1.15] | 0.258 | 0.676 | -16.0% | 0.76 | 0.08 | 10.0 / -3.5 / 15.0 / 12.2 / 8.7 / -5.7 |
| `MR_hedged_beta_z20_e1.5_h20` | -1.26% | -0.22 [-0.71, 0.27] | -2.26% | 5.4% | -1.05 [-1.94, -0.21] | 0.992 | 0.992 | -19.0% | 0.25 | -2.67 | -2.0 / -0.1 / -2.6 / 6.0 / -3.6 / -10.5 |
| `MR_longonly_beta_z20_e1.5_h20` | 5.34% | 0.41 [-0.13, 1.17] | 3.61% | 10.4% | 0.06 [-0.80, 0.98] | 0.431 | 0.681 | -17.8% | 0.78 | -0.41 | 10.1 / -7.8 / 6.4 / 17.1 / 2.4 / -4.5 |
| `MR_hedged_beta_z20_e1.5_h40` | -0.73% | -0.14 [-0.67, 0.37] | -1.61% | 5.5% | -0.90 [-1.71, -0.09] | 0.989 | 0.992 | -16.6% | 0.26 | -2.41 | -1.1 / -0.2 / -2.0 / 5.8 / -3.6 / -8.2 |
| `MR_longonly_beta_z20_e1.5_h40` | 6.35% | 0.48 [-0.07, 1.27] | 4.21% | 10.7% | 0.12 [-0.76, 1.06] | 0.370 | 0.676 | -17.6% | 0.78 | -0.31 | 12.3 / -7.3 / 7.4 / 17.1 / 0.9 / -3.2 |
| `MR_hedged_beta_z20_e2.0_h20` | 0.22% | -0.01 [-0.49, 0.50] | 0.41% | 5.0% | -0.58 [-1.40, 0.25] | 0.911 | 0.992 | -13.0% | 0.24 | -1.79 | -1.9 / 4.4 / -2.6 / 8.3 / 0.6 / -5.7 |
| `MR_longonly_beta_z20_e2.0_h20` | 5.15% | 0.41 [-0.15, 1.27] | 5.34% | 9.4% | 0.23 [-0.66, 1.16] | 0.295 | 0.676 | -13.7% | 0.72 | -0.12 | 5.9 / -0.2 / 4.5 / 18.5 / 6.9 / -2.6 |
| `MR_hedged_beta_z20_e2.0_h40` | 0.72% | 0.06 [-0.44, 0.59] | 0.58% | 5.2% | -0.53 [-1.35, 0.32] | 0.892 | 0.992 | -11.9% | 0.24 | -1.66 | -0.6 / 2.4 / -2.8 / 8.6 / 0.2 / -3.8 |
| `MR_longonly_beta_z20_e2.0_h40` | 6.17% | 0.48 [-0.12, 1.31] | 5.53% | 9.7% | 0.25 [-0.59, 1.16] | 0.292 | 0.676 | -13.7% | 0.74 | -0.08 | 8.7 / -2.6 / 4.8 / 19.0 / 5.3 / -0.9 |
| `MR_hedged_beta_z60_e1.5_h20` | -0.63% | -0.14 [-0.58, 0.32] | 0.24% | 5.0% | -0.61 [-1.37, 0.17] | 0.941 | 0.992 | -14.4% | 0.23 | -1.65 | 0.5 / 1.1 / -0.3 / 8.6 / -0.3 / -7.6 |
| `MR_longonly_beta_z60_e1.5_h20` | 4.41% | 0.35 [-0.20, 1.05] | 4.93% | 9.8% | 0.19 [-0.63, 1.11] | 0.337 | 0.676 | -14.8% | 0.76 | -0.10 | 6.4 / -4.9 / 13.1 / 16.8 / 2.2 / -2.5 |
| `MR_hedged_beta_z60_e1.5_h40` | 0.24% | -0.01 [-0.46, 0.51] | 1.16% | 5.4% | -0.40 [-1.17, 0.35] | 0.849 | 0.992 | -12.2% | 0.24 | -1.23 | 2.5 / 2.0 / 0.9 / 9.6 / -0.6 / -6.9 |
| `MR_longonly_beta_z60_e1.5_h40` | 6.35% | 0.47 [-0.11, 1.23] | 5.39% | 10.9% | 0.22 [-0.62, 1.15] | 0.295 | 0.676 | -18.1% | 0.79 | -0.00 | 10.2 / -8.6 / 13.9 / 20.1 / 3.3 / -3.9 |
| `MR_hedged_beta_z60_e2.0_h20` | 0.25% | -0.01 [-0.44, 0.48] | 1.20% | 4.7% | -0.45 [-1.23, 0.35] | 0.875 | 0.992 | -11.7% | 0.23 | -1.24 | 2.7 / 5.7 / -1.3 / 5.7 / 2.4 / -7.4 |
| `MR_longonly_beta_z60_e2.0_h20` | 3.10% | 0.26 [-0.27, 0.98] | 5.41% | 8.8% | 0.25 [-0.55, 1.11] | 0.262 | 0.676 | -12.4% | 0.70 | 0.03 | 9.0 / 2.0 / 8.3 / 10.4 / 6.9 / -3.6 |
| `MR_hedged_beta_z60_e2.0_h40` | 1.23% | 0.13 [-0.28, 0.66] | 1.38% | 5.1% | -0.38 [-1.08, 0.38] | 0.842 | 0.992 | -12.6% | 0.25 | -1.03 | 3.4 / 6.3 / -0.3 / 7.4 / -2.0 / -6.1 |
| `MR_longonly_beta_z60_e2.0_h40` | 5.97% | 0.46 [-0.12, 1.22] | 5.37% | 10.2% | 0.23 [-0.60, 1.07] | 0.278 | 0.676 | -14.5% | 0.75 | 0.06 | 10.6 / -0.1 / 11.6 / 12.5 / 3.1 / -4.4 |

### Table B. December tax-loss to January rebound (32 sleeves)
| Sleeve | IS CAGR | IS Sharpe [95% CI] | OOS CAGR | OOS vol | OOS Sharpe [95% CI] | OOS p | BH q | OOS MaxDD | corr SPY | OOS Sharpe @20bps | OOS yearly 2021/22/23/24/25/26 (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `DEC_longonly_dec10_neg_all_jan20` | 2.17% | 0.45 [-0.38, 1.23] | 4.01% | 2.8% | 0.18 [-0.68, 1.05] | 0.341 | 0.676 | -6.6% | 0.15 | 0.13 | 0.9 / -4.0 / 13.1 / 3.5 / 7.6 / 3.6 |
| `DEC_hedged_dec10_neg_all_jan20` | 0.92% | 0.17 [-0.56, 0.81] | 3.49% | 2.0% | -0.00 [-0.75, 0.80] | 0.497 | 0.726 | -3.6% | 0.01 | -0.15 | -0.6 / -1.1 / 7.1 / 4.6 / 7.5 / 3.7 |
| `DEC_longonly_dec10_neg_all_jan31` | 3.42% | 0.72 [0.05, 1.43] | 4.58% | 3.2% | 0.34 [-0.47, 1.10] | 0.224 | 0.676 | -7.9% | 0.16 | 0.29 | -0.2 / -4.6 / 15.5 / 6.1 / 7.6 / 4.0 |
| `DEC_hedged_dec10_neg_all_jan31` | 1.42% | 0.36 [-0.24, 0.95] | 4.20% | 2.2% | 0.31 [-0.31, 1.03] | 0.180 | 0.676 | -2.9% | -0.01 | 0.17 | 0.1 / -0.5 / 8.1 / 7.0 / 7.5 / 3.2 |
| `DEC_longonly_dec10_neg_municredit_jan20` | 1.82% | 0.38 [-0.31, 1.03] | 4.21% | 2.6% | 0.27 [-0.67, 1.20] | 0.290 | 0.676 | -5.3% | 0.10 | 0.21 | 0.5 / -2.7 / 13.7 / 2.3 / 8.2 / 3.9 |
| `DEC_hedged_dec10_neg_municredit_jan20` | 1.27% | 0.27 [-0.32, 0.84] | 3.90% | 2.1% | 0.18 [-0.60, 0.95] | 0.343 | 0.676 | -3.0% | 0.06 | 0.04 | -0.0 / -0.4 / 9.2 / 3.3 / 7.9 / 3.6 |
| `DEC_longonly_dec10_neg_municredit_jan31` | 3.10% | 0.69 [0.13, 1.32] | 4.77% | 2.9% | 0.43 [-0.45, 1.30] | 0.173 | 0.676 | -6.1% | 0.11 | 0.38 | 0.2 / -3.3 / 15.0 / 4.7 / 8.2 / 4.5 |
| `DEC_hedged_dec10_neg_municredit_jan31` | 1.87% | 0.46 [-0.06, 1.00] | 4.60% | 2.4% | 0.45 [-0.25, 1.16] | 0.113 | 0.676 | -3.1% | 0.06 | 0.32 | 0.3 / 0.2 / 10.4 / 5.0 / 7.9 / 4.0 |
| `DEC_longonly_dec10_bottom_all_jan20` | 2.59% | 0.66 [-0.23, 1.59] | 4.03% | 3.2% | 0.17 [-0.78, 1.05] | 0.348 | 0.676 | -7.9% | 0.21 | 0.11 | 3.9 / -5.8 / 13.7 / 1.1 / 7.4 / 4.7 |
| `DEC_hedged_dec10_bottom_all_jan20` | 0.71% | 0.09 [-0.63, 0.73] | 3.74% | 1.7% | 0.14 [-0.65, 0.92] | 0.386 | 0.676 | -2.4% | -0.03 | -0.08 | 0.9 / -0.2 / 7.3 / 3.8 / 6.0 / 4.7 |
| `DEC_longonly_dec10_bottom_all_jan31` | 3.25% | 0.77 [0.03, 1.65] | 4.80% | 3.5% | 0.37 [-0.52, 1.28] | 0.209 | 0.676 | -7.8% | 0.25 | 0.32 | 2.2 / -5.7 / 16.3 / 3.1 / 8.2 / 5.7 |
| `DEC_hedged_dec10_bottom_all_jan31` | 1.32% | 0.38 [-0.27, 0.99] | 4.38% | 1.8% | 0.47 [-0.31, 1.32] | 0.118 | 0.676 | -2.4% | -0.03 | 0.26 | 1.1 / -0.0 / 8.5 / 5.7 / 6.5 / 4.6 |
| `DEC_longonly_dec10_bottom_municredit_jan20` | 2.74% | 0.82 [0.07, 1.51] | 3.67% | 2.8% | 0.07 [-0.94, 1.01] | 0.448 | 0.681 | -6.0% | 0.12 | -0.00 | 1.3 / -3.5 / 12.4 / 1.8 / 5.8 / 4.9 |
| `DEC_hedged_dec10_bottom_municredit_jan20` | 1.47% | 0.40 [-0.20, 0.91] | 3.43% | 2.1% | -0.03 [-0.88, 0.84] | 0.520 | 0.737 | -4.3% | 0.04 | -0.20 | 0.5 / -0.9 / 7.4 / 3.9 / 5.1 / 4.7 |
| `DEC_longonly_dec10_bottom_municredit_jan31` | 3.62% | 1.07 [0.40, 1.72] | 4.49% | 2.9% | 0.34 [-0.65, 1.24] | 0.247 | 0.676 | -6.2% | 0.13 | 0.27 | 1.4 / -3.3 / 13.6 / 4.2 / 6.6 / 5.0 |
| `DEC_hedged_dec10_bottom_municredit_jan31` | 2.12% | 0.65 [0.08, 1.18] | 4.26% | 2.3% | 0.32 [-0.45, 1.12] | 0.214 | 0.676 | -5.0% | 0.06 | 0.16 | 0.7 / 0.3 / 8.5 / 5.9 / 5.7 / 4.5 |
| `DEC_longonly_dec15_neg_all_jan20` | 3.13% | 0.74 [-0.11, 1.54] | 3.72% | 2.6% | 0.09 [-0.77, 0.91] | 0.424 | 0.681 | -5.9% | 0.13 | 0.03 | 1.5 / -3.5 / 9.7 / 4.5 / 6.3 / 4.0 |
| `DEC_hedged_dec15_neg_all_jan20` | 1.48% | 0.43 [-0.28, 1.03] | 3.49% | 1.9% | -0.01 [-0.73, 0.71] | 0.524 | 0.737 | -3.2% | -0.01 | -0.16 | -0.2 / -1.2 / 6.2 / 6.4 / 5.8 / 4.0 |
| `DEC_longonly_dec15_neg_all_jan31` | 4.36% | 0.99 [0.30, 1.68] | 4.40% | 2.9% | 0.30 [-0.60, 1.13] | 0.267 | 0.676 | -6.9% | 0.16 | 0.25 | 0.8 / -4.5 / 12.1 / 7.9 / 6.3 / 4.3 |
| `DEC_hedged_dec15_neg_all_jan31` | 2.00% | 0.63 [0.01, 1.21] | 4.29% | 2.1% | 0.37 [-0.43, 1.07] | 0.182 | 0.676 | -3.6% | -0.01 | 0.22 | 0.7 / -1.2 / 7.2 / 9.9 / 5.8 / 3.6 |
| `DEC_longonly_dec15_neg_municredit_jan20` | 2.74% | 0.70 [-0.06, 1.49] | 3.92% | 2.3% | 0.18 [-0.80, 1.10] | 0.360 | 0.676 | -5.1% | 0.10 | 0.12 | 1.2 / -2.6 / 12.5 / 1.9 / 6.7 / 4.3 |
| `DEC_hedged_dec15_neg_municredit_jan20` | 1.81% | 0.50 [-0.14, 1.07] | 3.75% | 1.8% | 0.13 [-0.71, 0.98] | 0.367 | 0.676 | -2.9% | 0.05 | -0.04 | 0.4 / -0.2 / 9.2 / 2.9 / 6.2 / 4.1 |
| `DEC_longonly_dec15_neg_municredit_jan31` | 4.05% | 1.03 [0.38, 1.71] | 4.42% | 2.5% | 0.36 [-0.65, 1.34] | 0.255 | 0.676 | -6.0% | 0.12 | 0.30 | 1.0 / -3.6 / 13.7 / 4.6 / 6.7 / 4.8 |
| `DEC_hedged_dec15_neg_municredit_jan31` | 2.44% | 0.70 [0.13, 1.24] | 4.34% | 2.1% | 0.40 [-0.37, 1.18] | 0.165 | 0.676 | -3.6% | 0.06 | 0.24 | 0.7 / -0.2 / 10.4 / 4.8 / 6.2 / 4.3 |
| `DEC_longonly_dec15_bottom_all_jan20` | 3.29% | 0.95 [0.10, 1.86] | 3.89% | 2.9% | 0.14 [-0.80, 1.02] | 0.391 | 0.676 | -8.0% | 0.20 | 0.07 | 4.3 / -6.0 / 10.9 / 2.3 / 7.8 / 4.7 |
| `DEC_hedged_dec15_bottom_all_jan20` | 1.13% | 0.34 [-0.40, 0.95] | 3.80% | 1.5% | 0.19 [-0.68, 1.05] | 0.341 | 0.676 | -2.6% | -0.01 | -0.05 | 1.9 / -1.4 / 7.2 / 4.5 / 6.0 / 4.7 |
| `DEC_longonly_dec15_bottom_all_jan31` | 3.98% | 1.04 [0.28, 1.85] | 4.63% | 3.3% | 0.34 [-0.60, 1.26] | 0.248 | 0.676 | -8.2% | 0.24 | 0.28 | 2.7 / -6.2 / 13.4 / 4.4 / 8.6 / 5.8 |
| `DEC_hedged_dec15_bottom_all_jan31` | 1.77% | 0.64 [0.01, 1.21] | 4.39% | 1.7% | 0.52 [-0.42, 1.37] | 0.132 | 0.676 | -2.7% | -0.02 | 0.29 | 2.0 / -1.5 / 8.2 / 6.5 / 6.5 / 4.7 |
| `DEC_longonly_dec15_bottom_municredit_jan20` | 3.40% | 1.13 [0.41, 1.84] | 3.67% | 2.5% | 0.07 [-0.92, 1.03] | 0.443 | 0.681 | -7.1% | 0.11 | -0.00 | 3.5 / -4.6 / 9.7 / 3.0 / 6.1 / 4.8 |
| `DEC_hedged_dec15_bottom_municredit_jan20` | 1.80% | 0.58 [-0.01, 1.14] | 3.53% | 2.0% | 0.01 [-0.93, 0.86] | 0.475 | 0.708 | -4.9% | 0.04 | -0.17 | 2.8 / -2.4 / 6.5 / 4.5 / 5.2 / 4.7 |
| `DEC_longonly_dec15_bottom_municredit_jan31` | 4.33% | 1.38 [0.71, 2.09] | 4.40% | 2.7% | 0.33 [-0.73, 1.34] | 0.262 | 0.676 | -7.6% | 0.12 | 0.26 | 3.6 / -5.1 / 10.7 / 5.6 / 6.9 / 5.2 |
| `DEC_hedged_dec15_bottom_municredit_jan31` | 2.49% | 0.85 [0.23, 1.40] | 4.27% | 2.2% | 0.35 [-0.57, 1.18] | 0.216 | 0.676 | -5.2% | 0.06 | 0.17 | 3.0 / -1.8 / 7.4 / 6.6 / 5.8 / 4.7 |

### Table C. Within-sector reversal (12 sleeves)
| Sleeve | IS CAGR | IS Sharpe [95% CI] | OOS CAGR | OOS vol | OOS Sharpe [95% CI] | OOS p | BH q | OOS MaxDD | corr SPY | OOS Sharpe @20bps | OOS yearly 2021/22/23/24/25/26 (%) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `REV_losers_hedged_reb5_lb5` | 4.36% | 0.40 [-0.12, 1.09] | 2.04% | 8.6% | -0.12 [-1.02, 0.78] | 0.604 | 0.820 | -16.1% | 0.62 | -1.00 | 7.9 / -5.7 / 3.2 / 11.8 / 3.2 / -6.9 |
| `REV_ls_reb5_lb5` | -4.83% | -0.71 [-1.36, -0.11] | -0.58% | 6.7% | -0.57 [-1.35, 0.19] | 0.933 | 0.992 | -19.3% | 0.19 | -2.56 | -4.5 / 18.7 / 0.6 / -1.4 / -5.4 / -9.1 |
| `REV_losers_hedged_reb5_lb20` | 7.29% | 0.65 [0.12, 1.44] | 1.93% | 8.7% | -0.13 [-0.96, 0.78] | 0.619 | 0.826 | -18.7% | 0.62 | -0.63 | 8.9 / -8.8 / 0.2 / 9.6 / 6.0 / -3.1 |
| `REV_ls_reb5_lb20` | -0.67% | -0.14 [-0.70, 0.38] | 1.16% | 6.7% | -0.31 [-1.04, 0.41] | 0.806 | 0.992 | -10.8% | 0.20 | -1.54 | 0.5 / 10.6 / -3.6 / 3.6 / -3.7 / 0.3 |
| `REV_losers_hedged_reb5_lb60` | 6.65% | 0.60 [0.02, 1.40] | 7.26% | 8.7% | 0.45 [-0.42, 1.35] | 0.176 | 0.676 | -14.8% | 0.63 | 0.12 | 10.1 / 0.0 / 9.6 / 14.0 / 7.3 / 2.9 |
| `REV_ls_reb5_lb60` | -0.25% | -0.08 [-0.66, 0.46] | 9.50% | 6.8% | 0.86 [0.05, 1.68] | 0.021 | 0.676 | -6.5% | 0.19 | 0.01 | -2.8 / 30.2 / 12.3 / 6.8 / 1.3 / 11.7 |
| `REV_losers_hedged_reb20_lb5` | 6.33% | 0.64 [0.08, 1.41] | 2.18% | 8.5% | -0.11 [-0.93, 0.77] | 0.600 | 0.820 | -18.6% | 0.61 | -0.33 | 13.2 / -10.2 / -0.8 / 8.5 / 5.9 / -1.9 |
| `REV_ls_reb20_lb5` | -1.60% | -0.31 [-0.77, 0.13] | 0.72% | 6.3% | -0.40 [-1.16, 0.35] | 0.837 | 0.992 | -12.0% | 0.16 | -0.95 | 7.8 / 3.9 / -9.2 / 0.5 / -1.3 / 3.5 |
| `REV_losers_hedged_reb20_lb20` | 7.82% | 0.72 [0.09, 1.59] | 5.55% | 8.6% | 0.27 [-0.61, 1.22] | 0.275 | 0.676 | -14.1% | 0.62 | 0.04 | 19.1 / -6.5 / 4.9 / 9.9 / 7.2 / 0.3 |
| `REV_ls_reb20_lb20` | -0.10% | -0.06 [-0.52, 0.39] | 5.58% | 6.3% | 0.34 [-0.37, 1.10] | 0.200 | 0.676 | -8.8% | 0.16 | -0.26 | 17.8 / 7.7 / 3.6 / -0.4 / -1.8 / 7.6 |
| `REV_losers_hedged_reb20_lb60` | 6.33% | 0.59 [-0.04, 1.45] | 5.45% | 8.5% | 0.26 [-0.55, 1.14] | 0.274 | 0.676 | -15.6% | 0.62 | 0.11 | 7.5 / -2.4 / 5.5 / 12.9 / 7.3 / 2.3 |
| `REV_ls_reb20_lb60` | -1.64% | -0.29 [-0.86, 0.24] | 7.62% | 6.5% | 0.63 [-0.16, 1.33] | 0.055 | 0.676 | -6.8% | 0.16 | 0.23 | 2.2 / 20.1 / 7.5 / 4.8 / 1.5 / 10.4 |

### Table D. December event-level window returns (entry open to exit close, excess over T-bills)
| Sleeve | IS mean event excess vs T-bill | IS positive | OOS mean event excess vs T-bill | OOS positive |
|---|---|---|---|---|
| `DEC_longonly_dec10_neg_all_jan20` | 1.53 pp | 9/11 | 0.80 pp | 5/6 |
| `DEC_hedged_dec10_neg_all_jan20` | 0.44 pp | 7/11 | -0.10 pp | 3/6 |
| `DEC_longonly_dec10_neg_all_jan31` | 2.74 pp | 8/11 | 1.37 pp | 5/6 |
| `DEC_hedged_dec10_neg_all_jan31` | 0.93 pp | 8/11 | 0.58 pp | 4/6 |
| `DEC_longonly_dec10_neg_municredit_jan20` | 1.25 pp | 9/11 | 0.83 pp | 4/6 |
| `DEC_hedged_dec10_neg_municredit_jan20` | 0.78 pp | 8/11 | 0.31 pp | 3/6 |
| `DEC_longonly_dec10_neg_municredit_jan31` | 2.52 pp | 10/11 | 1.39 pp | 5/6 |
| `DEC_hedged_dec10_neg_municredit_jan31` | 1.37 pp | 9/11 | 0.99 pp | 4/6 |
| `DEC_longonly_dec10_bottom_all_jan20` | 2.09 pp | 9/11 | 0.79 pp | 4/6 |
| `DEC_hedged_dec10_bottom_all_jan20` | 0.27 pp | 6/11 | 0.16 pp | 3/6 |
| `DEC_longonly_dec10_bottom_all_jan31` | 2.72 pp | 10/11 | 1.56 pp | 4/6 |
| `DEC_hedged_dec10_bottom_all_jan31` | 0.87 pp | 8/11 | 0.78 pp | 4/6 |
| `DEC_longonly_dec10_bottom_municredit_jan20` | 2.20 pp | 9/11 | 0.35 pp | 4/6 |
| `DEC_hedged_dec10_bottom_municredit_jan20` | 0.93 pp | 8/11 | -0.05 pp | 4/6 |
| `DEC_longonly_dec10_bottom_municredit_jan31` | 3.08 pp | 10/11 | 1.15 pp | 4/6 |
| `DEC_hedged_dec10_bottom_municredit_jan31` | 1.58 pp | 10/11 | 0.75 pp | 4/6 |
| `DEC_longonly_dec15_neg_all_jan20` | 2.56 pp | 10/11 | 0.38 pp | 4/6 |
| `DEC_hedged_dec15_neg_all_jan20` | 0.92 pp | 8/11 | 0.00 pp | 3/6 |
| `DEC_longonly_dec15_neg_all_jan31` | 3.76 pp | 10/11 | 1.05 pp | 5/6 |
| `DEC_hedged_dec15_neg_all_jan31` | 1.44 pp | 9/11 | 0.79 pp | 5/6 |
| `DEC_longonly_dec15_neg_municredit_jan20` | 2.14 pp | 9/11 | 0.58 pp | 4/6 |
| `DEC_hedged_dec15_neg_municredit_jan20` | 1.27 pp | 8/11 | 0.23 pp | 4/6 |
| `DEC_longonly_dec15_neg_municredit_jan31` | 3.45 pp | 11/11 | 1.07 pp | 5/6 |
| `DEC_hedged_dec15_neg_municredit_jan31` | 1.91 pp | 10/11 | 0.80 pp | 5/6 |
| `DEC_longonly_dec15_bottom_all_jan20` | 2.81 pp | 10/11 | 0.51 pp | 3/6 |
| `DEC_hedged_dec15_bottom_all_jan20` | 0.67 pp | 6/11 | 0.23 pp | 4/6 |
| `DEC_longonly_dec15_bottom_all_jan31` | 3.48 pp | 8/11 | 1.23 pp | 5/6 |
| `DEC_hedged_dec15_bottom_all_jan31` | 1.31 pp | 8/11 | 0.79 pp | 5/6 |
| `DEC_longonly_dec15_bottom_municredit_jan20` | 2.93 pp | 9/11 | 0.29 pp | 3/6 |
| `DEC_hedged_dec15_bottom_municredit_jan20` | 1.35 pp | 8/11 | 0.02 pp | 3/6 |
| `DEC_longonly_dec15_bottom_municredit_jan31` | 3.86 pp | 10/11 | 1.01 pp | 4/6 |
| `DEC_hedged_dec15_bottom_municredit_jan31` | 2.04 pp | 9/11 | 0.74 pp | 4/6 |
