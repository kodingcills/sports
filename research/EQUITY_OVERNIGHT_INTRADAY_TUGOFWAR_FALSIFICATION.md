# Overnight vs intraday equity "tug of war" falsification

**Verdict: NO-GO.** 0 of 432 pre-registered sleeves pass the held-out gate (OOS excess-Sharpe 95% CI > 0 **and** Benjamini-Hochberg q < 0.05 at 10 bps/side). The smallest OOS BH q is 0.308 at 10 bps/side (0.144 at 5 bps/side).

Reproduce:

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/equity_overnight_intraday_tugofwar_falsification.py

writes \`data/spl143/results.json\` (gitignored). $0 live capital, $0 BigQuery, $0 paid APIs, zero downloads.

## Question

Lou, Polk & Skouras (2019, JFE) argue that overnight and intraday returns are driven by different clienteles: past overnight returns predict future overnight returns (and reverse intraday), and past intraday returns predict future intraday returns (and reverse overnight). This test asks whether that cross-sectional "tug of war", single-stock opening-gap fades, or short-term overnight/intraday reversal is tradable net of realistic auction costs for small US retail.

## Data and sample

- **SP500**: 500 current S&P 500 members, Yahoo daily OHLCV + adjusted close cached in \`data/spl106\`, \`data/spl105\`, \`data/spl101\`. Current-constituent survivorship bias.
- **BROAD**: 3,154 US tickers from \`data/spl120/prices.lzma\` (2017-06 to 2026-12-25). Mostly survivors (Yahoo drops many delisted tickers).
- SPY from \`data/spl130/yahoo_SPY.json.gz\`; T-bills from FRED DGS3MO (\`data/spl125/DGS3MO.csv\`).
- Sample 2018-01-01 to 2026-12-24. In-sample 2018-2022, held-out OOS 2023-01-01 to 2026-12-24.
- Eligibility, causal: Close(t-1) >= $5 and trailing 20-day mean dollar volume through t-1 >= $2M. Average eligible names: SP500 476 IS / 494 OOS; BROAD 1,400 IS / 1,653 OOS.

## Adjustment and anti-leakage checks

- adj_factor(t) = AdjClose(t)/Close(t); Open_adj(t) = Open(t) * adj_factor(t).
- r_ovn(t) = Open_adj(t)/AdjClose(t-1) - 1; r_intra(t) = Close(t)/Open(t) - 1.
- Identity (1+r_ovn)(1+r_intra) - 1 = AdjClose(t)/AdjClose(t-1) - 1 holds to 4.4e-16 on SP500 (1,215,445 rows) and 4.5e-13 on BROAD (6,187,028 rows; the compact panel is log-quantized).
- Splits: Yahoo OHLC is already split-adjusted, and adj_factor does not jump on split dates (0 of 125 S&P split events). Across all 119 S&P split events in 2018-2026 the largest absolute adjusted overnight gap is 5.8%, and none is below -30%. Ten random split dates:

| Ticker | Date | Split | Raw open/prev close - 1 | Adjusted overnight |
|---|---|---|---|---|
| TSLA | 2022-08-25 | 3:1 | +1.77% | +1.77% |
| HON | 2018-10-29 | 1.032:1 | +2.55% | +2.55% |
| FDX | 2026-06-01 | 1.241:1 | -2.04% | -2.04% |
| BDX | 2022-04-01 | 1.025:1 | +0.40% | +0.40% |
| ROL | 2020-12-11 | 3:2 | +0.46% | +0.46% |
| NFLX | 2025-11-17 | 10:1 | -0.42% | -0.42% |
| MKC | 2020-12-01 | 2:1 | +1.64% | +1.64% |
| NVDA | 2021-07-20 | 4:1 | -0.26% | -0.26% |
| MMM | 2024-04-01 | 1.196:1 | +2.66% | +2.66% |
| SNDK | 2026-11-20 | 8:1 | -4.68% | -4.68% |

- Dividends: the adjustment adds back the ex-dividend drop. Ten random ex-dates with dividend yield > 1%:

| Ticker | Ex-date | Div yield | Raw gap | Adjusted overnight |
|---|---|---|---|---|
| ETR | 2023-08-10 | 1.10% | -0.72% | +0.39% |
| FRT | 2026-01-02 | 1.12% | -1.44% | -0.32% |
| F | 2026-11-10 | 1.20% | -2.00% | -0.81% |
| IRM | 2020-06-12 | 2.24% | +1.41% | +3.74% |
| STX | 2019-09-24 | 1.19% | -0.38% | +0.83% |
| VICI | 2019-09-26 | 1.29% | -1.09% | +0.21% |
| SLB | 2019-09-03 | 1.54% | -3.85% | -2.35% |
| STX | 2018-03-20 | 1.04% | -0.45% | +0.60% |
| CCL | 2019-08-22 | 1.09% | -0.59% | +0.51% |
| ES | 2026-03-05 | 1.05% | -2.03% | -1.00% |

- Timing: Family 1 signals use component returns through t-1 only. Close-to-close and overnight books decided at close t start at close t; intraday books decided at close t start at the open of t+1. Family 3 intraday-loser signals (through t-1) enter at close t-1 for close-to-close and overnight holds and at open t for intraday holds. Gap signals are known at open t; the multi-day post-gap legs enter at close t, so they have no open-print timing issue.
- Real extreme moves (e.g. GME/AMC January 2021 overnight gaps above +100%) are kept.

## Pre-registered sleeves (432)

- **Family 1, LPS tug of war (288)**: OvnMom / IntraMom, L in {20, 60, 120, 252}, monthly and weekly rebalance, held close-to-close, overnight-only, or intraday-only. Long-short D10 vs D1 in both the momentum direction and the opposite ("tug") direction, plus the long-only predicted long leg. Both directions are registered so the opposite of the LPS prediction is counted in the FDR family rather than picked afterwards.
- **Family 2, opening-gap fade / continuation (128)**: raw gap and SPY-adjusted gap; |gap| > 2%, 3%, 5% or top/bottom decile; fade and continuation; intraday open-to-close, and close t to close t+H for H in {1, 3, 5} with overlapping cohorts.
- **Family 3, short-term reversal (16)**: 1d/5d intraday loser -> next-day rebound (close-to-close, overnight, intraday) and 1d/5d overnight winner -> intraday fade.

Costs: long-short books are $1 long + $1 short on $1 capital with a 0% short-proceeds rebate; long-only idle cash earns T-bills. Overnight-only and intraday-only books pay a full entry and exit every day (about 1,000x annual turnover for L/S). Costs are charged per side on traded notional: gross, 5, 10 (primary), 15, 20 bps/side, plus the exact break-even bps/side where mean net excess return is zero. Sharpe is excess over T-bills. Stationary block bootstrap, block 10 trading days, 2,000 draws, on OOS. BH FDR across all 432 sleeves.

## Results

### Family 1: the LPS pattern exists gross, but only in the leg that must trade twice a day

Average across L, monthly rebalance, predicted LPS direction, long-short:

| Universe | Signal | Hold | IS gross Sharpe | OOS gross Sharpe | OOS 5 bps | OOS 10 bps | Break-even bps/side |
|---|---|---|---|---|---|---|---|
| BROAD | OvnMom | overnight | 3.07 | 1.09 | -3.22 | -7.53 | 1.27 |
| BROAD | OvnMom | intraday (tug) | 1.50 | 1.66 | -1.45 | -4.56 | 2.71 |
| BROAD | IntraMom | intraday | 1.01 | 1.45 | -1.43 | -4.31 | 2.52 |
| BROAD | IntraMom | overnight (tug) | 1.43 | -0.27 | -5.41 | -10.54 | -0.24 |
| BROAD | IntraMom | close-to-close | 0.18 | 1.20 | 1.10 | 1.00 | 62.29 |
| BROAD | OvnMom | close-to-close | 0.10 | -0.98 | -1.07 | -1.17 | -53.75 |
| SP500 | OvnMom | overnight | 1.13 | 0.41 | -2.64 | -5.69 | 0.73 |
| SP500 | OvnMom | intraday (tug) | 0.52 | 0.28 | -2.42 | -5.11 | 0.55 |
| SP500 | IntraMom | intraday | 0.09 | -0.03 | -2.76 | -5.48 | -0.06 |
| SP500 | IntraMom | overnight (tug) | 0.03 | -0.91 | -4.50 | -8.08 | -1.24 |

The overnight/intraday legs break even at roughly 0-3 bps/side, below any realistic opening/closing auction cost. On the S&P 500 the intraday-momentum leg is gone even gross OOS.

### The only sleeves with OOS CI > 0 at 10 bps/side (12 of 432), all failing BH

| Sleeve | OOS Sharpe 10 bps | 95% CI | q (10 bps) | Ex-top-5 Sharpe | Note |
|---|---|---|---|---|---|
| SP500 IntraMom L252 M close-to-close long-only | 1.50 | [0.58, 2.39] | 0.308 | 1.35 | vs SPY diff +0.56 [-0.01, 1.11]; vs EW S&P +0.46 [-0.17, 1.08] |
| SP500 IntraMom L252 W close-to-close long-only | 1.47 | [0.56, 2.37] | 0.308 | 1.30 | does not beat SPY with CI > 0 |
| SP500 IntraMom L120 W / L20 M / L120 M / L60 M / L60 W long-only | 1.19 to 1.33 | lower bound 0.27 to 0.39 | 0.308 to 0.324 | 1.00 to 1.15 | same: long equity beta plus momentum |
| SP500 OvnMom L20 M close-to-close long-only | 0.95 | [0.05, 1.81] | 0.594 | 0.77 | vs SPY diff +0.01 |
| BROAD IntraMom L252 M close-to-close L/S | 1.26 | [0.32, 2.23] | 0.324 | 1.04 | IS gross Sharpe only 0.39; drops to 0.12 without reverse-split-distorted tickers |
| BROAD IntraMom L120 M close-to-close L/S | 1.16 | [0.31, 2.02] | 0.308 | 0.90 | drops to 0.32 in the same sensitivity |
| BROAD IntraMom L252 W / L120 W close-to-close L/S | 1.14 / 0.92 | lower bound 0.24 / 0.05 | 0.324 / 0.714 | 0.92 / 0.68 | drops to 0.00 / 0.08 |

Benchmarks OOS: SPY excess Sharpe 0.94 (CAGR 19.6%), equal-weight eligible S&P 500 1.04, equal-weight eligible BROAD 0.15.

The S&P 500 long-only IntraMom books are long-equity portfolios. Their excess Sharpe over T-bills is positive, but the Sharpe difference versus SPY or the equal-weight universe never has a CI above 0, and the S&P 500 universe is survivorship-biased toward names that stayed in the index. The matching long-short spread on the S&P 500 is only 0.56 at 10 bps.

The broad close-to-close IntraMom long-short is the only market-neutral candidate. It fails on four counts: BH q = 0.31-0.32; weak in-sample gross Sharpe (0.26-0.39); its top OOS contributors are VCIG, VIVK, WHLR, WKHS, EDBL, whose split-adjusted closes reach 10^5-10^7 because of later reverse splits; and removing the 199 broad tickers whose split-adjusted close ever exceeds $1,000 (2.7% of eligible OOS observations) cuts its OOS 10 bps Sharpe from 1.26 to 0.12. Yahoo split-adjusts history, so the $5 screen on adjusted close lets in names that traded as penny stocks at the time. It is plain cross-sectional momentum in close-to-close returns, not an overnight/intraday effect.

### Family 2: opening-gap fade

- BROAD intraday gap fades are strong gross (OOS gross Sharpe 2.16-3.05 for 2-3% thresholds; IS 3.25-5.21) but break even at 9.5-12.3 bps/side. Best at 10 bps: BROAD market-adjusted gap, 3% threshold, fade, intraday: 0.46 [-0.49, 1.44], -1.53 at 20 bps, 0.05 ex-top-5. Trading at the printed open is optimistic; 20 bps/side stress is deeply negative.
- Multi-day post-gap legs (close t to close t+H) are negative or near zero gross OOS in most cases; none is positive at 10 bps with CI > 0.
- SP500 gap sleeves: best OOS gross Sharpe 0.94 (decile fade intraday), break-even about 2 bps/side; all negative at 10 bps.

### Family 3: short-term reversal

- BROAD 1d overnight winner -> intraday fade: OOS gross Sharpe 2.95, break-even 5.88 bps/side, -2.06 at 10 bps.
- All 16 sleeves are negative at 10 bps/side OOS (best -1.29, SP500 5d intraday loser close-to-close).

## Capital and cost

$0 live capital deployed. $0 data spend. \`data/spl143/\` holds only \`results.json\` (< 1 MB).

## Caveats / unanswered

- Both universes are survivor-heavy; BROAD drops many delisted tickers, which matters most for short legs and penny-like names.
- Execution assumes fills at the official open/close prints. Auction imbalance, queue position, and spread widening at the open are not modeled; the 10/20 bps stresses are proxies.
- Borrow fees and availability for hard-to-borrow short legs are not modeled (only the 0% rebate). This would hurt the broad long-short candidates further.
- Taxes on daily round trips are ignored.

## Verdict

**NO-GO.** The overnight-versus-intraday tug of war is visible gross in the broad universe, but the legs that carry it need a round trip every day and break even at about 0-3 bps/side. Gap fades and overnight-winner fades break even around 6-12 bps/side and fail at 10-20 bps. The sleeves with positive OOS CIs are long-only equity beta or a broad momentum spread that collapses once reverse-split-distorted tickers are removed, and none survives BH FDR.

