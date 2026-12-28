# Deep Audit of the Top-Trader minus Retail Positioning Sleeve (S3b from d176738)

**Verdict: NO-GO.** The `d176738` result reproduces exactly (+45.2%/yr, Sharpe 1.40 [0.39, 2.23], OOS 2023-01 to 2026-11), and it is not a look-ahead artifact. It still fails the audit on four independent grounds:

1. **The untouched December 2026 forward window lost money.** Over the 25 fully priced +1h holding periods from Dec 1 to Dec 25 (exiting 01:00 UTC Dec 26), the frozen rule returned **-9.8% price-only net of 10 bps**, with a 36% daily win rate and a -10.5% max drawdown. Even a generous +10 bps/day funding credit leaves -7.5%.
2. **The P&L is concentrated in a few squeeze coins.** LAB, MYX, RIVER, TRB and SIREN supplied about 59% of gross P&L. Re-running without them drops Sharpe to **0.40 [-0.63, 1.19]**; without the top 10 coins, to **0.10**. The top 10 days hold 49% of the log return.
3. **The 2026 gain depends on tokenised equity/commodity perps.** Those contracts were 27% of gross exposure in 2026. Excluding them cuts 2026 from +81% to **+9.3%**, OOS Sharpe from 1.40 to **0.71 [-0.48, 1.80]**, and max drawdown from -18.6% to **-52.8%**.
4. **It does not work on established majors.** On a fixed list of 47 large coins commonly listed on US/global venues, OOS Sharpe is **0.01 [-0.96, 0.88]** (+2.8%/yr). The edge sits in rotating high-volume alts (LAB, MYX, RIVER, SIREN...), which is also where execution is worst and where US access is weakest.

$0 live capital.

- Script: `research/crypto_toptrader_retail_audit.py`
- Rerun: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_toptrader_retail_audit.py`
- Data: cached `data/spl116/` (prices, funding) and `data/spl119/` (daily metrics). Zero new downloads. Scratch `data/spl123/` is 64 KB.

## 1. Reproduction and the December 2026 forward window

| Check | Value |
|---|---|
| OOS 2023-01-01 to 2026-11-30, +1h, 10 bps | CAGR +45.2%, Sharpe 1.40 [0.39, 2.23], max DD -18.6%, 1,430 days |
| Yearly | 2023 +54.4%, 2024 +7.3%, 2025 +43.5%, 2026 to Nov 30 +81.4% |
| 4 / 16 bps Sharpe, +4h Sharpe | 1.59 / 1.22, 1.47 |
| Price / funding / turnover | +40.6%/yr / +8.0%/yr / 0.44 per day |

**Data limit on the forward window.** The hourly archive is complete through 2026-12-26, but 2026-12-27 has bars only through 08:00 UTC and only for about 310 symbols. BTC, ETH, SOL and about 460 other symbols have no Dec 27 bar, and their `last_trade` is Dec 26 23:00. So the +1h holding period that starts 01:00 UTC Dec 26 and ends 01:00 UTC Dec 27 cannot be priced: 18 of its 26 held names have no exit mark, and the engine forward-fills those as zero returns. The Dec 27 partial window (01:00 to 08:00) has marks for only 9 of 26 held names. **The clean forward window is therefore the 25 periods entered 01:00 UTC Dec 1 through 01:00 UTC Dec 25.** Settled funding ends Nov 30, so December is price-only.

| Forward window (frozen rule, 10 bps) | Days | Price-only net | Win rate | Max DD | Funding -10 bps/day | Funding +10 bps/day |
|---|---|---|---|---|---|---|
| **Dec 1-25 periods (complete)** | 25 | **-9.8%** | 36% | -10.5% | -12.0% | -7.5% |
| Dec 1-26 periods (Dec 26 exit partly missing) | 26 | -9.6% | 38% | -10.5% | -11.9% | -7.2% |
| Nov 2026 reference (already in OOS) | 30 | -0.3% price-only | 40% | -18.6% | | |

The December loss is spread out: Dec 4 -3.8%, Dec 11 -3.1%, Dec 21 -3.0%, Dec 16 and 17 about -1.6% each. It is not one bad day. In December, non-crypto perps were 67% of the short leg and 41% of the long leg. Other variants were also negative in December: 3-day hold -6.4%, inverse-vol -3.0%, hysteresis 15/30 -8.3%, top-30 ADV -14.0%, ADV >= $250M -14.3%. Top-20 ADV was +0.4% and the majors list +1.1%, both flat. Twenty-five days cannot prove the edge is gone by itself, but the forward check that `d176738` asked for failed, and the concentration checks below show the OOS result was fragile before December.

## 2. Mechanism and formula forensics

Distributions over OOS liquid coin-days:

| Series | Mean | Std | Skew | Min | Median | p99 | Max |
|---|---|---|---|---|---|---|---|
| `sum_toptrader_long_short_ratio` (top 20% of accounts by margin, weighted by position size) | 1.79 | 0.86 | 1.82 | 0.14 | 1.59 | 4.69 | 12.05 |
| `count_toptrader_long_short_ratio` (same top accounts, one vote each) | 2.35 | 1.29 | 2.08 | 0.14 | 2.16 | 6.62 | 25.19 |
| `count_long_short_ratio` (all accounts, one vote each) | 2.30 | 1.20 | 1.51 | 0.16 | 2.12 | 6.07 | 16.89 |
| log(sum top) - log(retail) | -0.21 | 0.59 | 0.20 | -2.55 | -0.23 | 1.23 | 2.43 |
| log(count top) - log(retail) | 0.02 | 0.15 | 0.18 | -1.06 | 0.01 | 0.37 | 1.12 |

Cross-sectional rank correlations: count-top vs retail **0.97**, sum-top vs retail 0.24, sum-top vs count-top 0.31. The S3b score correlates 0.73 with minus-retail, while count-top minus retail correlates only 0.05 with minus-retail.

**What the ratios measure.** `count_long_short_ratio` is the number of accounts net long divided by the number net short, across all accounts. Small accounts dominate the count, so it is the retail crowd's lean. `sum_toptrader_long_short_ratio` takes the top 20% of accounts by margin balance and divides their long position size by their short position size, so large positions dominate. `count_toptrader_long_short_ratio` counts those same top accounts one vote each. The count-based top-trader ratio is almost the same ranking as retail (0.97), so their difference is mostly noise, which is why it loses. The position-weighted ratio is a different object: it says how the big money is positioned relative to how many accounts lean long. A high S3b score means large positions are more long than the account count would suggest, i.e. whales are long while many small accounts are short, or whales are less short than the crowd. A low score means large positions are short relative to a long-leaning crowd.

Alternative specifications (OOS, +1h, 10 bps):

| Score | CAGR | Sharpe [95% CI] | Max DD | 2023 / 2024 / 2025 / 2026 | Dec 1-26 price-only | Rank corr with S3b |
|---|---|---|---|---|---|---|
| S3b: z[log(sum top) - log(retail)] | +45.2% | 1.40 [0.39, 2.23] | -18.6% | +54 / +7 / +43 / +81% | -9.6% | 1.00 |
| log(sum top) - log(retail), no z | +45.2% | 1.40 | -18.6% | same | -9.6% | 1.00 |
| sum top / retail | +45.2% | 1.40 | -18.6% | same | -9.6% | 1.00 |
| z(sum top) - z(retail), separate z-scores | +32.5% | 1.12 [0.08, 2.02] | -17.5% | +24 / +13 / +32 / +62% | -8.7% | 0.94 |
| sum top - retail, raw levels | +26.7% | 0.93 [-0.11, 1.83] | -15.9% | +33 / -7 / +31 / +56% | -5.7% | 0.97 |
| rank(sum top) - rank(retail) | +11.2% | 0.38 [-0.77, 1.46] | -36.2% | 0 / +14 / -10 / +49% | -5.4% | 0.92 |
| follow sum top alone | -18.5% | -0.85 | -66.1% | | +4.1% | 0.38 |
| follow count top alone | -40.4% | -1.68 | -88.2% | | +8.8% | -0.65 |
| count top minus retail | -21.8% | -0.75 | -78.8% | | +14.2% | 0.29 |
| z(count top) - z(retail) | -12.6% | -0.50 | -64.8% | | +16.1% | 0.31 |
| fade retail alone | +33.4% | 0.96 [-0.08, 1.87] | -26.9% | | -9.0% | 0.73 |

The log and ratio forms are monotone transforms, so they give identical books. The payoff depends on the **size** of the log gap, not just the ordering: the rank difference keeps a 0.92 rank correlation with S3b but earns Sharpe 0.38. So the signal is a tail/magnitude effect, consistent with the negative rank IC and positive quintile spread found in `d176738`. Every S3b-like variant lost in December, while the losing count-based variants made +9% to +16% in December. That is the opposite of the OOS pattern, which is what a noisy, regime-dependent spread looks like.

**Legs versus the market** (leg P&L minus leg exposure times the benchmark, 10 bps leg costs, OOS):

| Leg | Raw leg / yr | Excess vs BTC / yr (Sharpe) | Excess vs equal-weight liquid / yr (Sharpe) |
|---|---|---|---|
| Long (exposure +0.5) | +27.1% | +1.5% (0.05) | +21.8% (1.20) |
| Short (exposure -0.5) | +21.5% | +39.5% (1.55) | +19.3% (1.49) |

Against the equal-weight liquid alt market, both legs contribute about equally. Against BTC, the long leg adds nothing (+1.5%/yr, negative in 2024 and 2025) and the short leg carries the result. In December both legs lost relative to the equal-weight market (-5.6% long, -4.1% short).

## 3. Concentration, survivorship and timing

| Check (OOS, 10 bps) | Result |
|---|---|
| Drop top 5 days | total +331% -> +182%, Sharpe 1.05; 29% of log return in 5 days |
| Drop top 10 days | total +331% -> +111%, Sharpe 0.76; **49% of log return in 10 of 1,430 days** |
| Drop top 20 days | total +43%, Sharpe 0.33; 75% of log return |
| Positive months | 64% of 47 months |
| Top coin contributors | LAB 16.4%, MYX 12.8%, RIVER 12.7%, TRB 10.7%, SIREN 6.9% of gross P&L; 190 of 375 traded coins positive |
| Re-run excluding top 5 coins | CAGR +11.9%, **Sharpe 0.40 [-0.63, 1.19]**, 2025 +7.4%, 2026 +2.3% |
| Re-run excluding top 10 coins | CAGR +4.2%, **Sharpe 0.10 [-0.88, 0.89]** |
| Top 5 coins' share of yearly P&L | 2023 38%, 2024 -3%, 2025 71%, 2026 83% |
| Exclude 74 delisted coins | CAGR +34.4%, Sharpe 1.09 [0.05, 1.95] |
| Exclude tokenised equity/commodity perps only | CAGR +25.5%, **Sharpe 0.71 [-0.48, 1.80]**, max DD -52.8%, 2026 +9.3% |
| Exclude Chinese-ticker perps only | Sharpe 1.46 (no harm) |
| Exclude both (pure crypto) | Sharpe 0.82 [-0.36, 1.92], max DD -47.9% (2026-08-30 to 2026-11-28; base book -7.5% in the same window) |

The top five coins were liquid while held (median ADV: LAB $368M, MYX $215M, TRB $195M, RIVER $175M, SIREN $53M), so this is not a micro-cap artifact. It is a handful of squeeze episodes: LAB was held 74 days (May-Aug 2026), MYX 41 days (Aug-Oct 2025), SIREN 19 days. Excluding coins chosen by their full-sample P&L is a deliberately harsh, hindsight test. It shows how narrow the profit base is, not a tradable rule.

Non-crypto perps by year: 0% of gross in 2023-2024, 27% in 2026, and +12.2 of +71.4 P&L units in 2026 came directly from them. In 2026 they were 38% of the short leg, and shorting them earned +0.173 of the short leg's +0.643 price P&L.

**Signal persistence.** Cross-sectional rank autocorrelation of the score is 0.92 at 1 day, 0.88 at 2, 0.84 at 3, 0.80 at 5 and 0.72 at 10. Holding spells average 4.9 days (median 2, p90 11), and 42% last one day.

**Timing / look-ahead.** The raw metrics zips were not kept, so the exact `create_time` of each stored snapshot cannot be re-read. The stored row counts and the parsing code still pin it down. 97-98% of daily files have exactly 288 rows, which is 24 hours of 5-minute snapshots. `summarize_metrics_day` keeps the last snapshot with `create_time <= 00:00 UTC` of the next day and drops it if it is more than 30 minutes stale. So the day-t signal uses a snapshot stamped between 23:30 and 00:00 UTC at the end of day t. The trade happens at the 01:00 UTC open of day t+1, at least 60 minutes later. The return checks agree:

| Signal day t vs | Mean rank IC (t) | Quintile spread |
|---|---|---|
| close-to-close return of day t (already realized) | +0.079 (15.8) | +170 bp |
| period p = t, 01:00 t to 01:00 t+1 (partly before the signal) | +0.075 (15.4) | +164 bp |
| **traded period p = t+1, 01:00 t+1 to 01:00 t+2** | -0.014 (-3.0) | +22 bp |
| period p = t+2 | -0.013 (-2.9) | +12 bp |

The book rebuilt by hand from weights shifted one day matches the backtest exactly (+40.6%/yr price). Unshifted weights would give +298%/yr, which is not what the backtest shows. **No look-ahead found.** The strong contemporaneous correlation means the score partly describes the move that just happened, and only the tails carry into the next day.

## 4. Mega-cap liquidity and venue reality

| Universe (OOS, +1h, 10 bps) | Avg names | CAGR | Sharpe [95% CI] | 20 bps Sharpe | 2023 / 2024 / 2025 / 2026 | Dec 1-26 |
|---|---|---|---|---|---|---|
| Base liquid set | 60.6 | +45.2% | 1.40 [0.39, 2.23] | 1.09 | +54 / +7 / +43 / +81% | -9.6% |
| Top-30 by trailing 30d ADV | 30 | +64.7% | 1.51 [0.52, 2.35] | 1.26 | +62 / 0 / +63 / +167% | -14.0% |
| Top-20 by trailing 30d ADV | 20 | +94.4% | 1.84 [0.81, 2.76] | 1.61 | +89 / +10 / +56 / +319% | +0.4% |
| ADV >= $100M/day | 37.5 | +64.0% | 1.46 [0.40, 2.26] | 1.20 | +82 / +5 / +46 / +149% | -10.8% |
| ADV >= $250M/day | 16.1 | +99.8% | 1.64 [0.61, 2.59] | 1.44 | -1 / +19 / +108 / +516% | -14.3% |
| **47 majors on US/global venues** | 31.5 | +2.8% | **0.01 [-0.96, 0.88]** | -0.39 | +21 / +7 / -10 / -5% | +1.1% |

The high-ADV subsets look stronger, but they are the same concentrated bet. In the top-20 book the top contributors are LAB 18.3%, RIVER 11.0%, SIREN 10.6%, TRB 9.8% and FARTCOIN 7.5%. Dropping the top 3 coins cuts its Sharpe to 1.09, and dropping the top 5 cuts it to 0.84 [-0.17, 1.80], with 2026 falling from +319% to +17%. Top-20 names were 32% non-crypto in 2026, but removing non-crypto leaves top-20 Sharpe at 1.65, so the top-20 result is driven by the squeeze alts rather than by tokenised stocks. P&L by trailing ADV rank in the base book: rank <= 10 +18.7%/yr (19% of gross), rank 11-20 +17.3% (18%), rank 21-30 +3.6% (17%), rank 31-40 +7.9% (16%), rank > 40 +1.2% (30%).

The majors list is BTC, ETH, SOL, XRP, DOGE, ADA, AVAX, LINK, LTC, BCH, DOT, UNI, AAVE, SUI, NEAR, ARB, OP, APT, ATOM, FIL, BNB, TRX, XLM, ETC, HBAR, ICP, INJ, ALGO, TON, SHIB, POL/MATIC, TIA, SEI, RENDER, STX, IMX, LDO, CRV, MKR, ENA, WLD, JUP, ONDO, TAO, HYPE and FET. It is a proxy for coins listed on Coinbase, Kraken or similar venues, not a point-in-time listing history. On that list the signal is worthless.

**US access.** Binance Futures returns HTTP 451 from US IPs. The only universe where the signal works is Binance high-volume alts, including Binance-listed squeeze coins and tokenised equity perps. It does not work on the majors that US-accessible venues list. Even if a non-US account could trade it, nothing here shows the signal predicts returns on Coinbase, Kraken, Hyperliquid or spot markets.

## 5. Costs and turnover reduction

| Variant | Turnover/day | 10 bps CAGR / Sharpe | 20 bps | 30 bps | 40 bps | Dec 1-26 at 10 bps |
|---|---|---|---|---|---|---|
| Baseline quintile, equal weight | 0.44 | +45.2% / 1.40 [0.39, 2.23] | +34.0% / 1.09 | +23.6% / 0.77 [-0.28, 1.62] | +14.0% / 0.46 | -9.6% |
| Hysteresis enter 15% / exit 30% | 0.25 | +26.2% / 0.87 [-0.17, 1.70] | +20.5% / 0.69 | +15.1% / 0.51 | +9.9% / 0.32 | -8.3% |
| Hysteresis enter 20% / exit 40% | 0.21 | +23.8% / 0.91 [-0.07, 1.70] | +19.2% / 0.73 | +14.7% / 0.54 | +10.5% / 0.36 | -5.1% |
| Quintile inverse-vol, 5% cap | 0.43 | +31.5% / 1.18 [0.25, 2.03] | +21.7% / 0.81 | +12.6% / 0.45 | +4.2% / 0.09 | -3.0% |
| 3-day hold quintile | 0.24 | +44.7% / 1.40 [0.38, 2.14] | +38.4% / 1.23 | +32.5% / 1.05 [0.01, 1.79] | +26.8% / 0.88 | -6.4% |

Hysteresis and inverse-vol weighting cut turnover or concentration but give up more gross edge than they save in costs, so they are worse at every cost level. The 3-day hold is the only turnover cut that holds up: Sharpe 1.05 at 30 bps and 0.88 at 40 bps OOS. It still lost 6.4% in December. At 30-40 bps, which is realistic for wide alt spreads, the baseline CI crosses zero.

## 6. Verdict

**NO-GO.** The result is real in the narrow sense that it reproduces and has no look-ahead. It is not a robust edge:
- the untouched December window lost 9.8%;
- five coins produced most of the profit, and removing them leaves Sharpe 0.40;
- tokenised equity/commodity perps carried 2026;
- the majors list is flat (Sharpe 0.01);
- the rank-based version earns only 0.38;
- costs of 30 bps or more push the baseline CI across zero.

It should not move to paper trading as a standalone strategy. $0 live capital, $0 BigQuery, $0 paid APIs.

## Unanswered questions

- Dec 26-27, 2026 returns for the full universe: the cached Dec 27 archive is partial (about 310 symbols, through 08:00 UTC).
- December 2026 settled funding, which is missing from the archive.
- Whether the same positioning ratios on Hyperliquid or other venues carry any of the Binance alt signal.
- Whether the squeeze-coin profits (LAB, MYX, RIVER, SIREN) could have been filled at size during those episodes.

## Remaining tests

- Re-score Dec 26-31 once complete daily/hourly archives for Dec 27 onward are cached, if that is ever done at $0.
- The remaining conditional lead outside crypto (NFL DFS pick'em correlation stacks) is separate.
