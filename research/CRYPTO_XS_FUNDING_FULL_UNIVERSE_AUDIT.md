# Full-Universe Audit of Cross-Sectional Crypto Perp Funding Carry (2020–Nov 2026, OOS 2023–Nov 2026)

**Verdict: NO-GO.** On the full Binance USDT-M perpetual universe (935 contracts with settled funding, including all 171 that stopped trading before the end of the archive), no liquid, cost-netted, survivorship-free funding-carry book comes close to a Sharpe 95% CI above zero. The one book that cleared that bar in \`874f380\` (all-active weekly, 86 coins, Sharpe 1.19 [+0.14, +2.23]) falls to **−3.9%/yr, Sharpe −0.45 [−1.54, +0.72]** on the full universe. Full delisted coverage kills it before slippage is even applied; realistic impact costs make it worse.

- Script: \`research/crypto_xs_funding_full_universe_audit.py\` (rerun: \`OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_xs_funding_full_universe_audit.py\`)
- Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Offline only. \`data/spl116/\` is 64 MB.
- Follow-up to \`874f380\` (\`research/CRYPTO_XS_FUNDING_CARRY_AUDIT.md\`), which left this lead CONDITIONAL on 86 coins (51 cached + 35 delisted).

## Data and universe

- **Enumeration.** S3 listings of \`data.binance.vision\`: \`daily/klines/\` has 947 USDT perpetual symbols (monthly \`klines/\` 935, monthly \`fundingRate/\` 936). Five symbols with non-ASCII (Chinese) tickers were missed by the first pass because of URL encoding and were recovered. \`GAIBUSDT\` has funding but no klines and is excluded. 12 tokenised-equity perps listed in December 2026 (ANDD, IVV, TSM, ...) have klines but no funding in the archive and are excluded.
- **Final universe: 935 USDT-M perps** with both klines and settled funding. **171 stopped trading before 2026-12-26** (by year of last trade: 2020: 1, 2021: 3, 2022: 13, 2023: 3, 2024: 28, 2025: 47, 2026: 76); 764 were still trading. Average eligible coins per OOS day: 349 (all active), 60 (>= $50M/day), 30 (Top-30).
- **Coverage in time.** Daily and 1h klines run through 2026-12-27 (daily archive). Settled funding in the archive ends **2026-11-30**; there is no December 2026 funding file, and the Binance API returns HTTP 451 from this machine. So the OOS window stays 2023-01-01 to 2026-11-30, and December 2026 is reported only as a price-only diagnostic.
- Stored compactly: daily klines (open, close, volume, quote volume), 1h opens/closes at 00, 01, 04, 08 UTC, each coin's final traded 1h bar, and funding. Raw zips were never written to disk.
- Same accounting as \`874f380\`: signal = trailing 7d settled funding at the close of day t, long lowest quintile / short highest quintile, 0.5/0.5, BTC hedge from trailing beta, execution at +1h (also +0h, +4h, +8h), net of round-trip cost, Sharpe over T-bills, 10-day block bootstrap (2,000 resamples), 200 random-rank placebos.

### Data problems found and fixed before judging

1. **Contract redenominations / splits.** Five contracts stepped to a new price scale between two consecutive traded hours and stayed there: KORU 2026-07-15 (÷21.2), CRWD 2026-07-02 (÷4.0), SNDK 2026-11-20 (÷8.0), SNXX 2026-12-08 (×8.3), CYPH 2026-12-11 (×10.0). Holders are made whole by the multiplier change, so the raw ratio is not a return. Uncorrected, the SNXX step alone cost the Top-30 book −54% on 2026-12-08. Prices before each step are rescaled. Every other >2.2x / <0.45x move between snapshots was checked against the 1h bars and was a continuous traded move (real pumps and crashes), and those are kept.
2. **Relistings and ticker reuse.** 15 symbols went silent for 14+ days and later resumed, sometimes at a completely different price scale (MDT 0.063 → 95.3, NU 0.53 → 12.4, ANT 8.9 → 97, BNX 85.6 → 1.41). The old code kept such a symbol "alive" through the gap because it traded again later, so a held position was carried across the gap and booked the jump. Now the symbol is dead during the gap (position closed at the last traded price), the new episode needs 60 days of its own history, and the gap return is excluded from beta and volatility. Uncorrected, this produced BTC hedge weights up to 20x capital in the all-active book.

## 1. Reproduction of 874f380 on its 86 coins (fresh download, +1h, 10 bps)

| Book | 874f380 | This run (86 coins) |
|---|---|---|
| Top-30 daily | +20.3%/yr, Sharpe 0.71 [−0.35, +1.66], DD −48.8% | +19.8%/yr, Sharpe 0.70 [−0.39, +1.70], DD −48.1% |
| >= $50M/day daily | +27.2%/yr, Sharpe 0.97 [−0.16, +1.92] | +26.3%/yr, Sharpe 0.93 [−0.23, +1.91] |
| All active weekly | +28.8%/yr, Sharpe 1.19 [+0.14, +2.23] | +27.6%/yr, Sharpe 1.14 [+0.03, +2.13] |
| All active daily | +21.8%/yr, Sharpe 0.92 | +20.9%/yr, Sharpe 0.88 |

The earlier results reproduce within about 1 point of CAGR. The small gaps come from the relisting fix (BNX is one of the 86) and the extra December data used only for marks.

## 2. Full universe: baselines and pre-registered variants (+1h, OOS)

Variants (fixed set, no grid): equal weight (EW) or inverse 30d volatility within each leg with a 5% single-coin cap (InvVol); BTC hedge from trailing 30d beta (as in 874f380) or trailing 60d beta (BTC-beta-neutral variant).

| Book | CAGR 10 bps | Sharpe [95% CI] | 4 bps CAGR / Sharpe | 16 bps CAGR / Sharpe | Max DD | 2023 | 2024 | 2025 | 2026 (to Nov 30) |
|---|---|---|---|---|---|---|---|---|---|
| **Top-30 daily, EW, beta30** | +10.2% | 0.35 [−0.70, +1.55] | +15.8% / 0.46 | +4.9% / 0.24 | −68.7% | +52.5% | +83.8% | −56.4% | +20.0% |
| Top-30 daily, InvVol | +8.6% | 0.28 [−0.77, +1.47] | +11.9% / 0.39 | +5.5% / 0.17 | −47.8% | +29.3% | +45.8% | −36.6% | +15.7% |
| Top-30 daily, EW, beta60 | +17.0% | 0.48 [−0.59, +1.73] | +22.5% / 0.59 | +11.7% / 0.38 | −66.1% | +52.1% | +95.2% | −54.4% | +36.5% |
| Top-30 daily, InvVol, beta60 | +12.6% | 0.41 [−0.65, +1.65] | +15.7% / 0.52 | +9.5% / 0.31 | −45.3% | +29.2% | +51.2% | −34.9% | +25.1% |
| **>= $50M/day daily, EW, beta30** | +4.2% | 0.16 [−0.76, +1.29] | +9.0% / 0.29 | −0.4% / 0.04 | −53.2% | +25.2% | +45.9% | −19.8% | −20.0% |
| >= $50M/day, InvVol | +10.8% | 0.34 [−0.69, +1.54] | +15.6% / 0.50 | +6.1% / 0.19 | −42.5% | +12.6% | +59.3% | −1.9% | −15.2% |
| >= $50M/day, EW, beta60 | +7.9% | 0.26 [−0.67, +1.38] | +12.6% / 0.38 | +3.4% / 0.14 | −48.4% | +25.2% | +47.8% | −23.9% | −4.4% |
| >= $50M/day, InvVol, beta60 | +13.4% | 0.43 [−0.60, +1.57] | +18.2% / 0.58 | +8.8% / 0.28 | −39.6% | +12.5% | +62.1% | −5.0% | −5.5% |
| **All active weekly, EW, beta30** | **−3.9%** | **−0.45 [−1.54, +0.72]** | −2.5% / −0.36 | −5.4% / −0.55 | −56.0% | +16.4% | +28.2% | +21.5% | −52.8% |
| All active weekly, InvVol | +4.3% | 0.05 [−1.08, +1.14] | +6.0% / 0.16 | +2.7% / −0.07 | −42.1% | +10.4% | +31.6% | +34.4% | −39.5% |
| All active weekly, EW, beta60 | −4.0% | −0.46 [−1.53, +0.71] | −2.5% / −0.37 | −5.4% / −0.55 | −55.3% | +14.6% | +29.3% | +18.7% | −51.5% |
| All active weekly, InvVol, beta60 | +3.8% | 0.01 [−1.07, +1.10] | +5.4% / 0.12 | +2.2% / −0.11 | −41.8% | +7.5% | +31.9% | +32.5% | −38.4% |

- **No book, baseline or variant, has a Sharpe CI above zero.** The highest lower bound of any full-universe Sharpe CI, across all books, lags, cost levels and impact scenarios, is −0.51.
- Realised BTC beta of every book is between −0.05 and 0.00, so the returns are not disguised BTC beta. The 60d hedge changes results only slightly.
- Inverse-vol legs cut max drawdown by 14–21 points, but they also cut returns, and Sharpe does not improve for Top-30. The 5% cap binds on the hedge side too: the BTC hedge leg is not capped, and average gross exposure of InvVol books is 0.7–1.1.
- Execution lag, baseline EW books, 10 bps, Sharpe: Top-30 +0h 0.40, +1h 0.35, +4h 0.29, +8h 0.24. >= $50M: 0.12, 0.16, 0.09, −0.05. All-active weekly: −0.56, −0.45, −0.46, −0.57. Lag is not what kills it.
- Placebo (200 random-rank runs, +1h, 10 bps): Top-30 EW p = 0.005, Top-30 InvVol p = 0.005, >= $50M EW p = 0.005, >= $50M InvVol p = 0.005, all-active weekly EW p = 0.249, all-active weekly InvVol p = 0.015. As in 874f380, the placebo only says funding ranks beat random ranks net of the same costs. It does not say the Sharpe is above zero, and for all-active weekly the ranking no longer beats random reliably.

## 3. Slippage and capacity (+1h, 10 bps fee + square-root impact, Y = 1.0)

One-way impact = Y · sigma_30d · sqrt(trade notional / ADV_30d), with ADV = trailing 30d median quote volume. Y = 0.5 is also reported in \`results.json\`.

| Book | Flat 10 bps | $50k | $250k | $1M |
|---|---|---|---|---|
| Top-30 EW | +10.2% / 0.35 | +6.1% / 0.26 | +1.2% / 0.16 | −7.1% / −0.04 |
| Top-30 InvVol, beta60 | +12.6% / 0.41 | +10.6% / 0.35 | +8.3% / 0.26 | +4.2% / 0.12 |
| >= $50M EW | +4.2% / 0.16 | +0.4% / 0.06 | −4.0% / −0.07 | −11.5% / −0.30 |
| >= $50M InvVol, beta60 | +13.4% / 0.43 | +10.0% / 0.32 | +5.9% / 0.18 | −1.1% / −0.07 |
| All active weekly EW | −3.9% / −0.45 | −5.7% / −0.57 | −7.9% / −0.71 | −11.6% / −0.97 |
| All active weekly InvVol | +4.3% / 0.05 | +2.5% / −0.08 | +0.3% / −0.24 | −3.5% / −0.53 |

Impact cost at $250k and Y = 1 is about 8.5%/yr for the Top-30 EW book and 13%/yr for all-active weekly EW. Even at $50k, no book gets a CI above zero.

## 4. Delisting exits

- 171 delisted contracts. On their final trading day, 29 fell 20% or more and 4 fell 50% or more (LUNA −99.3% on 2022-05-12, LYN −74.1%, NFP −69.5%, RVV −55.5%). The final 1h close equals the final daily close for every delisted coin, so the last traded price is the exit mark.
- Positions are marked through the final traded bar and closed, with exit turnover, on the first period after the last trade. Held on their last trading day: Top-30 3 coins, >= $50M 9 coins, all-active weekly 129 coins. Forced exits after delisting: 4, 9 and 129 coins.
- Delisted coins' OOS contribution: Top-30 price +0.6%, funding +13.5%; >= $50M price −17.0%, funding +15.0%; all-active weekly price −3.7%, funding +21.6%. Delistings themselves are not the main damage. The damage comes from the much wider cross-section of small coins that the full universe adds, which changes which coins land in each quintile.

## 5. Drawdowns, squeezes, concentration, leverage (OOS, +1h, 10 bps)

**Top-30 EW baseline:** max DD −68.7%, peak 2025-02-07, trough 2026-03-09 (395 days). Over that stretch price P&L was −142.6% and funding +54.1%. The long leg lost −81.1% and the short leg −61.5% on price. Worst days: 2025-09-08 −31.2% (short MYX −24.3%, MYX ADV $206M), 2025-12-31 −23.2% (short LIGHT −22.8%, ADV $105M), 2025-09-07 −14.4% (short MYX −15.1%). These are short squeezes, but on liquid coins with $100M–$200M daily volume, not tiny illiquid ones. MYX (−51.9%) and LIGHT (−27.3%) are the two worst coins of the OOS period. The best 10 days exceed total log growth (share > 1) because the rest of the period lost money; without them CAGR is −13.2%.

**>= $50M EW:** max DD −53.2%, 2026-06-03 to 2026-11-30. Worst days 2026-06-11 −12.1% (short ESPORTS), 2026-11-29 −11.6% and 2026-11-08 −11.4% (short EVAA, short JCT). Long-leg price losses (−59.5%) exceeded short-leg losses (−27.6%) in the drawdown.

**All-active weekly EW:** max DD −56.0%, 2025-12-09 to 2026-11-30. Coins with ADV below $10M contributed −60.2% over that stretch. Worst day 2026-04-12 −9.3% (short RAVE, ADV $4.3M). Here the losses are short squeezes on small illiquid coins, and 2026 (to Nov 30) was −52.8%.

**Leverage (constant-leverage, daily, maintenance margin 2.5% of gross notional):**

| Book | 1x max DD | 2x max DD | 3x max DD | 3x worst day | Days in >30% DD (1x / 2x / 3x) | Liquidation days |
|---|---|---|---|---|---|---|
| Top-30 EW | −68.7% | −94.2% | −99.8% | −93.7% | 596 / 829 / 1000 | 1 at 3x |
| Top-30 InvVol | −47.8% | −76.4% | −91.3% | −56.2% | 330 / 622 / 776 | 0 |
| >= $50M EW | −53.2% | −81.5% | −94.4% | −46.5% | 120 / 647 / 916 | 0 |
| All-active weekly EW | −56.0% | −81.7% | −92.9% | −27.7% | 226 / 238 / 262 | 0 |
| All-active weekly InvVol | −42.1% | −67.4% | −82.3% | −22.2% | 177 / 233 / 235 | 0 |

Even at 1x, every baseline spends 120–596 OOS days more than 30% below its peak. At 2x or 3x the books are effectively wiped out by drawdown, and Top-30 at 3x hits the liquidation threshold on its −31% day (2025-09-08). The check uses daily marks, so intraday margin breaches are not visible and real liquidation risk is higher.

## 6. Funding vs price attribution by year (annualised, +1h, baseline EW, beta30)

| Book | | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (to Nov 30) |
|---|---|---|---|---|---|---|---|
| Top-30 | funding | +24.9% | +22.1% | +31.8% | +11.1% | +28.2% | +73.8% |
| | price | +61.6% | −41.5% | +20.7% | +62.4% | −86.1% | −27.5% |
| | cost | 7.9% | 7.1% | 7.0% | 7.8% | 8.8% | 9.6% |
| >= $50M | funding | +20.2% | +20.3% | +26.7% | +11.6% | +36.7% | +75.6% |
| | price | +57.1% | −44.1% | +4.9% | +35.3% | −45.5% | −75.6% |
| All active weekly | funding | +20.5% | +14.6% | +12.5% | +10.9% | +31.6% | +40.2% |
| | price | +37.2% | −5.1% | +6.2% | +17.5% | −8.4% | −117.8% |

Funding income is positive every year and large in 2026, but the price leg decides the outcome and is negative in 2025 and 2026 for every baseline. In 2026 the long leg lost money on price in all three books (Top-30 −73.0%/yr, >= $50M −76.4%/yr, all-active −50.4%/yr), so the earlier "long leg carries the price profit" pattern reversed.

**December 2026 (price only, no funding data, 25 days, cumulative):** Top-30 EW −12.8%, >= $50M EW −1.2%, all-active weekly EW −1.8%. Not usable as a carry test because settled funding is unavailable and the books held a BTC hedge above 1x capital on some days while BTC fell about 25% on Dec 3–5.

## Verdict

**NO-GO.**

- Full delisted and full-universe coverage removes the only CI-clearing result: all-active weekly goes from Sharpe 1.19 [+0.14, +2.23] to −0.45 [−1.54, +0.72].
- The liquid books are weak even before impact costs: Top-30 +10.2%/yr, Sharpe 0.35 [−0.70, +1.55]; >= $50M +4.2%/yr, Sharpe 0.16 [−0.76, +1.29].
- Inverse-vol weighting and 60d beta hedging reduce drawdowns but do not lift any Sharpe CI above zero.
- Realistic impact at $250k turns the baselines to roughly zero or negative.
- Drawdowns of −42% to −69% at 1x, driven by short squeezes (on liquid coins for Top-30, on small coins for all-active), are not survivable with leverage.
- The cross-sectional funding rank still beats random ranks for the liquid books, but that is not a tradable edge after costs.

## Unanswered questions / what remains

- December 2026 settled funding is not in the public archive and the API is geo-blocked here, so there is no true forward funding window after Nov 2026.
- Actual delisting settlement prices and order-book depth are not in the archive; last traded price and the square-root impact model stand in for them.
- Whether a funding-only book (hedging out the price leg more tightly, or trading funding spreads directly) behaves differently was not tested; the price leg, not funding, drives the losses.
- Tokenised equity and commodity perps are inside the full universe from 2026 and can enter Top-30 by volume; a crypto-only universe was not separately tested.
