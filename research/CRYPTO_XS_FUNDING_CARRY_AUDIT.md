# Audit of Cross-Sectional Crypto Perp Funding Carry (2020–Nov 2026, OOS 2023–Nov 2026)

**Verdict: CONDITIONAL. The carry is real in the ranks, but it is not a proven edge, and it is not tradable as a liquid daily book.**

- The earlier side finding reproduces exactly on the original 51 coins. Daily open gives **+29.2%/yr, Sharpe 1.26 [+0.09, +2.28]**, and daily close gives +16.6%/yr, Sharpe 0.72.
- The **pre-registered rule** is 7d funding, daily rebalance, Top-30 liquid, executed at +1h. On the expanded 86-coin universe it made **+20.3%/yr, Sharpe 0.71 [−0.35, +1.66]**. Its alpha vs BTC is +17.9% [−6.8, +39.6], and its Sharpe difference vs BTC is −0.13 [−1.65, +1.35]. **No confidence interval clears zero.**
- Adding 35 delisted or crashed perps cuts the headline all-active daily book from Sharpe 1.26 to **0.92 [−0.25, +1.97]** at +0h/+1h.
- Execution lag is not the main problem. From +0h to +4h the result barely moves. It decays at +8h and roughly halves by +24h.
- The return is **mostly price, not funding**. On the pre-registered book, funding contributes +12.3%/yr and price +16.1%/yr before costs of 7.2%/yr. The price part comes almost entirely from the **long leg** (low-funding coins going up).
- The only books whose Sharpe CI clears zero are **all-active** books that include illiquid coins: weekly 7d all-active, +28.8%/yr, Sharpe 1.19 [+0.14, +2.23]. Every liquidity-filtered book has a Sharpe CI that spans zero.

- Script: \`research/crypto_xs_funding_carry_audit.py\` (rerun: \`OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_xs_funding_carry_audit.py\`)
- Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Offline only.
- Scope: the 51 cached coins plus 35 archived delisted perps, which is 86 coins. This is **not** every delisted USDT perp. About 170 USDT perps in the archive stopped trading before late Nov 2026. The download of all of them was stopped to protect disk space (about 12 GiB free), and the scope was cut to about 35 delisted coins.

## Data and method

- **Base universe:** the 51 Binance USDT perpetual daily klines and settled funding rates in \`data/spl108/\`, plus FRED \`DGS3MO\` in \`data/spl101/\`.
- **Added delisted/crashed perps (35), from \`data.binance.vision\` into \`data/spl112/daily/\`:** AGIX, ALPHA, AMB, ANC, BAKE, BAL, BLZ, BNX, BOND, DGB, FTT, GAL, HNT, ICX, KEEP, KEY, KLAY, LINA, LOOM, LRC, LUNA, MATIC, OCEAN, RAY, REEF, REN, RNDR, SC, SRM, STORJ, STRAX, SXP, TOMO, UNFI, XEM (all USDT). EOS, FTM, MKR, OMG and WAVES were already in the 51.
  - LUNA's last trade was 2022-05-12 (it closed that day at 0.008). FTT's was 2022-11-14, SRM and RAY 2022-11-15, ANC 2022-05-13.
- **Delisting handling:**
  - After a contract's last traded daily bar, the archive keeps zero-volume filler bars at a flat price. Those bars are dropped.
  - A held coin is marked at its last traded price. It is closed, and charged exit turnover, on the first period that starts after its last traded day. That is settlement at the final traded bar before the halt.
  - Funding settlements recorded after the last trade are ignored. Many delisted contracts keep posting funding rows after they stop trading.
  - Binance's actual delisting settlement price is not in the archive, so the last traded price stands in for it.
- **Hourly execution:** Binance 1h klines for all 86 coins, Dec 2020–Dec 1 2026, kept only as the opens of the 00, 01, 02, 04 and 08 UTC bars (\`data/spl112/hourly/\`, 27 MB). The hour-0 open matches the daily open exactly (max relative difference 0).
  - The signal is computed at the close of day t, which is 00:00 UTC on day t+1.
  - **+0h** trades at that 00:00 open. This is the earlier "open(t+1)" and has zero lag.
  - **+1h, +2h, +4h, +8h** trade at that hour UTC on day t+1.
  - **+24h** trades at 00:00 UTC on day t+2. This is the earlier "close(t+1)".
  - A position pays the funding settlements strictly after entry and up to exit. A settlement stamped a few ms after the hour counts as on the hour.
- **Liquidity filters, strictly causal:** each uses the trailing 30d median daily quote volume through the close of day t.
  - Top-20 and Top-30 keep that many coins.
  - ">= $50M/day" keeps coins at or above that median.
  - "All active" keeps every coin that traded on day t and has at least 60 days of history.
- **Book:** long the lowest-funding quintile and short the highest, 0.5/0.5, equal-weighted. It is hedged with BTC using each coin's trailing 30d beta. Quintiles need at least 10 eligible coins.
- **Pre-registered primary:** 7d funding window, daily rebalance, Top-30 liquid, +1h execution, expanded universe. The grid also covers windows of 3d, 7d and 14d, daily vs weekly, four liquidity filters, six lags, and both universes. In-sample selection uses 2021–2022 Sharpe only.
- **Costs and statistics:** net of 10 and 20 bps round trip plus actual settled funding. Sharpe is excess over T-bills, annualised with √365. Confidence intervals use a 10-day block bootstrap with 2,000 resamples. The placebo uses 200 random-rank runs. OOS is 2023-01-01 to 2026-11-30.
- **BTC buy-and-hold, OOS:** CAGR 38.7%, Sharpe 0.84.

## 1. Survivorship / delisted perps (7d, daily, 10 bps)

| Universe / filter | Lag | Net CAGR | Sharpe [95% CI] | Alpha vs BTC [95% CI] | Max DD |
|---|---|---|---|---|---|
| 51 coins, all active | +0h | +29.2% | 1.26 [+0.09, +2.28] | +23.2% [+1.9, +42.2] | −38.5% |
| 51 coins, all active | +1h | +27.6% | 1.20 [+0.04, +2.19] | +22.1% [+1.0, +40.7] | −39.6% |
| **86 coins, all active** | +0h | +21.7% | 0.92 [−0.25, +1.98] | +17.2% [−4.2, +35.9] | −29.4% |
| **86 coins, all active** | +1h | +21.8% | 0.92 [−0.25, +1.97] | +17.3% [−3.9, +35.8] | −29.6% |
| 86 coins, Top-30 | +1h | +20.3% | 0.71 [−0.35, +1.66] | +17.9% [−6.8, +39.6] | −48.8% |

- Delisted coins were held on 1,327 of the OOS days in the all-active book, and on 566 days in the Top-30 book.
- Their effect is roughly neutral in total. In the all-active book they lost 24–28% of capital on price over the OOS period but collected about 28% in funding. In the Top-30 book they lost 9.0% on price and collected 12.9% in funding.
- The damage is concentrated in a few names. BAKE (−22%) and STORJ (−15%) are the two worst coins in the all-active book.
- The Sharpe drop from 1.26 to 0.92 comes from the wider universe changing quintile membership and from those losses. Either way, the headline CI no longer clears zero.

## 2. Hourly execution lag (7d, daily, 10 bps, 86 coins)

| Filter | +0h | +1h | +2h | +4h | +8h | +24h |
|---|---|---|---|---|---|---|
| All active | +21.7% / 0.92 | +21.8% / 0.92 | +21.8% / 0.92 | +22.7% / 0.99 | +19.1% / 0.80 | +12.8% / 0.51 |
| **Top-30 (primary)** | +18.5% / 0.65 | **+20.3% / 0.71** | +16.8% / 0.59 | +18.1% / 0.64 | +12.0% / 0.41 | +12.2% / 0.42 |
| Top-20 | +23.8% / 0.73 | +25.0% / 0.76 | +22.5% / 0.69 | +22.0% / 0.69 | +19.4% / 0.62 | +19.1% / 0.60 |
| >= $50M/day | +27.6% / 0.97 | +27.2% / 0.97 | +25.8% / 0.92 | +24.1% / 0.86 | +17.1% / 0.60 | +6.5% / 0.19 |
| 51 coins, all active | +29.2% / 1.26 | +27.6% / 1.20 | +27.5% / 1.18 | +27.8% / 1.22 | +24.0% / 1.08 | +16.3% / 0.71 |

Cells show net CAGR / Sharpe. The +29.2% is **not** a zero-lag illusion in the first few hours. Waiting 1–4 hours costs almost nothing. The decay shows up between +4h and +24h, and it is mostly in the price leg. For Top-30, price P&L falls from +16.1%/yr at +1h to +9.1% at +8h and +9.9% at +24h, while funding stays near +12%/yr.

Primary-book CIs by lag:

| Lag | Sharpe [95% CI] | Alpha [95% CI] | Sharpe diff vs BTC [95% CI] | At 20 bps: CAGR / Sharpe |
|---|---|---|---|---|
| +0h | 0.65 [−0.43, +1.58] | +16.1% [−9.0, +37.8] | −0.19 [−1.71, +1.25] | +10.3% / 0.34 |
| +1h | 0.71 [−0.35, +1.66] | +17.9% [−6.8, +39.6] | −0.13 [−1.65, +1.35] | +11.9% / 0.41 |
| +4h | 0.64 [−0.43, +1.62] | +15.8% [−8.6, +37.6] | −0.20 [−1.75, +1.26] | +9.9% / 0.33 |
| +8h | 0.41 [−0.67, +1.36] | +10.3% [−14.1, +31.4] | −0.43 [−1.93, +1.01] | +4.2% / 0.10 |
| +24h | 0.42 [−0.62, +1.33] | +10.5% [−13.3, +31.7] | −0.42 [−1.91, +1.01] | +4.4% / 0.11 |

## 3. Liquidity, rebalance frequency, funding window

At +1h, 10 bps, 86 coins, 7d window:

| Filter | Daily: CAGR / Sharpe [CI] / 20 bps Sharpe | Weekly: CAGR / Sharpe [CI] / 20 bps Sharpe |
|---|---|---|
| All active | +21.8% / 0.92 [−0.25, +1.97] / 0.59 | **+28.8% / 1.19 [+0.14, +2.23]** / 1.05 |
| Top-30 | +20.3% / 0.71 [−0.35, +1.66] / 0.41 | +19.7% / 0.71 [−0.33, +1.69] / 0.58 |
| Top-20 | +25.0% / 0.76 [−0.37, +1.76] / 0.49 | +26.4% / 0.84 / 0.72 |
| >= $50M/day | +27.2% / 0.97 [−0.16, +1.92] / 0.64 | +25.1% / 0.90 / 0.76 |

- **In-sample selection disagrees with the pre-registered rule.**
  - The best 2021–2022 Sharpe on the expanded universe at +1h is **all-active, 3d, daily** (IS Sharpe 2.29). OOS it made +22.1%/yr, Sharpe 0.98 [−0.16, +1.96].
  - Within Top-30 at +1h, the IS pick is **3d, daily** (IS 1.79). OOS it made +12.5%/yr, Sharpe 0.44, and −0.07 at 20 bps.
  - The 3d window looks great in 2021 (+205% to +250%) and then fails. It is negative in 2026 in every liquidity-filtered version.
- **Window comparison, Top-30 daily, +1h, OOS Sharpe:** 3d 0.44, 7d 0.71, 14d 0.57. All-active: 3d 0.98, 7d 0.92, 14d 1.32. The 14d all-active result is the best OOS number in the grid, but it was not selected in sample (IS 1.12) and it includes illiquid coins.
- Weekly rebalance roughly halves turnover (about 59x vs 144x a year for Top-30). That helps at 20 bps, but it does not lift the Top-30 Sharpe.

## 4. Diagnostics (OOS, 10 bps)

**Funding vs price P&L, per year, annualised sums:**

| Book | Funding/yr | Price/yr | Cost/yr | Price, long leg (sum) | Price, short leg (sum) | Funding, long / short (sum) |
|---|---|---|---|---|---|---|
| Primary: Top-30, +1h | +12.3% | +16.1% | 7.2% | +103% | −40% | +26% / +22% |
| All active, +1h | +14.8% | +12.7% | 6.1% | +63% | −13% | +33% / +25% |
| >= $50M, +1h | +12.3% | +21.8% | 7.4% | +108% | −23% | +26% / +22% |

These are sums of daily P&L over the 3.9 OOS years.

- Funding is reliably positive on both legs, at about +12–15%/yr. That is the carry.
- The price leg is larger than the funding leg on the liquid books. It is **not** a short-squeeze story: the short leg loses money on price, but the long leg gains far more.
- So the strategy is partly a bet that low-funding coins outperform. That bet is noisy, and it is what decays with execution lag.

**Concentration and years, primary book (+1h):**

- The best 10 OOS days make up **66%** of OOS log growth. Without them the book made +6.5%/yr, Sharpe 0.19.
- Breakeven round-trip fee: 39.5 bps. Turnover: 144x per year. Max DD: −48.8%.

| Year | 2021 (IS) | 2022 (IS) | 2023 | 2024 | 2025 | 2026 (to Nov 30) |
|---|---|---|---|---|---|---|
| Primary Top-30 +1h | +94.9% | −18.4% | −5.3% | +24.7% | +37.4% | +27.0% |
| 86 coins, all active +1h | +128.3% | +11.2% | −0.4% | +33.7% | +27.1% | +27.7% |
| 86 coins, all active, weekly +1h | +99.7% | +22.1% | −1.7% | +32.4% | +38.4% | +49.5% |
| 51 coins, all active +0h | +92.5% | +27.2% | −14.4% | +42.8% | +55.3% | +43.9% |

In the primary book, funding P&L by year was +24.5% (2021), +22.5% (2022), +20.0% (2023), +10.5% (2024), +6.3% (2025) and +11.4% (2026). Price P&L was +57.3%, −33.3%, −15.5%, +22.3%, +35.6% and +20.5%. The carry income roughly halved after 2023, and the price leg decided the result.

**Funding-spread compression** (top-minus-bottom quintile of trailing-7d funding, annualised):

| Universe / filter | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| 86 coins, all active | 60.7% | 49.7% | 40.2% | 34.8% | 28.5% | 40.7% |
| 86 coins, Top-30 | 63.0% | 50.4% | 48.2% | 25.6% | 16.4% | 31.1% |
| 86 coins, Top-20 | 54.5% | 49.9% | 53.4% | 29.0% | 15.0% | 28.1% |

The spread on liquid coins fell by about half from 2021 to 2025, then partly recovered in 2026.

**Placebo (200 random-rank runs):** p = 0.005 for every daily book tested, and p = 0.015 for Top-30 weekly. The random books lose heavily (mean placebo Sharpe about −2.0 for daily Top-30) because they pay the same turnover costs with no signal. So the placebo shows the funding ranking beats random ranking. It does not show the Sharpe is above zero.

## Verdict

**CONDITIONAL.**

- **What survived:**
  - The signal is real in the cross-section: it beats every placebo.
  - It does not depend on zero-lag execution: +1h to +4h is about the same as +0h.
  - Funding income is positive in every OOS year.
  - Point estimates stay positive after adding 35 delisted and crashed perps.
- **What failed:**
  - The pre-registered liquid rule has a Sharpe CI that spans zero at every lag, a negative Sharpe difference vs BTC, and 66% of its growth in 10 days.
  - It lost money in 2022 and 2023.
  - The in-sample pick (3d) fails OOS.
  - Most of the profit is a price bet on the long leg, not funding.
  - The delisting-expanded headline drops from Sharpe 1.26 to 0.92, and its CI no longer clears zero.
  - The only CI-clearing books are all-active, which include illiquid coins and have no capacity check.
- **Not a GO.** It would need a point-in-time universe of every delisted perp, a capacity and slippage model for the illiquid legs, and fresh forward data before it could be called an edge.

## Unanswered questions / what remains

- The full delisted universe: about 170 dead USDT perps exist in the archive, and only 35 were added.
- Capacity: order-book depth and slippage for the smaller coins that drive the all-active books, which are the only ones with a CI above zero.
- Whether the long-leg price effect is a separate, hedgeable anomaly, or just noise from a few coins and days.
- Maker-fee execution, and Binance's actual delisting settlement prices.
- Forward (post-Nov 2026) data. Every variant here has now been looked at on 2023–2026.

