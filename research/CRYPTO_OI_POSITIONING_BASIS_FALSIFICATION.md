# Crypto Derivatives Positioning, OI Crowding, Taker Flow and Premium-Index Falsification (2021–Nov 2026, OOS 2023–Nov 2026)

**Verdict: CONDITIONAL.** Four of the five pre-registered sleeves fail out of sample: premium-index (basis) fades, open-interest crowding fades, taker-flow momentum/exhaustion, and the inverse-vol crowding composite. One pre-registered sleeve does not fail: **following top-trader minus retail long/short positioning** (Sleeve 3b). At +1h and 10 bps it returns **+45.2%/yr, Sharpe 1.40 [0.39, 2.23]**, is positive in every OOS year, survives Benjamini-Hochberg across the 10 primary tests (q = 0.027), beats 200 within-day permutation placebos (p = 0.005), and stays positive with $250k square-root impact (Sharpe 1.05). It is **not GO** because (1) Binance's top-trader ratio is missing for most of 2022, so there is no real pre-OOS confirmation (Dec 2021–2022 is −1.0%), (2) 2024 is only +7.3%, (3) the edge decays when the signal is one day stale (Sharpe 0.78, CI crosses 0) and the 3-day mean version has CI crossing 0, and (4) the closely related retail-fade sleeve is mostly the same bet (cross-sectional rank correlation 0.73) and does not clear BH on the primary config (q = 0.14). It needs a forward check on data after Nov 2026 and a fill/borrow-free execution check before any capital. $0 live capital.

- Script: \`research/crypto_oi_positioning_basis_falsification.py\`
- Rerun: \`OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_oi_positioning_basis_falsification.py evaluate\` (download step: \`... download\`, skips symbols already parsed)
- Cost: $0 live capital, $0 BigQuery, $0 paid APIs. \`data/spl119/\` is 28 MB. Free disk on \`/System/Volumes/Data\`: 11 GiB.

## Data and universe

- **Price / funding panel.** Reused \`data/spl116/\` from the full-universe funding audit (\`8be05af\`): 935 Binance USDT-M perps with klines and settled funding, including delisted contracts, with the 5 split/redenomination fixes (KORU, CRWD, SNDK, SNXX, CYPH) and the 15 silent-gap relisting fixes. The audit's \`Universe\`, \`run_book\`, \`net_flat\` and \`net_impact\` do the accounting, so execution lags, funding and delisting exits match that audit.
- **Liquid download universe.** Every USDT-M perp that, on any day from 2021-01-01 to 2026-12-27, was active (60+ days since listing or relisting) and either in the top 40 by trailing 30d median quote volume or at/above $50M/day. That rule gives **440 symbols**, not the 80–120 estimated, because many coins pass through the top 40 briefly. Delisted coins that qualified at the time are included. The vectorized selection takes about 2 seconds.
- **Metrics.** \`data/futures/um/daily/metrics/{SYM}/{SYM}-metrics-{date}.zip\`, 5-minute snapshots: \`sum_open_interest\`, \`sum_open_interest_value\`, \`count_toptrader_long_short_ratio\`, \`sum_toptrader_long_short_ratio\`, \`count_long_short_ratio\`, \`sum_taker_long_short_vol_ratio\`. There is no monthly metrics archive. **448,410 daily files** for the 440 symbols, all parsed in memory. Availability: BTC from 2020-09-01; 125 symbols start 2021-12-01; most others start when they list. Coverage of the liquid set is about 10% in 2021 and 98–100% from 2022 on, so OI/positioning sleeves have essentially no 2021 sample.
- **Top-trader gap.** \`sum_toptrader_long_short_ratio\` is present on 96.5% of rows in 2021 but only **18.9% in 2022** (Feb–May and Jul–Nov 2022 are almost entirely missing), then 97–99% from 2023. Sleeve 3b therefore cannot be checked on 2022.
- **Premium index.** \`monthly/premiumIndexKlines/{SYM}/1h/\` plus daily files after the last month, 440/440 symbols, 2020-01-01 to 2026-12-27. Two non-ASCII tickers (币安人生USDT, 龙虾USDT) were missed by the first pass because the symbol was URL-encoded twice in the listing call; both were recovered. Early files have no CSV header and later files use different column names (\`qv\` vs \`quote_volume\`), which is handled by positional columns. The 23:00 hourly close (the last print of the day) is exactly 0 on 36% of rows while the daily mean is exactly 0 on only 2.4%, so the **daily mean of hourly premium closes** is the basis measure, not the last print.
- Each metrics day is reduced to the last snapshot at or before 00:00 UTC of the next day (open interest, ratios) and the day's mean log taker ratio. Stored as float32 zstd parquet: \`metrics_daily.parquet\` (17 MB) and \`premium_daily.parquet\` (12 MB). Raw zips were never written. Per-symbol parts were deleted after combining.

## Pre-registered design

Point-in-time trading universe on each day: active coins in the download universe that are top-40 by trailing 30d median quote volume or ≥ $50M/day (average 49–75 coins/day). Signals use only data through the close of day t (00:00 UTC). Cross-sectional z-scores are winsorized at the 2nd/98th percentile within the liquid set. Book: long top quintile / short bottom quintile of the score, 0.5 gross per side, equal weight (inverse 30d vol for Sleeve 5), daily. Also a 3-day holding variant (rebalance every 3rd day). Execution at +1h (primary) and +4h from hourly opens. Settled funding is charged/credited on held positions. Costs: 4 / 10 / 16 bps round trip, plus 10 bps fee + square-root impact (Y = 1) at $50k / $250k / $1M. Sharpe is excess over 3-month T-bills; 95% CI from a 10-day block bootstrap (2,000 draws). One-sided p-values use Newey-West (10 lags).

| Sleeve | Score (higher = long) |
|---|---|
| S1 basis fade 1d / 3d / 7d | minus z of the daily-mean premium, averaged over 1, 3 or 7 days |
| S2 OI crowding fade 3d / 7d | minus [z(k-day change in log open-interest contracts) + z(k-day log price return)] |
| S3a retail L/S fade | minus z of log global account long/short ratio |
| S3b top-trader minus retail, follow | z of [log top-trader position L/S ratio − log retail account L/S ratio] |
| S4 taker momentum / exhaustion fade | plus / minus z of the day's mean log taker buy/sell volume ratio |
| S5 inverse-vol composite | minus mean of [z(3d premium), average of the two S2 3d z-scores, z(retail L/S)] |

OI changes that span a redenomination or a relisting gap are blanked.

## Results: primary configs (daily hold, +1h, OOS 2023-01-01 to 2026-11-30)

| Sleeve | CAGR 10 bps | Vol | Sharpe [95% CI] | Max DD | 4 bps Sharpe | 16 bps Sharpe | $250k impact Sharpe / CAGR | NW p | BH q | Placebo p |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 basis fade 1d | −13.2% | 33.6% | −0.38 [−1.40, 0.68] | −66.8% | −0.10 | −0.67 | −0.99 / −29.3% | 0.767 | 1.00 | 0.015 |
| S1 basis fade 3d | −5.1% | 32.6% | −0.14 [−1.10, 1.00] | −56.4% | 0.03 | −0.30 | −0.48 / −15.1% | 0.603 | 1.00 | 0.005 |
| S1 basis fade 7d | −1.0% | 34.4% | 0.01 [−0.89, 1.15] | −41.8% | 0.11 | −0.08 | −0.20 / −7.9% | 0.491 | 1.00 | 0.005 |
| S2 OI crowding fade 3d | −23.7% | 34.2% | −0.75 [−1.72, 0.32] | −74.0% | −0.44 | −1.06 | −1.48 / −40.5% | 0.921 | 1.00 | 0.104 |
| S2 OI crowding fade 7d | −31.8% | 34.7% | −1.06 [−2.07, −0.09] | −83.2% | −0.84 | −1.28 | −1.56 / −42.8% | 0.983 | 1.00 | 0.229 |
| S3a retail L/S fade | +33.4% | 29.9% | 0.96 [−0.08, 1.87] | −26.9% | 1.12 | 0.80 | 0.66 / +22.0% | 0.029 | 0.145 | 0.005 |
| **S3b top-trader − retail follow** | **+45.2%** | 25.7% | **1.40 [0.39, 2.23]** | −18.6% | 1.59 | 1.22 | 1.05 / +32.7% | 0.0027 | **0.027** | 0.005 |
| S4 taker momentum | −14.7% | 23.8% | −0.74 [−1.75, 0.34] | −57.8% | −0.07 | −1.40 | −2.09 / −38.3% | 0.914 | 1.00 | 0.109 |
| S4 taker exhaustion fade | −34.7% | 23.8% | −1.86 [−3.02, −0.83] | −84.0% | −1.20 | −2.53 | −3.23 / −52.8% | 1.000 | 1.00 | 0.771 |
| S5 inverse-vol composite | +11.3% | 25.4% | 0.37 [−0.59, 1.40] | −26.9% | 0.61 | 0.12 | −0.07 / −0.5% | 0.233 | 0.778 | 0.005 |

The permutation placebo shuffles scores across coins within each day, so it keeps the cost drag of random trading (placebo mean Sharpe about −1.4 to −1.7). Beating it means the ranking beats random ranking net of the same costs; it does not by itself mean the Sharpe is above zero. Basis fades beat the placebo while still losing money.

### Yearly OOS returns, lags, holding and attribution (10 bps)

| Sleeve | 2023 | 2024 | 2025 | 2026 (to Nov 30) | +4h Sharpe | 3d-hold +1h Sharpe | Price leg / yr | Funding leg / yr | Cost 10 bps / yr | Pre-OOS 2021–22 Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| S1 basis fade 1d | +27% | −32% | −33% | −1% | −0.54 | −0.49 | −29.6% | +37.4% | 16.2% | 2.58 |
| S1 basis fade 3d | +24% | −8% | −37% | +13% | −0.17 | −0.37 | −27.3% | +36.2% | 8.8% | 2.44 |
| S1 basis fade 7d | +20% | +3% | −33% | +18% | −0.13 | 0.06 | −25.4% | +35.9% | 5.5% | 1.90 |
| S2 OI crowding fade 3d | −23% | −6% | −23% | −37% | −0.78 | −1.06 | — | — | — | 0.44 |
| S2 OI crowding fade 7d | −30% | −17% | −41% | −36% | −1.07 | −1.26 | — | — | — | 0.26 |
| S3a retail L/S fade | +47% | +3% | +31% | +55% | 1.14 | 1.15 | +19.6% | +21.6% | 8.0% | 0.25 |
| **S3b top − retail follow** | +54% | +7% | +43% | +81% | 1.47 | 1.40 | +40.6% | +8.0% | 8.1% | −0.18 (top-trader data mostly missing in 2022) |
| S4 taker momentum | +7% | −35% | −18% | −5% | −0.72 | 0.20 | — | — | — | −1.52 |
| S4 taker exhaustion fade | −46% | −12% | −32% | −42% | −1.99 | −1.39 | — | — | — | −0.18 |
| S5 inverse-vol composite | +30% | +5% | −7% | +19% | 0.34 | 0.03 | −3.5% | +27.8% | 10.4% | 1.11 |

Impact at $50k / $1M, primary config, Sharpe: S3b 1.25 / 0.70; S3a 0.83 / 0.36; S5 0.17 / −0.51; all others negative at $50k.

## What the sleeves say

- **Basis / premium extremes (S1): NO-GO.** The fade was very strong before 2023 (2021: +168% to +201%; 2022 roughly flat) and disappeared OOS. What remains is a funding leg of about +36%/yr, because shorting high-premium coins collects positive funding, and it is eaten by a price leg of about −25% to −30%/yr plus costs. OOS Sharpe is between −0.38 and +0.06.
- **OI surge + price divergence (S2): NO-GO.** Fading crowded OI build-ups loses in every OOS year (−24% to −32%/yr). The opposite sign (following OI-and-price build-ups) is the mirror image before costs, but it was not pre-registered and would face the same turnover; it is not claimed here.
- **Taker flow (S4): NO-GO.** Momentum loses −14.7%/yr daily and is +6.8%/yr with 3-day holding (Sharpe 0.20, CI crosses 0). The exhaustion fade loses heavily.
- **Composite (S5): NO-GO.** +11.3%/yr, Sharpe 0.37 [−0.59, 1.40], negative at $250k impact. Its return is funding (+27.8%/yr), not price (−3.5%/yr).
- **Positioning (S3): CONDITIONAL.** Both S3 books are positive in every OOS year, but 2024 is weak (+3% and +7%). S3b clears BH; S3a does not on the primary config (q = 0.145), though its 3-day-hold and +4h variants have Sharpe CIs above zero.

## Checks on the S3 positioning lead (diagnostic, not new pre-registered tests)

| Check (daily unless noted, +1h, 10 bps, OOS) | Sharpe [95% CI] | CAGR | Note |
|---|---|---|---|
| S3b, signal delayed 1 extra day | 0.78 [−0.29, 1.66] | +23.7% | decays; 3d-hold version 0.30 |
| S3b, signal delayed 2 extra days | 0.31 [−0.70, 1.19] | +9.7% | |
| S3b, 3-day mean of signal | 0.83 [−0.31, 1.75] | +25.8% | |
| S3a, signal delayed 1 extra day | 0.96 [−0.02, 1.89] | +33.6% | retail fade is stable to a 1-day delay |
| S3a, 3-day mean of signal | 1.09 [0.09, 2.00] | +39.4% | |
| Follow top-trader position ratio alone | −0.85 [−1.84, 0.14] | −18.5% | the top-trader level alone is not the signal |
| Follow top-trader account-count ratio minus retail | −0.75 [−1.57, 0.22] | −21.8% | only the position-weighted top-trader ratio works |
| Follow retail (opposite of S3a) | −1.80 [−2.72, −0.79] | −41.6% | |
| 7d price momentum | 0.11 [−0.84, 1.07] | +1.4% | |
| 30d price momentum | 0.68 [−0.28, 1.57] | +26.1% | |

- **Not BTC beta.** Realized BTC beta of S3b is 0.03 and of S3a −0.03.
- **Both legs contribute.** S3b long leg +27.1%/yr, short leg +21.5%/yr. S3a long leg +27.5%/yr, short leg +13.7%/yr.
- **Not driven by delistings.** Delisted coins contribute +12.3%/yr of S3b's P&L and +10.8%/yr of S3a's, so including them helps rather than hurts.
- **Not just momentum.** Cross-sectional rank correlation of the S3b score with 7d / 30d momentum is 0.13 / 0.27.
- **Mostly the retail fade.** S3b correlates 0.73 with the retail-fade score, so the two S3 books are largely one bet: coins where retail accounts are crowded long underperform, and the top-trader position ratio adds something on top.
- **Timing is causal.** The signal at the close of day t is strongly correlated with the return over the day that ends at that close (rank IC +0.075, t ≈ 15), which is the already-realized move. Against the next traded day the rank IC is slightly negative (−0.014), but the quintile spread is positive (+22 bp/day), so the payoff sits in the tails rather than across the whole ranking. The book return reconstructed by hand from weights shifted one day matches the backtest exactly, and same-day weights would show about +300%/yr, which is not what the backtest shows.
- **Why not GO.** No usable pre-2023 sample for top-trader data; 2024 is close to flat; the signal is short-lived (one extra day of delay cuts Sharpe from 1.40 to 0.78); and the result is one family of two correlated sleeves out of ten tests.

## Capital and cost

$0 live capital, $0 BigQuery, $0 paid APIs. Downloads were public \`data.binance.vision\` archives. \`data/spl119/\` is 28 MB after deleting per-symbol parts and listing caches. Free disk at the end: 11 GiB.

## Unanswered questions

- Whether S3b holds after Nov 2026. Settled funding in the archive ends 2026-11-30, and the positioning result has not been seen on any later data.
- Whether the top-trader ratio gap in 2022 can be filled from another source; without it there is no independent earlier sample.
- Real execution: order-book depth and fill quality for the smaller liquid alts at 01:00 UTC, and whether the daily turnover (about 0.44 of gross per day) is achievable at the assumed 10 bps.
- Why the account-count top-trader ratio fails while the position-weighted ratio works, and whether the tail-only payoff (negative rank IC, positive quintile spread) is stable.

## Remaining tests

- Forward / paper check of S3b and S3a on Dec 2026 onward, frozen rules, no refit.
- Capacity and execution audit of S3b at $50k–$250k with realistic alt spreads.
- Resolve the last remaining conditional lead outside crypto (NFL DFS pick'em correlation stacks) separately.
