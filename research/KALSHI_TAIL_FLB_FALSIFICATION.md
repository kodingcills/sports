# Kalshi tail favorite-longshot bias falsification (non-sports, 2024-2026)

**Verdict: NO-GO.** At real pre-close entry prices (T-24h, T-6h, T-1h), buying 85-99c YES favorites or selling 1-15c YES longshots (buying NO) does not produce a net-of-fee edge as a taker at any horizon. The one positive pocket, passive maker bids at T-24h, is an upper bound that assumes fills, is not stable out of sample, and rests on 35-49 fills. $0 live capital.

Script: research/kalshi_tail_flb_falsification.py (stages: universe, candles, analyze). Cache: data/spl118/ (gitignored, 3.2 MB).

## 1. Data

- Universe: settled markets from 257 top-volume series in Economics, Financials, Politics + Elections, Entertainment, Crypto, Science and Technology, Companies, plus sampled hourly BTC/ETH (KXBTCD/KXETHD) events every 4th day, 17:00 ET, 2024-2026, pulled by constructed event ticker (the historical listing is newest-first and ignores time filters). KXHIGH excluded. Live tier /markets?status=settled plus historical tier /historical/markets (cutoff 2026-11-17).
- 183,858 settled binary markets closing 2024-01-01 to 2026-12-27. **75,026 with volume >= 100**, across 8,444 events and 235 series.
  - By category (volume >= 100): Economics 23,451; Financials 16,802; Culture/Entertainment 15,058; Crypto 10,611; Politics 5,771; Science/Tech 3,274; Companies 59.
  - By close year: 2024 4,592; 2025 8,926; 2026 61,508. 2024-2025 are thinner because several large series hit the page cap (KXINX, KXNASDAQ100, KXMIDTERMMOV, KXSHIBA, KXSHIBAD, KXINXU, KXNASDAQ100U) and the cap keeps the newest markets.
- Pre-close prices: hourly candlesticks from T-27h to close for a stratified sample of **397 liquid markets** (category x last-price region low/mid/high, spread across years, max 4 markets per event). 361 had candles; horizon snapshots: T-24h 220, T-6h 353, T-1h 358 markets. Snapshot = last hourly candle ending at or before the horizon, using yes_bid / yes_ask close and trade price.
- Quotes wider than 5c (for example a 1c bid / 99c ask empty book) are not treated as tradable tail prices. About 30% of horizon snapshots are wider than 5c; the median spread is 3c. Without this filter, empty books create fake "99c favorites" and fake "1c longshots", and taker PnL drops to -14c per contract at T-24h for that reason alone.
- The sample was stratified by last-price region, which oversamples markets whose last trade ended between 15c and 85c. Results are shown both unweighted and reweighted to the population share of each category x region.

## 2. Fees and costs

- Taker fee: ceil_to_cent(0.07 x multiplier x p x (1-p)) per contract (1-lot, conservative).
- Maker fee: 0 for fee_type = quadratic; ceil_to_cent(0.0175 x p x (1-p)) for quadratic_with_maker_fees. In the candle sample, 363 markets are quadratic and 34 are quadratic_with_maker_fees.
- Taker buys YES at the yes ask, or buys NO at 1 - yes bid. Maker rests a YES bid at the bid (favorite) or a YES ask at the ask (selling the longshot as NO).
- Maker fills: optimistic = filled every time (upper bound); touch = a later trade prints at or through the resting price; strict = a later trade prints at least 1c through it. Future trade ranges come from the hourly candles after the snapshot.
- T-bill hurdle: collateral x DGS3MO rate on the entry date (about 4.4-4.5% in late 2026) x days locked / 365. Days locked run from entry to settlement_ts. Medians: 1.06 days at T-24h, 0.34 days at T-6h, 0.13 days at T-1h.
- CIs: event-clustered bootstrap, 2,000 resamples by event_ticker.

## 3. last_price bias vs true pre-close prices

last_price calibration, all 75,026 liquid markets (event-clustered 95% CI on the YES rate):

| Bucket | n | Mean last price | YES rate | Gap |
|---|---|---|---|---|
| 1-5c | 37,611 | 0.014 | 0.002 [0.002, 0.003] | -0.012 |
| 5-10c | 3,837 | 0.065 | 0.022 [0.017, 0.027] | -0.043 |
| 10-15c | 1,721 | 0.116 | 0.031 [0.023, 0.040] | -0.084 |
| 15-25c | 1,614 | 0.188 | 0.084 | -0.104 |
| 35-50c | 824 | 0.415 | 0.278 | -0.137 |
| 50-65c | 733 | 0.566 | 0.492 | -0.073 |
| 75-85c | 957 | 0.798 | 0.772 | -0.026 |
| 85-90c | 814 | 0.874 | 0.871 | -0.003 |
| 90-95c | 1,484 | 0.923 | 0.941 [0.927, 0.953] | +0.018 |
| 95-99c | 22,632 | 0.986 | 0.990 [0.987, 0.992] | +0.004 |

63% of liquid markets have a last price <= 1c or >= 99c. last_price sits at the end of trading, after the outcome is largely known, so it is pushed toward 0 and 1. On the same sampled markets:

| Horizon | Price used | Favorites 85-99c: mean price -> YES rate | Longshots 1-15c: mean price -> YES rate |
|---|---|---|---|
| T-24h | last_price | 0.974 -> 0.985 (n=68) | 0.022 -> 0.000 (n=56) |
| T-24h | T-24h quote | 0.954 -> 0.938 [0.877, 0.985] (n=65) | 0.042 -> 0.033 [0.000, 0.086] (n=60) |
| T-6h | last_price | 0.972 -> 0.965 (n=114) | 0.028 -> 0.010 (n=102) |
| T-6h | T-6h quote | 0.963 -> 0.970 [0.932, 1.000] (n=100) | 0.032 -> 0.046 [0.010, 0.087] (n=108) |
| T-1h | last_price | 0.970 -> 0.974 (n=115) | 0.026 -> 0.009 (n=106) |
| T-1h | T-1h quote | 0.964 -> 0.981 [0.951, 1.000] (n=105) | 0.029 -> 0.018 [0.000, 0.045] (n=114) |

Treating last_price as if it were an entry price, on the full universe and net of taker fees: selling 1-15c longshots returns **+0.78c [+0.69, +0.85]** per contract (n=43,426), and buying 85-99c favorites returns **-0.53c [-0.79, -0.31]** (n=24,930). The longshot-selling gain is not available: nobody can trade at the final print before settlement. At real horizon quotes, longshots are not consistently overpriced. At T-6h they won 4.6% against a 3.2% price, and at T-24h 3.3% against 4.2%. Favorites at T-24h won 93.8% against a 95.4% price.

## 4. Tail strategy economics at real pre-close prices (spread <= 5c)

PnL is cents per contract, net of fees. Excess ROI is return on locked collateral minus the T-bill return over the lockup.

| Horizon | Execution | n (events) | Win rate | PnL c [95% CI] | Excess ROI | Pre-2026 | 2026 |
|---|---|---|---|---|---|---|---|
| T-24h | taker | 54 (47) | 92.6% | -2.79 [-10.34, +3.24] | -3.3% | +4.14 [+2.70, +5.89] | -10.26 [-25.96, +1.58] |
| T-24h | maker optimistic | 49 (43) | 98.0% | +4.62 [+0.20, +7.48] | +5.0% | +6.58 | +2.40 [-6.99, +7.81] |
| T-24h | maker touch fill | 41 (35), fill 84% | 97.6% | +4.20 [-1.50, +7.62] | +4.5% | +6.70 | +1.01 [-10.42, +7.50] |
| T-24h | maker strict fill | 35 (30), fill 71% | 97.1% | +4.47 [-1.71, +8.35] | +4.8% | +7.89 | +0.85 [-12.27, +7.85] |
| T-6h | taker | 61 (57) | 88.5% | -7.14 [-15.93, -0.03] | -7.6% | -11.83 [-24.61, -0.61] | -0.39 |
| T-6h | maker touch fill | 42 (39), fill 72% | 85.7% | -7.04 [-18.65, +2.57] | -7.9% | -14.55 | +1.23 |
| T-1h | taker | 54 (46) | 94.4% | -1.57 [-8.48, +3.84] | -1.5% | -1.53 | -1.64 |
| T-1h | maker optimistic | 49 (41) | 95.9% | +1.94 [-4.46, +6.43] | +2.2% | +3.11 | +0.50 |
| T-1h | maker touch fill | 29 (23), fill 59% | 93.1% | -0.45 [-14.28, +6.93] | -0.3% | +1.00 | -2.23 |
| T-1h | maker strict fill | 23 (19), fill 47% | 91.3% | -2.13 [-15.65, +7.13] | -2.1% | -0.23 | -4.60 |

Sides, taker:
- T-24h: YES favorite -2.06c [-10.52, +4.10] (n=33); NO against longshot -3.94c [-17.21, +5.78] (n=21).
- T-6h: YES favorite -2.75c; NO against longshot -10.87c.
- T-1h: YES favorite -1.90c; NO against longshot -1.20c.

Robustness:
- Reweighted to the population: T-24h taker -1.53c [-8.37, +2.92]; T-6h taker -5.79c; T-1h taker -3.00c. T-24h maker touch +4.79c [+3.35, +6.81] reweighted, but see the caveats below.
- Spread filter: taker at <= 3c / <= 10c spread gives T-24h -3.47 / -3.09c, T-6h -1.42 / -7.46c, T-1h -1.56 / -1.69c. All negative.
- Volume tiers, taker: T-24h volume >= 10,000 gives -2.65c [-11.27, +4.21] (n=41). T-6h volume >= 10,000 gives +1.51c [-4.51, +4.86] (n=39), and T-1h volume >= 10,000 gives +0.76c [-6.73, +4.42] (n=34). The high-volume subsets are flat, not positive.
- Category, taker: no category is positive with a CI above zero at all three horizons. At T-6h, Crypto is +6.36c [+3.64, +9.55] (n=11) and Companies +5.10c [+2.50, +7.00] (n=10), but the same categories are -6.50c and -1.92c at T-24h, and Crypto is +4.50c at T-1h (n=10). These are small, inconsistent slices. T-6h Financials is -56.25c (n=8), driven by index bracket losses.
- Maker adverse selection: unfilled resting quotes won 100% in every horizon and side. Filled quotes won less: at T-6h, 80.0% filled vs 100% unfilled on the NO side and 90.9% vs 100% on the YES favorite side; at T-1h, 92.9% vs 100% and 93.3% vs 100%. Fills arrive preferentially when the price is moving against the resting order.

Worst correlated events (1 contract per market):
- T-24h taker: KXAAPLPRICEFOLD-27 lost 2 sampled strikes, -0.90 per contract-lot total. The other losses were single markets: KXTSAW-26NOV08 -0.88, KXNETFLIXRANKSHOWRUNNERUP-26JUN22 -0.88, KXBTCD-26JUN2017 -0.87.
- T-6h taker: KXNASDAQ100-25NOV13H1600 -0.98, KXAAAGASDCA-26SEP02 -0.98, TESLA-24-Q1 -0.96.
- Payoff shape: a win earns about 3-6c and a loss costs about 86-99c, so one loss wipes out roughly 20 wins. With a 4-market-per-event sample cap, the correlated multi-strike wipeout is understated relative to holding a full ladder.

## 5. Why NO-GO

1. Taker entries at T-24h, T-6h and T-1h lose money after the spread and the exact fee at every horizon. Reweighting, spread sensitivity and volume tiers do not change that.
2. The apparent last_price longshot edge (+0.78c) comes from end-of-trading prices that cannot be traded before settlement.
3. The T-24h passive maker result (+4 to +5c) assumes fills at the touch, has an unweighted CI that includes zero under touch and strict fills, falls to about +1c in 2026 with a CI from -10c to +8c, and shows adverse selection (unfilled quotes won 100%). It is not a verified edge.
4. The T-bill hurdle is small over 0.1-2 day lockups, but it does not matter here because gross returns are already negative or indistinguishable from zero.
5. Capital and cost: $0 live capital, $0 BigQuery, $0 paid APIs. 2,627 Kalshi public REST calls: 2,624 HTTP 200, 2 HTTP 400 (mve_filter unsupported on /historical/markets, removed), 1 HTTP 404 (probe of a nonexistent endpoint), **0 HTTP 429**. All calls were paced at >= 1.25 s across processes. data/spl118/ is 3.2 MB.

## 6. Unanswered questions and limits

- The candle sample is small (about 50-60 tail trades per horizon), so a true edge of 1-2c cannot be ruled out, but nothing here supports one.
- Queue position for maker orders is unknown. Touch fills from hourly trade ranges are an approximation.
- 2024-2025 coverage is thinner because of page caps on large series. 15-minute crypto and FX series were excluded because T-1h precedes their listing.
- Trade prints (/markets/trades) were not pulled separately; candle trade ranges were used for fills.
- Not tested: longer horizons (T-3d, T-7d) on long-dated politics and economics markets, and full-ladder event exposure.

## 7. Next

Given the negative taker results at every horizon and the unstable maker pocket, this lead should be closed as NO-GO. If it is revisited, the only worthwhile check is a larger T-24h maker sample with trade-print fill simulation, still at $0.
