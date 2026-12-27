# Crypto Perpetual Funding-Rate Carry & Extreme-Funding Mean-Reversion (2023–2026)

**Verdict: NO-GO** for both strategies as a way to beat cash. Delta-neutral carry only beat a 4.5% T-bill in 2023–2024; in 2025 and 2026 it matched T-bills to within 0.03%/yr because it was almost never in the market. Always-on carry lost to T-bills by 1.7%/yr. Fading extreme funding lost money after costs in nearly every configuration, and the one 2023-selected variant was negative out of sample.

- Script: `research/crypto_funding_falsification.py` (rerun: `.venv/bin/python research/crypto_funding_falsification.py`; add `--download` to refetch)
- Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Public Binance archive files only.
- Scope: offline falsification only. No orders, no accounts.

## Data

| Source | Reachable from the Mac | Used |
|---|---|---|
| Binance public archive `data.binance.vision` | yes (HTTP 200) | **yes**: settled funding, 1h spot, 1h perp, 1h premium index |
| Binance `fapi.binance.com` REST | no (HTTP 451, restricted location) | no |
| Bybit v5 REST | no (HTTP 403, country block) | no |
| OKX funding-rate history | yes, but only ~200 most recent settlements (~Oct 22 – Dec 27, 2026) | cross-check only |
| Hyperliquid `info` | yes, hourly funding, paginated 500 rows | no (US persons barred by its terms anyway) |
| Kraken Futures funding | yes, but history starts 2025-12-17 | no (too short) |

- **Universe (20 coins):** BTC, ETH, SOL, XRP, DOGE, BNB, AVAX, LINK, ADA, SUI, ARB, OP, LTC, UNI, AAVE, DOT, NEAR, APT, ATOM, FIL (USDT pairs). SUI starts 2023-05-03 and ARB 2023-03-23; the rest cover the full window.
- **Window:** 2023-01-01 through 2026-12-26 (3.99 years). ~4,370 funding settlements per coin (8h interval).
- **December 2026 funding:** the archive publishes monthly funding files only through 2026-11. December settlements (79 per coin, Dec 1–26) were reconstructed from the premium-index klines with Binance's formula, `F = P + clamp(I − P, −0.05%, +0.05%)`, with I = 0.01% (0 for BNB). Validation against actual 2023–Nov 2026 funding: correlation 0.76–0.95, MAE 0.22–0.65 bps per settlement. Dropping December entirely barely changes anything (selected carry 5.61% vs 5.60% annualized).
- **Funding level by year (mean annualized, rate × 3 × 365):** BTC 7.9% (2023), 11.9% (2024), 5.1% (2025), 3.4% (2026). ETH 8.3%, 13.0%, 4.9%, 2.2%. Most alts follow the same pattern; APT and ATOM were negative in 2025–26. Funding compressed to roughly the T-bill rate or below after 2024.

## Method notes (and two traps that were fixed)

1. **Capital accounting.** Cash-and-carry ties up the spot purchase plus perp margin. Returns are on capital employed: 1x unlevered = spot + 100% perp margin (2.0× one-leg notional); "2x" = spot + 50% margin (1.5×); "3x" = spot + 33% margin (1.33×). A first pass summed dollar PnL on initial capital with fixed coin quantity. Because BTC went from ~16.5k to ~93k, the position notional (and the funding paid on it) grew while the denominator did not, which inflated BTC always-on carry to 11.7%/yr. The final version is time-weighted on current capital employed, which is what keeping constant leverage requires.
2. **Percentile ties.** Binance funding has a point mass at the +0.01%/8h baseline (30,241 of 86,498 settlements). The rolling 95th percentile often equals exactly 0.01%, so `>=` flagged ordinary baseline prints as "extreme" (19,488 tie hits). Strategy 2 uses strict exceedance of the trailing percentile.
3. **Causality.** Signals use only funding settled at or before time t. Execution is at the open of the 1h bar starting t+1h. Strategy 2 thresholds come from the prior 90 days only. Strategy 1 parameters were picked on 2023 only and then scored on 2024–2026.
4. **Idle cash.** When a carry sleeve is flat it earns the T-bill rate (4.5% base case; 0%, 4%, 5% as sensitivity). This is generous to the strategy: it assumes idle exchange/stablecoin cash earns T-bill yield.
5. **Basis.** Spot and perp opens are marked hourly, so spot–perp basis PnL is included, not assumed to be zero.
6. **Bootstrap.** 2,000 resamples. Daily portfolio returns resampled by day (iid and 7-day blocks) for Strategy 1; Strategy 2 trades resampled by entry day.

## Strategy 1: delta-neutral cash-and-carry (long spot / short perp)

Rule: enter when trailing funding (annualized) ≥ entry hurdle; exit when it falls to ≤ exit threshold. Grid: lookback 24h/72h, entry 5/10/15/20/30% APR, exit 0/2/5% or no hysteresis. **Selected on 2023 (mixed 10 bps, 1x): 72h lookback, enter ≥ 15%, exit ≤ 5%.**

Fee tiers are round-trip costs on one-leg notional covering both legs, entry and exit. The brief's tiers (4 / 10 / 18 bps) are optimistic for retail spot: Binance VIP0 spot is 0.10% per side and USD-M perp is 0.02% maker / 0.05% taker, so realistic retail round trips are ~24 bps (all maker) and ~30 bps (all taker).

### Selected hysteresis carry, full period 2023-01 to 2026-12-26, idle cash at 4.5%

| Fee tier | Leverage | Ann. return | Sharpe | Max DD | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|
| maker-maker 4 bps | 1x | 5.67% | 23.4 | −0.02% | 5.7% | 7.8% | 4.6% | 4.6% |
| mixed 10 bps | 1x | 5.60% | 23.1 | −0.02% | 5.6% | 7.7% | 4.6% | 4.6% |
| mixed 10 bps | 2x margin | 6.20% | 18.3 | −0.02% | 6.2% | 9.5% | 4.6% | 4.6% |
| mixed 10 bps | 3x margin | 6.50% | 16.8 | −0.03% | 6.5% | 10.4% | 4.6% | 4.6% |
| taker-taker 18 bps | 1x | 5.50% | 22.5 | −0.04% | 5.4% | 7.5% | 4.5% | 4.6% |
| Binance VIP0 maker 24 bps | 1x | 5.43% | 22.0 | −0.06% | 5.3% | 7.3% | 4.5% | 4.6% |
| Binance VIP0 taker 30 bps | 1x | 5.36% | 21.3 | −0.08% | 5.2% | 7.2% | 4.5% | 4.6% |
| Binance VIP0 taker 30 bps | 3x margin | 6.14% | 15.4 | −0.13% | 6.0% | 9.6% | 4.5% | 4.6% |

- Time in market: **17%**. 90 round trips across 20 coins, median hold 36.5 days. Fee drag 0.11%/yr (mixed) to 0.34%/yr (VIP0 taker) on portfolio capital.
- Excess over 4.5% T-bill, mixed 10 bps, 1x: **+0.95%/yr, 7-day-block bootstrap 95% CI [+0.51%, +1.47%]**. By year: **2023 +0.91% [+0.22, +1.46], 2024 +2.91% [+1.41, +4.62], 2025 −0.03% [−0.09, +0.01], 2026 −0.02% [−0.02, 0.00]**.
- Out of sample 2024–2026 (parameters fixed on 2023): 5.61%/yr, Sharpe 21.9. Same story: the excess is all 2024.
- If idle cash earns 0% (typical for idle stablecoins on an exchange), the selected strategy returns **1.73%/yr** (2023 1.85%, 2024 5.01%, 2025 0.10%, 2026 −0.00%).
- Basis: mean entry basis −2.5 bps, mean exit basis −6.8 bps; basis contributed about +0.08%/yr. Small, but not zero.
- Sharpe above 20 is not a sign of a great trade. Most days the portfolio sits in T-bills or collects smooth funding, so daily volatility is tiny. It says nothing about exchange, custody, depeg, or liquidation risk, none of which shows up in hourly candles.

### Always-on carry (hold the hedge the whole time), mixed 10 bps

| Leverage | Ann. return | Sharpe | Max DD | 2023 | 2024 | 2025 | 2026 | Excess vs 4.5% |
|---|---|---|---|---|---|---|---|---|
| 1x | 2.81% | 7.5 | −0.91% | 3.3% | 6.5% | 1.1% | 0.4% | −1.73% [−2.09, −1.36] |
| 2x margin | 3.76% | 7.5 | −1.20% | 4.4% | 8.8% | 1.5% | 0.5% | negative overall |
| 3x margin | 4.25% | 7.6 | −1.33% | 4.9% | 10.0% | 1.7% | 0.6% | negative overall |

Always-on 1x excess by year: 2023 −1.24%, 2024 +1.84%, 2025 −3.40%, 2026 −4.15%. Even 3x margin only beat T-bills in 2024.

Per coin, always-on 1x, full period: LINK 4.30%, UNI 4.28%, LTC 4.16%, DOGE 4.01%, ARB 3.97%, FIL 3.88%, NEAR 3.60%, BTC 3.59%, AAVE 3.59%, ETH 3.57%, OP 3.51%, XRP 3.42%, ADA 3.34%, SUI 2.87%, AVAX 2.37%, SOL 2.00%, DOT 1.22%, APT 0.19%, ATOM −1.07%, BNB −1.44%. **No coin beat 4.5% on an unlevered always-on basis.**

### Grid sensitivity, OOS 2024–2026, mixed 10 bps, 1x

The best OOS grid cells reach ~5.6%/yr and the 2023-selected cell gets 5.61%, so selection did not matter. Every cell with a low entry hurdle (5%) churns (1,000–3,800 trades) and falls to 2% or below; the 24h/5%/5% cell loses money (−0.78%). Hysteresis helps, but it helps by keeping the book in T-bills.

### Leverage and liquidation

Of the 90 selected-carry trades, **43% saw the perp rally more than 33% during the hold and 36% saw more than 50%** (NEAR +496%, AVAX +428%, XRP +372%, SOL +361%). With isolated perp margin, a 3x short is liquidated by roughly a +33% move and a 2x short by roughly +50%, unless margin is topped up from the spot leg. Spot and perp wallets are separate on most venues unless portfolio margin is enabled, and the spot gain is not automatically available as perp margin. The 2x/3x rows above assume margin is continuously maintained and ignore liquidation and top-up costs, so they are upper bounds.

### Strategy 1 verdict: NO-GO

Unlevered carry does not beat T-bills on an always-on basis. The selective version beat T-bills by about 1%/yr over the full sample, but only because of 2023–2024. In 2025 and 2026 it was statistically indistinguishable from holding T-bills, with the added exchange, custody, and liquidation risks of running a hedged perp position. A ~1% historical excess concentrated in one regime does not pay for those risks.

## Strategy 2: directional extreme-funding contrarian

Rule: at each settlement, if funding strictly exceeds its trailing-90-day 95th/98th/99th percentile (or z ≥ 2.0/2.5/3.0), short the perp; if it strictly breaches the lower tail, go long. Execute 1h later, hold 8h, 24h, 72h, or 7d, one position per coin at a time. Net of 14 bps round trip (10–14 bps taker fees plus slippage; 10 and 16 bps shown as sensitivity), plus funding paid or received during the hold.

Net EV per trade in bps, 14 bps RT:

| Signal | Hold | N | Gross | Net | 95% CI (day-clustered) | Short fade (high funding) | Long fade (low funding) | 2023 | 2024 | 2025 | 2026 | Portfolio ann. | Portfolio Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pct 95 | 8h | 6,168 | +1.4 | −12.6 | [−25.5, +1.8] | −28.7 | −4.8 | +8.4 | −21.2 | −14.6 | −22.0 | −9.7% | −0.94 |
| pct 95 | 24h | 4,449 | +6.9 | −7.1 | [−35.4, +20.2] | −36.3 | +5.2 | +30.9 | −25.3 | −0.7 | −31.2 | −5.1% | −0.25 |
| pct 95 | 72h | 2,844 | −16.0 | −30.0 | [−82.4, +23.1] | −185.8 | +25.4 | −19.4 | −49.6 | −19.0 | −30.1 | −11.9% | −0.55 |
| pct 95 | 7d | 1,815 | −95.9 | −109.9 | [−201.2, −18.3] | −393.4 | −20.6 | −19.0 | −104.7 | −200.4 | −112.5 | −24.0% | −1.16 |
| pct 98 | 8h | 3,292 | +8.4 | −5.6 | [−23.7, +13.4] | −18.3 | +1.6 | +12.9 | −3.4 | +1.8 | −41.8 | −2.6% | −0.30 |
| pct 98 | 24h | 2,524 | +14.5 | +0.5 | [−34.7, +32.9] | −28.4 | +14.9 | +55.2 | −25.1 | +7.8 | −35.1 | −0.5% | 0.01 |
| pct 98 | 72h | 1,777 | −10.2 | −24.2 | [−85.3, +36.7] | −242.8 | +68.7 | −34.7 | −50.4 | +14.2 | −17.4 | −6.3% | −0.37 |
| pct 98 | 7d | 1,244 | −110.2 | −124.2 | [−236.1, −11.2] | −529.7 | +22.2 | −13.9 | −166.3 | −213.0 | −101.4 | −19.1% | −1.01 |
| pct 99 | 8h | 2,190 | +13.2 | −0.8 | [−23.6, +24.8] | −10.9 | +5.7 | +17.6 | +6.1 | +6.2 | −45.8 | −0.4% | −0.03 |
| pct 99 | 24h | 1,758 | +16.3 | +2.3 | [−40.2, +45.9] | −10.8 | +10.1 | +51.6 | −10.9 | +0.2 | −38.1 | +0.1% | 0.05 |
| pct 99 | 72h | 1,302 | −2.2 | −16.2 | [−90.0, +57.6] | −213.0 | +81.9 | −65.9 | −8.9 | −11.1 | +31.1 | −3.3% | −0.22 |
| pct 99 | 7d | 951 | −124.0 | −138.0 | [−278.3, +7.0] | −561.3 | +36.0 | −87.8 | −124.4 | −263.7 | −87.8 | −16.5% | −0.93 |
| z 2.0 | 24h | 3,016 | +9.6 | −4.4 | [−37.8, +28.5] | −35.3 | +8.8 | +35.5 | −34.6 | +17.0 | −33.7 | −2.5% | −0.13 |
| z 2.5 | 24h | 1,969 | +14.7 | +0.7 | [−38.7, +41.3] | −27.5 | +14.7 | +48.6 | −21.5 | +10.5 | −42.2 | −0.3% | 0.02 |
| z 3.0 | 8h | 1,623 | +19.6 | +5.6 | [−20.7, +33.2] | −11.6 | +16.9 | +23.1 | +12.3 | +29.0 | −56.5 | +1.0% | 0.20 |
| z 3.0 | 24h | 1,302 | +27.7 | +13.7 | [−34.8, +66.0] | −31.4 | +40.4 | +70.8 | −18.9 | +26.7 | −32.8 | +1.9% | 0.27 |
| z 3.0 | 72h | 973 | +31.8 | +17.8 | [−61.1, +109.9] | −169.6 | +110.9 [+6.1, +211.3] | +16.9 | −41.4 | +64.3 | +56.9 | +1.6% | 0.20 |
| z 3.0 | 7d | 727 | −116.4 | −130.4 | [−274.0, +15.1] | −546.7 | +45.6 | +23.8 | −275.0 | −160.4 | −137.5 | −12.1% | −0.85 |

(The remaining z 2.0/2.5 × 8h/72h/7d cells are in `data/spl99/results.json`; all have negative or CI-spanning-zero net EV.)

- **Walk-forward selection:** the best cell on 2023 net EV was z ≥ 3.0, 24h hold (+70.8 bps in 2023). **Out of sample 2024–2026: −10.9 bps/trade, CI [−70.6, +52.0], 910 trades; OOS portfolio −2.0%/yr, Sharpe −0.20.**
- Shorting high-funding spikes lost in almost every cell, and significantly so at 72h and 7d: high funding tends to come with continued upward momentum, not reversal. The long side after very negative funding (z ≤ −3, 72h) is the only slice with a positive CI, and it is one of 48 cells, not stable across years, and its portfolio contribution is small.
- Cost sensitivity does not rescue anything: at 10 bps RT the best full-sample cell (z 3.0, 72h) is +21.8 bps with a CI spanning zero.

### Strategy 2 verdict: NO-GO

## US access (Washington, D.C.)

- **Binance.com, Bybit, OKX international, Hyperliquid:** not available to US persons. Hyperliquid's terms (§1.6(a), updated June 15, 2026) restrict anyone residing or located in the US. The Binance and Bybit APIs are geo-blocked from this Mac. The data here describes venues Tiffany cannot legally trade.
- **US-regulated perps exist:** Coinbase Financial Markets has offered CFTC-regulated perpetual-style futures since July 21, 2025. Kraken Derivatives US offers 17 crypto perps to eligible US clients in all states except Maine and New York (fractional sizes since Nov 23, 2026), so D.C. is eligible. CME lists dated crypto futures, which allow a basis trade but have no funding payments.
- **So access is not a hard blocker, but it doesn't rescue the result.** US perp funding, fees, contract specs, and spot access differ from Binance, and none of that fixes the core problem: funding on the venue tested fell to about T-bill level in 2025–2026. Kraken's public funding history only starts 2025-12-17, so a US-venue replication would need about a year of data at most, from the low-funding regime.

## Bottom line

| Test | Result | Verdict |
|---|---|---|
| S1 always-on carry, 1x, net of fees + basis | 2.81%/yr vs 4.5% T-bill; 2025 1.1%, 2026 0.4% | NO-GO |
| S1 selective carry with hysteresis, 1x | 5.60%/yr; excess +0.95%/yr overall, but 2025 −0.03%, 2026 −0.02% | NO-GO |
| S1 2x/3x margin | higher return, still ≈ T-bill in 2025–26; 36–43% of holds saw rallies large enough to threaten isolated margin | NO-GO |
| S2 extreme-funding contrarian | net negative or CI spans zero in nearly all 24 cells; 2023 pick −10.9 bps OOS | NO-GO |

## Unanswered questions / possible follow-ups

- US-venue funding (Coinbase Financial Markets, Kraken Derivatives US) could differ from Binance, but public history is short and sits in the low-funding regime.
- Cross-exchange funding dispersion (long perp on the low-funding venue, short perp on the high-funding venue) was not tested. It needs multi-venue history and access to both venues, which is a problem for US persons.
- Reverse carry (short spot / long perp) when funding is deeply negative needs borrow costs for the spot short, which were not modeled. Negative-funding episodes are concentrated in a few alts.
- Sub-8h funding intervals and intraday funding changes are not visible in 8h settlement data, but they would not change the carry conclusion, which is driven by the level of funding.

## Reproduction

```
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_funding_falsification.py --download   # refetch into data/spl99/
OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_funding_falsification.py              # rerun from cache
```

