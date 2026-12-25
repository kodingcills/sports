# KXBTCD hourly BTC fair-value falsification

Run: Dec 25, 2026, ~1:00–1:20 PM ET. Offline, $0. Script: `research/kxbtcd_falsification.py`. Raw pulls are cached in `data/kxbtcd_falsification/` (gitignored).

## Verdict: NO-GO

A strictly causal spot + realized-vol fair value does **not** beat the Kalshi KXBTCD mid on contested (10–90¢) contracts. Every raw model A/B lands within ±0.005 log loss of the mid, and every event-cluster 95% CI straddles zero. Against the quote from the candle that ends exactly at the decision minute, every model is worse on point estimate (+0.0035 to +0.0076).

The walk-forward blends (Model C) do post lower log loss than the raw mid (−0.014 to −0.024), but a **market-only** recalibration with no BTC input gets −0.0137 of that, and the blend's increment over the market-only recalibration is not significant by event cluster. The positive simulated taker PnL is the same thing: contested YES settled 59.7% of the time against a mean mid of 50.3%, and **always buying YES at the ask** on those same contracts earned **+7.60¢/ct** [+0.10, +14.82], as much as or more than the model rules. The model's NO trades lost money.

## 1. Data and call budget

| Item | Value |
|---|---|
| Kalshi REST calls | **75 / 75 cap**, all HTTP 200, no retries, no 429s |
| Settled KXBTCD events listed | 200 events in one `/events?with_nested_markets=true` call; **192 hourly** (Dec 16 23:00 ET – Dec 25 13:00 ET), plus 7 daily and 1 weekly, which were excluded |
| Hourly events with 1-min candles | **71** (70 sampled evenly across ET days + the 1 window probe), 7–9 per day |
| Decision snapshots | T−30m and T−15m; 22,714 quoted strike-snapshots |
| Contested (mid 10–90¢) | **511** (304 at T−30m, 207 at T−15m) |
| Contested spread | 1¢ on 99.4% of rows (mean 1.006¢) |
| Coinbase BTC-USD 1-min candles | 16,797 rows, Dec 14 00:00 UTC – Dec 25 19:00 UTC, 57 public calls, $0 |

Why the sample is short of the ≥100 events / ≥1,000 contested targets: the event-candlestick endpoint returns at most 5,000 candle-periods per response and truncates the end. An hourly event has 188 strikes, so one call covers about 26 minutes. I used one call per event over T−37m to T−11m, which covers both horizons. The 75-call cap, minus 5 listing/probe calls, left 70 events. Reaching 100 events would have needed about 29 more calls. Contested strikes are only about 3.6 per event-horizon because strikes are $100 apart and hourly BTC moves are small.

Settlement rule (market metadata): YES if the simple average of the 60 seconds of CF Benchmarks BRTI before the top of the hour is above the strike.

## 2. Causality

- Kalshi quote at decision time t = bid/ask close of the last 1-min candle with `end_period_ts < t` (strictly before t). On every contested row that candle ends exactly 60 s before t.
- Spot S_t = close of the last Coinbase 1-min candle completed by t.
- Vol and empirical return distributions use only Coinbase candles completed by t.
- Walk-forward fits use only earlier ET days, and only contested training rows. The first two ET days are training only, so OOS starts Dec 18 (443 contested rows, 63 events, 8 days).

## 3. Settlement parity (BRTI vs Coinbase)

Across all 192 settled hourly events (36,096 contracts):

- `expiration_value` (BRTI 60 s average) vs the recorded result: **0 mismatches**.
- Coinbase proxy for the settlement minute, (open + close) / 2 of the candle before expiry, minus BRTI: mean −$0.51, median −$0.34, std $9.91, MAE $7.03, p5 −$15.31, p95 +$12.50.
- Outcome disagreements using that proxy: **8 / 35,720** contracts (OHLC4: 6; Coinbase close: 25).
- BRTI basis is negligible next to the $100 strike spacing.

## 4. Models

- **A**: zero-drift lognormal Φ(ln(S/K) / (σ√τ)), τ = horizon − 0.5 min (settlement is the average over the last minute). σ from 1 h, 4 h, 24 h close-to-close realized vol, EWMA (60-min half-life), and 4 h Parkinson.
- **B**: empirical distribution of trailing h-minute Coinbase log returns (3-day and 7-day lookbacks), P(return > ln(K/S)). No Gaussian assumption.
- **C**: walk-forward logistic regression on logit(mid) plus logit(A_4h) and/or logit(B_7d), fit per horizon. Controls: **MKT_recal** (logit(mid) only) and recalibrated A/B alone.

## 5. Contested log loss vs Kalshi mid (ΔLL = model − mid; negative = model better)

Contested, all sampled days (n = 511, 71 events, market LL 0.57261, Brier 0.19366):

| Model | LL | ΔLL | Event-cluster 95% CI | Day-cluster 95% CI | ΔBrier |
|---|---|---|---|---|---|
| A 1h | 0.57666 | +0.00405 | [−0.02062, +0.03088] | [−0.02073, +0.02762] | −0.00104 |
| A 4h | 0.57453 | +0.00192 | [−0.02521, +0.03020] | [−0.02178, +0.02602] | −0.00113 |
| A 24h | 0.57352 | +0.00091 | [−0.02682, +0.02796] | [−0.02512, +0.02966] | −0.00045 |
| A EWMA | 0.57354 | +0.00093 | [−0.02550, +0.02793] | [−0.02344, +0.02502] | −0.00149 |
| A Parkinson 4h | 0.57265 | +0.00004 | [−0.02833, +0.02883] | [−0.02309, +0.02280] | −0.00202 |
| B empirical 3d | 0.57032 | −0.00229 | [−0.02997, +0.02538] | [−0.02310, +0.01857] | −0.00186 |
| B empirical 7d | 0.57307 | +0.00046 | [−0.02692, +0.02791] | [−0.01621, +0.02027] | −0.00036 |

Walk-forward OOS days, contested (n = 443, 63 events, market LL 0.57362):

| Model | ΔLL | Event-cluster 95% CI | ΔBrier |
|---|---|---|---|
| A 4h | −0.00233 | [−0.03010, +0.02500] | −0.00168 |
| A EWMA | −0.00488 | [−0.03039, +0.01953] | −0.00214 |
| A Parkinson 4h | −0.00424 | [−0.03242, +0.02456] | −0.00256 |
| B empirical 3d | −0.00294 | [−0.03126, +0.02595] | −0.00175 |
| B empirical 7d | −0.00001 | [−0.02824, +0.02825] | −0.00004 |
| MKT_recal (no BTC input) | −0.01370 | [−0.04773, +0.01781] | −0.00520 |
| C mid + A 4h | −0.01930 | [−0.05280, +0.01464] | −0.00760 |
| C mid + B 7d | −0.02378 | [−0.06012, +0.01650] | −0.00875 |
| C mid + A 4h + B 7d | −0.01953 | [−0.05697, +0.01748] | −0.00764 |

By horizon, OOS contested: at T−30m (n = 268) B 3d −0.00898 [−0.04412, +0.02808], C mid+B 7d −0.02876 [−0.06650, +0.00757], MKT_recal −0.00893. At T−15m (n = 175) A 1h −0.00893, A 24h +0.00805, B 7d +0.00645, MKT_recal −0.02101, and every blend is worse than MKT_recal on point estimate.

**Incremental skill of the blends over the market-only recalibration** (event-cluster CI):

| Scope | C mid+A 4h | C mid+B 7d | C mid+A 4h+B 7d |
|---|---|---|---|
| All OOS contested (443) | −0.00560 [−0.01669, +0.00802] | −0.01008 [−0.02270, +0.00330] | −0.00583 [−0.02072, +0.01093] |
| T−30m (268) | −0.01173 [−0.03306, +0.01163] | −0.01983 [−0.04118, +0.00150] | −0.01428 [−0.03914, +0.01270] |
| T−15m (175) | +0.00380 [−0.00252, +0.01257] | +0.00486 [−0.00696, +0.01839] | +0.00711 [−0.00528, +0.02056] |

Spot + vol adds nothing distinguishable from zero beyond recalibrating the market's own mid. At T−15m it makes the recalibration worse.

**Fresh-quote sensitivity.** Using the candle that ends exactly at t, the market mid scores LL 0.57737 vs 0.58624 for the strictly-before quote on the same 497 contested rows (mean absolute mid difference 4.6¢). Against that fresh mid, ΔLL is A 1h +0.00353, A 4h +0.00717, A 24h +0.00760, A EWMA +0.00478, A Parkinson +0.00500, B 3d +0.00538, B 7d +0.00717. All CIs straddle zero, and every point estimate is worse than the market.

All quoted strikes (including 1¢/99¢ tails, n = 19,831 OOS): B models beat the mid (B 7d −0.00382 [−0.00506, −0.00255]), but that is tail pricing of near-certain strikes, where the 1¢ tick and fees leave nothing to trade. It does not carry into the contested band.

## 6. Simulated PnL, contested rows, 1 contract per signal

Taker: signal when |p_model − mid| ≥ threshold; buy YES at the yes ask or NO at 1 − yes bid; fee 0.07·p·(1−p). "slip" adds 0.5¢ or 1.0¢ beyond the touch. ¢/ct, event-cluster 95% CI.

| Model | ≥2¢, touch | ≥3¢, touch | ≥5¢, touch | ≥5¢, +1.0¢ slip | Trades (≥5¢) | Total $ (≥5¢, touch) |
|---|---|---|---|---|---|---|
| A 1h | +2.43 [−2.59, +7.39] | +2.22 [−3.09, +7.31] | +3.30 [−2.55, +8.94] | +2.29 | 309 | +$10.20 |
| A 4h | +2.19 [−2.74, +7.25] | +2.62 [−2.42, +7.73] | +4.91 [−0.80, +10.79] | +3.89 | 329 | +$16.14 |
| A 24h | +2.82 [−2.51, +8.22] | +3.03 [−2.49, +8.70] | +5.15 [−0.45, +10.82] | +4.13 | 341 | +$17.57 |
| A Parkinson 4h | +3.19 [−1.54, +8.22] | +3.39 [−1.95, +8.61] | +6.43 [+0.75, +12.34] | +5.42 [−0.66, +11.21] | 310 | +$19.92 |
| B empirical 3d | +2.50 [−2.96, +7.77] | +3.33 [−2.47, +8.99] | +4.64 [−2.41, +11.57] | +3.64 | 301 | +$13.98 |
| B empirical 7d | +1.38 [−4.85, +7.21] | +1.31 [−4.95, +7.46] | +3.21 [−4.09, +9.97] | +2.21 | 308 | +$9.89 |
| C mid+A 4h+B 7d (OOS) | +8.34 [+1.46, +15.02] | +8.46 [+1.46, +15.18] | +7.27 [−0.50, +14.53] | +6.26 | 332 | +$24.12 |
| MKT_recal, no BTC (OOS) | +7.11 [−0.55, +14.81] | +7.61 [−0.04, +15.09] | +7.02 [−1.42, +14.95] | +6.00 | 329 | +$23.10 |
| **Always buy YES at ask** | **+7.60 [+0.10, +14.82]** | same | same | — | 511 | — |
| Always buy NO at 1 − bid | −11.15 [−18.56, −3.36] | same | same | — | 511 | — |

Mean taker fee on these trades is about 1.22–1.33¢/ct.

Why the positive PnL is not model edge:

- Contested YES settled **59.7%** vs mean mid **50.3%** (OOS: 60.5% vs 50.5%). Every mid bin from 0.1 to 0.9 settled YES more often than its mid.
- Side split at ≥2¢: A 4h YES trades +12.92¢ (n = 203), NO trades −6.81¢ (n = 242). B 3d YES +13.70¢, NO −7.21¢. C YES +10.58¢ (n = 334), NO −2.68¢ (n = 68). The profit sits entirely on the YES side.
- Sampled hours drifted up into settlement: mean BRTI − spot(T−30m) = **+$59.68**, 62.0% up, t = 2.35. Across all 192 hourly events it is +$23.84 (t = 1.81); across the 121 unsampled hours it is **+$2.81** (50.4% up, t = 0.20). The YES tilt is concentrated in the sampled subset and is a directional draw, not information.
- At the fresh touch, raw-model taker PnL drops: A 4h ≥2¢ +0.93¢ [−4.29, +6.05], ≥5¢ +1.85¢ [−3.90, +7.71]; B 7d ≥2¢ +0.66¢ [−4.70, +6.19].

Maker upper bound (0¢ maker fee, passive order at the touch assumed filled every time, so adverse selection is ignored):

| Model | ≥2¢ | ≥3¢ | ≥5¢ | 5-min markout (≥3¢) |
|---|---|---|---|---|
| A 4h | +4.43 [−0.61, +9.47] | +4.32 [−0.69, +9.27] | +7.26 [+1.32, +13.08] | +3.86¢ |
| A Parkinson 4h | +4.61 [−0.27, +9.53] | +5.22 [−0.01, +10.37] | +7.74 [+1.88, +13.44] | +4.37¢ |
| B 7d | +4.69 [−1.03, +10.08] | +3.55 [−2.66, +9.76] | +5.01 [−2.38, +11.60] | +4.90¢ |
| C mid+A 4h+B 7d | +10.36 [+3.78, +17.07] | +10.88 [+4.23, +17.33] | +9.75 [+2.33, +17.29] | +3.20¢ |
| MKT_recal, no BTC | +9.22 [+1.93, +16.78] | +9.54 [+2.23, +17.04] | +9.74 [+2.02, +17.97] | +1.83¢ |

These are upper bounds under a fill assumption that does not hold in practice, and they carry the same YES tilt (MKT_recal, with no BTC input, matches C). They are not evidence of maker edge.

Stale-quote check: correlation between (model − mid) and the mid move over the next 5 minutes is +0.23 to +0.31 (slope 0.40 to 0.58), with a mean absolute 5-min mid move of 12.6¢. The market does drift toward the model a bit, but not enough to beat the fresh mid on log loss or to survive costs once the YES tilt is accounted for.

## 7. Capital, cost, safety

- $0 live capital, $0 BigQuery, 75 public Kalshi REST calls, 57 public Coinbase calls.
- Data footprint: 3.6 MB under `data/kxbtcd_falsification/`.
- `src/` and all daemons untouched. No post-Dec-18 KXHIGH holdout data read.
- After the pulls: l2daemon (PID 5445) `rate_limited = 0`, compa_daemon (PID 62756) `rate_limited = 0`, ws_recorder (PID 52645) `seq_gaps = 0`, `free_disk_gib = 13.83`.
- Pacing note: the request log records completion times, and 15 consecutive completion gaps were 1.03–1.59 s. Start-to-start spacing was set to ≥ 1.7 s; completion gaps shrink when a later response returns faster than the previous one. No 429s were returned, and daemon `rate_limited` stayed 0.

## 8. What remains open

- Sample size: 511 contested contracts over 71 hourly events, below the ≥1,000 / ≥100 target because of the call cap. The CIs are about ±0.027 log loss wide, so a small true edge (under ~0.02 LL) cannot be excluded. Nothing in the point estimates suggests one on contested contracts.
- The sampled hours had an unusual upward drift into settlement. A full 192-event pull (about 125 more paced calls, on another day or with a shared budget) would show whether the YES tilt disappears, as the unsampled-hour drift (+$2.81) suggests.
- Not tested: horizons other than T−30m / T−15m, KXBTCD daily/weekly events, KXBTC15M, options-implied vol, and order-book depth / queue position for maker fills.
