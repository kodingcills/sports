# KXRT (Rotten Tomatoes) 0¢-Maker Series Falsification

**Verdict: NO-GO**

**Date:** December 27, 2026  
**Capital / API Cost:** $0 live capital, $0 BigQuery, $0 paid APIs. Total Kalshi public REST calls: **121** (0 HTTP 429s, 0 errors).

---

## Executive Summary

`KXRT` is the deepest non-sports 0¢-maker series on Kalshi (102 settled movies, 1,652 settled markets, **150.51M lifetime contracts** from Jan 26 to Dec 21, 2026). We falsified all three potential edge channels — **taker miscalibration**, **passive 0¢ market-making**, and **public Rotten Tomatoes (RT) score-path lead-lag**:

1. **Calibration & Taker EV (NO-GO):** On the unbiased full-ladder live tier (257 markets across 14 movies, 69.37M contracts — 46.1% of lifetime volume), ladders are tightly calibrated (`Brier = 0.0232` at T-72h, `0.0045` at T-24h, `0.0022` at T-6h, `0.0002` at T-1h). Contested taker EV net of `0.07*p*(1-p)` has zero reliable edge (T-72h: YES `-5.38¢ [-16.35, +5.60]`, NO `+0.17¢ [-10.96, +11.18]`; T-24h: YES `-7.58¢ [-17.49, +1.71]`, NO `+3.99¢ [-5.71, +13.46]`). By T-6h, almost all strikes have collapsed to 0¢/1¢ or 99¢/100¢ (only 8 contested markets left across 14 movies).
2. **Passive 0¢-Maker EV (NO-GO):** Although maker fees are 0¢, adverse selection destroys the 1.32¢ half-spread on recent books. In a 6-hour resting quote simulation across T-72h to T-2h on the unbiased live tier, 2-sided pooled maker EV drops from `+1.32¢` naive to **`-0.04¢ [-0.47¢, +0.39¢]`** on touch fills (adverse selection `-1.36¢`) and **`-1.29¢ [-1.89¢, -0.54¢]`** on strict-cross fills (adverse selection `-2.61¢`, with negative post-fill markouts at `+1h = -1.29¢`, `+6h = -0.95¢`, `+24h = -0.98¢`). Even on earlier-2026 historical books with wider spreads (`2.34¢` half-spread across 88 movies), strict-cross 2-sided EV collapses to `+0.12¢ [-0.72¢, +0.94¢]` with negative `+1h` markout (`-0.78¢`).
3. **Public Tomatometer Lead-Lag (NO-GO):** Public RT pages are cleanly fetchable directly and dense release-week historical RT snapshots are recoverable from the Wayback Machine. Across **97 timestamped Wayback RT snapshots on 7 live-tier settled movies**, **Kalshi is more accurate than the live public RT score** (`MAE = 1.46 pts` vs `1.88 pts`, beating raw RT on 6 of 7 movies) because RT scores drift downward by `-0.72 pts` on average as later reviews arrive and Kalshi already prices `+1.01 pts` of expected drift. Across 43 RT score changes (`>= 1 pt`), Kalshi moves contemporaneously/ahead (`r = +0.612`) with **zero post-snapshot lag** (`r = +0.037` at +2h, `r = -0.123` at +6h). A live check on all 4 movies settling tomorrow (Dec 28, 2026 10:00 AM ET) confirms Kalshi tracks live RT within `0.43–1.00 pts` with zero stale quotes.

---

## 1. Universe & Settlement Rule Audit

- **Settled universe:** 102 movies (events), 1,652 markets, **150,509,669 contracts** total volume.
- **Date range (`close_time`):** `2026-01-26T15:00:00Z` to `2026-12-21T15:00:00Z` (every Monday after wide release at 10:00 AM ET).
- **Tier split (Kalshi `/historical/cutoff = 2026-11-17T00:00:00Z`):**
  - **Live tier (Nov 9 – Dec 21, 2026):** 14 movies, 257 markets (full ladders pulled via batch `/markets/candlesticks`), **69,368,962 contracts** (46.1% of lifetime volume).
  - **Historical tier (Jan 26 – Nov 2, 2026):** 88 movies, 1,395 markets, **81,140,708 contracts** (98 stratified near-strike markets pulled across all 88 movies via `/historical/markets/{tk}/candlesticks`).
- **Open universe (as of Dec 27, 2026 ~1:52 PM ET):** 17 movies, 236 active markets (4 movies settling Monday Dec 28, 2026 at 10:00 AM ET).
- **Settlement rule integrity:** Strictly above (`score > floor_strike`) at 10:00 AM ET on the Monday after wide release. Across all 1,637 settled markets with numeric `expiration_value`, `result == 'yes' iff int(expiration_value) > floor_strike` held **1,637 / 1,637 (100.0%, 0 mismatches)** (the remaining 15 legacy rows store string `'Above 32'`).

> **Selection-Bias Audit Note:** Pulling 1 near-strike market per historical movie via `min |floor_strike - expiration_value|` creates an exact-tie outcome-conditioning artifact under the strict `>` rule: 43 of 98 historical picks had `expiration_value == floor_strike` (which always resolves NO), depressing that subset's YES rate to 26.5% vs 54.1% across all 1,395 historical markets. Accordingly, **all directional calibration, taker EV, and one-sided maker statistics below use the 100% unselected full-ladder live tier (257 markets, 14 movies)**, while the 88-movie historical sample is used strictly for **outcome-invariant two-sided maker markout and adverse-selection checks** (where `y` cancels across bid + ask).

---

## 2. Calibration, Favorite-Longshot Bias & Taker EV (Unbiased Full-Ladder Live Tier)

All 95% confidence intervals are **event-clustered bootstraps** (2,000 draws resampling movies with replacement). Taker EV is net of Kalshi's quadratic fee `0.07 * p * (1 - p)` evaluated at actual ask prices (`yes_ask` for YES, `1 - yes_bid` for NO).

| Window | All N | Brier [95% CI] | Bias `y - p` [95% CI] | Contested N (`0.05..0.95`) | Med Spread | YES Taker EV [95% CI] | NO Taker EV [95% CI] |
|---|---:|---|---|---:|---:|---|---|
| **T-72h** | 242 | 0.0232 [0.0158, 0.0323] | -0.0063 [-0.0291, +0.0172] | 51 | 3.0¢ | -5.38¢ [-16.35, +5.60] | +0.17¢ [-10.96, +11.18] |
| **T-24h** | 255 | 0.0045 [0.0022, 0.0071] | -0.0045 [-0.0116, +0.0034] | 20 | 1.5¢ | -7.58¢ [-17.49, +1.71] | +3.99¢ [-5.71, +13.46] |
| **T-6h** | 257 | 0.0022 [0.0005, 0.0050] | -0.0064 [-0.0116, -0.0019] | 8 | 3.0¢ | -22.62¢ [-35.61, -9.91] | +17.01¢ [+5.82, +29.76] |
| **T-1h** | 253 | 0.0002 [0.0001, 0.0004] | -0.0023 [-0.0039, -0.0005] | 5 | 5.0¢ | -12.95¢ [-15.05, -10.84] | +7.11¢ [+5.79, +8.43] |

### Price-Bucket Calibration & Favorite-Longshot Check (Unbiased Live Tier)

**At T-72h:**

| Mid Bucket | N (Movies) | Mean `p` | Win Rate | `y - p` [95% CI] | YES Taker EV | NO Taker EV |
|---|---:|---:|---:|---|---:|---:|
| `[0.00, 0.10)` | 121 (14) | 0.013 | 0.000 | -0.013 [-0.016, -0.011] | -1.98¢ | +2.68¢ |
| `[0.10, 0.30)` | 7 (6) | 0.182 | 0.143 | -0.039 [-0.184, +0.292] | -5.92¢ | +2.02¢ |
| `[0.30, 0.70)` | 15 (12) | 0.488 | 0.400 | -0.088 [-0.329, +0.191] | -12.31¢ | +5.38¢ |
| `[0.70, 0.90)` | 11 (11) | 0.801 | 0.818 | +0.017 [-0.255, +0.213] | -1.02¢ | -4.53¢ |
| `[0.90, 1.00]` | 88 (14) | 0.983 | 1.000 | +0.017 [+0.012, +0.023] | +2.67¢ | -2.54¢ |

**At T-24h:**

| Mid Bucket | N (Movies) | Mean `p` | Win Rate | `y - p` [95% CI] | YES Taker EV | NO Taker EV |
|---|---:|---:|---:|---|---:|---:|
| `[0.00, 0.10)` | 134 (14) | 0.009 | 0.000 | -0.009 [-0.011, -0.007] | -1.52¢ | +3.66¢ |
| `[0.10, 0.30)` | 1 (1) | 0.205 | 0.000 | -0.205 | -22.16¢ | +18.88¢ |
| `[0.30, 0.70)` | 5 (5) | 0.462 | 0.200 | -0.262 [-0.499, +0.083] | -28.84¢ | +23.58¢ |
| `[0.70, 0.90)` | 3 (3) | 0.795 | 1.000 | +0.205 [+0.165, +0.235] | +18.89¢ | -22.16¢ |
| `[0.90, 1.00]` | 112 (14) | 0.992 | 1.000 | +0.008 [+0.007, +0.010] | +3.05¢ | -1.47¢ |

**Takeaway:** The only statistically narrow deviations are trivial **1¢ dust tails** (`[0.00, 0.10)` and `[0.90, 1.00]`), where 99¢ bids / 1¢ asks tie up 99¢ of capital for ~1¢ gross return. Inside the contested `[0.10, 0.90)` zone, sample size shrinks rapidly (only 9 markets across 14 movies at T-24h, 8 at T-6h, 5 at T-1h) and CIs straddle zero. The apparent T-6h/T-1h NO taker edge rests on just 5–8 markets across 14 movies (too thin to trade or generalize).

---

## 3. Passive 0¢-Maker EV: Naive vs Adverse-Selection-Discounted

We simulated posting passive 0¢-fee maker quotes at the best bid (`YES_bid`) and best ask (`NO_bid`) at every contested hourly candle (`0.05 <= mid <= 0.95`, spread `1¢..25¢`) from T-72h to T-2h, resting for up to 6 hours. We measured both **touch fills** (`low <= q_bid` / `high >= q_ask`) and **strict-cross fills** (`low < q_bid` / `high > q_ask`), along with post-fill mid markouts at `+1h`, `+6h`, and `+24h`.

### A) Unbiased Live Full-Ladder Tier (257 markets, 14 movies, 1,528 contested quote-hours)

| Fill Rule | Side | Fills (Fill %) | Naive EV | Filled Settlement EV [95% CI] | Adverse Selection | Markout +1h | Markout +6h | Markout +24h |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **Touch** | YES bid | 1,369 (89.6%) | +4.20¢ | +2.67¢ [-6.88, +12.77] | -1.53¢ | -0.05¢ | +0.33¢ | +5.56¢ |
| **Touch** | NO bid (YES ask) | 1,439 (94.2%) | -1.56¢ | -2.62¢ [-11.96, +6.95] | -1.06¢ | +0.57¢ | +0.42¢ | -5.04¢ |
| **Touch** | **2-Sided Pooled** | **2,808 (91.9%)** | **+1.32¢** | **-0.04¢ [-0.47, +0.39]** | **-1.36¢** | **+0.27¢** | **+0.37¢** | **+0.06¢** |
| **Strict Cross** | YES bid | 1,161 (76.0%) | +4.20¢ | +1.46¢ [-9.17, +12.17] | -2.74¢ | -1.62¢ | -0.97¢ | +4.87¢ |
| **Strict Cross** | NO bid (YES ask) | 1,239 (81.1%) | -1.56¢ | -3.86¢ [-13.44, +6.06] | -2.30¢ | -0.98¢ | -0.93¢ | -6.30¢ |
| **Strict Cross** | **2-Sided Pooled** | **2,400 (78.5%)** | **+1.32¢** | **-1.29¢ [-1.89, -0.54]** | **-2.61¢** | **-1.29¢** | **-0.95¢** | **-0.98¢** |

### B) Full-Year Historical Breadth Check (98 near-strike markets across 88 movies, 2-Sided Pooled Only)

| Fill Rule | Side | Fills (Fill %) | Naive Half-Spread | Filled Settlement EV [95% CI] | Adverse Selection | Markout +1h | Markout +6h | Markout +24h |
|---|---|---:|---:|---|---:|---:|---:|---:|
| **Touch** | 2-Sided Pooled | 8,304 (89.2%) | +2.34¢ | +0.91¢ [+0.32, +1.47] | -1.43¢ | +0.50¢ | +0.82¢ | +0.84¢ |
| **Strict Cross** | 2-Sided Pooled | 7,444 (80.0%) | +2.34¢ | +0.12¢ [-0.72, +0.94] | -2.22¢ | -0.78¢ | -0.41¢ | -0.09¢ |

**Takeaway:** Adverse selection on `KXRT` is structurally `-1.4¢` (touch) to `-2.2¢..-2.6¢` (strict cross). Earlier in 2026 when spreads averaged ~4.7¢ (2.34¢ half-spread), strict-cross passive making barely broke even (`+0.12¢ [-0.72, +0.94]`). By Nov–Dec 2026, spreads compressed to ~2.6¢ (1.32¢ half-spread), pushing uninformed passive 0¢ market-making **strictly underwater (`-1.29¢ [-1.89, -0.54]`)**.

---

## 4. Historical Public Tomatometer Lead-Lag Test (Wayback Machine vs Kalshi)

### Public RT Fetchability & Historical Recoverability
- **Live RT pages:** Cleanly fetchable directly via HTTP 200 without bot blocks; exact `criticsScore.score` and `criticsScore.reviewCount` sit inside `<script id="media-scorecard-json">`.
- **Historical RT score paths:** RT's public `/napi` and `/cnapi` review endpoints returned 404, **but the Wayback Machine CDX API archives dense release-week RT snapshots** (11–47 snapshots per major film during release week, timestamped to the second in UTC). We extracted **97 valid pre-close RT snapshots** across **7 live-tier settled movies**.

### Accuracy & Lead-Lag Results (97 Wayback Snapshots across 7 Movies)

| Event | Settled Score | Snaps | RT Trajectory (Score, Reviews, Hours Left) | Mean `RT - Kalshi` | MAE vs Settled: RT | MAE vs Settled: Kalshi |
|---|---:|---:|---|---:|---:|---:|
| `KXRT-DUNE` | 77% | 15 | 79% (169r @T-167h) -> 77% (311r @T-16h) | +0.97 pts | 0.87 pts | **0.53 pts** |
| `KXRT-AVE` | 40% | 13 | 51% (98r @T-133h) -> 41% (313r @T-11h) | +1.43 pts | 3.08 pts | **2.22 pts** |
| `KXRT-VIO` | 43% | 15 | 50% (12r @T-111h) -> 43% (76r @T-6h) | +1.62 pts | 2.13 pts | **1.35 pts** |
| `KXRT-HUN` | 69% | 9 | 76% (86r @T-118h) -> 68% (178r @T-18h) | +1.85 pts | 3.78 pts | **3.36 pts** |
| `KXRT-GOD` | 90% | 16 | 92% (53r @T-168h) -> 90% (174r @T-6h) | +1.10 pts | **0.75 pts** | 0.97 pts |
| `KXRT-FOC` | 33% | 15 | 28% (81r @T-101h) -> 33% (106r @T-5h) | -0.35 pts | 2.00 pts | **1.65 pts** |
| `KXRT-HEX` | 65% | 14 | 63% (30r @T-141h) -> 65% (95r @T-5h) | +0.85 pts | 1.50 pts | **1.02 pts** |
| **POOLED** | — | **97** | — | **+1.01 pts** | **1.88 pts** | **1.46 pts** |

- **Drift & Efficiency:** Live RT scores drifted downward by `-0.72 pts` on average before Monday 10:00 AM ET settlement (`Settled - RT_live = -0.72 pts`). Kalshi already priced that expected downward drift (`RT_live - Kalshi_implied = +1.01 pts`, `Settled - Kalshi = +0.29 pts`), beating raw live RT MAE on **6 of 7 movies** (`1.46` vs `1.88 pts`).
- **Lead-Lag Correlations:**
  - Gap reversion: `Corr(RT_t - Kalshi_t, Kalshi_{t+6h} - Kalshi_t) = -0.187` (negative — Kalshi does NOT chase the live RT score).
  - Across **43 RT score changes (`>= 1 pt`)**:
    - `Corr(dRT, dKalshi_contemp/before) = +0.612` (Kalshi moves with or before the Wayback snapshot).
    - `Corr(dRT, dKalshi_after_+2h) = +0.037` (zero +2h lag).
    - `Corr(dRT, dKalshi_after_+6h) = -0.123` (zero +6h lag).

---

## 5. Live Open `KXRT` Check (Settling Monday Dec 28, 2026 at 10:00 AM ET)

Scraped live public Rotten Tomatoes pages (`18:51:18Z` / `1:51 PM ET`) and fresh Kalshi `KXRT` ladders (`18:52:36Z` / `1:52 PM ET`) on Dec 27, 2026 (~20h before settlement):

| Event | Movie | Live RT Score (Reviews) | Kalshi Implied Score | Gap (`RT - Kalshi`) | Key Contested Strike Quote |
|---|---|---:|---:|---:|---|
| `KXRT-WER` | Werwulf | **81%** (152 rev) | 80.48% | +0.52 pts | `>80`: 64¢ / 67¢ (24h vol 62.7k); `>82`: 0¢ / 1¢ |
| `KXRT-MRI` | Mr. Irrelevant | **91%** (66 rev) | 92.00% | -1.00 pts | `>90`: 82¢ / 84¢ (24h vol 21.5k); `>95`: 0¢ / 1¢ |
| `KXRT-JUM` | Jumanji: Open World | **44%** (75 rev) | 43.57% | +0.43 pts | `>42`: 93¢ / 100¢; `>45`: 6¢ / 9¢ (24h vol 8.8k) |
| `KXRT-ANG` | The Angry Birds Movie 3 | **26%** (27 rev) | 25.44% | +0.56 pts | `>25`: 61¢ / 62¢ (24h vol 10.8k); `>27`: 8¢ / 11¢ |

**Takeaway:** Kalshi is completely live and aligned with public RT scores right now (within `0.43–1.00 pts`, pricing ~0.5 pts of remaining downward drift on `Werwulf`, `Jumanji`, and `Angry Birds 3`). There is zero stale-quote lag to harvest.

---

## 6. Unanswered Questions & What Remains

1. **Sub-minute latency (seconds-level RT page updates vs Kalshi L2 tape):** Our historical lead-lag test uses 1-hour Kalshi candles and Wayback snapshots. We cannot rule out a *sub-minute* race when RT publishes a fresh batch of reviews or lifts a review embargo. However, even if a sub-minute race exists, Kalshi already has fast bots keeping quotes within ~0.5–1.0 pts and beating live RT on MAE, so winning a latency race requires live WS L2 recording + high-frequency RT polling, and would still face thin size at the single contested strike (e.g. 1–10 contracts on the best bid in the Dec 28 live snapshot).
2. **Pre-embargo / critic-level alpha (before RT publishes a score):** Building a predictive model from non-RT sources (Letterboxd, Metacritic, early festival/social reactions, critic-level sentiment before RT aggregates them) was not tested. That is a completely different (and much harder) fundamental modeling problem, not a public-RT lag or passive-maker edge.
3. **Recommendation:** **Kill `KXRT`** as a passive-maker or public-RT lead-lag target. Do not spend engineering time building an RT forward logger or live daemon for `KXRT`.
