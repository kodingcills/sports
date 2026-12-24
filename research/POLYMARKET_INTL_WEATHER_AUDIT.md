# Polymarket international (°C) daily-high weather markets: market-structure, liquidity, settlement and calibration audit

Date: Thu Dec 24, 2026 (catalog pulled 12:01 ET; live books 12:03–12:20 ET). Spend: **$0 BigQuery, 0 Kalshi REST calls, $0 live capital.** The Kalshi comparison uses only the local WS L2 tape. `src/` and the 3 live daemons were not touched, and no post-Dec-18 KXHIGH holdout data was read. Working data (~31 MB) is in gitignored `data/polymarket_intl/`.

## Verdict

| Question | Verdict | Why |
|---|---|---|
| Is international Polymarket a real, liquid venue worth modeling? | **Yes, as a market** | 38 non-US cities list a daily high market every day. Together they traded a median **$0.97M/day** (Dec 4–23), about **3.6×** Polymarket's 11 US cities ($0.27M/day). On next-day (Dec 25) contested brackets the median spread is **3¢**, the same as US Polymarket. The median ask touch is **$43**, and about **$73k** of asks sit within 2¢ of the touch across the 89 contested Dec 25 brackets. |
| Do we understand settlement well enough to model it (≥98%)? | **Yes** | Rebuilding the rules from free archives matched the resolved bracket on **992/998 highs (99.4%)** and **607/608 lows (99.8%)**. All 7 misses come from SPECI reports that the IEM archive stores without the SPECI label. On every missed day, the Aviation Weather Center (AWC) feed, which is the named resolution source, shows those reports as SPECI. Dropping them reproduces Polymarket's value. |
| Is the market badly calibrated or biased? | **No** | Reliability is close to the diagonal, with no meaningful favorite-longshot or tail bias. But international prices are **less sharp** than US Polymarket prices on the same dates: log loss is **+0.117 [−0.008, +0.235]** higher at 06h local and **+0.135 [+0.018, +0.241]** higher at 10h. Less sharp is not the same as exploitable. It may just mean international highs are harder to forecast, and we have no international model forecast on disk to test that. |
| Can we run a rigorous leak-free out-of-sample WN3 backtest now? | **No** | Only **27 settled days** exist under the current rules (Nov 27–Dec 23). The only other history is a 3-day April pilot (Apr 15–17) that settled on different sources, and for Paris a different station (LFPG vs LFPB). Price history is hourly and starts when each event is listed, about 2 days before the target date. |
| Can this account trade there? | **Blocked from here** | Polymarket's public geoblock endpoint returns `{"blocked": true, "country": "US", "region": "MD"}` for this Mac's IP, and the events carry `restricted: true`. Live trading on international Polymarket is not available from the US. |
| **Proceed to a bounded WN3 international backtest now?** | **NO-GO for now. Revisit around late Jan 2027.** | Settlement is solved and the venue is real, but 27 days cannot separate edge from noise. The account cannot trade the venue from the US. Wait until about 60 settled days exist (around Jan 25, 2027). Then run one bounded test, and only with explicit approval for the BigQuery spend. |

## 1. Universe (Gamma catalog: tags weather=84, daily-temperature=103040, temperature=104615)

- **38 international daily-high cities** trade every day: Amsterdam, Ankara, Beijing, Buenos Aires, Busan, Cape Town, Chengdu, Chongqing, Guangzhou, Helsinki, Hong Kong, Istanbul, Jeddah, Karachi, Kuala Lumpur, London, Lucknow, Madrid, Manila, Mexico City, Milan, Moscow, Munich, Panama City, Paris, Qingdao, São Paulo, Seoul (Incheon), Shanghai, Shenzhen, Singapore, Taipei, Tel Aviv, Tokyo, Toronto, Warsaw, Wellington, Wuhan.
- Jakarta, Lagos and April "Seoul" appeared only in the April pilot. Jinan and Zhengzhou have only empty May 20–21 listings.
- History: an April 15–17 pilot, then a continuous run from **Nov 27/28, 2026**. US cities restarted Dec 4.
- **Every event has 11 brackets:** 9 single-°C brackets plus a lower tail ("X°C or below") and an upper tail ("Y°C or higher"). Bracket width is **1°C**, against 2°F (≈1.1°C) on US Polymarket and Kalshi.
- 21 international cities also list daily lows. Those are thin: median **$0.4k–7.7k** per event, except Hong Kong at $22.9k. Their books are very wide (median contested spread 23–40¢), so lows are **not** a target.

Volume, settled events Nov 27–Dec 23:

| Group | Events/day | Median daily total volume |
|---|---|---|
| International highs (38 cities) | 38 | **$974k** (Dec 4–23 median; range $778k–$1.25M over Nov 28–Dec 23) |
| US Polymarket highs (11 cities) | 11 | $274k |
| International lows | ~22 | $77k |

Per-city medians run from Panama City **$5.3k** to Hong Kong **$54.7k**. The largest are Hong Kong $54.7k, Tokyo $48.4k, Shanghai $42.2k, Seoul $41.5k, Wellington $40.5k, Munich $37.7k and Paris $35.4k. Track 4's "$40k–$80k/event" describes only the top cities. The median across all 38 is about **$25k**.

## 2. Settlement rules

**37 METAR cities (everything except Hong Kong).** The source is the AWC METAR feed (`aviationweather.gov/api/data/metar?ids=ICAO`).
- The value is the highest temperature among **routine** reports on the station's **local calendar day**. SPECI reports are excluded. Off-hour reports count if they are not labeled SPECI.
- International METARs carry **no tenths T-group**, so the body temperature group is used. It is already a **whole °C**. The rules' half-up rounding (half toward +∞, so −8.5 → −8) therefore rarely matters.
- Resolution happens at the first METAR of the next local day, or by 23:59 ET the next day. If AWC has no data, the Wunderground daily table is the fallback.

**Hong Kong.** The source is the Hong Kong Observatory Daily Extract, "Absolute Daily Max (deg. C)", given to 0.1°C. The bracket is the **integer part (truncated)**: 20.8 → 20°C, 24.9 → 24°C, 15.7 → 15°C. The HKO headquarters site is used, not the airport (VHHH).

**April pilot.** It settled on Wunderground, or on NOAA time series for Istanbul and Moscow. Paris used **LFPG**, not LFPB. Do not mix it with the December regime.

Reconstruction results (Nov 27–Dec 23, free IEM METAR archive plus the HKO open-data Daily Extract):

| Set | Match | Notes |
|---|---|---|
| International highs | **992/998 = 99.4%** | Misses: São Paulo Dec 2, 16, 19; Panama City Dec 20; Singapore Dec 23; Toronto Dec 7. On each, IEM's max is 1°C above the winner because of an unlabeled SPECI. |
| International lows | **607/608 = 99.8%** | Miss: Moscow low Dec 9 (unlabeled SPECI). |
| Negative-value winners (highs + lows) | 198/199 | |
| Hong Kong highs / lows | 26/26 and 27/27 | Truncation rule. |

For labels, always use the resolution source itself (AWC raw METAR, which keeps the SPECI prefix) or drop off-schedule reports that AWC marks SPECI. IEM alone gives 99.4%, which clears the 98% bar but is not exact.

## 3. Live CLOB order books and fees (batch snapshot 12:19:58–12:20:43 ET, all open daily-temperature events; Kalshi from the local tape at 12:20:21 ET)

Fees: every international market shows `feeSchedule {rate: 0.01, exponent: 1, takerOnly: true, rebateRate: 0.25}`. The taker fee is **0.01·p·(1−p) per share** (0.25¢ at 50¢, 0.16¢ at 20¢), and makers pay nothing. Tick size is 0.001 on most books and 0.01 on some. Liquidity rewards: max spread 4.5, min size 20 or 50.

YES books were merged with the complement of the NO book. "Contested" means a mid between 10¢ and 90¢.

| Book set | Contested brackets | Median spread | Median ask touch (contracts / $) | Median ask $ within 2¢ of touch | Median $100 buy: VWAP − mid | Median $500 buy: VWAP − mid |
|---|---|---|---|---|---|---|
| Intl highs, Dec 24 (same day, 22 events still open) | 14 | 10.0¢ | 40 / $12.9 | $26 | 18.5¢ | 34.7¢ |
| **Intl highs, Dec 25 (next day)** | 89 | **3.0¢** | 160 / $42.6 | $122 | **2.5¢** | 8.1¢ |
| Intl highs, Dec 26 | 105 | 4.0¢ | 144 / $38.2 | $144 | 2.5¢ | 9.7¢ |
| US Polymarket highs, Dec 25 | 27 | 3.0¢ | 140 / $33.5 | $141 | 2.2¢ | 7.2¢ |
| US Polymarket highs, Dec 24 | 18 | 6.0¢ | 46 / $16.0 | $50 | 4.9¢ | 11.7¢ |
| **Kalshi KXHIGH, Dec 25 (24 series)** | 66 | 4.0¢ | 19.5 / $6.0 | $22 | 6.6¢ | 16.0¢ |
| Kalshi KXHIGH, Dec 24 | 47 | 4.0¢ | 6 / $2.6 | $13 | 8.1¢ | 19.3¢ |
| Intl lows, Dec 25 | 67 | 23.0¢ | 10 / $5.7 | $21 | 30.0¢ | 49.9¢ |

- Within 1¢ of mid, the median depth is **$0** everywhere, because the spread itself is 3–4¢.
- Within 2¢ of mid, the median is about $21 on each side for international Dec 25 contested brackets.
- Displayed depth across contested brackets, asks within 2¢ of the touch: international Dec 25 **$73k**, international Dec 26 $64k, US Polymarket Dec 25 $32k, Kalshi Dec 25 **$2.4k**.

**Capacity.** International next-day books are about as tight as US Polymarket and deeper in total, because there are 38 cities instead of 11. At 12:20 ET they were tighter and much deeper at the touch than Kalshi KXHIGH. Treat that Kalshi comparison with care: it is one midday snapshot, and Kalshi books were 2¢ wide in Track 4's morning snapshot. Displayed depth is not daily flow. A realistic taker size is **about $100–300 per contested bracket** before slippage passes 3–5¢. Across roughly 90 contested next-day brackets, that is a few tens of $k of daily notional at most. It is enough for a small bankroll and does not support large scale.

City spread: the tightest next-day books are Amsterdam, Munich, London, Warsaw, Paris, Helsinki and Seoul. The widest are Panama City (10¢), Istanbul (7.5¢), Moscow (6¢), Mexico City (5.5¢), Jeddah and Karachi (5¢).

## 4. Historical calibration (hourly CLOB price history, last price carried forward, bracket prices normalized to sum 1)

Sample: 998 international city-days (Nov 27–Dec 23) and 220 US Polymarket city-days (Dec 4–23). Snapshots are at local times.

| Snapshot (local) | Intl log loss | Intl Brier | Intl modal hit / mean modal p | US Poly log loss | US Poly Brier | US modal hit / mean modal p |
|---|---|---|---|---|---|---|
| Day before, 18h | 1.201 | 0.617 | 0.489 / 0.472 | 1.053 | 0.559 | 0.564 / 0.535 |
| 00h | 1.142 | 0.589 | 0.524 / 0.509 | 1.037 | 0.557 | 0.564 / 0.550 |
| **06h** | **1.071** | 0.562 | 0.530 / 0.543 | **0.941** | 0.515 | 0.596 / 0.589 |
| **10h** | **0.999** | 0.532 | 0.566 / 0.558 | **0.852** | 0.469 | 0.636 / 0.589 |
| 12h | 0.836 | 0.469 | 0.644 / 0.615 | 0.728 | 0.417 | 0.700 / 0.629 |
| 14h | 0.484 | 0.273 | 0.811 / 0.759 | 0.382 | 0.211 | 0.882 / 0.792 |

Uniform 11-bracket log loss is 2.398. For reference, Track 1's frozen Kalshi champion scored 0.195 on its own 6-bracket KXHIGH setup. That number is not comparable, because the bracket count and definition differ.

Same dates only (Dec 4–23), international minus US Polymarket log loss, with a date-bootstrap 95% CI:
- 06h: **+0.117 [−0.008, +0.235]**
- 10h: **+0.135 [+0.018, +0.241]**
- Day-before 18h: +0.139 [+0.030, +0.244]

Bias checks, international:
- **Modal bracket:** at 06h it averaged 54.3% and hit 53.0%. At 10h it averaged 55.8% and hit 56.6%. No favorite overpricing.
- **Longshots below 5¢:** at 06h they averaged 0.57% and hit 0.45%. At 10h they averaged 0.51% and hit 0.38%. Slight overpricing of cheap tails, too small to trade after spread.
- **5–20¢ brackets:** at 06h they averaged 11.1% and hit 10.6%. At 10h they averaged 11.0% and hit 10.4%.
- **Reliability by decile** is within a few points of the diagonal wherever n ≥ 100.

By city, 06h log loss ranges widely:
- **Sharpest:** Amsterdam 0.46, Helsinki 0.50, London 0.57, Moscow 0.59, Paris 0.76, Warsaw 0.79, Qingdao 0.82.
- **Least sharp:** Wellington 1.59, Guangzhou 1.55, Cape Town 1.43, Lucknow 1.38, Madrid 1.35, São Paulo 1.33, Buenos Aires 1.31.

Much of the spread comes from how predictable each climate is in December, for example stable winter inversions in northern Europe. With about 26 days per city, the per-city numbers are noisy.

## 5. WeatherNext 3 and free NWP feasibility

- **Coverage:** all 38 stations lie between 41.3°S and 60.3°N and between 99.1°W and 174.8°E, well inside WN3's global 0.05° grid. No BigQuery query was run.
- **Cost estimate, from our own past WN3 pulls:** the 00Z full-year pull billed 441.7 GB for 6,665 station-days, about **66 MB per station-day**. One-day jobs billed about 95 MB per station.
  - 38 stations × 27 days (the current market window): about 68–97 GB, roughly **$0.45–0.60**.
  - 38 stations × 60 days: about 150–215 GB, roughly **$0.95–1.35**.
  - 38 stations × 90 days: roughly **$1.40–2.00**.
  - Caveat: those pulls covered US stations, which cluster geographically. Spatially scattered global stations may touch more storage blocks, so treat these as lower bounds. Run a one-day dry run and a capped canary first.
- **Free NWP:** Open-Meteo previous-runs and historical forecasts cover all these stations globally at no cost. This is the $0 way to screen for signal before spending anything on BigQuery.
- **Labels:** settled labels can be rebuilt from AWC/IEM METARs and the HKO extract for free.
- **Price history depth:** hourly only. It starts at listing, about 2 days before the target date, and the current-rules regime starts Nov 27. There is **no 90-day or 180-day history**. A walk-forward test with separate train, validation and test periods is not possible yet.

## 6. Critical review

- The live books are **one midday snapshot** (12:20 ET, which is evening in Europe and night in Asia). Depth and spreads change by hour, and Dec 24 books for cities whose local day was ending were nearly empty.
- Price history is the last traded or displayed price, not the mid. With 3–4¢ spreads, 06h/10h "prices" can sit on either side of the book. This adds noise but should not create a directional bias.
- Less sharp international prices do not show exploitable inefficiency. Without an international forecast benchmark, we cannot tell whether the market is beatable or the outcome is simply harder to predict.
- The geoblock result reflects this Mac's network. It is consistent with Polymarket's US restriction, but it is an access fact, not a modeling fact.
- Volumes are Gamma cumulative event volumes in USDC, not executable depth.
- 27 days is one season (northern winter, southern summer). Performance in other seasons is unknown.

## 7. Next steps

1. Do **not** spend BigQuery on international WN3 now.
2. Optional and $0: log international books passively, and rebuild AWC-based settlement labels daily, so history accumulates cleanly.
3. Around **Jan 25, 2027** (about 60 settled days), if access is resolved: run a $0 screen using free Open-Meteo/ECMWF/ICON forecasts against international market prices at 06h/10h local. Only if that screen shows the market lagging forecasts, ask for approval for a capped WN3 pull (estimated $1–2).
4. Resolve the access question before any modeling investment. If the account cannot legally trade international Polymarket, the venue has no value to us regardless of edge.

## Files

- `research/polymarket_intl_pull_events.py`: fresh Gamma catalog pull
- `research/polymarket_intl_catalog.py`: city, station, rules, bracket and volume enumeration
- `research/polymarket_intl_stations.py`: city → station/timezone map
- `research/polymarket_intl_pull_metar.py`: IEM METAR pull for international stations
- `research/polymarket_intl_settlement_check.py`: settlement reconstruction vs resolved brackets
- `research/polymarket_intl_snapshot_books.py`, `research/polymarket_intl_snapshot_books_batch.py`: live CLOB snapshots
- `research/polymarket_intl_liquidity.py`: spread, depth and slippage analysis
- `research/polymarket_intl_replay_kalshi_tape.py`, `research/polymarket_intl_kalshi_tape_liquidity.py`: Kalshi KXHIGH comparison from the local tape
- `research/polymarket_intl_pull_history.py`: hourly price-history pull
- `research/polymarket_intl_calibration.py`: calibration, reliability and bias analysis

## Appendix: per-city table

Settled events are Nov 27–Dec 23. Live book columns are for open Dec 24–26 events at 12:20 ET. "Settle match" is the IEM-based reconstruction.

| City | Station | Lat, lon | Source | Settled days | Median event vol | Settle match | Contested brackets (live) | Median spread | Median ask $ within 2¢ of touch | 06h log loss | 10h log loss |
|---|---|---|---|---|---|---|---|---|---|---|---|
| amsterdam | EHAM | 52.315, 4.790 | AWC METAR | 26 | 26.1k | 26/26 | 4 | 1.5 | 672 | 0.464 | 0.518 |
| ankara | LTAC | 40.128, 32.995 | AWC METAR | 26 | 16.1k | 26/26 | 7 | 4.0 | 85 | 1.242 | 1.232 |
| beijing | ZBAA | 40.074, 116.587 | AWC METAR | 26 | 32.0k | 26/26 | 5 | 4.0 | 876 | 1.095 | 1.004 |
| buenos aires | SAEZ | -34.822, -58.536 | AWC METAR | 27 | 28.2k | 27/27 | 4 | 4.5 | 231 | 1.310 | 1.232 |
| busan | RKPK | 35.179, 128.938 | AWC METAR | 26 | 30.1k | 26/26 | 6 | 4.0 | 147 | 1.044 | 0.985 |
| cape town | FACT | -33.967, 18.600 | AWC METAR | 27 | 10.3k | 27/27 | 7 | 4.0 | 61 | 1.430 | 1.427 |
| chengdu | ZUUU | 30.667, 104.017 | AWC METAR | 26 | 25.5k | 26/26 | 6 | 3.0 | 210 | 1.245 | 1.213 |
| chongqing | ZUCK | 29.520, 106.480 | AWC METAR | 26 | 19.5k | 26/26 | 7 | 3.0 | 63 | 1.025 | 0.878 |
| guangzhou | ZGGG | 23.396, 113.301 | AWC METAR | 27 | 25.3k | 27/27 | 5 | 3.0 | 314 | 1.548 | 1.400 |
| helsinki | EFHK | 60.317, 24.963 | AWC METAR | 26 | 26.6k | 26/26 | 5 | 3.0 | 685 | 0.496 | 0.449 |
| hong kong | HKO | 22.302, 114.174 | HKO Daily Extract | 26 | 54.7k | 26/26 | 3 | 3.0 | 107 | 1.020 | 0.976 |
| istanbul | LTFM | 41.263, 28.741 | AWC METAR | 26 | 10.6k | 26/26 | 4 | 7.5 | 46 | 0.771 | 0.717 |
| jeddah | OEJN | 21.660, 39.122 | AWC METAR | 26 | 12.2k | 26/26 | 6 | 5.0 | 55 | 1.141 | 1.021 |
| karachi | OPKC | 24.846, 67.161 | AWC METAR | 27 | 16.0k | 27/27 | 4 | 5.0 | 617 | 1.202 | 1.172 |
| kuala lumpur | WMKK | 2.717, 101.700 | AWC METAR | 26 | 15.2k | 26/26 | 6 | 2.0 | 109 | 1.152 | 1.071 |
| london | EGLC | 51.505, 0.055 | AWC METAR | 26 | 30.1k | 26/26 | 6 | 4.0 | 438 | 0.567 | 0.525 |
| lucknow | VILK | 26.761, 80.889 | AWC METAR | 26 | 25.4k | 26/26 | 7 | 3.0 | 144 | 1.376 | 1.261 |
| madrid | LEMD | 40.467, -3.556 | AWC METAR | 26 | 29.8k | 26/26 | 7 | 3.0 | 286 | 1.350 | 1.236 |
| manila | RPLL | 14.507, 121.004 | AWC METAR | 27 | 11.5k | 27/27 | 5 | 3.0 | 265 | 1.018 | 0.883 |
| mexico city | MMMX | 19.436, -99.072 | AWC METAR | 27 | 15.6k | 27/27 | 10 | 5.5 | 38 | 1.217 | 1.171 |
| milan | LIMC | 45.630, 8.723 | AWC METAR | 26 | 27.4k | 26/26 | 11 | 3.0 | 74 | 1.025 | 1.052 |
| moscow | UUWW | 55.592, 37.261 | AWC METAR | 26 | 14.0k | 26/26 | 5 | 6.0 | 19 | 0.590 | 0.462 |
| munich | EDDM | 48.358, 11.809 | AWC METAR | 26 | 37.7k | 26/26 | 6 | 3.0 | 508 | 1.031 | 0.897 |
| panama city | MPMG | 8.983, -79.517 | AWC METAR | 27 | 5.3k | 26/27 | 7 | 10.0 | 31 | 1.036 | 0.977 |
| paris | LFPB | 48.967, 2.427 | AWC METAR | 26 | 35.4k | 26/26 | 5 | 3.0 | 651 | 0.764 | 0.771 |
| qingdao | ZSQD | 36.067, 120.333 | AWC METAR | 27 | 12.6k | 27/27 | 3 | 4.0 | 4168 | 0.822 | 0.745 |
| sao paulo | SBGR | -23.432, -46.469 | AWC METAR | 27 | 14.7k | 24/27 | 7 | 4.0 | 106 | 1.331 | 1.267 |
| seoul (incheon) | RKSI | 37.467, 126.450 | AWC METAR | 26 | 41.5k | 26/26 | 3 | 3.0 | 132 | 0.897 | 0.766 |
| shanghai | ZSPD | 31.117, 121.767 | AWC METAR | 26 | 42.2k | 26/26 | 4 | 4.0 | 1840 | 1.251 | 1.091 |
| shenzhen | ZGSZ | 22.632, 113.806 | AWC METAR | 26 | 25.8k | 26/26 | 4 | 4.0 | 592 | 1.200 | 1.118 |
| singapore | WSSS | 1.367, 103.983 | AWC METAR | 26 | 21.1k | 25/26 | 7 | 4.0 | 137 | 1.164 | 1.075 |
| taipei | RCSS | 25.069, 121.552 | AWC METAR | 26 | 22.1k | 26/26 | 3 | 1.0 | 17 | 1.200 | 0.998 |
| tel aviv | LLBG | 32.011, 34.887 | AWC METAR | 26 | 21.3k | 26/26 | 5 | 3.0 | 264 | 1.248 | 1.103 |
| tokyo | RJTT | 35.553, 139.781 | AWC METAR | 26 | 48.4k | 26/26 | 3 | 4.0 | 71 | 0.955 | 1.042 |
| toronto | CYYZ | 43.677, -79.631 | AWC METAR | 27 | 18.7k | 26/27 | 5 | 3.0 | 190 | 0.920 | 0.930 |
| warsaw | EPWA | 52.163, 20.961 | AWC METAR | 26 | 21.8k | 26/26 | 5 | 3.0 | 557 | 0.788 | 0.615 |
| wellington | NZWN | -41.327, 174.805 | AWC METAR | 26 | 40.5k | 26/26 | 6 | 4.5 | 89 | 1.587 | 1.493 |
| wuhan | ZHHH | 30.620, 114.130 | AWC METAR | 26 | 21.9k | 26/26 | 5 | 3.0 | 361 | 1.132 | 1.131 |
