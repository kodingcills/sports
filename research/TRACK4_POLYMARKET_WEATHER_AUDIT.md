# Track 4 — Polymarket vs Kalshi weather market audit

Date: Thu Dec 24, 2026 (snapshot 09:41–09:46 ET). Spend: **$0 BigQuery, 0 Kalshi REST calls** (Kalshi side came entirely from the local WS L2 tape `data/ws_l2_tape/2026-12-24/`, cached Kalshi metadata/candles in `data/dev_1y.duckdb`, and public IEM METAR/CLI archives). `src/` and the 3 live daemons were not touched. Compact working data is in gitignored `data/track4_polymarket/` (~15 MB).

## Verdict

| Question | Verdict | Why |
|---|---|---|
| (a) Polymarket as a cross-venue arbitrage leg against Kalshi KXHIGH | **NO-GO** | Same city/date is **not** the same contract. Polymarket daily highs settle on the **max of routine hourly METAR reports (tenths °C, converted and rounded to °F)**; Kalshi settles on the **NWS CLI daily max**. Over 220 US city-days (Dec 4–23), Kalshi's settled value landed in Polymarket's winning bracket only **67.3%** of the time (148/220); on the same station it was 68.1% (109/160). Polymarket's value averages **0.55–0.9 °F lower** than CLI. NYC (KLGA vs KNYC) agreed only 50%. The live 12–24¢ "arbs" (LAX, NYC) are this basis being priced in: adjusted for basis, every one of them has **negative EV (−1.9¢ to −7.2¢ per pair)**. |
| (b) Polymarket as a cheaper / less efficient primary venue for our weather models | **NO-GO for now** (conditional only for non-US cities, untested) | The taker fee is **not 0%**: weather markets charge `0.01·p·(1−p)` per share (max 0.25¢), vs Kalshi `0.07·p·(1−p)` (max 1.75¢). But contested Polymarket high-temp books are **wider** (median spread 5¢ on Dec 24, 3¢ on Dec 25, vs Kalshi 2¢), so the roughly 1–1.5¢ fee saving is lost to the extra half-spread. Calibration is statistically the same as Kalshi (binary Brier on identical brackets: Poly 0.1036 vs Kalshi 0.1007 at 06h local; Poly 0.0892 vs Kalshi 0.0963 at 10h). Kalshi volume is 1.2–3.8× Polymarket's on the 5 cities where we have Kalshi history. Our models, labels and L2 pipeline are all built on CLI settlement, so Polymarket would need its own METAR-based label and model. |

## 1. What Polymarket lists (Gamma catalog, tags weather=84, daily-temperature=103040, temperature=104615)

- 2,023 weather-tagged events. 1,880 are daily "Highest/Lowest temperature in {city} on {date}" events: about 50 cities worldwide, with US coverage of 11 cities for highs (NYC, Chicago, Miami, LA, Austin, Denver, Houston, Atlanta, Dallas, Seattle, San Francisco) and 7 for lows.
- Daily temperature events ran Apr 15–17, 2026, then restarted **Dec 4, 2026** and run continuously since. So the usable US history is **Dec 4–23 (20 days)**.
- Each US event has **11 brackets**: 2 °F bins plus two tails. Kalshi has **6** (4 bins plus two tails).
- Rain: "Where will it rain on {date}?" has 11–12 US cities, with event volume of only **$1.4k–7.9k/day**. It settles on **NWS CLI precipitation ≥ 0.01"**, the same source family as KXRAIN. Houston is the exception: Polymarket uses **CLIIAH**, Kalshi uses **CLIHOU** (Hobby).
- Snow: "Where will it snow on Christmas 2026?" (10 cities, $23k volume) settles on CLI snowfall ≥ 0.1". Chicago uses **CLIORD**, while Kalshi Chicago highs use Midway.
- Monthly precipitation markets exist (NYC September $87.5k) but have no daily Kalshi equivalent.

## 2. Settlement rules: the trap is real

Current Polymarket US daily-high rule (from Dec 4): the highest temperature in the **hourly T-group remark of any routine METAR** (SPECI excluded) at the named station, on the station's local calendar day. The value is converted °C→°F and rounded half up. Weather Underground daily observations are only a fallback. The April events used Wunderground whole-°F daily highs.

I rebuilt that rule from IEM METAR archives. It reproduces Polymarket's resolved winning bracket in **215/220 highs and 121/122 lows**. The 6 misses are bad or corrected METARs (for example KORD Dec 6 15:51Z reports T0200 with altimeter A5959, and KMIA Dec 15 16:49Z reports 28 °C and was later corrected to 23 °C).

| Polymarket city | Poly station | Kalshi series | Kalshi station | Same station? | Bracket grid vs Kalshi | Kalshi value in Poly winning bracket (Dec 4–23) | Mean (Poly − Kalshi) °F |
|---|---|---|---|---|---|---|---|
| NYC | **KLGA** | KXHIGHNY | **KNYC** (Central Park) | No | aligned | 10/20 (50%) | +0.16 (scatter ±) |
| Chicago | **KORD** | KXHIGHCHI | **KMDW** | No | aligned | 14/20 | −0.32 |
| Dallas | **KDAL** | KXHIGHTDAL | **KDFW** | No | **offset by 1 °F** | 15/20 | −0.55 |
| Miami | KMIA | KXHIGHMIA | KMIA | Yes | **offset by 1 °F** | 15/20 | −0.68 |
| Atlanta | KATL | KXHIGHTATL | KATL | Yes | **offset by 1 °F** | 14/20 | −0.83 |
| Houston | KHOU | KXHIGHTHOU | KHOU | Yes | **offset by 1 °F** | 13/20 | −0.85 |
| Austin | KAUS | KXHIGHAUS | KAUS | Yes | aligned | 12/20 | −0.65 |
| Denver | KDEN | KXHIGHDEN | KDEN | Yes | aligned | 14/20 | −0.55 |
| Los Angeles | KLAX | KXHIGHLAX | KLAX | Yes | aligned | 13/20 | −0.60 |
| San Francisco | KSFO | KXHIGHTSFO | KSFO | Yes | aligned | 12/20 | −0.90 |
| Seattle | KSEA | KXHIGHTSEA | KSEA | Yes | aligned | 16/20 | −0.60 |

- **Source basis:** even at the same station, the hourly METAR max is usually at or below the CLI max, because CLI uses continuous 1-minute ASOS data. It was lower on 51 of 160 same-station city-days and higher on 0. When the venues disagree, Kalshi's bracket is almost always the warmer one.
- **Lows:** Polymarket's METAR minimum runs **warmer** than the CLI minimum (LA +1.25 °F, NYC +1.47 °F). NYC lows agreed in the same bracket on only 3 of 19 days.
- **Bracket offset:** Polymarket always uses even-start bins (62–63, 64–65). Kalshi's bin parity varies by city and day. On Dec 24, Atlanta, Dallas, Houston and Miami had odd-start Kalshi bins (63–64, 47–48, …), so **no Kalshi bracket equals any Polymarket bracket** in those cities.
- Time window: Polymarket uses the local calendar day. CLI uses local standard time, so during DST the two windows differ by an hour. This is minor in December but matters in summer.

## 3. Liquidity, spreads, depth, fees (live snapshot Dec 24, 09:41–09:46 ET)

Fees:
- Polymarket weather: `feeSchedule {rate: 0.01, exponent: 1, takerOnly: true, rebateRate: 0.25}`, i.e. taker fee = shares × 0.01 × p × (1−p). Makers pay 0 and get rebates.
- Kalshi taker: ceil(0.07·p·(1−p)) per contract.
- At p = 0.50 that is 0.25¢ vs 1.75¢. At p = 0.20 it is 0.16¢ vs 1.12¢.

| Book set | Brackets | Two-sided | Contested (mid 10–90¢) | Median spread, contested | Median ask $ within 2¢ of touch, contested | Median bid $ within 2¢ |
|---|---|---|---|---|---|---|
| Polymarket highs, Dec 24 (11 US cities) | 121 | 51 | 18 | **5.0¢** | $103 | $120 |
| Polymarket highs, Dec 25 | 121 | 93 | 29 | 3.0¢ | $117 | $648 |
| Polymarket highs, Dec 26 | 121 | 84 | 30 | 5.5¢ | $110 | $201 |
| Polymarket lows, Dec 24 | 44 | 21 | 14 | 23.4¢ | $8 | $47 |
| Kalshi KXHIGH, Dec 24, all 24 series | 144 | 72 | 48 | **2.0¢** | $32 | $16 |
| Kalshi KXHIGH, Dec 24, 11 overlap cities | 66 | 33 | 21 | **2.0¢** | $40 | $20 |

- Both venues can fill 100 and 500 shares at the touch-or-worse on every contested bracket. Polymarket shows more dollars within 2¢ of the touch, but across **wider** spreads.
- Polymarket contested books mostly quote a 0.01 tick; tail brackets quote 0.001.
- Polymarket YES books were merged with the complement of the NO book before measuring.

Volume (median per event):

| City | Polymarket $ (Dec 4–23) | Kalshi contracts (Dec 4–18) |
|---|---|---|
| NYC | 34,378 | 131,378 |
| Miami | 29,285 | 62,660 |
| Austin | 26,343 | 35,513 |
| Chicago | 20,496 | 30,751 |
| Denver | 9,153 | 25,863 |

Units differ: Polymarket volume is USDC traded, Kalshi volume is contracts. Even so, Kalshi is clearly the larger venue for US highs. The biggest Polymarket temperature volumes are international (°C cities such as Karachi, Seoul, Milan and Tokyo at $40–80k per event), and Kalshi has no equivalent there.

## 4. Live cross-venue prices (Dec 24 highs, 3 captures across 09:41–09:46 ET, Kalshi book replayed from the WS tape)

11 city-dates overlap on Dec 24. Only **7 cities** have identical bracket labels (Austin, Chicago, Denver, LA, NYC, SF, Seattle), giving 28 identical-bracket pairs, 13 of them contested. The other 4 cities have offset grids.

Identical brackets at the middle capture (09:43 ET):

| City | Bracket | Kalshi bid/ask | Poly bid/ask | Mid diff (P−K) | Net if settlement were identical: buy K YES + P NO | … buy P YES + K NO |
|---|---|---|---|---|---|---|
| LA (same station) | 64–65 | 0.41/0.42 | 0.65/0.66 | **+24.0¢** | **+20.8¢** | −27.2¢ |
| LA | 66–67 | 0.51/0.53 | 0.27/0.32 | −22.5¢ | −28.2¢ | **+16.8¢** |
| NYC (LGA vs Central Park) | 62–63 | 0.42/0.43 | 0.62/0.67 | **+22.0¢** | **+16.8¢** | −27.2¢ |
| NYC | 64–65 | 0.51/0.53 | 0.31/0.36 | −18.5¢ | −24.2¢ | **+12.8¢** |
| Austin | 56–57 | 0.27/0.29 | 0.10/0.15 | −15.5¢ | −21.1¢ | +9.9¢ |
| Austin | 54–55 | 0.53/0.54 | 0.59/0.63 | +7.5¢ | +2.8¢ | −12.2¢ |
| Denver | 44–45 | 0.34/0.39 | 0.28/0.33 | −6.0¢ | −13.2¢ | −1.2¢ |
| SF | 60–61 | 0.10/0.14 | 0.037/0.067 | −6.8¢ | −11.3¢ | +2.2¢ |

- These gaps held across all 3 captures, so they are not snapshot noise.
- The direction is the same everywhere: **Polymarket puts more mass on the cooler bracket**, which matches the METAR-vs-CLI basis (Polymarket about 0.6 °F cooler).
- **Basis adjustment:** if each venue's mid is fair for its own settlement, the expected payoff of "buy Kalshi YES + Polymarket NO" on bracket B is 1 + p_K(B) − p_P(B), not 1. Under that assumption every apparently positive pair is negative:

| Pair | Locked-settlement net | Basis-adjusted EV |
|---|---|---|
| LAX 64–65 | +20.8¢ | **−3.2¢** |
| LAX 66–67 | +16.8¢ | **−5.7¢** |
| NYC 62–63 | +16.8¢ | **−5.2¢** |
| NYC 64–65 | +12.8¢ | **−5.7¢** |
| AUS 56–57 | +9.9¢ | **−5.6¢** |
| Range over all identical contested brackets | | **−1.9¢ to −7.2¢** |

- The historical disagreement rate shows the risk is real: LA 7 of 20 days, Austin 8 of 20, NYC 10 of 20. Each disagreement turns the "locked" $1 payoff into $0 or $2 depending on direction.
- At 100-share depth the locked-settlement nets shrink further (LAX 64–65: +19.9¢; NYC 62–63: +12.7¢).

## 5. Historical calibration (Polymarket price history vs Kalshi hourly candles, Dec 4–18)

- Polymarket price history now lives at `data-api.polymarket.com/v2/prices-history?token_id=…`; the old CLOB endpoint is retired. I pulled hourly history for 3,762 US tokens with 0 failures.
- Prices are each venue's own bracket prices, normalized to sum to 1. They are scored against each venue's **own** settlement at 06h and 10h local time.

| 5 cities with Kalshi candles (NYC, CHI, MIA, AUS, DEN), 75 city-days | 06h local | 10h local |
|---|---|---|
| Polymarket multi-bracket Brier (11 brackets) | 0.500 | 0.451 |
| Kalshi multi-bracket Brier (6 brackets) | 0.558 | 0.488 |
| Paired difference, Poly − Kalshi (mean ± SE) | −0.059 ± 0.042 | −0.037 ± 0.045 |
| Binary Brier on identical brackets, each vs own outcome (n=146) | Poly 0.1036 / Kalshi 0.1007 | Poly 0.0892 / Kalshi 0.0963 |
| Binary Brier, Polymarket price vs Kalshi outcome | 0.1139 | 0.1207 |
| Binary Brier, Kalshi price vs Polymarket outcome | 0.1382 | 0.1261 |
| Mean absolute probability gap on contested identical brackets | 14.5¢ | 13.8¢ |

- The multi-bracket Brier is not comparable across venues because Polymarket splits the same range into 11 brackets and Kalshi into 6.
- On identical brackets the two venues are equally calibrated, and the differences are within noise.
- Each venue predicts its **own** settlement better than the other's, which is more evidence that the prices differ because of basis, not because one venue is slower.
- Polymarket is **not** obviously less efficient than Kalshi.

## 6. Critical review / limitations

- The live comparison is **one morning snapshot** (3 captures over 5 minutes) of Dec 24 markets. Dec 25–26 Kalshi books were not on the tape yet, so there is no next-day comparison.
- The basis-adjusted EV assumes each venue's mid is calibrated to its own settlement. Section 5 supports that on average but does not prove it bracket by bracket. A real model of the joint (METAR max, CLI max) distribution could find spots where the basis is mispriced. That would be a basis trade, not arbitrage, and it needs METAR-based labels.
- Calibration covers 15 days × 5 cities. It cannot detect small efficiency differences.
- Volume units differ between venues (USDC vs contracts).
- No historical Polymarket L2 depth exists, so the depth comparison is live only.
- Settlement reconstruction used IEM METAR archives, which can differ slightly from what the Aviation Weather Center showed at resolution time.

## 7. What would change the verdict

- A joint METAR/CLI settlement model showing that Polymarket misprices the basis by more than spread + fees, tested out of sample on Dec 4–23 and later.
- International Polymarket °C cities have real volume and no Kalshi competitor. They are untested, need non-US station data, and sit outside our current pipeline.
- Polymarket rain/snow markets settle on CLI like Kalshi, but daily rain volume ($1–8k per event) is too thin to matter.

## Files

Scripts, copied from `data/track4_polymarket/`:
- `research/track4_pull_events.py`
- `research/track4_snapshot_poly.py`
- `research/track4_replay_kalshi_today.py`
- `research/track4_settlement_parity.py`
- `research/track4_live_cross_venue.py`
- `research/track4_liquidity_cross.py`
- `research/track4_pull_history.py`
- `research/track4_calibration_compare.py`

Small result JSON:
- `research/track4_settlement_parity_summary.json`
- `research/track4_basis_payoff_history.json`
- `research/track4_volume_compare.json`
- `research/track4_calibration_summary.json`

