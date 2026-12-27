# Post-KXHIGH pivot screen: 0¢-maker universe, ladder consistency, passive-maker candidates

Snapshot: Sun Dec 27, 2026, ~1:38 PM ET (fresh targeted pulls), plus the cached Fri Dec 25 ~9:21 AM ET full-universe scout.
Cost: $0 live capital, $0 BigQuery, $0 paid APIs. 29 public Kalshi REST requests (27 HTTP 200, 2 HTTP 429 that were retried and succeeded). Minimum gap between request starts 1.201 s. No edits to \`src/\` or the daemons. No KXHIGH data or tuning.

Script: \`research/post_kxhigh_pivot_screen.py\` (offline; reads \`data/nonweather_scout/\` and \`data/post_kxhigh_pivot/\`, writes \`data/post_kxhigh_pivot/screen_results.json\`). Raw snapshots are not committed.

Already falsified and not re-tested here: KXHIGH (sealed Dec 19–25 holdout), KXRAIN, Polymarket weather, KXNFLGAME pregame moneyline, KXEPLGAME pregame 3-way, KXBTCD hourly taker, KXNFLTD anytime-TD taker/model.

## 1. Tape and disk catch-up (context)

- Every closed day 2026-12-21 through 2026-12-26 under \`data/ws_l2_tape/\` was already \`.gz\`. The recorder compressed the Dec 26 files itself at 00:10 ET on Dec 27. \`compress_closed_ws_tape.py --dry-run\` found 0 candidates. Nothing was compressed in this pass, and today's 2026-12-27 files were not touched.
- All 12 closed \`.gz\` files pass \`gzip -t\`.
- Free disk on \`/System/Volumes/Data\`: 14,557,060 KiB (13.88 GiB) at 13:37 ET, 14,539,904 KiB (13.87 GiB) at 13:40 ET. The small drop is the live tape still being written.
- \`ws_recorder\` PID 52645: connected, 288/288 valid books, \`seq_gaps: 0\`, \`write_errors: 0\`, disk guard drops 0, \`disk_mode: normal\`, writing (today's tape ~499 MB and growing). 101 reconnects since Dec 21, mostly keepalive ping timeouts (22 on Dec 27). One discovery HTTP 429 at 13:12 ET, recovered.
- Daemon PIDs unchanged before and after: l2daemon 5445, obs_latency_logger 14816, wn3_00z_lag_logger 15325, ws_recorder 52645, compa_daemon 62756.

## 2. Fresh 0¢-maker screen (Dec 27, ~1:38 PM ET, pregame for the NFL 4 PM ET slate and all NBA games)

"Contested" = two-sided quote with mid between 10¢ and 90¢. \`quadratic\` means taker pays \`0.07·P·(1−P)\` and maker pays 0. Touch sizes are median contracts at the best bid / best ask on contested markets.

| Series | Fee | Open mkts | 24h contracts | Contested | Median contested spread | Share ≥3¢ | Median bid / ask touch | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---|
| KXNFLTD | 0¢ maker | 465 | 8,147,804 | 161 | 1¢ | 5% | 1,006 / 8,357 | Already NO-GO on model/taker |
| KXBTCD | 0¢ maker | 318 | 2,219,958 | 25 | 1¢ | 0% | 905 / 1,085 | Already NO-GO taker |
| KXNFLRECYDS | 0¢ maker | 1,222 | 1,415,594 | 888 | 2¢ | 35.5% | 50 / 286 | Widest liquid prop ladder |
| KXNFL1HSPREAD | 0¢ maker | 153 | 1,083,437 | 116 | 1¢ | 11.2% | 1,046 / 3,739 | Deep, tight |
| KXNFLRSHYDS | 0¢ maker | 529 | 1,055,687 | 379 | 1¢ | 24.8% | 312 / 924 | |
| KXNFLREC | 0¢ maker | 803 | 842,788 | 496 | 2¢ | 39.9% | 64 / 100 | |
| KXRT | 0¢ maker | 236 | 826,756 | 93 | 1¢ | 19.4% | 8,018 / 7,291 | Deepest non-sports 0¢-maker book |
| KXNFLPASSYDS | 0¢ maker | 188 | 468,099 | 124 | 1¢ | 8.9% | 328 / 3,041 | |
| KXAAAGASW | 0¢ maker | 25 | 368,776 | 0 | — | — | — | All volume at 1–3¢ or 98–99¢ tails |
| KXFEDDECISION | maker fees | 45 | 225,325 | 14 | 1.5¢ | 35.7% | 240 / 308 | Not 0¢ maker |
| KXETHD | 0¢ maker | 390 | 76,034 | 10 | 1¢ | 10% | 854 / 980 | Thin contested set |
| KXNBAPTS | 0¢ maker | 490 | 91,369 | 420 | 1¢ | 6.9% | 33 / 185 | Median bid touch ≈ $16 |
| KXNBAREB | 0¢ maker | 536 | 72,500 | 425 | 1¢ | 8.2% | 26 / 75 | |
| KXNBAAST | 0¢ maker | 402 | 72,181 | 302 | 1¢ | 6.6% | 43 / 266 | |
| KXNBAPRA | 0¢ maker | 350 | 37,441 | 349 | 1¢ | 11.7% | 28 / 110 | |
| KXNBA3PT | 0¢ maker | 501 | 33,117 | 375 | 1¢ | 5.6% | 24 / 55 | Median bid touch ≈ $8 |
| KXCPI | maker fees | 178 | 37,640 | 77 | 1¢ | 23.4% | 10,915 / 15,969 | Not 0¢ maker |
| KXXRPD / KXSOLD | 0¢ maker | 162 / 425 | 30,738 / 15,922 | 9 / 16 | 2¢ | 11% / 31% | ~500–700 | Small |
| KXPAYROLLS | maker fees | 13 | 261 | 9 | 4¢ | 66.7% | 101 / 24 | Dead today |
| KXINXU | 0¢ maker | 420 | 2,360 | 224 | 32¢ | 100% | 36 / 36 | Placeholder quotes |
| KXINX | 0¢ maker | 30 | 23 | 4 | 12.5¢ | 75% | 20 / 26 | Dead |
| KXNASDAQ100 / KXNASDAQ100U | 0¢ maker | 30 / ≥1,000 | 0 / 21 | 6 / 206 | 16¢ / 34¢ | 100% | — | Dead |
| KXINXAB | 0¢ maker | 0 | 0 | 0 | — | — | — | No open markets |

The cached Dec 25 universe had 3,327 series with \`fee_type = quadratic\` and open markets. Outside sports, crypto and KXRT, the 0¢-maker leaders were small: KXGTA6UNITS 210k (3 contested), KXAAAGASW 206k (tails), presidential futures (no contested quotes), KXDIESELMON 41k. Mentions series top out around 350 contracts/day with 8¢ median spreads. Financials index series are 0¢ maker but effectively untraded on this snapshot.

Spread caveat: the 2¢ median on KXNFLRECYDS/KXNFLREC is inflated by stale placeholder quotes. Restricted to contested markets with ≥1,000 contracts of 24h volume, the median spread is 1¢ on both (230 and 118 markets), and 27.8% / 19.5% of those are still ≥3¢ wide. One top-volume example, \`KXNFLRECYDS-26DEC27NENYJ-NYJMTAYLOR85-20\`, showed 0.19 / 0.85 with 7 and 10 contracts at the touch. Wide quotes on props are often empty books, not free spread.

## 3. Ladder monotonicity and structural checks

Rule: within one threshold ladder (same event and player, or same event for crypto/CPI/RT/index), a lower threshold is weakly easier, so P(lower) ≥ P(higher). An executable violation is bid(higher) > ask(lower): buy YES on the easier strike, sell YES on the harder strike, locked profit = bid(higher) − ask(lower). Range events were checked for sum of YES asks < 1 or sum of YES bids > 1. Top of book only, from the market listing.

| Series | Ladders (≥2 strikes) | Ordered pairs | Executable violations | Mid inversions |
|---|---:|---:|---:|---:|
| KXNBAPTS | 135 | 672 | 0 | 0 |
| KXNBAREB | 130 | 867 | 0 | 0 |
| KXNBAAST | 108 | 573 | 0 | 0 |
| KXNBA3PT | 100 | 1,009 | 0 | 0 |
| KXNBAPRA | 112 | 381 | 0 | 0 |
| KXNFLTD | 172 | 304 | 0 | 0 |
| KXNFLRECYDS | 121 | 5,866 | 0 | 45 |
| KXNFLREC | 120 | 2,539 | 0 | 47 |
| KXNFLRSHYDS | 57 | 2,340 | 0 | 7 |
| KXNFLPASSYDS | 20 | 793 | 0 | 2 |
| KXNFL1HSPREAD | 20 | 515 | 0 | 3 |
| KXRT | 17 | 1,606 | 0 | 3 |
| KXBTCD | 3 | 21,963 | 0 | 0 |
| KXETHD | 3 | 46,855 | 0 | 0 |
| KXSOLD / KXXRPD | 3 / 3 | 48,850 / 4,561 | 0 | 0 |
| KXCPI | 24 | 653 | 0 | 0 |
| KXINXU | 7 | 12,390 | 0 | 22 |
| KXNASDAQ100U (first 1,000 markets) | 3 | 179,500 | 0 | 158 |

No crossed books (bid ≥ ask) in any screened series.

The mid inversions are not tradable. On KXNFLRECYDS, 0 of 45 inversions had both legs at ≤3¢ spread with both legs traded; the inversions come from one-sided placeholder quotes, e.g. Breece Hall 6+ at 0.01/0.18 vs 7+ at 0.02/0.64, both with zero volume. KXINXU/KXNASDAQ100U inversions are 30¢+ placeholder spreads. The KXRT inversions are real tight books but only tie: e.g. \`KXRT-LOR-70\` 0.06/0.07 vs \`KXRT-LOR-75\` 0.07/0.08, so bid(higher) equals ask(lower) and the locked amount is 0¢ before any cost.

Range events: KXBTC sum of asks 1.30–2.83 and sum of bids 0.76–0.92; KXINX asks 3.02 / bids 0.40; KXNASDAQ100 asks 3.43 / bids 0.34. No buy-all or sell-all lock. KXFEDDECISION (maker fees) categorical sums: asks 1.01–1.11, bids 0.88–1.00. No lock.

Conclusion: no structural arbitrage on live top-of-book in the screened 0¢-maker ladders. Cross-strike consistency is enforced by the makers.

## 4. Passive 0¢-maker read

What a passive quote can earn is bounded by the spread it captures, and it is paid for with adverse selection (fills arrive when news moves against the resting order: inactives, scratches, late lineup news, and scalar fair-price settlements for players who never play).

- Volume-weighted half-spread on contested markets: KXNFLRECYDS 2.82¢ (includes placeholder-wide books), KXNFLREC 1.35¢, KXRT 1.27¢, KXNFLRSHYDS 1.16¢, KXNFL1HSPREAD 0.87¢, KXNBAPTS 0.69¢, KXBTCD 0.50¢, KXNFLTD 0.56¢.
- Median dollars at the best bid on contested markets: KXRT ≈ $2,829, KXNFL1HSPREAD ≈ $322, KXNFLTD ≈ $193, KXNFLPASSYDS ≈ $109, KXNFLRSHYDS ≈ $75, KXNFLREC ≈ $25, KXNFLRECYDS ≈ $21, KXNBAPTS ≈ $16, KXNBA3PT ≈ $8. Share of contested markets with bid touch under $20: KXNBAPTS 60%, KXNBA3PT 70%, KXNFLRECYDS 49%, KXRT 23%.
- So the NBA props are 1¢ wide with tiny bid depth. There is little spread to capture and little size. The NFL receiving props have more width on a minority of liquid strikes, but the bid side is ~$20–25 deep. KXRT has depth but a 1–2¢ spread.

Nothing here shows passive making is profitable. It shows where the spread and depth exist. Whether maker fills are adversely selected can only be answered with trade-level or candle-level history, which is the next test.

Earlier maker numbers in the KXNFLTD and KXBTCD reports were upper bounds that assumed every resting order fills and ignored adverse selection. They were not evidence of maker edge, and they are not reused as evidence here.

## 5. External anchors for non-weather series

| Series | Settlement source | Free external anchor | Fit |
|---|---|---|---|
| KXNFLRECYDS / KXNFLREC / KXNFLRSHYDS / KXNFLPASSYDS | Official NFL stats | nflverse \`stats_player_week\` (already cached for 2025/2026), nflverse closing lines | Clean for outcomes; sportsbook prop lines have no free historical archive |
| KXNBAPTS and other NBA props | Official NBA stats | Free NBA box scores (stats.nba.com / nba_api) | Clean for outcomes |
| KXRT | Tomatometer strictly above strike, Monday after wide release 10:00 AM ET | Public Rotten Tomatoes score pages over time | Clean rule, but the score path must be logged forward or scraped historically |
| KXETHD / KXSOLD / KXXRPD | CF Benchmarks RTI, 60-second average before expiry | Coinbase/other public exchange candles | Close but not identical index; KXBTCD hourly taker already NO-GO |
| KXAAAGASW | AAA national average | AAA daily published price | Clean, but the market is decided and quoted at the tails by the time it trades |
| KXCPI / KXFEDDECISION | BLS CPI; FOMC decision | Cleveland Fed inflation nowcast; CME FedWatch | Maker fees, ~12 CPI prints and 8 meetings a year |

## 6. Ranked next $0 falsification tests (parallel)

1. **NFL receiving props passive-maker and calibration test: \`KXNFLRECYDS\`, \`KXNFLREC\` (add \`KXNFLRSHYDS\`).** Largest untested 0¢-maker props by volume (1.42M, 0.84M, 1.06M contracts/day today). Hypothesis: pregame prices are miscalibrated by threshold or price bucket, or passive quotes at the touch earn positive realized spread after adverse selection. Design: pull settled markets for the 2026 season and hourly candles; take the last quote at or before T−30m and T−2h; score calibration by price bucket and threshold; compute taker PnL net of fee and a maker upper bound (fill at own quote, hold to settlement); then discount the maker bound using trades/candles that move through the quote. Compare with a walk-forward nflverse receiving-yards/receptions model and a market-offset blend, as in the KXNFLTD test. Kill if the model does not beat the mid on log loss and the maker bound CI includes zero. Free data: Kalshi public historical tier, nflverse.
2. **NBA props fair value: \`KXNBAPTS\`, \`KXNBAREB\`, \`KXNBAAST\`.** Explicitly left open by the props audit. Hypothesis: a minutes-aware box-score model beats the pregame Kalshi mid. Design as above, pregame quotes only, exclude scalar settlements. Kill if blend vs mid ΔLL CI is ≥ 0. Free data: Kalshi candles, nba_api box scores and minutes. Caution: median bid touch ≈ $16, so even a real edge has tiny capacity.
3. **Rotten Tomatoes \`KXRT\` score-path test.** Largest non-sports 0¢-maker series (827k contracts/day, ~$2.8k median bid touch). Hypothesis: the public Tomatometer trajectory before the Monday 10 AM ET cutoff moves ahead of the Kalshi price, or the price is miscalibrated near the strike. Design: settled KXRT events with candles, joined to RT score history where it can be recovered; otherwise start a forward log of RT scores and Kalshi quotes. Kill if the score path adds nothing beyond the mid. Free data: Kalshi candles, public RT pages.

## 7. What to skip

- **Cross-strike arbitrage.** Zero executable violations across ~300k ordered pairs. Do not spend more pulls on ladder arbs from top-of-book snapshots.
- **Index series (\`KXINX\`, \`KXINXU\`, \`KXNASDAQ100\`, \`KXNASDAQ100U\`).** 0–2.4k contracts/day and 12–34¢ placeholder spreads. Wide quotes here are absence of makers, not opportunity.
- **Macro (\`KXCPI\`, \`KXFEDDECISION\`, \`KXPAYROLLS\`).** Maker fees, and too few independent releases per year to prove an edge.
- **\`KXAAAGASW\`.** Big contract count, but zero contested markets; everything trades at the tails.
- **Mentions, long-tail financials, entertainment rankings.** Hundreds of contracts a day or 18–38¢ spreads.
- **NBA props as a capacity play.** Even if test 2 finds a signal, ~$16 at the bid touch caps it.
- **Treating wide prop spreads as maker income.** Most ≥5¢ prop spreads are untraded placeholder quotes.
- **Re-running KXBTCD-style hourly crypto taker tests on ETH/SOL/XRP.** Same structure as a NO-GO, with far less volume.

## 8. Open questions

- Are maker fills on NFL receiving props adversely selected? Needs trade prints or candle paths through the quote, not snapshots.
- Does the settled history for yardage props go back far enough for walk-forward evaluation? The props audit found KXNFLTD settled history from Nov 5.
- Can historical Rotten Tomatoes score paths be recovered for free, or only logged forward?
- One snapshot on a Sunday afternoon; weekday liquidity on NBA props and weekend liquidity on index series may differ.
