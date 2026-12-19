# Probe 1 — Kalshi Weather API & NWS CLI Settlement Oracle

Run: 2026-12-19 (ET), off-Mac box. Script: probe.py (rerun: python3 probe.py, ~4.5 min). All raw payloads in evidence/.

## DECISION

- Use Kalshi public REST (https://api.elections.kalshi.com/trade-api/v2) unauthenticated for all market data: series, markets, events, /historical/cutoff, /historical/markets, /historical/markets/{ticker}/candlesticks, /historical/trades, orderbook. No API key needed. Only user-scoped /historical/fills and /historical/orders return 401.
- Use historical candlesticks (they carry yes_bid and yes_ask OHLC at 1m/60m/1440m back to the first NYC/CHI markets in Aug 2021) as the quote source for spread-crossing P&L. Trades are supplementary (prints + taker side only).
- Fees: taker fee = round_up(0.07 * C * P * (1-P)) to a centicent; maker fee = 0 on weather series (fee_type "quadratic", fee_multiplier 1; maker default multiplier 0). No settlement fee.
- Settlement label: parse the integer settled value from Kalshi expiration_value when numeric; otherwise derive from the winning bracket. Cross-check against the first post-LST-midnight (non-preliminary) NWS CLI report for the CLI PIL named in rules_primary. Do NOT use IEM json/cli.py as the oracle: it stores later revisions on some days.
- Oracle gate result: NOT a clean 100%. 9,535 / 9,545 comparable settled event-days (99.90%) equal the first final CLI. 5 event-days match a later CLI revision issued before Kalshi settled. 5 event-days disagree with every CLI version (4 of them by 1°F but inside the same 2°F bracket; 1 changes the bracket: KXHIGHTHOU-26DEC04). Treat these 10 as labelled exceptions, not parser bugs (details below).

## OBSERVED_FACTS

Auth (evidence/auth_checks.json), no auth headers sent:
- 200: GET /series?category=Climate and Weather; /series/KXHIGHNY; /markets?series_ticker=KXHIGHNY; /events?series_ticker=KXHIGHNY; /historical/cutoff; /historical/markets?series_ticker=KXHIGHNY; /historical/markets/{ticker}; /historical/markets/{ticker}/candlesticks; /historical/trades?ticker=; /markets/{ticker}; /series/{s}/markets/{ticker}/candlesticks; /markets/trades?ticker=; /markets/{ticker}/orderbook; /series/fee_changes?show_historical=true.
- 401 token_authentication_failure: GET /historical/fills, GET /historical/orders (user-scoped).

Historical partition (evidence/historical_cutoff.json), as of 2026-12-19:
- market_settled_ts = 2026-10-24T00:00:00Z; trades_created_ts = 2026-10-24T00:00:00Z; orders_updated_ts = 2026-12-05T00:00:00Z.
- Markets settled before the cutoff are served by /historical/markets; there is overlap around the cutoff (e.g. KXHIGHLAX-26OCT22 settled 2026-10-27 is still on the live /markets endpoint). Query both tiers and dedupe by ticker.
- Docs: docs/getting_started_historical_data.md, docs/openapi.yaml.

Historical depth (evidence/series_depth.json), settled event-days, first → last (last = 2026-12-18 unless noted):
- KXHIGHNY 1,957 days from 2021-08-06; KXHIGHCHI 1,945 from 2021-08-19; KXHIGHMIA 1,317 and KXHIGHAUS 1,314 from 2023-05-11; KXHIGHDEN and KXHIGHPHIL 759 from 2024-11-20; KXHIGHLAX 712 from 2025-01-05 (last 2026-12-17).
- 2026 launches: KXHIGHTDC, KXHIGHTSEA, KXHIGHTSFO, KXHIGHTLV, KXHIGHTNOLA from 2026-01-14; KXHIGHTATL, KXHIGHTBOS, KXHIGHTPHX, KXHIGHTMIN from 2026-02-04/05; KXHIGHTDAL, KXHIGHTHOU, KXHIGHTSATX, KXHIGHTOKC from 2026-02-11; KXHIGHTSAN from 2026-08-19; KXHIGHTEWR, KXHIGHTTTN from 2026-08-26.
- Legacy tickers: pre-late-2024 events use HIGHNY-..., HIGHCHI-... (MIA/AUS early tickers look like HIGHMIA--23MAY11). Old events can have 1–5 markets with threshold-only strikes; the 6-market bracket structure (2 tails + 4 between) is standard later.
- Candles/trades exist from the earliest settled market of each series (evidence/candles_trades_depth.csv: earliest, mid, latest-historical-tier and latest-settled picks per series, all HTTP 200 with candles).

Bid/ask vs trade-only:
- Historical candlesticks include yes_bid{open,high,low,close} and yes_ask{open,high,low,close} plus price{open,high,low,close,mean,previous}. 100% of returned 60m and 1m candles in every sampled market had bid/ask, including HIGHNY-21AUG06 and HIGHCHI-21AUG19. So historical bid/ask is available, not trade-only.
- Field naming differs by tier: historical candlesticks use open_interest, volume, close; live candlesticks use open_interest_fp, volume_fp, close_dollars.
- Trades (historical and live) fields: trade_id, ticker, created_time, yes_price_dollars, no_price_dollars, count_fp, taker_side, taker_book_side, taker_outcome_side, is_block_trade. No quotes.
- Live orderbook returns bids only: orderbook_fp.yes_dollars and no_dollars; best yes ask = 1 - best no bid.

Fees (evidence/fee_evidence.json, evidence/kalshi-fee-schedule.txt):
- Official schedule (kalshi.com/docs/kalshi-fee-schedule.pdf, "Last updated and effective: July 7, 2026"): taker fees = round up(M x 0.07 x C x P x (1-P)); maker fees = round up(M x 0.0175 x C x P x (1-P)), maker M default 0; round up = fee + positionCost rounded to a centicent. Settlement fee: none.
- Every high-temp series returns fee_type "quadratic", fee_multiplier 1. /series/fee_changes?show_historical=true: 125 rows, none for any HIGH series. No HIGH/temperature series appears in the schedule's Non-Standard Fees table.
- Direct curl of the PDF from the box got HTTP 429; the text was retrieved via a separate web fetch of the same official URL and saved.

Station map and settlement rules (evidence/station_to_ticker_map.json, evidence/contract_terms_GLOBALTEMPERATURE.txt):
- rules_primary names the CLI PIL, e.g. "maximum temperature recorded at New York City (CLINYC) ... according to The Weather Company".
- Series: PIL → CLI station name (WFO), IEM id: KXHIGHNY CLINYC Central Park (OKX) KNYC; KXHIGHCHI CLIMDW Chicago-Midway (LOT) KMDW; KXHIGHMIA CLIMIA Miami (MFL) KMIA; KXHIGHAUS CLIAUS Austin Bergstrom (EWX) KAUS; KXHIGHLAX CLILAX LAX (LOX) KLAX; KXHIGHDEN CLIDEN Denver (BOU) KDEN; KXHIGHPHIL CLIPHL Philadelphia (PHI) KPHL; KXHIGHTATL CLIATL Atlanta (FFC) KATL; KXHIGHTBOS CLIBOS Boston (BOX) KBOS; KXHIGHTDC CLIDCA Washington National (LWX) KDCA; KXHIGHTDAL CLIDFW DFW (FWD) KDFW; KXHIGHTHOU CLIHOU Houston/Hobby (HGX) KHOU; KXHIGHTSEA CLISEA Seattle-Tacoma (SEW) KSEA; KXHIGHTSFO CLISFO SFO (MTR) KSFO; KXHIGHTPHX CLIPHX Phoenix (PSR) KPHX; KXHIGHTLV CLILAS Las Vegas (VEF) KLAS; KXHIGHTMIN CLIMSP Twin Cities (MPX) KMSP; KXHIGHTSATX CLISAT San Antonio (EWX) KSAT; KXHIGHTOKC CLIOKC Oklahoma City (OUN) KOKC; KXHIGHTNOLA CLIMSY New Orleans (LIX) KMSY; KXHIGHTSAN CLISAN San Diego (SGX) KSAN; KXHIGHTEWR CLIEWR Newark (OKX) KEWR; KXHIGHTTTN CLITTN Trenton (PHI) KTTN.
- Chicago settles on Midway (CLIMDW), not O'Hare. Houston settles on Hobby (CLIHOU).
- Source agency changed: series settlement_sources now = "The Weather Company" (https://weather.com/kalshi); contract terms GLOBALTEMPERATURE list Source Agencies in order TWC, NWS, .... Terms: "Only the first official non-preliminary report published by the Source Agencies that includes the relevant data will be used"; "Revisions to the Underlying made after Expiration will not be accounted for"; revisions allowed only if the Exchange judges the initial non-preliminary publication materially erroneous. Older Houston series (KXHIGHHOU, historical) cite the NWS Daily Climate Report directly.
- CLI text labels observation times "(LST)". Market close_time is not a stable proxy for the climate-day end: it changed regime in 2026 (e.g. KXHIGHNY close 05:00Z for Aug 14–Sep 30 events, 06:00Z for Nov 1–Dec 10, 04:59Z from Dec 11). Derive the climate day from the event ticker date, and the day window from LST (00:00–23:59 LST; during DST that is 01:00–00:59 local clock).

Settlement oracle (evidence/settlement_oracle_crosscheck.csv/.json, evidence/settlement_oracle_exceptions.csv, evidence/cli_products_index.csv, evidence/cli_raw/<PIL>/):
- Scope: all 9,569 settled event-days across 23 US daily-high series, climate dates 2025-01-01 → 2026-12-18 (8,262 from historical tier, 1,307 from live tier). Far more than the required 100.
- CLI versions: every AFOS CLI product per PIL from IEM (cgi-bin/afos/retrieve.py fmt=zip), raw text saved. A product is "preliminary" if transmitted before 00:00 LST ending the climate day; otherwise "final". (Text flags are unreliable: e.g. CLIPHL 2025-05-14 21:29Z is an afternoon product without "VALID TODAY"; CLIAUS 2025-07-14 06:20Z says "VALID TODAY AS OF 0100 AM" but is post-midnight.) Transmission time = WMO header DDHHMM (UTC), anchored to the IEM filename timestamp. Duplicate zip entries with identical text removed; corrections sharing a filename (e.g. CLILAX 202610230848 vs 232344) kept as separate versions.
- CLI MAXIMUM parser accepts record flags ("92R").
- Status counts:
  - MATCH_FIRST_FINAL_CLI: 9,073 (numeric expiration_value equals first final CLI MAXIMUM)
  - BRACKET_ONLY_MATCH_FIRST_FINAL_CLI: 462 (expiration_value empty on 464 event-days, mostly Nov 2025–Jan 2026, or a bracket label; winning bracket contains first final CLI)
  - NO_CLI_FINAL_IN_IEM_ARCHIVE: 19 (IEM AFOS gap, or final CLI MAXIMUM = MM)
  - SCALAR_SETTLEMENT: 5 (KXHIGHTDC-26FEB02/26FEB05/26FEB24, KXHIGHMIA-26APR11, KXHIGHTSAN-26NOV17; CLI MM or missing final)
  - MATCH_CLI_REVISION_ISSUED_BEFORE_SETTLEMENT: 4 — KXHIGHNY-25DEC03 (first final 40 at 06:33Z, reissue 41 at 14:21Z, Kalshi 41); KXHIGHTNOLA-26MAY19 (87 at 07:33Z, CCA 88 at 07:38Z, Kalshi 88); KXHIGHTMIN-26OCT27 (61, reissue 56 on 10-30, Kalshi 56); KXHIGHMIA-26DEC15 (83 at 09:23Z, 79 at 09:40Z, Kalshi 79).
  - BRACKET_ONLY_MATCH_LATER_CLI_REVISION: 1 — KXHIGHLAX-26OCT22 (first final 72 at 08:48Z, reissue 71 at 23:44Z, settled 10-27 to "70° to 71°").
  - MISMATCH_KALSHI_EQUALS_PRELIMINARY_CLI: 2 — KXHIGHPHIL-25DEC26 (prelim 32, final 33 at 11:59 PM, Kalshi 32); KXHIGHCHI-26JAN04 (prelim 33, 34 in an 11:18 AM next-day reissue; the usual ~00:30 CST final is absent from IEM; Kalshi settled 16:19Z before the reissue). Both stay inside the winning 2°F bracket.
  - MISMATCH_UNEXPLAINED: 3 — KXHIGHDEN-25JUN20 (Kalshi 98, CLI 99R, same bracket); KXHIGHLAX-25JUL04 (Kalshi 73, CLI 74, DSM 74, CF6 74, same bracket [73,74]); KXHIGHTHOU-26DEC04 (Kalshi 86, CLI 88R, CF6 shows 86; bracket differs: settled [85,86]; settled 8 days late).
- Summary: 9,535 / 9,545 comparable = 99.90% match first final CLI. 9,540 / 9,545 match some CLI version available before settlement. Winning bracket agrees with first final CLI on 9,539 event-days; differs on 6 (the 5 revision cases + HOU 26DEC04).
- Counterexample to "Kalshi always follows later revisions": KXHIGHMIA-26AUG29 first final 90 at 08:24Z, reissue 85 at 09:10Z, Kalshi settled 90 at 12:00Z. KXHIGHLAX-26JAN04 first final 63, CCA 62 on 01-06, Kalshi 63.
- IEM json/cli.py differs from the first final CLI on 7 event-days (stores later revision or reissue): NY 25DEC03, LAX 26JAN04, NOLA 26MAY19, MIA 26AUG29, LAX 26OCT22, MIN 26OCT27, MIA 26DEC15.
- Settlement lag after LST day end: median 6.34 h, p90 9.36 h, p99 12.4 h, max 206 h; 35 event-days > 24 h, 21 > 36 h.

## REJECTED

- Paid odds/history APIs: not needed; all required Kalshi market, candle, trade data is free and unauthenticated.
- IEM json/cli.py as the settlement oracle: stores later CLI revisions/reissues on at least 7 event-days; use raw AFOS CLI texts with transmission timestamps instead.
- Trades-only + modeled spread for historical P&L: unnecessary, because historical candlesticks carry yes_bid/yes_ask OHLC back to 2021.
- Classifying preliminary CLI by the "VALID TODAY AS OF" text alone: misses afternoon products lacking the line and misflags post-midnight "VALID TODAY AS OF 0100 AM" products. Use transmission time vs LST day end.
- Hard 100/100 gate on "equals first final CLI" without exception handling: fails on ~0.1% of days due to pre-settlement CLI revisions, IEM archive gaps, MM values, scalar settlements, and 5 unexplained disagreements.

## UNVERIFIED_RISKS

- [UNVERIFIED] Why Kalshi differs from every NWS CLI version on DEN 25JUN20, LAX 25JUL04, HOU 26DEC04, PHL 25DEC26, CHI 26JAN04. Hypothesis: The Weather Company value differed from NWS CLI, or Kalshi used another NWS product (HOU CF6 shows 86 = Kalshi). Historical weather.com/kalshi values were not retrievable by script.
- [UNVERIFIED] Whether the 1-minute candlestick yes_bid/yes_ask are end-of-minute snapshots or extremes within the minute beyond OHLC semantics; depth is not in candles.
- [UNVERIFIED] Whether candlestick bid/ask OHLC has gaps or stale values in illiquid brackets; only presence was checked.
- [UNVERIFIED] Fee schedule for dates before July 7, 2026 (only current schedule checked); no HIGH series fee changes found in /series/fee_changes.
- [UNVERIFIED] IEM AFOS archive completeness: 19 event-days lack a numeric final CLI in IEM; NWS may have issued them.
- [UNVERIFIED] Scalar settlement payouts (settlement_value_dollars 0.99/0.01) — cause and exact rule not established.
- [UNVERIFIED] Non-US KXHIGH* series (°C, other national services) not audited.

## SCHEMA_CONTRACT

- kalshi_market: ticker, event_ticker, series_ticker (strip KX prefix variants; legacy HIGHNY-*), climate_date (from event ticker suffix YYMONDD), strike_type {between, greater, less} (legacy may be null → parse yes_sub_title), floor_strike, cap_strike, result {yes, no, scalar}, settlement_value_dollars, expiration_value (string; numeric, empty, or bracket label), settlement_ts, close_time, rules_primary, status, source_tier {live, historical}.
- settlement_label: settled_high_f INT NULL; label_source {expiration_value, winning_bracket, scalar, missing}; winning bracket bounds derived from the single result=yes market.
- kalshi_candle: market_ticker, end_period_ts, period_interval {1, 60, 1440}, yes_bid_{open,high,low,close}, yes_ask_{open,high,low,close}, price_{open,high,low,close,mean}, volume, open_interest; normalize historical vs live field names (_fp / _dollars). Invariant: yes_bid_close <= yes_ask_close where both present.
- kalshi_trade: trade_id, ticker, created_time, yes_price_dollars, no_price_dollars, count_fp, taker_side, is_block_trade.
- cli_product: pil, station_iem_id, summary_date, transmitted_utc, wmo_bbb, corrected_flag, is_preliminary (= transmitted_utc < LST day end), maximum_f INT NULL (MM → NULL), raw_text_path. Invariant: keep every version; never overwrite with a later revision.
- settlement_crosscheck: event_ticker, cli_first_final_high, cli_versions[], kalshi_settled_high, status enum as above, settle_lag_h.
- Routing invariant: read /historical/cutoff per run; query both tiers for markets/candles/trades around cutoff and dedupe by ticker/trade_id.
- Fee invariant: taker_fee = ceil_centicent(0.07 * C * P * (1-P)); maker_fee = 0 for fee_type "quadratic".
- Oracle gate: require settled label reproducible from CLI versions; auto-pass exact first-final matches; route revision/mismatch/missing/scalar cases to an exceptions table for manual review instead of silently dropping or failing.
