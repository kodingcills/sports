# Track 2 final free-feed verdict: live first_seen_utc vs the Dec 24 WS L2 tape

Written 2026-12-25 (ET). **Verdict: NO-GO for free-feed Track 2.**

$0 BigQuery, zero Kalshi REST calls, $0 live capital. No `src/` edits; the three live daemons (`5445`, `62756`,
`52645`) and the latency logger (`14816`) were not touched. Track 2 is model-free and is not the `d0_00z_rev`
holdout; no `d0_00z_rev` prediction or outcome after 2026-12-18 was read.

Scripts: `research/track2_leadlag/extract_tape_dec24.py` (Dec 23 tail + Dec 24 compact tape -> TOB arrays),
`research/track2_leadlag/live_latency_verdict.py` (latency distributions, crossings, book states),
`research/track2_leadlag/live_latency_earliest_feed.py` (earliest free feed per distinct crossing).
Outputs are gitignored under `data/spl78/`.

## 1. Logger status

`obs_latency_logger.py` PID **14816** is still running (started 2026-12-24 12:04:12 ET, 21.4 h elapsed, no restart).
Rows: 8,879 total across `2026-12-24.jsonl.gz` + `2026-12-25.jsonl`; 785 startup backfill excluded;
**8,094 post-startup** rows, first_seen 2026-12-24 17:06:24 UTC to 2026-12-25 14:26:03 UTC (**21.33 h**).

## 2. Publication lag, post-startup rows (seconds; linear-interpolated percentiles)

NWS observation rows carry no raw METAR text, so `nws_metar` never sets `is_speci`. Its SPECI split below is
recovered by matching `(station, valid_ts_utc)` to AviationWeather SPECI rows (all 650 `nws_metar` rows match an
AviationWeather row).

| feed | n | stations | min | p10 | p25 | median | p75 | p90 | max | median (min) | share <= 60 s | share <= 180 s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `aw_metar` routine METAR | 504 | 24 | 68.5 | 147.5 | 162.2 | **175.6** | 192.3 | 220.0 | 349.2 | 2.93 | 0.0% | 55.8% |
| `aw_metar` SPECI | 196 | 15 | 68.5 | 123.7 | 152.4 | **169.6** | 193.1 | 210.7 | 574.4 | 2.83 | 0.0% | 65.8% |
| `iem_hfmetar` (5-min) | 5,112 | 23 | 696.6 | 741.3 | 1,034.3 | **1,333.3** | 1,631.5 | 1,908.1 | 3,908.6 | 22.22 | 0.0% | 0.0% |
| `nws_hfm` (5-min) | 1,669 | 23 | 646.0 | 1,079.0 | 1,219.5 | **1,429.9** | 1,636.4 | 1,851.8 | 4,697.8 | 23.83 | 0.0% | 0.0% |
| `nws_metar` routine | 428 | 24 | 1,386.7 | 1,885.3 | 2,157.9 | **2,421.0** | 3,168.1 | 3,663.8 | 4,379.8 | 40.35 | 0.0% | 0.0% |
| `nws_metar` SPECI | 185 | 15 | 1,273.8 | 1,625.8 | 1,866.5 | **2,277.7** | 2,746.5 | 3,440.9 | 4,340.4 | 37.96 | 0.0% | 0.0% |

- **Not one post-startup observation on any free feed arrived within 60 s of its valid time.** The fastest single
  arrival on the fastest feed (AviationWeather) was 68.5 s; only 2.8% of AW routine METARs and 9.7% of AW SPECIs
  arrived within 120 s.
- AviationWeather server receipt lag (`aw_receipt_utc - valid`): routine median 159.0 s (p90 193.4),
  SPECI median 154.4 s (p90 191.2). Our 20 s poll adds a median 14.2 s / 14.6 s. So the lag is upstream, not our polling.
- Routine METAR and SPECI on AviationWeather have essentially the same latency (median 2.9 vs 2.8 min).
- By LST day the distributions are stable (AW routine median 180.3 s on Dec 24 vs 173.0 s on Dec 25;
  AW SPECI 169.3 vs 170.0 s).

## 3. Dec 24 new-running-high crossings of contested brackets

Running highs were recomputed in valid-time order per source/station/LST day (the logger flags in arrival order;
282 of 286 recomputed post-startup Dec 24 new running highs carry the logger flag). 286 post-startup new running
highs on LST day 2026-12-24 produced 90 bracket crossings (a bracket killed -> buy NO, or upper tail locked -> buy YES),
of which **24 crossing rows were contested** (YES mid 5-95c 60 s before valid time). Those 24 rows are
**13 distinct station-bracket events**: AUS T54, BOS B60.5, DEN B42.5, HOU B49.5, LAS T46, LAX B64.5, MIA B85.5,
MSY B50.5, NYC B62.5, PHL B65.5, SAT B55.5, SFO T56, TTN B64.5. All 13 were "buy NO" on a killed bracket.

SEA and MSP reached their Dec 24 daily max before the logger started (15:05 UTC and 16:10 UTC), so they cannot
contribute post-startup events.

Settlement label: the Dec 24 bracket whose YES bid ended the ET day at >= 95c on the tape. SFO's climate day ends
03:00 ET Dec 25; the Dec 25 tape shows SFO Dec 24 settling in B56.5, so buying NO on SFO T56 won. 12 of 13 events
won for NO; **MSY B50.5 lost** (the 5-min HFMETAR read 52 F, the bracket 50-51 F settled YES: obs overshoot).

### 3a. Book state at valid time, valid+60 s, and exact first_seen_utc (contested rows)

Entry = price paid for NO (100 - YES bid). "Gone" = no YES bid, so no NO touch to lift. PnL is hold-to-settlement,
net of taker fee ceil(0.07 p (1-p)) cents, per contract. Times ET.

| feed | event | valid | lag s | mid -60s | at valid: bid/ask, spread, NO entry, touch | at +60 s: NO entry, touch, PnL | at first_seen: bid/ask, NO entry, touch | fav-mid move valid -> first_seen | PnL at valid | PnL at first_seen |
|---|---|---|---|---|---|---|---|---|---|---|
| AW SPECI | NYC B62.5 | 14:21:00 | 174.7 | 31.5 | 26/29, 3c, 74, 1 | 72, 1, +26.0 | none/1, gone, 0 | +27.0c | +24.0 | no fill |
| AW routine | PHL B65.5 | 13:54:00 | 289.2 | 26.0 | 23/35, 12c, 77, 3 | 77, 3, +21.0 | none/1, gone, 0 | +28.5c | +21.0 | no fill |
| AW routine | LAS T46 | 15:56:00 | 196.6 | 15.0 | 11/19, 8c, 89, 17 | gone | none/1, gone, 0 | +14.5c | +10.0 | no fill |
| AW routine | SFO T56 | 18:56:00 | 212.1 | 43.0 | 42/46, 4c, 58, 5 | gone | none/1, gone, 0 | +43.5c | +40.0 | no fill |
| IEM hf5 | AUS T54 | 15:40:00 | 1,345.1 | 28.5 | 22/30, 8c, 78, 0.53 | 81, 0.43, +17.0 | 16/27, 84, 2.0 | +4.5c | +20.0 | **+15.0** |
| IEM hf5 | MSY B50.5 | 15:00:00 | 1,938.8 | 87.5 | 73/92, 19c, 27, 1 | 25, 1, -27.0 | 40/41, 60, 2.98 | +42.0c | -29.0 | **-62.0** |
| IEM hf5 | SAT B55.5 | 16:05:00 | 1,601.1 | 46.5 | 43/50, 7c, 57, 3 | 96, 13.5, +3.0 | none/1, gone, 0 | +46.0c | +41.0 | no fill |
| IEM hf5 | BOS B60.5 | 18:25:00 | 1,017.0 | 8.0 | 2/7, 5c, 98, 28 | gone | none/1, gone, 0 | +4.0c | +1.0 | no fill |
| IEM hf5 | DEN B42.5 | 15:45:00 | 1,045.1 | 11.0 | 7/14, 7c, 93, 0.01 | gone | none/1, gone, 0 | +10.0c | +6.0 | no fill |
| IEM hf5 | LAX B64.5 | 16:05:00 | 1,601.1 | 15.0 | none/1, gone | gone | gone | 0.0c (already dead) | no fill | no fill |
| IEM hf5 | HOU B49.5 | 16:05:00 | 1,601.1 | 11.5 | none/1, gone | gone | gone | 0.0c (already dead) | no fill | no fill |
| IEM hf5 | TTN B64.5 | 12:50:00 | 713.0 | 45.0 | none/1, gone | gone | gone | 0.0c (already dead) | no fill | no fill |
| IEM hf5 | MIA B85.5 | 12:40:00 | 1,313.0 | 21.0 | none/1, gone | gone | gone | 0.0c (already dead) | no fill | no fill |
| NWS hfm | AUS T54 | 16:10:00 | 1,237.8 | 41.0 | 32/44, 12c, 68, 0.01 | 72, 0.01, +26.0 | 7/11, 93, 0.28 | +29.0c | +30.0 | **+6.0** |
| NWS hfm | MSY B50.5 | 15:00:00 | 1,400.6 | 87.5 | 73/92, 19c, 27, 1 | 25, 1, -27.0 | 41/49, 59, 2.01 | +37.5c | -29.0 | **-61.0** |
| NWS hfm | SAT B55.5 | 16:05:00 | 1,537.8 | 46.5 | 43/50, 7c, 57, 3 | 96, 13.5, +3.0 | none/1, gone, 0 | +46.0c | +41.0 | no fill |
| NWS hfm | LAX / HOU / MIA / TTN B.. | | 1,129-1,806 | | gone already at valid | gone | gone | 0.0c | no fill | no fill |
| NWS METAR (routine/SPECI) | NYC, PHL, LAS, SFO | | 1,831-3,182 | | same books as AW at valid | | gone | +14.5 to +43.5c | | no fill |

### 3b. Summary by feed (contested crossing rows)

| feed | contested rows | fillable at valid | PnL/ct at valid | fillable at +60 s | PnL/ct at +60 s | fillable at first_seen | PnL/ct at first_seen | $ at displayed touch, first_seen |
|---|---|---|---|---|---|---|---|---|
| AW routine | 3 | 3/3 | +23.67 | 1/3 | +21.00 | **0/3** | - | $0 |
| AW SPECI | 1 | 1/1 | +24.00 | 1/1 | +26.00 | **0/1** | - | $0 |
| IEM hf5 | 9 | 5/9 | +7.80 | 3/9 | -2.33 | 2/9 | **-23.50** | -$1.55 |
| NWS hfm | 7 | 3/7 | +14.00 | 3/7 | +0.67 | 2/7 | **-27.50** | -$1.21 |
| NWS METAR routine | 3 | 3/3 | +23.67 | 1/3 | +21.00 | **0/3** | - | $0 |
| NWS METAR SPECI | 1 | 1/1 | +24.00 | 1/1 | +26.00 | **0/1** | - | $0 |

### 3c. Earliest free feed per distinct contested event

For each of the 13 events, take the earliest post-startup `first_seen_utc` across all four feeds.

| event | earliest feed | lag s | touch gone, s after valid | NO entry at earliest first_seen | touch | PnL/ct |
|---|---|---|---|---|---|---|
| NYC B62.5 | AW SPECI | 174.7 | 123.5 | gone | 0 | no fill |
| PHL B65.5 | AW routine | 289.2 | 238.6 | gone | 0 | no fill |
| LAS T46 | AW routine | 196.6 | 57.3 | gone | 0 | no fill |
| SFO T56 | AW routine | 212.1 | 0.3 | gone | 0 | no fill |
| BOS B60.5 | IEM hf5 | 1,017.0 | 32.3 | gone | 0 | no fill |
| DEN B42.5 | IEM hf5 | 1,045.1 | 35.1 | gone | 0 | no fill |
| SAT B55.5 | NWS hfm | 1,537.8 | 51.8 | gone | 0 | no fill |
| TTN B64.5 | IEM hf5 | 713.0 | -22.2 (before valid) | gone | 0 | no fill |
| MIA B85.5 | NWS hfm | 1,129.2 | -25.3 (before valid) | gone | 0 | no fill |
| LAX B64.5 | NWS hfm | 1,264.4 | -30.8 (before valid) | gone | 0 | no fill |
| HOU B49.5 | IEM hf5 | 1,601.1 | -60.7 (before valid) | gone | 0 | no fill |
| AUS T54 | IEM hf5 | 1,345.1 | 3,116.2 | 84 | 2.0 | +15.0 |
| MSY B50.5 | NWS hfm | 1,400.6 | never (YES stayed alive) | 59 | 2.01 | -61.0 |

**2 of 13 distinct contested events had any fillable touch when the first free feed showed the crossing, and
those two netted +15.0c and -61.0c per contract (-46.0c total; about -$0.93 at the displayed touch).**

## 4. Verdict: NO-GO

- The old backtest's +60 s execution assumption is unreachable: 0 of 8,094 post-startup free-feed arrivals came
  within 60 s. AviationWeather, the fastest free feed, has a median of ~2.9 min for both routine METARs and SPECIs.
- On the fastest free feed, all 4 contested Dec 24 crossings (NYC, PHL, LAS, SFO) had **no NO touch left** at
  `first_seen_utc`. The touch disappeared 123.5 s, 238.6 s, 57.3 s and 0.3 s after valid time, before arrival at
  174.7 s, 289.2 s, 196.6 s and 212.1 s. At valid time those same trades would have made +24, +21, +10 and +40c,
  which is exactly the unreachable edge.
- Across all feeds, 4 of 90 crossing rows (all crossings, contested or not) still had a touch at `first_seen_utc`,
  and they are the two slow-HFMETAR events above, net negative because of the MSY overshoot.
- Four events (TTN, MIA, LAX, HOU) were already dead on the book before the HFMETAR valid time, consistent with
  faster participants acting on data that free feeds publish later.

## 5. Caveats

- One afternoon of crossings: 13 distinct contested events, 4 of them on AviationWeather. The direction is
  consistent across every feed and with Track 2's Dec 21-23 finding that METAR touches were gone by +180 s.
- Settlement labels are market-implied from the end-of-day book, not The Weather Company.
- Touch fills assume the displayed size was available to us.

## 6. Logger decision

**Left running (PID 14816).** The Dec 24 AviationWeather contested sample is only 4 events. Dec 25 afternoon
(logger plus the Dec 25 tape once it closes) can roughly double it at ~10 MB/day and no other cost. This does not
change the verdict unless Dec 25 shows contested touches surviving past ~3 min, which nothing so far suggests.
Stop with `kill 14816` whenever it is no longer wanted.
