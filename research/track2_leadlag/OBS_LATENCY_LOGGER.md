# Track 2 follow-up: passive ASOS/METAR publication-latency logger

Status: **logger running, first ~47 min of live arrivals measured.** Verdict for Track 2 is provisional
until 24-72 h of arrivals are aligned against the live WS L2 tape.

$0 BigQuery, zero Kalshi REST calls, $0 live capital, no trading. No `src/` edits and none of the three
running daemons (`l2daemon`, `ws_recorder`, `compa_daemon`) touched. No KXHIGH model or post-Dec-18
holdout data used.

## 1. Logger design

Script: `research/track2_leadlag/obs_latency_logger.py` (stdlib only, no `src/` imports).

- Polls four live public feeds for the 24 KXHIGH stations and records the **first** time each
  `(source, station, valid_ts_utc, temp_f)` is visible to us (`first_seen_utc`).
- `pub_lag_s = first_seen_utc - valid_ts_utc`. `first_seen_utc` is stamped when the poll response has been
  parsed, so it includes the HTTP time of that poll (usually <1 s for AW/IEM; NWS sweeps 24 stations
  sequentially with a 1 s pause, ~30 s per cycle).
- Rows present on a source's first successful poll are flagged `is_startup_backfill=true` and are
  **excluded** from the latency statistics (their `first_seen_utc` is just the logger start time).
- Each row also stores the parsed temperature, `is_speci`, the station's LST climate day, the running
  daily high so far, and `new_running_high` (the Track 2 trigger). `aw_metar` rows also carry
  AviationWeather's own `receiptTime` (`aw_receipt_utc`).
- Single-instance lock (`logger.lock`, `fcntl`), SIGTERM/SIGINT stop cleanly, previous days' JSONL are
  gzipped at the UTC day rollover, restart reloads dedupe keys from the last two daily files.

| source | endpoint | content | poll interval |
|---|---|---|---|
| `aw_metar` | `https://aviationweather.gov/api/data/metar?ids=K...&format=json&hours=2` (1 request, all 24) | routine METAR + SPECI | 20 s |
| `iem_hfmetar` | `https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py?...&report_type=1` (1 request, all 24) | 5-min MADIS HFMETAR | 60 s |
| `nws_hfm` | `https://api.weather.gov/stations/K<STA>/observations?limit=12` (24 requests) | 5-min ASOS-HFM (`provider == ASOS-HFM`) | 240 s |
| `nws_metar` | same NWS responses | routine METAR + SPECI (`provider` ASOS) | 240 s |

**Not polled:** IEM 1-minute ASOS (`asos1min.py`). It is archive-only with a multi-day delay (on
2026-12-24 the archive still ended 2026-12-22 ~17:00-21:00 UTC), so a live first-seen time cannot be
measured from it. Track 2's best 1-minute-feed result therefore has no live public feed behind it.

Output (gitignored, under `data/`):
- `data/track2_leadlag/obs_latency/YYYY-MM-DD.jsonl` (UTC day of `first_seen_utc`)
- `data/track2_leadlag/obs_latency/status.json` (heartbeat: pid, last poll per source, errors, disk)
- `data/track2_leadlag/obs_latency/logger.out` (stdout/stderr)

## 2. Running process, monitoring, stopping

- PID **14816**, started 2026-12-24 12:04:12 ET (17:04:12 UTC), parent PID 1 (detached, not under launchd,
  so it will **not** restart itself after a reboot or crash).
- Monitor: `pgrep -fl obs_latency_logger`, `cat data/track2_leadlag/obs_latency/status.json`,
  `wc -l data/track2_leadlag/obs_latency/*.jsonl`.
- Stop: `kill 14816` (SIGTERM).
- Restart manually if needed (from the repo root):
  `nohup nice -n 15 .venv/bin/python research/track2_leadlag/obs_latency_logger.py >> data/track2_leadlag/obs_latency/logger.out 2>&1 &`

Disk footprint: ~388 KB after ~47 min and 1,001 rows (~390 bytes/row), i.e. roughly 10-12 MB/day
uncompressed and much less once gzipped. Negligible next to the WS L2 tape (~2.2 GB/day). Free disk
15.55 GiB at 12:50 ET.

## 3. Initial measured publication latency (post-startup rows only)

Snapshot of `data/track2_leadlag/obs_latency/2026-12-24.jsonl` at 12:50 ET: 1,001 rows, 785 startup
backfill, **216 post-startup**. Percentiles are linear-interpolated.

| source | n | stations | min (s) | median (s) | p90 (s) | max (s) | median (min) |
|---|---|---|---|---|---|---|---|
| `aw_metar` (all) | 14 | 8 | 81.0 | 172.6 | 256.3 | 273.4 | 2.9 |
| `aw_metar` routine METAR | 0 | 0 | - | - | - | - | - |
| `aw_metar` SPECI | 14 | 8 | 81.0 | 172.6 | 256.3 | 273.4 | 2.9 |
| `iem_hfmetar` | 160 | 23 | 710.9 | 1312.1 | 1912.1 | 2510.9 | 21.9 |
| `nws_hfm` | 26 | 13 | 1163.4 | 1610.7 | 1910.7 | 1910.7 | 26.8 |
| `nws_metar` | 16 | 11 | 1941.6 | 2526.1 | 2794.4 | 3265.9 | 42.1 |

AviationWeather server-side receipt lag (`aw_receipt_utc - valid_ts_utc`), post-startup:

| subset | n | min (s) | median (s) | p90 (s) | max (s) |
|---|---|---|---|---|---|
| SPECI | 14 | 70.9 | 155.0 | 229.2 | 245.7 |
| routine METAR | 0 | - | - | - | - |

Our `first_seen_utc - aw_receipt_utc` for those 14 SPECIs: min 8.9 s, median 17.0 s, p90 26.8 s, max 29.2 s,
so the 20 s poll adds at most ~20-30 s on top of AviationWeather's own receipt.

**No routine METAR has arrived post-startup yet**: every post-startup `aw_metar` row is a SPECI (today is
a windy/rainy day on the East Coast, so SPECIs dominate). For context only, the startup-backfill rows
(whose first-seen times are meaningless) show AviationWeather receipt lag of median 213.4 s (p90 256.6 s,
n=48) for routine METARs and median 204.7 s (n=31) for SPECIs. So routine METARs probably land in a similar
~3.5-4.5 min band, but that is not yet a measured first-seen latency.

Batch behaviour of the slower feeds matters:

- `iem_hfmetar` publishes in batches. At 17:31:52 UTC the 17:00, 17:05 and 17:10 slots arrived together
  (newest slot lag 1,312 s); at 17:41:50 UTC the 17:15-17:30 slots arrived together (newest slot lag
  711 s). So the freshest 5-min HFMETAR in a batch was 11.9-21.9 min old; older slots in the same batch
  were up to 41.8 min old.
- `nws_hfm`: freshest slot per batch 1,163-1,611 s (19.4-26.8 min). NWS lags behind IEM for the same
  HFMETAR data, partly because we poll it only every 240 s.
- `nws_metar`: 32.4-54.4 min. This feed is far too slow to matter.

Caveats on the numbers: ~47 minutes of data, one afternoon, 14 AW rows from 8 stations, and only one
post-startup AW row was a `new_running_high`. Treat these as first estimates, not final distributions.

## 4. Blunt interpretation for Track 2

Track 2 (`research/TRACK2_ASOS_L2_LEADLAG.md`) priced obs-crossing trades at an **assumed** execution
delay of +0 / +60 / +180 / +300 s after the observation's valid time. The live measurements say the
+60 s assumption is not reachable from any free public feed:

- AviationWeather METAR/SPECI: ~1.4-4.6 min (median 2.9 min) after valid time. This is the fastest live
  public feed we found, and it is still ~2-3x slower than the assumed +60 s.
- Free IEM / NWS 5-min HFMETAR: ~12-32 min for the freshest slot in a batch (row-level median 21.9 min
  IEM, 26.8 min NWS), up to ~42 min for older slots. Track 2's headline hf5 numbers at +60 s
  (+9.8c/contract contested) and even at +300 s assume a feed that is public within minutes. Public
  HFMETAR is not.
- NWS METAR: ~32-54 min.
- IEM 1-min ASOS: archive-only, not available live.

What this means, feed by feed, against Track 2's own delay table:

- **HFMETAR (hf5):** at the measured ~12-32 min publication lag, the public feed arrives after Track 2's
  +300 s column, where contested hf5 was +3.6c with a CI spanning zero, and after the contested hf5
  markouts had turned negative. The hf5 lead-lag edge is not capturable from public HFMETAR.
- **METAR/SPECI:** Track 2's METAR contested trades at +60 s were +10.5c [6.2, 15.3] (n=13), but at
  +180 s there was **no fillable touch left** (the YES bid was gone). The measured AW median of ~2.9 min
  sits right at that +180 s point, and the p90 (~4.3 min) is past it. So even the fastest public feed
  probably arrives at or after the point where Track 2 found the touch already gone. AW SPECI is the only
  live public feed that could still fall inside Track 2's ~+3 min reaction window, and only its fastest
  arrivals (min 81 s) clearly do.
- Track 2 also found that the book starts moving **before** the HFMETAR valid time (median half-move 79 s
  for hf5 contested crossings, 9 of 34 moved before valid time), which is consistent with faster
  participants seeing obs before the free public feeds publish them.

So the honest prior is that Track 2's obs lead-lag edge is mostly not capturable through free public
feeds. It is not settled, because the latency sample is small and we have not yet checked the book state
at the actual `first_seen_utc` of each logged arrival.

**Next step (still $0, passive):** keep the logger running for 24-72 h, then align every logged
post-startup `first_seen_utc` (especially AW SPECI/routine rows with `new_running_high=true`) directly
against our live WS L2 tape: measure the favoured-side touch, spread, and displayed size at
`first_seen_utc`, and the move from valid time to `first_seen_utc`. That gives the exact answer on
whether anything is left to take when a public feed finally shows the crossing. Also collect routine
METAR arrivals (none measured yet) and confirm whether the logger survived unattended (it is not
supervised by launchd).
