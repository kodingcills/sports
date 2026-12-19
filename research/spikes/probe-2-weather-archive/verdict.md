# Probe 2 — Free Point-in-Time Historical Weather Archive (NOAA AWS NODD + IEM ASOS/HFMETAR/DSM/CLI)

Probed 2026-12-19 (UTC). Evidence: \`evidence/01_*\`, \`02_*\`, \`03_*\` (Steps 1–3, earlier run) and \`evidence/04_iem_*\` (Step 4, \`probe_iem.py\`, \`probe_iem_dsm_recount.py\`, \`probe_iem_dsm_ts.py\`).
Note: \`probe.py 2\` was re-run once at 10:19 ET to verify the new daily-scan guard. It rewrote the \`02_lastmodified_*\` files; their values are identical to the earlier run. \`01_*\`, \`02_historical_*\`, and \`03_*\` hashes are unchanged from the original manifest.

## DECISION
- **Go.** Use NOAA AWS NODD anonymous S3 with \`herbie\`/idx byte-range subsetting for NWP (HRRR, GEFS 0.25°, NBM core + qmd). Use IEM for observations: \`asos.py\` with \`data=metar\` (hourly METAR + 5-min HFMETAR, \`report_type=1,3,4\`), and raw CLI/DSM text via \`cgi-bin/afos/retrieve.py\`.
- **\`available_at_ts = init_time + empirical publish lag\`** (recent-run p99 + 10 min, per product and forecast hour). Do **not** use S3 \`LastModified\` for historical rows: HRRR before July 2020 and AIGEFS were re-copied.
- **Running max \(M_t\):** build it from 0.1 °C T-group values. Sources: hourly METAR T-group, 6-hr max group \`1snnnn\`, and 5-min HFMETAR T-group (LGA/MDW/MIA only; **KNYC has no HFMETAR**). Treat 1-min ASOS as whole-°F, ~5.5-day-delayed backfill only.
- **Settlement label:** parse raw CLI text per product with its issuance timestamp (zip filenames / WMO header). Keep every version, including duplicate prelim/final issuances.

## OBSERVED_FACTS

### Archive depth (\`01_archive_depth.json\`)
| Product | Bucket | Earliest | Latest | Gaps |
|---|---|---|---|---|
| HRRR | noaa-hrrr-bdp-pds | 2014-07-30 | 2026-12-19 | 1 missing day |
| GEFS | noaa-gefs-pds | 2017-01-01 | 2026-12-19 | 0 |
| NBM | noaa-nbm-grib2-pds | 2020-05-18 | 2026-12-19 | 3 missing days |
| RRFS ops (\`rrfs\`) | noaa-rrfs-ops-pds | 2026-08-12 | 2026-12-19 | 0 |
| RRFS ensemble (\`rrfsens\`) | noaa-rrfs-ops-pds | 2026-09-09 | 2026-12-19 | 0 |
| AIGFS | noaa-nws-graphcastgfs-pds | 2026-04-16 | 2026-12-18 | 5 missing days |
| AIGEFS | noaa-nws-graphcastgfs-pds \`EAGLE_ensemble/\` | 2025-06-01 | 2026-12-17 | — |
| GraphCastGFS | noaa-nws-graphcastgfs-pds | 2024-02-05 | 2026-05-05 | 0 |
- **HRRR vs RRFS:** HRRR is still published through 2026-12-19, with all 24 cycles on 12-18. RRFS runs in parallel from 2026-08-12, so there is no HRRR→RRFS continuity break yet.
- GEFS layout changed from \`pgrb2a/pgrb2b\` to \`atmos/\` between 2020-09-23 and 2020-09-24. The 0.25° member files are absent on the monthly samples from 2020-06-15 to 2020-09-15 (\`02_historical_rewrite_scan_monthly.csv\`).
- Guessed bucket names (\`noaa-aigfs-pds\`, \`noaa-aigefs-pds\`, etc.) all returned HTTP 404.

### Publish lag, \`LastModified − init\` in minutes (\`02_lastmodified_lag_summary.csv\`, recent = 2026-12-12..19)
| Product | p50 | p95 | p99 | p99+10 | Notes |
|---|---|---|---|---|---|
| HRRR sfc | 66.3 | 94.3 | 97.8 | 107.8 | rises with fxx: f00 p50 51.4, f36 p50 93.2 (\`02_lastmodified_recent_by_fxx.csv\`) |
| GEFS 0.25° (last member) | 237.4 | 250.2 | 253.0 | 263.0 | |
| NBM core | 94.6 | 102.0 | 229.2 | 239.2 | p99 inflated by outliers (max 230.5) |
| NBM qmd | 447.4 | 481.7 | 514.1 | 524.1 | ~7.5–8.5 h |
| RRFS 3 km CONUS | 119.2 | 156.0 | 159.7 | 169.7 | |
| AIGFS | 504.2 | 1356.5 | 1373.3 | 1383.3 | |
| AIGEFS | 457.1 | 2277.7 | 5042.3 | 5052.3 | 24/80 recent cycle-fxx lag > 24 h |
- Old windows (2024-12, 2025-12, 2026-06) match recent lags for HRRR, GEFS, NBM core, and NBM qmd, except GEFS 2025-12 (p50 353.0, p95 869.8).

### Historical \`LastModified\` rewrites
- **HRRR 2015-01 through 2020-06-15:** \`LastModified\` falls in Jun–Oct 2020, which is a bulk re-copy. Examples: 2015-07-15 → 2020-07-15; 2020-06-15 → 2020-10-20 (lag 3057 h). From 2020-07-15 on, lags are normal (~1.0–1.6 h). Sources: \`02_historical_rewrite_scan_hrrr_2014_2020.csv\`, \`02_historical_rewrite_scan_monthly.csv\`.
- **AIGEFS:** 2025-12 and 2026-06 objects show lags of ~281 days and ~77–92 days (\`02_lastmodified_lag_summary.csv\`).
- **NBM qmd 2024-04-15:** lag 27.91 h, an isolated late write (\`02_historical_rewrite_scan_monthly.csv\`).
- The every-day rewrite scan (step 2c) did not complete; see UNVERIFIED_RISKS.

### Byte-range GRIB2 subsetting (\`03_byterange_subset_results.json\`)
| Case | Bytes fetched / full file | % | Total s |
|---|---|---|---|
| HRRR f06 (5 vars) | 7.83 MB / 165.2 MB | 4.7% | 1.58 |
| GEFS gep01 f24 (5 vars) | 3.73 MB / 19.8 MB | 18.9% | 0.62 |
| NBM core f24 | 11.05 MB / 206.2 MB | 5.4% | 1.86 |
| NBM core f36 TMAX | 4.07 MB / 203.2 MB | 2.0% | 0.87 |
| NBM qmd f24 (21 pct) | 107.5 MB / 629.8 MB | 17.1% | 2.75 |
| RRFS 3 km f06 | 6.28 MB / 348.2 MB | 1.8% | 1.11 |
| AIGFS f24 | 0.95 MB / 7.6 MB | 12.5% | 0.31 |
- All range requests returned HTTP 206. Point extraction covered 10 cities (\`03_extracted_point_values_sample.csv\`).

### Storage budget, point-extract Parquet zstd (\`03_storage_budget_point_parquet.csv\`)
| Table | MB/city-yr | 5 cities | 10 cities |
|---|---|---|---|
| HRRR hourly runs | 33.08 | 165.4 | 330.8 |
| GEFS 31 members | 44.10 | 220.5 | 441.0 |
| NBM core hourly | 41.20 | 206.0 | 412.0 |
| NBM qmd percentiles | 34.56 | 172.8 | 345.6 |
| 5-min HFMETAR | 2.72 | 13.6 | 27.2 |
| 1-min ASOS | 11.29 | 56.5 | 112.9 |
| Hourly METAR | 0.31 | 1.6 | 3.1 |
| **All** | | **836.4** | **1672.6** |
| NWP only | | 764.7 | 1529.4 |

### IEM Step 4 (windows: 2026-12-10..18 and 2025-12-10..18; stations NYC, LGA, MDW, MIA)
- **Raw METAR with T-group is exposed** by \`asos.py\` via \`data=metar\`. Hourly/special rows with a T-group: recent 1027/1063, old 922/934 (\`04_iem_tgroup_vs_body_summary.csv\`).
- **\`tmpf\` comes from the 0.1 °C T-group when one is present.** It matched the T-group within 0.11 °F on 1027/1027 recent and 922/922 old T-group rows. It matched the whole-°C body on only 131 and 92 of those rows.
- **The whole-°C body rounds to a different °F than the T-group** on 434 recent and 397 old hourly rows (~40%). Examples (\`04_iem_tgroup_vs_body_examples.csv\`):
  - KMDW 2026-12-10 00:53Z: body \`06\` → 42.8 °F, T-group \`T0056\` → 42.08 °F, \`tmpf\`=42.
  - KMIA 2026-12-10 01:53Z: body \`26\` → 78.8 °F, \`T0256\` → 78.08 °F, \`tmpf\`=78.
  - KNYC 2025-12-10 00:51Z: body \`01\` → 33.8 °F, \`T0006\` → 33.08 °F, \`tmpf\`=33.
- **Rows without a T-group** (36 recent, 12 old; mostly specials) carry non-integer \`tmpf\` equal to the whole-°C body converted to °F, e.g. KMIA 2026-12-11 03:50Z body \`22\` → \`tmpf\`=71.60. These rows have ±1 °F quantization.
- **5-min HFMETAR** (\`MADISHF\`, \`report_type=1\`) exists for **LGA, MDW, MIA** (~2592 rows per station over 9 days) and carries a T-group on 97–100% of rows. **No HFMETAR rows for KNYC.** The \`tmpf\` column is \`M\` on 100% of HFMETAR rows, so the T-group must be parsed from the raw text. HFMETAR body °C equalled the T-group rounded to whole °C on all sampled rows.
- **Latency** (\`04_iem_recent_latency.csv\`, queried 15:17 UTC): latest METAR was 24–26 min old; latest HFMETAR was 32 min old.
- **6-hr max group \`1snnnn\`** (0.1 °C) appears in ~35–36 hourly METARs per station per window, at 06Z/12Z (LST) (\`04_iem_6hr_max_group_examples.csv\`). The requested \`data=max_tmpf_6hr\` column was **not returned** by \`asos.py\`.
- **1-min/5-min ASOS:** \`cgi-bin/request/asos1min.py?...&sample=1min|5min\` → HTTP 200. \`cgi-bin/request/asos5min.py\` → **HTTP 404**.
  - Columns: \`station,station_name,valid(UTC),tmpf\`. Values are **whole °F**: 0 non-integer values across all coverage checks (\`04_iem_asos1min_5min_coverage.csv\`).
  - Coverage: data present on 2005/2010/2015/2020-12-15 for all 4 stations. NYC has 0 rows on 2023-12-15. NYC 2025-12-15 has 1207/1440 1-min rows; LGA 2025-12-15 has 247/1440.
  - **Lag:** latest 1-min and 5-min record is 2026-12-14 ~01:20 UTC, **~5.5–5.6 days** behind the query time, for all stations (\`04_iem_asos1min_5min_recent_lag.csv\`). 2026-12-15 returns 0 rows.
- **DSM** (\`04_iem_dsm_recount.csv\`, \`04_iem_dsm_zip_timestamps.csv\`): present for DSMNYC, DSMLGA, DSMMDW, DSMMIA in both windows (26–38 products per PIL per ~9.5 days), including intraday intermediates (e.g. \`KMDW DS 1500 10/12\`).
  - DSM values are whole °F, e.g. \`471440/\` = max 47 at 14:40.
  - The \`fmt=text\` output for LGA/MDW/MIA **omits the WMO header and PIL line**. Use \`fmt=zip\`, whose filenames carry the UTC issuance time (e.g. \`DSMMDW_202612100616.txt\`), or \`api/1/nws/afos/list.json?pil=...\`, which returns \`entered\`.
  - DSMNYC includes a second early-morning issuance (05:30Z) for the prior LST day.
- **Raw CLI** (\`04_iem_cli_*.zip\`, \`04_iem_summary.json\`): \`cgi-bin/afos/retrieve.py?pil=CLI{NYC,LGA,MDW,MIA}&fmt=zip\` → HTTP 200 with 19–21 products per window. Each filename carries the UTC issuance timestamp, and prelims are marked \`VALID TODAY AS OF\`.
  - \`api/1/nwstext/CLINYC\` → HTTP 422 (needs a full ≥28-char product_id). \`json/afos_list.json\` → HTML docs page. Single product by id works: \`api/1/nwstext/202612190639-KLOT-CDUS43-CLIMDW\`.
  - **Duplicate conflicting issuances found:** CLIMIA for 2026-12-15 has two prelims (21:24Z max 83; 21:57Z max 79) and two finals (2026-12-16 09:23Z max 83; 09:40Z max 79). Neither is flagged COR. CLIMDW 2026-12-18 has two prelims (22:36Z, 22:49Z, both max 35).

## REJECTED
- **S3 \`LastModified\` as \`available_at_ts\` for historical rows:** HRRR ≤ 2020-06-15 and AIGEFS were re-copied; NBM qmd 2024-04-15 was written late.
- **IEM \`tmpf\`/body from whole-°C text as \(M_t\):** the body disagrees with the T-group by ≥1 °F on ~40% of hourly rows. HFMETAR \`tmpf\` is always missing.
- **1-min/5-min ASOS (\`asos1min.py\`) for intraday live decisions:** ~5.5-day delay and whole-°F precision. Backfill/validation only.
- **\`asos5min.py\`:** HTTP 404.
- **\`data=max_tmpf_6hr\`:** not returned; parse \`1snnnn\` from the METAR text instead.
- **\`api/1/nwstext/{PIL}\` and \`json/afos_list.json\`:** 422 / HTML. Use \`afos/retrieve.py\` (zip) or \`api/1/nws/afos/list.json\`.
- **DSM \`fmt=text\` for issuance time (LGA/MDW/MIA):** headers are stripped.
- **HFMETAR as the KNYC intraday source:** KNYC has none. Use hourly METAR T-group + 6-hr max groups, plus delayed 1-min backfill.
- **Open-Meteo / paid archives:** out of scope; not probed.

## UNVERIFIED_RISKS
- [UNVERIFIED] Isolated single-day \`LastModified\` rewrites between monthly samples: the every-day scan (step 2c) was stopped earlier and is now disabled by default in \`probe.py\` (opt in with \`PROBE2_DAILY_SCAN=1\`, capped at 120 s).
- [UNVERIFIED] Whether the rewritten HRRR ≤ 2020-06 objects are byte-identical to the originals. Irrelevant if \`available_at\` is derived from init + lag.
- [UNVERIFIED] Whether IEM HFMETAR/METAR text is ever revised after first ingest, and the true IEM ingest lag versus observation time beyond the single snapshot above.
- [UNVERIFIED] Which CLIMIA 2026-12-15 value (83 or 79) Kalshi settled on. Cross-check against Probe 1's settlement table.
- [UNVERIFIED] DSM archive depth before 2025 for LGA/MDW/MIA. The historical counts in \`04_iem_summary.json\` counted by PIL string, which those responses omit.
- [UNVERIFIED] Whether KNYC 1-min gaps (0 rows on 2023-12-15) are systematic.
- [UNVERIFIED] Whether RRFS will replace HRRR later. As of 2026-12-19 both are live.

## SCHEMA_CONTRACT
- \`nwp_point_forecast\`: \`source\` (HRRR|GEFS|NBM_CORE|NBM_QMD|RRFS|AIGFS|AIGEFS), \`member\`, \`station_id\`, \`init_time_utc\`, \`fxx\`, \`valid_time_utc\`, \`var\`, \`level\`, \`quantile\` (nullable), \`value\`, \`s3_key\`, \`s3_last_modified_utc\` (audit only), \`publish_lag_min_assumed\`, \`available_at_utc\`.
  - Invariant: \`available_at_utc = init_time_utc + publish_lag_min_assumed\`, with lag from the per-product/per-fxx recent p99 + 10 min table. Never \`s3_last_modified_utc\` for historical rows.
  - Invariant: features at \`as_of_ts\` use only rows with \`available_at_utc <= as_of_ts\`.
- \`obs_point\`: \`station_id\`, \`obs_time_utc\`, \`report_kind\` (METAR|SPECI|HFMETAR|ASOS1MIN|ASOS5MIN), \`raw_text\`, \`tgroup_tmpc\` (0.1 °C, nullable), \`body_tmpc\` (whole °C), \`iem_tmpf\`, \`six_hr_max_tmpc\` (nullable), \`precision\` (TENTH_C|WHOLE_C|WHOLE_F), \`available_at_utc\`.
  - Invariant: \(M_t\) is computed only from \`precision = TENTH_C\` rows (T-group / 6-hr max / DSM-consistent) unless flagged. WHOLE_F 1-min data is never used for live snapshots; its \`available_at_utc\` ≥ obs day + 6 days.
  - Invariant: HFMETAR rows take temperature from \`tgroup_tmpc\` parsed from \`raw_text\`, never \`iem_tmpf\`.
- \`dsm_report\`: \`pil\`, \`station_id\`, \`summary_date_lst\`, \`is_intermediate\`, \`as_of_local_hhmm\` (nullable), \`issued_at_utc\` (zip filename / list \`entered\`), \`max_tmpf_whole_f\`, \`max_time_lst\`, \`raw_text\`.
- \`cli_report\`: \`pil\`, \`station_id\`, \`summary_date_lst\`, \`issued_at_utc\`, \`wmo_header\`, \`is_preliminary\`, \`is_corrected\`, \`max_tmpf\`, \`version_rank\` (per station/date ordered by \`issued_at_utc\`), \`raw_text\`.
  - Invariant: label = first non-preliminary version by \`issued_at_utc\`. Later versions are retained, never overwritten. Days with conflicting same-type versions go to an exceptions table.
- \`iem_daily_json\` (\`max_tmpf\`) is not a settlement source; it is revised and has no issuance timestamps.
