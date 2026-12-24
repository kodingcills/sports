# Track 2: do live ASOS observations and NWP releases lead Kalshi KXHIGH L2 repricing?

Written 2026-12-24 (ET). Market-microstructure event study on the closed WebSocket L2 tape for
2026-12-21, 2026-12-22 and 2026-12-23 (`data/ws_l2_tape/<day>/l2_tob_and_trades.jsonl.gz`, stream-read, never
decompressed to disk). **$0 BigQuery, zero Kalshi REST calls, $0 capital.** No `src/` edits, no daemon touched.
`d0_00z_rev` was **not** scored on Dec 19-25; the locked holdout is untouched. This study uses no model at all:
every trade rule below is model-free (it only uses the observed running daily max).

Scripts (all in `research/track2_leadlag/`): `pull_obs.py`, `pull_nwp_arrivals.py`, `extract_tape.py`,
`obs_build.py`, `leadlag_obs.py`, `analyze_obs.py`, `analyze_obs2.py`, `cross_timing.py`, `leadlag_nwp.py`,
`nwp_metar_confound.py`. Derived artifacts are gitignored under `data/track2_leadlag/` (56 MB).

## 0. Data and coverage

- Tape schema: one JSON row per `snapshot` / `tob_change` / `trade`, with `recv_ts_ns`, best YES bid/ask and
  sizes, and trade price/count/taker side. 2.36M / 2.08M / 2.49M rows; 0 invalid books. Coverage: Dec 21 from
  02:57 ET, Dec 22 and Dec 23 full days. 24 KXHIGH series (6 brackets each: 4 `between`, one `less` tail, one
  `greater` tail).
- Stations: KAUS, KMDW, KDEN, KLAX, KMIA, KNYC, KPHL, KATL, KBOS, KDFW, KDCA, KEWR, KHOU, KLAS, KMSP, KMSY,
  KOKC, KPHX, KSAN, KSAT, KSDF, KSEA, KSFO, KTTN.
- Observation feeds pulled from the free IEM API:
  - `hf5`: 5-minute HFMETAR (MADIS), 0.1 C T-group. Full coverage on all 3 days for 23 stations. **KNYC has no
    HFMETAR**, so KNYC uses its IEM 5-min ASOS series, which ends 2026-12-22 17:25 UTC.
  - `metar`: routine METAR + SPECI, 0.1 C T-group, all stations, all 3 days.
  - `asos1` / `asos5`: IEM 1-minute and 5-minute ASOS (whole F). **The IEM 1-minute archive ends
    2026-12-22 ~17:00-21:00 UTC for every station** (archive latency), so these feeds only cover Dec 21 plus
    the morning of Dec 22. Treat them as a partial sample.
  - Gaps: KMSP HFMETAR is missing 395 min (Dec 21) and 270 min (Dec 22); DFW METAR has a 120 min gap on Dec 22.
- Feed agreement with the official high: the HFMETAR daily max (whole F) is within 1 F of the NWS CLI high on
  almost every station-day, but it is **sometimes 1 F higher** (for example ATL Dec 22: HF 63 vs CLI 62; DEN
  Dec 23: 25 vs 24). Those overshoots cause the losing trades below.
- Settlement label: NWS CLI daily high from the IEM CLI JSON. Kalshi settles on The Weather Company, so CLI is
  a proxy.

## 1. Trigger 1: live obs -> L2 lead-lag

Event definitions, per station and LST climate day, same-day markets only:
- **newmax**: the observation sets a new running daily max in whole F.
- **cross**: a newmax that pushes the running max above a bracket top (that bracket becomes impossible, so buy
  NO) or above the upper-tail floor (the upper tail becomes certain, so buy YES).
- **jump_up**: the observation is at least 1.0 F above the previous observation.
- **Placebo**: the same station-day at the same clock time shifted +/-60 or +/-90 min, kept only if no real
  event of the same type falls within +/-15 min.

Favoured-direction YES-mid move in cents (positive = the book moved the way the observation implies).
Mean [95% CI], cluster bootstrap by station-day.

### 1a. Bracket crossings, contested (YES mid 5-95c 60 s before the obs)

| feed | set | rows/events | -60s->valid | +15s | +30s | +60s | +180s | +300s | +600s | +1800s |
|---|---|---|---|---|---|---|---|---|---|---|
| hf5 | real | 41/40 | **+8.23** [2.51, 15.96] | +0.74 | +5.01 | +7.65 | +12.78 | +13.23 | +12.84 | +11.95 |
| hf5 | placebo | 71/63 | +0.27 | 0.00 | +0.12 | +0.01 | -0.24 | -0.29 | -1.15 | +0.44 |
| metar | real | 20/19 | +0.88 | +1.73 | +1.75 | +5.90 | +17.48 | +17.48 | +17.48 | +17.48 |
| metar | placebo | 61/55 | +0.18 | +0.26 | +0.20 | -0.02 | +0.73 | +1.07 | +1.80 | +4.56 |
| asos1 | real | 39/36 | +0.23 | +0.17 | +0.03 | +0.56 | +6.00 | +11.13 | +14.03 | +21.23 |
| asos1 | placebo | 52/47 | -0.15 | +0.06 | +0.17 | +0.17 | +0.18 | +0.35 | -1.04 | -0.58 |
| asos5 | real | 38/35 | +2.00 | +0.30 | +3.96 | +4.67 | +8.16 | +12.45 | +14.57 | +17.83 |
| asos5 | placebo | 42/37 | +0.58 | -0.11 | +0.06 | +0.05 | -0.31 | -0.15 | -0.32 | -0.54 |

All crossings (including brackets that were already priced dead):

| feed | -60s->valid | +60s | +180s | +300s | +1800s |
|---|---|---|---|---|---|
| hf5 real (138 rows) | +2.51 | +2.28 | +3.86 | +4.06 | +3.84 |
| metar real (125) | +0.14 | +0.98 | +2.91 | +2.91 | +2.96 |
| asos1 real (98) | +0.07 | +0.21 | +2.36 | +4.34 | +8.68 |
| asos5 real (93) | +0.85 | +1.92 | +3.37 | +5.15 | +7.46 |

New running max that does **not** cross a bracket, and >=1 F jumps, move the favoured mid by less than 1c:
hf5 newmax +0.09c at +60s, +0.36c at +300s, +0.73c at +1800s (374 events); hf5 jump_up +0.07c / +0.16c / +0.37c
(1,478 events); metar newmax -0.02c / +0.16c / +0.73c; asos1 jump_up +0.00c / +0.07c / +0.27c. Placebos are
about 0. These are real but far smaller than the spread plus fee.

**Timing of the repricing.** Time from the obs valid time until the favoured mid has made half of its
t0-60s -> t0+1800s move, contested crossings with a move of at least 3c:

| feed | n with move | median t_half | IQR | moved before valid time |
|---|---|---|---|---|
| hf5 | 34/41 | 79 s | 1-143 s | 9 |
| metar | 20/20 | 103 s | 52-124 s | 1 |
| asos5 | 32/38 | 214 s | 103-356 s | 3 |
| asos1 | 32/39 | 302 s | 155-626 s | 0 |

**Which feed sees a crossing first** (same station-day-bracket): the 1-minute ASOS feed shows the crossing a
median **6.0 min before** the 5-min HFMETAR (IQR 2-18 min; earlier in 82% of 84 cases) and 3.0 min before the
5-min ASOS. The routine METAR/SPECI shows it a median **44 min after** the 1-minute feed and 32 min after
HFMETAR. This explains the hf5 pre-trend: +8.2c of the contested hf5 move happens in the 60 s *before* the
HFMETAR valid time, because faster feeds (1-minute ASOS, or HFMETAR's own earlier dissemination) already carried
the crossing. The 1-minute feed itself shows no pre-trend (+0.23c), so the market reacts *after* the
1-minute print, slowly (median half-move about 5 min).

## 2. Trigger 1 economics: crossing the spread after a crossing event

Entry: taker at the touch as of valid time + publication delay (0 / 60 / 180 / 300 s). NO is bought at
100 - YES bid, YES at the YES ask. Taker fee = ceil(0.07*p*(1-p)) cents per contract. Hold to settlement,
labeled with the CLI high. "Contested" = YES mid 5-95c 60 s before the obs. Only rows with a fillable touch on
the required side are counted.

Contested crossing trades, hold-to-settlement PnL in cents per contract [95% CI, station-day cluster]:

| feed | delay 0 | delay +60s | delay +180s | delay +300s |
|---|---|---|---|---|
| hf5 (3 days) | +15.97 [2.17, 28.11] n=33 | +9.80 [-5.96, 23.14] n=25 | +3.68 [-15.78, 18.85] n=19 | +3.58 [-15.11, 19.09] n=19 |
| metar (3 days) | +12.05 [7.86, 18.13] n=19 | +10.46 [6.15, 15.25] n=13 | no fillable touch (YES bid gone) | no fillable touch |
| asos1 (Dec 21 + early Dec 22) | +16.21 [3.90, 27.29] n=39 | +16.00 [2.90, 27.37] n=39 | +12.61 [-0.43, 24.59] n=36 | +9.31 [-5.97, 23.10] n=32 |
| asos5 (Dec 21 + early Dec 22) | +17.28 [7.16, 28.86] n=36 | +14.94 [5.06, 26.12] n=32 | +14.29 [4.04, 27.30] n=28 | +13.18 [-0.00, 28.34] n=22 |

All fillable crossing trades (including brackets already near 0-5c):

| feed | delay 0 | +60s | +180s | +300s |
|---|---|---|---|---|
| hf5 | +11.47 [2.24, 19.96] n=45 | +6.71 [-3.73, 15.53] n=35 | +2.15 [-11.00, 12.74] n=27 | +1.77 [-11.42, 13.82] n=26 |
| metar | +8.92 [5.57, 13.44] n=26 | +8.69 [4.94, 13.27] n=16 | none fillable | none fillable |
| asos1 | +11.82 [3.27, 20.15] n=55 | +11.46 [3.19, 20.14] n=56 | +9.13 [0.34, 18.04] n=52 | +6.69 [-2.67, 16.67] n=48 |

Markout to mid, net of fee, contested hf5: at delay +60s, -4.46c [-7.88, -1.13] at +60s, +1.90c at +300s,
+0.02c at +1800s. At delay +180s: -6.53c / -7.55c / -10.21c. So once you are 1-3 minutes late, you are buying
after the book has already moved, and the short-horizon markout is negative.

By day, contested hf5: delay 0 = Dec 21 +27.31c (n=16), Dec 22 +3.00c (n=8), Dec 23 +7.33c (n=9). Delay +60s =
+23.82 / +1.12 / -4.33. The result is carried by Dec 21.

**Losses come from obs-vs-CLI disagreement.** hf5 contested at +60s: 3 losers out of 25, and all 3 are cases
where the HFMETAR running max ended above the CLI high (ATL Dec 22 B61.5: HF 63 vs CLI 62, -68c; HOU Dec 21
B68.5: 70 vs 69, -15c; SAN Dec 23 B61.5: 63 vs 62, -97c). asos1: 7 losers, all 7 with obs max > CLI. METAR
contested at +60s: 0 losers out of 13, but the average entry is 88c, so each win earns only 2-28c.

**Size.** Median displayed touch size on the entry side is 5 contracts (hf5, +60s), 13 (metar), 5 (asos1) and
10 (asos5). At 1 contract per trade, contested hf5 at +60s made +$2.45 over 3 days. Filling min(touch, 50)
made +$35.53 over 3 days (~$12/day), but that assumes the whole displayed touch was ours.

**Jump_up trades lose.** Buying the favoured side on contested brackets after a >=1 F jump, delay +60s:
hf5 -1.36c [-3.03, +0.49] (n=2,482 rows), metar -1.66c, asos1 -1.36c, asos5 -1.58c. Mid markouts are about
-3.5c. Temperature jumps that do not cross a bracket carry no tradable information after costs.

## 3. Trigger 2: NWP release windows

Arrival proxy: public S3 `LastModified` (HEAD requests only) of HRRR f01 wrfsfc, NBM core f024, GFS 0.25 f024
and ECMWF IFS open-data 24h. Median lag after init: HRRR 53.3 min (50.8-66.5), NBM 48.2 min (40.3-101.2),
GFS 220 min, ECMWF IFS 421 min. **HRRR lands at minute :50-:56 of the hour on 69 of 72 runs (:52-:54 on 63), which overlaps the
hourly METAR (valid :51-:56).** Any same-day reaction near an HRRR arrival is therefore confounded with the
hourly METAR release.

Change from the pre-window [-15, 0) to the post-window [0, +15) minutes, per bracket per minute [95% CI]:

| source | set | quote-change rate | abs mid path | trade count |
|---|---|---|---|---|
| HRRR real (64) | same-day | +0.96 [-0.02, 1.90] | +0.78 [0.21, 1.40] | +0.075 [0.053, 0.097] |
| HRRR placebo (77) | same-day | +0.38 [-0.36, 1.07] | +0.09 [-0.39, 0.56] | -0.042 [-0.062, -0.025] |
| HRRR real | next-day | +0.28 [0.14, 0.44] | +0.17 [0.09, 0.27] | +0.038 [0.026, 0.051] |
| HRRR placebo | next-day | +0.29 [-0.05, 0.69] | +0.43 [0.01, 0.95] | +0.001 [-0.006, 0.008] |
| NBM real (65) | same-day | -0.38 [-1.09, 0.32] | -0.18 [-0.67, 0.28] | +0.015 [-0.002, 0.033] |
| NBM real | next-day | +0.02 [-0.20, 0.28] | -0.06 [-0.30, 0.13] | -0.002 [-0.010, 0.006] |
| GFS real (11) | same-day | -3.24 [-5.46, -1.25] | -2.11 [-3.69, -0.68] | +0.009 [-0.029, 0.050] |
| ECMWF real (11) | same-day | +0.33 [-0.95, 1.87] | -0.05 [-0.87, 0.81] | -0.049 [-0.097, -0.003] |

- HRRR: trade counts rise after arrival on both same-day and next-day books, and next-day quote activity rises.
  Next-day books are much less sensitive to today's obs, so this looks like a real but small HRRR reaction.
  It is an activity effect only.
- Direction: a release time carries no sign. The mean signed mid drift after HRRR is +0.42c in [+5, +15) min on
  same-day books, but the same window shows +0.40c after NBM, whose arrivals are spread across the clock. That
  points to the hourly METAR cycle, not HRRR. Without the forecast values there is no directional trade.
- NBM, GFS and ECMWF: no activity increase after arrival. GFS arrivals fall in quieter parts of the day.
- Clock-minute profile of quote rate: peaks at minutes :24-:25 and :00, not at :52-:54.

## 4. Verdict

1. **Live obs lead the Kalshi book on bracket crossings, and only there.** When a new running max kills a
   bracket that is still priced 5-95c, the favoured mid moves 12-17c within 3-5 min. Placebos are flat.
   New maxima that do not cross a bracket, and >=1 F jumps, move the mid by less than 1c.
2. **The edge depends on speed and on feed choice.** Reading the 5-min HFMETAR at its valid time (delay 0) gives
   +16.0c/contract contested [2.2, 28.1]. With a realistic +60 s delay it drops to +9.8c [-6.0, 23.1], and at
   +180 s to +3.7c with negative markouts. The 1-minute ASOS feed sees crossings a median 6 min before HFMETAR,
   and its contested crossing trades stay positive at +60 s (+16.0c [2.9, 27.4]) and +180 s (+12.6c
   [-0.4, 24.6]). But that feed's archive only covers Dec 21 and early Dec 22.
3. **Not proven.** Every realistic-delay CI for the 3-day hf5 feed crosses zero. n is 13-39 contested trades.
   Dec 21 carries the result. Touch size is about 5 contracts. Losses cluster where the 5-min obs overshoots
   the CLI/settlement high by 1 F. Label is CLI, not The Weather Company.
4. **NWP release timestamps alone give no tradable signal.** HRRR arrival comes with a small rise in trade
   activity, confounded with the hourly METAR on same-day books. There is no directional content without the
   forecast values.

## 5. Caveats and next tests

- Only 3 tape days. Publication latency is assumed (+0/+60/+180/+300 s), not measured. Real MADIS HFMETAR and
  1-minute latency should be logged live (a passive timestamp logger, no trading) to replace the assumption.
- Fills assume the displayed touch was available. There is no queue or competition model, and faster bots may
  already take these touches.
- Next test worth running, still $0: once the IEM 1-minute archive catches up (about 6 days), rerun the
  1-minute crossing study on Dec 22-25 and on later tape days, with the live-measured latency. Separately,
  check obs-vs-settlement overshoot rates by station before trusting any 5-min crossing.
- HRRR directional test would need HRRR/NBM forecast values at the station points (free from AWS, but GRIB
  downloads); not done here.
