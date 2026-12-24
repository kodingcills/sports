# Gate 1: 3-day WebSocket L2 depth / slippage replay (2026-12-21, 2026-12-22, 2026-12-23)

Written 2026-12-24 (ET). Read-only replay of closed, compressed tape under `data/ws_l2_tape/`.
$0 BigQuery, $0 capital. No `src/` edits, no daemon touched. No model prediction or PnL was scored on
post-2026-12-18 dates; the only model-PnL recomputation is the locked dev anchor (climate_date <= 2026-12-18)
re-costed with the 3-day L2 curves.

Scripts: `research/sim_l2_book_walk.py --dates 2026-12-21,2026-12-22,2026-12-23` (curves for the cost model),
`research/diag_ws_l2_depth_2day.py --dates 2026-12-21,2026-12-22,2026-12-23` (250-contract walks, depth within 5c,
14h/17h samples, per-day seq audit), `research/eval_holdout_d0_rev.py --dry-run --l2-curves <3-day sim json>`
(dev <= 2026-12-18 only). Outputs are gitignored under `data/`. The diag samples reproduce the sim samples
exactly at 06h/10h (498/498 rows, max slippage difference 0).

## 1. Tape integrity

| | 2026-12-21 | 2026-12-22 | 2026-12-23 |
|---|---|---|---|
| raw lines | 12,585,077 | 12,239,124 | 13,505,816 |
| orderbook deltas | 12,546,460 | 12,193,730 | 13,462,430 |
| trades | 37,717 | 44,606 | 42,392 |
| snapshots | 834 | 720 | 906 |
| coverage (ET) | 02:57:33 - 23:59:59 (recorder start 02:57) | 00:00:00 - 23:59:59, all 24 ET hours | 00:00:00 - 23:59:59, all 24 ET hours |
| true sequence gaps | 0 | 0 | 0 |
| seq restarts at 1 on reconnect | 6 (3 reconnects) | 4 (2 reconnects) | 8 (4 reconnects: 01:24, 04:13, 04:19, 07:11 ET) |
| distinct tickers seen | 318 (26DEC20 30, 26DEC21 144, 26DEC22 144) | 378 (26DEC21 90, 26DEC22 144, 26DEC23 144) | 378 (26DEC22 90, 26DEC23 144, 26DEC24 144) |

All 3 days: 144/144 same-day books present at 06h and 10h (24 cities x 6 brackets), all marked valid.

## 2. Morning (local 06h+10h) same-day books, two-sided, mid 20-80c, both buy sides

| metric | Dec 21 | Dec 22 | Dec 23 | pooled 3-day |
|---|---|---|---|---|
| book-sides / markets / stations | 178 / 51 / 23 | 170 / 48 / 23 | 150 / 42 / 18 | 498 / 141 / 24 |
| spread median / mean (c) | 2.0 / 2.83 | 2.0 / 3.32 | 3.0 / 4.20 | 2.0 / 3.41 |
| top-of-book qty median | 15.0 | 18.8 | 11.0 | 15.0 |
| depth within 1c median | 41.5 | 53.0 | 38.1 | 43.0 |
| depth within 5c median (p25) | 190.0 (126.0) | 198.9 (139.1) | 183.4 (111.8) | 191.1 (126.4) |
| total displayed depth median | 4,289 | 4,220 | 4,187 | 4,226 |
| 50 ct: full fill %, median / p75 / p90 slip (c) | 100%, 0.91 / 1.92 / 2.71 | 100%, 0.84 / 1.67 / 2.92 | 100%, 1.06 / 1.85 / 3.06 | 100%, 0.90 / 1.86 / 2.86 |
| 100 ct: full fill %, median / p75 / p90 slip (c) | 100%, 1.67 / 2.81 / 4.16 | 100%, 1.42 / 2.64 / 3.97 | 100%, 1.88 / 2.95 / 4.76 | 100%, 1.65 / 2.79 / 4.25 |
| 250 ct: full fill %, median / p75 / p90 slip (c) | 98.9%, 3.67 / 5.52 / 8.06 | 98.8%, 3.55 / 5.04 / 7.07 | 98.7%, 4.09 / 6.63 / 12.32 | 98.8%, 3.75 / 5.63 / 9.26 |

Cost-model view (contract-weighted VWAP slip over whatever fills, from the sim curves, 06h+10h):
100 ct 2.05 / 1.84 / 2.58 c; 200 ct 3.83 / 3.23 / 4.85 c (Dec 21 / 22 / 23). Pooled 2-day -> 3-day: 1.95 -> 2.14 c at 100 ct.

By hour (median slip at 100 ct, c, Dec 21 / 22 / 23): 06h 1.82 / 1.24 / 1.47; 10h 1.61 / 1.55 / 2.42.
Dec 23 thinning is concentrated at 10h: spread median 2 / 3 / 5 c, depth within 5c 190 / 178 / 162.5, 250 ct p90 slip
7.32 / 9.82 / 18.12 c. 06h on Dec 23 stayed close to Dec 21 (1.47 vs 1.82 c at 100 ct).
Buy-NO side is consistently more expensive than buy-YES (100 ct median 1.94/1.61/2.12 vs 1.45/1.13/1.69 c).

Composition check: Dec 23 had no 20-80c morning bracket for KAUS, KDFW, KLAS, KMSP, KOKC, KSAT (books present and
valid; mids were near 0/100 or books one-sided, e.g. KOKC 0 two-sided books at both 06h and 10h). Restricting all
three days to the 17 cities with morning samples on every day: 100 ct median 1.54 / 1.42 / 1.88 c, so the Dec 23
deterioration is real, not a mix effect. One-sided/empty same-day books at 06h: 50 / 51 / 66; at 10h: 60 / 61 / 76.

14h: spread median 12 / 8 / 46 c; median slip at 100 ct 5.44 / 9.16 / 9.86 c; 100 ct full fill 100% / 94.1% / 80.0%;
only 23 / 17 / 15 markets in the 20-80c band. Afternoon remains untradeable at size.
17h: 0 same-day books in the 20-80c band on Dec 21 and Dec 22; Dec 23 had 3 KBOS markets (6 book-sides), spread
median 7 c, 100 ct median slip 4.15 c.

## 3. Per city (morning, median slip at 100 ct, c; Dec 21 / Dec 22 / Dec 23)

| station | n (21/22/23) | s100 21 / 22 / 23 | range | depth within 5c 21 / 22 / 23 | notes |
|---|---|---|---|---|---|
| KSDF | 8/10/10 | 4.61 / 1.88 / 6.20 | 4.32 | 74 / 131 / 46 | thinnest book; 250 ct p90 tail |
| KDEN | 8/4/8 | 0.80 / 3.35 / 2.36 | 2.55 | 238 / 94 / 189 | Dec 22 dip partly recovered |
| KTTN | 4/4/12 | 2.84 / 0.48 / 1.52 | 2.36 | 96 / 156 / 117 | 250 ct full fill 83% on Dec 23 |
| KDCA | 8/4/10 | 1.32 / 0.88 / 2.68 | 1.80 | 154 / 285 / 145 | spread median 6 c on Dec 23 |
| KATL | 8/8/10 | 1.05 / 1.49 / 2.80 | 1.75 | 410 / 276 / 188 | steadily thinning |
| KMSY | 8/10/6 | 2.46 / 2.53 / 4.11 | 1.65 | 121 / 147 / 64 | 3-day p90 at 100 ct 7.94 c |
| KHOU | 10/8/4 | 1.73 / 1.86 / 3.17 | 1.44 | 206 / 197 / 103 | |
| KEWR | 6/8/8 | 1.36 / 2.21 / 2.59 | 1.23 | 167 / 169 / 100 | spread median 7.5 c; 250 ct median 11.93 c on Dec 23 |
| KMDW | 6/8/8 | 0.78 / 2.00 / 0.98 | 1.22 | 414 / 146 / 367 | Dec 22 dip recovered |
| KBOS | 8/8/12 | 1.90 / 0.94 / 2.12 | 1.18 | 292 / 282 / 216 | |
| KSFO | 4/8/8 | 1.85 / 0.83 / 0.93 | 1.02 | 150 / 257 / 367 | |
| KPHX | 8/8/8 | 2.34 / 2.74 / 1.77 | 0.97 | 151 / 139 / 160 | |
| KNYC | 8/8/8 | 0.61 / 1.54 / 1.37 | 0.93 | 447 / 334 / 651 | deep, stable |
| KPHL | 8/8/8 | 1.33 / 0.75 / 1.50 | 0.75 | 220 / 249 / 292 | |
| KSEA | 8/8/10 | 1.72 / 1.04 / 1.42 | 0.68 | 204 / 251 / 230 | |
| KMIA | 8/8/8 | 0.94 / 1.18 / 1.28 | 0.34 | 341 / 206 / 215 | |
| KLAX | 8/8/8 | 0.94 / 1.10 / 1.17 | 0.23 | 356 / 390 / 1073 | deepest, most stable |
| KAUS | 8/12/- | 1.90 / 1.19 / - | 0.71 | 190 / 220 / - | no 20-80c bracket Dec 23 |
| KDFW | 10/8/- | 1.39 / 1.87 / - | 0.48 | 226 / 221 / - | no 20-80c bracket Dec 23 |
| KMSP | 8/6/- | 3.28 / 1.53 / - | 1.75 | 121 / 134 / - | no 20-80c bracket Dec 23 |
| KOKC | 8/8/- | 1.46 / 1.59 / - | 0.13 | 113 / 136 / - | no two-sided book Dec 23 |
| KSAT | 10/4/- | 1.66 / 0.82 / - | 0.84 | 193 / 249 / - | no 20-80c bracket Dec 23 |
| KLAS | 8/-/- | 2.93 / - / - | - | 132 / - / - | no 20-80c bracket Dec 22, Dec 23 |
| KSAN | -/4/4 | - / 0.61 / 0.91 | 0.30 | - / 278 / 167 | no 20-80c bracket Dec 21 |

Per-city samples are tiny (4-12 book-sides per city-day), so single-city day-to-day swings of 1-4 c are mostly noise.
The persistent thin outliers are KSDF, KMSY, KEWR and KTTN.

## 4. Locked dev anchor re-costed (climate_date <= 2026-12-18, $5k fixed, primary 06h+10h >= 8c)

| window | Dec-21 curves 1.0x / 1.5x | 2-day curves 1.0x / 1.5x | 3-day curves 1.0x / 1.5x |
|---|---|---|---|
| Oct 1 - Dec 18 | $73.21/d / $51.70/d | $77.54/d / $49.47/d | $82.41/d / $51.21/d |
| full year (Mar 6 - Dec 18) | $136.13/d / $113.12/d | $132.93/d / $106.83/d | $133.81/d / $106.92/d |
| Dec 1 - 18 | $16.01/d / $7.43/d | $18.68/d / $3.54/d | $27.42/d / $13.23/d |

Oct-Dec primary, 3-day curves: 1.0x 95% CI [$28.65, $140.96]/d, max drawdown 8.52% (2-day: 15.57%);
1.5x 95% CI [$6.23, $101.26]/d (2-day lower bound $1.99/d), max drawdown 10.33%; avg walk slip 2.302 c at 1.0x;
avg daily capital deployed $859. 06h-only >= 8c Oct-Dec: $73.88/d / $53.01/d.
Dec 1-18 primary: 1.0x CI [-$35.66, $104.19]/d; verdict rules on dev give CONDITIONAL (CI lower bound and
single-city concentration fail). Dec 1-18 at >= 10c, 1.5x: -$4.34/d.
Holdout rows read: 0.

Why the anchor rose while Dec 23 books were thinner: the harness costs each station/hour with its own curve
(station-hour, then station, then hour, then overall) and sizes with quarter-Kelly and caps, so PnL is path-dependent.
City PnL moves are not monotone in that city's slippage (e.g. KLAS curve unchanged yet +$37 on Oct-Dec 1.0x).
Treat the +/-$5-9/d swings between curve sets as curve-estimation noise, not as an improvement in edge.

## 5. Gate 1 verdict

Integrity: passed. 3 closed days, 0 true sequence gaps on all three, full 24 h coverage on Dec 22 and Dec 23.
This meets the pre-registered minimum of "3-5 clean days ... 0 sequence gaps".

Depth stability: not settled. Dec 23 was the thinnest morning of the three (100 ct median 1.88 c vs 1.67 / 1.42;
250 ct p90 12.32 c vs 8.06 / 7.07; spread median 3 c vs 2 c), driven by 10h, and 6 cities had no contested
morning bracket. The 1.5x stress cushion on Oct-Dec is positive but wide-CI ($6.23/d lower bound), and Dec 1-18
is still CONDITIONAL. Since the holdout cannot be scored before Dec 26 morning anyway (7 settled days,
Dec 19-25), there is no cost to carrying Days 4-5 (Dec 24-25) and re-running this replay on 4 and 5 days before
declaring Gate 1 cleared. Recommendation: do not declare Gate 1 cleared on 3 days; re-check after Dec 25 closes.

