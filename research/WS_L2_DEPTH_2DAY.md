# Gate 1: 2-day WebSocket L2 depth / slippage replay (2026-12-21 and 2026-12-22)

Written 2026-12-23 (ET). Read-only replay of closed, compressed tape under `data/ws_l2_tape/`.
$0 BigQuery, $0 capital. No `src/` edits, no daemon touched. No model prediction or PnL was scored on
post-2026-12-18 dates; the only model-PnL recomputation is the locked dev anchor (climate_date <= 2026-12-18)
re-costed with the 2-day L2 curves.

Scripts: `research/sim_l2_book_walk.py --dates 2026-12-21,2026-12-22`,
`research/stress_ws_depth.py --dates 2026-12-21,2026-12-22`,
`research/diag_ws_l2_depth_2day.py` (adds 250-contract walks, depth within 5c, 14h/17h samples, per-day seq audit),
`research/eval_holdout_d0_rev.py --dry-run --l2-curves <2-day sim json>` (dev <= 2026-12-18 only).
Outputs are gitignored under `data/`.

## 1. Tape integrity

| | 2026-12-21 | 2026-12-22 |
|---|---|---|
| raw lines | 12,585,077 | 12,239,124 |
| orderbook deltas | 12,546,460 | 12,193,730 |
| trades | 37,717 | 44,606 |
| snapshots | 834 | 720 |
| coverage (ET) | 02:57:33 - 23:59:59 (recorder start 02:57) | 00:00:00 - 23:59:59, all 24 ET hours |
| true sequence gaps | 0 | 0 |
| seq restarts at 1 on reconnect | 6 (3 reconnects) | 4 (2 reconnects) |
| distinct tickers seen | 318 (26DEC20 30, 26DEC21 144, 26DEC22 144) | 378 (26DEC21 90, 26DEC22 144, 26DEC23 144) |

## 2. Morning (local 06h+10h) same-day books, two-sided, mid 20-80c, both buy sides

The diag script reproduces the sim samples exactly at 06h/10h (348/348 rows, max slippage difference 0).

| metric | Dec 21 | Dec 22 |
|---|---|---|
| book-sides / markets / stations | 178 / 51 / 23 | 170 / 48 / 23 |
| spread median / mean (c) | 2.0 / 2.83 | 2.0 / 3.32 |
| top-of-book qty median | 15.0 | 18.8 |
| depth within 1c median | 41.5 | 53.0 |
| depth within 5c median (p25) | 190.0 (126.0) | 198.9 (139.1) |
| total displayed depth median | 4,289 | 4,220 |
| 50 ct: full fill %, median / p75 / p90 slip (c) | 100%, 0.91 / 1.92 / 2.71 | 100%, 0.84 / 1.67 / 2.92 |
| 100 ct: full fill %, median / p75 / p90 slip (c) | 100%, 1.67 / 2.81 / 4.16 | 100%, 1.42 / 2.64 / 3.97 |
| 250 ct: full fill %, median / p75 / p90 slip (c) | 98.9%, 3.67 / 5.52 / 8.06 | 98.8%, 3.55 / 5.04 / 7.07 |

By hour (median slip at 100 ct, c): 06h 1.82 -> 1.24; 10h 1.61 -> 1.55.
14h: spread median 12 -> 8; median slip at 100 ct 5.44 -> 9.16; 100 ct full fill 100% -> 94.1%; only 23 / 17 markets still in the 20-80c band.
17h: 0 same-day books in the 20-80c band on either day (Dec 21: 8 two-sided books, all outside 20-80c; Dec 22: 5).

## 3. Per city (morning, median slip at 100 ct, c; Dec 21 -> Dec 22)

Worse on Dec 22: KDEN 0.80 -> 3.35 (depth within 5c 238 -> 94, n=4), KMDW 0.78 -> 2.00 (415 -> 146),
KNYC 0.61 -> 1.54, KEWR 1.36 -> 2.21 (250 ct full fill 87.5%), KATL 1.05 -> 1.49, KPHX 2.34 -> 2.74.
Better on Dec 22: KSDF 4.61 -> 1.88, KTTN 2.84 -> 0.48, KMSP 3.28 -> 1.53, KSFO 1.85 -> 0.83, KBOS 1.90 -> 0.94.
KLAS had no 20-80c bracket at 06h/10h on Dec 22 (contested bracket mid 82-83c); KSAN had none on Dec 21 (mid 98c).
Both cities were subscribed and recorded; this is the mid filter, not missing data. KMSY: 250 ct full fill 87.5% / 90%.

## 4. Locked dev anchor re-costed with 2-day curves (climate_date <= 2026-12-18, $5k fixed, primary 06h+10h >= 8c)

| window | Dec-21 curves 1.0x / 1.5x | 2-day curves 1.0x / 1.5x |
|---|---|---|
| Oct 1 - Dec 18 | $73.21/d / $51.70/d | $77.54/d / $49.47/d |
| full year | $136.14/d / $113.13/d | $132.93/d / $106.83/d |
| Dec 1 - 18 | $16.01/d / $7.44/d | $18.68/d / $3.54/d |

Oct-Dec primary: average walk slippage 2.102c -> 2.274c; max drawdown at 1.0x 9.4% -> 15.57%;
1.5x CI lower bound $4.35/d -> $1.99/d. Dec 1-18 at >= 10c, 1.5x: -$5.95/d -> -$6.56/d.
Holdout rows read: 0.

## 5. Why status showed 234/234 valid books at 00:19 ET Dec 23

Normal overnight rollover. At 00:12:38 ET Dec 23 the recorder dropped 54 markets of the settled
previous day (26DEC22) for the 9 Eastern-time series (MIA, NY, PHIL, ATL, BOS, DC, EWR, SDF, TTTN),
288 -> 234. The same step happened at 00:10:53 ET Dec 22 (288 -> 234). The prior-day markets then
drop by time zone: 01:12 -48 (Central, 234 -> 186), 02:09 -12 (DEN, PHX, -> 174), 03:09 -30 (Pacific,
-> 144). Next-day markets are added around 10:15 ET (Dec 22: +144 26DEC23 at 10:15). All 24 cities
and 6 brackets per city were present throughout; nothing was lost.
