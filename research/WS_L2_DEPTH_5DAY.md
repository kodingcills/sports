# Gate 1: 5-day WebSocket L2 depth replay (2026-12-21 .. 2026-12-25)

Written 2026-12-26 (ET). Read-only replay of closed tape under data/ws_l2_tape/ (2026-12-26 is open and excluded). $0 BigQuery, $0 capital.
Scripts: research/sim_l2_book_walk.py and research/diag_ws_l2_depth_2day.py with --dates for the five days. Outputs under data/spl87/ (gitignored).

**Data result: clean.** 5 closed days, 0 true sequence gaps. Holdout rows read by this replay: 0.

## Tape integrity

| | 2026-12-21 | 2026-12-22 | 2026-12-23 | 2026-12-24 | 2026-12-25 |
|---|---|---|---|---|---|
| raw lines | 12,585,077 | 12,239,124 | 13,505,816 | 13,163,091 | 13,086,194 |
| true sequence gaps | 0 | 0 | 0 | 0 | 0 |
| seq restarts on reconnect | 6 | 4 | 8 | 2 | 0 |
| first .. last (ET) | 02:57:32 - 23:59:59 | 00:00:00 - 23:59:59 | 00:00:00 - 23:59:59 | 00:00:00 - 23:59:59 | 00:00:00 - 23:59:59 |
| distinct tickers | 318 | 378 | 378 | 378 | 378 |

## Morning books (local 06h + 10h, two-sided, mid 20-80c, both buy sides)

| metric | 2026-12-21 | 2026-12-22 | 2026-12-23 | 2026-12-24 | 2026-12-25 | pooled |
|---|---|---|---|---|---|---|
| book-sides / markets / stations | 178 / 51 / 23 | 170 / 48 / 23 | 150 / 42 / 18 | 154 / 41 / 20 | 140 / 41 / 19 | 792 / 223 / 24 |
| spread median / mean (c) | 2.0 / 2.83 | 2.0 / 3.32 | 3.0 / 4.20 | 4.0 / 4.34 | 2.0 / 2.77 | 3.0 / 3.48 |
| top-of-book qty median | 15.0 | 18.8 | 11.0 | 12.9 | 14.0 | 14.0 |
| depth within 1c median | 41.5 | 53.0 | 38.1 | 37.5 | 30.0 | 38.9 |
| depth within 5c median (p25) | 190.0 (126.0) | 198.9 (139.1) | 183.4 (111.8) | 160.9 (89.2) | 157.0 (103.2) | 181.8 (115.9) |
| 50 ct slip median / p75 / p90 (c) | 0.91 / 1.92 / 2.71 | 0.84 / 1.67 / 2.92 | 1.06 / 1.85 / 3.06 | 1.00 / 2.51 / 4.06 | 1.36 / 2.03 / 3.62 | 0.96 / 1.99 / 3.34 |
| 100 ct slip median / p75 / p90 (c) | 1.67 / 2.81 / 4.16 | 1.42 / 2.64 / 3.97 | 1.88 / 2.95 / 4.76 | 2.01 / 4.04 / 5.71 | 1.95 / 3.26 / 4.80 | 1.77 / 3.00 / 4.62 |
| 250 ct slip median / p75 / p90 (c) | 3.69 / 5.60 / 8.23 | 3.59 / 5.07 / 7.27 | 4.12 / 6.70 / 12.28 | 4.58 / 6.91 / 13.80 | 4.51 / 6.86 / 9.42 | 4.01 / 6.16 / 10.22 |

## Dev anchor with the 5-day curves (climate dates <= 2026-12-18 only, A+X, $5k)

| window | $/day 1.0x | $/day 1.5x |
|---|---|---|
| oct_dec | 73.47 | 49.04 |
| full_year | 130.68 | 106.77 |
| dec1_18 | 20.03 | 9.93 |

Caveat: 2026-12-21 starts at 02:57 ET (recorder start day); every morning anchor on that day is covered.
