# Gate 1: 4-day WebSocket L2 depth / slippage replay (2026-12-21, 22, 23, 24)

Written 2026-12-25 (ET). Read-only replay of closed, compressed tape under `data/ws_l2_tape/`.
$0 BigQuery, $0 capital, zero Kalshi REST calls. No `src/` edits, no daemon touched. Model PnL is the locked dev
anchor only (climate_date <= 2026-12-18); holdout rows read: 0.

Scripts: `research/sim_l2_book_walk.py --dates 2026-12-21,2026-12-22,2026-12-23,2026-12-24` (cost-model curves),
`research/diag_ws_l2_depth_2day.py --dates 2026-12-21,2026-12-22,2026-12-23,2026-12-24` (250-contract walks, depth
within 5c, 14h/17h samples, per-day sequence audit),
`research/eval_holdout_d0_rev.py --dry-run --l2-curves <curves>` (dev <= 2026-12-18 only).
Outputs are gitignored under `data/spl78/`.

Reproduction checks: the 4-day replay reproduces the 3-day samples exactly on Dec 21-23 (498/498 rows, max
slippage difference at 100 ct = 0), and the diag and sim samples agree on all 652 morning rows (max diff 0 at
50/100/200 ct). Re-scoring the 3-day curves reproduces the 3-day benchmark exactly
(FY $133.81 / $106.92, Oct-Dec $82.41 / $51.21, Dec 1-18 $27.42 / $13.23).

## 1. Tape integrity

| | Dec 21 | Dec 22 | Dec 23 | Dec 24 |
|---|---|---|---|---|
| raw lines | 12,585,077 | 12,239,124 | 13,505,816 | 13,163,091 |
| orderbook deltas | 12,546,460 | 12,193,730 | 13,462,430 | 13,114,852 |
| trades | 37,717 | 44,606 | 42,392 | 47,759 |
| snapshots | 834 | 720 | 906 | 432 |
| coverage (ET) | 02:57:33 - 23:59:59 | full 24 h | full 24 h | full 24 h (00:00:00 - 23:59:59) |
| true sequence gaps | 0 | 0 | 0 | 0 |
| seq restarts on reconnect | 6 | 4 | 8 | 2 |
| distinct tickers | 318 | 378 | 378 | 378 (26DEC23 90, 26DEC24 144, 26DEC25 144) |

Live recorder at 09:31 ET Dec 25: `seq_gaps` 0, `valid_books` 144, `free_disk_gib` 15.10, connected, 0 write errors.

## 2. Morning (local 06h+10h) same-day books, two-sided, mid 20-80c, both buy sides

| metric | Dec 21 | Dec 22 | Dec 23 | Dec 24 | pooled 3-day | pooled 4-day |
|---|---|---|---|---|---|---|
| book-sides / markets / stations | 178 / 51 / 23 | 170 / 48 / 23 | 150 / 42 / 18 | 154 / 41 / 20 | 498 / 141 / 24 | 652 / 182 / 24 |
| spread median / mean (c) | 2.0 / 2.83 | 2.0 / 3.32 | 3.0 / 4.20 | **4.0 / 4.34** | 2.0 / 3.41 | 3.0 / 3.63 |
| top-of-book qty median | 15.0 | 18.8 | 11.0 | 12.9 | 15.0 | 14.0 |
| depth within 1c median | 41.5 | 53.0 | 38.1 | 37.5 | 43.0 | 42.0 |
| depth within 5c median (p25) | 190.0 (126.0) | 198.9 (139.1) | 183.4 (111.8) | **160.9 (89.2)** | 191.1 (126.4) | 185.8 (118.4) |
| total displayed depth median | 4,289 | 4,220 | 4,187 | 4,048 | 4,226 | 4,216 |
| 50 ct: full fill %, median / p75 / p90 slip (c) | 100%, 0.91 / 1.92 / 2.71 | 100%, 0.84 / 1.67 / 2.92 | 100%, 1.06 / 1.85 / 3.06 | 100%, 1.00 / 2.51 / 4.06 | 100%, 0.90 / 1.86 / 2.86 | 100%, 0.92 / 1.98 / 3.24 |
| 100 ct: full fill %, median / p75 / p90 slip (c) | 100%, 1.67 / 2.81 / 4.16 | 100%, 1.42 / 2.64 / 3.97 | 100%, 1.88 / 2.95 / 4.76 | **100%, 2.01 / 4.04 / 5.71** | 100%, 1.65 / 2.79 / 4.25 | 100%, 1.71 / 2.94 / 4.60 |
| 250 ct: full fill %, median / p75 / p90 slip (c) | 98.9%, 3.69 / 5.60 / 8.23 | 98.8%, 3.59 / 5.07 / 7.27 | 98.7%, 4.12 / 6.70 / 12.28 | 99.4%, 4.58 / 6.91 / 13.80 | 98.8%, 3.78 / 5.74 / 9.32 | 98.9%, 3.88 / 6.00 / 10.48 |

(250 ct percentiles here are over all rows with a fill, as the diag script stores them; the 3-day report quoted
3.67 / 3.55 / 4.09 and pooled 3.75, a <0.1 c difference from its full-fill-only convention.)

Cost-model view (contract-weighted VWAP slip, sim curves, 06h+10h): 100 ct 2.05 / 1.84 / 2.58 / **3.10** c;
200 ct 3.83 / 3.23 / 4.85 / **5.23** c (Dec 21 / 22 / 23 / 24). Pooled 100 ct VWAP slip 2.14 c (3-day) -> 2.37 c (4-day).

By hour, median slip at 100 ct (c): 06h 1.82 / 1.24 / 1.47 / 1.58; 10h 1.61 / 1.55 / 2.42 / **2.59**.
Dec 24 10h: spread median 4 c, depth within 5c median 128.0, 250 ct p90 16.08 c. As on Dec 23, the thinning is
concentrated at 10h.
Buy-NO vs buy-YES, 100 ct median slip: Dec 24 2.75 vs 1.37 c (Dec 21-23: 1.94/1.45, 1.61/1.13, 2.12/1.69).

Composition: Dec 24 had no 20-80c morning bracket for KATL, KMDW, KSDF, KSEA. On the 13 stations with morning
samples on all four days (KBOS, KDCA, KDEN, KEWR, KHOU, KLAX, KMIA, KMSY, KNYC, KPHL, KPHX, KSFO, KTTN), 100 ct
median slip was 1.54 / 1.39 / 1.86 / **1.98** c, so the Dec 24 deterioration is not a mix effect.

14h: spread median 12 / 8 / 46 / 10 c; median slip at 100 ct 5.44 / 9.55 / 8.51 / 7.21 c; 100 ct full fill
100% / 94.1% / 80.0% / 96.0%; 23 / 17 / 15 / 25 markets in the 20-80c band.
17h: no 20-80c same-day books on Dec 21-22; Dec 23 3 markets, Dec 24 2 markets (spread median 7 c, 100 ct median 8.72 c).

## 3. Per city, Dec 24 (morning median slip at 100 ct, c; depth within 5c)

Dec 24 100 ct median / depth within 5c: KTTN 11.32 / 46, KOKC 4.48 / 86, KMSP 4.29 / 112, KPHL 3.83 / 75,
KSAN 3.81 / 130, KMSY 3.34 / 72, KBOS 2.45 / 141, KLAS 2.41 / 176, KDCA 2.25 / 116, KEWR 1.98 / 128,
KDFW 1.77 / 170, KPHX 1.68 / 190, KDEN 1.61 / 193, KHOU 1.56 / 182, KNYC 1.50 / 262, KAUS 1.16 / 276,
KLAX 1.02 / 523, KSAT 1.02 / 215, KSFO 0.93 / 241, KMIA 0.74 / 373. No Dec 24 morning sample: KATL, KMDW, KSDF, KSEA.
KTTN (11.32 c, 8 book-sides) is the new thin outlier; KPHL, KOKC and KSAN also widened materially vs prior days.

## 4. Locked dev anchor re-costed (climate_date <= 2026-12-18, $5k fixed, primary 06h+10h >= 8c, 1/4-Kelly)

| window | 3-day curves 1.0x / 1.5x | **4-day curves 1.0x / 1.5x** | change |
|---|---|---|---|
| full year (Mar 6 - Dec 18) | $133.81 / $106.92 per day | **$131.63 / $107.13** per day | -$2.19 / +$0.21 |
| Oct 1 - Dec 18 | $82.41 / $51.21 per day | **$75.61 / $49.54** per day | -$6.79 / -$1.67 |
| Dec 1 - 18 | $27.42 / $13.23 per day | **$20.38 / $10.63** per day | -$7.04 / -$2.60 |

Date-block (length 3) bootstrap 95% CIs and true max drawdown, 4-day curves:

| window | 1.0x $/day [95% CI] | 1.0x max DD | 1.5x $/day [95% CI] | 1.5x max DD | total $ 1.0x / 1.5x | avg walk slip 1.0x |
|---|---|---|---|---|---|---|
| full year (288 days) | $131.63 [$98.76, $165.57] | 7.60% | $107.13 [$76.41, $137.59] | 8.35% | $37,908 / $30,852 | 2.524 c |
| Oct-Dec (79 days) | $75.61 [$20.87, $134.89] | 9.16% | $49.54 [$4.49, $98.31] | 10.04% | $5,974 / $3,914 | 2.367 c |
| Dec 1-18 (18 days) | $20.38 [-$46.08, $96.35] | 12.79% | $10.63 [-$50.17, $70.77] | 12.60% | $367 / $191 | 2.369 c |

3-day comparison: FY DD 7.57% / 8.60%, CI [$101.20, $167.83] / [$75.85, $138.24]; Oct-Dec DD 8.52% / 10.33%,
CI [$28.65, $140.96] / [$6.23, $101.26]; Dec 1-18 DD 11.16% / 12.11%, CI [-$35.66, $104.19] / [-$44.26, $73.81].

Other policies, 4-day curves (1.0x / 1.5x $/day): 06h-only >= 8c Oct-Dec $70.31 / $52.01 (3-day $73.88 / $53.01);
06h+10h >= 10c Oct-Dec $50.34 / $35.68; Dec 1-18 >= 10c $14.29 / -$6.42 (3-day -$4.34 at 1.5x).

Dev-rule verdicts are unchanged: full year GO, Oct-Dec GO, Dec 1-18 CONDITIONAL (CI lower bound below -$10 and
single-city concentration above 50%).

## 5. Gate 1 status

Integrity: passed on 4 closed days, 0 true sequence gaps, full-day coverage on Dec 22-24.
Depth: Dec 24 was the thinnest morning of the four (spread median 4 c, 100 ct median slip 2.01 c, depth within 5c
160.9), and the thinning is again at 10h. Re-costing lowers Oct-Dec by $6.79/day at 1.0x and Dec 1-18 by
$7.04/day, but every primary window stays positive at both 1.0x and 1.5x, and the Oct-Dec 1.5x CI lower bound is
still above zero ($4.49/day). Dec 1-18 remains CONDITIONAL.
Recommendation unchanged from the 3-day report: carry Day 5 (Dec 25, closes tonight) and re-run on 5 days before
declaring Gate 1 cleared, ahead of the sealed holdout unlock on Dec 26.
