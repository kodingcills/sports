# UFC / MMA Significant Strikes shared-fight-clock DFS correlation stacks: causal OOS falsification (2014-2026)

**Verdict: CONDITIONAL PASS on paper for UFC-SIG-3G (3 fights x both fighters, same direction) on PrizePicks 6-Flex, both MORE and both LESS.** At vigged 48.5% legs, UFC-SIG-3G-O returns **+66.3% [+38.1%, +96.0%]** (beScale 0.601x) and UFC-SIG-3G-U returns **+59.2% [+31.3%, +85.8%]** (beScale 0.628x) on the primary OOS sample. With thresholds re-centred within each year (drift-robust), MORE is **+60.0% [+32.2%, +88.6%]** (beScale 0.625x) and LESS is **+56.9% [+31.5%, +84.1%]** (beScale 0.637x). The haircut margin (beScale ~0.60-0.64x) is close to Valorant VAL-ROUND-O (0.663x) and thinner than CS2 (0.512x) and Soccer passes (0.592x). It is conditional because (1) lines are synthetic IS-OLS lines, not archived PrizePicks/Underdog lines, (2) the live correlation-adjusted multiplier for two opponents on the same slip is unknown, and (3) no MMA props are posted during the holiday break to check either.

Capital: $0 live. Paid APIs: $0. BigQuery: $0.

## 1. Live board check (Dec 28, 2026, ~2:50 PM and ~3:05 PM ET)

- PrizePicks leagues endpoint: league 12 UFC has projections_count = 0; the UFC projections query returned 0 projections.
- Underdog over_under_lines: no MMA/UFC games or players (sports present: NFL, NBA, NHL, CFB, CBB, FIFA, CS, international basketball).
- So there are 0 live MMA props today, consistent with the UFC holiday break before mid-January 2027. Standard vs goblin/demon counts cannot be logged until the next card is posted.

## 2. Data

- Source: ufcstats.com tables mirrored at Greco1899/scrape_ufc_stats (ufc_fight_stats.csv, ufc_fight_results.csv, ufc_event_details.csv; mirror last pushed Dec 13, 2026). Latest event in data: Dec 12, 2026.
- Cleaning: stripped whitespace in keys; dropped 25 duplicate fight URLs (events listed twice under renamed Noche UFC / UFC Fight Night titles); dropped 2 Road to UFC 4.6 fights with no event-details row; dropped no-contests/overturned; kept only 3 Rnd and 5 Rnd formats (pre-2014 tournament formats dropped). No duplicate round-fighter stat rows in the modern era. Every bout's stat rows match the two bout names.
- Fight-level panel: data/spl166/ufc_fights_all.parquet (zstd), 1 row per fight, 8736 fights from 1999-07-16 to 2026-12-12. Fights before 2014 are used only as causal fighter history.
- Evaluation window 2014-2026: **6428 fights**. IS 2014-2019: **2884 fights / 243 cards**. OOS 2020-2026: **3544 fights / 296 cards**.
- Primary sample (both fighters have >= 2 prior UFC fights): IS 1662, OOS **2322**. OOS fights with a debut/low-prior fighter (< 2 prior): 1222, kept in the all_shrunk universe through shrinkage.
- Raw CSVs (~10 MB) were deleted right after compaction. data/spl166/ holds the parquet (~300 KB) plus a gzipped results summary (~305 KB), about 0.6 MB total.

## 3. Causal design

- Fighter history updates only after the whole event date finishes. Features per fighter: rolling last-5 prior sig_str (and total_str) per minute and per fight, opponent prior absorbed per minute, fighter and opponent prior average fight duration and finish rate, causal weight-class mean, scheduled rounds (5R flag), and log prior-fight counts. Low-history fighters are shrunk toward the causal weight-class mean (k = 3 prior-fight equivalents).
- Expected lines: OLS fit on IS rows only (2014-2019), pooled over both corners. Lines are synthetic; no archived DFS or sportsbook strike lines are used.

| Line model | IS R2 (primary) | OOS R2 (primary) | OOS MAE (primary) | OOS R2 (all) | OOS R2 (low-prior) | OOS R2 weight-class-mean baseline |
|---|---:|---:|---:|---:|---:|---:|
| Significant Strikes | 0.146 | 0.163 | 26.93 | 0.135 | 0.041 | -0.060 |
| Total Strikes | 0.113 | 0.151 | 34.78 | 0.128 | 0.041 | -0.015 |

Line models are weak (R2 ~0.15), as expected: pre-fight features cannot know whether a fight ends in round 1. That is exactly the shared-clock variance the stack is built on, but it also means real book lines, which price pace and finish risk, may be sharper than these synthetic lines.

- Leg regimes: oos_exact_50, oos_exact_485 (primary, vigged), oos_exact_470 set pooled-OOS residual quantiles (same convention as the earlier DFS reports); cal_disc_50 uses IS-calibrated discrete .5 lines; wy_exact_* sets the same quantile thresholds within each calendar year; causal_thr_485 sets thresholds from residuals on strictly earlier dates only.
- Slips: within each card, fights are randomly partitioned into disjoint groups of 3 (6 picks) or 2 (4 picks). All fighters on a slip are distinct. Because a single random partition moves 6-pick ROI by ~13-17 points (sd across 40 partitions), every topology is pooled over **25 independent partitions**. 95% CIs are 2,000-draw bootstraps clustered by card (event_date).
- CTRL-6P: same 3 fights, but each Fighter B leg is replaced by Fighter B from a fight on a different card in the same year (breaks the shared clock). XCARD-6P: 3 fights from 3 different cards, both fighters of each fight kept (tests whether the edge needs the same card; it should not, since the clock is per fight).
- Payouts: PP 6-Flex 25x/2x/0.4x, PP 6-Power 37.5x, PP 5-Flex 10x/2x/0.4x, UD 5-Insured 10x/2.5x, PP 4-Power 10x, PP 4-Flex 6x/1.5x. 5-pick slips = 2 full fights + Fighter A of a third fight on the same card.

## 4. Within-fight correlation (primary OOS)

| Universe / stat | Pearson r(resid A, B) | Spearman rho(resid A, B) | Spearman rho(resid, fight_sec) | phi both MORE (48.5) | phi both LESS (48.5) | cross-fight same-card phi MORE | finish rate | fight_sec CV |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| primary|sig | 0.656 | 0.694 | 0.635 | 0.531 | 0.524 | 0.019 | 0.488 | 0.543 |
| primary|tot | 0.471 | 0.571 | 0.713 | 0.410 | 0.448 | 0.010 | 0.488 | 0.543 |
| all_shrunk|sig | 0.645 | 0.680 | 0.638 | 0.516 | 0.505 | 0.011 | 0.507 | 0.553 |
| all_shrunk|tot | 0.473 | 0.567 | 0.720 | 0.420 | 0.452 | 0.005 | 0.507 | 0.553 |
| 3R|sig | 0.664 | 0.685 | 0.626 | 0.521 | 0.514 | 0.017 | 0.482 | 0.487 |
| 3R|tot | 0.469 | 0.556 | 0.703 | 0.392 | 0.432 | 0.006 | 0.482 | 0.487 |
| finish_heavy_wc|sig | 0.665 | 0.688 | 0.690 | 0.544 | 0.522 | -0.056 | 0.581 | 0.629 |
| finish_heavy_wc|tot | 0.495 | 0.621 | 0.758 | 0.456 | 0.484 | -0.052 | 0.581 | 0.629 |
| decision_heavy_wc|sig | 0.666 | 0.705 | 0.613 | 0.541 | 0.535 | 0.017 | 0.394 | 0.469 |
| decision_heavy_wc|tot | 0.471 | 0.542 | 0.682 | 0.396 | 0.432 | 0.007 | 0.394 | 0.469 |
| 5R|sig | 0.637 | 0.719 | 0.707 | 0.592 | 0.582 | 0.023 | 0.521 | 0.523 |
| 5R|tot | 0.455 | 0.599 | 0.758 | 0.513 | 0.537 | -0.048 | 0.521 | 0.523 |

Both fighters' strike residuals move together strongly (Spearman ~0.69 for Sig Strikes, ~0.57 for Total Strikes) and track fight duration. The both-MORE and both-LESS phi values are essentially symmetric (~0.52-0.53), so the early-finish LESS tail is not stronger than the distance MORE tail once leg hit rates are equalised. Fights on the same card but different bouts are uncorrelated (phi ~0.02), so the dependence is the shared fight clock, not the card. Total Strikes correlate less tightly between opponents than Significant Strikes, so Total Strikes is not the better stat.

## 5. Main results: primary OOS (both fighters >= 2 prior UFC fights), 6-pick

### primary|sig|oos_exact_50

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-SIG-3G-O-6F | PP6F | 680 | 50.0% | +85.2% | [+54.1%, +119.2%] | 3.96x | 11.23x | 0.540x | +38.9% | +111.8% [+86.6%, +138.7%] |
| CTRL-6P-O | PP6F | 680 | 50.0% | -26.6% | [-36.2%, -15.8%] | 1.14x | 39.95x | 1.362x | -44.9% | - |
| XCARD-6P-O | PP6F | 751 | 50.0% | +67.6% | [+55.3%, +80.3%] | 3.51x | 12.66x | 0.597x | +25.7% | - |
| UFC-SIG-3G-O-6P | PP6P | 680 | 50.0% | +132.1% | [+88.1%, +179.4%] | 3.96x | 16.16x | 0.431x | +74.0% | +165.4% [+127.3%, +208.2%] |
| UFC-SIG-3G-U-6F | PP6F | 680 | 50.0% | +86.3% | [+56.4%, +117.7%] | 4.00x | 11.19x | 0.537x | +39.8% | +112.1% [+87.7%, +137.6%] |
| CTRL-6P-U | PP6F | 680 | 50.0% | -25.8% | [-35.3%, -15.5%] | 1.14x | 39.40x | 1.347x | -44.3% | - |
| XCARD-6P-U | PP6F | 751 | 50.0% | +75.2% | [+62.2%, +90.3%] | 3.73x | 12.08x | 0.571x | +31.4% | - |
| UFC-SIG-3G-U-6P | PP6P | 680 | 50.0% | +134.5% | [+89.7%, +182.1%] | 4.00x | 15.99x | 0.426x | +75.9% | +167.4% [+128.7%, +208.5%] |

### primary|tot|oos_exact_50

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-TOT-3G-O-6F | PP6F | 680 | 50.0% | +57.9% | [+30.9%, +86.0%] | 3.24x | 13.55x | 0.633x | +18.4% | +84.5% [+62.9%, +108.7%] |
| CTRL-6P-O | PP6F | 680 | 50.0% | -26.6% | [-35.7%, -17.1%] | 1.14x | 39.87x | 1.362x | -44.9% | - |
| XCARD-6P-O | PP6F | 750 | 50.0% | +50.1% | [+39.2%, +61.6%] | 3.05x | 14.49x | 0.666x | +12.6% | - |
| UFC-TOT-3G-O-6P | PP6P | 680 | 50.0% | +89.7% | [+54.8%, +128.9%] | 3.24x | 19.77x | 0.527x | +42.3% | +122.6% [+89.3%, +156.3%] |
| UFC-TOT-3G-U-6F | PP6F | 680 | 50.0% | +62.7% | [+33.4%, +95.4%] | 3.38x | 13.12x | 0.615x | +22.0% | +93.4% [+69.5%, +119.8%] |
| CTRL-6P-U | PP6F | 680 | 50.0% | -30.8% | [-39.6%, -21.6%] | 1.05x | 43.74x | 1.444x | -48.1% | - |
| XCARD-6P-U | PP6F | 750 | 50.0% | +49.0% | [+37.4%, +61.2%] | 3.03x | 14.65x | 0.671x | +11.8% | - |
| UFC-TOT-3G-U-6P | PP6P | 680 | 50.0% | +97.9% | [+56.1%, +144.9%] | 3.38x | 18.95x | 0.505x | +48.4% | +136.3% [+99.0%, +177.5%] |

### primary|sig|oos_exact_485

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-SIG-3G-O-6F | PP6F | 680 | 48.5% | +66.3% | [+38.1%, +96.0%] | 4.23x | 12.94x | 0.601x | +24.7% | +101.1% [+77.3%, +126.3%] |
| CTRL-6P-O | PP6F | 680 | 48.5% | -34.8% | [-43.8%, -25.5%] | 1.18x | 47.77x | 1.534x | -51.1% | - |
| XCARD-6P-O | PP6F | 750 | 48.5% | +47.7% | [+37.4%, +58.4%] | 3.69x | 15.05x | 0.677x | +10.8% | - |
| UFC-SIG-3G-O-6P | PP6P | 680 | 48.5% | +106.0% | [+65.9%, +150.6%] | 4.23x | 18.20x | 0.485x | +54.5% | +148.7% [+113.4%, +186.6%] |
| UFC-SIG-3G-U-6F | PP6F | 680 | 48.5% | +59.2% | [+31.3%, +85.8%] | 4.03x | 13.69x | 0.628x | +19.4% | +95.7% [+73.9%, +118.8%] |
| CTRL-6P-U | PP6F | 680 | 48.5% | -36.5% | [-44.8%, -28.0%] | 1.15x | 49.46x | 1.576x | -52.4% | - |
| XCARD-6P-U | PP6F | 750 | 48.5% | +51.0% | [+39.3%, +62.6%] | 3.79x | 14.64x | 0.662x | +13.3% | - |
| UFC-SIG-3G-U-6P | PP6P | 680 | 48.5% | +96.3% | [+59.3%, +134.4%] | 4.03x | 19.10x | 0.509x | +47.2% | +140.3% [+107.9%, +175.2%] |

### primary|tot|oos_exact_485

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-TOT-3G-O-6F | PP6F | 680 | 48.5% | +37.6% | [+13.7%, +63.7%] | 3.31x | 16.27x | 0.727x | +3.2% | +78.2% [+57.4%, +98.8%] |
| CTRL-6P-O | PP6F | 680 | 48.5% | -40.6% | [-47.9%, -33.1%] | 1.04x | 55.14x | 1.684x | -55.5% | - |
| XCARD-6P-O | PP6F | 750 | 48.5% | +25.4% | [+15.8%, +35.6%] | 2.97x | 18.44x | 0.798x | -6.0% | - |
| UFC-TOT-3G-O-6P | PP6P | 680 | 48.5% | +61.5% | [+27.8%, +97.4%] | 3.31x | 23.22x | 0.619x | +21.1% | +111.0% [+81.7%, +143.6%] |
| UFC-TOT-3G-U-6F | PP6F | 680 | 48.5% | +47.4% | [+19.6%, +79.4%] | 3.69x | 15.11x | 0.678x | +10.6% | +86.3% [+63.2%, +112.7%] |
| CTRL-6P-U | PP6F | 680 | 48.5% | -38.9% | [-47.5%, -30.3%] | 1.09x | 52.41x | 1.636x | -54.1% | - |
| XCARD-6P-U | PP6F | 750 | 48.5% | +33.3% | [+23.6%, +43.6%] | 3.22x | 17.04x | 0.750x | -0.1% | - |
| UFC-TOT-3G-U-6P | PP6P | 680 | 48.5% | +79.8% | [+40.7%, +124.6%] | 3.69x | 20.86x | 0.556x | +34.8% | +126.6% [+91.6%, +167.2%] |

### primary|sig|oos_exact_470

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-SIG-3G-O-6F | PP6F | 680 | 47.0% | +42.5% | [+18.0%, +67.0%] | 4.24x | 15.70x | 0.702x | +6.9% | +84.8% [+66.1%, +104.9%] |
| CTRL-6P-O | PP6F | 680 | 47.0% | -42.3% | [-51.2%, -32.3%] | 1.27x | 55.97x | 1.732x | -56.7% | - |
| XCARD-6P-O | PP6F | 750 | 47.0% | +38.3% | [+27.3%, +50.5%] | 4.18x | 16.49x | 0.723x | +3.7% | - |
| UFC-SIG-3G-O-6P | PP6P | 680 | 47.0% | +71.4% | [+38.7%, +106.8%] | 4.24x | 21.88x | 0.583x | +28.5% | +120.2% [+93.2%, +151.8%] |
| UFC-SIG-3G-U-6F | PP6F | 680 | 47.0% | +53.0% | [+27.5%, +80.7%] | 4.72x | 14.59x | 0.653x | +14.8% | +97.9% [+75.6%, +120.2%] |
| CTRL-6P-U | PP6F | 680 | 47.0% | -44.9% | [-52.7%, -36.7%] | 1.16x | 60.86x | 1.816x | -58.7% | - |
| XCARD-6P-U | PP6F | 750 | 47.0% | +35.9% | [+24.6%, +46.8%] | 4.06x | 16.81x | 0.736x | +1.9% | - |
| UFC-SIG-3G-U-6P | PP6P | 680 | 47.0% | +91.0% | [+52.9%, +132.6%] | 4.72x | 19.63x | 0.523x | +43.3% | +144.0% [+111.0%, +181.6%] |

### primary|tot|oos_exact_470

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-TOT-3G-O-6F | PP6F | 680 | 47.0% | +14.1% | [-6.8%, +37.8%] | 3.20x | 20.91x | 0.876x | -14.4% | +61.1% [+42.4%, +81.3%] |
| CTRL-6P-O | PP6F | 680 | 47.0% | -47.0% | [-54.7%, -38.8%] | 1.11x | 64.18x | 1.887x | -60.3% | - |
| XCARD-6P-O | PP6F | 751 | 47.0% | +8.7% | [+0.3%, +17.2%] | 3.04x | 22.34x | 0.920x | -18.5% | - |
| UFC-TOT-3G-O-6P | PP6P | 680 | 47.0% | +29.3% | [-0.5%, +61.0%] | 3.20x | 29.01x | 0.774x | -3.1% | +84.3% [+57.2%, +115.1%] |
| UFC-TOT-3G-U-6F | PP6F | 680 | 47.0% | +35.6% | [+8.1%, +63.8%] | 4.09x | 16.93x | 0.738x | +1.7% | +80.4% [+57.7%, +104.7%] |
| CTRL-6P-U | PP6F | 680 | 47.0% | -44.8% | [-52.2%, -36.9%] | 1.20x | 59.65x | 1.813x | -58.6% | - |
| XCARD-6P-U | PP6F | 751 | 47.0% | +21.8% | [+11.9%, +32.4%] | 3.52x | 19.26x | 0.821x | -8.7% | - |
| UFC-TOT-3G-U-6P | PP6P | 680 | 47.0% | +65.4% | [+27.1%, +109.4%] | 4.09x | 22.67x | 0.604x | +24.1% | +116.9% [+81.6%, +153.3%] |

### primary|sig|cal_disc_50

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-SIG-3G-O-6F | PP6F | 680 | 48.1% | +60.1% | [+34.7%, +88.2%] | 4.26x | 13.58x | 0.625x | +20.0% | +100.2% [+79.0%, +123.2%] |
| CTRL-6P-O | PP6F | 680 | 48.1% | -40.1% | [-48.2%, -31.4%] | 1.10x | 54.40x | 1.670x | -55.1% | - |
| XCARD-6P-O | PP6F | 750 | 48.1% | +49.6% | [+38.9%, +60.5%] | 3.93x | 14.77x | 0.668x | +12.2% | - |
| UFC-SIG-3G-O-6P | PP6P | 680 | 48.1% | +97.2% | [+60.5%, +135.4%] | 4.26x | 19.02x | 0.507x | +47.9% | +146.0% [+114.4%, +178.0%] |
| UFC-SIG-3G-U-6F | PP6F | 680 | 51.9% | +123.0% | [+88.3%, +157.3%] | 3.91x | 8.92x | 0.448x | +67.3% | +130.5% [+104.2%, +159.4%] |
| CTRL-6P-U | PP6F | 680 | 51.9% | -7.5% | [-19.1%, +4.8%] | 1.23x | 28.11x | 1.081x | -30.6% | - |
| XCARD-6P-U | PP6F | 750 | 51.9% | +108.8% | [+94.4%, +122.9%] | 3.62x | 9.67x | 0.479x | +56.6% | - |
| UFC-SIG-3G-U-6P | PP6P | 680 | 51.9% | +187.0% | [+142.1%, +238.7%] | 3.91x | 13.07x | 0.348x | +115.2% | +197.0% [+155.4%, +239.5%] |

### primary|tot|cal_disc_50

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-TOT-3G-O-6F | PP6F | 680 | 54.0% | +123.5% | [+91.9%, +156.3%] | 3.02x | 8.47x | 0.447x | +67.6% | +116.3% [+90.3%, +144.4%] |
| CTRL-6P-O | PP6F | 680 | 54.0% | +7.2% | [-4.9%, +19.7%] | 1.13x | 22.43x | 0.933x | -19.6% | - |
| XCARD-6P-O | PP6F | 750 | 54.0% | +107.2% | [+93.4%, +122.2%] | 2.77x | 9.38x | 0.483x | +55.4% | - |
| UFC-TOT-3G-O-6P | PP6P | 680 | 54.0% | +180.1% | [+133.4%, +226.8%] | 3.02x | 13.39x | 0.357x | +110.1% | +175.1% [+138.6%, +217.7%] |
| UFC-TOT-3G-U-6F | PP6F | 680 | 46.0% | +28.0% | [+1.2%, +56.3%] | 4.39x | 18.29x | 0.781x | -4.0% | +83.6% [+61.4%, +107.9%] |
| CTRL-6P-U | PP6F | 680 | 46.0% | -55.7% | [-62.1%, -49.1%] | 0.95x | 86.43x | 2.255x | -66.7% | - |
| XCARD-6P-U | PP6F | 750 | 46.0% | +13.7% | [+5.0%, +22.7%] | 3.74x | 21.14x | 0.880x | -14.7% | - |
| UFC-TOT-3G-U-6P | PP6P | 680 | 46.0% | +56.4% | [+19.8%, +98.2%] | 4.39x | 23.98x | 0.639x | +17.3% | +122.4% [+88.2%, +160.6%] |

### primary|sig|wy_exact_485

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-SIG-3G-O-6F | PP6F | 680 | 48.5% | +60.0% | [+32.2%, +88.6%] | 4.03x | 13.58x | 0.625x | +20.0% | +100.2% [+77.6%, +125.1%] |
| CTRL-6P-O | PP6F | 680 | 48.5% | -40.2% | [-48.2%, -31.5%] | 1.02x | 55.26x | 1.673x | -55.2% | - |
| XCARD-6P-O | PP6F | 750 | 48.5% | +50.2% | [+38.9%, +61.5%] | 3.74x | 14.72x | 0.666x | +12.6% | - |
| UFC-SIG-3G-O-6P | PP6P | 680 | 48.5% | +97.0% | [+58.4%, +139.4%] | 4.03x | 19.04x | 0.508x | +47.7% | +147.1% [+112.3%, +187.6%] |
| UFC-SIG-3G-U-6F | PP6F | 680 | 48.5% | +56.9% | [+31.5%, +84.1%] | 3.96x | 13.96x | 0.637x | +17.7% | +98.9% [+77.5%, +121.4%] |
| CTRL-6P-U | PP6F | 680 | 48.5% | -42.0% | [-49.9%, -33.8%] | 0.98x | 57.75x | 1.724x | -56.5% | - |
| XCARD-6P-U | PP6F | 750 | 48.5% | +48.2% | [+37.3%, +59.1%] | 3.68x | 14.94x | 0.675x | +11.1% | - |
| UFC-SIG-3G-U-6P | PP6P | 680 | 48.5% | +93.5% | [+56.5%, +133.0%] | 3.96x | 19.38x | 0.517x | +45.1% | +145.4% [+113.5%, +179.7%] |

### primary|tot|wy_exact_485

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-TOT-3G-O-6F | PP6F | 680 | 48.5% | +28.3% | [+6.1%, +50.4%] | 3.01x | 17.78x | 0.780x | -3.8% | +71.5% [+53.8%, +92.3%] |
| CTRL-6P-O | PP6F | 680 | 48.5% | -43.3% | [-50.5%, -35.3%] | 0.98x | 59.04x | 1.762x | -57.4% | - |
| XCARD-6P-O | PP6F | 751 | 48.5% | +23.0% | [+13.7%, +32.6%] | 2.88x | 18.88x | 0.813x | -7.8% | - |
| UFC-TOT-3G-O-6P | PP6P | 680 | 48.5% | +46.9% | [+17.9%, +78.9%] | 3.01x | 25.53x | 0.681x | +10.2% | +99.3% [+72.5%, +131.1%] |
| UFC-TOT-3G-U-6F | PP6F | 680 | 48.5% | +39.9% | [+12.0%, +70.0%] | 3.45x | 16.12x | 0.715x | +5.0% | +83.5% [+61.3%, +110.1%] |
| CTRL-6P-U | PP6F | 680 | 48.5% | -43.5% | [-50.8%, -36.0%] | 0.98x | 59.09x | 1.770x | -57.6% | - |
| XCARD-6P-U | PP6F | 751 | 48.5% | +27.7% | [+18.3%, +36.8%] | 3.04x | 18.01x | 0.783x | -4.2% | - |
| UFC-TOT-3G-U-6P | PP6P | 680 | 48.5% | +68.8% | [+30.8%, +115.1%] | 3.45x | 22.22x | 0.593x | +26.6% | +120.9% [+87.3%, +161.0%] |

### primary|sig|causal_thr_485

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-SIG-3G-O-6F | PP6F | 680 | 47.0% | +42.9% | [+19.6%, +66.6%] | 4.27x | 15.68x | 0.700x | +7.2% | +84.5% [+65.6%, +103.8%] |
| CTRL-6P-O | PP6F | 680 | 47.0% | -41.6% | [-50.1%, -32.6%] | 1.30x | 54.58x | 1.712x | -56.2% | - |
| XCARD-6P-O | PP6F | 750 | 47.0% | +39.0% | [+29.2%, +49.9%] | 4.18x | 16.34x | 0.719x | +4.2% | - |
| UFC-SIG-3G-O-6P | PP6P | 680 | 47.0% | +72.5% | [+41.8%, +108.5%] | 4.27x | 21.74x | 0.580x | +29.4% | +119.8% [+92.2%, +150.0%] |
| UFC-SIG-3G-U-6F | PP6F | 680 | 50.4% | +87.2% | [+56.4%, +117.5%] | 3.81x | 11.10x | 0.534x | +40.4% | +114.1% [+90.1%, +140.4%] |
| CTRL-6P-U | PP6F | 680 | 50.4% | -27.0% | [-36.6%, -17.2%] | 1.06x | 40.45x | 1.370x | -45.2% | - |
| XCARD-6P-U | PP6F | 750 | 50.4% | +72.9% | [+59.8%, +85.6%] | 3.45x | 12.14x | 0.578x | +29.7% | - |
| UFC-SIG-3G-U-6P | PP6P | 680 | 50.4% | +135.1% | [+93.4%, +180.2%] | 3.81x | 15.95x | 0.425x | +76.4% | +169.6% [+131.3%, +209.5%] |

### primary|tot|causal_thr_485

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-TOT-3G-O-6F | PP6F | 680 | 50.5% | +63.8% | [+36.7%, +91.9%] | 3.14x | 12.82x | 0.611x | +22.8% | +84.4% [+63.2%, +108.0%] |
| CTRL-6P-O | PP6F | 680 | 50.5% | -20.7% | [-30.9%, -9.2%] | 1.19x | 35.43x | 1.261x | -40.5% | - |
| XCARD-6P-O | PP6F | 750 | 50.5% | +59.6% | [+47.3%, +73.1%] | 3.08x | 13.37x | 0.627x | +19.7% | - |
| UFC-TOT-3G-O-6P | PP6P | 680 | 50.5% | +96.3% | [+59.8%, +135.9%] | 3.14x | 19.10x | 0.509x | +47.2% | +122.0% [+90.8%, +156.3%] |
| UFC-TOT-3G-U-6F | PP6F | 680 | 46.6% | +30.7% | [+5.5%, +61.1%] | 4.10x | 17.71x | 0.765x | -2.0% | +78.5% [+56.3%, +102.3%] |
| CTRL-6P-U | PP6F | 680 | 46.6% | -47.8% | [-54.4%, -40.6%] | 1.13x | 66.29x | 1.917x | -60.9% | - |
| XCARD-6P-U | PP6F | 750 | 46.6% | +21.7% | [+11.8%, +31.8%] | 3.73x | 19.32x | 0.821x | -8.7% | - |
| UFC-TOT-3G-U-6P | PP6P | 680 | 46.6% | +57.9% | [+23.0%, +98.3%] | 4.10x | 23.74x | 0.633x | +18.5% | +114.5% [+82.2%, +153.3%] |

## 6. Other payouts and topologies (primary OOS, Significant Strikes)

### primary|sig|oos_exact_485

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-SIG-5P-O-PP5F | PP5F | 680 | 48.6% | +14.0% | [-0.3%, +28.8%] | 2.67x | 8.07x | 0.877x | -14.5% | +41.9% [+30.6%, +53.3%] |
| UFC-SIG-5P-O-UD5I | UD5I | 680 | 48.6% | +12.0% | [-2.1%, +26.6%] | 2.67x | 8.34x | 0.893x | -16.0% | +44.3% [+33.6%, +56.5%] |
| CTRL-5P-O | PP5F | 680 | 48.6% | -28.0% | [-33.2%, -22.2%] | 1.13x | 19.15x | 1.388x | -46.0% | - |
| UFC-SIG-2G-O-4P | PP4P | 1082 | 48.5% | +41.4% | [+25.8%, +58.0%] | 2.56x | 7.07x | 0.707x | +6.1% | +81.7% [+68.5%, +94.1%] |
| UFC-SIG-2G-O-4F | PP4F | 1082 | 48.5% | +10.5% | [+0.2%, +20.8%] | 2.56x | 5.26x | 0.905x | -17.1% | +39.6% [+32.3%, +46.8%] |
| UFC-SIG-5P-U-PP5F | PP5F | 680 | 48.4% | +10.9% | [-2.8%, +25.2%] | 2.65x | 8.46x | 0.902x | -16.8% | +41.0% [+31.4%, +50.9%] |
| UFC-SIG-5P-U-UD5I | UD5I | 680 | 48.4% | +8.3% | [-5.2%, +22.5%] | 2.65x | 8.83x | 0.924x | -18.8% | +43.2% [+33.1%, +53.9%] |
| CTRL-5P-U | PP5F | 680 | 48.4% | -30.2% | [-35.4%, -24.9%] | 1.09x | 20.35x | 1.432x | -47.6% | - |
| UFC-SIG-2G-U-4P | PP4P | 1082 | 48.5% | +41.8% | [+25.4%, +59.1%] | 2.57x | 7.05x | 0.705x | +6.4% | +83.1% [+69.5%, +97.2%] |
| UFC-SIG-2G-U-4F | PP4F | 1082 | 48.5% | +11.2% | [+1.1%, +21.7%] | 2.57x | 5.21x | 0.899x | -16.6% | +40.4% [+33.0%, +47.7%] |

### primary|sig|wy_exact_485

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| UFC-SIG-5P-O-PP5F | PP5F | 680 | 48.6% | +12.0% | [-1.5%, +26.3%] | 2.60x | 8.30x | 0.893x | -16.0% | +42.4% [+31.6%, +53.8%] |
| UFC-SIG-5P-O-UD5I | UD5I | 680 | 48.6% | +9.4% | [-4.1%, +24.0%] | 2.60x | 8.67x | 0.914x | -18.0% | +44.8% [+33.3%, +57.0%] |
| CTRL-5P-O | PP5F | 680 | 48.6% | -30.3% | [-35.2%, -25.6%] | 1.05x | 20.65x | 1.435x | -47.7% | - |
| UFC-SIG-2G-O-4P | PP4P | 1082 | 48.5% | +35.1% | [+20.0%, +50.3%] | 2.44x | 7.40x | 0.740x | +1.3% | +78.6% [+66.9%, +91.1%] |
| UFC-SIG-2G-O-4F | PP4F | 1082 | 48.5% | +7.6% | [-1.8%, +17.4%] | 2.44x | 5.44x | 0.930x | -19.3% | +38.2% [+32.0%, +45.3%] |
| UFC-SIG-5P-U-PP5F | PP5F | 680 | 48.4% | +7.0% | [-6.1%, +20.6%] | 2.52x | 8.95x | 0.935x | -19.8% | +39.9% [+29.5%, +50.7%] |
| UFC-SIG-5P-U-UD5I | UD5I | 680 | 48.4% | +4.4% | [-9.0%, +19.0%] | 2.52x | 9.35x | 0.958x | -21.7% | +41.8% [+30.6%, +53.2%] |
| CTRL-5P-U | PP5F | 680 | 48.4% | -32.9% | [-37.6%, -28.2%] | 1.00x | 22.43x | 1.490x | -49.7% | - |
| UFC-SIG-2G-U-4P | PP4P | 1082 | 48.5% | +40.6% | [+24.9%, +56.7%] | 2.54x | 7.11x | 0.711x | +5.5% | +85.0% [+72.0%, +98.2%] |
| UFC-SIG-2G-U-4F | PP4F | 1082 | 48.5% | +10.2% | [+0.4%, +20.3%] | 2.54x | 5.27x | 0.907x | -17.3% | +41.1% [+34.1%, +48.2%] |

5-pick slips carry only two correlated pairs plus one unpaired leg, and their CIs mostly touch or cross zero at 48.5%. 2-fight 4-Power is positive; 4-Flex is thin.

## 7. Sample selection: debut / low-prior fighters (48.5%)

| Topology | Payout | Slips / partition | Mean leg HR | ROI | 95% card-cluster CI | Lift | beTop | beScale | ROI @ 0.75x all-payout | Diff vs shuffled ctrl |
|---|---|---:|---:|---:|---|---:|---:|---:|---:|---|
| all_shrunk|sig|oos_exact_485 UFC-SIG-3G-O-6F | PP6F | 1083 | 48.5% | +48.8% | [+29.9%, +69.8%] | 3.70x | 14.84x | 0.672x | +11.6% | +88.8% [+72.2%, +106.1%] |
| all_shrunk|sig|oos_exact_485 UFC-SIG-3G-U-6F | PP6F | 1083 | 48.5% | +47.7% | [+29.0%, +66.9%] | 3.66x | 14.99x | 0.677x | +10.8% | +85.5% [+69.5%, +102.3%] |
| all_shrunk|tot|oos_exact_485 UFC-TOT-3G-O-6F | PP6F | 1083 | 48.5% | +36.1% | [+17.1%, +55.5%] | 3.29x | 16.56x | 0.735x | +2.0% | +78.3% [+62.2%, +94.9%] |
| all_shrunk|tot|oos_exact_485 UFC-TOT-3G-U-6F | PP6F | 1083 | 48.5% | +37.9% | [+18.5%, +59.9%] | 3.36x | 16.31x | 0.725x | +3.5% | +75.0% [+57.8%, +91.0%] |
| lowprior|sig|oos_exact_485 UFC-SIG-3G-O-6F | PP6F | 320 | 48.5% | +58.3% | [+11.4%, +109.4%] | 3.98x | 13.65x | 0.632x | +18.7% | +92.1% [+51.0%, +137.8%] |
| lowprior|sig|oos_exact_485 UFC-SIG-3G-U-6F | PP6F | 320 | 48.5% | +53.8% | [+12.2%, +101.4%] | 3.82x | 14.13x | 0.650x | +15.4% | +90.2% [+57.5%, +128.3%] |
| lowprior|tot|oos_exact_485 UFC-TOT-3G-O-6F | PP6F | 320 | 48.5% | +62.1% | [+14.0%, +114.0%] | 4.21x | 13.55x | 0.617x | +21.6% | +103.7% [+62.9%, +148.5%] |
| lowprior|tot|oos_exact_485 UFC-TOT-3G-U-6F | PP6F | 320 | 48.5% | +33.2% | [-5.9%, +77.7%] | 3.23x | 17.06x | 0.751x | -0.1% | +78.7% [+46.1%, +117.5%] |

## 8. Structural splits (primary; thresholds from the full primary OOS)

Cards almost never hold three 5-round bouts (OOS: 228 cards with one, 55 with two, 6 with three), so a 5R-only 6-pick is unbuildable. 5R_incl keeps same-card slips that contain at least one 5-round bout. Weight-class splits keep only fights in that class group on the same card.

| Split | Fights | Topology | Slips / partition | Mean leg HR | ROI | 95% CI | beScale |
|---|---:|---|---:|---:|---:|---|---:|
| 3R|sig|oos_exact_485 | 1973 | UFC-SIG-3G-O-6F | 553 | 48.1% | +53.3% | [+25.7%, +83.7%] | 0.652x |
| 3R|sig|oos_exact_485 | 1973 | UFC-SIG-3G-U-6F | 553 | 48.8% | +79.4% | [+47.2%, +117.2%] | 0.557x |
| 3R|sig|cal_disc_50 | 1973 | UFC-SIG-3G-O-6F | 553 | 47.7% | +50.0% | [+23.0%, +79.4%] | 0.667x |
| 3R|sig|cal_disc_50 | 1973 | UFC-SIG-3G-U-6F | 553 | 52.3% | +120.0% | [+80.1%, +160.8%] | 0.455x |
| 3R|tot|oos_exact_485 | 1973 | UFC-TOT-3G-O-6F | 553 | 47.7% | +19.6% | [-4.1%, +45.4%] | 0.836x |
| 3R|tot|oos_exact_485 | 1973 | UFC-TOT-3G-U-6F | 553 | 49.2% | +56.9% | [+24.7%, +94.1%] | 0.638x |
| 3R|tot|cal_disc_50 | 1973 | UFC-TOT-3G-O-6F | 553 | 53.5% | +92.0% | [+61.9%, +126.0%] | 0.521x |
| 3R|tot|cal_disc_50 | 1973 | UFC-TOT-3G-U-6F | 553 | 46.5% | +34.4% | [+6.0%, +68.3%] | 0.744x |
| finish_heavy_wc|sig|oos_exact_485 | 647 | UFC-SIG-3G-O-6F | 117 | 48.2% | -6.2% | [-62.1%, +64.9%] | 1.067x |
| finish_heavy_wc|sig|oos_exact_485 | 647 | UFC-SIG-3G-U-6F | 117 | 48.8% | +83.3% | [-0.4%, +187.1%] | 0.546x |
| finish_heavy_wc|sig|cal_disc_50 | 647 | UFC-SIG-3G-O-6F | 117 | 47.8% | -9.6% | [-65.6%, +61.2%] | 1.106x |
| finish_heavy_wc|sig|cal_disc_50 | 647 | UFC-SIG-3G-U-6F | 117 | 52.2% | +141.9% | [+43.9%, +259.2%] | 0.413x |
| finish_heavy_wc|tot|oos_exact_485 | 647 | UFC-TOT-3G-O-6F | 117 | 45.5% | -46.9% | [-83.5%, +7.7%] | 1.884x |
| finish_heavy_wc|tot|oos_exact_485 | 647 | UFC-TOT-3G-U-6F | 117 | 51.9% | +112.8% | [+17.9%, +223.2%] | 0.470x |
| finish_heavy_wc|tot|cal_disc_50 | 647 | UFC-TOT-3G-O-6F | 117 | 50.5% | -32.0% | [-68.5%, +21.8%] | 1.470x |
| finish_heavy_wc|tot|cal_disc_50 | 647 | UFC-TOT-3G-U-6F | 117 | 49.5% | +77.5% | [-6.1%, +179.2%] | 0.563x |
| decision_heavy_wc|sig|oos_exact_485 | 805 | UFC-SIG-3G-O-6F | 162 | 47.0% | -11.6% | [-49.3%, +35.9%] | 1.131x |
| decision_heavy_wc|sig|oos_exact_485 | 805 | UFC-SIG-3G-U-6F | 162 | 49.5% | +39.7% | [-10.4%, +102.8%] | 0.716x |
| decision_heavy_wc|sig|cal_disc_50 | 805 | UFC-SIG-3G-O-6F | 162 | 46.7% | -19.4% | [-48.8%, +15.2%] | 1.240x |
| decision_heavy_wc|sig|cal_disc_50 | 805 | UFC-SIG-3G-U-6F | 162 | 53.3% | +137.6% | [+56.7%, +224.3%] | 0.421x |
| decision_heavy_wc|tot|oos_exact_485 | 805 | UFC-TOT-3G-O-6F | 162 | 49.4% | +6.6% | [-37.7%, +65.7%] | 0.938x |
| decision_heavy_wc|tot|oos_exact_485 | 805 | UFC-TOT-3G-U-6F | 162 | 47.1% | -1.9% | [-38.9%, +44.5%] | 1.019x |
| decision_heavy_wc|tot|cal_disc_50 | 805 | UFC-TOT-3G-O-6F | 162 | 56.0% | +92.8% | [+24.2%, +166.4%] | 0.519x |
| decision_heavy_wc|tot|cal_disc_50 | 805 | UFC-TOT-3G-U-6F | 162 | 44.0% | -24.4% | [-60.1%, +20.7%] | 1.322x |
| 5R_incl|sig|oos_exact_485 | 349 | UFC-SIG-3G-O-6F | 287 | 48.5% | +73.8% | [+38.0%, +112.8%] | 0.575x |
| 5R_incl|sig|oos_exact_485 | 349 | UFC-SIG-3G-U-6F | 287 | 48.5% | +54.5% | [+19.9%, +93.8%] | 0.647x |
| 5R_incl|sig|cal_disc_50 | 349 | UFC-SIG-3G-O-6F | 290 | 48.1% | +73.8% | [+39.7%, +110.8%] | 0.575x |
| 5R_incl|sig|cal_disc_50 | 349 | UFC-SIG-3G-U-6F | 290 | 51.9% | +108.2% | [+65.9%, +156.4%] | 0.480x |
| 5R_incl|tot|oos_exact_485 | 349 | UFC-TOT-3G-O-6F | 288 | 48.5% | +61.4% | [+26.9%, +97.9%] | 0.620x |
| 5R_incl|tot|oos_exact_485 | 349 | UFC-TOT-3G-U-6F | 288 | 48.5% | +54.0% | [+16.2%, +96.5%] | 0.650x |
| 5R_incl|tot|cal_disc_50 | 349 | UFC-TOT-3G-O-6F | 290 | 54.0% | +152.1% | [+105.9%, +202.6%] | 0.397x |
| 5R_incl|tot|cal_disc_50 | 349 | UFC-TOT-3G-U-6F | 290 | 46.0% | +26.7% | [-11.2%, +70.7%] | 0.789x |
| 5R_only|sig|oos_exact_485 | 349 | UFC-SIG-3G-O-6F | 6 | 50.7% | -26.7% | [-93.3%, +40.0%] | 1.364x |
| 5R_only|sig|oos_exact_485 | 349 | UFC-SIG-3G-U-6F | 6 | 46.8% | +323.3% | [-100.0%, +1156.7%] | 0.236x |
| 5R_only|tot|oos_exact_485 | 349 | UFC-TOT-3G-O-6F | 6 | 52.9% | -26.7% | [-93.3%, +46.7%] | 1.364x |
| 5R_only|tot|oos_exact_485 | 349 | UFC-TOT-3G-U-6F | 6 | 44.4% | +316.7% | [-100.0%, +1150.0%] | 0.240x |

IS (2014-2019) versions of the same splits, 48.5%:

| IS split | Topology | Slips / partition | ROI | 95% CI | beScale |
|---|---|---:|---:|---|---:|
| 3R|sig | UFC-SIG-3G-O-6F | 382 | +74.4% | [+36.4%, +115.5%] | 0.574x |
| 3R|sig | UFC-SIG-3G-U-6F | 382 | +40.3% | [+4.0%, +82.5%] | 0.713x |
| 3R|tot | UFC-TOT-3G-O-6F | 382 | +45.4% | [+7.9%, +88.9%] | 0.688x |
| 3R|tot | UFC-TOT-3G-U-6F | 382 | +33.1% | [-1.5%, +73.1%] | 0.751x |
| 5R|sig | UFC-SIG-3G-O-6F | 3 | -33.3% | [-100.0%, +100.0%] | 1.500x |
| 5R|sig | UFC-SIG-3G-U-6F | 3 | +746.7% | [-100.0%, +2400.0%] | 0.118x |
| 5R|tot | UFC-TOT-3G-O-6F | 3 | +733.3% | [-100.0%, +2400.0%] | 0.120x |
| 5R|tot | UFC-TOT-3G-U-6F | 3 | +746.7% | [-100.0%, +2400.0%] | 0.118x |
| finish_heavy_wc|sig | UFC-SIG-3G-O-6F | 73 | -24.2% | [-79.8%, +59.6%] | 1.320x |
| finish_heavy_wc|sig | UFC-SIG-3G-U-6F | 73 | -29.9% | [-55.4%, -0.6%] | 1.427x |
| finish_heavy_wc|tot | UFC-TOT-3G-O-6F | 73 | +1.5% | [-79.1%, +111.3%] | 0.986x |
| finish_heavy_wc|tot | UFC-TOT-3G-U-6F | 73 | +6.0% | [-53.2%, +91.9%] | 0.943x |
| decision_heavy_wc|sig | UFC-SIG-3G-O-6F | 58 | +76.2% | [-29.1%, +212.4%] | 0.567x |
| decision_heavy_wc|sig | UFC-SIG-3G-U-6F | 58 | +102.3% | [-29.1%, +269.4%] | 0.494x |
| decision_heavy_wc|tot | UFC-TOT-3G-O-6F | 58 | +254.6% | [+65.2%, +484.3%] | 0.282x |
| decision_heavy_wc|tot | UFC-TOT-3G-U-6F | 58 | +46.7% | [-51.5%, +177.0%] | 0.682x |
| 5R_incl|sig | UFC-SIG-3G-O-6F | 210 | +22.8% | [-9.6%, +57.9%] | 0.814x |
| 5R_incl|sig | UFC-SIG-3G-U-6F | 210 | +84.9% | [+34.6%, +142.8%] | 0.541x |
| 5R_incl|tot | UFC-TOT-3G-O-6F | 212 | +51.4% | [+6.6%, +102.9%] | 0.660x |
| 5R_incl|tot | UFC-TOT-3G-U-6F | 212 | +80.5% | [+30.8%, +141.5%] | 0.554x |

Neither weight-class split beats the unsplit stack, and both are noisy because requiring three same-class fights on one card cuts the sample sharply. The finish-heavy LESS side is positive but with wide CIs. No split is worth selecting.

## 9. Year-by-year OOS stability (primary, 6-Flex)

Pooled-OOS 48.5% thresholds:

| Year | Stat | 3G MORE ROI | MORE leg HR | 3G LESS ROI | LESS leg HR |
|---|---|---|---:|---|---:|
| 2020 | SIG | +134.6% [+36.3%, +262.8%] | 53.4% | -31.6% [-65.7%, +10.5%] | 42.2% |
| 2020 | TOT | +105.2% [+16.0%, +215.5%] | 52.8% | -1.4% [-51.1%, +62.2%] | 43.6% |
| 2021 | SIG | +122.9% [+33.3%, +222.8%] | 52.5% | +24.3% [-39.3%, +108.6%] | 44.5% |
| 2021 | TOT | +111.1% [+33.5%, +204.8%] | 53.9% | +49.8% [-37.4%, +174.6%] | 43.6% |
| 2022 | SIG | +75.8% [+13.2%, +142.8%] | 48.8% | +96.5% [+21.9%, +177.6%] | 48.3% |
| 2022 | TOT | +25.9% [-22.3%, +82.7%] | 48.3% | +71.3% [-3.4%, +160.6%] | 48.3% |
| 2023 | SIG | +80.6% [+10.9%, +166.2%] | 49.4% | +25.2% [-25.7%, +94.0%] | 47.5% |
| 2023 | TOT | +28.1% [-33.2%, +104.6%] | 49.2% | +31.9% [-33.5%, +120.0%] | 48.0% |
| 2024 | SIG | +30.8% [-12.6%, +74.8%] | 49.4% | +36.8% [-17.0%, +95.2%] | 48.5% |
| 2024 | TOT | +4.9% [-38.0%, +54.4%] | 48.6% | -6.7% [-42.4%, +35.0%] | 48.6% |
| 2025 | SIG | +45.8% [-30.4%, +142.4%] | 43.9% | +135.0% [+55.3%, +222.1%] | 53.7% |
| 2025 | TOT | +21.3% [-39.5%, +97.0%] | 43.6% | +104.4% [+25.3%, +201.6%] | 53.4% |
| 2026 | SIG | -14.2% [-44.9%, +18.9%] | 43.4% | +101.2% [+35.8%, +173.6%] | 53.0% |
| 2026 | TOT | -42.0% [-61.6%, -21.1%] | 44.4% | +59.9% [-0.3%, +125.9%] | 52.6% |

Within-year 48.5% thresholds:

| Year | Stat | 3G MORE ROI | 3G LESS ROI |
|---|---|---|---|
| 2020 | SIG | +49.9% [-14.1%, +139.6%] | +64.0% [-14.1%, +166.3%] |
| 2020 | TOT | +27.6% [-41.5%, +123.2%] | +13.1% [-32.3%, +63.8%] |
| 2021 | SIG | +58.2% [+2.5%, +121.9%] | +56.5% [-13.4%, +144.6%] |
| 2021 | TOT | +40.3% [-21.6%, +120.1%] | +92.6% [-5.9%, +222.0%] |
| 2022 | SIG | +71.3% [+7.1%, +141.0%] | +77.9% [+14.1%, +146.5%] |
| 2022 | TOT | +23.6% [-21.5%, +75.4%] | +62.6% [-13.5%, +148.8%] |
| 2023 | SIG | +68.2% [+4.4%, +140.0%] | +63.4% [-2.4%, +151.8%] |
| 2023 | TOT | +37.0% [-24.0%, +114.8%] | +44.1% [-24.6%, +129.2%] |
| 2024 | SIG | +15.0% [-28.1%, +68.2%] | +40.6% [-18.7%, +107.6%] |
| 2024 | TOT | +8.0% [-40.8%, +64.9%] | -0.8% [-34.2%, +40.8%] |
| 2025 | SIG | +111.7% [+10.8%, +235.2%] | +73.8% [+4.5%, +159.1%] |
| 2025 | TOT | +47.7% [-9.9%, +112.7%] | +40.2% [-22.3%, +125.6%] |
| 2026 | SIG | +22.2% [-21.1%, +68.4%] | +36.9% [-19.2%, +100.6%] |
| 2026 | TOT | +12.5% [-30.2%, +60.1%] | +25.7% [-18.0%, +78.4%] |

The IS-fitted line level drifts: the median Sig Strikes residual moves from -1.0 in 2020 to -10.3 in 2025. With one pooled threshold, MORE legs hit ~53% in 2020-2021 and ~43% in 2025-2026, so MORE stacks look great early and flat late, and LESS stacks do the reverse. A real book re-centres its lines, so the within-year rows are the fairer read: both directions are positive in every OOS year for Sig Strikes, weakest in 2024 and 2026.

## 10. Haircut frontier (primary OOS, Sig Strikes, 6-Flex, all payouts scaled)

| Regime / topology | beScale | 0.85x | 0.75x | 0.65x | 0.55x |
|---|---:|---:|---:|---:|---:|
| oos_exact_485 UFC-SIG-3G-O-6F | 0.601x | +41.3% | +24.7% | +8.1% | -8.5% |
| oos_exact_485 UFC-SIG-3G-U-6F | 0.628x | +35.3% | +19.4% | +3.5% | -12.4% |
| wy_exact_485 UFC-SIG-3G-O-6F | 0.625x | +36.0% | +20.0% | +4.0% | -12.0% |
| wy_exact_485 UFC-SIG-3G-U-6F | 0.637x | +33.4% | +17.7% | +2.0% | -13.7% |
| cal_disc_50 UFC-SIG-3G-O-6F | 0.625x | +36.0% | +20.0% | +4.0% | -12.0% |
| cal_disc_50 UFC-SIG-3G-U-6F | 0.448x | +89.6% | +67.3% | +45.0% | +22.7% |
| oos_exact_470 UFC-SIG-3G-O-6F | 0.702x | +21.1% | +6.9% | -7.4% | -21.6% |
| oos_exact_470 UFC-SIG-3G-U-6F | 0.653x | +30.1% | +14.8% | -0.5% | -15.8% |

## 11. Critical assessment

- The correlation is real and large, and it comes from the shared fight clock, as hypothesised. It survives vig, heavy-vig 47% legs, discrete lines, and year re-centring.
- The margin is moderate: beScale ~0.60-0.64x at 48.5%. If PrizePicks or Underdog cut correlated same-fight opponent pairs by more than ~35-40%, the edge is gone. Same-game correlation adjustments on DFS apps are often steep, and some apps restrict opposing players; this is the gating unknown.
- Synthetic lines: books set strike lines with pace, opponent style, and finish odds. If real lines already centre each fighter better, leg-level mispricing is not the issue (the stack does not rely on it), but a sharper line can change residual shape. Archived real lines are needed.
- Discrete .5 LESS results are inflated by line placement: IS-calibrated discrete Sig Strikes LESS legs hit ~51.9% OOS, so part of that ROI is a directional lean, not correlation.
- Year drift in the synthetic line level makes pooled-threshold yearly results swing between MORE and LESS; do not read 2020-2021 MORE or 2025-2026 LESS as a directional signal.
- 2026 YTD is the weakest OOS year on within-year thresholds (Sig MORE +22%, LESS +37%, CIs span zero).

## 12. Open questions and next tests

1. Signed-in correlation-adjusted multipliers for Fighter A + Fighter B Significant Strikes on the same slip, both MORE and both LESS, once UFC cards are posted in January 2027.
2. Whether the apps allow both opponents on one slip at all.
3. Validation on archived real PrizePicks/Underdog UFC strike lines instead of synthetic OLS lines.
4. Snapshot standard vs goblin/demon strike-prop mix on the first 2027 card.

Reproduction: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/ufc_significant_strikes_dfs_falsification.py
