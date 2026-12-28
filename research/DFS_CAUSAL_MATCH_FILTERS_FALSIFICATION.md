# Causal Pre-Match Match Filters for CS2 and Soccer DFS Correlation Stacks

Zero-download falsification on cached panels only (data/spl155/, data/spl153/). $0 live capital, $0 paid APIs, $0 BigQuery. Script: research/dfs_causal_match_filters_falsification.py. Summary: data/spl157/results_summary.json.

## Question

Can strictly causal pre-match match filters (features from strictly prior dates, thresholds = IS tertiles/medians, rule selection on IS only) raise OOS ROI and lower beScale for the two leading conditional stacks, or does filtering just shrink the sample / overfit IS?

- CS:GO MR15 CS-ROUND-O: 1 game, 3 Team A MORE + 3 Team B MORE, PrizePicks 6-Flex (25x / 2x / 0.4x). IS 2015-2017 n=5,384, OOS 2018-2020 n=8,852.
- Soccer SOC-PASS-1: 1 game, Home 3 MORE + Away 3 LESS, PrizePicks 6-Flex. Live-board DEF+MID+FWD mix (DMF, OOS n=2,578) and TOP3 mix (OOS n=2,822).

Primary regime: oos_exact_485 (each leg at 48.5% on the full OOS slate, global threshold). Reference: oos_exact_50.

## Method

- Baselines reproduce the prior runs exactly: CS-ROUND-O +95.45% (beScale 0.512x) at 48.5% and +112.61% at 50%; DMF +68.95% (beScale 0.592x) and +95.98%; TOP3 +151.51% (beScale 0.398x) and +169.74%.
- Raw = filtered subset scored with the same global leg thresholds as the unfiltered baseline. Within-subset leg hit rate (O_HR) shows calibration drift.
- Recalibrated = each leg's threshold is reset inside the filtered subset so every leg hits 48.5% there. This strips marginal miscalibration, so any remaining difference vs the unfiltered baseline is correlation lift. (Like the global oos_exact regime, this is an evaluation device that uses subset outcomes; it is not a line you could post in advance.)
- diff_vs_unfiltered: paired date-clustered bootstrap (2,000 draws), two-sided bootstrap p. BH-FDR across all tested filters within each panel, separately for raw and recalibrated diffs.
- IS selection: the rule with the highest IS ROI (IS legs at 48.5% using IS residual thresholds). A 2-rule intersection among the IS top-5 single rules was also considered, requiring >= 10% of the IS slate.

### Filter features (all strictly pre-match)

CS (no rank columns exist in data/spl155/, so strength is reconstructed from causal team kill history):
- parity_kills: |a_for - b_for|, the causal rolling prior-10 team Maps 1-2 kill totals (the same features the line model uses).
- parity_net: |net kill differential A - net kill differential B|, using causal for/against.
- parity_share: |causal prior-10 kill share A - B| (needs >= 3 prior matches per team; defined on 83% of OOS).
- Team round history from csgo_bo3_map_rounds.parquet, strictly prior dates, last <= 20 maps per team, >= 5 maps for both teams: team_round_std, team_ot_rate (share of maps > 30 rounds), team_close_rate (share of maps with round_diff <= 6), team_round_mean. The rounds file covers only 67.6% of BO3 matches (12% in 2015), so these are defined on 59.6% of IS and 73.3% of OOS matches; undefined matches fall in no bucket.
- Map pool: map_cv_is / map_ot_is = IS-only (2015-2017) per-map round CV and OT rate averaged over (map_1, map_2); map_cv_exp = expanding strictly-prior map CV. There are only ~8 distinct maps, so IS tertiles of map-pair CV are lumpy (low tertile = 50.8% of OOS), and the expanding high tertile holds only 1.5% of OOS because the CV distribution drifted.

Soccer:
- poss_parity: |h_for - a_for| of causal rolling team passes-for.
- pass_vol: vol_mean / vol_max of the two teams' std of team total passes over the prior <= 10 matches (>= 5 required), strictly prior dates.
- pass_pace: h_for + a_for.

## Part 1: CS:GO MR15 CS-ROUND-O (48.5% primary)

Unfiltered OOS: n=8,852, ROI +95.5% [+82.3%, +108.9%], lift 5.12x, beTop 10.68x, beScale 0.512x.

| Filter | IS ROI | OOS n (kept) | raw O_HR | raw ROI [95% CI] | raw diff vs unfiltered [95% CI] | BH q raw | recal ROI | recal diff [95% CI] | BH q recal | recal lift | recal beScale |
|---|---|---|---|---|---|---|---|---|---|---|---|
| parity_kills closest | +110.1% | 3,092 (34.9%) | 0.487 | +93.3% [+71.4, +116.6] | -2.2 [-19.9, +15.1] | 0.839 | +94.3% | -1.1 [-18.1, +16.6] | 0.941 | 5.11 | 0.515 |
| parity_kills lopsided | +113.8% | 2,768 (31.3%) | 0.483 | +87.8% [+67.5, +111.0] | -7.7 [-25.8, +10.4] | 0.717 | +87.2% | -8.3 [-26.7, +10.4] | 0.938 | 4.84 | 0.534 |
| parity_net closest | +104.2% | 3,065 (34.6%) | 0.485 | +76.3% [+56.1, +97.6] | -19.2 [-36.5, -1.7] | 0.578 | +76.8% | -18.7 [-36.2, -1.1] | 0.748 | 4.53 | 0.566 |
| parity_net lopsided | +113.3% | 2,731 (30.9%) | 0.482 | +107.2% [+84.7, +130.8] | +11.7 [-6.7, +30.9] | 0.717 | +110.4% | +14.9 [-4.3, +33.7] | 0.904 | 5.56 | 0.475 |
| parity_share closest | +103.0% | 2,697 (30.5%) | 0.484 | +81.4% [+59.1, +103.1] | -14.0 [-31.5, +4.2] | 0.717 | +84.1% | -11.4 [-30.3, +8.3] | 0.938 | 4.79 | 0.543 |
| parity_share lopsided | +106.5% | 2,276 (25.7%) | 0.481 | +103.1% [+78.0, +130.4] | +7.6 [-13.1, +28.6] | 0.717 | +109.1% | +13.7 [-8.1, +36.6] | 0.938 | 5.53 | 0.478 |
| team_round_std low | +96.4% | 2,193 (24.8%) | 0.485 | +101.5% [+73.0, +130.2] | +6.0 [-17.4, +29.2] | 0.775 | +100.8% | +5.3 [-17.7, +29.9] | 0.938 | 5.28 | 0.498 |
| team_round_std high | +98.3% | 2,060 (23.3%) | 0.485 | +98.0% [+71.1, +125.5] | +2.5 [-21.0, +26.3] | 0.839 | +94.1% | -1.3 [-24.8, +21.2] | 0.941 | 5.08 | 0.515 |
| team_round_std low half | +111.7% | 3,300 (37.3%) | 0.488 | +115.7% [+94.0, +139.4] | +20.3 [+2.9, +37.3] | 0.578 | +113.4% | +18.0 [+0.5, +35.0] | 0.748 | 5.69 | 0.469 |
| team_round_std high half | +99.5% | 3,189 (36.0%) | 0.481 | +85.7% [+64.7, +106.2] | -9.7 [-26.0, +7.4] | 0.717 | +89.7% | -5.8 [-22.6, +11.6] | 0.938 | 4.93 | 0.527 |
| team_ot_rate low | +98.8% | 2,078 (23.5%) | 0.490 | +109.8% [+80.5, +139.4] | +14.4 [-9.7, +38.0] | 0.717 | +103.5% | +8.0 [-15.2, +34.6] | 0.938 | 5.36 | 0.491 |
| team_ot_rate high | +113.6% | 2,000 (22.6%) | 0.478 | +109.4% [+80.7, +137.1] | +13.9 [-10.4, +37.6] | 0.717 | +114.8% | +19.3 [-4.1, +44.5] | 0.904 | 5.76 | 0.466 |
| team_close_rate low | +91.5% | 1,587 (17.9%) | 0.500 | +116.1% [+82.4, +148.6] | +20.6 [-8.1, +47.5] | 0.717 | +92.8% | -2.6 [-29.9, +24.4] | 0.941 | 5.02 | 0.519 |
| team_close_rate mid (IS-selected) | +133.4% | 2,119 (23.9%) | 0.480 | +84.2% [+59.3, +111.5] | -11.2 [-33.0, +10.8] | 0.717 | +88.3% | -7.2 [-29.4, +16.5] | 0.938 | 4.85 | 0.531 |
| team_close_rate high | +91.9% | 2,783 (31.4%) | 0.479 | +105.1% [+82.9, +128.2] | +9.7 [-9.3, +28.2] | 0.717 | +112.0% | +16.5 [-2.5, +36.7] | 0.904 | 5.68 | 0.472 |
| team_round_mean low | +91.4% | 1,641 (18.5%) | 0.496 | +111.8% [+79.6, +144.6] | +16.4 [-10.9, +47.0] | 0.717 | +99.6% | +4.1 [-22.1, +32.9] | 0.938 | 5.24 | 0.501 |
| team_round_mean high | +105.0% | 2,660 (30.0%) | 0.478 | +93.6% [+70.5, +116.9] | -1.8 [-21.5, +17.8] | 0.839 | +103.5% | +8.0 [-11.0, +28.1] | 0.938 | 5.40 | 0.491 |
| map_cv_is low | +95.0% | 4,496 (50.8%) | 0.481 | +89.3% [+71.6, +107.1] | -6.1 [-18.9, +6.8] | 0.717 | +93.6% | -1.8 [-14.8, +11.3] | 0.941 | 5.07 | 0.516 |
| map_cv_is high | +115.0% | 1,697 (19.2%) | 0.491 | +105.6% [+75.4, +136.9] | +10.2 [-17.1, +36.1] | 0.717 | +103.6% | +8.2 [-19.8, +35.1] | 0.938 | 5.39 | 0.491 |
| map_cv_is high half | +123.7% | 2,886 (32.6%) | 0.493 | +102.8% [+77.3, +128.0] | +7.3 [-12.4, +26.2] | 0.717 | +96.3% | +0.9 [-17.6, +20.9] | 0.941 | 5.13 | 0.509 |
| map_ot_is high | +109.1% | 1,527 (17.3%) | 0.483 | +93.1% [+62.2, +125.1] | -2.3 [-29.2, +24.6] | 0.839 | +102.7% | +7.2 [-22.5, +38.3] | 0.938 | 5.37 | 0.493 |
| map_cv_exp high | +113.9% | 130 (1.5%) | 0.456 | +38.8% [-39.0, +138.6] | -56.7 [-137.2, +36.6] | 0.717 | +60.5% | -35.0 [-123.1, +66.6] | 0.938 | 4.16 | 0.623 |

Mid tertiles not shown above are in the JSON; none is significant after BH.

**IS-selected rule (IS only): team_close_rate mid tertile.** OOS it keeps 23.9% of the slate and returns +84.2% raw (diff -11.2 [-33.0, +10.8]) and +88.3% recalibrated (diff -7.2 [-29.4, +16.5]); beScale worsens from 0.512x to 0.543x / 0.531x. By year (raw): 2018 +84.8% vs +83.1% unfiltered, 2019 +82.9% vs +107.1%, 2020 +90.8% vs +95.9%. No 2-rule intersection of the IS top-5 kept >= 10% of IS, so there is no combined filter.

**Verdict CS: NO FILTER IMPROVEMENT.** None of the 34 tested filters has BH q < 0.05 on raw or recalibrated diffs (minimum q 0.578 / 0.748). The one uncorrected positive, team_round_std low half (+20.3 points, uncorrected p 0.026), points the opposite way from the high-volatility hypothesis, was not IS-selected, and fails FDR. Closest-parity matchups do not beat lopsided ones. The pre-match features barely predict realized Maps 1-2 rounds (OOS Spearman with m12_rounds between -0.036 and +0.034), which explains why they cannot sort matches by round-driven correlation.

50% reference: baseline +112.6%, beScale 0.470x. IS-selected rule team_round_std mid: OOS +125.6%, diff +13.0 [-11.2, +36.8], q 0.696; recalibrated diff +13.5 [-11.8, +38.0]. Minimum BH q across filters 0.696 raw / 0.646 recalibrated. Same conclusion.

## Part 2: Soccer SOC-PASS-1 (48.5% primary)

### DEF+MID+FWD (live-board mix)

Unfiltered OOS: n=2,578, ROI +69.0% [+46.2%, +91.5%], lift 4.18x, beTop 12.30x, beScale 0.592x.

| Filter | IS ROI | OOS n (kept) | raw O_HR | raw ROI [95% CI] | raw diff [95% CI] | BH q raw | recal ROI | recal diff [95% CI] | BH q recal | recal lift | recal beScale |
|---|---|---|---|---|---|---|---|---|---|---|---|
| poss_parity closest | +46.1% | 953 (37.0%) | 0.478 | +70.2% [+32.5, +110.3] | +1.2 [-30.7, +32.3] | 0.958 | +79.6% | +10.7 [-20.6, +44.5] | 0.965 | 4.45 | 0.557 |
| poss_parity lopsided | +45.9% | 840 (32.6%) | 0.485 | +66.5% [+31.2, +103.5] | -2.5 [-34.3, +31.9] | 0.958 | +65.0% | -3.9 [-36.3, +28.3] | 0.965 | 4.05 | 0.606 |
| pass_vol low | +60.6% | 713 (27.7%) | 0.463 | +8.9% [-22.1, +41.2] | -60.0 [-89.8, -27.5] | 0.018 | +52.5% | -16.5 [-54.4, +24.8] | 0.965 | 3.65 | 0.656 |
| pass_vol high | +43.7% | 997 (38.7%) | 0.493 | +94.4% [+59.5, +132.7] | +25.5 [-1.7, +51.7] | 0.245 | +81.2% | +12.3 [-12.8, +40.2] | 0.965 | 4.52 | 0.552 |
| pass_vol_max low | +66.8% | 771 (29.9%) | 0.467 | +27.6% [-8.2, +62.6] | -41.4 [-71.1, -11.1] | 0.072 | +61.6% | -7.3 [-41.0, +28.3] | 0.965 | 3.98 | 0.619 |
| pass_vol_max high (IS-selected on recal) | +56.7% | 965 (37.4%) | 0.495 | +85.9% [+46.0, +124.3] | +17.0 [-10.9, +44.3] | 0.497 | +72.1% | +3.2 [-22.9, +31.7] | 0.965 | 4.30 | 0.581 |
| pass_pace low | +16.7% | 813 (31.5%) | 0.490 | +54.0% [+15.9, +94.7] | -14.9 [-45.5, +16.0] | 0.504 | +64.1% | -4.8 [-38.3, +28.6] | 0.965 | 3.99 | 0.609 |
| pass_pace high | +75.4% | 932 (36.2%) | 0.477 | +86.7% [+49.5, +129.5] | +17.7 [-10.9, +46.6] | 0.497 | +90.8% | +21.8 [-8.6, +52.9] | 0.965 | 4.87 | 0.524 |
| vol_mean below median (IS-selected) | +79.4% | 1,134 (44.0%) | 0.474 | +46.0% [+16.9, +74.4] | -22.9 [-44.7, -2.5] | 0.156 | +69.3% | +0.4 [-25.1, +26.0] | 0.994 | 4.20 | 0.591 |
| vol_mean above median | +36.1% | 1,411 (54.7%) | 0.494 | +87.0% [+55.6, +118.1] | +18.0 [-0.2, +35.2] | 0.245 | +75.0% | +6.0 [-10.8, +23.3] | 0.965 | 4.37 | 0.572 |

**IS-selected rule: vol_mean below median.** OOS raw +46.0%, diff -22.9 [-44.7, -2.5] (worse), recalibrated +69.3%, diff +0.4. The IS preference reversed OOS. The only BH-significant result on DMF is negative: low passing volatility, raw diff -60.0, q 0.018, and most of that is calibration drift (O_HR 0.463); recalibrated diff -16.5, q 0.965. No filter improves DMF after FDR. Best point estimate is pass_pace high recalibrated +90.8% (beScale 0.524x), diff +21.8 [-8.6, +52.9], not significant and not IS-selected.

### TOP3

Unfiltered OOS: n=2,822, ROI +151.5% [+126.0%, +178.5%], lift 6.69x, beTop 7.62x, beScale 0.398x.

| Filter | IS ROI | OOS n (kept) | raw O_HR | raw ROI [95% CI] | raw diff [95% CI] | BH q raw | recal ROI | recal diff [95% CI] | BH q recal | recal lift | recal beScale |
|---|---|---|---|---|---|---|---|---|---|---|---|
| poss_parity closest | +155.6% | 1,032 (36.6%) | 0.481 | +181.9% [+138.6, +229.5] | +30.4 [-1.7, +63.9] | 0.142 | +189.3% | +37.8 [+1.7, +72.6] | 0.241 | 7.94 | 0.346 |
| poss_parity lopsided | +108.5% | 935 (33.1%) | 0.479 | +116.6% [+82.4, +154.9] | -34.9 [-65.8, -3.2] | 0.094 | +121.9% | -29.6 [-60.9, +1.7] | 0.241 | 5.79 | 0.451 |
| pass_vol low | +163.5% | 774 (27.4%) | 0.476 | +109.5% [+66.4, +156.5] | -42.0 [-79.3, -1.1] | 0.094 | +119.9% | -31.6 [-71.7, +8.7] | 0.241 | 5.79 | 0.455 |
| pass_vol high | +94.6% | 1,078 (38.2%) | 0.489 | +162.8% [+125.3, +199.9] | +11.3 [-19.0, +40.0] | 0.486 | +149.2% | -2.3 [-33.3, +27.3] | 0.932 | 6.54 | 0.401 |
| pass_pace low | +161.4% | 890 (31.5%) | 0.499 | +193.9% [+147.5, +244.9] | +42.4 [+7.8, +79.0] | 0.094 | +188.6% | +37.1 [-0.3, +75.7] | 0.241 | 7.90 | 0.347 |
| pass_pace high | +133.7% | 1,007 (35.7%) | 0.464 | +126.0% [+88.0, +166.7] | -25.5 [-56.2, +6.3] | 0.227 | +152.0% | +0.4 [-35.3, +33.4] | 0.997 | 6.75 | 0.397 |
| vol_mean below median (IS-selected) | +186.0% | 1,227 (43.5%) | 0.479 | +136.0% [+101.1, +173.1] | -15.6 [-40.1, +10.8] | 0.302 | +142.5% | -9.0 [-34.6, +18.7] | 0.715 | 6.46 | 0.412 |
| pace below median | +153.7% | 1,339 (47.4%) | 0.503 | +191.9% [+150.0, +234.8] | +40.4 [+12.1, +68.6] | 0.054 | +172.7% | +21.2 [-6.3, +49.9] | 0.241 | 7.49 | 0.367 |
| parity_gap below median | +154.5% | 1,511 (53.5%) | 0.485 | +175.4% [+137.4, +210.5] | +23.9 [+1.8, +45.0] | 0.094 | +171.1% | +19.6 [-3.1, +42.5] | 0.241 | 7.31 | 0.369 |

**IS-selected rule: vol_mean below median.** OOS raw +136.0%, diff -15.6 [-40.1, +10.8]; recalibrated +142.5%, diff -9.0. Worse than unfiltered.

**Verdict Soccer: NO FILTER IMPROVEMENT that survives IS selection and FDR.** On TOP3 there are suggestive patterns that were not IS-selected: closest possession parity (recalibrated diff +37.8 [+1.7, +72.6], uncorrected p 0.040, q 0.241) and low pace (recalibrated diff +37.1 [-0.3, +75.7], q 0.241). Both look like genuine correlation lift rather than calibration drift, but neither survives BH, and neither shows up on the live-board DMF mix (closest parity recalibrated diff +10.7 [-20.6, +44.5]). Part of the raw pace-below-median gain is calibration (O_HR 0.503; recalibrated diff shrinks from +40.4 to +21.2).

50% reference: DMF baseline +96.0%; IS-selected pass_pace high OOS +111.8%, diff +15.8 [-16.2, +46.4], q 0.727. TOP3 baseline +169.7%; IS-selected vol_mean below median OOS +156.0%, diff -13.8 [-39.6, +13.4]. Minimum BH q 0.099. Same conclusion.

## Overall conclusion

Strictly causal pre-match filters do not genuinely raise OOS ROI or lower beScale for either lead. The IS-selected rule was worse than unfiltered OOS in all three panels (CS -11.2, DMF -22.9, TOP3 -15.6 points raw). Filtering mostly shrinks the slate to 20-45% and picks up IS noise. Both leads stay CONDITIONAL on the live PrizePicks correlation haircut, unchanged: CS-ROUND-O beScale 0.512x, DMF SOC-PASS-1 beScale 0.592x at 48.5%.

Caveats:
- CS round-history features cover only ~73% of OOS matches because the rounds file is incomplete.
- Map-pool tertiles are lumpy because there are only ~8 maps.
- Within-subset recalibration uses subset outcomes, so it is a diagnostic decomposition only.
- The live PrizePicks correlation multiplier is still unmeasured.
