# December decay diagnostic: frozen KXHIGH champion \`d0_00z_rev\`

Dev dates only (\`climate_date <= 2026-12-18\`; latest date loaded = 2026-12-18). Read-only. $0 BigQuery, $0 live capital, 0 Kalshi REST calls, no \`src/\` or daemon changes.
Script: \`research/diag_dec_decay.py\`. Output: \`data/diag_dec_decay.json\` (not committed).
Conventions are the same as \`research/track1_eval_multinwp.py\`: morning 06h+10h, >=8c, first qualifying signal per contract, 3-day WS L2 curves, 1/4-Kelly on a fixed $5k, Kalshi taker fee, 1.0x/1.5x slippage. The champion reproduces exactly: full year (FY) $133.81/d at 1.0x and $106.92/d at 1.5x; Oct–Dec $82.41 / $51.21; Dec 1–18 $27.42 / $13.23; 178 Dec signals.

## Verdict (blunt)

1. **The model lost skill on contested brackets. The market did not suddenly get sharper in December.** The champion's contested (20–80c, 06h+10h) log-loss edge over the market went from −0.0166 in Mar–Sep to −0.0070 in Oct–Nov and **+0.00028 [−0.0109, +0.0110] in Dec 1–18**. The market's own contested log loss was 0.6200 in Oct, 0.6272 in Nov and 0.6228 in Dec, so December was not a step change. The market *did* get better at pinning the daily high over the year: market-implied-mean MAE fell from 1.34°F (Mar) to 0.97°F (Dec), Spearman −0.84, p=0.002. Contested log loss fell only mildly (Spearman −0.60, p=0.067).
2. **The weather forecasts did not break in winter.** WN3 00Z MAE was at its best of the year in Dec (1.41°F, cold bias −0.97°F, smaller than the −1.5 to −2.0°F of spring and summer). NBM was flat (1.73–1.74°F). HRRR did get worse (2.25 in Sep to 2.57 in Dec, bias −1.91°F).
3. **Houston is the single biggest December problem.** KHOU went 1 win in 12 signals across 6 days and lost −$496 at 1.0x L2, which is more than the whole December net (+$494). KHOU's contested ΔLL was **+0.0706 [+0.0217, +0.1197]**, and it was the only station whose CI excludes 0. Without KHOU, Dec contested ΔLL is −0.0025; without KHOU+KSEA it is −0.0050 [−0.0169, +0.0060]. On most KHOU days the market mean was closer to the settlement than WN3, and the model's disagreements leaned cold.
4. **The 67.6% figure is LAX, and it is a share of a small net.** KLAX made +$333.56 of the +$493.54 December net. The winning cities together made +$2,102.94, so LAX is 15.9% of gross winning-city PnL. The concentration comes from the losers cancelling the winners, not from LAX carrying the month.
5. **On >=8c trades the model was overconfident in December.** The average model probability on the traded side was 0.658 and the realized win rate was 0.601, a gap of −5.7 pts [−13.2, +2.0]. Realized 1-lot PnL was 1.28c against a predicted EV of 7.00c, or 18% of predicted. In Mar–Sep the same gap was +1.2 pts and realized/predicted was 1.13.
6. **No tested fix repairs December without costing money elsewhere.** Raising the threshold to 10c or 12c, walk-forward affine recalibration toward the market, the 2-head \`h2_eqlog_mkt\`, and the MLX head alone all fail. Walk-forward temperature scaling is roughly neutral: Dec +$6.55/d [−2.98, +17.69] at 1.0x, FY −$2.62 [−9.80, +4.21].
7. **December is unusually bad, not ordinary variance, but 18 days is still 18 days.** Dec 1-lot PnL (1.28c/contract) is below every earlier 18-day window. Only 4.3% of earlier 18-day windows had L2 $/day at 1.0x this low or lower. Dec contested ΔLL was worse than 99.2% of earlier windows. October was also weak ($56.98/d, 4.03c), and November recovered ($141.68/d, 9.18c), so this is not a smooth seasonal slide.

## 1. Monthly trajectory (Mar–Dec 18)

March covers Mar 20–31 for the champion, because the stack has no predictions before Mar 20. Contested = 06h+10h and market 20–80c. ΔLL = model − market, so negative means the model is better.

| Month | Mkt LL contested | Mkt Brier contested | Spread contested (mean c) | Two-sided share 06h+10h | Mean OI contested | Contested share | Champ LL contested | Champ ΔLL contested [date CI] | Champ ΔLL 06h | Champ ΔLL 10h | Champ calib slope contested | Slope of (y−mkt) on (model−mkt) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Mar | 0.64213 | 0.22547 | 2.83 | 0.813 | 3518 | 0.328 | 0.62881 | −0.01332 [−0.0470, +0.0215] | −0.01361 | −0.00486 | 0.708 | 0.69 |
| Apr | 0.63114 | 0.22040 | 2.68 | 0.817 | 2941 | 0.331 | 0.61427 | −0.01687 [−0.0303, −0.0029] | −0.01866 | −0.01402 | 0.966 | 0.93 |
| May | 0.63324 | 0.22111 | 2.72 | 0.733 | 2823 | 0.325 | 0.62443 | −0.00881 [−0.0213, +0.0034] | −0.01154 | −0.00880 | 0.950 | 0.73 |
| Jun | 0.64318 | 0.22601 | 2.68 | 0.722 | 2415 | 0.335 | 0.62288 | −0.02029 [−0.0301, −0.0106] | −0.01174 | −0.01112 | 1.156 | 1.65 |
| Jul | 0.63622 | 0.22270 | 2.19 | 0.793 | 2357 | 0.340 | 0.61997 | −0.01625 [−0.0231, −0.0098] | −0.01242 | −0.01172 | 1.209 | 1.51 |
| Aug | 0.62980 | 0.21959 | 2.70 | 0.767 | 2722 | 0.312 | 0.61900 | −0.01080 [−0.0191, −0.0027] | −0.01266 | −0.00990 | 1.126 | 0.91 |
| Sep | 0.64253 | 0.22554 | 4.92 | 0.762 | 2232 | 0.311 | 0.61632 | −0.02621 [−0.0357, −0.0169] | −0.02060 | −0.01713 | 1.001 | 1.39 |
| Oct | 0.62004 | 0.21502 | 3.13 | 0.723 | 2348 | 0.301 | 0.61697 | −0.00307 [−0.0112, +0.0044] | −0.00628 | −0.00532 | 1.020 | 0.65 |
| Nov | 0.62720 | 0.21841 | 4.18 | 0.666 | 1783 | 0.294 | 0.61605 | −0.01115 [−0.0196, −0.0027] | −0.00753 | −0.00742 | 1.019 | 1.05 |
| Dec 1–18 | 0.62284 | 0.21644 | 3.81 | 0.602 | 1318 | 0.293 | 0.62312 | **+0.00028 [−0.0109, +0.0110]** | −0.00384 [−0.0097, +0.0014] | −0.00415 [−0.0091, +0.0004] | 0.955 | 0.53 |

Forecast skill at 06h, station-day level, in °F:

| Month | WN3 00Z MAE / bias | WN3 d−1 17Z MAE / bias | NBM MAE / bias | HRRR MAE / bias | Market-implied mean MAE |
|---|---|---|---|---|---|
| Mar | 1.925 / −1.50 | 2.129 / −1.71 | 1.991 / −0.71 | 3.120 / −1.67 | 1.344 |
| Apr | 1.980 / −1.53 | 2.090 / −1.67 | 1.995 / +0.44 | 2.659 / −1.08 | 1.432 |
| May | 1.954 / −1.56 | 2.135 / −1.84 | 1.907 / +0.40 | 2.422 / −0.69 | 1.387 |
| Jun | 2.185 / −1.91 | 2.386 / −2.19 | 1.678 / +0.47 | 2.323 / −0.58 | 1.236 |
| Jul | 2.252 / −1.89 | 2.275 / −2.00 | 1.744 / +0.51 | 2.320 / +0.17 | 1.263 |
| Aug | 2.291 / −1.94 | 2.452 / −2.15 | 1.618 / +0.14 | 2.120 / −0.18 | 1.281 |
| Sep | 2.246 / −2.02 | 2.348 / −2.12 | 1.739 / −0.07 | 2.265 / −0.93 | 1.296 |
| Oct | 1.673 / −1.18 | 1.779 / −1.31 | 1.873 / −0.34 | 2.428 / −1.48 | 1.059 |
| Nov | 1.555 / −1.09 | 1.640 / −1.19 | 1.733 / −0.29 | 2.447 / −1.75 | 1.023 |
| Dec | 1.410 / −0.97 | 1.527 / −1.16 | 1.739 / −0.57 | 2.574 / −1.91 | 0.971 |

00Z−17Z revision signal, correlated with the market's error:

| Month | corr(wn3_rev_prob, y − p_market), contested | corr(wn3_rev_mean, settled − market mean), 06h | mean \|rev_mean\| °F |
|---|---|---|---|
| Mar | +0.020 | +0.224 | 0.66 |
| Apr | +0.024 | +0.136 | 0.70 |
| May | −0.047 | −0.009 | 0.78 |
| Jun | −0.031 | +0.043 | 0.73 |
| Jul | −0.059 | +0.024 | 0.71 |
| Aug | +0.018 | +0.017 | 0.77 |
| Sep | +0.031 | +0.045 | 0.68 |
| Oct | +0.058 | +0.080 | 0.59 |
| Nov | +0.015 | +0.068 | 0.56 |
| Dec | −0.004 | +0.039 | 0.57 |

The raw revision has almost no standalone correlation with the market error in any month; it moves between −0.06 and +0.06. So there is no clean "revision edge decayed" signature. What did fall is how much of the model's disagreement with the market gets realized: the slope of (y − mkt) on (model − mkt) on contested rows was 0.53 in December, against 0.91–1.65 in Jun–Sep and 1.05 in November.

Monthly economics of the champion (>=8c, 06h+10h):

| Month | Signals/day | 1-lot c/contract [CI] | L2 $/day 1.0x [blk3 CI] | L2 $/day 1.5x | Top city (share of net) | Worst city (L2 $) | Mean spread on signals (c) |
|---|---|---|---|---|---|---|---|
| Mar | 12.62 | 7.05 [0.40, 15.15] | 92.82 [−5.21, 224.93] | 67.12 | KMDW (0.209) | KHOU (−266) | 2.65 |
| Apr | 16.10 | 7.66 [2.46, 12.74] | 158.95 [41.43, 273.33] | 160.04 | KLAS (0.284) | KMSY (−700) | 2.59 |
| May | 13.71 | 8.57 [3.21, 13.90] | 82.10 [−29.34, 186.47] | 63.13 | KDCA (0.320) | KMDW (−368) | 2.74 |
| Jun | 9.77 | 16.22 [9.66, 22.28] | 191.92 [119.65, 288.84] | 149.04 | KDEN (0.166) | KMSY (−151) | 2.68 |
| Jul | 8.94 | 11.74 [6.59, 17.49] | 104.01 [49.60, 162.27] | 72.77 | KDFW (0.219) | KPHX (−358) | 2.10 |
| Aug | 12.65 | 9.12 [4.86, 13.41] | 152.82 [50.14, 239.76] | 133.13 | KNYC (0.267) | KATL (−526) | 2.39 |
| Sep | 15.20 | 13.81 [9.28, 18.36] | 286.03 [198.27, 384.03] | 246.30 | KSFO (0.185) | KMSP (−292) | 3.17 |
| Oct | 15.29 | 4.03 [−0.14, 8.59] | 56.98 [−9.43, 123.27] | 22.45 | KLAX (0.330) | KNYC (−1315) | 2.75 |
| Nov | 13.80 | 9.18 [4.29, 13.93] | 141.68 [34.58, 238.22] | 103.72 | KNYC (0.382) | KDCA (−849) | 3.57 |
| Dec | 9.89 | 1.28 [−6.36, 8.96] | 27.42 [−35.66, 104.19] | 13.23 | KLAX (0.676) | KHOU (−496) | 3.54 |

Market quality summary: liquidity thinned steadily. Mean OI on contested brackets fell from 3518 (Mar) to 1318 (Dec), Spearman −0.95. The two-sided share fell from 0.81 to 0.60, Spearman −0.76, p=0.011. Spreads widened from about 2.2–2.8c in spring and summer to 3.1–4.9c in Sep–Dec. Thinner books raise costs, but the 1-lot edge fell far more than the extra spread cost: from 10.4c in Mar–Sep to 1.3c in Dec, while the spread on signals rose by about 0.9c.

## 2. December 1–18 decomposition (18 days, 178 signals)

### Per station (L2 $5k, sorted by 1.0x PnL)

| Station | Signals | Win rate | Avg \|edge\| c | Avg model EV c | 1-lot c/contract | L2 PnL 1.0x | L2 PnL 1.5x | Share of Dec net 1.0x | Contested ΔLL vs mkt [CI] |
|---|---|---|---|---|---|---|---|---|---|
| KLAX | 6 | 0.833 | 11.81 | 8.43 | +26.50 | +333.56 | +196.72 | 0.676 | −0.0135 [−0.0526, +0.0259] |
| KAUS | 9 | 0.889 | 12.90 | 8.52 | +28.89 | +302.72 | +221.44 | 0.613 | −0.0226 |
| KBOS | 5 | 0.800 | 11.53 | 9.55 | +24.40 | +216.38 | +206.13 | 0.438 | −0.0222 |
| KPHL | 8 | 0.875 | 9.60 | 5.10 | +24.63 | +204.28 | +152.51 | 0.414 | −0.0177 |
| KDFW | 8 | 0.875 | 10.00 | 4.95 | +19.12 | +197.95 | +136.49 | 0.401 | −0.0112 |
| KMIA | 8 | 0.625 | 9.61 | 6.40 | +0.50 | +154.62 | +111.04 | 0.313 | −0.0236 |
| KSFO | 2 | 1.000 | 10.75 | 6.36 | +33.50 | +116.94 | +78.93 | 0.237 | −0.0326 [−0.0525, −0.0139] |
| KLAS | 4 | 0.750 | 10.86 | 7.80 | +26.25 | +108.49 | +106.12 | 0.220 | −0.0201 |
| KSAN | 6 | 1.000 | 10.13 | 6.37 | +29.17 | +99.26 | +97.57 | 0.201 | −0.0085 |
| KDCA | 3 | 1.000 | 9.38 | 4.42 | +35.67 | +76.94 | +50.94 | 0.156 | +0.0038 |
| KTTN | 4 | 0.750 | 10.56 | 4.72 | +11.50 | +75.30 | +52.02 | 0.153 | −0.0362 [−0.0611, −0.0139] |
| KNYC | 14 | 0.571 | 12.04 | 9.29 | +3.21 | +69.29 | +42.26 | 0.140 | +0.0098 |
| KPHX | 4 | 0.750 | 9.68 | 5.33 | +8.00 | +60.37 | +63.79 | 0.122 | −0.0032 |
| KSAT | 3 | 1.000 | 12.60 | 5.20 | +31.33 | +49.29 | +32.83 | 0.100 | −0.0195 |
| KMSP | 3 | 0.333 | 9.43 | 5.24 | −21.00 | +22.94 | −5.01 | 0.046 | +0.0007 |
| KEWR | 5 | 0.600 | 10.66 | 4.76 | −10.20 | +14.61 | +10.66 | 0.030 | −0.0104 |
| KDEN | 14 | 0.571 | 10.94 | 7.12 | +0.93 | −22.09 | −87.66 | −0.045 | −0.0246 |
| KOKC | 11 | 0.455 | 11.42 | 8.31 | −5.82 | −43.66 | +24.44 | −0.088 | +0.0267 |
| KATL | 4 | 0.500 | 10.16 | 6.85 | −9.00 | −125.67 | −78.69 | −0.255 | −0.0011 |
| KMSY | 14 | 0.429 | 11.57 | 7.37 | −6.36 | −125.72 | −110.97 | −0.255 | +0.0342 |
| KMDW | 14 | 0.500 | 11.47 | 8.69 | −9.29 | −149.66 | −144.44 | −0.303 | +0.0297 |
| KSDF | 9 | 0.444 | 11.69 | 5.27 | −14.22 | −298.25 | −239.68 | −0.604 | +0.0404 |
| KSEA | 8 | 0.375 | 9.95 | 6.61 | −29.25 | −348.34 | −329.11 | −0.706 | +0.0566 [−0.0129, +0.1382] |
| KHOU | 12 | 0.083 | 9.86 | 6.29 | −46.33 | −496.04 | −350.16 | −1.005 | **+0.0706 [+0.0217, +0.1197]** |

Station persistence: the correlation across stations between Oct–Nov contested ΔLL and Dec contested ΔLL is −0.28, and between Mar–Sep and Dec it is −0.11. The December losers were not chronically weak stations. KHOU's contested ΔLL was −0.0256 [−0.0494, −0.0001] in Oct–Nov and −0.0138 in Mar–Sep.

KHOU December signals (12 signals, 6 days, 1 win):

| Date | Ticker | Hour | Side | Mid | Model | \|edge\| c | 1-lot c | Settled °F | WN3 | NBM | Mkt mean |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 12-02 | B75.5 | 10 | YES | 0.437 | 0.531 | 9.4 | −50 | 77 | 75.2 | 77.4 | 76.6 |
| 12-02 | B77.5 | 10 | NO | 0.495 | 0.407 | 8.9 | −52 | 77 | 75.2 | 77.4 | 76.6 |
| 12-03 | B80.5 | 10 | NO | 0.318 | 0.201 | 11.6 | −69 | 81 | 80.5 | 81.0 | 81.7 |
| 12-03 | B82.5 | 10 | YES | 0.422 | 0.509 | 8.7 | −48 | 81 | 80.5 | 81.0 | 81.7 |
| 12-05 | B81.5 | 6 | NO | 0.373 | 0.283 | 9.0 | −66 | 82 | 81.7 | 81.1 | 82.3 |
| 12-05 | B83.5 | 10 | YES | 0.415 | 0.501 | 8.6 | −45 | 82 | 81.7 | 81.3 | 82.3 |
| 12-08 | T58 (less) | 6 | YES | 0.395 | 0.502 | 10.6 | −43 | 59 | 55.8 | 61.0 | 58.0 |
| 12-08 | B60.5 | 10 | NO | 0.272 | 0.181 | 9.1 | +24 | 59 | 55.8 | 59.6 | 58.8 |
| 12-10 | B67.5 | 6 | YES | 0.591 | 0.686 | 9.5 | −65 | 69 | 67.2 | 67.1 | 68.2 |
| 12-10 | B69.5 | 10 | NO | 0.632 | 0.528 | 10.3 | −37 | 69 | 67.2 | 67.8 | 68.7 |
| 12-13 | B70.5 | 10 | NO | 0.429 | 0.340 | 8.9 | −61 | 71 | 66.7 | 74.8 | 70.0 |
| 12-13 | T70 (less) | 10 | YES | 0.389 | 0.528 | 13.9 | −44 | 71 | 66.7 | 74.8 | 70.0 |

On all 6 KHOU days the settled high was at or above the market mean, and on 5 of the 6 (all but Dec 8) the model's trades leaned colder than the market. KHOU's WN3 cold bias is chronic (FY −1.69°F), yet KHOU was profitable before December (Oct–Nov 1-lot +19.23c). So this looks like a 6-day cluster on top of a cold-leaning model, not a newly broken station. It is still the one station where the December miss is statistically distinguishable from zero.

### Per head (contested 06h+10h; ΔLL vs market)

| Head | Mar–Sep LL / ΔLL | Oct–Nov LL / ΔLL | Oct–Dec LL / ΔLL | Dec 1–18 LL / ΔLL [CI] | Dec own >=8c 1-lot c |
|---|---|---|---|---|---|
| Market | 0.63655 / 0 | 0.62352 / 0 | 0.62337 / 0 | 0.62284 / 0 | — |
| Champion h5_stack | 0.61993 / −0.01661 | 0.61652 / −0.00700 | 0.61801 / −0.00536 | 0.62312 / +0.00028 | +1.28 |
| EMOS+ | 0.71908 / +0.08254 | 0.75284 / +0.12932 | 0.74961 / +0.12624 | 0.73846 / +0.11562 [+0.0713, +0.1567] | −4.72 |
| LightGBM residual | 0.62433 / −0.01222 | 0.61892 / −0.00460 | 0.62081 / −0.00256 | 0.62733 / +0.00449 [−0.0047, +0.0133] | −3.25 |
| CatBoost residual | 0.62343 / −0.01312 | 0.61681 / −0.00671 | 0.61896 / −0.00441 | 0.62635 / +0.00351 [−0.0045, +0.0116] | −2.20 |
| MLX dist net | 0.62505 / −0.01150 | 0.61844 / −0.00508 | 0.61883 / −0.00454 | 0.62019 / −0.00266 [−0.0162, +0.0105] | +3.25 |
| Hurdle BQN | 0.62571 / −0.01083 | 0.62134 / −0.00218 | 0.62346 / +0.00009 | 0.63075 / +0.00790 [−0.0081, +0.0248] | −0.96 |

Monthly contested ΔLL by head: LightGBM went −0.0078 (Nov) to +0.0045 (Dec), CatBoost −0.0087 to +0.0035, MLX −0.0102 to −0.0027, hurdle BQN −0.0072 to +0.0079. Every learned head except MLX fell below the market in December, and MLX only stayed slightly ahead. EMOS+ has been far worse than the market all year and did not get worse in December. The decay is broad across heads, not one broken component.

### By hour, side, edge size, bracket type (1-lot c/contract; L2 1.0x $)

| Slice | Mar–Sep | Oct–Nov | Dec 1–18 |
|---|---|---|---|
| 06h | n=1951, +10.33c, $25,613 | n=603, +7.78c, $5,103 | n=132, +1.99c [−7.71, +11.54], $733 |
| 10h | n=703, +10.48c, $6,415 | n=285, +3.56c, $914 | n=46, −0.76c [−15.19, +11.33], −$240 |
| YES | n=1455, +9.45c | n=567, +4.70c | n=115, +2.06c [−7.01, +11.66], $503 |
| NO | n=1199, +11.49c | n=321, +9.48c | n=63, −0.14c [−10.00, +10.12], −$9 |
| Edge 8–12c | n=1563, +9.90c | n=632, +5.35c | n=132, +0.06c [−8.42, +8.49], $215 |
| Edge 12–18c | n=797, +8.84c | n=215, +8.48c | n=42, +4.45c [−11.77, +17.95], $267 |
| Edge 18c+ | n=294, +17.03c | n=41, +12.24c | n=4, +8.25c, $11 |
| Interior bracket | n=2175, +9.56c | n=741, +7.57c | n=156, +1.13c [−7.53, +8.56], $361 |
| Tail bracket | n=479, +14.06c | n=147, +0.65c | n=22, +2.32c [−19.00, +22.25], $132 |

Every December slice is weak. The 10h, NO and 8–12c slices are the weakest, but each December cell holds 4–156 signals, so none of these splits is a reliable filter.

### Overconfidence on >=8c trades (traded side)

| Window | Model prob | Market mid | Price paid | Realized win | Realized − model [CI] | Predicted EV c | Realized 1-lot c | Realized / predicted |
|---|---|---|---|---|---|---|---|---|
| Mar–Sep | 0.6264 | 0.5005 | 0.5142 | 0.6379 | +0.0115 [−0.0098, +0.0333] | 9.22 | 10.37 | 1.125 |
| Oct–Nov | 0.6426 | 0.5302 | 0.5476 | 0.6318 | −0.0108 [−0.0434, +0.0238] | 7.51 | 6.43 | 0.856 |
| Oct–Dec | 0.6452 | 0.5333 | 0.5510 | 0.6266 | −0.0186 [−0.0497, +0.0143] | 7.42 | 5.57 | 0.750 |
| Dec 1–18 | 0.6583 | 0.5490 | 0.5683 | 0.6011 | **−0.0572 [−0.1323, +0.0201]** | 7.00 | 1.28 | 0.183 |

On selected trades the December model claimed about 11 pts of edge over the mid and delivered about 5 pts over the mid, and only 3.3 pts over the price paid. The CI includes zero, so this is suggestive, not proven.

### Noise check: December against earlier 18-day windows (253 windows ending before Dec 1)

| Metric | Dec 1–18 | Earlier 18-day windows | Share of earlier windows as bad or worse |
|---|---|---|---|
| L2 $/day 1.0x | 27.42 | median 143.45, p05 33.11, min −28.16 | 4.3% |
| L2 $/day 1.5x | 13.23 | median 117.86, min −56.30 | 8.7% |
| 1-lot c/contract | 1.28 | median 9.26, p05 3.96, min 1.81 | 0.0% |
| Contested ΔLL (daily-mean) | +0.00048 | median −0.01391, p95 −0.00407, max +0.00134 | 0.8% |

The earlier stretches this bad were in late May and early June (for example, the window ending 2026-05-31 had −$28.16/d and contested ΔLL +0.00134) and in March. Those were followed by recoveries, so a bad 18-day run has happened before without the edge being gone.

## 3. Causal fix falsification (walk-forward, <= Dec 18, fixed specs, no tuning)

Recalibration design: trailing 60 days ending t−3, refit every 7 days from Apr 3; before Apr 3 the probability is the champion's.
- **Temperature scaling:** p' = sigmoid(logit(p)/T).
- **Affine vs market:** p' = sigmoid(a + b·logit(p) + c·logit(market)).

| Variant | FY $/day 1.0x / 1.5x | Oct–Dec $/day 1.0x / 1.5x | Dec 1–18 $/day 1.0x / 1.5x | Dec signals | Dec contested ΔLL |
|---|---|---|---|---|---|
| Champion >=8c | 133.81 / 106.92 | 82.41 / 51.21 | 27.42 / 13.23 | 178 | +0.00028 |
| Champion >=10c | 108.68 / 92.30 | 56.27 / 37.64 | 18.60 / −4.34 | 97 | +0.00028 |
| Champion >=12c | 80.67 / 70.33 | 36.91 / 30.52 | 9.21 / 7.24 | 56 | +0.00028 |
| WF temperature 60d >=8c | 131.19 / 104.77 | 81.08 / 52.91 | 33.97 / 17.11 | 179 | +0.00023 |
| WF affine vs market 60d >=8c | 123.74 / 97.08 | 78.64 / 51.27 | 24.81 / 9.57 | 142 | −0.00035 |
| h2_eqlog_mkt >=8c | 61.09 / 46.22 | 40.14 / 27.66 | 5.28 / 3.55 | 50 | +0.00072 |
| MLX head only >=8c | 110.05 / 90.93 | 57.44 / 27.34 | 43.68 / 42.39 | 298 | −0.00266 |

Paired difference vs champion >=8c, $/day [date-cluster 95% CI]:

| Variant | FY 1.0x | FY 1.5x | Oct–Dec 1.0x | Oct–Dec 1.5x | Dec 1.0x | Dec 1.5x |
|---|---|---|---|---|---|---|
| >=10c | −25.13 [−37.96, −12.02] | −14.62 [−23.57, −6.07] | −26.14 [−53.36, +0.21] | −13.57 [−30.60, +3.14] | −8.82 [−53.86, +33.67] | −17.57 [−46.49, +9.18] |
| >=12c | −53.14 [−71.56, −35.04] | −36.59 [−51.17, −21.87] | −45.50 [−82.34, −8.63] | −20.69 [−47.50, +7.64] | −18.21 [−84.51, +46.08] | −5.99 [−56.07, +44.46] |
| WF temperature | −2.62 [−9.80, +4.21] | −2.15 [−8.43, +3.90] | −1.33 [−10.43, +8.00] | +1.69 [−2.92, +6.12] | +6.55 [−2.98, +17.69] | +3.88 [−0.24, +9.45] |
| WF affine | −10.07 [−24.81, +4.88] | −9.84 [−22.64, +2.49] | −3.77 [−26.31, +18.20] | +0.06 [−19.07, +18.35] | −2.61 [−31.15, +27.22] | −3.67 [−34.92, +26.76] |
| h2_eqlog_mkt | −72.72 [−100.55, −46.71] | −60.70 [−85.53, −38.04] | −42.27 [−85.45, +2.53] | −23.55 [−60.79, +13.14] | −22.14 [−114.56, +77.44] | −9.68 [−84.59, +74.52] |
| MLX head only | −23.76 [−52.49, +5.27] | −15.98 [−41.67, +9.03] | −24.97 [−68.06, +17.42] | −23.87 [−59.80, +10.73] | +16.26 [−65.27, +109.66] | +29.15 [−38.90, +97.62] |

Reading:
- **Higher thresholds** raise 1-lot c/contract slightly (10.06c at >=10c FY) but cut $/day everywhere, December included.
- **Affine recalibration** toward the market does not help.
- **Dropping to the 2-head stack** is much worse.
- **MLX alone** looks good in December (+$16 to +$29/d), but its CI is enormous and it loses $24–25/d on Oct–Dec and about $24/d on FY. Picking it because of December would be selection on the outcome.
- **Temperature scaling** is the only near-neutral option. Its December gain is not significant, and it costs about $2–3/d on FY.
- Fitted T stayed within 0.93–1.14 and was 1.00–1.03 in December, so the trailing fit saw no December overconfidence to correct. The overconfidence shows up on selected trades, not across all rows.

Also relevant: the Track 1 control \`wf_stack_champ_only\` (an expanding walk-forward logistic recalibration of the champion) made +$9.88/d [−3.16, +23.50] vs the champion in Dec 1–18, but was −$23.13/d [−42.25, −4.96] on FY ($110.68 vs $133.81; part of that gap is that the stack has no predictions before Apr 17) and −$10.49/d [−21.80, +0.21] on Apr 17–Dec 18. Same pattern: a small December bump bought by giving up earlier profit.

## 4. Operations check

- \`data/ws_l2_tape/status.json\`: \`seq_gaps = 0\` (updated 12:08 ET Dec 24).
- Free disk: 16.04 GiB (recorder) / 16 GiB from \`df\`.

## 5. What remains unanswered, and what to test next

- **Sealed holdout (Dec 19 onward, unlocks Sat Dec 26):** the decisive test is whether contested ΔLL stays near 0 and whether KHOU keeps losing. If the holdout looks like November, December was a bad run. If it looks like December, the edge has structurally shrunk.
- **KHOU cold lean:** check whether the champion's KHOU distribution sits cold relative to the market on the days it traded, and whether that is WN3's −1.7°F KHOU bias leaking through. This is a hypothesis only. Do not drop KHOU based on December.
- **Liquidity:** December contested OI and volume were about half of spring levels. Whether thinner books mean less informed pricing or more noise is untested. Spread cost explains only about 1c of the roughly 9c drop in 1-lot edge.
- **Not tested:** same-day obs-conditioned recalibration, and per-station bias corrections fit walk-forward. Both are easy to overfit on 18 days.
- Dev-set reuse: all of these dates have been used many times, so absolute PnL levels are optimistic. The paired comparisons are more trustworthy.
