# ATP & WTA tennis: surface-Elo + fatigue model vs Pinnacle/Bet365, and single-book Bet365 vs Pinnacle (2016–2026, OOS 2021–2026)

**Verdict: NO-GO.**

- **Test A (model vs market):** Every pure model (Elo, surface-blended Elo, logistic, LightGBM) is clearly worse than the Pinnacle close. The market-residual models only match Pinnacle; they add nothing. No model ROI at Pinnacle or Bet365 has a 95% CI above zero.
- **Test B (Bet365 vs Pinnacle fair probability, one book only):** The point estimates are positive (+2.2% to +7.8% depending on threshold), but every overall 95% CI includes zero. The result is not stable by year: 2023 and 2024 are negative. The two segments that clear zero (WTA 250, ATP 500) were picked after looking at the segments, lose significance at the 2% EV threshold, and are not significant in any single year.

Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Offline backtest only, with flat 1-unit stakes and no live P&L.

Reproduce from the repo root:

    OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/tennis_elo_odds_falsification.py

This writes \`data/spl104/results.json\` (gitignored).

## Data

- **Source:** tennis-data.co.uk season files, ATP \`/YYYY/YYYY.xlsx\` and WTA \`/YYYYw/YYYY.xlsx\`, for 2016–2026. The URL pattern was checked against \`alldata.php\`.
- **Direct download blocked:** tennis-data.co.uk returned a Cloudflare 403 to direct downloads from both the Mac and the box. The files were taken from Internet Archive snapshots instead.
- **ATP 2018:** the archive has no usable copy (both snapshots are 503 errors). That season comes from a GitHub mirror of tennis-data (\`austindinhh/tennis-match-predictor\`, \`data/raw/betting_odds_raw.csv\`). The mirror matches the archived ATP 2017 file exactly: 2,633 of 2,633 matches, with no differences in PSW/PSL, B365W/B365L, Comment, Surface or WRank.
- **Parsing:** \`.xlsx\` files are parsed with the Python standard library (zip + XML), because \`openpyxl\` is not installed in \`.venv\`.
- **Rows:** 51,781 in total (ATP 26,730, WTA 25,051).
  - Completed 49,886; Retired 1,528; Walkover 357; Awarded 5; Disqualified 1; Cancelled 1; Sched 1; missing Comment 2.
  - After dropping walkovers, cancelled, scheduled and missing-comment rows, 51,420 matches were played (ATP 26,555, WTA 24,865).
  - OOS 2021–2026 has 28,763 played matches (ATP 14,854, WTA 13,909).
- **2026 is partial:** the files run through 2026-08-03.
- **Pinnacle gap in 2026:** the 2026 files carry Pinnacle odds only for January (71 ATP and 101 WTA matches). OOS matches with Pinnacle odds by year: 2021 4,840; 2022 4,931; 2023 5,128; 2024 5,132; 2025 4,885; 2026 172. So every Pinnacle-based result for 2026 covers January only. Bet365 odds are present throughout 2026.
- **Other cleaning:**
  - One corrupt date was fixed: a WTA 2026 Iasi Open row listed as 2029-07-20.
  - Comment typos were normalised (\`Rrtired\` → Retired, \`Walkoer\` → Walkover).
  - Decimal odds ≤ 1.0 or non-numeric (\`#N/A\`, \`-\`) were treated as missing.
  - No duplicate (tour, date, winner, loser) keys.
- **Orientation:** each match is oriented so that player A is the alphabetically first name. This does not depend on the outcome. Pinnacle's favourite agrees with Bet365's favourite in 98.0% of matches, and Pinnacle's favourite wins 68.2% of the time, so the winner/loser odds columns are aligned correctly.

### Walkovers and retirements

- **Walkovers** (\`Comment == 'Walkover'\`) are excluded everywhere. They were never played, so they do not update Elo, form or fatigue, and they are not bet.
- **Retirements** (\`Comment == 'Retired'\`) count as played matches for Elo, form, fatigue and head-to-head, because the recorded winner advanced.
- **Retirement settlement rules differ by book.** In general Pinnacle voids a match-winner bet if the match is not completed. Bet365 generally settles if at least one set has been completed and voids otherwise. Rather than rely on either rule, every test is run three ways:
  1. \`excl_ret\`: all retirements dropped. This is the Pinnacle-style void and the primary view.
  2. \`incl_ret\`: all retirements settled on the recorded winner.
  3. \`b365_rules\`: a retirement is settled if at least one set was completed, and void otherwise. Test B only.
- OOS retirements: 879, of which 149 ended before one set was completed.
- Retirement handling does not change any conclusion (see below).

## Features (strictly causal)

All features for matches dated D use only matches dated strictly before D. Matches are processed one date at a time: features for every match on D are snapshotted first, and ratings and histories are updated only after the whole date is done. That rules out same-day leakage inside a tournament. ATP and WTA ratings are kept separate.

- **Overall Elo:** starts at 1500, with FiveThirtyEight-style K = 250/(n+5)^0.4.
- **Surface Elo:** separate Hard, Clay and Grass ratings, same K rule.
- **Surface-blended Elo:** 50% overall + 50% surface.
- **Form:** win rate over the last 10 matches, and days since the last match (capped at 60).
- **Fatigue:** matches and sets played in the prior 7 days, and matches and sets played earlier in the same tournament (same season, within 21 days).
- **Ranking:** log(rank_B) − log(rank_A). A missing rank is treated as 500.
- **Head-to-head:** prior wins by A minus prior wins by B.
- **Other inputs:** surface indicators and a best-of-5 flag.

Models are fit separately for ATP and WTA. For OOS season S, training uses completed, non-retired matches with Pinnacle odds from seasons before S, starting in 2016. For LightGBM, the last training season is held out for early stopping. \`scikit-learn\` is not used: logistic regression is L2-penalised and fit with \`scipy.optimize\`, and LightGBM uses native \`lightgbm.train\`.

The market-residual models are:
- residual logistic: logit(p) = logit(P_pin) + Xβ
- residual LightGBM: init_score = logit(P_pin)

P_pin is the Pinnacle closing price (PSW/PSL) with the margin removed by the power method.

Confidence intervals are 95% tournament-clustered bootstrap intervals with 2,000 resamples. A cluster is tour × season × tournament.

## Test A: predictive model vs Pinnacle and Bet365

OOS 2021–2026, retirements excluded, matches with Pinnacle odds: N = 24,316 (ATP 12,623, WTA 11,693).

| Model | Log-loss | Diff vs Pinnacle [95% CI] |
|---|---|---|
| Pinnacle power-devig close | 0.58449 | — |
| Overall Elo | 0.62568 | +0.04120 [+0.03735, +0.04505] |
| Surface-blended Elo | 0.62242 | +0.03794 [+0.03446, +0.04133] |
| Logistic (features) | 0.61396 | +0.02948 [+0.02634, +0.03228] |
| LightGBM (features) | 0.61552 | +0.03104 [+0.02792, +0.03400] |
| Residual logistic (P_pin + features) | 0.58465 | +0.00017 [−0.00045, +0.00077] |
| Residual LightGBM (P_pin + features) | 0.58457 | +0.00009 [−0.00028, +0.00045] |

By tour, the picture is the same:
- **ATP:** LightGBM is +0.03072 [+0.02645, +0.03499] worse than Pinnacle. Residual LightGBM is +0.00013 [−0.00040, +0.00067].
- **WTA:** LightGBM is +0.03138 [+0.02731, +0.03554] worse. Residual LightGBM is +0.00004 [−0.00046, +0.00050].

By year, LightGBM is +0.026 to +0.035 worse than Pinnacle in every season from 2021 to 2025, and +0.050 worse in January 2026. The residual models stay within ±0.0011 of Pinnacle in every year.

With retirements included (N = 25,088), the results barely move: LightGBM is +0.03020 [+0.02711, +0.03318] worse, and residual LightGBM is +0.00006 [−0.00030, +0.00042].

### Flat-stake ROI, OOS, retirements excluded, ALL

| Model | Book | Edge > 0% | > 2% | > 4% | > 6% |
|---|---|---|---|---|---|
| Surface-blended Elo | Pinnacle | −7.46% [−9.28, −5.59] n=21,594 | −7.99% [−9.92, −5.99] | −8.26% [−10.37, −6.09] | −8.61% [−10.82, −6.31] |
| Surface-blended Elo | Bet365 | −10.31% [−12.15, −8.40] n=18,984 | −10.73% [−12.69, −8.67] | −11.45% [−13.57, −9.18] | −11.88% [−14.26, −9.54] |
| LightGBM | Pinnacle | −8.79% [−10.74, −6.83] n=21,716 | −9.13% [−11.23, −6.93] | −9.36% [−11.56, −7.05] | −9.54% [−11.90, −7.01] |
| LightGBM | Bet365 | −12.38% [−14.28, −10.32] n=19,124 | −12.54% [−14.61, −10.34] | −13.03% [−15.28, −10.72] | −13.44% [−15.78, −11.03] |
| Residual logistic | Pinnacle | −0.84% [−2.96, +1.41] n=11,015 | +0.61% [−3.05, +4.15] | −0.44% [−5.62, +4.65] | +1.17% [−5.80, +8.39] |
| Residual logistic | Bet365 | −0.06% [−2.53, +2.50] n=7,862 | −0.53% [−4.06, +3.14] | −0.48% [−5.59, +4.76] | +3.16% [−3.70, +10.12] |
| Residual LightGBM | Pinnacle | −0.63% [−3.67, +2.36] n=5,397 | −0.42% [−5.67, +5.00] | +5.48% [−2.96, +14.57] n=1,119 | +4.51% [−8.76, +17.59] n=549 |
| Residual LightGBM | Bet365 | +0.54% [−2.42, +3.62] n=5,699 | +1.74% [−3.03, +6.60] | +1.25% [−5.87, +8.27] | +1.13% [−8.62, +10.70] |

- Overall Elo and plain logistic lose about the same as blended Elo and LightGBM: −5.7% to −9.9% at Pinnacle and −9.4% to −13.4% at Bet365.
- With retirements included, LightGBM is −7.74% [−9.70, −5.72] at Pinnacle and −11.26% [−13.19, −9.18] at Bet365 (edge > 0%). Residual LightGBM is −0.30% [−3.27, +2.66] at Pinnacle and +0.91% [−2.05, +3.91] at Bet365.
- **Test A conclusion:** public Elo, surface, form, fatigue, ranking and head-to-head features do not beat the Pinnacle close. Used alone they lose 6–13%. Added on top of Pinnacle they produce no detectable improvement, and no ROI CI clears zero.

## Test B: single-book Bet365 vs Pinnacle fair probability

For each match and each side, EV = P_pin(side) × Bet365 odds(side) − 1. A side is bet flat at Bet365 if its EV is above the threshold. Only Bet365 is used, never Max or Avg. OOS 2021–2026, retirements excluded: N = 24,262 matches with both Pinnacle and Bet365 odds.

The average overround is 2.73% at Pinnacle and 5.29% at Bet365. Backing both sides at Bet365 returns −7.30% [−7.86, −6.71]. Bet365's proportional-devig probabilities have a log-loss 0.0016 [0.0009, 0.0022] worse than Pinnacle's.

| EV threshold | excl_ret | incl_ret | b365_rules |
|---|---|---|---|
| > 0% | +2.17% [−1.13, +5.64] n=3,806 | +2.75% [−0.84, +6.20] n=3,914 | +2.54% [−1.02, +5.95] n=3,890 |
| > 1% | +3.89% [−0.64, +8.99] n=2,185 | +4.56% [−0.15, +9.63] n=2,254 | +4.36% [−0.45, +9.14] n=2,240 |
| > 2% | +3.79% [−2.89, +10.73] n=1,310 | +5.03% [−1.44, +11.42] n=1,354 | +4.58% [−2.01, +11.52] n=1,344 |
| > 3% | +3.37% [−6.54, +13.83] n=805 | +4.53% [−5.93, +14.37] n=831 | +4.42% [−5.99, +14.25] n=825 |
| > 5% | +7.84% [−7.66, +23.64] n=367 | +10.02% [−5.34, +25.38] n=380 | +9.98% [−4.46, +25.92] n=378 |

Every overall CI includes zero, under all three retirement treatments.

### Segments (retirements excluded)

| Segment | EV > 0% | EV > 2% |
|---|---|---|
| ATP | +2.67% [−2.32, +7.70] n=1,910 | +6.09% [−3.90, +16.19] n=660 |
| WTA | +1.67% [−3.28, +6.41] n=1,896 | +1.46% [−7.74, +11.64] n=650 |
| Grand Slam | +1.94% [−5.53, +10.02] n=771 | +9.43% [−7.73, +30.32] n=204 |
| Masters / 1000 | −3.98% [−10.65, +3.04] n=845 | −7.95% [−21.55, +6.49] n=285 |
| 500 (incl. WTA Premier) | +3.22% [−4.68, +11.31] n=614 | +2.56% [−12.65, +19.04] n=218 |
| 250 (incl. WTA International) | +5.16% [−0.43, +10.65] n=1,558 | +8.25% [−1.68, +18.41] n=598 |
| ATP 500 | **+14.42% [+1.79, +27.14] n=258** | +13.20% [−7.59, +35.61] n=93 |
| WTA 250 | **+9.84% [+2.18, +18.16] n=690** | +9.47% [−6.22, +25.70] n=260 |
| Favourite | +2.32% [−0.70, +5.30] n=2,176 | +2.20% [−5.02, +9.81] n=502 |
| Underdog | +1.76% [−5.31, +8.98] n=1,625 | +4.37% [−5.29, +14.46] n=803 |
| Heavy favourite (P_pin ≥ 0.8) | +3.38% [+0.88, +5.81] n=534 | +2.35% [−10.08, +13.31] n=54 |
| Longshot (P_pin ≤ 0.2) | −47.46% [−88.89, +0.02] n=59 | −31.08% [−84.72, +39.49] n=37 |
| Hard | +3.77% [−0.38, +8.22] n=2,299 | +4.40% [−4.19, +13.26] n=800 |
| Clay | +2.73% [−3.73, +9.68] n=1,079 | +6.79% [−6.64, +21.09] n=369 |
| Grass | −7.85% [−15.40, +0.14] n=428 | −7.52% [−22.94, +8.36] n=141 |

### Year by year (retirements excluded)

| Year | EV > 0% | EV > 2% |
|---|---|---|
| 2021 | +8.02% [+0.80, +16.11] n=941 | +6.28% [−8.96, +22.52] n=341 |
| 2022 | +2.52% [−4.31, +9.29] n=818 | −2.44% [−15.83, +11.13] n=259 |
| 2023 | −2.31% [−8.64, +4.77] n=804 | −0.87% [−12.60, +12.36] n=301 |
| 2024 | −5.05% [−12.88, +3.54] n=714 | +0.03% [−15.27, +18.14] n=231 |
| 2025 | +8.02% [−2.04, +17.01] n=510 | +21.87% [+3.77, +40.24] n=174 |
| 2026 (January only) | +1.95% [−45.37, +70.64] n=19 | −23.25% [−100.00, +57.00] n=4 |

The year-by-year results swing from −5% to +8% at EV > 0%, and 2023 and 2024 are negative. That is not a stable edge.

### Are the positive segments real?

- **Multiple comparisons:** about 30 segment and year cells were inspected. Two cells clearing zero at the 0% threshold is what chance alone would produce.
- **They fade at the 2% threshold:** at EV > 2%, WTA 250 is +9.47% [−6.22, +25.70] and ATP 500 is +13.20% [−7.59, +35.61].
- **No single year is significant:**
  - WTA 250 by year at EV > 0%: 2021 +8.2% (n=182), 2022 +11.7% (n=147), 2023 +4.8% (n=169), 2024 +16.6% (n=112), 2025 +7.7% (n=76), 2026 +78% (n=4). No single year is significant.
  - ATP 500 by year at EV > 0%: 2021 +14.6%, 2022 +2.4%, 2023 +14.8%, 2024 −2.9%, 2025 +45.0% (n=45). It leans on 2025.
- **Heavy favourites:** the heavy-favourite cell (+3.38% [+0.88, +5.81]) fits Bet365's favourite-longshot pattern. Backing every Bet365 heavy favourite with P_pin in [0.9, 1.0) returns +0.06% [−1.33, +1.42], while longshots in [0, 0.1) return −48.89% [−61.69, −36.02]. But the heavy-favourite cell is also post-hoc, and it disappears at EV > 2% (+2.35% [−10.08, +13.31]).

### Retirement-rule check

- Retired matches that were bet returned +23.06% [−1.72, +48.02] (n=108) at EV > 0% when settled on the recorded winner.
- Including them lifts the headline from +2.17% to +2.75%, and the Bet365-style rule gives +2.54%.
- No treatment pushes any overall CI above zero. Retirement settlement is not what creates, or hides, an edge.

### Stale-line and bad-price check

- On the bet side, Bet365 odds are always above the Pinnacle odds for the same side. At EV > 0% the ratio B365/PS has median 1.041 and 99th percentile 1.205.
- Only 5 bets have a price ratio above 1.5 or below 0.67. Examples:
  - Shapovalov vs Tiafoe, Canadian Open 2021: Pinnacle 1.35/3.51, Bet365 2.50/3.20.
  - Altmaier at Monte Carlo 2025: Bet365 13.0 vs Pinnacle 5.37.
- Those 5 bets returned −52.40%. Removing them leaves +2.24% [−1.07, +5.69]. Removing every bet with a ratio above 1.25 leaves +2.32% [−1.09, +5.77]. So outliers and stale-looking prices are not driving the positive point estimate, and they are not hiding a loss either.
- ROI by how far Bet365 is above Pinnacle on the bet side, at EV > 0%:
  - within 2%: +2.03% [−1.58, +5.84] n=626
  - 2–5% above: +2.14% [−1.96, +6.21] n=1,733
  - 5–10% above: +1.53% [−5.97, +9.42] n=1,071
  - more than 10% above: +4.39% [−13.07, +22.00] n=376
- **Limit:** tennis-data does not timestamp its prices. Both books are generally treated as closing prices, but this test cannot prove the Bet365 price was available at the same moment as the Pinnacle close.

## Verdict

**NO-GO.**

- The Elo, surface, fatigue, ranking and head-to-head model does not match the Pinnacle close, and adding it to Pinnacle does not improve on Pinnacle.
- Single-book Bet365 vs Pinnacle shows a positive but statistically insignificant and year-unstable ROI. It does not meet a verified-edge bar.
- Retirement rules and stale or bad prices do not explain the result.

## Unanswered questions and remaining tests

1. **Opening vs closing prices.** tennis-data has no timestamps. A true stale-line test needs opening odds or time-stamped odds snapshots. If Bet365 prices lag Pinnacle moves, betting at the earlier Bet365 price is a different strategy from betting at the close.
2. **2026 Pinnacle coverage.** Pinnacle odds are missing after January 2026 in these files. Another free source of 2026 Pinnacle closes would let 2026 be scored fully.
3. **Pre-registered follow-up on WTA 250 and ATP 500.** These could be checked on data that was not used here: pre-2016 seasons, or forward 2026–27 matches once Pinnacle odds are available. Treat them as hypotheses only, not as an edge.
4. **Other angles not tested here:**
   - set and game handicap markets, and totals
   - serve/return point-level models (for example from Jeff Sackmann's match stats), which carry more information than Elo
   - in-play prices
   - exchange prices (Betfair Exchange columns exist from about 2025)

   Each would need its own leak-free OOS test.
