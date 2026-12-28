# NBA Spreads & Totals: Rest/B2B Fatigue, Travel/Altitude, 3PT Luck vs Closing Lines

**Verdict: NO-GO.** Across 6,614 out-of-sample regular-season games (2021-22 through 2026-27 to Dec 26, 2026), causal rest, travel, altitude, team-strength and 3PT-luck features do not beat the closing spread or the closing total. Pure fundamental models are clearly worse than the close. Market-residual models tie the close, and no edge threshold clears the -110 breakeven (52.38%) with a 95% CI above zero. The one standalone slice that looks positive out of sample, betting the home team when it has at least 2 more rest days, lost money in the three prior seasons and is flat over the full 2018-19 to 2026-27 sample.

$0 live capital, $0 BigQuery, $0 paid APIs. Offline backtest only. Script: research/nba_spreads_totals_falsification.py. Cached data: data/spl102/ (gitignored).

## Data

- Source: free public llimllib/nba_data dump (https://basketball-data.billmill.org/nba/nba.duckdb): stats.nba.com team game logs (points, ORtg, pace, 3PM/3PA) plus the betting_lines table.
- ESPN's historical scoreboard JSON does not carry odds (competitions[0].odds is absent for 2019, 2022, 2025 and 2026 dates). The closing lines in betting_lines come from sportsbookreview.com (through 2020-21), The Odds API consensus (2020-21 through 2025-26) and DraftKings / ESPN BET (2025-26, 2026-27). Where providers overlap, closing spreads agree closely (mean absolute difference 0.16 to 0.28 points; correlation >= 0.995). Priority used: Odds API consensus, then sportsbookreview, then DraftKings, then ESPN BET.
- Sign convention verified on settled games: close_spread is the home handicap (negative = home favored). Correlation of close_spread with home margin = -0.468. Mean close_spread is -6.75 when the home moneyline is the favorite and +5.09 when the away moneyline is the favorite. Home covers if (home points - away points) + close_spread > 0.
- Coverage, regular season only:

| Season | Games | With closing spread & total | Line source |
|---|---|---|---|
| 2018-19 | 1,230 | 1,230 | sportsbookreview |
| 2019-20 | 1,059 | 1,059 | sportsbookreview (+88 Odds API) |
| 2020-21 | 1,080 | 1,080 | Odds API consensus |
| 2021-22 | 1,230 | 1,230 | Odds API consensus |
| 2022-23 | 1,230 | 1,229 | Odds API consensus |
| 2023-24 | 1,230 | 1,230 | Odds API consensus |
| 2024-25 | 1,230 | 1,230 | Odds API consensus |
| 2025-26 | 1,230 | 1,230 | Odds API consensus |
| 2026-27 (to Dec 26) | 465 | 465 | DraftKings |

9,983 games from 2018-19 onward have both lines and are used for modeling. 2017-18 is warm-up for the EWMA ratings. 11 neutral-site games use the betting line's home designation.

- **OOS:** 6,614 games: 2021-22 1,230; 2022-23 1,229; 2023-24 1,230; 2024-25 1,230; 2025-26 1,230; 2026-27 465.

## Features (strictly causal)

Every team snapshot uses only games on strictly earlier dates (all games on a date are snapshotted before any of that date updates the state).

- Schedule: rest days (0 = back-to-back, capped at 4), B2B, B2B on the road, road-road B2B, 3 games in 4 nights, 4 games in 6 nights, rest differential, travel miles since the previous game (haversine between arena cities), travel on a B2B, road visitor at DEN/UTA, and altitude visitor on a B2B.
- Strength: EWMA (10-game half-life, 50% regression to league mean at season rollover) and season-to-date (shrunk toward EWMA) point differential, ORtg, DRtg, NetRtg, pace, 3P%, opponent 3P% allowed, 3PA rate.
- 3PT luck: season-to-date 3P% minus the team's EWMA 3P%, and season-to-date opponent 3P% allowed minus its EWMA.
- Sanity: EWMA NetRtg differential correlates 0.40 with margin and 0.84 with the market margin; the market correlates 0.47 with margin. B2B shares are 12-22% per team-game, as expected.

## Models

Weekly walk-forward. For each season week, models are trained on all earlier games back to 2018-19. Ridge (numpy) and native lightgbm.train. Hyperparameters are chosen on the previous completed season. Four targets per market: pure fundamental (predict margin / total) and market-residual (predict margin + close_spread / total - close_total), each with Ridge and LightGBM, plus Ridge/LGBM averages and a blend weight fit on the prior season's walk-forward predictions. The totals residual models also receive the closing total as a feature.

Scoring: date-clustered bootstrap, 2,000 resamples. Pushes return the stake (profit 0) and are excluded from win rate. ROI is per unit staked, pushes included in the denominator.

## Accuracy vs the close (OOS)

| Model | RMSE | Close RMSE | Diff (model - close) [95% CI] | Corr(edge, market residual) |
|---|---|---|---|---|
| Spread fundamental Ridge | 13.975 | 13.481 | +0.495 [+0.397, +0.584] | +0.006 |
| Spread fundamental LGBM | 14.039 | 13.481 | +0.558 [+0.462, +0.656] | -0.006 |
| Spread residual Ridge | 13.482 | 13.481 | +0.001 [-0.016, +0.018] | +0.020 |
| Spread residual LGBM | 13.487 | 13.481 | +0.006 [-0.012, +0.025] | +0.017 |
| Spread residual avg | 13.480 | 13.481 | -0.001 [-0.016, +0.013] | +0.022 |
| Spread residual avg blend | 13.480 | 13.481 | -0.001 [-0.011, +0.010] | +0.015 |
| Total fundamental Ridge | 18.573 | 17.940 | +0.632 [+0.527, +0.744] | -0.012 |
| Total fundamental LGBM | 18.598 | 17.940 | +0.657 [+0.547, +0.769] | -0.011 |
| Total residual Ridge | 17.933 | 17.940 | -0.008 [-0.032, +0.018] | +0.025 |
| Total residual LGBM | 17.933 | 17.940 | -0.007 [-0.028, +0.013] | +0.021 |
| Total residual avg | 17.927 | 17.940 | -0.014 [-0.033, +0.008] | +0.028 |
| Total residual avg blend | 17.932 | 17.940 | -0.008 [-0.027, +0.012] | +0.021 |

Fundamental models are significantly worse than the close in every OOS season. Residual models are statistically indistinguishable from the close; the tiny RMSE gains have CIs spanning zero, and the correlation between model edge and the market residual is about 0.02.

## Betting results (OOS)

Breakeven win rate: 52.38% at -110, 51.22% at -105. Base rates: home cover 49.7%, over 50.4%. Always-home ROI -5.1%, always-away -3.9%, always-over -3.7%, always-under -5.3% at -110.

### ATS spreads

| Model | Threshold | Bets | Win rate [95% CI] | ROI -110 [95% CI] | ROI -105 [95% CI] |
|---|---|---|---|---|---|
| Fundamental avg | 0 | 6,614 | 49.8% [48.6, 51.1] | -4.8% [-7.1, -2.5] | -2.7% [-5.1, -0.2] |
| Fundamental avg | 2 | 3,794 | 49.6% [47.9, 51.1] | -5.3% [-8.4, -2.3] | -3.2% [-6.4, +0.0] |
| Residual avg | 0 | 6,614 | 51.7% [50.5, 53.0] | -1.3% [-3.5, +1.1] | +1.0% [-1.4, +3.2] |
| Residual avg | 0.5 | 2,060 | 50.2% [48.1, 52.3] | -4.1% [-7.9, +0.1] | -1.9% [-6.1, +2.1] |
| Residual avg | 1 | 499 | 52.0% [47.5, 56.6] | -0.7% [-9.4, +8.2] | +1.6% [-7.2, +10.2] |
| Residual avg | 2 | 28 | 46.4% | -11.4% | -9.4% |
| Residual Ridge | 0 | 6,614 | 51.6% [50.4, 52.8] | -1.4% [-3.8, +1.0] | +0.8% [-1.6, +3.1] |
| Residual LGBM | 0 | 6,614 | 51.4% [50.2, 52.6] | -1.9% [-4.2, +0.5] | +0.3% [-2.0, +2.6] |
| Residual LGBM | 1 | 837 | 51.9% [48.3, 55.2] | -1.0% [-8.0, +5.4] | +1.3% [-5.5, +8.0] |
| Fundamental blend | 0 | 2,460 | 49.1% [46.9, 51.2] | -6.3% [-10.3, -2.1] | -4.2% [-8.4, +0.2] |

Spread residual avg by season at threshold 0, -110: 2021-22 +1.2%, 2022-23 -4.4%, 2023-24 -3.1%, 2024-25 +1.8%, 2025-26 -0.8%, 2026-27 -3.9%. Fundamental avg at threshold 0 is negative in all six OOS seasons.

### Totals

| Model | Threshold | Bets | Win rate [95% CI] | ROI -110 [95% CI] | ROI -105 [95% CI] |
|---|---|---|---|---|---|
| Fundamental avg | 0 | 6,614 | 49.5% [48.3, 50.9] | -5.4% [-7.8, -3.0] | -3.3% [-5.6, -0.9] |
| Residual avg | 0 | 6,614 | 51.5% [50.3, 52.7] | -1.7% [-3.8, +0.5] | +0.5% [-1.8, +2.8] |
| Residual avg | 1 | 1,507 | 53.8% [51.3, 56.4] | +2.7% [-2.2, +7.5] | +5.0% [+0.0, +9.9] |
| Residual avg | 1.5 | 438 | 53.9% [49.1, 58.4] | +2.9% [-6.0, +12.1] | — |
| Residual avg | 2 | 94 | 44.7% [34.8, 55.1] | -14.7% [-33.8, +4.3] | -12.8% |
| Residual LGBM | 1 | 1,653 | 52.8% [50.3, 55.2] | +0.7% [-3.9, +5.2] | +3.0% [-2.0, +7.6] |
| Residual LGBM | 1.5 | 497 | 55.4% [50.8, 59.9] | +5.7% [-2.8, +13.8] | +8.1% [-0.6, +16.9] |
| Residual LGBM | 2 | 151 | 56.3% [47.8, 64.5] | +7.5% [-8.0, +22.7] | +9.9% [-5.4, +25.8] |
| Residual blend | 1 | 1,004 | 52.7% [49.8, 55.6] | +0.6% [-5.2, +6.6] | +2.9% [-3.0, +8.6] |

The best-looking totals cells do not hold up. Residual avg at threshold 1 by season (-110): 2021-22 +4.6%, 2022-23 +9.4%, 2023-24 +7.9%, 2024-25 +0.4%, 2025-26 -0.8%, 2026-27 -6.1%. The edge decayed to nothing in the last two seasons. Residual LGBM at threshold 2 is concentrated in 2021-22 (134 of 151 bets); the other seasons contribute 17 bets. At -105 the threshold-1 residual avg lower bound is +0.0%, i.e. not distinguishable from zero, and it is one of dozens of threshold/model cells.

## Standalone sub-signals (OOS, -110 unless noted)

| Signal | Bets | Win rate [95% CI] | ROI -110 [95% CI] | ROI -105 [95% CI] |
|---|---|---|---|---|
| Away team on road B2B, home not B2B: bet home | 912 | 50.1% [46.7, 53.3] | -4.3% [-10.9, +2.1] | -2.1% |
| Away road-road B2B, home not B2B: bet home | 599 | 49.9% [45.9, 54.1] | -4.6% [-12.0, +2.9] | -2.5% |
| Home B2B, away not B2B: bet away | 725 | 53.3% [49.7, 56.8] | +1.7% [-5.5, +8.6] | +4.0% [-2.8, +10.6] |
| Home on 3-in-4, away not: bet away | 1,064 | 50.5% [47.5, 53.5] | -3.6% [-9.1, +2.1] | -1.4% |
| Away on 3-in-4, home not: bet home | 1,161 | 51.9% [49.0, 54.8] | -0.9% [-6.3, +4.6] | +1.4% |
| Home on 4-in-6, away not: bet away | 1,177 | 50.5% | -3.6% [-8.9, +2.2] | -1.4% |
| Away on 4-in-6, home not: bet home | 1,230 | 51.9% | -0.9% [-6.1, +4.4] | +1.3% |
| Rest advantage >= 2 days, either side: bet rested team | 637 | 55.4% [51.6, 59.2] | +5.7% [-1.3, +13.1] | +8.1% [+0.8, +15.4] |
| Home rest advantage >= 2: bet home | 370 | 56.9% [51.8, 62.2] | +8.4% [-1.0, +18.1] | +10.9% [+1.4, +20.8] |
| Away rest advantage >= 2: bet away | 267 | 53.4% [47.3, 59.2] | +2.0% [-8.8, +13.0] | +4.2% |
| Rest advantage >= 1 day: bet rested team | 2,996 | 50.1% [48.4, 51.9] | -4.3% [-7.8, -0.8] | -2.2% |
| Altitude visitor (DEN/UTA): bet home | 436 | 49.7% [45.1, 54.4] | -5.1% [-13.9, +3.9] | -3.0% |
| Altitude visitor on B2B: bet home | 71 | 51.4% [40.0, 64.2] | -1.8% [-23.6, +21.0] | +0.4% |
| Both teams B2B: bet under | 322 | 51.1% | -2.4% [-12.4, +7.1] | -0.2% |
| Any team B2B: bet under | 1,959 | 49.0% | -6.4% [-10.4, -2.5] | -4.3% |
| Fade 3PT net luck, top 50% differential | 2,839 | 50.3% | -3.9% [-7.2, -0.5] | -1.8% |
| Fade 3PT net luck, top 20% differential | 1,136 | 49.2% | -6.1% [-11.4, -0.7] | -4.0% |
| Fade own 3P% luck, top 20% | 1,136 | 48.9% | -6.5% [-12.0, -1.1] | -4.4% |
| Fade opponent-3P%-allowed luck, top 20% | 1,136 | 51.3% | -1.9% [-7.4, +3.9] | +0.2% |
| Both teams hot from 3, top 20%: bet under | 1,136 | 50.4% | -3.7% [-9.3, +2.3] | -1.5% |
| Both teams cold from 3, bottom 20%: bet over | 1,136 | 50.5% | -3.6% [-8.9, +2.1] | -1.4% |

**Rest advantage >= 2 days is not a real edge.** It is positive OOS, but the same rule on the three seasons before the OOS window (2018-19 to 2020-21) lost: home rest advantage >= 2 went 45.4% (210 games, ROI -13.1% at -110), and away rest advantage >= 2 went 49.0% (103 games, -6.2%). Over all nine seasons, home rest advantage >= 2 is 52.7% with ROI +0.6% (580 games), away rest advantage >= 2 is 52.2% with ROI -0.3% (370 games), and either side is 52.5% with ROI +0.3% (950 games). That is below the 52.38% breakeven once the earlier seasons are included, and the OOS result is a regime that did not exist before 2021-22 and turned negative in 2026-27 (home side 48.3%, ROI -7.8%, 29 games). It is also one of roughly 20 sub-signal slices, so a single CI that excludes zero at -105 is expected by chance.

B2B road fatigue, 3-in-4, 4-in-6, altitude and 3PT-luck regression are all priced by the close. Several lose significantly at -110 (rest advantage >= 1, any B2B under, fading 3PT luck).

## Verdict

**NO-GO.** With about 4x the NFL sample, the NBA closing spread and total already absorb rest, back-to-backs, schedule density, travel, altitude and 3PT shooting luck. Nothing here clears vig out of sample with stability.

## Unanswered / not tested

- Opening lines and line movement: opening spreads are missing for 2020-21 through 2025-26 in this source, so betting the open against a model, or trading open-to-close movement, was not tested.
- Injury and lineup news (late scratches, star rest) is not in the features. Closing lines include news up to tip, so a model without it is disadvantaged only relative to earlier prices.
- Actual prices vary around -110; listed closing spread odds are mostly unavailable for the Odds API consensus seasons, so results use flat -110 and -105.
- Neutral-site travel uses the designated home arena city (11 games).

