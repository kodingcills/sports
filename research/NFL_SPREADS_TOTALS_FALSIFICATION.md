# NFL Spreads & Totals: Causal EPA Model vs Closing Lines (nflverse 2016-2026)

**Verdict: NO-GO.** Across 1,660 out-of-sample games (2021 through 2026 Week 16, 2021-09-09 to 2026-12-27), no strictly walk-forward spread or total model beats the nflverse closing line on RMSE with a CI clear of zero, and no edge threshold produces an ATS or totals ROI whose week-clustered 95% CI is above zero at -110 or -105. The one sub-signal with a positive CI (betting the under in outdoor games with recorded wind >= 12 mph, +15.6% [-110]) uses realized game-time wind, disappears in 2024-2025, and is weaker in 2016-2020, so it is not tradable evidence.

Script: `research/nfl_spreads_totals_falsification.py`. Cached inputs and `results.json` live under `data/spl98/` (gitignored). Cost: $0 live capital, $0 BigQuery, $0 paid APIs (13 free nflverse downloads: schedules + play-by-play 2015-2026).

## Data and sign convention

- nflverse `games.csv` schedule/closing lines and `play_by_play_{2015..2026}.parquet`.
- Settled games with both lines: 2,997 from 2016-2026 (features start in 2016 using 2015 play-by-play as history). OOS by season: 2021: 285, 2022: 284, 2023: 285, 2024: 285, 2025: 285, 2026: 236.
- **Sign convention verified, not assumed** (3,263 settled games since 2015): corr(`spread_line`, `home_score - away_score`) = +0.442; mean `spread_line` when the home team is favored by moneyline = +5.67 (n=2026), when the away team is favored = -4.55 (n=1220). So **positive `spread_line` = home favored**, and the home team covers when `(home_score - away_score) - spread_line > 0`.
- OOS base rates: home cover 49.7%, over 49.1% (pushes: 41 spreads, 13 totals). Always-home -5.0%, always-away -3.9%, always-over -6.2%, always-under -2.8% at -110.
- Listed closing spread odds in the OOS window have median -110 / -109; totals -110 / -110. ROI is reported at flat -110 and -105 as specified, plus listed closing odds in `results.json`.

## Features (strictly causal)

Every team feature for a game uses only that team's games in **strictly earlier weeks** (same-week games excluded). Snapshots are taken before each week's games update the state; week-1 `std_games` is 0 for every team, confirming no within-season leakage.

- Play-level offense/defense from play-by-play (pass + run plays): EPA/play, pass EPA, rush EPA, success rate, explosive rate (pass 20+ / rush 10+ yards), turnover rate, red-zone trip TD rate, plays per game, pass rate.
- Two summaries per metric: exponentially weighted (halflife 6 games, carried across seasons with 40% regression to the prior league mean) and season-to-date shrunk toward the EWMA prior (weight n/(n+4)).
- Fumble luck: own fumbles lost share, opponent fumbles recovered share, net fumble luck, over season-to-date, trailing (decay 0.85) and previous-season windows.
- Schedule: rest differential, short weeks, Thursday, divisional, neutral site, postseason, early season; QB continuity (starter changed from last game; starter is not the team's primary starter) from schedule QB IDs.
- Totals add wind (0 indoors), temperature (70 indoors), cold (<= 32F outdoors), dome/closed roof, retractable open, pace and pass-rate sums.
- Spread models use home-minus-away differences (47 features); totals models use sums (51 features). Residual models also get the closing line as a feature.
- Relocations mapped (OAK->LV, SD->LAC, STL->LA) so team history carries over.

Caveats on causality: schedule QB IDs and weather are recorded for the game as played. QB IDs are normally known before kickoff, but realized wind/temperature are game-time observations, which if anything favors the model.

## Models and walk-forward design

- Weekly walk-forward: for each OOS season and week, train on all games from 2016 up to the previous week (expanding window), predict that week.
- Hyperparameters (ridge alpha in {1, 10, 100, 1k, 10k}; LightGBM leaves/min-data with early stopping) are chosen each season on the last fully completed prior season, then refit on all prior data.
- Four targets: spread fundamental (predict margin), spread residual (predict margin - spread_line), totals fundamental (predict total points), totals residual (predict total - total_line). Each with ridge and native `lgb.train`, plus ridge+LightGBM averages.
- Market-shrunk blends: prediction = close + w * (model - close), with w fit on the prior season's walk-forward predictions only (clipped to [0, 1.5]). Blend weights for the residual spread average by season: 2021: 0.99, 2022: 0.26, 2023: 0.49, 2024: 0.00, 2025: 0.48, 2026: 0.28; residual totals average: 2021: 1.23, 2022: 1.50, 2023: 0.47, 2024: 1.50, 2025: 0.41, 2026: 0.98.
- Scoring: pushes excluded from win rate; ROI = profit / bets including pushes (push returns stake). 95% CIs from 2,000 bootstrap resamples clustered by season-week. Breakeven: 52.38% at -110, 51.22% at -105.

## Accuracy vs the closing line (OOS 2021-2026)

| Model | RMSE | Close RMSE | RMSE diff [95% CI] | MAE | Close MAE | corr(edge, close residual) |
|---|---|---|---|---|---|---|
| `spread_fund_ridge` | 12.951 | 12.557 | +0.394 [+0.228, +0.554] | 10.043 | 9.698 | +0.002 |
| `spread_fund_lgb` | 13.085 | 12.557 | +0.528 [+0.350, +0.703] | 10.173 | 9.698 | -0.012 |
| `spread_resid_ridge` | 12.569 | 12.557 | +0.012 [-0.024, +0.049] | 9.717 | 9.698 | +0.025 |
| `spread_resid_lgb` | 12.599 | 12.557 | +0.042 [-0.036, +0.119] | 9.752 | 9.698 | +0.030 |
| `spread_fund_avg` | 12.973 | 12.557 | +0.416 [+0.257, +0.576] | 10.066 | 9.698 | -0.006 |
| `spread_resid_avg` | 12.564 | 12.557 | +0.007 [-0.037, +0.055] | 9.716 | 9.698 | +0.035 |
| `spread_fund_avg_blend` | 12.588 | 12.557 | +0.031 [+0.008, +0.056] | 9.724 | 9.698 | -0.041 |
| `spread_resid_avg_blend` | 12.560 | 12.557 | +0.003 [-0.032, +0.037] | 9.697 | 9.698 | +0.025 |
| `spread_fund_ridge_blend` | 12.605 | 12.557 | +0.048 [+0.019, +0.078] | 9.731 | 9.698 | -0.045 |
| `spread_resid_ridge_blend` | 12.593 | 12.557 | +0.036 [-0.010, +0.088] | 9.741 | 9.698 | +0.013 |
| `total_fund_ridge` | 13.366 | 13.085 | +0.281 [+0.163, +0.401] | 10.601 | 10.309 | +0.003 |
| `total_fund_lgb` | 13.350 | 13.085 | +0.265 [+0.130, +0.404] | 10.605 | 10.309 | +0.029 |
| `total_resid_ridge` | 13.103 | 13.085 | +0.018 [-0.039, +0.079] | 10.330 | 10.309 | +0.020 |
| `total_resid_lgb` | 13.034 | 13.085 | -0.051 [-0.108, +0.005] | 10.287 | 10.309 | +0.078 |
| `total_fund_avg` | 13.319 | 13.085 | +0.234 [+0.109, +0.348] | 10.571 | 10.309 | +0.017 |
| `total_resid_avg` | 13.054 | 13.085 | -0.031 [-0.080, +0.020] | 10.297 | 10.309 | +0.058 |
| `total_fund_avg_blend` | 13.102 | 13.085 | +0.017 [-0.017, +0.055] | 10.328 | 10.309 | +0.009 |
| `total_resid_avg_blend` | 13.085 | 13.085 | -0.000 [-0.059, +0.062] | 10.307 | 10.309 | +0.036 |
| `total_fund_ridge_blend` | 13.123 | 13.085 | +0.039 [+0.006, +0.075] | 10.341 | 10.309 | -0.021 |
| `total_resid_ridge_blend` | 13.189 | 13.085 | +0.104 [+0.020, +0.187] | 10.388 | 10.309 | -0.006 |

Pure fundamental models are clearly worse than the close (spread ridge +0.39 RMSE, CI entirely above zero; totals ridge +0.28). Market-residual models land essentially on top of the close: the best spread model (`spread_resid_avg_blend`) is +0.003 RMSE vs close, and the best totals model (`total_resid_lgb`) is -0.051 [-0.108, +0.005], a tiny improvement whose CI still touches zero. Model edges correlate with closing-line residuals at only about 0.00-0.08.

## ATS spreads (OOS 2021-2026)

| Model | Edge >= | Bets | W-L-P | Win % [95% CI] | ROI -110 [95% CI] | ROI -105 [95% CI] |
|---|---|---|---|---|---|---|
| `spread_fund_ridge` | 0 | 1660 | 804-815-41 | 49.7 [47.1, 52.1] | -5.1% [-9.6%, -0.5%] | -3.0% [-7.6%, +1.8%] |
| `spread_fund_ridge` | 0.5 | 1448 | 701-713-34 | 49.6 [46.9, 52.2] | -5.2% [-10.3%, -0.3%] | -3.1% [-8.1%, +2.1%] |
| `spread_fund_ridge` | 1 | 1227 | 589-611-27 | 49.1 [46.1, 52.1] | -6.2% [-11.8%, -0.7%] | -4.1% [-9.6%, +1.8%] |
| `spread_fund_ridge` | 1.5 | 1031 | 502-505-24 | 49.9 [46.8, 52.9] | -4.7% [-10.5%, +1.2%] | -2.6% [-8.4%, +3.5%] |
| `spread_fund_ridge` | 2 | 818 | 398-399-21 | 49.9 [46.2, 53.6] | -4.5% [-11.4%, +2.4%] | -2.4% [-9.2%, +4.3%] |
| `spread_fund_ridge` | 3 | 533 | 269-250-14 | 51.8 [47.7, 55.8] | -1.0% [-9.4%, +7.6%] | +1.2% [-7.3%, +9.6%] |
| `spread_fund_lgb` | 0 | 1660 | 808-811-41 | 49.9 [47.5, 52.4] | -4.6% [-9.3%, -0.0%] | -2.5% [-7.3%, +2.2%] |
| `spread_fund_lgb` | 0.5 | 1450 | 693-720-37 | 49.0 [46.5, 51.8] | -6.2% [-11.2%, -1.1%] | -4.1% [-9.3%, +1.0%] |
| `spread_fund_lgb` | 1 | 1274 | 618-626-30 | 49.7 [46.4, 52.8] | -5.0% [-10.7%, +0.8%] | -2.9% [-8.6%, +2.9%] |
| `spread_fund_lgb` | 1.5 | 1083 | 526-532-25 | 49.7 [46.4, 53.0] | -5.0% [-10.9%, +0.5%] | -2.9% [-9.1%, +3.0%] |
| `spread_fund_lgb` | 2 | 926 | 447-457-22 | 49.4 [46.0, 52.9] | -5.5% [-12.1%, +1.0%] | -3.4% [-10.0%, +3.5%] |
| `spread_fund_lgb` | 3 | 631 | 313-301-17 | 51.0 [46.6, 55.3] | -2.6% [-10.2%, +5.7%] | -0.5% [-8.9%, +7.6%] |
| `spread_resid_ridge` | 0 | 1660 | 829-790-41 | 51.2 [48.8, 53.6] | -2.2% [-6.6%, +2.2%] | -0.0% [-4.7%, +4.5%] |
| `spread_resid_ridge` | 0.5 | 599 | 302-287-10 | 51.3 [47.3, 55.3] | -2.1% [-9.8%, +4.9%] | +0.1% [-7.1%, +7.4%] |
| `spread_resid_ridge` | 1 | 187 | 90-96-1 | 48.4 [41.5, 55.1] | -7.6% [-20.8%, +5.4%] | -5.5% [-18.9%, +7.6%] |
| `spread_resid_ridge` | 1.5 | 118 | 57-60-1 | 48.7 [36.7, 58.7] | -6.9% [-28.4%, +13.1%] | -4.8% [-26.2%, +15.2%] |
| `spread_resid_ridge` | 2 | 74 | 38-35-1 | 52.1 [40.0, 64.4] | -0.6% [-23.4%, +22.4%] | +1.6% [-22.7%, +24.9%] |
| `spread_resid_ridge` | 3 | 30 | 16-14-0 | 53.3 [36.7, 73.3] | +1.8% [-30.0%, +38.2%] | +4.1% [-29.5%, +42.7%] |
| `spread_resid_lgb` | 0 | 1660 | 832-787-41 | 51.4 [49.0, 53.8] | -1.8% [-6.6%, +2.5%] | +0.3% [-4.3%, +5.0%] |
| `spread_resid_lgb` | 0.5 | 1094 | 542-522-30 | 50.9 [47.9, 54.1] | -2.7% [-8.1%, +3.3%] | -0.5% [-6.1%, +5.3%] |
| `spread_resid_lgb` | 1 | 664 | 329-317-18 | 50.9 [47.5, 54.4] | -2.7% [-9.4%, +3.8%] | -0.6% [-7.1%, +6.2%] |
| `spread_resid_lgb` | 1.5 | 370 | 182-179-9 | 50.4 [45.2, 55.9] | -3.7% [-13.4%, +6.2%] | -1.5% [-11.7%, +8.8%] |
| `spread_resid_lgb` | 2 | 229 | 107-118-4 | 47.6 [40.3, 54.7] | -9.1% [-22.8%, +5.4%] | -7.0% [-20.5%, +7.0%] |
| `spread_resid_lgb` | 3 | 85 | 47-38-0 | 55.3 [44.3, 65.9] | +5.6% [-15.2%, +26.4%] | +8.0% [-13.8%, +27.5%] |
| `spread_fund_avg` | 0 | 1660 | 799-820-41 | 49.4 [46.9, 52.0] | -5.6% [-10.3%, -0.8%] | -3.6% [-8.1%, +1.5%] |
| `spread_fund_avg` | 0.5 | 1442 | 703-705-34 | 49.9 [47.2, 52.7] | -4.6% [-9.9%, +0.6%] | -2.5% [-8.2%, +3.2%] |
| `spread_fund_avg` | 1 | 1237 | 602-607-28 | 49.8 [46.9, 52.7] | -4.8% [-10.3%, +0.7%] | -2.7% [-8.7%, +3.3%] |
| `spread_fund_avg` | 1.5 | 1017 | 496-498-23 | 49.9 [46.7, 53.0] | -4.6% [-10.7%, +1.3%] | -2.5% [-8.4%, +4.0%] |
| `spread_fund_avg` | 2 | 831 | 406-404-21 | 50.1 [46.7, 53.6] | -4.2% [-11.0%, +2.4%] | -2.1% [-8.7%, +4.6%] |
| `spread_fund_avg` | 3 | 517 | 259-244-14 | 51.5 [46.8, 56.0] | -1.7% [-10.2%, +6.9%] | +0.5% [-8.0%, +9.3%] |
| `spread_resid_avg` | 0 | 1660 | 851-768-41 | 52.6 [50.1, 54.9] | +0.3% [-4.2%, +4.7%] | +2.6% [-2.1%, +7.3%] |
| `spread_resid_avg` | 0.5 | 894 | 446-427-21 | 51.1 [48.1, 54.1] | -2.4% [-8.2%, +3.2%] | -0.3% [-5.9%, +5.4%] |
| `spread_resid_avg` | 1 | 406 | 196-202-8 | 49.2 [44.0, 54.3] | -5.9% [-15.4%, +3.5%] | -3.8% [-13.5%, +5.7%] |
| `spread_resid_avg` | 1.5 | 186 | 94-88-4 | 51.6 [44.6, 58.5] | -1.4% [-15.0%, +11.4%] | +0.8% [-13.0%, +13.5%] |
| `spread_resid_avg` | 2 | 80 | 46-33-1 | 58.2 [47.5, 69.1] | +11.0% [-9.7%, +31.3%] | +13.5% [-5.9%, +34.7%] |
| `spread_resid_avg` | 3 | 5 | 2-3-0 | 40.0 [0.0, 80.0] | -23.6% [-100.0%, +52.7%] | -21.9% [-100.0%, +56.2%] |
| `spread_fund_avg_blend` | 0 | 855 | 400-436-19 | 47.8 [44.5, 51.4] | -8.5% [-15.1%, -1.9%] | -6.4% [-12.9%, +0.6%] |
| `spread_fund_avg_blend` | 0.5 | 368 | 168-193-7 | 46.5 [41.5, 51.8] | -10.9% [-20.7%, -1.0%] | -9.0% [-18.7%, +1.4%] |
| `spread_fund_avg_blend` | 1 | 125 | 57-63-5 | 47.5 [38.0, 56.0] | -8.9% [-25.4%, +6.7%] | -7.0% [-24.6%, +8.9%] |
| `spread_fund_avg_blend` | 1.5 | 36 | 18-18-0 | 50.0 [32.4, 68.6] | -4.5% [-38.4%, +31.7%] | -2.4% [-38.3%, +33.9%] |
| `spread_fund_avg_blend` | 2 | 11 | 6-5-0 | 54.5 [25.0, 88.9] | +4.1% [-47.9%, +69.7%] | +6.5% [-46.8%, +73.5%] |
| `spread_fund_avg_blend` | 3 | 2 | 0-2-0 | 0.0 [0.0, 0.0] | -100.0% [-100.0%, -100.0%] | -100.0% [-100.0%, -100.0%] |
| `spread_resid_avg_blend` | 0 | 1375 | 710-628-37 | 53.1 [50.6, 55.7] | +1.3% [-3.5%, +6.0%] | +3.5% [-1.3%, +8.2%] |
| `spread_resid_avg_blend` | 0.5 | 320 | 158-156-6 | 50.3 [44.9, 55.3] | -3.9% [-13.5%, +5.7%] | -1.7% [-11.7%, +8.0%] |
| `spread_resid_avg_blend` | 1 | 151 | 75-73-3 | 50.7 [41.9, 58.9] | -3.2% [-19.2%, +12.9%] | -1.0% [-17.8%, +15.3%] |
| `spread_resid_avg_blend` | 1.5 | 81 | 44-36-1 | 55.0 [42.7, 66.3] | +4.9% [-16.8%, +26.9%] | +7.3% [-15.0%, +29.7%] |
| `spread_resid_avg_blend` | 2 | 39 | 24-15-0 | 61.5 [45.7, 77.8] | +17.5% [-14.1%, +48.5%] | +20.1% [-10.3%, +53.0%] |
| `spread_resid_avg_blend` | 3 | 2 | 1-1-0 | 50.0 [0.0, 100.0] | -4.5% [-100.0%, +90.9%] | -2.4% [-100.0%, +95.2%] |

## Game totals (OOS 2021-2026)

| Model | Edge >= | Bets | W-L-P | Win % [95% CI] | ROI -110 [95% CI] | ROI -105 [95% CI] |
|---|---|---|---|---|---|---|
| `total_fund_ridge` | 0 | 1660 | 827-820-13 | 50.2 [48.0, 52.5] | -4.1% [-8.4%, +0.3%] | -2.0% [-6.2%, +2.5%] |
| `total_fund_ridge` | 0.5 | 1440 | 707-721-12 | 49.5 [47.2, 51.8] | -5.4% [-9.7%, -1.1%] | -3.3% [-7.9%, +1.2%] |
| `total_fund_ridge` | 1 | 1223 | 605-606-12 | 50.0 [47.3, 52.8] | -4.6% [-9.6%, +0.6%] | -2.4% [-8.1%, +3.0%] |
| `total_fund_ridge` | 1.5 | 1030 | 500-520-10 | 49.0 [46.2, 52.1] | -6.4% [-12.1%, -0.8%] | -4.3% [-10.2%, +1.8%] |
| `total_fund_ridge` | 2 | 834 | 405-421-8 | 49.0 [45.7, 52.4] | -6.3% [-12.4%, -0.0%] | -4.2% [-10.4%, +1.9%] |
| `total_fund_ridge` | 3 | 513 | 252-256-5 | 49.6 [45.7, 53.7] | -5.2% [-12.8%, +2.5%] | -3.1% [-11.0%, +4.6%] |
| `total_fund_lgb` | 0 | 1660 | 835-812-13 | 50.7 [48.4, 53.0] | -3.2% [-7.5%, +1.3%] | -1.0% [-5.5%, +3.4%] |
| `total_fund_lgb` | 0.5 | 1436 | 721-702-13 | 50.7 [48.5, 53.0] | -3.2% [-7.5%, +1.2%] | -1.1% [-5.6%, +3.5%] |
| `total_fund_lgb` | 1 | 1231 | 617-603-11 | 50.6 [48.0, 53.0] | -3.4% [-8.5%, +1.4%] | -1.2% [-5.9%, +3.8%] |
| `total_fund_lgb` | 1.5 | 1024 | 510-506-8 | 50.2 [47.4, 53.1] | -4.1% [-9.4%, +1.2%] | -2.0% [-7.6%, +3.5%] |
| `total_fund_lgb` | 2 | 872 | 430-436-6 | 49.7 [46.4, 52.8] | -5.2% [-11.1%, +0.8%] | -3.0% [-8.8%, +2.9%] |
| `total_fund_lgb` | 3 | 589 | 281-306-2 | 47.9 [44.1, 51.8] | -8.6% [-15.8%, -1.0%] | -6.5% [-14.4%, +1.1%] |
| `total_resid_ridge` | 0 | 1660 | 844-803-13 | 51.2 [48.9, 53.6] | -2.2% [-6.8%, +2.3%] | +0.0% [-4.6%, +4.7%] |
| `total_resid_ridge` | 0.5 | 948 | 501-440-7 | 53.2 [50.2, 56.6] | +1.6% [-4.0%, +7.3%] | +3.9% [-1.9%, +9.5%] |
| `total_resid_ridge` | 1 | 499 | 255-241-3 | 51.4 [47.3, 56.1] | -1.8% [-10.3%, +7.2%] | +0.4% [-8.4%, +9.2%] |
| `total_resid_ridge` | 1.5 | 261 | 130-128-3 | 50.4 [43.1, 57.7] | -3.8% [-17.4%, +9.6%] | -1.6% [-15.7%, +12.0%] |
| `total_resid_ridge` | 2 | 166 | 81-83-2 | 49.4 [40.3, 58.7] | -5.6% [-21.9%, +11.9%] | -3.5% [-21.8%, +14.0%] |
| `total_resid_ridge` | 3 | 70 | 34-35-1 | 49.3 [39.2, 60.7] | -5.8% [-25.2%, +16.5%] | -3.7% [-24.7%, +16.9%] |
| `total_resid_lgb` | 0 | 1660 | 859-788-13 | 52.2 [49.9, 54.4] | -0.4% [-4.8%, +3.6%] | +1.8% [-2.4%, +6.2%] |
| `total_resid_lgb` | 0.5 | 974 | 519-445-10 | 53.8 [50.8, 56.8] | +2.8% [-3.2%, +8.4%] | +5.1% [-0.9%, +11.1%] |
| `total_resid_lgb` | 1 | 474 | 244-224-6 | 52.1 [47.6, 56.7] | -0.5% [-8.6%, +7.6%] | +1.8% [-7.1%, +10.3%] |
| `total_resid_lgb` | 1.5 | 225 | 124-99-2 | 55.6 [48.5, 63.3] | +6.1% [-7.8%, +20.2%] | +8.5% [-5.5%, +23.9%] |
| `total_resid_lgb` | 2 | 111 | 63-46-2 | 57.8 [47.3, 68.7] | +10.2% [-9.9%, +31.0%] | +12.6% [-7.7%, +33.6%] |
| `total_resid_lgb` | 3 | 36 | 21-15-0 | 58.3 [38.5, 78.1] | +11.4% [-24.6%, +48.0%] | +13.9% [-23.8%, +53.4%] |
| `total_fund_avg` | 0 | 1660 | 822-825-13 | 49.9 [47.7, 52.3] | -4.7% [-8.8%, -0.5%] | -2.5% [-7.1%, +2.0%] |
| `total_fund_avg` | 0.5 | 1437 | 708-716-13 | 49.7 [47.3, 52.1] | -5.0% [-9.4%, -0.7%] | -2.9% [-7.4%, +1.9%] |
| `total_fund_avg` | 1 | 1202 | 601-589-12 | 50.5 [47.9, 53.0] | -3.5% [-8.5%, +1.6%] | -1.4% [-6.4%, +3.8%] |
| `total_fund_avg` | 1.5 | 983 | 484-488-11 | 49.8 [46.7, 52.9] | -4.9% [-10.8%, +1.3%] | -2.8% [-8.8%, +3.5%] |
| `total_fund_avg` | 2 | 811 | 400-403-8 | 49.8 [46.7, 53.3] | -4.9% [-11.0%, +1.3%] | -2.7% [-9.0%, +3.8%] |
| `total_fund_avg` | 3 | 513 | 248-262-3 | 48.6 [44.8, 52.5] | -7.1% [-14.8%, +0.7%] | -5.0% [-12.7%, +2.8%] |
| `total_resid_avg` | 0 | 1660 | 856-791-13 | 52.0 [49.7, 54.2] | -0.8% [-5.0%, +3.4%] | +1.5% [-3.0%, +5.9%] |
| `total_resid_avg` | 0.5 | 949 | 499-442-8 | 53.0 [49.8, 56.4] | +1.2% [-4.9%, +7.8%] | +3.5% [-3.0%, +9.5%] |
| `total_resid_avg` | 1 | 438 | 232-200-6 | 53.7 [48.7, 58.9] | +2.5% [-6.5%, +11.8%] | +4.8% [-5.1%, +14.8%] |
| `total_resid_avg` | 1.5 | 218 | 113-101-4 | 52.8 [46.3, 59.7] | +0.8% [-10.9%, +13.4%] | +3.0% [-10.0%, +15.5%] |
| `total_resid_avg` | 2 | 101 | 54-46-1 | 54.0 [43.0, 66.7] | +3.1% [-20.1%, +23.6%] | +5.4% [-15.8%, +27.2%] |
| `total_resid_avg` | 3 | 19 | 12-6-1 | 66.7 [44.4, 88.9] | +25.8% [-14.4%, +61.4%] | +28.6% [-12.5%, +69.7%] |
| `total_fund_avg_blend` | 0 | 1090 | 544-536-10 | 50.4 [47.6, 53.3] | -3.8% [-9.3%, +1.3%] | -1.6% [-6.7%, +4.1%] |
| `total_fund_avg_blend` | 0.5 | 641 | 326-307-8 | 51.5 [48.0, 55.4] | -1.7% [-8.7%, +5.4%] | +0.5% [-6.3%, +8.0%] |
| `total_fund_avg_blend` | 1 | 353 | 177-170-6 | 51.0 [45.8, 56.9] | -2.6% [-13.1%, +7.5%] | -0.4% [-10.6%, +10.6%] |
| `total_fund_avg_blend` | 1.5 | 187 | 97-88-2 | 52.4 [45.7, 59.9] | +0.1% [-13.2%, +13.8%] | +2.3% [-11.7%, +17.0%] |
| `total_fund_avg_blend` | 2 | 92 | 43-49-0 | 46.7 [37.6, 55.8] | -10.8% [-26.6%, +5.6%] | -8.7% [-25.9%, +8.5%] |
| `total_fund_avg_blend` | 3 | 24 | 10-14-0 | 41.7 [23.1, 61.9] | -20.5% [-56.6%, +18.2%] | -18.7% [-55.6%, +18.8%] |
| `total_resid_avg_blend` | 0 | 1660 | 856-791-13 | 52.0 [49.7, 54.3] | -0.8% [-5.0%, +3.6%] | +1.5% [-3.0%, +5.9%] |
| `total_resid_avg_blend` | 0.5 | 806 | 430-368-8 | 53.9 [50.4, 57.3] | +2.8% [-3.3%, +9.5%] | +5.2% [-1.3%, +11.8%] |
| `total_resid_avg_blend` | 1 | 416 | 225-187-4 | 54.6 [49.2, 60.4] | +4.2% [-6.4%, +14.0%] | +6.6% [-3.3%, +17.2%] |
| `total_resid_avg_blend` | 1.5 | 270 | 143-123-4 | 53.8 [47.3, 60.4] | +2.6% [-9.4%, +14.3%] | +4.9% [-6.9%, +18.0%] |
| `total_resid_avg_blend` | 2 | 185 | 96-86-3 | 52.7 [45.8, 60.0] | +0.7% [-12.7%, +14.5%] | +2.9% [-11.3%, +16.4%] |
| `total_resid_avg_blend` | 3 | 74 | 38-35-1 | 52.1 [38.2, 66.2] | -0.6% [-26.4%, +25.1%] | +1.6% [-25.4%, +28.7%] |

No row in either table has a 95% CI above zero at -110 or -105. The best-looking cells are small or unstable: `spread_resid_avg_blend` at edge >= 0 is 53.1% and +1.3% [-3.5, +6.0] at -110 (+3.5% [-1.3, +8.2] at -105); `total_resid_avg_blend` at edge >= 1 is 54.6% and +4.2% [-6.4, +14.0] at -110; `total_resid_lgb` at edge >= 2 is 57.8% on only 111 bets, +10.2% [-9.9, +31.0]. With roughly 20 model variants x 6 thresholds, a few positive point estimates are expected by chance, and none survives its CI.

## Year-by-year stability (win % / ROI at -110)

| Model | Edge >= | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|
| `spread_fund_avg` | 0 | 48.4% / -7.5% (n=285) | 49.6% / -5.1% (n=284) | 47.6% / -8.7% (n=285) | 54.4% / +3.9% (n=285) | 47.5% / -9.2% (n=285) | 48.2% / -7.6% (n=236) |
| `spread_fund_avg` | 1 | 50.7% / -3.2% (n=216) | 53.7% / +2.4% (n=210) | 46.5% / -10.7% (n=211) | 52.6% / +0.5% (n=211) | 46.6% / -10.9% (n=209) | 48.3% / -7.6% (n=180) |
| `spread_resid_avg` | 0 | 53.7% / +2.6% (n=285) | 52.9% / +1.0% (n=284) | 50.6% / -3.3% (n=285) | 50.2% / -4.1% (n=285) | 51.1% / -2.5% (n=285) | 57.9% / +10.2% (n=236) |
| `spread_resid_avg` | 1 | 50.4% / -3.7% (n=129) | 55.6% / +5.7% (n=57) | 53.8% / +2.4% (n=15) | 45.1% / -13.9% (n=82) | 48.7% / -6.9% (n=118) | 20.0% / -61.8% (n=5) |
| `spread_resid_avg_blend` | 0 | 53.7% / +2.6% (n=285) | 52.9% / +1.0% (n=284) | 50.6% / -3.3% (n=285) | - | 51.1% / -2.5% (n=285) | 57.9% / +10.2% (n=236) |
| `spread_resid_avg_blend` | 1 | 50.4% / -3.7% (n=127) | - | - | - | 52.2% / -0.4% (n=24) | - |
| `total_fund_avg` | 0 | 51.1% / -2.5% (n=285) | 52.0% / -0.8% (n=284) | 53.4% / +1.9% (n=285) | 50.7% / -3.2% (n=285) | 47.0% / -10.2% (n=285) | 44.5% / -15.1% (n=236) |
| `total_fund_avg` | 1 | 52.8% / +0.8% (n=199) | 53.5% / +2.0% (n=205) | 55.1% / +5.0% (n=211) | 51.0% / -2.6% (n=205) | 49.0% / -6.4% (n=204) | 40.4% / -22.8% (n=178) |
| `total_resid_lgb` | 0 | 49.3% / -5.8% (n=285) | 55.2% / +5.2% (n=284) | 50.2% / -4.1% (n=285) | 56.7% / +8.2% (n=285) | 48.8% / -6.9% (n=285) | 53.0% / +1.1% (n=236) |
| `total_resid_lgb` | 1 | 46.7% / -10.9% (n=45) | 60.0% / +14.3% (n=66) | 50.0% / -4.5% (n=155) | 56.4% / +7.5% (n=135) | 41.3% / -21.1% (n=46) | 51.9% / -1.0% (n=27) |
| `total_resid_avg_blend` | 0 | 52.5% / +0.2% (n=285) | 53.0% / +1.2% (n=284) | 49.5% / -5.5% (n=285) | 53.2% / +1.5% (n=285) | 51.6% / -1.5% (n=285) | 52.1% / -0.5% (n=236) |
| `total_resid_avg_blend` | 1 | 50.0% / -4.5% (n=30) | 57.8% / +10.3% (n=148) | 72.2% / +37.9% (n=18) | 51.8% / -1.0% (n=194) | - | 50.0% / -4.5% (n=26) |

The residual spread average's best season is 2026 (57.9%, +10.2% at edge >= 0) but it lost at -110 in 2023, 2024 and 2025. Totals residual LightGBM swings from +8.2% (2024) to -6.9% (2025). No model is positive in most seasons at a consistent threshold.

## Key numbers (3 and 7)

| Model | Bucket | Edge >= | Bets | Win % | ROI -110 [95% CI] |
|---|---|---|---|---|---|
| `spread_fund_avg` | line_3 | 0 | 244 | 48.4 | -6.8% [-18.7%, +4.6%] |
| `spread_fund_avg` | line_3 | 1.5 | 147 | 48.9 | -6.1% [-20.4%, +8.2%] |
| `spread_fund_avg` | line_7 | 0 | 81 | 55.3 | +5.2% [-15.9%, +25.7%] |
| `spread_fund_avg` | line_7 | 1.5 | 50 | 58.3 | +10.9% [-14.4%, +36.6%] |
| `spread_fund_avg` | line_2.5_to_3.5 | 0 | 617 | 52.0 | -0.6% [-7.5%, +6.1%] |
| `spread_fund_avg` | line_2.5_to_3.5 | 1.5 | 376 | 50.5 | -3.4% [-12.2%, +5.9%] |
| `spread_fund_avg` | line_6.5_to_7.5 | 0 | 252 | 50.6 | -3.3% [-14.2%, +7.2%] |
| `spread_fund_avg` | line_6.5_to_7.5 | 1.5 | 152 | 50.0 | -4.5% [-20.5%, +10.6%] |
| `spread_fund_avg` | other | 0 | 791 | 46.9 | -10.3% [-17.6%, -3.2%] |
| `spread_fund_avg` | other | 1.5 | 489 | 49.4 | -5.6% [-13.6%, +3.0%] |
| `spread_resid_avg` | line_3 | 0 | 244 | 51.6 | -1.3% [-12.0%, +9.6%] |
| `spread_resid_avg` | line_3 | 1.5 | 21 | 52.6 | +0.4% [-39.2%, +35.1%] |
| `spread_resid_avg` | line_7 | 0 | 81 | 55.3 | +5.2% [-14.6%, +26.0%] |
| `spread_resid_avg` | line_7 | 1.5 | 11 | 63.6 | +21.5% [-42.7%, +90.9%] |
| `spread_resid_avg` | line_2.5_to_3.5 | 0 | 617 | 54.7 | +4.3% [-2.4%, +10.7%] |
| `spread_resid_avg` | line_2.5_to_3.5 | 1.5 | 60 | 56.9 | +8.3% [-12.8%, +28.5%] |
| `spread_resid_avg` | line_6.5_to_7.5 | 0 | 252 | 49.4 | -5.6% [-18.4%, +8.2%] |
| `spread_resid_avg` | line_6.5_to_7.5 | 1.5 | 30 | 53.3 | +1.8% [-36.4%, +43.2%] |
| `spread_resid_avg` | other | 0 | 791 | 51.9 | -0.9% [-7.1%, +5.6%] |
| `spread_resid_avg` | other | 1.5 | 96 | 47.9 | -8.4% [-25.7%, +11.0%] |
| `spread_resid_avg_blend` | line_3 | 0 | 198 | 51.1 | -2.1% [-14.8%, +9.6%] |
| `spread_resid_avg_blend` | line_3 | 1.5 | 7 | 42.9 | -18.2% [-72.7%, +36.4%] |
| `spread_resid_avg_blend` | line_7 | 0 | 66 | 60.7 | +14.6% [-11.3%, +36.4%] |
| `spread_resid_avg_blend` | line_7 | 1.5 | 6 | 33.3 | -36.4% [-100.0%, +52.7%] |
| `spread_resid_avg_blend` | line_2.5_to_3.5 | 0 | 515 | 54.6 | +4.0% [-3.3%, +11.3%] |
| `spread_resid_avg_blend` | line_2.5_to_3.5 | 1.5 | 25 | 56.0 | +6.9% [-23.6%, +34.4%] |
| `spread_resid_avg_blend` | line_6.5_to_7.5 | 0 | 198 | 52.3 | -0.1% [-15.0%, +14.0%] |
| `spread_resid_avg_blend` | line_6.5_to_7.5 | 1.5 | 15 | 46.7 | -10.9% [-64.2%, +59.2%] |
| `spread_resid_avg_blend` | other | 0 | 662 | 52.1 | -0.4% [-7.7%, +6.3%] |
| `spread_resid_avg_blend` | other | 1.5 | 41 | 57.5 | +9.5% [-17.8%, +39.7%] |
| `spread_fund_avg_blend` | line_3 | 0 | 114 | 48.1 | -7.5% [-24.1%, +9.0%] |
| `spread_fund_avg_blend` | line_3 | 1.5 | 4 | 50.0 | -4.5% [-100.0%, +90.9%] |
| `spread_fund_avg_blend` | line_7 | 0 | 46 | 47.7 | -8.5% [-42.2%, +17.8%] |
| `spread_fund_avg_blend` | line_7 | 1.5 | 2 | 100.0 | +90.9% [+90.9%, +90.9%] |
| `spread_fund_avg_blend` | line_2.5_to_3.5 | 0 | 313 | 51.5 | -1.7% [-10.3%, +6.4%] |
| `spread_fund_avg_blend` | line_2.5_to_3.5 | 1.5 | 14 | 50.0 | -4.5% [-49.2%, +40.0%] |
| `spread_fund_avg_blend` | line_6.5_to_7.5 | 0 | 122 | 49.2 | -6.0% [-22.9%, +10.3%] |
| `spread_fund_avg_blend` | line_6.5_to_7.5 | 1.5 | 3 | 66.7 | +27.3% [-100.0%, +90.9%] |
| `spread_fund_avg_blend` | other | 0 | 420 | 44.8 | -14.2% [-24.4%, -4.7%] |
| `spread_fund_avg_blend` | other | 1.5 | 19 | 47.4 | -9.6% [-56.6%, +37.9%] |

Nothing around 3 or 7 clears its CI. The residual spread average on lines 2.5-3.5 is 54.7% / +4.3% [-2.4, +10.7] at edge >= 0, the closest, and it is not significant.

## Sub-signals

| Sub-signal | Bets | W-L-P | Win % | ROI -110 [95% CI] |
|---|---|---|---|---|
| `wind_under_outdoor_wind_ge_12` | 209 | 125-81-3 | 60.7 | +15.6% [+4.1%, +26.7%] |
| `wind_under_outdoor_wind_ge_15` | 95 | 57-36-2 | 61.3 | +16.7% [-1.0%, +34.3%] |
| `wind_under_outdoor_wind_ge_20` | 21 | 11-10-0 | 52.4 | +0.0% [-42.7%, +40.7%] |
| `cold_under_outdoor_temp_le_32` | 77 | 36-39-2 | 48.0 | -8.1% [-31.3%, +9.8%] |
| `fade_fumble_luck_season_top50pct` | 610 | 305-293-12 | 51.0 | -2.6% [-10.1%, +4.4%] |
| `fade_fumble_luck_season_top25pct` | 255 | 124-126-5 | 49.6 | -5.2% [-16.2%, +5.1%] |
| `fade_fumble_luck_trail_top50pct` | 642 | 305-321-16 | 48.7 | -6.8% [-13.3%, -0.4%] |
| `fade_fumble_luck_trail_top25pct` | 326 | 158-159-9 | 49.8 | -4.7% [-14.3%, +5.5%] |
| `fade_fumble_luck_prev_top50pct` | 830 | 414-398-18 | 51.0 | -2.6% [-9.2%, +4.5%] |
| `fade_fumble_luck_prev_top25pct` | 415 | 217-190-8 | 53.3 | +1.8% [-8.2%, +11.4%] |

- **Wind unders:** outdoor games with recorded wind >= 12 mph went under 125-81 in 2021-2026 (+15.6% [-110], CI [+4.1, +26.7]). But this uses realized game-time wind, not a pregame forecast; by season it was 39-21 (2021), 24-10 (2022), 23-9 (2023), then 18-20 (2024) and 17-19 (2025); in 2016-2020 the same rule was only 116-92 (+6.4%); wind >= 15 is +16.7% with CI [-1.0, +34.3]; wind >= 20 is flat; and 2026 wind is missing for 73% of outdoor games (2022: 46%). Treat as noise/decay, not edge. A fair test would need archived pregame wind forecasts and opening totals.
- **Cold unders (<= 32F):** 36-39, -8.2%.
- **Fumble-luck fades:** five of six variants lose; the best (fade previous-season net fumble luck, top 25% differential) is 53.3% / +1.8% [-8.2, +11.4]. Correlations between pregame fumble-luck differential and ATS margin are within +/-0.03. The closing line already prices fumble luck.

## Verdict

**NO-GO** for a $0 public-data NFL spread/total model against closing lines. The closing spread and total already contain essentially all the information in causal EPA, success, explosive, red-zone, pace, rest, QB-continuity and weather features. Pure fundamental models are significantly worse than the close; residual models tie it; betting results are indistinguishable from the vig.

## Unanswered / remaining

- **Opening vs closing lines:** nflverse lines are closing lines. A model that cannot beat the close could still beat an opener if it predicts line movement, but that requires historical opening spreads/totals for 2021-2026 (the local cache only has a partial 2021 opening snapshot). Not tested here.
- **Pregame weather forecasts** instead of realized wind for totals, and line movement after forecasts.
- **Best available price across books** (line shopping a half point) rather than flat -110, which could change ROI by ~1 point but cannot create predictive signal the close lacks.
