# NCAA Football (FBS) opponent-adjusted efficiency, margin luck and turnover luck vs closing spreads and totals

**Verdict: NO-GO.** Walk-forward opponent-adjusted efficiency, SP+-style margin / post-game win-expectancy luck and turnover-luck features do not beat closing FBS spreads or totals out of sample (2021-2026), overall or in any Power / Group-of-5 / Mixed or Aug-Sep / Oct-Dec slice. Every spread model loses at -110 at threshold 0, and the market-residual spread models essentially reproduce the close (predicted residual within about 1 point). Two pockets look positive but fail stability or multiple-testing checks: (a) totals residual LightGBM at |edge| >= 3 points, +12.1% on 310 bets, which exists only in 2024-2025 and is about 90% overs on low totals; (b) fading G5 teams with extreme season-to-date turnover margin, +9.8% on 360 bets, which lost 16.5% in 2018-2020 and has BH q = 0.64.

$0 offline falsification. No live orders, no paid APIs, no BigQuery. Script: `research/ncaaf_fbs_spreads_falsification.py`. Scratch data lives in `data/spl115/` (gitignored).

## 1. Data

| Source | What |
|---|---|
| sportsdataverse-data release `cfb_schedules` | ESPN schedules 2016-2026 (2026 through Dec 26, 2026): scores, divisions, conferences, week, neutral site, conference-game flag |
| release `espn_cfb_team_box` | team box scores: total/pass/rush yards, pass and rush attempts, first downs, turnovers, fumbles lost, interceptions |
| release `espn_cfb_adv_turnover` | total fumbles and fumbles lost per team-game (for fumble-recovery luck) |
| release `espn_cfb_betting` | sportsdataverse closing spread/total, used as cross-check and fallback |
| ESPN core API `.../college-football/events/{id}/competitions/{id}/odds` | every provider's spread/total per game, open/close fields where ESPN stores them (9,562 FBS-participant games, 0 failed) |

- FBS-participant completed games used for ratings: 9,562 (includes FBS vs FCS). FBS vs FBS with a closing spread: **8,356**. Duplicate game ids: 0; duplicate same-teams/same-date: 0; ties: 0.
- Model sample (FBS vs FBS, closing spread, 2017-2026): **7,596** spread games / 7,598 totals games. Held-out OOS 2021-2026: **4,740** spread games / 4,742 totals games. OOS tiers: Power vs Power **2,092**, G5 vs G5 **2,020**, Mixed **628**. OOS periods: Aug-Sep **1,399**, Oct-Dec **3,303**, January bowls **38**.
- Power = Power 5 (ACC, Big 12, Big Ten, Pac-12, SEC) plus Notre Dame through 2023; Power 4 (ACC, Big 12, Big Ten, SEC) plus Notre Dame from 2024. Other independents and the post-2023 Pac-12 remnants are treated as G5.
- Closing line = median across real sportsbooks on ESPN (DraftKings, Caesars variants, MGM, Unibet, Westgate, ESPN BET, PointsBet, SugarHouse, Titanbets, Betradar, offshore books in 2016, ...). Projection providers (teamrankings, accuscore, numberfire, consensus), SportsInsights and "Live Odds" providers are excluded. Median books per game: 6-10 (2016-2023), 1 (2024-2026: ESPN BET or DraftKings).
- **Sign convention:** the ESPN `spread` field matched the `details` text from the home perspective in 51,526 / 51,526 parsed provider rows. Pooled corr(margin, -close spread) = **0.662** (0.638-0.709 by season; the 0.65 bar is met pooled, though 2016, 2020, 2022 and 2026 individually sit at 0.638-0.649). Home teams covered **49.9%** of games with a spread. corr(total points, close total) = 0.417.
- **Data trap caught again:** the ESPN BET `close.pointSpread` field holds spread juice (-105 to -120) in 2022 and part of 2023 (1,123 rows with |value| > 70). Those values are discarded and the line is taken from `details`/`spread`; `close.total` is used only when it is inside [25, 110].
- Cross-check against the sportsdataverse betting release: corr 0.999, 96.2% within 1 point. 352 FBS-participant games had no usable sportsbook row in the core API (mostly 2017-2018 games listing only projection providers, plus some 2024 games); those use the release closing line. Release rows flagged unavailable (source `default`) are not used.
- Opening lines: ESPN stores an "Opening" provider for 2016 and open fields from 2023 onward. OOS games with an opening spread: 2,794 (2023: 416, 2024-2026: nearly all). 2017-2022 have essentially no opening lines.

| Season | FBS vs FBS | with spread | with total | with open | median books | corr(margin, -close) | home cover |
|---|---|---|---|---|---|---|---|
| 2016 (prior only) | 760 | 760 | 760 | 757 | 9 | 0.645 | 49.1% |
| 2017 | 776 | 776 | 776 | 4 | 6 | 0.685 | 47.6% |
| 2018 | 772 | 772 | 772 | 0 | 6 | 0.654 | 49.5% |
| 2019 | 774 | 774 | 774 | 0 | 7 | 0.709 | 50.2% |
| 2020 | 534 | 534 | 534 | 0 | 6 | 0.638 | 49.5% |
| 2021 | 770 | 770 | 770 | 0 | 10 | 0.663 | 51.3% |
| 2022 | 776 | 776 | 776 | 0 | 10 | 0.645 | 48.8% |
| 2023 | 792 | 792 | 792 | 416 | 10 | 0.652 | 49.5% |
| 2024 | 798 | 794 | 796 | 770 | 1 | 0.657 | 49.5% |
| 2025 | 808 | 808 | 808 | 808 | 1 | 0.669 | 51.1% |
| 2026 (to Dec 26) | 800 | 800 | 800 | 800 | 1 | 0.649 | 52.5% |

## 2. Features (strictly causal)

- **Opponent-adjusted efficiency:** ridge regressions refit every day on games with date strictly before the target date in the same season (same-day games excluded): points scored, yards per play, net passing yards per attempt, rushing yards per carry, each as mu + O_off - D_def + hca * home; pace (plays per team) as mu + P_off + P_def. Prior-season final ratings (carried over x0.65) enter as pseudo-games (weight 4 games). FCS opponents are included in the rating fits.
- **Turnover luck:** season-to-date turnover margin per game, and fumble-recovery luck = (opponent fumbles lost - 0.5 x opponent fumbles) - (own fumbles lost - 0.5 x own fumbles), from strictly earlier dates.
- **SP+-style margin luck:** expected margin from the yardage edge (margin ~ yards_for - yards_against + home flag, fit on strictly earlier dates across seasons); margin luck = actual margin - expected margin. Post-game win expectancy = Phi(expected margin / residual SD); win-expectancy luck = actual win - expected win. Season-to-date means and last-game values are used.
- **Situational:** rest days, bye (>= 12.5 days rest), short week (<= 5.5 days), neutral site, conference game, postseason, games played, tier flags and interactions (net rating x G5, net rating x early season).
- Walk-forward models train on prior seasons plus earlier weeks of the current season; hyperparameters are chosen on the last completed prior season. Note: for the 2018 prediction season the tuning split falls back to 2017 for both train and validation, so its LightGBM round count is unreliable; 2018 is outside the OOS window and is only used in the pre-OOS stability check.

## 3. Models

Weekly walk-forward Ridge (numpy) and LightGBM, for spreads and totals, each as:
- **pure fundamental**: predict margin (or total) from features only;
- **market-residual**: predict margin + close spread (or total - close total); the bet edge is the predicted residual.
Totals also get market-aware variants that add the closing total as a feature (`mkt_`).

Bets settle at -110 and -105; pushes return stake. Edge thresholds 0, 1, 2, 3+ points. 95% CIs are week-block bootstrap (season x week clusters), 2,000 resamples.

## 4. Results

RMSE difference = model - close (negative = model better). Threshold rows with fewer than 30 bets are omitted.

### Spread accuracy (OOS 2021-2026)
| Slice | Model | n | Model RMSE | Close RMSE | Diff [95% CI] |
|---|---|---|---|---|---|
| overall | fund_ridge | 4740 | 16.41 | 15.22 | +1.19 [+0.93, +1.51] |
| overall | fund_lgb | 4740 | 16.44 | 15.22 | +1.22 [+0.93, +1.54] |
| overall | fund_avg | 4740 | 16.37 | 15.22 | +1.15 [+0.88, +1.46] |
| overall | resid_ridge | 4740 | 15.22 | 15.22 | +0.01 [+0.00, +0.02] |
| overall | resid_lgb | 4740 | 15.22 | 15.22 | +0.00 [-0.02, +0.03] |
| overall | resid_avg | 4740 | 15.22 | 15.22 | +0.00 [-0.01, +0.01] |
| p4 | fund_ridge | 2092 | 15.84 | 15.15 | +0.69 [+0.47, +0.93] |
| p4 | fund_lgb | 2092 | 15.90 | 15.15 | +0.75 [+0.53, +0.98] |
| p4 | fund_avg | 2092 | 15.82 | 15.15 | +0.67 [+0.48, +0.90] |
| p4 | resid_ridge | 2092 | 15.16 | 15.15 | +0.01 [-0.00, +0.02] |
| p4 | resid_lgb | 2092 | 15.14 | 15.15 | -0.01 [-0.04, +0.02] |
| p4 | resid_avg | 2092 | 15.14 | 15.15 | -0.00 [-0.02, +0.01] |
| g5 | fund_ridge | 2020 | 16.15 | 15.50 | +0.64 [+0.38, +0.90] |
| g5 | fund_lgb | 2020 | 16.17 | 15.50 | +0.67 [+0.37, +0.94] |
| g5 | fund_avg | 2020 | 16.12 | 15.50 | +0.62 [+0.36, +0.89] |
| g5 | resid_ridge | 2020 | 15.51 | 15.50 | +0.01 [-0.01, +0.02] |
| g5 | resid_lgb | 2020 | 15.51 | 15.50 | +0.01 [-0.02, +0.04] |
| g5 | resid_avg | 2020 | 15.51 | 15.50 | +0.00 [-0.02, +0.02] |
| mixed | fund_ridge | 628 | 18.93 | 14.49 | +4.44 [+3.55, +5.33] |
| mixed | fund_lgb | 628 | 18.89 | 14.49 | +4.40 [+3.48, +5.32] |
| mixed | fund_avg | 628 | 18.78 | 14.49 | +4.29 [+3.38, +5.22] |
| mixed | resid_ridge | 628 | 14.49 | 14.49 | +0.00 [-0.02, +0.02] |
| mixed | resid_lgb | 628 | 14.52 | 14.49 | +0.03 [-0.01, +0.09] |
| mixed | resid_avg | 628 | 14.51 | 14.49 | +0.01 [-0.01, +0.04] |
| aug_sep | fund_ridge | 1399 | 17.46 | 14.65 | +2.81 [+2.27, +3.41] |
| aug_sep | fund_lgb | 1399 | 17.48 | 14.65 | +2.83 [+2.30, +3.40] |
| aug_sep | fund_avg | 1399 | 17.38 | 14.65 | +2.73 [+2.19, +3.31] |
| aug_sep | resid_ridge | 1399 | 14.66 | 14.65 | +0.01 [-0.00, +0.02] |
| aug_sep | resid_lgb | 1399 | 14.69 | 14.65 | +0.04 [-0.00, +0.09] |
| aug_sep | resid_avg | 1399 | 14.67 | 14.65 | +0.02 [-0.00, +0.05] |
| oct_dec | fund_ridge | 3303 | 15.93 | 15.43 | +0.50 [+0.34, +0.65] |
| oct_dec | fund_lgb | 3303 | 15.97 | 15.43 | +0.54 [+0.38, +0.69] |
| oct_dec | fund_avg | 3303 | 15.91 | 15.43 | +0.48 [+0.33, +0.63] |
| oct_dec | resid_ridge | 3303 | 15.44 | 15.43 | +0.01 [-0.00, +0.02] |
| oct_dec | resid_lgb | 3303 | 15.42 | 15.43 | -0.01 [-0.03, +0.01] |
| oct_dec | resid_avg | 3303 | 15.43 | 15.43 | -0.00 [-0.02, +0.01] |
| conference_games | fund_ridge | 3258 | 15.81 | 15.34 | +0.48 [+0.34, +0.62] |
| conference_games | fund_lgb | 3258 | 15.84 | 15.34 | +0.50 [+0.36, +0.65] |
| conference_games | fund_avg | 3258 | 15.79 | 15.34 | +0.45 [+0.32, +0.59] |
| conference_games | resid_ridge | 3258 | 15.34 | 15.34 | +0.01 [-0.00, +0.02] |
| conference_games | resid_lgb | 3258 | 15.33 | 15.34 | -0.01 [-0.03, +0.02] |
| conference_games | resid_avg | 3258 | 15.33 | 15.34 | -0.00 [-0.02, +0.01] |
| neutral | fund_ridge | 357 | 16.79 | 15.10 | +1.69 [+0.73, +2.53] |
| neutral | fund_lgb | 357 | 16.60 | 15.10 | +1.49 [+0.67, +2.29] |
| neutral | fund_avg | 357 | 16.62 | 15.10 | +1.51 [+0.68, +2.35] |
| neutral | resid_ridge | 357 | 15.12 | 15.10 | +0.02 [-0.03, +0.06] |
| neutral | resid_lgb | 357 | 15.07 | 15.10 | -0.04 [-0.10, +0.02] |
| neutral | resid_avg | 357 | 15.09 | 15.10 | -0.02 [-0.07, +0.03] |

### Spread bets (OOS)
| Slice | Model | Thr | Bets | Win rate | ROI -110 [95% CI] | ROI -105 |
|---|---|---|---|---|---|---|
| overall | fund_ridge | 0 | 4740 | 49.6% | -5.3% [-7.6%, -2.8%] | -3.2% |
| overall | fund_ridge | 1 | 3927 | 49.7% | -5.1% [-7.8%, -2.3%] | -2.9% |
| overall | fund_ridge | 2 | 3139 | 49.5% | -5.4% [-8.4%, -2.4%] | -3.3% |
| overall | fund_ridge | 3 | 2443 | 49.2% | -6.1% [-10.0%, -2.3%] | -4.0% |
| overall | fund_lgb | 0 | 4740 | 49.2% | -5.9% [-8.4%, -3.1%] | -3.8% |
| overall | fund_lgb | 1 | 3991 | 49.3% | -5.8% [-8.6%, -2.9%] | -3.7% |
| overall | fund_lgb | 2 | 3309 | 49.5% | -5.4% [-8.5%, -2.4%] | -3.3% |
| overall | fund_lgb | 3 | 2684 | 49.2% | -6.0% [-9.4%, -2.5%] | -3.8% |
| overall | fund_avg | 0 | 4740 | 49.6% | -5.2% [-7.8%, -2.5%] | -3.0% |
| overall | fund_avg | 1 | 3928 | 49.5% | -5.4% [-8.3%, -2.7%] | -3.3% |
| overall | fund_avg | 2 | 3185 | 49.2% | -6.0% [-9.2%, -2.9%] | -3.9% |
| overall | fund_avg | 3 | 2499 | 49.0% | -6.4% [-10.2%, -2.6%] | -4.3% |
| overall | resid_ridge | 0 | 4740 | 49.6% | -5.2% [-7.8%, -2.8%] | -3.1% |
| overall | resid_lgb | 0 | 4740 | 50.3% | -3.9% [-6.6%, -1.4%] | -1.8% |
| overall | resid_lgb | 1 | 713 | 50.2% | -4.1% [-10.9%, +2.6%] | -2.0% |
| overall | resid_lgb | 2 | 103 | 51.5% | -1.8% [-20.0%, +16.8%] | +0.5% |
| overall | resid_avg | 0 | 4740 | 49.8% | -4.8% [-7.6%, -2.0%] | -2.7% |
| overall | resid_avg | 1 | 176 | 49.4% | -5.6% [-17.2%, +6.5%] | -3.5% |
| p4 | fund_ridge | 0 | 2092 | 49.5% | -5.4% [-9.0%, -2.1%] | -3.3% |
| p4 | fund_ridge | 1 | 1708 | 49.5% | -5.4% [-9.4%, -1.5%] | -3.3% |
| p4 | fund_ridge | 2 | 1351 | 48.9% | -6.5% [-11.0%, -1.8%] | -4.4% |
| p4 | fund_ridge | 3 | 1027 | 49.1% | -6.2% [-11.9%, -0.6%] | -4.1% |
| p4 | fund_lgb | 0 | 2092 | 48.5% | -7.3% [-10.9%, -3.5%] | -5.2% |
| p4 | fund_lgb | 1 | 1749 | 48.9% | -6.6% [-10.5%, -2.6%] | -4.5% |
| p4 | fund_lgb | 2 | 1399 | 49.8% | -4.9% [-9.1%, -1.0%] | -2.8% |
| p4 | fund_lgb | 3 | 1125 | 49.1% | -6.1% [-11.0%, -1.4%] | -4.0% |
| p4 | fund_avg | 0 | 2092 | 49.4% | -5.5% [-9.2%, -2.0%] | -3.4% |
| p4 | fund_avg | 1 | 1712 | 48.9% | -6.6% [-10.6%, -2.6%] | -4.5% |
| p4 | fund_avg | 2 | 1361 | 48.9% | -6.6% [-11.2%, -2.0%] | -4.5% |
| p4 | fund_avg | 3 | 1037 | 48.7% | -6.9% [-12.0%, -1.8%] | -4.8% |
| p4 | resid_ridge | 0 | 2092 | 48.7% | -7.0% [-11.0%, -3.0%] | -4.9% |
| p4 | resid_lgb | 0 | 2092 | 50.3% | -3.9% [-7.8%, +0.1%] | -1.7% |
| p4 | resid_lgb | 1 | 315 | 49.2% | -6.0% [-15.8%, +2.8%] | -3.9% |
| p4 | resid_lgb | 2 | 47 | 59.6% | +13.7% [-12.9%, +39.2%] | +16.3% |
| p4 | resid_avg | 0 | 2092 | 50.5% | -3.5% [-8.0%, +0.6%] | -1.4% |
| p4 | resid_avg | 1 | 82 | 48.1% | -8.0% [-26.8%, +10.1%] | -5.9% |
| g5 | fund_ridge | 0 | 2020 | 49.9% | -4.8% [-8.2%, -1.3%] | -2.6% |
| g5 | fund_ridge | 1 | 1631 | 50.2% | -4.1% [-7.7%, -0.1%] | -1.9% |
| g5 | fund_ridge | 2 | 1242 | 50.5% | -3.6% [-7.9%, +0.7%] | -1.4% |
| g5 | fund_ridge | 3 | 925 | 50.8% | -3.1% [-8.7%, +2.9%] | -0.9% |
| g5 | fund_lgb | 0 | 2020 | 51.1% | -2.3% [-6.3%, +1.6%] | -0.1% |
| g5 | fund_lgb | 1 | 1657 | 51.2% | -2.1% [-6.3%, +2.5%] | +0.1% |
| g5 | fund_lgb | 2 | 1369 | 50.8% | -3.0% [-7.7%, +1.8%] | -0.8% |
| g5 | fund_lgb | 3 | 1060 | 50.4% | -3.7% [-9.1%, +2.0%] | -1.5% |
| g5 | fund_avg | 0 | 2020 | 50.5% | -3.5% [-7.2%, +0.3%] | -1.3% |
| g5 | fund_avg | 1 | 1643 | 51.0% | -2.5% [-6.5%, +1.4%] | -0.3% |
| g5 | fund_avg | 2 | 1293 | 50.6% | -3.3% [-7.8%, +1.9%] | -1.1% |
| g5 | fund_avg | 3 | 976 | 50.3% | -4.0% [-9.7%, +2.0%] | -1.9% |
| g5 | resid_ridge | 0 | 2020 | 50.0% | -4.5% [-9.0%, -0.2%] | -2.4% |
| g5 | resid_lgb | 0 | 2020 | 50.3% | -3.8% [-7.9%, +0.3%] | -1.7% |
| g5 | resid_lgb | 1 | 310 | 50.6% | -3.3% [-13.5%, +8.2%] | -1.1% |
| g5 | resid_lgb | 2 | 47 | 44.7% | -14.7% [-35.0%, +3.4%] | -12.8% |
| g5 | resid_avg | 0 | 2020 | 49.1% | -6.1% [-10.2%, -1.7%] | -4.0% |
| g5 | resid_avg | 1 | 81 | 51.2% | -2.1% [-18.3%, +12.3%] | +0.1% |
| mixed | fund_ridge | 0 | 628 | 49.0% | -6.3% [-13.9%, +1.7%] | -4.2% |
| mixed | fund_ridge | 1 | 588 | 48.9% | -6.6% [-14.4%, +1.6%] | -4.5% |
| mixed | fund_ridge | 2 | 546 | 48.7% | -6.9% [-15.3%, +1.8%] | -4.9% |
| mixed | fund_ridge | 3 | 491 | 46.3% | -11.5% [-19.3%, -2.7%] | -9.5% |
| mixed | fund_lgb | 0 | 628 | 45.5% | -13.0% [-19.7%, -6.0%] | -11.1% |
| mixed | fund_lgb | 1 | 585 | 45.1% | -13.8% [-21.3%, -6.6%] | -11.9% |
| mixed | fund_lgb | 2 | 541 | 45.6% | -12.8% [-21.3%, -4.3%] | -10.8% |
| mixed | fund_lgb | 3 | 499 | 46.9% | -10.4% [-19.0%, -2.1%] | -8.4% |
| mixed | fund_avg | 0 | 628 | 47.4% | -9.4% [-16.5%, -2.5%] | -7.3% |
| mixed | fund_avg | 1 | 573 | 46.8% | -10.5% [-18.4%, -2.8%] | -8.5% |
| mixed | fund_avg | 2 | 531 | 46.7% | -10.8% [-18.7%, -3.0%] | -8.8% |
| mixed | fund_avg | 3 | 486 | 46.9% | -10.4% [-19.1%, -1.7%] | -8.4% |
| mixed | resid_ridge | 0 | 628 | 51.5% | -1.8% [-8.7%, +5.0%] | +0.4% |
| mixed | resid_lgb | 0 | 628 | 50.0% | -4.5% [-10.4%, +1.6%] | -2.4% |
| mixed | resid_lgb | 1 | 88 | 52.3% | -0.2% [-23.2%, +22.7%] | +2.1% |
| mixed | resid_avg | 0 | 628 | 49.8% | -4.8% [-11.2%, +2.0%] | -2.7% |
| aug_sep | fund_ridge | 0 | 1399 | 49.2% | -6.0% [-10.5%, -1.1%] | -3.9% |
| aug_sep | fund_ridge | 1 | 1263 | 49.0% | -6.4% [-11.6%, -1.1%] | -4.4% |
| aug_sep | fund_ridge | 2 | 1131 | 48.8% | -6.8% [-12.2%, -1.5%] | -4.7% |
| aug_sep | fund_ridge | 3 | 992 | 48.6% | -7.2% [-13.6%, -0.8%] | -5.1% |
| aug_sep | fund_lgb | 0 | 1399 | 48.2% | -7.9% [-13.0%, -3.0%] | -5.8% |
| aug_sep | fund_lgb | 1 | 1281 | 48.0% | -8.3% [-13.2%, -3.4%] | -6.2% |
| aug_sep | fund_lgb | 2 | 1150 | 48.5% | -7.3% [-13.0%, -2.4%] | -5.2% |
| aug_sep | fund_lgb | 3 | 1003 | 47.9% | -8.5% [-14.0%, -3.1%] | -6.4% |
| aug_sep | fund_avg | 0 | 1399 | 48.4% | -7.5% [-12.3%, -2.7%] | -5.4% |
| aug_sep | fund_avg | 1 | 1250 | 48.8% | -6.7% [-12.0%, -1.7%] | -4.6% |
| aug_sep | fund_avg | 2 | 1119 | 48.4% | -7.5% [-12.6%, -2.3%] | -5.4% |
| aug_sep | fund_avg | 3 | 994 | 48.3% | -7.7% [-13.7%, -2.2%] | -5.7% |
| aug_sep | resid_ridge | 0 | 1399 | 50.1% | -4.2% [-8.5%, -0.2%] | -2.1% |
| aug_sep | resid_lgb | 0 | 1399 | 49.6% | -5.3% [-9.8%, -0.5%] | -3.2% |
| aug_sep | resid_lgb | 1 | 212 | 50.7% | -3.1% [-17.4%, +13.0%] | -1.0% |
| aug_sep | resid_lgb | 2 | 36 | 47.2% | -9.8% [-37.7%, +36.4%] | -7.8% |
| aug_sep | resid_avg | 0 | 1399 | 48.8% | -6.7% [-11.1%, -1.9%] | -4.6% |
| aug_sep | resid_avg | 1 | 63 | 45.9% | -12.0% [-32.6%, +13.6%] | -10.1% |
| oct_dec | fund_ridge | 0 | 3303 | 49.8% | -5.0% [-7.9%, -2.1%] | -2.8% |
| oct_dec | fund_ridge | 1 | 2628 | 50.0% | -4.4% [-7.6%, -1.3%] | -2.3% |
| oct_dec | fund_ridge | 2 | 1979 | 49.9% | -4.6% [-8.3%, -1.0%] | -2.5% |
| oct_dec | fund_ridge | 3 | 1427 | 49.8% | -4.9% [-9.7%, +0.1%] | -2.8% |
| oct_dec | fund_lgb | 0 | 3303 | 49.8% | -4.8% [-7.9%, -1.8%] | -2.7% |
| oct_dec | fund_lgb | 1 | 2680 | 50.1% | -4.4% [-8.0%, -0.9%] | -2.2% |
| oct_dec | fund_lgb | 2 | 2133 | 50.2% | -4.2% [-8.1%, -0.3%] | -2.0% |
| oct_dec | fund_lgb | 3 | 1659 | 50.2% | -4.2% [-8.7%, +0.1%] | -2.1% |
| oct_dec | fund_avg | 0 | 3303 | 50.2% | -4.2% [-7.2%, -1.1%] | -2.0% |
| oct_dec | fund_avg | 1 | 2647 | 49.9% | -4.8% [-8.0%, -1.6%] | -2.6% |
| oct_dec | fund_avg | 2 | 2041 | 49.7% | -5.0% [-9.1%, -1.1%] | -2.9% |
| oct_dec | fund_avg | 3 | 1485 | 49.5% | -5.5% [-9.9%, -1.0%] | -3.3% |
| oct_dec | resid_ridge | 0 | 3303 | 49.5% | -5.4% [-8.4%, -2.3%] | -3.2% |
| oct_dec | resid_lgb | 0 | 3303 | 50.6% | -3.4% [-6.4%, -0.3%] | -1.2% |
| oct_dec | resid_lgb | 1 | 494 | 49.9% | -4.7% [-12.5%, +3.3%] | -2.6% |
| oct_dec | resid_lgb | 2 | 65 | 53.8% | +2.8% [-17.2%, +22.2%] | +5.1% |
| oct_dec | resid_avg | 0 | 3303 | 50.3% | -4.0% [-7.1%, -0.8%] | -1.8% |
| oct_dec | resid_avg | 1 | 110 | 51.8% | -1.1% [-13.6%, +10.7%] | +1.2% |
| conference_games | fund_ridge | 0 | 3258 | 50.0% | -4.4% | -2.3% |
| conference_games | fund_ridge | 1 | 2608 | 50.3% | -4.0% | -1.8% |
| conference_games | fund_ridge | 2 | 1979 | 50.1% | -4.4% | -2.2% |
| conference_games | fund_ridge | 3 | 1435 | 50.2% | -4.1% | -2.0% |
| conference_games | fund_lgb | 0 | 3258 | 50.0% | -4.5% | -2.3% |
| conference_games | fund_lgb | 1 | 2659 | 50.3% | -3.9% | -1.7% |
| conference_games | fund_lgb | 2 | 2121 | 50.7% | -3.2% | -1.1% |
| conference_games | fund_lgb | 3 | 1641 | 50.4% | -3.7% | -1.6% |
| conference_games | fund_avg | 0 | 3258 | 50.3% | -3.9% | -1.7% |
| conference_games | fund_avg | 1 | 2621 | 50.2% | -4.1% | -1.9% |
| conference_games | fund_avg | 2 | 2036 | 50.4% | -3.8% | -1.6% |
| conference_games | fund_avg | 3 | 1492 | 49.5% | -5.5% | -3.3% |
| conference_games | resid_ridge | 0 | 3258 | 49.4% | -5.7% | -3.6% |
| conference_games | resid_lgb | 0 | 3258 | 50.4% | -3.7% | -1.5% |
| conference_games | resid_lgb | 1 | 482 | 50.2% | -4.1% | -2.0% |
| conference_games | resid_lgb | 2 | 70 | 57.1% | +9.1% | +11.6% |
| conference_games | resid_avg | 0 | 3258 | 49.9% | -4.6% | -2.5% |
| conference_games | resid_avg | 1 | 118 | 53.0% | +1.2% | +3.4% |

### Total bets (OOS)
| Slice | Model | Thr | Bets | Win rate | ROI -110 [95% CI] | ROI -105 |
|---|---|---|---|---|---|---|
| overall | fund_ridge | 0 | 4742 | 52.3% | -0.1% [-2.9%, +2.6%] | +2.1% |
| overall | fund_ridge | 1 | 3660 | 52.5% | +0.3% [-3.2%, +3.8%] | +2.5% |
| overall | fund_ridge | 2 | 2657 | 52.4% | +0.0% [-4.0%, +3.9%] | +2.3% |
| overall | fund_ridge | 3 | 1825 | 52.4% | -0.0% [-4.5%, +4.4%] | +2.2% |
| overall | fund_lgb | 0 | 4742 | 51.5% | -1.6% [-4.4%, +1.3%] | +0.6% |
| overall | fund_lgb | 1 | 3872 | 52.4% | +0.0% [-3.0%, +3.1%] | +2.3% |
| overall | fund_lgb | 2 | 3054 | 52.4% | -0.1% [-3.5%, +3.3%] | +2.2% |
| overall | fund_lgb | 3 | 2275 | 52.1% | -0.6% [-5.1%, +3.8%] | +1.7% |
| overall | fund_avg | 0 | 4742 | 51.9% | -0.9% [-3.7%, +1.8%] | +1.3% |
| overall | fund_avg | 1 | 3732 | 52.7% | +0.6% [-2.7%, +4.0%] | +2.9% |
| overall | fund_avg | 2 | 2847 | 52.7% | +0.5% [-3.3%, +4.2%] | +2.8% |
| overall | fund_avg | 3 | 1983 | 51.4% | -1.8% [-5.9%, +2.3%] | +0.4% |
| overall | resid_ridge | 0 | 4742 | 50.5% | -3.6% [-6.4%, -0.9%] | -1.4% |
| overall | resid_ridge | 1 | 937 | 50.3% | -4.0% [-11.2%, +2.9%] | -1.9% |
| overall | resid_ridge | 2 | 283 | 50.5% | -3.5% [-16.9%, +9.9%] | -1.3% |
| overall | resid_ridge | 3 | 59 | 52.5% | +0.3% [-23.6%, +23.2%] | +2.6% |
| overall | resid_lgb | 0 | 4742 | 50.5% | -3.6% [-6.4%, -0.9%] | -1.4% |
| overall | resid_lgb | 1 | 1483 | 52.8% | +0.9% [-5.3%, +6.9%] | +3.2% |
| overall | resid_lgb | 2 | 609 | 54.0% | +3.1% [-5.6%, +13.1%] | +5.5% |
| overall | resid_lgb | 3 | 310 | 58.7% | +12.1% [+0.2%, +24.4%] | +14.6% |
| overall | resid_avg | 0 | 4742 | 50.6% | -3.3% [-6.3%, -0.4%] | -1.1% |
| overall | resid_avg | 1 | 1202 | 52.8% | +0.9% [-5.6%, +7.7%] | +3.1% |
| overall | resid_avg | 2 | 390 | 55.4% | +5.7% [-5.4%, +17.2%] | +8.1% |
| overall | resid_avg | 3 | 85 | 62.4% | +19.0% [+1.7%, +39.3%] | +21.7% |
| overall | mkt_fund_ridge | 0 | 4742 | 51.1% | -2.4% [-5.0%, +0.3%] | -0.2% |
| overall | mkt_fund_ridge | 1 | 2755 | 52.5% | +0.2% [-3.8%, +4.3%] | +2.5% |
| overall | mkt_fund_ridge | 2 | 1287 | 52.7% | +0.6% [-5.8%, +7.0%] | +2.9% |
| overall | mkt_fund_ridge | 3 | 431 | 54.2% | +3.5% [-6.3%, +13.2%] | +5.8% |
| overall | mkt_fund_lgb | 0 | 4742 | 50.6% | -3.3% [-6.4%, -0.3%] | -1.1% |
| overall | mkt_fund_lgb | 1 | 3173 | 51.6% | -1.5% [-5.2%, +2.4%] | +0.8% |
| overall | mkt_fund_lgb | 2 | 1917 | 52.7% | +0.7% [-4.0%, +5.1%] | +2.9% |
| overall | mkt_fund_lgb | 3 | 1054 | 54.4% | +3.9% [-2.3%, +9.7%] | +6.2% |
| overall | mkt_fund_avg | 0 | 4742 | 50.7% | -3.2% [-6.2%, -0.0%] | -1.0% |
| overall | mkt_fund_avg | 1 | 2841 | 52.3% | -0.2% [-4.6%, +4.2%] | +2.1% |
| overall | mkt_fund_avg | 2 | 1464 | 53.3% | +1.8% [-4.0%, +7.2%] | +4.1% |
| overall | mkt_fund_avg | 3 | 605 | 54.5% | +4.0% [-3.6%, +12.4%] | +6.3% |
| overall | mkt_resid_ridge | 0 | 4742 | 50.4% | -3.7% [-6.3%, -1.1%] | -1.5% |
| overall | mkt_resid_ridge | 1 | 1023 | 51.1% | -2.4% [-8.9%, +4.4%] | -0.2% |
| overall | mkt_resid_ridge | 2 | 296 | 50.7% | -3.3% [-18.6%, +11.1%] | -1.1% |
| overall | mkt_resid_ridge | 3 | 58 | 55.2% | +5.3% [-16.7%, +28.9%] | +7.7% |
| overall | mkt_resid_lgb | 0 | 4742 | 50.6% | -3.3% [-6.5%, -0.1%] | -1.1% |
| overall | mkt_resid_lgb | 1 | 1441 | 53.1% | +1.4% [-4.1%, +7.0%] | +3.6% |
| overall | mkt_resid_lgb | 2 | 637 | 54.8% | +4.6% [-4.4%, +13.8%] | +7.0% |
| overall | mkt_resid_lgb | 3 | 265 | 55.5% | +5.9% [-6.3%, +19.6%] | +8.3% |
| overall | mkt_resid_avg | 0 | 4742 | 51.1% | -2.4% [-5.1%, +0.3%] | -0.2% |
| overall | mkt_resid_avg | 1 | 1257 | 53.0% | +1.1% [-5.6%, +7.6%] | +3.4% |
| overall | mkt_resid_avg | 2 | 433 | 54.3% | +3.6% [-6.9%, +14.5%] | +6.0% |
| overall | mkt_resid_avg | 3 | 82 | 62.2% | +18.7% [-5.5%, +43.2%] | +21.4% |
| p4 | fund_ridge | 0 | 2093 | 52.6% | +0.4% [-3.3%, +4.3%] | +2.7% |
| p4 | fund_ridge | 1 | 1596 | 53.4% | +1.9% [-2.8%, +6.8%] | +4.2% |
| p4 | fund_ridge | 2 | 1106 | 53.6% | +2.3% [-3.2%, +8.0%] | +4.6% |
| p4 | fund_ridge | 3 | 748 | 53.6% | +2.4% [-5.3%, +9.3%] | +4.7% |
| p4 | fund_lgb | 0 | 2093 | 51.5% | -1.7% [-5.4%, +2.6%] | +0.5% |
| p4 | fund_lgb | 1 | 1671 | 52.1% | -0.6% [-5.0%, +4.1%] | +1.7% |
| p4 | fund_lgb | 2 | 1306 | 52.0% | -0.6% [-5.8%, +4.3%] | +1.6% |
| p4 | fund_lgb | 3 | 963 | 51.6% | -1.4% [-7.8%, +5.1%] | +0.8% |
| p4 | fund_avg | 0 | 2093 | 51.6% | -1.4% [-5.8%, +2.5%] | +0.8% |
| p4 | fund_avg | 1 | 1613 | 52.6% | +0.4% [-4.4%, +4.8%] | +2.7% |
| p4 | fund_avg | 2 | 1203 | 53.1% | +1.3% [-4.2%, +6.8%] | +3.6% |
| p4 | fund_avg | 3 | 815 | 51.2% | -2.3% [-9.4%, +4.9%] | -0.1% |
| p4 | resid_ridge | 0 | 2093 | 50.9% | -2.8% [-6.8%, +1.4%] | -0.6% |
| p4 | resid_ridge | 1 | 336 | 50.9% | -2.8% [-16.0%, +11.1%] | -0.6% |
| p4 | resid_ridge | 2 | 64 | 54.7% | +4.4% [-13.8%, +27.3%] | +6.8% |
| p4 | resid_lgb | 0 | 2093 | 50.2% | -4.2% [-8.2%, -0.1%] | -2.0% |
| p4 | resid_lgb | 1 | 505 | 49.6% | -5.3% [-14.4%, +3.4%] | -3.1% |
| p4 | resid_lgb | 2 | 149 | 55.0% | +5.1% [-10.3%, +20.0%] | +7.4% |
| p4 | resid_lgb | 3 | 62 | 66.1% | +26.2% [+0.9%, +49.4%] | +29.1% |
| p4 | resid_avg | 0 | 2093 | 50.4% | -3.7% [-7.8%, +0.4%] | -1.5% |
| p4 | resid_avg | 1 | 402 | 53.0% | +1.2% [-9.8%, +12.6%] | +3.4% |
| p4 | resid_avg | 2 | 57 | 64.9% | +23.9% [-2.7%, +47.5%] | +26.7% |
| p4 | mkt_fund_ridge | 0 | 2093 | 52.3% | -0.1% [-3.9%, +3.8%] | +2.1% |
| p4 | mkt_fund_ridge | 1 | 1146 | 54.7% | +4.3% [-1.1%, +9.6%] | +6.7% |
| p4 | mkt_fund_ridge | 2 | 478 | 56.1% | +7.1% [-1.9%, +15.8%] | +9.5% |
| p4 | mkt_fund_ridge | 3 | 148 | 58.6% | +11.7% [-3.8%, +27.8%] | +14.2% |
| p4 | mkt_fund_lgb | 0 | 2093 | 50.2% | -4.2% [-8.8%, +0.5%] | -2.0% |
| p4 | mkt_fund_lgb | 1 | 1338 | 51.0% | -2.7% [-7.9%, +2.5%] | -0.5% |
| p4 | mkt_fund_lgb | 2 | 749 | 54.4% | +3.8% [-4.4%, +10.8%] | +6.1% |
| p4 | mkt_fund_lgb | 3 | 372 | 56.0% | +6.8% [-3.3%, +16.3%] | +9.2% |
| p4 | mkt_fund_avg | 0 | 2093 | 50.8% | -3.0% [-7.3%, +1.5%] | -0.8% |
| p4 | mkt_fund_avg | 1 | 1172 | 53.2% | +1.5% [-4.7%, +7.5%] | +3.8% |
| p4 | mkt_fund_avg | 2 | 525 | 56.8% | +8.4% [-0.4%, +16.7%] | +10.8% |
| p4 | mkt_fund_avg | 3 | 197 | 55.9% | +6.6% [-6.7%, +20.7%] | +9.0% |
| p4 | mkt_resid_ridge | 0 | 2093 | 51.0% | -2.6% [-6.4%, +1.4%] | -0.4% |
| p4 | mkt_resid_ridge | 1 | 383 | 52.0% | -0.8% [-11.6%, +11.0%] | +1.4% |
| p4 | mkt_resid_ridge | 2 | 75 | 56.0% | +6.9% [-14.1%, +34.2%] | +9.3% |
| p4 | mkt_resid_lgb | 0 | 2093 | 49.9% | -4.7% [-8.9%, -0.6%] | -2.6% |
| p4 | mkt_resid_lgb | 1 | 512 | 53.5% | +2.2% [-6.3%, +10.0%] | +4.5% |
| p4 | mkt_resid_lgb | 2 | 174 | 55.7% | +6.4% [-10.7%, +22.9%] | +8.8% |
| p4 | mkt_resid_lgb | 3 | 48 | 62.5% | +19.3% [-10.6%, +44.1%] | +22.0% |
| p4 | mkt_resid_avg | 0 | 2093 | 51.0% | -2.6% [-6.6%, +1.4%] | -0.4% |
| p4 | mkt_resid_avg | 1 | 446 | 54.0% | +3.2% [-6.7%, +13.0%] | +5.5% |
| p4 | mkt_resid_avg | 2 | 77 | 64.9% | +24.0% [+4.1%, +43.9%] | +26.8% |
| g5 | fund_ridge | 0 | 2021 | 51.4% | -1.8% [-5.6%, +2.1%] | +0.4% |
| g5 | fund_ridge | 1 | 1553 | 51.5% | -1.8% [-6.4%, +2.9%] | +0.5% |
| g5 | fund_ridge | 2 | 1156 | 51.6% | -1.5% [-7.4%, +4.3%] | +0.8% |
| g5 | fund_ridge | 3 | 788 | 52.0% | -0.8% [-7.5%, +5.7%] | +1.5% |
| g5 | fund_lgb | 0 | 2021 | 51.9% | -1.0% [-5.3%, +3.3%] | +1.3% |
| g5 | fund_lgb | 1 | 1679 | 52.7% | +0.6% [-4.1%, +5.4%] | +2.9% |
| g5 | fund_lgb | 2 | 1328 | 52.8% | +0.7% [-4.4%, +6.0%] | +3.0% |
| g5 | fund_lgb | 3 | 990 | 52.1% | -0.6% [-6.9%, +5.9%] | +1.7% |
| g5 | fund_avg | 0 | 2021 | 51.8% | -1.1% [-5.7%, +3.2%] | +1.2% |
| g5 | fund_avg | 1 | 1608 | 52.6% | +0.3% [-4.3%, +5.0%] | +2.6% |
| g5 | fund_avg | 2 | 1235 | 52.9% | +1.0% [-4.7%, +6.7%] | +3.2% |
| g5 | fund_avg | 3 | 876 | 51.8% | -1.0% [-7.5%, +5.0%] | +1.2% |
| g5 | resid_ridge | 0 | 2021 | 49.7% | -5.1% [-10.0%, -0.3%] | -3.0% |
| g5 | resid_ridge | 1 | 543 | 49.0% | -6.5% [-14.4%, +2.1%] | -4.4% |
| g5 | resid_ridge | 2 | 210 | 49.0% | -6.4% [-21.7%, +9.1%] | -4.2% |
| g5 | resid_ridge | 3 | 46 | 47.8% | -8.7% [-36.4%, +17.8%] | -6.6% |
| g5 | resid_lgb | 0 | 2021 | 51.2% | -2.3% [-6.5%, +1.6%] | -0.1% |
| g5 | resid_lgb | 1 | 791 | 54.4% | +3.8% [-4.1%, +11.2%] | +6.1% |
| g5 | resid_lgb | 2 | 386 | 52.6% | +0.4% [-11.7%, +13.0%] | +2.7% |
| g5 | resid_lgb | 3 | 212 | 56.6% | +8.1% [-5.5%, +23.5%] | +10.5% |
| g5 | resid_avg | 0 | 2021 | 51.3% | -2.1% [-7.1%, +2.5%] | +0.1% |
| g5 | resid_avg | 1 | 683 | 51.7% | -1.3% [-10.2%, +7.4%] | +0.9% |
| g5 | resid_avg | 2 | 306 | 53.6% | +2.3% [-10.3%, +15.8%] | +4.6% |
| g5 | resid_avg | 3 | 69 | 59.4% | +13.4% [-6.9%, +36.4%] | +16.0% |
| g5 | mkt_fund_ridge | 0 | 2021 | 50.0% | -4.5% [-8.6%, -0.3%] | -2.3% |
| g5 | mkt_fund_ridge | 1 | 1248 | 50.9% | -2.8% [-8.5%, +3.0%] | -0.6% |
| g5 | mkt_fund_ridge | 2 | 636 | 50.6% | -3.3% [-12.1%, +4.8%] | -1.1% |
| g5 | mkt_fund_ridge | 3 | 212 | 52.8% | +0.9% [-12.8%, +13.6%] | +3.1% |
| g5 | mkt_fund_lgb | 0 | 2021 | 50.5% | -3.5% [-8.4%, +1.3%] | -1.4% |
| g5 | mkt_fund_lgb | 1 | 1427 | 51.4% | -1.9% [-7.5%, +3.8%] | +0.4% |
| g5 | mkt_fund_lgb | 2 | 924 | 51.0% | -2.6% [-8.5%, +3.7%] | -0.4% |
| g5 | mkt_fund_lgb | 3 | 548 | 52.5% | +0.2% [-7.8%, +8.5%] | +2.4% |
| g5 | mkt_fund_avg | 0 | 2021 | 50.4% | -3.8% [-8.4%, +0.6%] | -1.6% |
| g5 | mkt_fund_avg | 1 | 1318 | 51.3% | -2.1% [-8.0%, +3.6%] | +0.1% |
| g5 | mkt_fund_avg | 2 | 759 | 51.2% | -2.3% [-9.8%, +5.1%] | -0.1% |
| g5 | mkt_fund_avg | 3 | 336 | 53.1% | +1.4% [-9.1%, +12.5%] | +3.7% |
| g5 | mkt_resid_ridge | 0 | 2021 | 49.6% | -5.2% [-9.9%, -0.8%] | -3.1% |
| g5 | mkt_resid_ridge | 1 | 580 | 49.7% | -5.2% [-13.0%, +3.3%] | -3.1% |
| g5 | mkt_resid_ridge | 2 | 213 | 47.9% | -8.6% [-25.4%, +6.0%] | -6.5% |
| g5 | mkt_resid_ridge | 3 | 44 | 52.3% | -0.2% [-24.5%, +27.3%] | +2.1% |
| g5 | mkt_resid_lgb | 0 | 2021 | 50.4% | -3.7% [-8.1%, +0.7%] | -1.6% |
| g5 | mkt_resid_lgb | 1 | 764 | 52.0% | -0.8% [-9.1%, +7.6%] | +1.5% |
| g5 | mkt_resid_lgb | 2 | 396 | 54.3% | +3.7% [-7.4%, +14.2%] | +6.0% |
| g5 | mkt_resid_lgb | 3 | 190 | 53.2% | +1.5% [-12.7%, +17.6%] | +3.8% |
| g5 | mkt_resid_avg | 0 | 2021 | 50.3% | -4.0% [-8.2%, +0.1%] | -1.8% |
| g5 | mkt_resid_avg | 1 | 688 | 51.2% | -2.3% [-11.3%, +6.2%] | -0.1% |
| g5 | mkt_resid_avg | 2 | 332 | 51.5% | -1.7% [-13.3%, +9.9%] | +0.6% |
| g5 | mkt_resid_avg | 3 | 74 | 59.5% | +13.5% [-12.1%, +37.6%] | +16.1% |
| mixed | fund_ridge | 0 | 628 | 54.2% | +3.5% [-3.4%, +11.1%] | +5.9% |
| mixed | fund_ridge | 1 | 511 | 53.1% | +1.4% [-6.7%, +9.2%] | +3.7% |
| mixed | fund_ridge | 2 | 395 | 51.3% | -2.1% [-10.6%, +5.9%] | +0.1% |
| mixed | fund_ridge | 3 | 289 | 50.2% | -4.2% [-13.8%, +6.2%] | -2.0% |
| mixed | fund_lgb | 0 | 628 | 50.7% | -3.2% [-9.7%, +3.6%] | -1.0% |
| mixed | fund_lgb | 1 | 522 | 52.4% | +0.0% [-7.5%, +7.1%] | +2.3% |
| mixed | fund_lgb | 2 | 420 | 52.0% | -0.7% [-8.2%, +6.7%] | +1.6% |
| mixed | fund_lgb | 3 | 322 | 53.4% | +2.0% [-6.0%, +9.6%] | +4.3% |
| mixed | fund_avg | 0 | 628 | 53.1% | +1.4% [-5.3%, +8.0%] | +3.7% |
| mixed | fund_avg | 1 | 511 | 53.5% | +2.2% [-5.1%, +9.4%] | +4.5% |
| mixed | fund_avg | 2 | 409 | 50.7% | -3.1% [-11.2%, +4.9%] | -0.9% |
| mixed | fund_avg | 3 | 292 | 51.0% | -2.6% [-13.4%, +8.0%] | -0.4% |
| mixed | resid_ridge | 0 | 628 | 51.8% | -1.0% [-8.6%, +7.1%] | +1.2% |
| mixed | resid_ridge | 1 | 58 | 58.6% | +11.9% [-16.0%, +34.1%] | +14.4% |
| mixed | resid_lgb | 0 | 628 | 49.3% | -5.9% [-13.8%, +2.3%] | -3.8% |
| mixed | resid_lgb | 1 | 187 | 55.1% | +5.2% [-9.3%, +19.7%] | +7.5% |
| mixed | resid_lgb | 2 | 74 | 59.5% | +13.5% [-11.1%, +35.9%] | +16.1% |
| mixed | resid_lgb | 3 | 36 | 58.3% | +11.4% [-16.0%, +45.5%] | +13.9% |
| mixed | resid_avg | 0 | 628 | 49.3% | -5.9% [-13.8%, +2.2%] | -3.8% |
| mixed | resid_avg | 1 | 117 | 59.0% | +12.6% [-6.7%, +31.8%] | +15.1% |
| mixed | mkt_fund_ridge | 0 | 628 | 50.6% | -3.5% [-11.1%, +5.0%] | -1.3% |
| mixed | mkt_fund_ridge | 1 | 361 | 51.1% | -2.4% [-12.5%, +8.6%] | -0.2% |
| mixed | mkt_fund_ridge | 2 | 173 | 50.9% | -2.9% [-16.3%, +14.1%] | -0.7% |
| mixed | mkt_fund_ridge | 3 | 71 | 49.3% | -5.9% [-26.0%, +10.4%] | -3.8% |
| mixed | mkt_fund_lgb | 0 | 628 | 52.5% | +0.2% [-7.8%, +8.5%] | +2.4% |
| mixed | mkt_fund_lgb | 1 | 408 | 54.4% | +3.9% [-5.1%, +13.2%] | +6.2% |
| mixed | mkt_fund_lgb | 2 | 244 | 54.1% | +3.3% [-7.4%, +14.4%] | +5.6% |
| mixed | mkt_fund_lgb | 3 | 134 | 58.2% | +11.1% [-3.7%, +24.7%] | +13.6% |
| mixed | mkt_fund_avg | 0 | 628 | 51.4% | -2.0% [-10.7%, +6.7%] | +0.3% |
| mixed | mkt_fund_avg | 1 | 351 | 53.1% | +1.5% [-8.8%, +11.2%] | +3.7% |
| mixed | mkt_fund_avg | 2 | 180 | 52.2% | -0.3% [-13.9%, +13.8%] | +2.0% |
| mixed | mkt_fund_avg | 3 | 72 | 56.9% | +8.7% [-10.3%, +26.4%] | +11.2% |
| mixed | mkt_resid_ridge | 0 | 628 | 51.2% | -2.3% [-9.7%, +5.3%] | -0.0% |
| mixed | mkt_resid_ridge | 1 | 60 | 60.0% | +14.5% [-6.4%, +33.6%] | +17.1% |
| mixed | mkt_resid_lgb | 0 | 628 | 53.7% | +2.6% [-4.8%, +10.0%] | +4.9% |
| mixed | mkt_resid_lgb | 1 | 165 | 57.0% | +8.8% [-3.6%, +22.6%] | +11.2% |
| mixed | mkt_resid_lgb | 2 | 67 | 55.2% | +5.4% [-12.1%, +23.5%] | +7.8% |
| mixed | mkt_resid_avg | 0 | 628 | 54.2% | +3.5% [-2.9%, +10.7%] | +5.9% |
| mixed | mkt_resid_avg | 1 | 123 | 59.3% | +13.3% [-1.1%, +28.9%] | +15.9% |
| aug_sep | fund_ridge | 0 | 1399 | 54.8% | +4.7% [-0.2%, +9.5%] | +7.0% |
| aug_sep | fund_ridge | 1 | 1138 | 54.4% | +3.9% [-2.3%, +9.6%] | +6.2% |
| aug_sep | fund_ridge | 2 | 896 | 54.0% | +3.0% [-2.8%, +9.3%] | +5.4% |
| aug_sep | fund_ridge | 3 | 652 | 53.5% | +2.2% [-4.1%, +9.1%] | +4.5% |
| aug_sep | fund_lgb | 0 | 1399 | 51.9% | -0.9% [-6.1%, +4.0%] | +1.3% |
| aug_sep | fund_lgb | 1 | 1175 | 53.2% | +1.6% [-4.2%, +7.1%] | +3.9% |
| aug_sep | fund_lgb | 2 | 954 | 54.1% | +3.2% [-2.9%, +8.8%] | +5.5% |
| aug_sep | fund_lgb | 3 | 742 | 55.5% | +6.0% [-0.7%, +12.0%] | +8.4% |
| aug_sep | fund_avg | 0 | 1399 | 52.9% | +1.0% [-4.3%, +6.0%] | +3.3% |
| aug_sep | fund_avg | 1 | 1156 | 54.3% | +3.7% [-2.3%, +9.6%] | +6.1% |
| aug_sep | fund_avg | 2 | 930 | 53.8% | +2.7% [-3.3%, +8.3%] | +5.0% |
| aug_sep | fund_avg | 3 | 676 | 54.2% | +3.4% [-3.2%, +9.8%] | +5.7% |
| aug_sep | resid_ridge | 0 | 1399 | 50.0% | -4.5% [-8.6%, -0.2%] | -2.3% |
| aug_sep | resid_ridge | 1 | 188 | 53.7% | +2.6% [-10.3%, +22.1%] | +4.9% |
| aug_sep | resid_ridge | 2 | 47 | 46.8% | -10.6% [-44.7%, +31.7%] | -8.6% |
| aug_sep | resid_lgb | 0 | 1399 | 49.4% | -5.7% [-11.1%, -0.6%] | -3.6% |
| aug_sep | resid_lgb | 1 | 436 | 50.8% | -3.0% [-11.8%, +5.8%] | -0.8% |
| aug_sep | resid_lgb | 2 | 165 | 50.3% | -4.0% [-18.0%, +11.2%] | -1.8% |
| aug_sep | resid_lgb | 3 | 79 | 49.4% | -5.8% [-24.4%, +15.7%] | -3.6% |
| aug_sep | resid_avg | 0 | 1399 | 49.2% | -6.0% [-10.8%, -1.6%] | -3.8% |
| aug_sep | resid_avg | 1 | 300 | 53.0% | +1.2% [-10.5%, +15.7%] | +3.5% |
| aug_sep | resid_avg | 2 | 71 | 47.9% | -8.6% [-25.4%, +14.5%] | -6.5% |
| aug_sep | mkt_fund_ridge | 0 | 1399 | 51.8% | -1.0% [-6.4%, +4.5%] | +1.2% |
| aug_sep | mkt_fund_ridge | 1 | 822 | 53.9% | +2.9% [-4.4%, +10.3%] | +5.2% |
| aug_sep | mkt_fund_ridge | 2 | 393 | 52.9% | +1.1% [-9.7%, +12.5%] | +3.3% |
| aug_sep | mkt_fund_ridge | 3 | 165 | 47.2% | -9.7% [-21.6%, +1.0%] | -7.7% |
| aug_sep | mkt_fund_lgb | 0 | 1399 | 50.9% | -2.8% [-7.7%, +1.8%] | -0.6% |
| aug_sep | mkt_fund_lgb | 1 | 941 | 51.2% | -2.2% [-8.1%, +3.5%] | +0.0% |
| aug_sep | mkt_fund_lgb | 2 | 575 | 52.4% | +0.1% [-7.1%, +7.5%] | +2.4% |
| aug_sep | mkt_fund_lgb | 3 | 317 | 52.7% | +0.6% [-12.3%, +12.3%] | +2.9% |
| aug_sep | mkt_fund_avg | 0 | 1399 | 50.3% | -3.9% [-10.1%, +2.4%] | -1.7% |
| aug_sep | mkt_fund_avg | 1 | 824 | 52.7% | +0.7% [-6.9%, +7.4%] | +3.0% |
| aug_sep | mkt_fund_avg | 2 | 437 | 51.7% | -1.2% [-10.8%, +8.0%] | +1.0% |
| aug_sep | mkt_fund_avg | 3 | 177 | 53.1% | +1.4% [-12.3%, +16.0%] | +3.7% |
| aug_sep | mkt_resid_ridge | 0 | 1399 | 50.5% | -3.6% [-8.4%, +1.2%] | -1.5% |
| aug_sep | mkt_resid_ridge | 1 | 206 | 52.9% | +1.0% [-11.4%, +16.1%] | +3.3% |
| aug_sep | mkt_resid_ridge | 2 | 48 | 50.0% | -4.5% [-40.8%, +48.5%] | -2.4% |
| aug_sep | mkt_resid_lgb | 0 | 1399 | 49.0% | -6.4% [-11.7%, -1.5%] | -4.3% |
| aug_sep | mkt_resid_lgb | 1 | 402 | 52.0% | -0.7% [-11.2%, +9.2%] | +1.5% |
| aug_sep | mkt_resid_lgb | 2 | 175 | 51.4% | -1.8% [-12.6%, +9.8%] | +0.4% |
| aug_sep | mkt_resid_lgb | 3 | 75 | 46.7% | -10.9% [-30.2%, +9.1%] | -8.9% |
| aug_sep | mkt_resid_avg | 0 | 1399 | 50.9% | -2.8% [-7.3%, +1.7%] | -0.6% |
| aug_sep | mkt_resid_avg | 1 | 306 | 53.6% | +2.3% [-7.4%, +12.5%] | +4.6% |
| aug_sep | mkt_resid_avg | 2 | 88 | 46.6% | -11.1% [-30.2%, +15.4%] | -9.0% |
| oct_dec | fund_ridge | 0 | 3305 | 51.2% | -2.2% [-5.5%, +0.9%] | +0.0% |
| oct_dec | fund_ridge | 1 | 2490 | 51.7% | -1.4% [-5.3%, +2.6%] | +0.8% |
| oct_dec | fund_ridge | 2 | 1740 | 51.7% | -1.3% [-6.5%, +3.8%] | +0.9% |
| oct_dec | fund_ridge | 3 | 1159 | 51.9% | -0.9% [-6.8%, +5.2%] | +1.3% |
| oct_dec | fund_lgb | 0 | 3305 | 51.5% | -1.7% [-5.3%, +1.5%] | +0.5% |
| oct_dec | fund_lgb | 1 | 2664 | 52.1% | -0.6% [-4.3%, +3.1%] | +1.7% |
| oct_dec | fund_lgb | 2 | 2073 | 51.6% | -1.4% [-5.4%, +2.7%] | +0.8% |
| oct_dec | fund_lgb | 3 | 1513 | 50.5% | -3.6% [-9.3%, +1.8%] | -1.5% |
| oct_dec | fund_avg | 0 | 3305 | 51.5% | -1.7% [-4.9%, +1.4%] | +0.5% |
| oct_dec | fund_avg | 1 | 2546 | 52.0% | -0.7% [-4.5%, +3.3%] | +1.6% |
| oct_dec | fund_avg | 2 | 1893 | 52.2% | -0.4% [-5.1%, +4.4%] | +1.9% |
| oct_dec | fund_avg | 3 | 1291 | 50.1% | -4.3% [-9.5%, +1.1%] | -2.1% |
| oct_dec | resid_ridge | 0 | 3305 | 50.7% | -3.1% [-6.8%, +0.3%] | -0.9% |
| oct_dec | resid_ridge | 1 | 749 | 49.4% | -5.7% [-13.6%, +1.9%] | -3.6% |
| oct_dec | resid_ridge | 2 | 236 | 51.3% | -2.1% [-16.5%, +12.0%] | +0.1% |
| oct_dec | resid_ridge | 3 | 50 | 50.0% | -4.5% [-32.6%, +17.0%] | -2.4% |
| oct_dec | resid_lgb | 0 | 3305 | 50.9% | -2.8% [-6.1%, +0.4%] | -0.6% |
| oct_dec | resid_lgb | 1 | 1038 | 53.6% | +2.3% [-5.2%, +9.3%] | +4.6% |
| oct_dec | resid_lgb | 2 | 442 | 55.2% | +5.4% [-5.9%, +16.6%] | +7.8% |
| oct_dec | resid_lgb | 3 | 231 | 61.9% | +18.2% [+3.7%, +32.8%] | +20.9% |
| oct_dec | resid_avg | 0 | 3305 | 51.3% | -2.1% [-5.6%, +1.2%] | +0.1% |
| oct_dec | resid_avg | 1 | 898 | 52.6% | +0.3% [-8.3%, +8.1%] | +2.6% |
| oct_dec | resid_avg | 2 | 319 | 57.1% | +8.9% [-3.8%, +22.3%] | +11.4% |
| oct_dec | resid_avg | 3 | 71 | 63.4% | +21.0% [+1.3%, +42.1%] | +23.7% |
| oct_dec | mkt_fund_ridge | 0 | 3305 | 50.9% | -2.8% [-6.0%, +0.2%] | -0.6% |
| oct_dec | mkt_fund_ridge | 1 | 1910 | 52.0% | -0.8% [-5.7%, +4.3%] | +1.5% |
| oct_dec | mkt_fund_ridge | 2 | 890 | 52.8% | +0.8% [-6.8%, +8.7%] | +3.1% |
| oct_dec | mkt_fund_ridge | 3 | 266 | 58.5% | +11.6% [-2.6%, +24.4%] | +14.1% |
| oct_dec | mkt_fund_lgb | 0 | 3305 | 50.5% | -3.5% [-7.5%, +0.5%] | -1.3% |
| oct_dec | mkt_fund_lgb | 1 | 2211 | 51.9% | -1.0% [-5.8%, +3.8%] | +1.3% |
| oct_dec | mkt_fund_lgb | 2 | 1332 | 52.8% | +0.8% [-5.1%, +6.3%] | +3.1% |
| oct_dec | mkt_fund_lgb | 3 | 734 | 55.1% | +5.2% [-2.2%, +12.4%] | +7.6% |
| oct_dec | mkt_fund_avg | 0 | 3305 | 50.9% | -2.8% [-6.3%, +0.9%] | -0.6% |
| oct_dec | mkt_fund_avg | 1 | 2003 | 52.1% | -0.5% [-5.9%, +5.0%] | +1.8% |
| oct_dec | mkt_fund_avg | 2 | 1022 | 54.0% | +3.0% [-4.1%, +10.4%] | +5.4% |
| oct_dec | mkt_fund_avg | 3 | 428 | 55.0% | +5.1% [-5.0%, +14.7%] | +7.4% |
| oct_dec | mkt_resid_ridge | 0 | 3305 | 50.5% | -3.6% [-7.0%, -0.4%] | -1.5% |
| oct_dec | mkt_resid_ridge | 1 | 816 | 50.6% | -3.4% [-10.9%, +4.1%] | -1.2% |
| oct_dec | mkt_resid_ridge | 2 | 248 | 50.8% | -3.0% [-19.6%, +12.2%] | -0.8% |
| oct_dec | mkt_resid_ridge | 3 | 50 | 54.0% | +3.1% [-22.1%, +27.3%] | +5.4% |
| oct_dec | mkt_resid_lgb | 0 | 3305 | 51.1% | -2.4% [-6.4%, +1.6%] | -0.2% |
| oct_dec | mkt_resid_lgb | 1 | 1035 | 53.4% | +2.0% [-5.2%, +8.7%] | +4.3% |
| oct_dec | mkt_resid_lgb | 2 | 461 | 56.0% | +6.8% [-4.5%, +18.0%] | +9.3% |
| oct_dec | mkt_resid_lgb | 3 | 190 | 58.9% | +12.5% [-3.3%, +30.0%] | +15.1% |
| oct_dec | mkt_resid_avg | 0 | 3305 | 51.2% | -2.2% [-5.6%, +1.1%] | -0.0% |
| oct_dec | mkt_resid_avg | 1 | 948 | 52.7% | +0.7% [-7.7%, +8.3%] | +3.0% |
| oct_dec | mkt_resid_avg | 2 | 345 | 56.2% | +7.4% [-4.0%, +19.4%] | +9.8% |
| oct_dec | mkt_resid_avg | 3 | 74 | 62.2% | +18.7% [-8.3%, +45.0%] | +21.4% |
| conference_games | fund_ridge | 0 | 3260 | 51.3% | -2.0% | +0.2% |
| conference_games | fund_ridge | 1 | 2464 | 51.6% | -1.4% | +0.8% |
| conference_games | fund_ridge | 2 | 1728 | 51.9% | -0.9% | +1.3% |
| conference_games | fund_ridge | 3 | 1136 | 52.6% | +0.4% | +2.7% |
| conference_games | fund_lgb | 0 | 3260 | 51.6% | -1.5% | +0.7% |
| conference_games | fund_lgb | 1 | 2624 | 52.3% | -0.2% | +2.1% |
| conference_games | fund_lgb | 2 | 2035 | 52.4% | +0.1% | +2.3% |
| conference_games | fund_lgb | 3 | 1470 | 51.5% | -1.7% | +0.6% |
| conference_games | fund_avg | 0 | 3260 | 51.4% | -1.8% | +0.4% |
| conference_games | fund_avg | 1 | 2513 | 52.0% | -0.7% | +1.5% |
| conference_games | fund_avg | 2 | 1870 | 52.7% | +0.7% | +3.0% |
| conference_games | fund_avg | 3 | 1263 | 51.1% | -2.4% | -0.2% |
| conference_games | resid_ridge | 0 | 3260 | 50.4% | -3.7% | -1.5% |
| conference_games | resid_ridge | 1 | 764 | 49.9% | -4.8% | -2.6% |
| conference_games | resid_ridge | 2 | 240 | 51.7% | -1.4% | +0.9% |
| conference_games | resid_ridge | 3 | 50 | 48.0% | -8.4% | -6.3% |
| conference_games | resid_lgb | 0 | 3260 | 50.6% | -3.5% | -1.3% |
| conference_games | resid_lgb | 1 | 1058 | 52.7% | +0.6% | +2.9% |
| conference_games | resid_lgb | 2 | 447 | 54.6% | +4.2% | +6.6% |
| conference_games | resid_lgb | 3 | 232 | 60.8% | +16.0% | +18.7% |
| conference_games | resid_avg | 0 | 3260 | 51.0% | -2.6% | -0.4% |
| conference_games | resid_avg | 1 | 913 | 52.7% | +0.6% | +2.9% |
| conference_games | resid_avg | 2 | 319 | 55.2% | +5.3% | +7.7% |
| conference_games | resid_avg | 3 | 69 | 62.3% | +19.0% | +21.7% |
| conference_games | mkt_fund_ridge | 0 | 3260 | 50.8% | -3.1% | -0.9% |
| conference_games | mkt_fund_ridge | 1 | 1885 | 52.5% | +0.2% | +2.5% |
| conference_games | mkt_fund_ridge | 2 | 867 | 53.2% | +1.6% | +3.9% |
| conference_games | mkt_fund_ridge | 3 | 266 | 56.8% | +8.4% | +10.8% |
| conference_games | mkt_fund_lgb | 0 | 3260 | 50.4% | -3.8% | -1.6% |
| conference_games | mkt_fund_lgb | 1 | 2166 | 51.7% | -1.3% | +1.0% |
| conference_games | mkt_fund_lgb | 2 | 1298 | 53.1% | +1.4% | +3.7% |
| conference_games | mkt_fund_lgb | 3 | 723 | 54.9% | +4.7% | +7.1% |
| conference_games | mkt_fund_avg | 0 | 3260 | 50.4% | -3.8% | -1.7% |
| conference_games | mkt_fund_avg | 1 | 1976 | 52.3% | -0.2% | +2.0% |
| conference_games | mkt_fund_avg | 2 | 1002 | 54.2% | +3.4% | +5.7% |
| conference_games | mkt_fund_avg | 3 | 419 | 54.5% | +4.1% | +6.5% |
| conference_games | mkt_resid_ridge | 0 | 3260 | 50.5% | -3.6% | -1.4% |
| conference_games | mkt_resid_ridge | 1 | 822 | 50.5% | -3.6% | -1.4% |
| conference_games | mkt_resid_ridge | 2 | 253 | 50.6% | -3.4% | -1.2% |
| conference_games | mkt_resid_ridge | 3 | 47 | 53.2% | +1.5% | +3.9% |
| conference_games | mkt_resid_lgb | 0 | 3260 | 50.7% | -3.2% | -1.0% |
| conference_games | mkt_resid_lgb | 1 | 1047 | 52.3% | -0.1% | +2.2% |
| conference_games | mkt_resid_lgb | 2 | 472 | 55.3% | +5.6% | +8.0% |
| conference_games | mkt_resid_lgb | 3 | 194 | 56.7% | +8.2% | +10.7% |
| conference_games | mkt_resid_avg | 0 | 3260 | 51.0% | -2.6% | -0.5% |
| conference_games | mkt_resid_avg | 1 | 954 | 52.3% | -0.1% | +2.1% |
| conference_games | mkt_resid_avg | 2 | 351 | 54.1% | +3.3% | +5.7% |
| conference_games | mkt_resid_avg | 3 | 72 | 59.7% | +14.0% | +16.6% |

### Totals accuracy (OOS)
| Slice | Model | n | Model RMSE | Close RMSE | Diff [95% CI] |
|---|---|---|---|---|---|
| overall | fund_ridge | 4742 | 15.94 | 15.66 | +0.28 [+0.15, +0.41] |
| overall | fund_lgb | 4742 | 16.05 | 15.66 | +0.39 [+0.24, +0.54] |
| overall | fund_avg | 4742 | 15.96 | 15.66 | +0.30 [+0.16, +0.44] |
| overall | resid_ridge | 4742 | 15.64 | 15.66 | -0.01 [-0.04, +0.02] |
| overall | resid_lgb | 4742 | 15.62 | 15.66 | -0.03 [-0.08, +0.01] |
| overall | resid_avg | 4742 | 15.62 | 15.66 | -0.03 [-0.07, -0.00] |
| overall | mkt_fund_ridge | 4742 | 15.67 | 15.66 | +0.02 [-0.05, +0.08] |
| overall | mkt_fund_lgb | 4742 | 15.73 | 15.66 | +0.08 [-0.00, +0.16] |
| overall | mkt_fund_avg | 4742 | 15.67 | 15.66 | +0.02 [-0.05, +0.09] |
| overall | mkt_resid_ridge | 4742 | 15.64 | 15.66 | -0.02 [-0.05, +0.01] |
| overall | mkt_resid_lgb | 4742 | 15.63 | 15.66 | -0.03 [-0.08, +0.02] |
| overall | mkt_resid_avg | 4742 | 15.62 | 15.66 | -0.03 [-0.07, +0.01] |
| p4 | fund_ridge | 2093 | 15.41 | 15.14 | +0.27 [+0.10, +0.44] |
| p4 | fund_lgb | 2093 | 15.58 | 15.14 | +0.44 [+0.26, +0.65] |
| p4 | fund_avg | 2093 | 15.46 | 15.14 | +0.32 [+0.15, +0.51] |
| p4 | resid_ridge | 2093 | 15.13 | 15.14 | -0.01 [-0.05, +0.02] |
| p4 | resid_lgb | 2093 | 15.14 | 15.14 | -0.00 [-0.05, +0.05] |
| p4 | resid_avg | 2093 | 15.12 | 15.14 | -0.02 [-0.06, +0.02] |
| p4 | mkt_fund_ridge | 2093 | 15.14 | 15.14 | -0.00 [-0.08, +0.07] |
| p4 | mkt_fund_lgb | 2093 | 15.25 | 15.14 | +0.11 [-0.00, +0.23] |
| p4 | mkt_fund_avg | 2093 | 15.16 | 15.14 | +0.03 [-0.06, +0.11] |
| p4 | mkt_resid_ridge | 2093 | 15.12 | 15.14 | -0.02 [-0.05, +0.03] |
| p4 | mkt_resid_lgb | 2093 | 15.12 | 15.14 | -0.01 [-0.07, +0.04] |
| p4 | mkt_resid_avg | 2093 | 15.12 | 15.14 | -0.02 [-0.06, +0.02] |
| g5 | fund_ridge | 2021 | 16.53 | 16.26 | +0.28 [+0.12, +0.44] |
| g5 | fund_lgb | 2021 | 16.59 | 16.26 | +0.33 [+0.12, +0.54] |
| g5 | fund_avg | 2021 | 16.53 | 16.26 | +0.27 [+0.07, +0.45] |
| g5 | resid_ridge | 2021 | 16.25 | 16.26 | -0.01 [-0.06, +0.04] |
| g5 | resid_lgb | 2021 | 16.20 | 16.26 | -0.06 [-0.14, +0.03] |
| g5 | resid_avg | 2021 | 16.21 | 16.26 | -0.05 [-0.11, +0.01] |
| g5 | mkt_fund_ridge | 2021 | 16.28 | 16.26 | +0.03 [-0.06, +0.12] |
| g5 | mkt_fund_lgb | 2021 | 16.34 | 16.26 | +0.08 [-0.05, +0.20] |
| g5 | mkt_fund_avg | 2021 | 16.28 | 16.26 | +0.02 [-0.08, +0.13] |
| g5 | mkt_resid_ridge | 2021 | 16.25 | 16.26 | -0.01 [-0.06, +0.04] |
| g5 | mkt_resid_lgb | 2021 | 16.23 | 16.26 | -0.03 [-0.12, +0.06] |
| g5 | mkt_resid_avg | 2021 | 16.23 | 16.26 | -0.03 [-0.10, +0.03] |
| mixed | fund_ridge | 628 | 15.69 | 15.38 | +0.31 [-0.01, +0.64] |
| mixed | fund_lgb | 628 | 15.80 | 15.38 | +0.42 [+0.07, +0.79] |
| mixed | fund_avg | 628 | 15.71 | 15.38 | +0.33 [-0.03, +0.68] |
| mixed | resid_ridge | 628 | 15.35 | 15.38 | -0.03 [-0.08, +0.02] |
| mixed | resid_lgb | 628 | 15.33 | 15.38 | -0.05 [-0.13, +0.03] |
| mixed | resid_avg | 628 | 15.33 | 15.38 | -0.05 [-0.12, +0.01] |
| mixed | mkt_fund_ridge | 628 | 15.41 | 15.38 | +0.04 [-0.12, +0.21] |
| mixed | mkt_fund_lgb | 628 | 15.32 | 15.38 | -0.05 [-0.21, +0.10] |
| mixed | mkt_fund_avg | 628 | 15.33 | 15.38 | -0.04 [-0.19, +0.10] |
| mixed | mkt_resid_ridge | 628 | 15.34 | 15.38 | -0.04 [-0.09, +0.01] |
| mixed | mkt_resid_lgb | 628 | 15.31 | 15.38 | -0.07 [-0.14, +0.01] |
| mixed | mkt_resid_avg | 628 | 15.31 | 15.38 | -0.06 [-0.13, -0.00] |
| aug_sep | fund_ridge | 1399 | 15.89 | 15.64 | +0.25 [-0.04, +0.55] |
| aug_sep | fund_lgb | 1399 | 16.01 | 15.64 | +0.36 [+0.05, +0.69] |
| aug_sep | fund_avg | 1399 | 15.92 | 15.64 | +0.28 [-0.03, +0.60] |
| aug_sep | resid_ridge | 1399 | 15.64 | 15.64 | -0.00 [-0.05, +0.04] |
| aug_sep | resid_lgb | 1399 | 15.66 | 15.64 | +0.01 [-0.05, +0.07] |
| aug_sep | resid_avg | 1399 | 15.64 | 15.64 | -0.01 [-0.06, +0.04] |
| aug_sep | mkt_fund_ridge | 1399 | 15.65 | 15.64 | +0.00 [-0.12, +0.13] |
| aug_sep | mkt_fund_lgb | 1399 | 15.70 | 15.64 | +0.05 [-0.09, +0.22] |
| aug_sep | mkt_fund_avg | 1399 | 15.64 | 15.64 | -0.01 [-0.14, +0.13] |
| aug_sep | mkt_resid_ridge | 1399 | 15.63 | 15.64 | -0.01 [-0.06, +0.04] |
| aug_sep | mkt_resid_lgb | 1399 | 15.64 | 15.64 | -0.00 [-0.07, +0.07] |
| aug_sep | mkt_resid_avg | 1399 | 15.63 | 15.64 | -0.02 [-0.08, +0.05] |
| oct_dec | fund_ridge | 3305 | 15.95 | 15.66 | +0.29 [+0.15, +0.42] |
| oct_dec | fund_lgb | 3305 | 16.06 | 15.66 | +0.40 [+0.23, +0.56] |
| oct_dec | fund_avg | 3305 | 15.97 | 15.66 | +0.31 [+0.17, +0.45] |
| oct_dec | resid_ridge | 3305 | 15.64 | 15.66 | -0.02 [-0.05, +0.02] |
| oct_dec | resid_lgb | 3305 | 15.61 | 15.66 | -0.05 [-0.11, +0.01] |
| oct_dec | resid_avg | 3305 | 15.62 | 15.66 | -0.04 [-0.09, -0.00] |
| oct_dec | mkt_fund_ridge | 3305 | 15.68 | 15.66 | +0.02 [-0.06, +0.10] |
| oct_dec | mkt_fund_lgb | 3305 | 15.75 | 15.66 | +0.09 [-0.01, +0.19] |
| oct_dec | mkt_fund_avg | 3305 | 15.68 | 15.66 | +0.02 [-0.06, +0.11] |
| oct_dec | mkt_resid_ridge | 3305 | 15.64 | 15.66 | -0.02 [-0.06, +0.02] |
| oct_dec | mkt_resid_lgb | 3305 | 15.62 | 15.66 | -0.04 [-0.10, +0.02] |
| oct_dec | mkt_resid_avg | 3305 | 15.62 | 15.66 | -0.04 [-0.08, +0.01] |

### Season stability, ROI -110
| Market / model / slice | thr | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|
| spread fund_avg overall | 0 | -10.1% (770) | -7.2% (776) | -2.0% (792) | -2.1% (794) | -1.5% (808) | -8.3% (800) |
| spread fund_avg p4 | 0 | -7.3% (337) | -7.9% (337) | -8.1% (361) | -1.6% (355) | -1.3% (352) | -7.2% (350) |
| spread fund_avg g5 | 0 | -12.1% (327) | -4.5% (333) | +8.7% (321) | -1.9% (329) | -3.4% (344) | -6.9% (366) |
| spread fund_avg mixed | 0 | -12.5% (106) | -13.5% (106) | -13.1% (110) | -4.5% (110) | +4.0% (112) | -19.3% (84) |
| spread resid_ridge overall | 0 | -4.6% (770) | -5.5% (776) | -4.9% (792) | -4.1% (794) | -6.4% (808) | -5.9% (800) |
| spread resid_ridge p4 | 0 | -2.8% (337) | -9.6% (337) | -14.5% (361) | -5.9% (355) | -6.2% (352) | -2.8% (350) |
| spread resid_ridge g5 | 0 | -9.8% (327) | +0.1% (333) | +3.3% (321) | -1.4% (329) | -10.7% (344) | -7.9% (366) |
| spread resid_ridge mixed | 0 | +5.5% (106) | -9.9% (106) | +2.5% (110) | -6.3% (110) | +5.7% (112) | -10.2% (84) |
| spread resid_lgb overall | 0 | -6.8% (770) | -5.2% (776) | -3.9% (792) | -2.4% (794) | -1.7% (808) | -3.8% (800) |
| spread resid_lgb p4 | 0 | -8.4% (337) | -3.3% (337) | -10.8% (361) | -3.2% (355) | +7.4% (352) | -5.0% (350) |
| spread resid_lgb g5 | 0 | -5.1% (327) | -7.9% (333) | +2.7% (321) | -5.4% (329) | -9.5% (344) | +2.0% (366) |
| spread resid_lgb mixed | 0 | -7.1% (106) | -2.7% (106) | -1.0% (110) | +9.3% (110) | -6.2% (112) | -23.8% (84) |
| spread resid_avg overall | 0 | -5.3% (770) | -5.0% (776) | -3.7% (792) | -5.5% (794) | -1.7% (808) | -7.6% (800) |
| spread resid_avg p4 | 0 | -3.3% (337) | -0.5% (337) | -9.2% (361) | -8.0% (355) | +5.8% (352) | -5.5% (350) |
| spread resid_avg g5 | 0 | -8.6% (327) | -7.3% (333) | +3.3% (321) | -5.4% (329) | -10.1% (344) | -7.9% (366) |
| spread resid_avg mixed | 0 | -1.7% (106) | -11.7% (106) | -6.2% (110) | +2.4% (110) | +0.6% (112) | -14.7% (84) |
| totals fund_avg overall | 0 | -2.0% (770) | -5.2% (776) | +5.1% (792) | +4.1% (796) | -3.8% (808) | -3.6% (800) |
| totals fund_avg overall | 2 | +0.1% (434) | -6.2% (534) | -0.5% (499) | +10.5% (470) | +0.8% (447) | -0.6% (463) |
| totals resid_ridge overall | 0 | -0.8% (770) | -6.7% (776) | -4.8% (792) | +0.0% (796) | -3.8% (808) | -5.3% (800) |
| totals resid_ridge overall | 2 | - | - | - | - | +2.0% (88) | -6.0% (195) |
| totals resid_lgb overall | 0 | -9.0% (770) | -6.5% (776) | +0.3% (792) | +1.0% (796) | -1.7% (808) | -6.0% (800) |
| totals resid_lgb overall | 2 | - | +27.3% (9) | +90.9% (1) | +5.8% (267) | +0.3% (297) | -1.8% (35) |
| totals resid_avg overall | 0 | -6.2% (770) | -8.9% (776) | +2.5% (792) | +1.0% (796) | -2.7% (808) | -5.7% (800) |
| totals resid_avg overall | 2 | - | - | - | +12.2% (114) | +5.6% (188) | -2.4% (88) |
| totals mkt_resid_lgb overall | 0 | -4.3% (770) | -6.0% (776) | -1.4% (792) | +1.7% (796) | -2.4% (808) | -7.6% (800) |
| totals mkt_resid_lgb overall | 2 | - | - | -100.0% (1) | +11.9% (261) | -1.1% (301) | +3.2% (74) |


### Sub-signals
| Signal | Bets | Win rate | ROI -110 [95% CI] | ROI -105 | boot p(ROI<=0) | BH q | 2018-20 ROI (n) |
|---|---|---|---|---|---|---|---|
| all__fade_season_to_margin_luck_top20pct | 771 | 54.5% | +3.9% [-2.4%, +10.4%] | +6.3% | 0.127 | 1.00 | -11.0% (323) |
| all__fade_season_to_margin_luck_top10pct | 380 | 54.7% | +4.3% [-6.0%, +14.6%] | +6.6% | 0.209 | 1.00 | -6.3% (156) |
| all__fade_fumble_recovery_luck_top20pct | 760 | 50.8% | -3.0% [-9.6%, +3.6%] | -0.8% | 0.817 | 1.00 | -5.1% (312) |
| all__fade_margin_luck_top20pct | 760 | 50.7% | -3.2% [-10.3%, +3.6%] | -1.1% | 0.813 | 1.00 | -6.3% (312) |
| all__fade_team_off_lucky_to_win__home_lucky | 652 | 52.7% | +0.6% [-6.7%, +7.9%] | +2.9% | 0.459 | 1.00 | -10.7% (231) |
| all__fade_team_off_lucky_to_win__away_lucky | 643 | 53.5% | +2.1% [-6.3%, +10.5%] | +4.3% | 0.290 | 1.00 | -2.3% (309) |
| all__home_bye_away_not__bet_home | 342 | 51.6% | -1.4% [-12.1%, +9.4%] | +0.8% | 0.608 | 1.00 | -4.0% (181) |
| all__away_bye_home_not__bet_away | 312 | 51.0% | -2.7% [-12.5%, +7.6%] | -0.5% | 0.688 | 1.00 | -14.4% (202) |
| all__home_short_week_away_not__bet_away | 10 | 60.0% | +14.5% [-36.4%, +69.7%] | +17.1% | 0.305 | - | -36.4% (6) |
| all__away_short_week_home_not__bet_home | 8 | 50.0% | -4.5% [-72.7%, +63.6%] | -2.4% | 0.568 | - | n/a |
| all__either_bye__bet_under | 1025 | 50.2% | -4.1% [-11.3%, +3.0%] | -1.9% | 0.878 | 1.00 | -2.5% (565) |
| p4__fade_season_to_margin_luck_top20pct | 387 | 51.0% | -2.5% [-12.5%, +7.3%] | -0.3% | 0.699 | 1.00 | -5.7% (155) |
| p4__fade_season_to_margin_luck_top10pct | 188 | 54.1% | +3.1% [-11.9%, +17.0%] | +5.4% | 0.319 | 1.00 | +0.3% (78) |
| p4__fade_fumble_recovery_luck_top20pct | 370 | 48.6% | -7.1% [-17.4%, +3.6%] | -5.0% | 0.902 | 1.00 | +8.6% (154) |
| p4__fade_margin_luck_top20pct | 366 | 46.8% | -10.5% [-21.7%, -0.0%] | -8.5% | 0.973 | 1.00 | -1.3% (154) |
| p4__fade_team_off_lucky_to_win__home_lucky | 308 | 52.6% | +0.4% [-11.5%, +11.6%] | +2.7% | 0.484 | 1.00 | -11.9% (116) |
| p4__fade_team_off_lucky_to_win__away_lucky | 294 | 52.9% | +1.1% [-11.6%, +12.8%] | +3.3% | 0.447 | 1.00 | -12.0% (152) |
| p4__home_bye_away_not__bet_home | 177 | 52.6% | +0.4% [-14.9%, +15.4%] | +2.6% | 0.496 | 1.00 | -20.8% (94) |
| p4__away_bye_home_not__bet_away | 146 | 49.3% | -5.9% [-21.9%, +10.0%] | -3.7% | 0.728 | 1.00 | -3.2% (76) |
| p4__either_bye__bet_under | 515 | 50.5% | -3.6% [-12.2%, +5.2%] | -1.4% | 0.780 | 1.00 | -2.4% (273) |
| g5__fade_season_to_margin_luck_top20pct | 360 | 57.5% | +9.8% [+2.0%, +17.7%] | +12.3% | 0.011 | 0.64 | -16.5% (150) |
| g5__fade_season_to_margin_luck_top10pct | 185 | 57.6% | +9.9% [-4.0%, +23.3%] | +12.4% | 0.097 | 1.00 | -10.8% (75) |
| g5__fade_fumble_recovery_luck_top20pct | 354 | 52.4% | +0.1% [-9.8%, +9.5%] | +2.4% | 0.510 | 1.00 | -21.3% (142) |
| g5__fade_margin_luck_top20pct | 354 | 52.8% | +0.9% [-8.9%, +10.3%] | +3.1% | 0.427 | 1.00 | -11.2% (142) |
| g5__fade_team_off_lucky_to_win__home_lucky | 256 | 52.4% | -0.0% [-12.1%, +11.3%] | +2.2% | 0.503 | 1.00 | -6.6% (89) |
| g5__fade_team_off_lucky_to_win__away_lucky | 286 | 53.7% | +2.5% [-9.6%, +14.7%] | +4.8% | 0.349 | 1.00 | +5.0% (121) |
| g5__home_bye_away_not__bet_home | 141 | 51.4% | -1.8% [-17.2%, +13.7%] | +0.4% | 0.596 | 1.00 | +13.7% (79) |
| g5__away_bye_home_not__bet_away | 135 | 50.4% | -3.8% [-21.4%, +13.5%] | -1.6% | 0.642 | 1.00 | -19.3% (103) |
| g5__home_short_week_away_not__bet_away | 9 | 55.6% | +6.1% [-52.3%, +67.0%] | +8.5% | 0.422 | - | n/a |
| g5__away_short_week_home_not__bet_home | 6 | 50.0% | -4.5% [-68.2%, +59.1%] | -2.4% | 0.579 | - | n/a |
| g5__either_bye__bet_under | 411 | 50.4% | -3.8% [-13.7%, +6.3%] | -1.7% | 0.764 | 1.00 | -2.5% (243) |
| mixed__fade_season_to_margin_luck_top20pct | 42 | 57.5% | +9.3% [-14.2%, +31.6%] | +11.7% | 0.223 | 1.00 | +1.7% (16) |
| mixed__fade_season_to_margin_luck_top10pct | 28 | 59.3% | +12.7% [-12.5%, +39.0%] | +15.1% | 0.156 | - | -15.9% (8) |
| mixed__fade_fumble_recovery_luck_top20pct | 40 | 53.8% | +2.7% [-41.1%, +41.3%] | +5.0% | 0.451 | 1.00 | -4.5% (16) |
| mixed__fade_margin_luck_top20pct | 40 | 55.0% | +5.0% [-24.8%, +33.6%] | +7.4% | 0.359 | 1.00 | +1.7% (16) |
| mixed__fade_team_off_lucky_to_win__home_lucky | 88 | 54.0% | +3.1% [-16.8%, +22.0%] | +5.4% | 0.361 | 1.00 | -19.2% (26) |
| mixed__fade_team_off_lucky_to_win__away_lucky | 63 | 54.8% | +4.6% [-17.7%, +29.1%] | +7.0% | 0.360 | 1.00 | +14.1% (36) |
| mixed__home_bye_away_not__bet_home | 24 | 45.8% | -12.5% [-44.3%, +17.5%] | -10.5% | 0.826 | - | +19.3% (8) |
| mixed__away_bye_home_not__bet_away | 31 | 61.3% | +17.0% [-7.6%, +44.8%] | +19.7% | 0.083 | 1.00 | -29.2% (23) |
| mixed__either_bye__bet_under | 99 | 48.5% | -7.4% [-33.3%, +14.1%] | -5.3% | 0.763 | 1.00 | -2.6% (49) |
| g5_home_underdog__bet_home | 862 | 51.8% | -1.2% [-5.6%, +3.9%] | +1.0% | 0.701 | 1.00 | -5.0% (384) |
| g5_home_underdog_vs_g5__bet_home | 776 | 51.8% | -1.2% [-6.4%, +4.2%] | +1.0% | 0.692 | 1.00 | -6.2% (353) |
| g5_home_underdog_vs_p4__bet_home | 86 | 51.8% | -1.2% [-20.8%, +17.3%] | +1.1% | 0.506 | 1.00 | +8.2% (31) |
| g5_home_underdog_small_dog_le7__bet_home | 459 | 52.3% | -0.1% [-7.9%, +7.6%] | +2.1% | 0.467 | 1.00 | +2.4% (180) |
| all__home_underdog__bet_home | 1624 | 51.6% | -1.5% [-5.9%, +2.8%] | +0.7% | 0.768 | 1.00 | -5.7% (771) |
| all__always_home | 4740 | 50.5% | -3.6% [-6.5%, -0.7%] | -1.5% | 0.997 | 1.00 | -4.9% (2080) |
| all__always_favorite | 4728 | 49.3% | -5.8% [-8.1%, -3.5%] | -3.7% | 1.000 | 1.00 | -5.0% (2076) |
| all__always_underdog | 4728 | 50.7% | -3.1% [-5.5%, -0.7%] | -1.0% | 0.994 | 1.00 | -4.0% (2076) |
| all__always_under | 4740 | 50.2% | -4.1% [-6.9%, -1.2%] | -2.0% | 0.999 | 1.00 | -2.7% (2080) |
| all__always_over | 4740 | 49.8% | -4.9% [-7.8%, -2.1%] | -2.8% | 1.000 | 1.00 | -6.3% (2080) |
| open_close__follow_spread_move_ge1 | 2026 | 50.1% | -4.4% [-8.5%, -0.6%] | -2.2% | 0.992 | 1.00 | n/a |
| open_close__fade_spread_move_ge1 | 2026 | 49.9% | -4.7% [-8.7%, -0.8%] | -2.5% | 0.988 | 1.00 | n/a |
| open_close__follow_spread_move_ge2 | 1120 | 50.0% | -4.6% [-9.8%, +0.7%] | -2.4% | 0.946 | 1.00 | n/a |
| open_close__fade_spread_move_ge2 | 1120 | 50.0% | -4.4% [-9.6%, +1.1%] | -2.3% | 0.947 | 1.00 | n/a |
| open_close__follow_spread_move_ge3 | 619 | 50.6% | -3.4% [-10.5%, +3.7%] | -1.3% | 0.828 | 1.00 | n/a |
| open_close__fade_spread_move_ge3 | 619 | 49.4% | -5.6% [-12.8%, +1.5%] | -3.5% | 0.947 | 1.00 | n/a |
| open_close__resid_ridge_edge_ge0__settled_at_open | 2794 | 48.9% | -6.6% [-9.8%, -3.1%] | -4.5% | 1.000 | 1.00 | n/a |
| open_close__resid_ridge_edge_ge0__settled_at_close | 2794 | 49.0% | -6.3% [-9.4%, -3.1%] | -4.2% | 1.000 | 1.00 | n/a |
| open_close__follow_total_move_ge1 | 2256 | 49.8% | -4.9% [-8.6%, -1.3%] | -2.8% | 0.999 | 1.00 | n/a |
| open_close__fade_total_move_ge1 | 2256 | 50.2% | -4.2% [-8.1%, -0.5%] | -2.0% | 0.985 | 1.00 | n/a |
| open_close__follow_total_move_ge2 | 1373 | 50.0% | -4.5% [-9.6%, +0.5%] | -2.3% | 0.965 | 1.00 | n/a |
| open_close__fade_total_move_ge2 | 1373 | 50.0% | -4.6% [-9.7%, +1.0%] | -2.4% | 0.959 | 1.00 | n/a |
| open_close__follow_total_move_ge3 | 790 | 50.6% | -3.3% [-9.8%, +3.4%] | -1.1% | 0.847 | 1.00 | n/a |
| open_close__fade_total_move_ge3 | 790 | 49.4% | -5.7% [-12.4%, +0.9%] | -3.6% | 0.949 | 1.00 | n/a |


### Pre-OOS 2018-2020 model bets

- pre_oos_spread_bets fund_avg: thr 0: n=2080 ROI -3.6%; thr 2: n=1510 ROI -4.7%
- pre_oos_spread_bets resid_ridge: thr 0: n=2080 ROI -2.9%; thr 2: n=258 ROI +1.5%
- pre_oos_spread_bets resid_avg: thr 0: n=2080 ROI -2.4%; thr 2: n=510 ROI -0.1%
- pre_oos_total_bets tt_fund_avg: thr 0: n=2080 ROI -5.6%; thr 2: n=1349 ROI -3.9%
- pre_oos_total_bets tt_resid_ridge: thr 0: n=2080 ROI -7.4%; thr 2: n=388 ROI -11.1%
- pre_oos_total_bets ttm_resid_ridge: thr 0: n=2080 ROI -7.9%; thr 2: n=392 ROI -10.6%

## 5. Reading the results

**Spreads.** Pure fundamental models are worse than the close everywhere: overall RMSE 16.37 vs 15.22 (+1.15 [+0.88, +1.46]); the gap is largest in Mixed P4-vs-G5 games (+4.29) and Aug-Sep (+2.73), and smallest in G5 Oct-Dec (+0.29). At -110 the fundamental average loses 5.2% [-7.8, -2.5] overall, and raising the edge threshold does not help (edge >= 3: -6.4%). Market-residual models shrink almost to the close (RMSE difference about 0.00) and lose 3.9% to 5.2% at threshold 0, negative in every OOS season for residual ridge (-4.1% to -6.4%). Residual ridge almost never produces |edge| >= 1 in OOS (12 bets). On the 2,794 OOS games with opening lines, the fundamental average's picks saw the line move about 0.50 points away from them between open and close (negative closing-line value), and residual-model picks settled at the open lost 6.6%.

**Totals.** Pure fundamental totals are slightly worse than the close (RMSE +0.30). Residual models are statistically indistinguishable from the close (residual average -0.03 [-0.07, -0.00]). The fundamental average is roughly break-even at -110 (-0.9% [-3.7, +1.8]; +2.1% at -105 for fundamental ridge), which is not an edge. The one positive cell is totals residual LightGBM at |edge| >= 3: 310 bets, 58.7% win rate, **+12.1% [+0.2, +24.4]** at -110. It is not credible as edge: all 310 bets are in 2024 (142, +12.9%) and 2025 (167, +10.9%), there are none in 2021, 2023 or 2026, about 90% are overs on low closing totals (mean close about 50), and the same model at the same threshold in 2018 (when tuning let it produce large residuals) went -0.4% on 581 bets. It is one cell among many model/threshold/slice combinations.

**Sub-signals.** 58 sub-signal cuts had at least 30 bets. None survives Benjamini-Hochberg (minimum q = 0.64). The best raw result, fading G5 teams whose season-to-date turnover margin is in the top 20% of differentials (360 bets, 57.5%, +9.8% [+2.0, +17.7]), lost 16.5% on 150 bets in 2018-2020. Bye-week edges are negative to flat (-1.4% home off bye, -2.7% away off bye). G5 home underdogs: -1.2% on 862 bets. Following or fading open-to-close spread or total moves of 1-3+ points loses 3.3% to 5.7% in every variant. Baselines: always home -3.6%, always favorite -5.8%, always underdog -3.1%, always under -4.1%, always over -4.9%.

## 6. Verdict

**NO-GO** for leak-free opponent-adjusted efficiency, margin/win-expectancy luck and turnover-luck regression against closing FBS spreads and totals. The closing line already prices these public box-score signals; residual models add essentially nothing to the close. The two positive pockets are unstable across periods and do not survive multiple-testing correction.

## 7. Unanswered questions and remaining tests

- Only box-score efficiency is used. Play-level SP+ ingredients (success rate, explosiveness, havoc, field position, finishing drives) from the play-by-play releases are untested and are the most natural next falsification on data already free.
- Preseason information (returning production, recruiting talent, transfer portal) is untested and matters most in Aug-Sep, where the fundamental gap to the close is largest.
- Opening lines are missing for 2017-2022, and 2024-2026 lines come from a single book, so line shopping and open-to-close tests cover only part of the sample.
- First-half spreads/totals and team totals are untested.
- The 2026 season is partial (through Dec 26, 2026; bowls and playoff still to come).

## 8. Cost

$0 live capital, $0 BigQuery, $0 paid APIs. Offline unit ROI only. `data/spl115/` is about 14 MB (includes unused exploratory downloads).
