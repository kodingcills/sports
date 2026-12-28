# NHL Goalie, Back-to-Back Fatigue & PDO Luck-Regression vs Closing Moneylines & Totals (2018-2026)

**Verdict: NO-GO.** Across 7,171 out-of-sample regular-season games (2021-22 through 2026-27 to Dec 26, 2026), causal goalie, schedule/fatigue, team-strength and PDO features do not beat the closing moneyline or closing total in a way that makes money.
- Pure fundamental moneyline models are worse than the close on log-loss, and they lose money at every EV threshold.
- Market-residual moneyline models tie the close (log-loss difference -0.0004 to -0.00005, every CI spans zero). Their flat-stake ROI is between -7.2% and +2.9%, and no threshold has a 95% CI above zero.
- Totals models have a slightly lower RMSE than the closing total (-0.011 to -0.016 goals, CI below zero). About a third of that gain is a constant upward shift of about +0.11 goals toward the mean of a right-skewed goal distribution. The rest is weak game-level signal (correlation of edge with market residual about 0.09-0.11). It is not enough to beat the juice: every totals model loses at the 0 and 0.25 goal thresholds.
- No standalone sub-signal (road B2B fade, backup-goalie road B2B fade, backup fade, high-PDO fade, low-PDO back, rest advantage, 3-in-4, goalie save% gap, PDO totals) has an OOS ROI 95% CI above zero.

$0 live capital, $0 BigQuery, $0 paid APIs. Offline backtest only. Script: `research/nhl_goalie_pdo_falsification.py`. Cached data: `data/spl109/` (gitignored).

## Data

- **Team game stats:** MoneyPuck's free all-teams game-by-game CSV (`moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv`, one download, 130 MB). It has goals, shots on goal, shot attempts (Corsi) and xG for and against, for all situations and for 5v5, for every team from 2008 through Dec 26, 2026. MoneyPuck `goalsFor` excludes the shootout winner's goal, so official NHL scores are used for settlement. Its game ids are NHL game ids.
- **Schedule and starting goalies:** NHL public API `api-web.nhle.com/v1/club-schedule-season/{team}/{season}` (local game dates, UTC start times, venues, scores) and `/v1/gamecenter/{id}/boxscore`. Every one of the 11,665 team-games pulled has exactly one goalie flagged `starter`. Goalie shots against and saves are used for rolling save%.
- **Closing odds:** ESPN public odds API (`sports.core.api.espn.com/v2/sports/hockey/leagues/nhl/events/{id}/competitions/{id}/odds`), with event ids from the ESPN NHL scoreboard.
  - **Data trap found and fixed:** for 2019-20 through 2023-24, ESPN's NHL odds list mixes **3-way regulation (60-minute) moneylines** into the same list as 2-way moneylines. Bet365, DraftKings, Unibet, Titanbets, Holland Casino, Betfair and sometimes PointsBet/SugarHouse quote both sides at plus money or near pick'em, with implied probabilities summing to about 0.81-0.87 because the draw is the third outcome. Their totals are often regulation totals too (for example 5.5 where the 2-way books have 6.5). A naive median across all listed books is therefore not a closing moneyline.
  - **First pass (invalid):** with the mixed median, the market-residual moneyline models showed +4% to +10% ROI with CIs above zero, concentrated in 2021-22 to 2023-24. Always-favorite ROI was +0.7%. That result was an artifact of the 3-way prices.
  - **Fix:** keep only quotes whose two implied probabilities sum to at least 1.0 (a 2-way price with vig). Keep a total only if it comes with a 2-way moneyline from the same provider. "Live Odds" providers are excluded. After the fix, 4-8 two-way books per game remain for 2019-20 to 2023-24. The consensus is the median in decimal-odds space. 2024-25 to 2026-27 are a single 2-way book with ESPN's explicit `close` field (ESPN BET, then DraftKings).
- **2018-19 and cross-check:** ESPN has no NHL odds for 2018-19. That season uses SportsbookReviewsOnline closing moneylines and totals from the GitHub mirror `ethanbell528-cmd/fda-project-1` (`data/nhl.csv`, keyed by NHL game id). SBR has no over/under prices, so 2018-19 totals are settled at -110. 2018-19 is training data only.
- **Matching:** all 10,394 completed NHL regular-season games from 2018-19 through Dec 26, 2026 matched an ESPN event by home/away team and nearest start time. There were **0 score mismatches** and 0 start-time differences over 3 hours (ESPN `UTAH` mapped to NHL `UTA`). Box-score scores match the schedule with 0 mismatches. SBR home scores match NHL home scores on all 10,219 joined rows, which confirms SBR's home/away orientation. Two games on Dec 27, 2026 are not yet in MoneyPuck and are excluded.
- **Odds validation after the fix:** devigged ESPN consensus vs SBR closing probabilities correlate **0.9970-0.9982** by season (2019-20 to 2022-23), with mean absolute difference 0.0050-0.0056. Log-loss is essentially identical (for example 2021-22: 0.64174 vs 0.64176). The ESPN and SBR totals agree on 91.6-97.1% of games. Market calibration: mean devigged home probability 0.540 vs home win rate 0.536.

### Coverage (regular season)

| Season | Games | ML odds | Totals | ML source | Median 2-way books |
|---|---|---|---|---|---|
| 2018-19 | 1,271 | 1,271 | 1,271 | SBR | - |
| 2019-20 | 1,082 | 1,082 | 1,082 | ESPN | 4 |
| 2020-21 | 868 | 868 | 868 | ESPN | 8 |
| 2021-22 | 1,312 | 1,312 | 1,312 | ESPN | 7 |
| 2022-23 | 1,312 | 1,312 | 1,312 | ESPN | 6 |
| 2023-24 | 1,312 | 1,312 | 1,312 | ESPN | 6 |
| 2024-25 | 1,312 | 1,312 | 1,312 | ESPN close | 1 |
| 2025-26 | 1,312 | 1,312 | 1,312 | ESPN close | 1 |
| 2026-27 (to Dec 26) | 611 | 611 | 611 | ESPN close | 1 |
| **Total** | **10,392** | **10,392** | **10,392** | | |
| **OOS 2021-22..2026-27** | **7,171** | **7,171** | **7,171** | | |

## Features (strictly causal)

All features use only games on dates strictly before the target game's date. Games on the same date are snapshotted before any of that date's results are added. 2017-18 is used only as history for priors.
- **Schedule/fatigue:** rest days (0 = B2B, capped at 6), B2B flag, road-road B2B, 3-in-4 nights, games in the last 7 days, travel distance from the previous game's arena to the current arena.
- **Goalie:** starting goalie's season-to-date save% and last-10-appearance save%, shrunk toward the previous-season save% (300-shot prior). Also previous-season save%, starts this season, start share, goalie rest, and a **backup flag**: the starter is not the team's most-used starter by prior starts this season (previous season blended in for the first 5 team games) and has under 40% of starts. Backups start 31% of home games and 38% of away games. They win 48.7% vs a market-implied 48.6%, while non-backups win 50.7% vs 50.7%, so the market prices backup starts correctly on average.
- **Team strength and luck:** season-to-date (shrunk) goals, shots, xG and Corsi for/against. Rolling 10- and 20-game goals, shots and xG. **PDO = 5v5 SH% + 5v5 SV%** over the last 10, last 20 and season-to-date, plus all-situations PDO over the last 10. Also 5v5 SH% and SV% over the last 20, goals minus xG for and against over the last 20, and xG share over the last 20.
- The actual starting goalie is used. It is normally confirmed before the close, but it is not a timestamped pre-close confirmation.

## Models

Monthly walk-forward. Each OOS season's hyperparameters are chosen on the previous completed season, trained on all earlier seasons. Models are refit each month on all prior data.
- **Moneyline:** ridge logistic (pure fundamental) and offset logistic (`logit(P_close) + features`), plus native `lightgbm.train` binary models with and without the market offset as `init_score`. `scikit-learn` is not used.
- **Totals:** ridge and LightGBM regression on total goals (fundamental) and on `total_goals - close_total` (residual, with the closing total as a feature).
- Scoring uses a date-clustered bootstrap with 2,000 resamples. Flat 1-unit stakes are placed at the closing price. Totals use the listed over/under prices.

## Results: moneylines (OOS 7,171 games, market log-loss 0.65756)

| Model | Log-loss | Diff vs close [95% CI] | EV>0 bets | ROI [95% CI] | Units |
|---|---|---|---|---|---|
| Fundamental logistic | 0.66170 | +0.00414 [+0.00145, +0.00675] | 4,810 | -2.31% [-5.44, +0.87] | -111.3 |
| Fundamental LightGBM | 0.66498 | +0.00742 [+0.00462, +0.01018] | 5,029 | -4.84% [-7.95, -1.78] | -243.6 |
| Fundamental average | 0.66200 | +0.00444 [+0.00221, +0.00685] | 4,724 | -3.76% [-6.89, -0.63] | -177.8 |
| Residual logistic | 0.65735 | -0.00021 [-0.00136, +0.00092] | 2,690 | +0.82% [-2.60, +3.98] | +22.0 |
| Residual LightGBM | 0.65751 | -0.00005 [-0.00077, +0.00068] | 1,372 | -1.43% [-6.39, +3.63] | -19.7 |
| Residual average | 0.65719 | -0.00037 [-0.00117, +0.00048] | 1,691 | +0.49% [-3.87, +4.69] | +8.3 |

Residual average by EV threshold: EV>1% -0.28% [-5.77, +5.23] (1,010 bets), EV>2% -3.50% [-11.21, +4.36] (535), EV>3% -7.23% [-17.51, +3.94] (279), EV>5% +2.94% [-22.62, +28.24] (59). Residual logistic by threshold: +1.65%, +1.64%, -0.73%, +0.93%, and every CI spans zero.

Residual average at EV>0 by era: 2021-22 to 2023-24 +4.89% [-0.53, +10.25] (965 bets), 2024-25 to 2026-27 -5.37% [-11.93, +1.48] (726 bets).

Baselines, OOS: always home -4.36%, always away -4.82%, always favorite -2.41%, always underdog -6.77%.

## Results: totals (OOS 7,171 games, closing-total RMSE 2.322)

| Model | RMSE | Diff vs close [95% CI] | Threshold 0 bets | ROI [95% CI] | Units |
|---|---|---|---|---|---|
| Fundamental ridge | 2.3095 | -0.0125 [-0.0217, -0.0034] | 7,171 | -1.25% [-3.34, +0.80] | -89.8 |
| Fundamental LightGBM | 2.3083 | -0.0137 [-0.0228, -0.0053] | 7,171 | -1.95% [-4.08, +0.11] | -140.1 |
| Fundamental average | 2.3058 | -0.0162 [-0.0250, -0.0077] | 7,171 | -1.76% [-3.86, +0.29] | -126.2 |
| Residual ridge | 2.3096 | -0.0123 [-0.0191, -0.0058] | 7,171 | -1.19% [-3.36, +0.87] | -85.2 |
| Residual LightGBM | 2.3109 | -0.0111 [-0.0160, -0.0061] | 7,171 | -3.82% [-5.91, -1.70] | -274.1 |
| Residual average | 2.3080 | -0.0140 [-0.0189, -0.0085] | 7,171 | -2.16% [-4.40, -0.16] | -154.8 |

Mean goals are 6.25, the median is 6.0, and the mean closing total is 6.09. The models predict about +0.11 goals above the close on average. After removing that constant shift, the fundamental-average RMSE is 2.3107 and the residual-average RMSE is 2.3128, vs 2.322 for the close. So a small amount of game-level signal remains, but at the 0.25 goal threshold the ROI is -2.1% to -3.3%, and at 0.5 goals -1.9% to -5.0%. Baselines: always over -3.74%, always under -4.64%, push rate 2.7%.

## Standalone sub-signals (OOS, closing prices)

| Signal | Bets | Win% | Market expected win% | ROI [95% CI] | OOS by season ROI (2021..2026) | 2018-19..2026-27 ROI |
|---|---|---|---|---|---|---|
| Road B2B fade (away road-road B2B, home not on B2B: bet home; home B2B, away not road-road B2B: bet away) | 1,347 | 58.2 | 54.2 | +4.14% [-0.82, +8.83] | +10.2, +6.0, -0.9, +8.3, -5.8, +9.7 | +3.61% [-0.58, +7.69] |
| Any B2B fade | 1,519 | 59.6 | 55.7 | +4.05% [-0.70, +8.76] | +8.6, +3.6, -1.5, +7.4, -1.0, +9.0 | +3.35% [-0.63, +7.40] |
| Away road-road B2B only, bet home | 1,012 | - | - | +3.08% [-2.13, +8.22] | +5.1, -0.9, -1.1, +10.3, +1.3, +2.5 | +1.41% [-2.94, +5.95] |
| Backup-goalie road B2B fade | 542 | 59.4 | 54.9 | +5.92% [-2.21, +13.77] | +26.5, +2.3, -11.9, +11.0, +2.8, -8.2 | +5.40% [-1.47, +12.29] |
| Away road-road B2B with backup, bet home | 565 | - | - | +0.64% [-6.80, +8.07] | +14.5, -0.8, -17.4, +2.7, +4.0, -9.4 | +0.56% [-5.82, +7.07] |
| Backup-goalie fade (one side backup) | 3,203 | 52.0 | 52.2 | -3.85% [-7.36, -0.67] | -0.7, -4.8, -8.2, -2.7, -2.5, -4.7 | -4.00% [-6.81, -1.27] |
| High PDO-10 (>1.03) fade | 1,895 | 47.7 | 46.3 | -2.18% [-7.04, +2.64] | -0.6, -4.5, -7.0, +1.9, -3.2, +2.3 | -1.58% |
| Low PDO-10 (<0.97) back | 1,834 | 49.1 | 46.4 | +1.42% [-3.72, +6.57] | +2.7, +8.0, -5.0, -4.2, +6.2, +0.9 | -1.59% |
| High PDO-20 fade / low PDO-20 back | 1,109 / 1,050 | 47.6 / 47.4 | 45.1 / 44.7 | +1.69% [-5.38, +9.08] / +1.12% [-5.76, +8.32] | mixed | +0.71% / -1.92% |
| High PDO season-to-date fade / low back | 738 / 604 | 47.7 / 47.7 | 44.7 / 45.6 | +0.74% [-7.50, +8.71] / +0.22% [-8.54, +8.88] | mixed | +1.69% / -2.28% |
| Rest advantage >= 2 days, bet rested | 1,035 | 55.6 | 53.2 | +0.11% [-5.47, +5.81] | +3.1, -2.0, -4.9, +7.6, -5.1, -0.6 | -1.92% |
| 3-in-4 fade | 1,782 | 54.7 | 52.7 | -0.33% [-4.53, +4.19] | -6.3, +1.1, -0.9, +4.9, -0.2, -1.6 | -0.47% |
| Goalie save% gap >= 0.010, bet better goalie | 3,362 | 55.6 | 56.5 | -5.44% [-8.48, -2.65] | -2.0, -4.9, -10.0, -3.5, -6.0, -6.5 | -4.40% |
| Any backup, bet over | 4,092 | 50.9 | - | -3.54% [-6.37, -0.48] | +5.3, -3.2, -6.3, -9.0, -4.1, -5.4 | -4.32% |
| Both PDO-10 > 1.02, under / both < 0.98, over | 445 / 426 | 51.9 / 51.8 | - | -0.98% [-9.51, +7.47] / -1.76% [-10.27, +6.80] | mixed | -1.78% / -4.17% |
| Any B2B, bet under | 1,856 | 50.0 | - | -3.21% [-7.53, +1.38] | -14.6, -6.1, +2.8, +5.7, -1.6, -4.3 | -2.84% |

The road B2B fade is the only sub-signal with a positive point estimate that persists across most seasons. It is still not an edge:
- Its OOS CI includes zero.
- It lost in 2018-19 (-0.8%) and was flat in 2019-20 (+0.6%).
- It lost in 2023-24 and 2025-26.
- The cleaner single-condition version (away road-road B2B, bet home) is only +3.08% [-2.13, +8.22] OOS and +1.41% over all seasons.
- It was one of about 16 sub-signal variants examined, so its nominal CI is not multiplicity-adjusted.

Treat it as noise unless a pre-registered forward test says otherwise.

## Season-by-season stability (OOS)

- **Moneyline log-loss difference vs close:** fundamental average is worse in every OOS season (+0.0024 to +0.0058). Residual average by season: -0.0017, -0.0006, +0.0003, +0.0002, +0.0008, -0.0024.
- **Residual average ROI at EV>0:** +6.9%, +4.8%, +2.3%, -7.1%, -6.3%, +3.5%.
- **Residual logistic ROI at EV>0:** +4.4%, +3.5%, -3.8%, -0.9%, -0.9%, +4.4%.
- **Totals residual-average ROI at threshold 0:** +3.0%, -2.5%, -0.9%, -4.1%, -6.1%, -2.6%.

## Capital and cost

$0 live capital, $0 stake, $0 BigQuery, $0 paid APIs. All data came from free public endpoints and downloads. No live P&L. No edits to `src/`.

## Unanswered questions and remaining tests

- **Opening lines and line movement:** only closing prices are available here. A B2B or backup effect could exist at open and be gone by close. Testing that needs timestamped odds history.
- **Confirmed vs actual starters:** goalie features use the actual starter. A timestamped confirmation feed would show whether late goalie news moves the close.
- **Puck line and regulation 3-way markets:** not tested. The 3-way regulation prices found in the ESPN feed could themselves be a separate market to study, but only against regulation outcomes and with correct 3-way devigging.
- **Goalie GSAx:** goalie skill uses save%, not shot-quality-adjusted GSAx. MoneyPuck goalie game logs were not available as a single file (the careers path returned 404).
- **Forward check of the road B2B fade:** only worth doing as a pre-registered paper track. It is not evidence of edge today.
