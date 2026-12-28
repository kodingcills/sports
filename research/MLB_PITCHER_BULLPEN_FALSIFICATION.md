# MLB Starting Pitcher, Bullpen Fatigue & Park Factor vs Closing Moneylines & Totals (2018-2026)

**Verdict: NO-GO.** Across 14,577 out-of-sample regular-season games (2021-2026), causal starting-pitcher, bullpen-fatigue, team-offense and park-factor features do not beat the closing moneyline or the closing total in a way that makes money. Pure fundamental models are clearly worse than the close on both markets. Market-residual moneyline models tie the close on log-loss, and no EV threshold has a 95% CI above zero. Market-residual totals models do post a lower RMSE than the closing total (-0.025 runs, CI below zero), but that gain is a constant upward shift of about +0.45 runs that corrects the mean (the closing total tracks the median of a right-skewed run distribution). It is not game-level skill: the models bet the over on 99%+ of games and lose about 5%. Every standalone sub-signal (bullpen-fatigue fades, ace vs back-end mismatches, high/low park-factor totals) loses money out of sample.

$0 live capital, $0 BigQuery, $0 paid APIs. Offline backtest only. Script: `research/mlb_pitcher_bullpen_falsification.py`. Cached data: `data/spl107/` (gitignored).

## Data

- **Results, starters, bullpen lines:** Retrosheet box-score files for 2018-2026 from the Chadwick Bureau GitHub mirror (`seasons/YYYY/YYYY.EBA|EBN|EBE`). These give the starting pitcher, every pitcher's line (outs, ER, R, K, BB, HBP, HR, BF), the park, and doubleheader numbers. Scores come from runs allowed by each side's pitchers.
- **Schedule / designation:** MLB Stats API schedule (`statsapi.mlb.com/api/v1/schedule`, regular season, Final or Completed Early). It supplies official dates, UTC start times, the official home/away designation, doubleheaders and probable pitchers. Suspended games that appear twice were de-duplicated by gamePk.
- **Closing odds:** ESPN's public odds API (`sports.core.api.espn.com/.../events/{id}/competitions/{id}/odds`), with event ids from ESPN scoreboards.
  - 2018-2023: the median across the listed sportsbooks (7-12 books per game: Bet365, Caesars, DraftKings, MGM, Unibet, Westgate, Wynn and others). "Live Odds" providers, teamrankings, consensus, numberfire and Holland Casino are excluded.
  - 2024-2026: ESPN's explicit `close` moneyline, total and over/under prices. These seasons are mostly a single book (ESPN BET in 2024-25, DraftKings in 2026).
  - Moneylines are converted to decimal odds, the median is taken in decimal space, and the result is converted back. The total is the median line, and over/under prices are the median among books quoting that line.
- **Rejected source:** the GitHub mirror `flancast90/sportsbookreview-scraper` `data/mlb_archive_10Y.json` (SBR, 2011-2021). Its team/score pairing is scrambled: matching on date + teams + scores against Retrosheet gives 0 exact matches in 2018-2021, and shifting rows by ±1 does not repair it. It was not used. sportsbookreviewsonline.com itself now returns an HTML landing page instead of the xlsx files.
- **Matching:** Stats API to ESPN by home/away and nearest start time, with score agreement required. Retrosheet to Stats API by official date, unordered team pair and scores. 20,333 Retrosheet regular-season games matched. **0 score mismatches** between Stats API and Retrosheet after alignment. In 30 relocated 2020-2021 games, Retrosheet's home designation (venue) differs from the official designation. Those games were flipped to the official/betting designation, and the scores agree.
- **Odds validation:**
  - Devigged ESPN closing home probability vs the independent OddsPortal-derived Hugging Face dataset `Oronto/baseball-stats-cleaned_oddsportal_mlb` (2018-2024): correlation 0.992-0.999 by season, mean absolute difference 0.003-0.007. Log-loss is essentially identical (e.g. 2018: 0.6667 vs 0.6671; 2024: 0.6738 vs 0.6737). So the ESPN listed prices behave like closing prices.
  - Mean devigged P(home) is 0.5338 vs an actual home win rate of 0.5312. Closing-favorite win rate is 58.5%. Market log-loss over all games is 0.6712.
  - Correlation of closing total with total runs is 0.211.

| Season | Games | Close ML | Close total | Median books | Median ML overround | Home win % |
|---|---|---|---|---|---|---|
| 2018 | 2,429 | 2,261 | 2,266 | 7 | 2.9% | 52.8% |
| 2019 | 2,429 | 2,414 | 2,414 | 7 | 2.8% | 52.9% |
| 2020 | 898 | 889 | 889 | 8 | 3.0% | 55.0% |
| 2021 | 2,429 | 2,414 | 2,414 | 12 | 3.7% | 53.8% |
| 2022 | 2,430 | 2,424 | 2,424 | 12 | 4.1% | 53.3% |
| 2023 | 2,430 | 2,429 | 2,428 | 11 | 4.2% | 52.1% |
| 2024 | 2,429 | 2,406 | 2,406 | 1 | 4.3% | 52.2% |
| 2025 | 2,430 | 2,430 | 2,428 | 1 | 4.3% | 54.3% |
| 2026 | 2,429 | 2,429 | 2,429 | 1 | 4.6% | 52.9% |
| **Total** | **20,333** | **20,096** | **20,098** | | | |

- **OOS:** 14,577 games (2021-2026, six seasons): 14,532 with a closing moneyline and 14,529 with a closing total. 2018-2020 are training/validation only.

## Features (strictly causal)

All games on a date are snapshotted before any game on that date updates state. That means game 2 of a doubleheader never sees game 1. Check: across 346 doubleheader pairs, the team, bullpen and park features of game 2 are identical to game 1. Only the starting-pitcher features differ, because the starters differ.

- **Starting pitcher** (actual starter from the box score; by the close the starter is known): season-to-date ERA, RA9, FIP-proxy ((13HR + 3(BB+HBP) - 2K)/IP + constant), K%, BB%, WHIP, each shrunk toward a prior. The prior is the pitcher's previous-season line shrunk to league average (20 IP prior). Also rolling last-10-start RA9 and FIP, previous-season RA9/FIP, starts to date, IP per start, days rest since the prior start (capped at 15), and a short-rest flag.
- **Bullpen fatigue:** relief innings (outs/3 by non-starting pitchers) over the prior 1, 3 and 5 calendar days, plus bullpen RA9 over the last 30 team games.
- **Team offense/defense:** season-to-date runs scored and allowed per game (shrunk toward the prior season), last-30-game runs scored/allowed, home/away split runs scored, season-to-date win% (shrunk), team rest days.
- **Park factor:** rolling ratio of total runs at the park to the league mean for that season, over the last 240 games at the park, shrunk toward 1.0 (60-game prior).
- **Context:** doubleheader flag and game-2-of-doubleheader flag.
- **Sanity:** the starting-pitcher FIP difference correlates -0.56 with the market logit, and the win% difference correlates 0.73. Park factor correlates 0.59 with the closing total but only 0.13 with actual total runs. Mean bullpen IP over the prior 3 days is 9.7. 26% of team-games have >= 12 bullpen IP in the prior 3 days, and 7.5% have >= 15.

## Models

Monthly walk-forward. For each OOS season and month, models are trained on all earlier games back to 2018. Hyperparameters are chosen on the previous completed season.
- **Moneylines:** ridge-penalized logistic regression (numpy/scipy) and native `lightgbm.train` (binary). Each is run as pure fundamental, and as market-residual with offset `logit(P_close)` (power-devigged). Averages of the two are also scored.
- **Totals:** ridge and LightGBM regression. Pure fundamental models predict total runs. Market-residual models predict `total_runs - close_total` and receive the closing total as a feature. Predictions are turned back into a total by adding the closing total.
- **Betting:**
  - Moneylines: flat 1 unit on a side when model EV at the actual closing price exceeds 0%, 1%, 2%, 3% or 5%.
  - Totals: flat 1 unit on over/under when |predicted total - close| >= 0, 0.25, 0.5, 0.75 or 1.0 runs, at the listed closing over/under price (-110 if missing). Pushes return the stake.
- **CIs:** date-clustered bootstrap, 2,000 resamples.

## Moneylines: accuracy vs the close (OOS, n = 14,532)

| Model | Log-loss | Market log-loss | Diff (model - market) [95% CI] | Accuracy | By season diff 2021..2026 |
|---|---|---|---|---|---|
| Fundamental logit | 0.67790 | 0.67345 | +0.00445 [+0.00298, +0.00597] | 56.7% vs 58.0% | +0.0048, +0.0069, +0.0028, +0.0044, +0.0029, +0.0049 |
| Fundamental LightGBM | 0.67960 | 0.67345 | +0.00616 [+0.00444, +0.00785] | 56.6% | all positive |
| Fundamental average | 0.67838 | 0.67345 | +0.00494 [+0.00344, +0.00659] | 56.8% | all positive |
| Residual logit | 0.67371 | 0.67345 | +0.00026 [-0.00028, +0.00075] | 57.8% | +0.0003, +0.0002, +0.0002, +0.0004, -0.0008, +0.0014 |
| Residual LightGBM | 0.67377 | 0.67345 | +0.00033 [+0.00001, +0.00067] | 57.8% | +0.0012, +0.0002, +0.0005, +0.0002, 0.0000, -0.0001 |
| Residual average | 0.67363 | 0.67345 | +0.00018 [-0.00019, +0.00055] | 57.8% | +0.0006, +0.0001, +0.0003, +0.0002, -0.0005, +0.0005 |

The fundamental models are significantly worse than the close in every OOS season. The residual models tie the close. The residual LightGBM models stopped after 1-13 rounds, and the residual logits picked the strongest penalty, so the fitted adjustment to the market is tiny (mean |p_model - p_market| = 0.013).

## Moneylines: flat-stake ROI at closing prices (OOS)

| Model | EV > 0% | EV > 1% | EV > 2% | EV > 3% | EV > 5% |
|---|---|---|---|---|---|
| Fundamental logit | 9,584 bets, -4.26% [-6.48, -2.08] | -4.47% | -5.05% | -5.29% | -5.66% |
| Fundamental LightGBM | 10,128 bets, -5.60% [-7.72, -3.39] | -5.03% | -4.91% | -4.83% | -5.13% |
| Fundamental average | 9,721 bets, -4.42% [-6.66, -2.16] | -4.46% | -4.72% | -4.88% | -5.58% |
| Residual logit | 2,865 bets, -0.60% [-3.96, +2.76] | 1,635 bets, **+4.47% [-0.37, +9.18]** | 936 bets, -1.11% [-7.53, +5.08] | 564 bets, +2.88% [-5.21, +11.01] | 225 bets, +6.91% [-6.90, +20.87] |
| Residual LightGBM | 1,253 bets, -6.92% [-12.32, -1.61] | 498 bets, -5.43% | 175 bets, -4.08% | 59 bets, +11.75% [-17.14, +40.20] | 4 bets |
| Residual average | 1,413 bets, +0.08% [-5.06, +5.06] | 643 bets, +2.26% [-5.23, +10.11] | 286 bets, +3.23% | 137 bets, +4.24% | 25 bets, -19.36% |

Baselines: always home -3.88%, always away -3.85%, always favorite -4.06%, always underdog -3.68%.

The one positive-looking slice is residual logit at EV > 1%: +4.47%, with the CI just touching zero. Season by season it went +5.9% (476 bets), +3.0% (247), +8.6% (187), **-3.0% (149)**, +8.8% (152), +2.9% (424). It is not confirmed:
- The same model's log-loss is not better than the close (+0.00026).
- The neighbouring thresholds are -0.60% (EV > 0) and -1.11% (EV > 2).
- The LightGBM residual at EV > 1% is -5.43%, and the average is +2.26% with a CI spanning zero.
- It is one of 30 model/threshold combinations.

Treat it as noise unless a pre-registered forward test says otherwise.

## Totals: RMSE vs closing total (OOS, n = 14,529)

| Model | RMSE | Market RMSE | Diff [95% CI] | Corr(model - close, runs - close) |
|---|---|---|---|---|
| Fundamental ridge | 4.4438 | 4.4273 | +0.0164 [+0.0019, +0.0316] | 0.023 |
| Fundamental LightGBM | 4.4485 | 4.4273 | +0.0212 [+0.0062, +0.0365] | 0.024 |
| Fundamental average | 4.4432 | 4.4273 | +0.0159 [+0.0016, +0.0318] | 0.024 |
| Residual ridge | 4.4047 | 4.4273 | -0.0226 [-0.0311, -0.0142] | 0.013 |
| Residual LightGBM | 4.4020 | 4.4273 | -0.0253 [-0.0329, -0.0178] | 0.017 |
| Residual average | 4.4025 | 4.4273 | -0.0249 [-0.0323, -0.0168] | 0.016 |

**Why the residual RMSE "win" is not an edge:** total runs are right-skewed. In every season the mean of (runs - close) is +0.33 to +0.56, while the over rate excluding pushes is 48.4-50.5%. The closing total sits near the median, not the mean. The residual models learn a nearly constant +0.49 (ridge) / +0.46 (LightGBM) run shift: 99.0% / 99.7% of predictions are above the close. A plain "closing total + average prior-season bias" benchmark matches them. For example, in 2026 it gets RMSE 4.4101 vs 4.4091 for residual ridge, and in 2021 4.4223 vs 4.4249. The correlation between the predicted edge and the actual market residual is only 0.01-0.02.

## Totals: flat-stake ROI (OOS, listed closing over/under prices)

| Model | thr 0 | thr 0.25 | thr 0.5 | thr 0.75 | thr 1.0 |
|---|---|---|---|---|---|
| Fundamental ridge | -5.16% [-6.72, -3.59] | -4.98% | -5.68% | -5.01% | -4.09% [-7.12, -1.22] |
| Fundamental LightGBM | -4.06% [-5.55, -2.48] | -4.69% | -5.06% | -4.75% | -4.41% |
| Fundamental average | -4.43% [-5.92, -3.02] | -5.01% | -4.92% | -4.63% | -3.75% |
| Residual ridge | -5.44% [-7.08, -3.89] (14,424 of 14,529 bets on over) | -4.97% | -5.61% | -4.08% | -4.02% (182 bets) |
| Residual LightGBM | -5.34% [-6.81, -3.75] | -5.29% | -4.58% | -16.26% (38 bets) | - |
| Residual average | -5.39% [-6.95, -3.90] | -5.18% | -4.61% [-7.06, -2.19] | -6.11% (365 bets) | +25.9% (7 bets) |

At flat -110 the picture is the same (e.g. residual average thr 0: -5.47%). Baselines: always over -5.35%, always under -3.29%, push rate 3.0%. Residual-average thr 0.5 by season: -0.5%, -4.4%, -7.7%, -6.4%, -11.3%, -0.5%.

## Standalone sub-signals

| Signal | OOS 2021-2026 | 95% CI | All 2018-2026 | OOS by season 2021..2026 |
|---|---|---|---|---|
| Fade team whose opponent bullpen threw >= 12 IP in prior 3 days (ML) | 4,643 bets, -5.30% | [-8.11, -2.35] | -4.62% | -7.4, +0.5, -8.8, -3.2, -7.4, -5.5 |
| Same, >= 15 IP | 1,520 bets, -2.71% | [-7.69, +2.03] | -3.37% | -2.0, -8.1, -0.1, +3.8, +1.2, -8.5 |
| Bullpen IP (3d) differential >= 6, bet fresher bullpen (ML) | 1,722 bets, -5.61% | [-10.34, -0.75] | -4.60% | -1.0, -8.6, -9.1, -3.9, -7.0, -4.7 |
| Opponent bullpen >= 6 IP previous day, fade (ML) | 2,035 bets, -8.34% | [-12.30, -4.16] | -7.34% | -13.8, -8.3, -9.0, -5.9, -2.8, -8.9 |
| Any bullpen >= 12 IP in prior 3 days, bet over | 5,719 bets, -5.67% | [-7.94, -3.24] | -5.28% | -6.8, -6.3, -4.3, -3.3, -10.7, -2.9 |
| Any bullpen >= 15 IP in prior 3 days, bet over | 1,611 bets, -8.20% | [-12.73, -3.49] | -6.41% | -12.0, +0.5, -10.7, -4.0, -11.4, -10.6 |
| Ace vs back-end (top/bottom 25% shrunk FIP blend, thresholds from prior seasons), bet ace ML | 1,932 bets, -6.03% | [-9.77, -2.33] | -4.96% | -6.5, -1.0, -10.7, -0.7, -9.7, -9.8 |
| Ace vs back-end (15%) | 781 bets, -4.14% | [-9.44, +1.26] | -3.71% | -9.9, -4.5, -14.6, +14.2, -0.5, -0.3 |
| Better starter, top-quartile FIP gap, bet that team ML | 3,634 bets, -3.89% | [-6.55, -1.21] | -4.69% | -3.1, -2.4, -7.8, +1.7, -8.3, -3.7 |
| High park factor >= 1.05, bet over | 1,988 bets, -7.03% | [-11.16, -3.08] | -6.24% | -5.8, -9.1, -9.5, -11.5, -8.8, +3.6 |
| High park factor >= 1.10, bet over | 818 bets, -8.57% | [-15.20, -2.13] | -7.32% | -26.0, -4.9, -10.6, -6.8, -7.0, +2.1 |
| Low park factor <= 0.95, bet under | 3,146 bets, -2.71% | [-6.01, +0.68] | -4.27% | +0.5, -5.0, +0.1, -4.3, +0.1, -9.1 |
| Low park factor <= 0.92, bet under | 1,074 bets, -4.68% | [-10.08, +0.40] | -7.02% | +0.9, -11.8, +2.0, +1.7, -5.9, -18.5 |

The ace-vs-back-end bets win 57.9% (25% cut) but the market already prices those aces at 60.0%, so the bets lose. The market prices bullpen fatigue and park too: the fade sides' market-expected win rates are close to or above their actual win rates.

## Verdict

**NO-GO** for MLB closing moneylines and totals using public starting-pitcher, bullpen-fatigue, team-form and park-factor features. Nothing clears zero with a 95% CI out of sample. The totals RMSE improvement is a mean-vs-median artifact and loses money when bet.

## Unanswered questions / remaining tests

- **Opening lines and line movement:** only teamrankings line-movement histories exist on ESPN, and only through 2023. Whether pitcher/bullpen information is exploitable at the open, or via stale early lines after late starter changes, is untested.
- **Lineup-card information:** confirmed lineups, late scratches and opener/bullpen games are not modeled. The actual starter is used, which is known by the close.
- **Pitch counts and leverage:** bullpen fatigue is measured in relief innings. Pitch counts, back-to-back relief appearances and high-leverage reliever availability are not in the Retrosheet box files used here.
- **Other markets:** run line (+/-1.5), first-5-innings moneylines/totals (more starter-driven), and team totals were not tested.
- **Single-book 2024-2026 closes:** these are ESPN BET/DraftKings closes with a wider margin (4.3-4.6%). Best-price shopping across books is not testable for those seasons from this source.
- **Weather/umpire:** temperature is in the Retrosheet files but was not used. Weather and umpire data could matter for totals, but the closing total already prices park (correlation 0.59).
