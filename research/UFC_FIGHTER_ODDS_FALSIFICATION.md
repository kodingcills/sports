# UFC Fighter-Elo, Age-Cliff, Reach & Strike-Differential Model vs Closing Moneylines (2013-2026)

**Verdict: NO-GO.** On 2,942 out-of-sample decided UFC fights with closing odds (2021 through Oct 10, 2026; 247 events), strictly causal fighter Elo, age-cliff, reach/height/stance, layoff and rolling strike/takedown features do not beat the closing moneyline, and no standalone sub-signal makes money at the consensus closing price.

- Pure fundamental models are far worse than the close: log-loss +0.048 to +0.058 vs close, with every CI above zero. They lose 9.4% to 11.4% flat-stake at the consensus close at every EV threshold, and 77-88% of their bets are on underdogs.
- Market-residual models (`logit(P_close) + features`) only tie the close: log-loss difference +0.0011 to +0.0028, every CI spans zero. At the consensus close their ROI is -1.8% to +2.2% across EV thresholds 0-6%, and no CI is above zero.
- At the best price in the BestFightOdds closing range (a cross-book line-shop price, the same kind of "Max" price that turned out to be an artifact in the soccer work), residual models show +1.8% to +4.4%, but every CI still spans zero, and at the worst price in the range they are mostly negative.
- Age cliff (back the <32 fighter vs a 35+ opponent): +0.29% [-6.21, +6.39] OOS. Reach >= 10 cm: -4.50%. Long layoff (>365 days) fade: -3.70%. Underdogs at +100 to +250: -8.51% [-13.89, -3.14]. Underdogs above +250: -26.22% [-38.23, -13.70]. None has an OOS CI above zero.

$0 live capital, $0 BigQuery, $0 paid APIs. Offline backtest only. Script: `research/ufc_fighter_odds_falsification.py`. Cached data and outputs: `data/spl111/` (gitignored).

## Data

- **Fights, fighter attributes, fight stats and odds:** `nlbair/ufc-data` (`data/ufc_all_fights_wide.csv`, v0.1.1), a free public GitHub dataset built from ufcstats.com and BestFightOdds. It covers 6,743 UFC fights from 2013-02-16 through 2026-10-10. For each fighter it gives age on the event date, height, reach and stance. It also has whole-fight significant strikes, takedowns, submission attempts and knockdowns, which are used only to build rolling stats from *prior* fights. Odds are the BestFightOdds opening line and the closing line *range* across books (`close_low` = worst price for the bettor, `close_high` = best price).
- **Elo / record warm-up before 2013:** TidyTuesday 2026-07-07 `ufc_fights.csv` (ufcstats), 2,171 fights from 1994 to 2013-02-15. Results only.
- **Cross-check:** the `ufc-master.csv` mirror (`shortlikeafox/ultimate_ufc_dataset`, 7,177 fights, 2010-03-21 to 2026-03-28). 5,911 fights matched on fighter pair and date (within 2 days). Winners agree on 99.97% of 5,891 decided matched fights. The master's `R_odds` is closest to the midpoint of the nlbair closing range: mean absolute implied-probability difference 0.0105, vs 0.0122 for `close_high`, 0.0156 for `close_low` and 0.0661 for the open. So the midpoint of the closing range is the consensus close, and `close_high` is a best-of-books price.
- **ESPN MMA API:** checked for 2026. Its scoreboard has no odds, and the core odds endpoint is empty for completed 2026 events (April-October). It only lists DraftKings odds for upcoming cards, so it was not used.
- **Why not `ufc-master.csv` alone:** it stops at 2026-03-28 and is missing odds for 82 fights in 2023 and 129 in 2024. nlbair has odds for 99%+ of fights in every year through 2026-10-10.

### Odds and sign checks

- The primary fighter (`f1`) in nlbair is chosen at random, so there is no red/blue corner convention to get wrong. `f1` wins 56.7% OOS, and its mean devigged probability is 54.9%.
- Midpoint closing implied probabilities sum to a median of 1.041 (minimum above 1.02, 0% below 1.0). The best-price pair sums to a median of 1.019, and 9.8% of best-price pairs sum to below 1.0. That confirms `close_high` mixes books.
- Market calibration OOS: closing favorites win 68.5% vs a mean devigged favorite probability of 67.3%. Closing log-loss is 0.5935, vs 0.6177 for the devigged opening line, so the close is the sharper benchmark.
- Excluded: 125 draws, no contests and overturned results, plus 38 decided fights without odds.
- **Prices used:** the consensus close is the average decimal price of `close_low` and `close_high`, power-devigged for the market probability. Every ROI is also reported at the worst price (`close_low`) and the best price (`close_high`).

### Coverage (decided fights with closing odds)

| Year | All fights | With odds | Decided + odds | Events |
|---|---|---|---|---|
| 2013 | 353 | 353 | 344 | 30 |
| 2014 | 503 | 502 | 493 | 46 |
| 2015 | 473 | 473 | 464 | 41 |
| 2016 | 493 | 493 | 483 | 41 |
| 2017 | 457 | 455 | 444 | 39 |
| 2018 | 474 | 473 | 468 | 39 |
| 2019 | 516 | 510 | 500 | 42 |
| 2020 | 456 | 454 | 442 | 41 |
| 2021 | 509 | 506 | 494 | 43 |
| 2022 | 511 | 507 | 502 | 42 |
| 2023 | 520 | 513 | 497 | 43 |
| 2024 | 517 | 516 | 512 | 42 |
| 2025 | 520 | 509 | 502 | 42 |
| 2026 (to Oct 10) | 441 | 441 | 435 | 35 |
| **Total** | **6,743** | **6,705** | **6,580** | **561** |
| **OOS 2021-2026** | | | **2,942** | **247** |

## Features (strictly causal)

Every feature is snapshotted before the event date. All fights on the same date are snapshotted before any result from that date is added. No precomputed rolling column from any CSV is used. A check that each fighter's prior-fight count never decreases over time passed for every fighter. Two fighters named Bruno Silva are kept separate by ufcstats ID.

- **Strength:** overall Elo (K=32) and finish-weighted Elo (K=40 after a finish, 24 otherwise), both started at 1500 and warmed up on 1994-2013 fights. Also prior UFC fights, shrunk win rate, and current win/loss streak.
- **Layoff:** days since the previous UFC fight (debuts imputed at 365), plus a >365-day flag.
- **Age and body:** age on the event date, age difference, squared-age difference, an `age >= 35` flag, and the age-cliff flag (35+ vs an opponent under 32). Also reach difference (height used when reach is missing), height difference, southpaw vs orthodox, and switch stance.
- **Skill/style, from prior fights only:** significant strikes landed and absorbed per minute, strike differential per minute, takedown accuracy and defense (Beta-shrunk), takedowns per 15 min, submission attempts per 15 min, knockdowns per 15 min, and finish and KO share of wins.
- OOS, the Elo difference correlates 0.29 with the closing logit, finish-weighted Elo 0.33, win rate 0.51 and strike differential 0.36. The fighter with higher Elo wins only 55.9% of OOS fights, vs 68.5% for the closing favorite.

## Models

Yearly expanding walk-forward. Each OOS year 2021-2026 is predicted by models trained on 2013 through the previous year. Training rows are mirrored (sides swapped, antisymmetric features negated) so the models cannot learn a side bias, and predictions are symmetrized the same way.

- **Pure fundamental:** L2 logistic regression (numpy/scipy) and native `lightgbm.train` (300 rounds, 7 leaves, min 60 per leaf), plus their average. `scikit-learn` is not used.
- **Market-residual:** offset logistic and LightGBM with the closing logit as offset / `init_score`, plus their average.
- **Scoring:** event-clustered bootstrap, 2,000 resamples. Flat 1-unit stakes.

## Results: models (OOS 2,942 fights, market log-loss 0.59347)

| Model | Log-loss | Diff vs close [95% CI] | EV>0 bets | ROI at consensus close [95% CI] | ROI at worst price | ROI at best price |
|---|---|---|---|---|---|---|
| Fundamental logistic | 0.65099 | +0.05752 [+0.04613, +0.06849] | 2,643 | -9.44% [-14.42, -4.41] | -15.25% | -3.64% |
| Fundamental LightGBM | 0.64175 | +0.04828 [+0.03756, +0.05838] | 2,600 | -10.34% [-15.10, -5.27] | -15.40% | -5.19% |
| Fundamental average | 0.64181 | +0.04834 [+0.03754, +0.05833] | 2,583 | -9.56% [-14.65, -4.20] | -15.10% | -4.70% |
| Residual logistic | 0.59623 | +0.00276 [-0.00161, +0.00709] | 2,012 | +0.06% [-3.93, +4.09] | -5.27% [-9.84, -0.56] | +3.26% [-0.55, +7.13] |
| Residual LightGBM | 0.59516 | +0.00169 [-0.00261, +0.00598] | 2,042 | -0.23% [-4.23, +3.74] | -3.13% [-7.69, +1.36] | +3.49% [-0.35, +7.39] |
| Residual average | 0.59453 | +0.00106 [-0.00286, +0.00495] | 1,963 | -0.01% [-4.25, +4.00] | -2.92% [-7.55, +1.97] | +2.96% [-0.86, +6.79] |

Residual average ROI at the consensus close by EV threshold: EV>0 -0.01% (1,963 bets), EV>2% -1.01% [-5.69, +3.76] (1,487), EV>4% -1.76% [-7.57, +4.05] (1,089), EV>6% +2.23% [-5.01, +9.57] (793). The residual logistic at EV>6% is +1.24% [-5.50, +7.83], and residual LightGBM is -0.37% [-6.98, +6.20]. Every fundamental threshold loses 9-11% at the consensus close, with the CI entirely below zero.

Baselines at the consensus close: always favorite -0.96% [-3.42, +1.55]; always underdog -13.19% [-18.11, -8.07].

### Year by year (EV>0, consensus close)

| Year | Fights | Residual avg log-loss diff | Residual avg bets | Residual avg ROI | Fundamental avg log-loss diff | Fundamental avg ROI |
|---|---|---|---|---|---|---|
| 2021 | 494 | -0.0023 | 354 | -1.7% | +0.0395 | -7.1% |
| 2022 | 502 | +0.0006 | 362 | +1.8% | +0.0414 | -8.7% |
| 2023 | 497 | +0.0038 | 346 | +0.4% | +0.0461 | -5.6% |
| 2024 | 512 | +0.0065 | 326 | -8.6% | +0.0673 | -13.8% |
| 2025 | 502 | +0.0004 | 320 | +3.5% | +0.0488 | -10.5% |
| 2026 | 435 | -0.0033 | 255 | +5.8% | +0.0461 | -11.7% |

The residual model is slightly better than the close in 2021 and 2026 and worse in 2022-2025. Its ROI flips sign from year to year, which is noise around zero, not a stable edge.

## Standalone sub-signals (OOS, consensus close)

| Signal | OOS bets | OOS win rate | Mean devigged prob | OOS ROI [95% CI] | 2014-2020 ROI [95% CI] | OOS worst / best price |
|---|---|---|---|---|---|---|
| Age cliff: back <32 vs 35+ | 593 | 67.8% | 65.0% | +0.29% [-6.21, +6.39] | +3.68% [-4.45, +11.36] | -2.65% / +3.22% |
| Age cliff: back 35+ vs <32 | 593 | 32.2% | 35.0% | -17.51% [-28.78, -5.15] | -13.19% [-24.50, -1.21] | -22.24% / -12.78% |
| Back younger fighter (age gap >= 3y) | 1,679 | 62.7% | 60.4% | -0.90% [-5.40, +3.88] | +1.34% [-3.39, +5.70] | -4.08% / +2.29% |
| Reach advantage >= 10 cm | 795 | 54.0% | 52.3% | -4.50% [-11.79, +2.90] | +0.49% [-6.21, +7.10] | -8.15% / -0.85% |
| Reach advantage >= 15 cm | 269 | 58.4% | 53.5% | +2.13% [-10.17, +15.40] | +5.36% [-5.79, +17.42] | -1.24% / +5.51% |
| Reach advantage >= 10 cm and underdog | 366 | 33.3% | 33.6% | -12.02% [-25.54, +1.57] | +4.56% [-8.87, +17.79] | -16.86% / -7.18% |
| Southpaw vs orthodox | 757 | 53.0% | 51.9% | -4.90% [-11.76, +2.06] | -2.89% [-9.80, +4.04] | -8.68% / -1.11% |
| Long layoff (>365d) fade: back the opponent | 565 | 55.9% | 55.9% | -3.70% [-11.89, +4.59] | +2.54% [-6.49, +11.52] | -7.20% / -0.21% |
| Long layoff (>365d): back the rusty fighter | 565 | 44.1% | 44.1% | -8.33% [-17.59, +2.11] | -9.01% [-20.21, +2.34] | -12.45% / -4.20% |
| Back higher-Elo fighter | 2,860 | 56.1% | 56.3% | -6.01% [-9.22, -2.59] | -3.80% [-7.28, -0.26] | -9.34% / -2.69% |

Age cliff by OOS year (back the younger fighter): 2021 +2.9%, 2022 +6.8%, 2023 +5.3%, 2024 -11.9%, 2025 -0.3%, 2026 +0.5%. Younger fighters in cliff matchups win a bit more often than the close implies (67.8% vs 65.0%), but not by enough to beat the vig, and the effect disappeared after 2023.

### Favorite / underdog calibration by consensus closing odds (flat bet on that side)

| Bucket | OOS bets | Win rate | Mean devigged prob | OOS ROI [95% CI] | 2014-2020 ROI [95% CI] |
|---|---|---|---|---|---|
| Heavy favorite (<= -300) | 831 | 82.8% | 80.8% | +0.54% [-2.92, +3.51] | +0.08% [-3.35, +3.49] |
| Favorite -300 to -150 | 1,481 | 66.6% | 65.3% | -0.76% [-4.42, +2.66] | -6.35% [-9.70, -2.98] |
| Favorite -150 to -100 | 792 | 52.7% | 53.1% | -4.68% [-8.94, -0.06] | -4.88% [-8.93, -0.93] |
| Underdog +100 to +250 | 2,014 | 36.0% | 36.8% | -8.51% [-13.89, -3.14] | -0.08% [-4.76, +5.08] |
| Underdog > +250 | 766 | 16.4% | 18.6% | -26.22% [-38.23, -13.70] | -17.24% [-30.46, -3.44] |
| All favorites | 3,104 | 67.4% | 66.3% | -1.41% [-3.56, +0.81] | -4.37% [-6.60, -2.37] |
| All underdogs | 2,780 | 30.6% | 31.8% | -13.39% [-18.38, -8.24] | -4.71% [-9.82, +0.78] |

There is no live-underdog edge. OOS, underdogs are *overpriced*: +100 to +250 underdogs won 36.0% vs 36.8% implied, and underdogs above +250 won 16.4% vs 18.6%. Both buckets lost in every OOS year (for example +250+: -38.8%, -20.9%, -30.9%, -26.8%, -25.5%, -19.0%). If anything, the favorite-longshot bias runs toward favorites, and heavy favorites roughly break even after the vig (+0.54%, CI spans zero).

## Critical notes

- The closing price here is a range across books, not one book's close. The consensus midpoint tracks the `ufc-master.csv` odds closely, but a real bettor gets one book's price. The worst-price column is the conservative bound, and it is negative for every residual model at EV>0.
- Positive best-price ROIs (+3% to +4%) are line-shopping results, not model edge. Even there, no CI clears zero.
- Elo is weak in MMA because careers are short (median 6 prior UFC fights OOS) and fighters enter from other promotions. A record from outside the UFC is not in this data. That caps how good a pure fundamental model can be, but the residual models already include Elo and still add nothing to the close.
- Layoff is measured from the previous *UFC* fight only. Fights in other promotions during a layoff are not counted.

## Unanswered questions

- Opening-to-close line movement: the opening line is in the data (open log-loss 0.6177 vs close 0.5935) but was not tested as a betting signal, for example steam or reverse line movement, or betting the open at the open price.
- Single-book closing prices (for example Pinnacle alone) instead of the BestFightOdds range.
- Method-of-victory, round and totals props (`r_dec_odds` etc. in `ufc-master.csv`), and pre-UFC records from other promotions.
- Late-2026 fights after Oct 10, 2026.
