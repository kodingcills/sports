# NBA 0¢-Maker Player Props Falsification (`KXNBAPTS`, `KXNBAREB`, `KXNBAAST`)

**Verdict: NO-GO.** Across all three 0¢-maker NBA player-prop series (`KXNBAPTS`, `KXNBAREB`, `KXNBAAST`), Kalshi pregame midpoints are well calibrated (ECE 1.63¢ at T-30m, calibration slope 1.056) and strictly beat every walk-forward causal NBA box-score/minutes model we tested. Blending causal LightGBM predictions into the Kalshi logit worsens log loss (`ΔLL = +0.00186` at T-30m, 95% CI `[+0.00087, +0.00297]`). Taker strategies lose `-2.0¢` to `-3.7¢` per contract net of quadratic fees (`0.07·p·(1-p)`). Passive 0¢-maker quoting suffers clear adverse selection on late lineup/minutes shocks (`-28.8¢` per filled YES bid on `>=10¢` drops, `-65.0¢` per filled NO bid on `>=10¢` jumps), and the apparent favorite-longshot bias (FLB) maker edge at T-30m collapses to zero-crossing CIs under strict cross-through fills (`8.5%` fill rate, `+1.83¢ [-5.06¢, +7.17¢]`) on books whose median bid touch is only `$14.25–$18.74`.

- **Script:** `research/nba_props_falsification.py` (offline; reads cached local files in `data/spl90/` and `data/post_kxhigh_pivot/`, writes `data/spl90/results.json`).
- **Cost & safety:** `$0` live capital, `$0` BigQuery, `$0` paid APIs. `126` public Kalshi REST calls (`126` HTTP 200, `0` HTTP 429, min inter-request gap `1.250 s` via cross-process `fcntl.flock`). Zero edits to `src/`; no daemons touched.

## 1. Dataset & Coverage

| Series | Settled markets pulled | Games | Date range (ET) | Median settled volume | Scalar (DNP fair-price) settlements |
|---|---:|---:|---|---:|---:|
| `KXNBAPTS` | 6,000 | 110 | 2026-12-12 – 2026-12-26 | 5,549 | 183 (3.05%) |
| `KXNBAREB` | 6,000 | 102 | 2026-12-13 – 2026-12-26 | 1,281 | 177 (2.95%) |
| `KXNBAAST` | 6,000 | 130 | 2026-12-07 – 2026-12-26 | 1,239 | 176 (2.93%) |
| **Total** | **18,000** | **102 common** | **2026-12-07 – 2026-12-26** | — | **536 (2.98%)** |

- **Game & player matching:** `342 / 342` Kalshi events (`100.0%`) matched to ESPN games. Full 2026–27 ESPN regular-season history pulled (`466` completed games, `2026-10-20` to `2026-12-26`, `12,183` player-game box scores) to give every Dec 2026 test market a strictly causal prior history.
- **1-minute pregame candlestick panel:** Stratified uniform sample of `34 / 102` common games across all `13` game dates (`2026-12-13` – `2026-12-26`), pulling all markets in those games (`5,577` markets; `5,259` / `94.3%` non-empty 1m candles from T-150m to T-1m; `5,259 / 5,259 = 100.0%` player match rate). Valid two-sided quotes: `4,671` at T-2h (`4,608` binary) and `5,132` at T-30m (`5,074` binary).

## 2. Pregame Calibration & Favorite-Longshot Bias

All 95% confidence intervals use game-cluster bootstrap (`2,000` resamples clustered by `espn_event_id`).

| Horizon | Binary N | Log Loss | Brier | ECE | Cal. Slope | Longshots (`<=25¢`) `y - p` | Mid (`25–75¢`) `y - p` | Favorites (`>=75¢`) `y - p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **T-2h** | 4,608 | 0.46938 | 0.15250 | 0.0184 | 1.045 | `-1.39¢ [-2.74, +0.09]` | `-0.22¢ [-2.94, +2.59]` | `+0.13¢ [-2.33, +2.70]` |
| **T-30m** | 5,074 | 0.45959 | 0.14899 | 0.0163 | 1.056 | `-1.50¢ [-2.74, -0.20]` | `+0.43¢ [-2.15, +3.08]` | `+0.95¢ [-1.49, +3.41]` |

- Kalshi sharpens by `-0.00979` log loss between T-2h and T-30m as starting lineups and late injury reports enter prices.
- Mild favorite-longshot bias exists at T-30m (`-1.50¢` on longshots `<=25¢`, consistent across `KXNBAPTS` `-1.39¢`, `KXNBAREB` `-2.05¢`, `KXNBAAST` `-1.10¢`), but it is smaller than the bid-ask spread + quadratic taker fee (`~1.5–2.8¢`).

## 3. Taker EV, Adverse-Selection-Discounted 0¢-Maker EV & Scratch Toxicity

All settlements (including scalar fair-price settlements) are included in execution PnL (`y_payoff = settlement_value_dollars`). Maker fills are evaluated under three models: **Naive** (100% fill at resting quote), **Touch** (subsequent minute before tipoff trades at/through or quotes at/through our resting price — optimistic on queue priority), and **Strict** (price strictly crosses through our resting quote, guaranteeing back-of-queue clearance).

| Strategy (T-30m) | N | Taker EV (net fee) | Naive 0¢-Maker | Touch 0¢-Maker (fill %) | Strict 0¢-Maker (fill %) |
|---|---:|---:|---:|---:|---:|
| Blind YES (contested 10–90¢) | 3,925 | `-2.27¢ [-3.89, -0.61]` | `+0.83¢` | `+0.64¢ [-2.21, +3.64]` (35.9%) | `-1.15¢ [-5.87, +3.98]` (14.4%) |
| Blind NO (contested 10–90¢) | 3,925 | `-2.13¢ [-3.80, -0.47]` | `+0.97¢` | `+0.42¢ [-2.33, +3.02]` (42.5%) | `-0.67¢ [-4.99, +4.00]` (14.7%) |
| FLB Fade Longshots (`3–25¢`, NO) | 1,866 | `+0.01¢ [-1.25, +1.26]` | `+2.65¢` | `+4.05¢ [+1.44, +6.50]` (25.6%) | `+1.83¢ [-5.06, +7.17]` (8.5%) |
| FLB Buy Favorites (`75–97¢`, YES) | 1,030 | `-0.89¢ [-3.28, +1.46]` | `+1.95¢` | `+4.06¢ [+0.45, +7.46]` (19.3%) | `+4.06¢ [-6.45, +12.31]` (6.2%) |

At **T-2h**, blind contested maker EV is `-0.64¢ [-2.95, +1.86]` (YES, touch fill 57.2%, adverse-selection drag `-0.90¢`) and `+0.30¢ [-1.88, +2.32]` (NO, touch fill 61.7%, drag `-0.87¢`), and both FLB strategies have 95% CIs crossing zero under both touch and strict fills.

**Why the T-30m Touch FLB number is a queue-priority illusion:**
- Touch fills assume jumping ahead of 75–266 resting contracts at the ask touch. Under strict cross-through, fill rate collapses to `8.5%` (longshot NO) and `6.2%` (favorite YES), both 95% CIs cross zero (`[-5.06¢, +7.17¢]` and `[-6.45¢, +12.31¢]`), and unconditional EV per posted quote drops to `+0.18¢` on ~`85¢` of locked collateral (and wide-spread `>=3¢` favorite YES quotes lose `-14.83¢`).

**Lineup / injury scratch adverse selection:**
- On contested markets, filled resting YES bids drift against the maker (`mean Δmid = -1.26¢` at T-2h / `-1.24¢` at T-30m) vs unfilled (`+0.69¢` / `+0.14¢`).
- When a late shock drops mid by `>=10¢` between T-30m and tipoff, resting YES bids suffer a **100% fill rate** and lose **`-28.83¢`** per contract. When mid jumps `>=10¢`, filled resting NO bids lose **`-65.00¢`** per contract (`-10.30¢` at T-2h).
- Scalar fair-price settlements (DNP/inactive) represent `~3.0%` of all settled markets (`1.13–1.35%` among actively quoted pregame markets).

## 4. Realistic Dollar Capacity (Dec 27, 1:38 PM ET Pregame Snapshot)

| Series | Open / Contested | Median Spread | Share `>=3¢` | Median Bid Touch (contracts / $) | P75 / P90 Bid Touch ($) | Median Ask Touch (contracts / NO $ collat.) |
|---|---:|---:|---:|---:|---:|---:|
| `KXNBAPTS` | 490 / 420 | 1¢ | 6.9% | 33 / **$15.78** | $40.29 / $81.48 | 185 / $75.28 |
| `KXNBAREB` | 536 / 425 | 1¢ | 8.2% | 26 / **$14.25** | $37.40 / $68.10 | 75 / $36.94 |
| `KXNBAAST` | 402 / 302 | 1¢ | 6.6% | 43 / **$18.74** | $44.63 / $82.82 | 266.5 / $94.05 |

The bid side is paper-thin (`$14–$19` median at the touch; `<$83` even at the 90th percentile). Even a hypothetical `+0.2¢` passive tail edge cannot scale beyond tens of dollars per slate before locking up tens of thousands in NO collateral.

## 5. Walk-Forward Causal Box-Score / Minutes Model vs Kalshi Midpoint

Strictly causal features built only from ESPN games with `game_date_et < target_game_date_et`: season/L5/L10 minutes, minutes std, starter rate, back-to-back & rest days, recent DNP rate, Empirical-Bayes shrunk per-minute PTS/REB/AST/FGA/FTA/3PA rates, causal overdispersion, opponent allowed rates, and home/away.
- **NegBin:** Parametric causal `E[MIN] × shrunk_rate × opp_factor` Negative Binomial tail probability.
- **LightGBM:** Walk-forward expanding-window binary LightGBM trained strictly on prior ESPN games (`date < D`) across all Kalshi thresholds.
- **Blend:** Walk-forward L2-regularized logistic regression on strictly prior Kalshi markets (`date < D`) combining `logit(p_kalshi)` + `logit(p_lgbm) - logit(p_kalshi)`.

| Horizon & Model | N | LL (Kalshi) | LL (Model) | ΔLL (`Model - Kalshi`) & 95% CI | Edge `>=5¢` Taker EV | Edge `>=5¢` AS 0¢-Maker EV |
|---|---:|---:|---:|---:|---:|---:|
| **T-2h NegBin** | 4,608 | 0.46938 | 0.48707 | `+0.01769 [+0.01036, +0.02506]` | `-1.99¢ [-4.46, +0.43]` | `-0.71¢ [-3.35, +1.87]` |
| **T-2h LightGBM** | 4,608 | 0.46938 | 0.48270 | `+0.01332 [+0.00720, +0.01896]` | `-2.84¢ [-5.32, -0.19]` | `-1.42¢ [-4.30, +1.51]` |
| **T-2h Blend** | 4,381 | 0.46822 | 0.47087 | `+0.00265 [+0.00122, +0.00416]` | `-1.68¢ [-4.81, +0.80]` | `-1.09¢ [-7.61, +3.72]` |
| **T-30m NegBin** | 5,074 | 0.45959 | 0.47987 | `+0.02028 [+0.01247, +0.02847]` | `-2.47¢ [-4.63, -0.37]` | `-0.81¢ [-4.05, +2.48]` |
| **T-30m LightGBM** | 5,074 | 0.45959 | 0.47592 | `+0.01633 [+0.01061, +0.02224]` | `-3.15¢ [-5.38, -0.82]` | `-1.27¢ [-5.15, +2.76]` |
| **T-30m Blend** | 4,805 | 0.45930 | 0.46116 | `+0.00186 [+0.00087, +0.00297]` | `-13.29¢` (n=5) | `-10.20¢` (n=5) |

Per-series T-30m LightGBM ΔLL is strictly worse in every single series: `KXNBAPTS +0.02483 [+0.01462, +0.03495]`, `KXNBAREB +0.01634 [+0.00743, +0.02574]`, `KXNBAAST +0.00649 [-0.00327, +0.01559]`. The walk-forward blend is also worse in every series (`+0.00068`, `+0.00300`, `+0.00181`). Every 3¢, 5¢, and 8¢ model-edge trading rule is negative EV under both taker and adverse-selection-discounted 0¢-maker execution.

## 6. Unanswered Questions & Remaining Tests

1. **Real-time lineup/injury-scratch news latency:** This test used static historical box scores and 1-minute candlesticks, not sub-second injury/starting-lineup news feeds. When a star is ruled out 30–90 minutes pre-tip, teammate usage jumps; whether Kalshi lags live news or sharp sportsbooks long enough to overcome the `~1.5–1.75¢` taker fee and `$15–$85` touch depth is untested.
2. **Cross-book sharp-sportsbook lead-lag:** Testing whether Pinnacle/Circa/DraftKings alt-line moves lead Kalshi NBA props by seconds requires synchronized live L2 WS + external odds tape, not historical 1-minute candles.
3. **True L2 queue-priority simulation for passive tail FLB:** Our 1-minute candle strict cross-through test already showed zero-crossing CIs and tiny capacity, so building an L2 NBA prop recorder is low-ROI compared to deeper 0¢-maker series.
