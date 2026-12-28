# Audit of the NCAAB power-conference 3PT-luck fade and the residual-ridge |edge| >= 1 pocket

**Verdict: NO-GO on both pockets as betting edges.**

- **Power net 3PT-luck fade: NO-GO.** The +8.1% reproduces exactly, the relationship is monotone in the tails, and the fade beats the opening line. It still fails the audit on three counts. (1) It does not survive multiple-testing correction for profitability: one-sided bootstrap p = 0.0105, Holm = 0.41 and BH q = 0.41 across the 39 testable sub-signals from 9ff3405. (2) It is concentrated in slices that were not pre-specified: multi-book years, January-April, conference games, non-neutral sites. (3) It has decayed in the single-book era (+4.5%, CI spans zero) and is negative in 2026-27 so far (-7.8% on 29 bets). The mechanism is also not "recent shooting luck". Fading true short-window luck (last 3/5/8/10 games vs the team's own baseline) loses or breaks even. What works is the season-to-date 3P% gap vs the league, and it comes mostly from the opponent-3P%-allowed side.
- **Spread residual ridge |edge| >= 1: NO-GO.** OOS +3.3% [-0.5, +7.1], pre-OOS -1.6%, 2026-27 -1.8%, single-book era +1.2%. Its largest driver is the same season-to-date 3PT measure. Removing the two 3PT features cuts the OOS ROI to +1.4% on 909 bets, and the bets where 3PT luck dominates return only +0.7%. Its positive CLV vs the open is largely mechanical, because the model takes the closing line as an input.

$0 offline audit. No live orders, no paid APIs, no BigQuery. Script: `research/ncaab_3pt_luck_audit.py`. It reads only cached `data/spl113/` (no downloads) and writes small JSON to `data/spl114/` (gitignored, < 1 MB). All returns are unit ROI at -110 unless stated. 95% CIs are date-clustered bootstrap with 2,000 resamples.

## 0. Reproduction

The original pocket is rebuilt from the raw splits, using all completed games including games against non-D-I opponents, exactly as the original team history did. The rebuilt net 3PT measure matches the stored columns exactly (max abs diff 0.0).

| Period / tier | Bets | Win rate | ROI -110 [95% CI] |
|---|---|---|---|
| OOS 2021-22..2026-27, power | 911 | 56.6% | **+8.1% [+1.4, +15.1]** (9ff3405: +8.1% [+1.2, +14.8]; same point estimate, bootstrap seed differs) |
| Pre-OOS 2018-19..2020-21, power | 451 | 55.1% | +5.1% [-4.3, +13.7] |
| All 2018-19..2026-27, power | 1,362 | 56.3% | +7.4% [+2.5, +12.7] |
| OOS, all tiers | 4,482 | 53.7% | +2.5% [-0.7, +5.6] |
| OOS, mid/low | 3,290 | 52.8% | +0.8% |

Rule, unchanged: both teams have >= 8 prior season games; net = (team season-to-date 3P% - league) - (opponent season-to-date 3P% allowed - league); bet the side with the lower net when |home net - away net| is in the top 20% of the slice. The threshold is the 80th percentile of |diff| computed within the evaluated slice, so it is mildly in-sample. A look-ahead-free expanding threshold (80th percentile of prior seasons' power games) gives OOS 864 bets, **+8.7% [+2.1, +15.2]**, and pre-OOS 306 bets, +4.9% [-7.0, +16.2]. The result is not an artifact of the threshold being set in-sample.

OOS by season: 2021-22 +16.0% (191), 2022-23 +10.2% (162), 2023-24 +5.3% (176), 2024-25 +0.5% (207), 2025-26 +12.5% (146), 2026-27 -7.8% (29). Pre-OOS: +5.1%, +5.9%, +4.0%.

## 1. Mechanism decomposition

### 1a. What the "net 3PT luck" measure actually is

The original feature is season-to-date 3P% relative to the league. It mixes shooting skill, opponent quality and luck. It is **not** a recent-vs-baseline luck measure.

| Quantity (OOS power, eligible games, n = 4,552) | corr with original net | corr with home ATS margin |
|---|---|---|
| Offensive part: season-to-date team 3P% - league | +0.77 | -0.052 |
| Defensive part: season-to-date opponent 3P% allowed - league | -0.70 | +0.038 |
| Prior-season offensive 3P% - league | +0.13 | -0.014 |
| Prior-season opponent 3P% allowed - league | -0.10 | +0.003 |
| Season-to-date offensive "luck" vs own baseline (prior season shrunk) | +0.54 | -0.032 |
| Season-to-date defensive "luck" vs own baseline | -0.51 | +0.029 |
| Season-to-date 3PA rate diff (shot profile) | +0.13 | +0.014 |
| Opponent 3PA rate allowed diff | -0.03 | +0.006 |
| Adjusted net efficiency diff | +0.55 | +0.007 |
| -closing spread | +0.45 | +0.006 |

Prior-season 3P% explains only 2.2% of the variance of the original net measure, so the measure is mostly current-season information. But it is strongly tied to team strength and to the spread (corr 0.55 and 0.45). Variance shares: offensive part 52%, defensive part 41%.

### 1b. Component strategies (same top-20% rule, fade direction, power games)

| Signal faded | OOS bets | OOS ROI -110 [95% CI] | Pre-OOS ROI |
|---|---|---|---|
| Net, original (season-to-date vs league) | 911 | **+8.1% [+1.4, +15.1]** | +5.1% |
| Offensive part only (fade hot-shooting offense) | 911 | +5.3% [-1.0, +11.7] | +3.2% |
| Defensive part only (fade the team whose opponents shot cold) | 911 | **+8.5% [+2.7, +14.4]** | +8.2% [-1.0, +17.5] |
| Net season-to-date luck vs own baseline | 911 | +2.2% [-3.8, +8.2] | +6.3% |
| Offensive luck vs own baseline | 911 | -0.7% | -1.6% |
| Defensive luck vs own baseline | 911 | +1.8% | +9.3% |
| Last-3 luck vs baseline, net | 911 | -4.1% | -3.4% |
| Last-5 luck vs baseline, net | 911 | +0.2% | +0.8% |
| Last-8 luck vs baseline, net | 911 | +2.4% | +0.2% |
| Last-10 luck vs baseline, net | 911 | +2.8% | -1.7% |
| Prior-season net 3P% (pure skill) | 912 | -3.3% | -0.7% |
| Season-to-date 3PA rate diff (shot profile) | 911 | -6.2% | -9.6% |
| Opponent 3PA rate allowed diff | 911 | -5.5% | -6.8% |

Reading:
- The effect is carried more by the **opponent-3P%-allowed** side than by the team's own shooting: +8.5% vs +5.3% OOS, and +8.2% vs +3.2% pre-OOS.
- It is **not** short-window shooting luck. Recent windows measured against the team's own baseline are flat to negative.
- It is **not** prior-season 3P skill and **not** shot profile or 3PA volume. Both of those lose.
- So the honest description is "fade the power team whose season-to-date 3P% (especially opponent 3P% allowed) is far from the league's", not "fade recent luck".

### 1c. Continuous relationship (date-clustered OLS of home ATS margin on the signal)

| Sample | n | Slope on original net (t) | Slope on season-to-date luck-vs-baseline net (t) |
|---|---|---|---|
| OOS power | 4,552 | -13.1 (t = -4.17) | -7.2 (t = -2.74) |
| Pre-OOS power | 2,255 | -18.4 (t = -4.17) | -14.2 (t = -4.02) |
| All seasons power | 6,807 | -14.9 (t = -5.84) | -9.5 (t = -4.51) |
| OOS all tiers | 22,410 | -5.1 (t = -3.97) | -2.8 (t = -2.51) |
| All seasons, all tiers | 33,005 | -4.9 (t = -4.59) | -3.3 (t = -3.70) |

In a multivariate regression on OOS power games (offensive part, defensive part, prior-season offense and defense, 3PA rates, closing spread), both parts keep the fade sign: offensive part -18.8 (t = -3.73), defensive part allowed +15.6 (t = +2.99). Prior-season 3P% and 3PA rates are insignificant (|t| < 1.4). The closing spread has a small coefficient (-0.07, t = -2.38). The continuous effect is real and present in both periods. It is about 2.5x stronger in power games than overall, and it is small in points: a 0.066 net gap, the top-20% cutoff, implies about 0.9 ATS points.

### 1d. Monotonicity (power games, deciles of the signal, mean home ATS margin)

| Decile | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Original net, OOS: mean home ATS | +1.26 | +1.55 | +0.58 | +0.24 | -0.42 | -0.73 | -1.36 | -0.01 | +0.59 | -1.39 |
| Original net, OOS: fade ROI | +7.7% | +8.7% | -1.3% | -4.7% | -3.7% | +5.1% | +6.8% | -0.9% | -5.7% | +7.8% |
| Original net, all seasons: mean home ATS | +1.71 | +1.33 | +0.77 | +0.51 | -0.48 | -0.51 | -0.98 | +0.06 | -0.25 | -1.27 |
| Luck vs baseline, OOS: mean home ATS | +0.30 | +1.24 | +1.55 | -0.39 | -0.47 | -0.07 | -0.86 | -0.42 | +0.22 | -0.80 |
| Last-5 luck vs baseline, OOS: mean home ATS | +0.85 | +0.43 | -0.36 | -0.28 | +0.83 | -0.35 | +0.07 | -0.52 | -0.59 | +0.35 |

Spearman(signal, ATS), OOS power: original net -0.068 (p < 0.001); luck vs baseline -0.046 (p = 0.002); last-5 luck -0.022 (p = 0.13); prior-season 3P% -0.021 (p = 0.13). The tails line up with the fade direction, but the middle deciles are noisy and not monotone. Deciles 8-9 of the original signal do not continue the trend. The pattern is a tail effect, not a clean straight line.

### 1e. Window and threshold grid (full grid, ROI -110, fade direction)

Columns are the cutoff on |signal|: all games, then top 50%, 40%, 30%, 20%, 10%.

| Signal | Tier / period | all | top 50% | top 40% | top 30% | top 20% | top 10% |
|---|---|---|---|---|---|---|---|
| Season-to-date vs league (original) | power OOS | +2.0% (4,552) | +3.4% | +4.2% | +5.3% | **+8.1% (911)** | +10.1% (456) |
| | power pre | -0.9% | +4.4% | +6.0% | +6.1% | +5.1% | +9.0% |
| | all tiers OOS | -1.2% | +0.1% | +1.0% | +1.7% | +2.5% | +0.4% |
| | all tiers pre | -3.1% | -0.7% | -0.6% | -1.4% | -1.7% | +0.2% |
| Last 3 vs league | power OOS | -0.7% | -0.1% | +0.8% | +0.2% | +1.2% | +2.8% |
| | power pre | -0.9% | +2.4% | +2.9% | +1.9% | +0.6% | +2.5% |
| Last 5 vs league | power OOS | -0.6% | +1.7% | +2.5% | +4.3% | +4.4% | +7.0% |
| | power pre | -1.6% | +3.7% | +2.0% | +3.1% | +1.4% | +5.2% |
| Last 8 vs league | power OOS | +1.3% | +1.9% | +2.1% | +2.7% | +5.8% | +8.3% |
| | power pre | -0.7% | +3.7% | +1.1% | +2.8% | +4.2% | +4.8% |
| Last 10 vs league | power OOS | -0.8% | +0.9% | +0.9% | +2.0% | +6.6% | +14.1% (431) |
| | power pre | -0.8% | +1.5% | +2.8% | +3.8% | +5.5% | +12.7% (211) |
| Last 3 luck vs baseline | power OOS | -2.7% | -0.7% | -2.0% | -3.8% | -4.7% | +0.2% |
| | power pre | -2.2% | -0.4% | -1.5% | -1.4% | -4.7% | -1.1% |
| Last 5 luck vs baseline | power OOS | -2.2% | -0.8% | -0.3% | -1.4% | -0.3% | +4.7% |
| | power pre | -1.2% | -0.2% | -0.3% | +0.2% | +1.9% | +3.5% |
| Last 8 luck vs baseline | power OOS | -2.1% | -1.3% | +0.0% | +0.9% | +2.3% | +1.5% |
| | power pre | -2.3% | -2.0% | -2.4% | -1.1% | -1.4% | +4.8% |
| Last 10 luck vs baseline | power OOS | -4.2% | -2.9% | -0.8% | +0.2% | +3.3% | +0.0% |
| | power pre | +0.6% | +1.9% | +2.8% | -2.0% | -3.8% | +3.4% |
| Season-to-date luck vs baseline | power OOS | -0.8% | +1.1% | +1.0% | +1.4% | +2.2% | +2.4% |
| | power pre | -2.2% | +0.7% | +3.4% | +4.2% | +6.3% | +6.5% |
| Prior-season net 3P% | power OOS | -2.5% | -2.8% | -2.3% | -0.8% | -2.1% | +0.3% |
| | power pre | -5.1% | -5.4% | -3.0% | +0.8% | -0.5% | -3.8% |

All-tier versions of every window are in the script output JSON (gitignored). They are negative or near zero almost everywhere. The pattern is consistent: windows measured **vs the league** (which keep season-long team level) get better as the cutoff tightens, and windows measured **vs the team's own baseline** (pure luck) do not. The best cell in the grid, last-10 vs league at top 10% (+14.1%), is a new post-hoc cell and is not a candidate.

## 2. Multiple testing and placebo

Family: the 41 sub-signals from 9ff3405. 39 have at least 5 bets; 3 have 3-4 bets and are untestable. The residual-ridge |edge| >= 1 rule is added as a 42nd candidate in a second pass. P-values for profitability are one-sided date-clustered bootstrap p-values for ROI <= 0.

| Candidate | Bets | ROI | p (ROI <= 0) | Holm (39) | BH q (39) |
|---|---|---|---|---|---|
| Power fade net 3PT, top 20% | 911 | +8.1% | 0.0105 | **0.41** | **0.41** |
| Residual ridge spread, abs edge >= 1 | 2,066 | +3.3% | 0.0445 | 1.00 | 0.55 |
| Mid/low away B2B, home rested: bet home | 441 | +8.3% | 0.0495 | 1.00 | 0.55 |
| All tiers fade net 3PT, top 20% | 4,482 | +2.5% | 0.0565 | 1.00 | 0.55 |

Dropping the five "always" baselines and the tiny signals leaves 30 signals. Holm for the power fade is then 0.32 and BH q is 0.32. Either way, **nothing survives family-wise or FDR correction for profitability at 5%.**

Across the 66-cell OOS power window/threshold grid, the original top-20% cell has Holm 0.72 and BH q 0.28. The best grid cell (last-10 vs league, top 10%) has Holm 0.16 and BH q 0.16. No grid cell survives.

Placebo / permutation: 2,000 date-cluster sign flips of the ATS (or totals) outcome.
- Power fade: permutation p = 0.0005. Studentized max-t family-wise p = 0.0015 across the 35 signals with n >= 30. Residual ridge |edge| >= 1: family-wise p = 0.003.
- **Do not read this as proof of profit.** A sign-flip null centres each rule's ROI near the vig (-4.5%), not at zero. It tests "better than random side selection", which a rule can pass while still losing money or only breaking even. For example, the all-tier fade (+2.5%) and even "always underdog" (-3.4%) score well on it. The profitability question is answered by the bootstrap tests above, and those do not survive correction.
- The unstudentized max-ROI permutation is uninformative because signals with 6-20 bets produce null maxima of +24% (median) and +59% (95th percentile). It is reported in the JSON only.

## 3. Execution and market microstructure: power 3PT fade

### Open vs close (opening lines exist for 2023-24 onward)

| Sample | Bets | Mean CLV vs open (pts) [95% CI] | Moved toward / against bet | ROI settled at close | ROI settled at open |
|---|---|---|---|---|---|
| OOS power pocket, 2023-24..2026-27 | 558 | **+0.37 [+0.25, +0.49]** | 47% / 27% | +4.7% | +7.5% |
| 2023-24..2026-27 power, own top-20% | 566 | +0.37 [+0.25, +0.49] | 47% / 28% | +3.9% | +6.9% |
| 2023-24..2026-27 all tiers, top 20% | 2,798 | +0.29 [+0.24, +0.35] | 44% / 28% | +1.8% | +3.5% |

By season (OOS pocket): 2023-24 CLV +0.26, close +5.3%, open +12.9%; 2024-25 +0.23, +0.5%, +0.5%; 2025-26 +0.62, +12.5%, +15.1%; 2026-27 +0.69, -7.8%, -14.4%.

The fade bets **against** teams the market has been moving toward: the line moves toward the bet side more often than against it, and the open price is better than the close. That fits a story where the market overreacts to season 3P% and then partly corrects. It is the strongest point in the pocket's favour. But CLV of +0.37 points is small, ESPN "open" is the first stored line rather than a guaranteed bettable price, and positive CLV did not stop 2026-27 from losing.

### Splits (OOS power pocket, -110)

| Split | Bets | Win rate | ROI [95% CI] |
|---|---|---|---|
| Multi-book consensus, 2021-22..2023-24 (>= 3 books; median 10-11) | 529 | 58.0% | **+10.7% [+2.9, +18.8]** |
| Single-book ESPN, 2024-25..2026-27 (1 book) | 382 | 54.7% | +4.5% [-5.4, +14.6] |
| Bet on home (non-neutral) | 388 | 56.9% | +8.6% [-1.1, +18.0] |
| Bet on away (non-neutral) | 417 | 57.6% | +9.9% [+0.9, +18.8] |
| Neutral site | 106 | 51.9% | -0.9% [-16.8, +14.6] |
| Bet on favourite | 204 | 56.2% | +7.2% [-7.3, +20.3] |
| Bet on underdog | 703 | 57.0% | +8.7% [+1.6, +16.2] |
| Regular season | 894 | 57.0% | +8.8% [+2.4, +15.7] |
| Postseason (conference tournaments + March Madness, season_type 3) | 17 | 35.3% | -32.6% [-69.9, +12.3] |
| Nov-Dec | 163 | 50.3% | -4.0% [-17.6, +10.3] |
| Jan-Apr | 748 | 58.0% | +10.7% [+3.8, +18.1] |
| March-April | 133 | 54.1% | +3.4% [-12.7, +18.7] |
| Conference games (regular season) | 800 | 58.0% | +10.7% [+3.8, +17.8] |
| Non-conference regular season | 94 | 48.9% | -6.6% [-21.4, +8.8] |

Pre-OOS power (451 bets, +5.1%): bet on home +13.4% (208), bet on away -5.4% (206), favourite +16.1% (93), underdog +2.2% (356), neutral +16.2% (37), Nov-Dec +4.9% (41), Jan-Apr +5.1% (410). **The home/away, favourite/underdog and neutral splits flip sign between pre-OOS and OOS**, so they are noise. The Nov-Dec weakness is OOS-only. What stays consistent is that the effect lives in power-conference games and is weaker lately.

## 4. Residual ridge |edge| >= 1

Reproduced exactly: OOS 2,066 bets, 54.1%, +3.3% [-0.5, +7.1] at -110 (+5.6% at -105). Pre-OOS 620 bets, -1.6%. By OOS season: +3.4%, +1.3%, +12.1%, +0.2%, +2.1%, -1.8%.

| Split (OOS) | Bets | ROI [95% CI] |
|---|---|---|
| Multi-book 2021-22..2023-24 | 1,245 | +4.6% [-0.1, +9.6] |
| Single-book 2024-25..2026-27 | 821 | +1.2% [-4.7, +7.3] |
| Bet on home (non-neutral) | 1,275 | +2.2% |
| Bet on away (non-neutral) | 327 | +9.5% [-0.9, +19.7] |
| Neutral site | 464 | +1.9% |
| Bet on favourite | 1,465 | +1.9% |
| Bet on underdog | 596 | +6.5% [-0.7, +13.7] |
| Regular season / postseason | 2,025 / 41 | +3.7% / -20.8% |
| Nov-Dec / Jan-Apr | 1,513 / 553 | +3.1% / +3.8% |
| Power / mid-low / mixed | 198 / 1,253 / 615 | +8.5% / +3.9% / +0.3% |
| Edge 1-1.5 / 1.5-2 / >= 2 | 1,625 / 321 / 120 | +3.0% / +3.9% / +5.1% |
| Min season games < 5 / 5-9 / >= 10 | 814 / 466 / 786 | +3.1% / +4.9% / +2.4% |

Threshold sensitivity, OOS vs pre-OOS: 0: -2.5% / -4.9%; 0.5: +0.7% / -4.4%; 0.75: +1.8% / -3.9%; 1.0: +3.3% / -1.6%; 1.25: +2.0% / -4.8%; 1.5: +4.2% / -5.7%; 2.0: +5.1% / +12.9% (33 bets). Every threshold below 2 is negative pre-OOS, so the OOS gain does not replicate out of period.

CLV (2023-24..2026-27, 1,143 bets): +0.53 pts [+0.38, +0.70]; settled at close +4.0%, at open +5.3%. By season CLV: +0.17, +0.68, +0.82, +0.24. The model takes the closing line as an input, so it partly bets the side the line has already moved toward (corr(edge, open - close) = 0.16). Its CLV vs the open is therefore not independent evidence of forecasting skill.

### What drives the |edge| >= 1 bets

Standardized-coefficient contributions on the 2,066 OOS bets:

| Feature group | Mean abs contribution (pts) | Mean contribution toward bet side | Dominant group for |
|---|---|---|---|
| 3PT (season-to-date off + opponent allowed) | **0.54** | **+0.46** | **36.9%** of bets |
| Rest / fatigue | 0.34 | +0.30 | 22.6% |
| Tier / conference flags | 0.29 | +0.19 | 14.4% |
| Ratings | 0.26 | +0.13 | 14.5% |
| Home court | 0.19 | +0.13 | 10.8% |
| Pace | 0.13 | +0.08 | 0.8% |
| Season progress | 0.04 | -0.01 | 0% |

ROI by dominant group: 3PT-luck-dominated 763 bets **+0.7%**; rest-dominated 466 bets +2.5%; ratings 299 bets +6.4%; tier flags 298 bets +6.0%; home court 224 bets +5.3%. Neutral sites are 22.5% of bets vs 13.0% of all OOS games. Early-season games (min games < 5) are 39.4% of bets vs 16.6% of all games, but early-season bets do not earn more (+3.1%).

Refit ablations (same weekly walk-forward ridge, same per-season alpha chosen in 9ff3405; the full refit matches stored predictions to 2e-12):

| Variant | OOS bets abs edge >= 1 | OOS ROI [95% CI] | Pre-OOS ROI | OOS multi-book / single-book | CLV pts / ROI at open |
|---|---|---|---|---|---|
| Full (stored) | 2,066 | +3.3% [-0.6, +7.2] | -1.6% | +4.6% / +1.2% | +0.53 / +5.3% |
| Without the two 3PT features | 909 | +1.4% [-4.5, +6.8] | -5.3% | +1.3% / +1.8% | +0.57 / -0.9% |
| Ratings + home court + tier only | 169 | +1.8% | -8.4% | +1.9% / +0.5% | +0.39 / -30.0% |
| 3PT + home court + tier/season structure only | 448 | -3.0% | -6.6% | +1.5% / -7.5% | +0.51 / -7.4% |

Removing 3PT luck does not leave an independent edge: +1.4%, CI spans zero, negative at the open. 3PT luck alone plus structure loses. The |edge| >= 1 pocket is mostly the same season-to-date 3PT effect repackaged, plus rest and tier terms. Overlap with the power 3PT pocket is only 48 games (5% of pocket 1), but the sides agree on 100% of them.

## 5. Verdict

**Power 3PT fade: NO-GO.**
- For it: exact reproduction; a continuous negative slope in both periods (t about -4.2); tail monotonicity; positive CLV vs the open (+0.37 pts) with better results at the open; positive in every completed season 2017-18 through 2025-26 (9 of 9), negative only in partial 2026-27.
- Against it: fails Holm/BH for profitability (0.41 / 0.41 in the family, 0.72 / 0.28 in the grid); the mechanism is season-level 3P% deviation, not recent luck, and the true-luck versions fail; it is weaker in the single-book era (+4.5%, CI spans zero) and negative in 2026-27; Nov-Dec, neutral and postseason are negative OOS; pre-OOS is +5.1% with a CI spanning zero.
- No forward protocol is registered, because the pocket did not survive the audit. If it is tracked anyway, it should be tracked as a paper-only observation with the frozen rule: power vs power, both teams >= 8 prior games, |net diff| >= 0.0664 (the OOS top-20% cutoff), fade the higher net, settled at -110. It should not get capital.

**Residual ridge |edge| >= 1: NO-GO.** Its CI spans zero, it lost pre-OOS at every threshold below 2, it is +1.2% in the single-book era and -1.8% in 2026-27, it depends on the 3PT features, and its CLV is partly mechanical.

## 6. Unanswered questions and remaining tests

- Why season-to-date opponent 3P% allowed carries more of the effect than own shooting is not explained. One possibility is opponent quality not fully captured by the raw allowed 3P%. An opponent-adjusted 3P% allowed measure was not built.
- Opening lines before 2023-24 are unavailable, so CLV covers only 2023-24 onward. Actual spread juice per book was not used; settlement assumes -110 / -105.
- Whether the single-book decay is regime change or noise cannot be settled with 382 single-book bets.
- Remaining tests: opponent-adjusted 3P offense/defense decomposition (free, on-disk); NCAAB first-half markets if free data exists; the FBS spreads falsification is a separate track.

## 7. Cost

$0 live capital, $0 BigQuery, $0 paid APIs. Offline audit only; no live P&L. Stake figures are unit ROI per bet.
