# LoL MAPS 1-2 Kills / Creep Score / Assists DFS correlation stacks: causal OOS falsification

Date: 2026-12-28. Capital: $0 live, $0 paid APIs, $0 BigQuery. Live `src/` untouched.

## Data

- Source: Leaguepedia (lol.fandom.com) public Cargo API tables `ScoreboardPlayers`, `ScoreboardGames`, `MatchSchedule`; league/tier labels from the GPTilt Leaguepedia-derived tournaments table.
- Oracle's Elixir Google Drive yearly CSVs returned "Quota exceeded" for anonymous download. A 2021-2023 OE mirror was downloaded, but OE-to-Leaguepedia series matching was only ~90% (team-name differences), so the panel uses **only Leaguepedia** for uniformity.
- Coverage actually on disk: **2024-01-01 .. 2024-12-22** and **2025-09-15 .. 2026-12-27**. Leaguepedia player rows for 2025-01-01 .. 2025-09-14 were not pulled (download stopped by instruction). So this is **not** a 2021-2026 panel: IS = 2024, OOS = 2025-09-15 .. 2026-12-27.
- Eligibility: BO3/BO5 series, Game 1 and Game 2 completed, identical 5 starters per team in the same roles in both games. 6,934 eligible series (2024: 2,646; 2025: 596; 2026: 3,692; BO3 5,029 / BO5 1,905). Tier-1 (LCK, LPL, LEC, LCS/LTA, MSI, Worlds, First Stand): 1,361.
- Dropped: 354 lineup changes between G1 and G2, 53 role swaps, 46 bad role labels.
- Stat: `m12 = Game 1 + Game 2` per player (PrizePicks "MAPS 1-2"). Leaguepedia `CS` matches OE `total cs` (role means: bot ~282, mid ~267, top ~245, jng ~199, sup ~37).
- Team A = blue side in Game 1; Team B = red side in Game 1.
- Compact panel: `data/spl158/lol_m12_series_panel.parquet` (627 KB). `data/spl158/` total 1.9 MB. Raw JSONL stayed on the box and was deleted there.

## Method

- Day-batched causal rolling player m12 mean (last 10 series, >= 3 prior series for every one of the 10 starters), causal rolling team stat-for / stat-against, causal league mean. 3,615 of 6,934 series are causal-eligible.
- Matchup OLS per side x role fitted on IS (2024) only, applied to OOS.
- Causal favourite: higher causal rolling series win rate (last 20), tie-break higher causal team stat-for.
- Legs: `oos_exact_50`, `oos_exact_485` (primary, both sides vigged), `oos_exact_470`, `cal_disc_50` (IS-median residual, discrete .5 line).
- Payouts: PrizePicks 6-Flex 25x/2x/0.4x, PrizePicks 5-Flex 10x/2x/0.4x, Underdog 5-Insured 10x/2.5x. 2,000-draw date-clustered 95% CIs. Cross-game shuffled controls within date. `beTop` = top-rung multiplier at which ROI = 0; `beScale` = proportional all-rung scale at which ROI = 0.
- Split sizes: ALL IS 1,046 / OOS 2,569 (2025: 243, 2026: 2,326). TIER1 IS 452 / OOS 721 (2025: 34, 2026: 687).

## Descriptive

Mean Maps 1-2 team kills 33.1. Team that won both Maps 1-2 averaged 44.6 kills; team that lost both averaged 21.7. 33.9% of series had one team win both Maps 1-2; 37.5% split. Mean Maps 1-2 game length 62.7 min.

## Correlations (OOS residuals)

| Stat | Universe | same-team carry phi / rho | opp-team carry phi / rho | team-total A vs B phi | team-total vs m12 length rho |
|---|---|---|---|---|---|
| Kills | ALL | +0.262 / +0.295 | -0.157 / -0.176 | -0.325 | +0.123 |
| Kills | TIER1 | +0.257 / +0.291 | -0.164 / -0.180 | -0.345 | +0.135 |
| CS | ALL | +0.685 / +0.670 | +0.647 / +0.635 | +0.880 | +0.881 |
| CS | TIER1 | +0.708 / +0.701 | +0.681 / +0.672 | +0.897 | +0.889 |
| Assists | ALL | +0.637 / +0.648 | -0.217 / -0.236 | -0.344 | +0.188 |
| Assists | TIER1 | +0.660 / +0.674 | -0.220 / -0.236 | -0.329 | +0.156 |

Kills residual vs Maps 1-2 game margin (A minus B game wins in Maps 1-2), Spearman, ALL: A bot +0.538, A mid +0.431, A jng +0.419, A top +0.388, A sup +0.191; B side mirrored negative. Kills are driven by who wins, not by game length (raw kills vs length rho about 0.00-0.15). CS residual vs length rho is +0.71 to +0.83 for carries and about +0.38-0.43 for supports.

Reading: kills and assists are **anti-correlated across teams** (snowball / dominance), CS is **strongly positively correlated across teams** through game length (fiesta). The CS hypothesis is confirmed; the kills "fiesta" hypothesis is not.

## Results, primary regime oos_exact_485, carry trio (jng + mid + bot), PrizePicks 6-Flex unless noted

### Kills

| Stack | ALL ROI [95% CI] | ALL beTop / beScale | TIER1 ROI [95% CI] | TIER1 beTop / beScale |
|---|---|---|---|---|
| LOL-SNOW-1 (3A MORE + 3B LESS) | +75.8% [+55.4, +97.3] | 11.47x / 0.569 | +79.7% [+41.6, +119.4] | 10.99x / 0.557 |
| LOL-SNOW-AwayO (3B MORE + 3A LESS) | +87.7% [+66.7, +109.4] | 10.66x / 0.533 | +93.8% [+56.0, +136.0] | 10.29x / 0.516 |
| LOL-SNOW-FAV (3 FAV MORE + 3 DOG LESS) | +96.3% [+76.3, +117.0] | 9.73x / 0.509 | +107.2% [+66.8, +149.5] | 8.90x / 0.483 |
| LOL-SNOW-DOG | +67.2% [+47.2, +89.7] | 12.58x / 0.598 | +66.4% [+27.6, +107.1] | 12.73x / 0.601 |
| LOL-FIESTA-O (3A MORE + 3B MORE) | -23.9% [-38.4, -9.1] | 36.58x / 1.314 | -27.2% [-50.1, -1.7] | 39.01x / 1.374 |
| LOL-FIESTA-U (3A LESS + 3B LESS) | -41.1% [-51.7, -29.3] | 54.35x / 1.699 | -46.7% [-62.8, -27.8] | 67.08x / 1.876 |
| LOL-5P-SNOW-FAV PP 5-Flex | +31.8% [+22.3, +41.7] | 6.16x / 0.759 | +34.5% [+17.0, +52.2] | 5.85x / 0.743 |
| LOL-5P-SNOW-FAV UD 5-Insured | +32.1% [+21.7, +41.8] | 6.13x / 0.757 | +35.2% [+17.6, +54.1] | 5.77x / 0.739 |
| LOL-5P-FIESTA-O PP 5-Flex | -26.0% [-33.1, -18.7] | 17.27x / 1.352 | -29.4% [-41.3, -17.3] | 19.65x / 1.417 |
| LOL-2G-33-TEAMO (2 series, 3A MORE + 3A MORE) | +10.5% [-14.5, +37.7] | 21.74x / 0.905 | -51.4% [-72.2, -25.5] | 101.0x / 2.056 |
| LOL-2G-33-FAVO | +30.1% [+4.0, +57.5] | 17.31x / 0.769 | +35.9% [-16.1, +94.2] | 16.13x / 0.736 |
| LOL-2G-42-HYB-SNOW (2A MORE + 2B LESS + 1 + 1) | -11.1% [-32.8, +12.9] | 29.68x / 1.125 | -27.8% [-61.1, +12.6] | 41.44x / 1.384 |
| LOL-2G-42-HYB-SNOW-FAV | +23.4% [-0.8, +48.5] | 18.44x / 0.810 | +22.3% [-23.4, +73.7] | 18.40x / 0.818 |
| Cross-game shuffled 3 MORE + 3 LESS control | about -36% | | about -52% | |

Both blue-side and red-side orientations are positive, so the snowball result is not a side artifact. Year split at 48.5%, carry, ALL: SNOW-1 +72.8% (2025, n=243) / +76.2% (2026, n=2,326); TIER1 SNOW-FAV +19.4% (2025, n=34) / +111.5% (2026, n=687).

Stress at 47.0% legs, carry: ALL SNOW-1 +58.1% [+37.7, +79.2] (beTop 13.34x, beScale 0.633), SNOW-FAV +76.0%; TIER1 SNOW-1 +54.4% [+17.5, +94.0] (beTop 13.46x, beScale 0.648), SNOW-FAV +87.5%. Discrete IS-calibrated .5 lines: ALL SNOW-1 +76.8%, SNOW-FAV +109.8%; TIER1 SNOW-1 +127.7%, SNOW-FAV +114.7%.

Role sensitivity, kills, 48.5%, 6-Flex:

| Role set | ALL SNOW-1 | ALL SNOW-FAV | TIER1 SNOW-1 | TIER1 SNOW-FAV |
|---|---|---|---|---|
| Carry (jng+mid+bot) | +75.8% (beScale 0.569) | +96.3% (0.509) | +79.7% (0.557) | +107.2% (0.483) |
| top+jng+mid | +64.0% (0.610) | +80.3% (0.555) | +71.8% (0.582) | +71.2% (0.584) |
| mid+bot+sup (support included) | +22.2% (0.818) | +35.8% (0.736) | +26.9% (0.788) | +51.3% (0.661) |

Including the support cuts the kills edge by more than half. Carry trio is the best role set, and it is the one PrizePicks usually posts for kills.

### Creep Score (carry trio)

| Stack | ALL ROI [95% CI] | ALL beTop / beScale | TIER1 ROI [95% CI] | TIER1 beTop / beScale |
|---|---|---|---|---|
| LOL-CS-LEN-O = LOL-FIESTA-O (3A MORE + 3B MORE) | **+416.3% [+379.7, +452.0]** | 3.57x / 0.194 | **+510.2% [+428.6, +591.1]** | 3.23x / 0.164 |
| LOL-FIESTA-U (3A LESS + 3B LESS) | +417.9% [+374.9, +458.1] | 3.53x / 0.193 | +460.4% [+386.5, +532.8] | 3.31x / 0.178 |
| LOL-SNOW-1 (3A MORE + 3B LESS) | -79.5% [-83.5, -74.4] | n/a | -87.4% [-89.8, -84.7] | n/a |
| 5P FIESTA-O PP 5-Flex | +137.6% [+122.9, +152.4] | 3.15x / 0.421 | +172.1% [+138.9, +203.0] | 2.95x / 0.367 |
| 5P FIESTA-O UD 5-Insured | +140.5% | 3.01x / 0.416 | +173.2% | 2.90x / 0.366 |
| 2G-33-TEAMO (CS) | +130.4% [+92.8, +168.5] | 8.67x / 0.434 | +199.0% [+116.5, +282.6] | 7.15x / 0.334 |
| 2G-42-HYB-FIESTA-O (CS) | +114.9% [+82.7, +150.9] | 8.91x / 0.465 | +156.6% [+77.4, +246.5] | 7.84x / 0.390 |

At 47.0% legs: ALL CS FIESTA-O +392.7%, FIESTA-U +380.6%; TIER1 FIESTA-O +475.1%, FIESTA-U +428.4%. P(all 6 OVER) = 19.4% ALL / 23.4% TIER1 vs 1.3% if independent (about 15x / 18x lift). At a 0.55 all-rung scale the ALL CS FIESTA-O slip still returns +184%.

Caveat on discrete lines: `cal_disc_50` for TIER1 CS gives OVER hit rate 63.3% and UNDER 36.7%, i.e. the IS-median discrete line is badly mis-set for CS (CS is high-count and shifted across patches/seasons). Its +832.7% FIESTA-O is inflated by leg hit rate, not correlation alone. The exact-quantile regimes are the reliable CS read.

### Assists (carry trio)

| Stack | ALL ROI [95% CI] | ALL beTop / beScale | TIER1 ROI [95% CI] | TIER1 beTop / beScale |
|---|---|---|---|---|
| LOL-SNOW-1 | +227.6% [+196.7, +259.6] | 5.71x / 0.305 | +292.8% [+235.4, +359.3] | 5.08x / 0.255 |
| LOL-SNOW-FAV | +254.8% [+222.5, +288.1] | 5.04x / 0.282 | +319.4% [+255.1, +380.4] | 4.44x / 0.238 |
| LOL-FIESTA-O | +71.6% [+49.9, +93.6] | 12.90x / 0.583 | +73.3% [+31.4, +119.3] | 12.71x / 0.577 |
| LOL-FIESTA-U | +14.9% [-3.8, +35.8] | 20.71x / 0.871 | +36.3% [+2.2, +70.9] | 16.55x / 0.733 |
| 5P SNOW-FAV PP 5-Flex | +92.9% [+79.8, +106.1] | 3.84x / 0.519 | +111.0% [+84.5, +137.6] | 3.54x / 0.474 |
| 2G-33-TEAMO | +128.2% [+90.3, +165.5] | 8.94x / 0.438 | +108.4% [+39.8, +179.5] | 9.71x / 0.480 |

At 47.0% legs: ALL assists SNOW-1 +201.9%, SNOW-FAV +224.1%. Assists snowball is stronger than kills because teammates share assists on the same kills (same-team carry phi +0.64 vs +0.26 for kills).

## Verdict

- **CONDITIONAL PASS (historical, synthetic lines): LoL Maps 1-2 CS same-direction stacks** (both teams MORE, or both teams LESS) are the strongest correlation structure found in this project on paper: beScale about 0.16-0.19 on 6-Flex, stronger in Tier-1.
- **CONDITIONAL PASS: LoL Maps 1-2 Assists snowball** (3 MORE on one team + 3 LESS on the other): beScale about 0.24-0.31.
- **CONDITIONAL PASS: LoL Maps 1-2 Kills snowball** (carry trio): beScale about 0.48-0.57, beTop about 9-11x. Weaker than CS and assists, similar to CS2 CS-ROUND-O (beScale 0.512).
- **NO-GO: Kills fiesta (both MORE / both LESS)**, kills 2-game same-team stacks in Tier-1, and CS snowball (opposite directions).

## Honest flaws

1. Lines are synthetic (quantile / IS-calibrated), not real PrizePicks/Underdog lines. Real books shade lines and apply correlation adjustments to same-game slips; the live correlated multiplier is unknown and is the hard gate.
2. Books may not offer Maps 1-2 CS or Assists as standard two-way legs, and may not allow 6 legs from one series or both sides of correlated stats. Board eligibility for LoL was not audited here.
3. Span is 2024 + 2025-09-15..2026-12-27, not 2021-2026. OOS 2025 has only 243 ALL / 34 Tier-1 series.
4. Quantile legs use the OOS residual distribution to set the hit rate (same convention as the CS2 study); the discrete IS-calibrated regime is the fully causal line check, and it agrees for kills and assists but is miscalibrated for CS.
5. Tier-1 matchup OLS has near-zero OOS R2 for kills, so lines there are close to player rolling means.

## Left

- Live PrizePicks/Underdog LoL board audit: which of Kills / CS / Assists Maps 1-2 are standard two-way legs, and whether same-series 3+3 slips can be built.
- Signed-in correlated-slip multiplier for LoL CS both-MORE, Assists snowball, Kills snowball.
- Fill 2021-2023 and 2025-H1 for a longer IS/OOS if the OE Drive quota clears.

