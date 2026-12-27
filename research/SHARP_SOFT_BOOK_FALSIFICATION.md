# Sharp-vs-Soft Sportsbook Line Shopping Falsification (Pinnacle vs Bet365 / William Hill / Market Max)

**Verdict: NO-GO**

Betting recreational-book prices that look +EV against devigged Pinnacle does **not** produce a statistically significant, CLV-confirmed profit on free public multi-book data. Across **9,652 Big-5 European matches (2021-22 through 2026-27 to date)**, the only positive point estimate with any sample size is **Bet365 at the pre-closing snapshot: +7.86% ROI on 433 bets, but the match-day 95% CI is [-10.1%, +25.8%] and its closing-line value vs Pinnacle close is -0.12% [-0.98%, +0.74%]**. A real sharp-vs-soft edge shows up as positive CLV; this one does not, so the profit is outcome variance. **William Hill opening loses -10.8%**, **market-max opening is +0.42% [-2.5%, +3.3%] despite +1.62% CLV**, **Bet365 closing is -12.4% [-23.3%, -0.5%]**, and **market-max closing is -0.08% [-2.2%, +2.1%]**. Walk-forward threshold selection does not rescue any of them. Even if the Bet365 point estimate were real, it is ~87 bets a season, about **+$340/season at $50 flat stakes** before account limiting.

Cost: **$0 live capital, $0 BigQuery, $0 paid APIs** (30 free CSV downloads from football-data.co.uk). Offline only; no live P&L.

---

## 1. Data, timing, and coverage

Source: \`https://www.football-data.co.uk/mmz4281/{season}/{league}.csv\`, leagues E0 (EPL), SP1 (La Liga), D1 (Bundesliga), I1 (Serie A), F1 (Ligue 1). Cached under \`data/spl94/\` (gitignored). Script: \`research/sharp_soft_book_falsification.py\` (writes \`data/spl94/results.json\`).

**Timing caveat (important):** football-data's non-"C" columns are **not true opening odds**. Per its notes, they are collected **Friday afternoons (weekend fixtures) and Tuesday afternoons (midweek fixtures)**, i.e. roughly 1-3 days before kickoff. They are a single synchronous snapshot across books, so "pre-closing Pinnacle vs pre-closing soft book" is a valid same-timestamp test, but it is not the opening line. "C" columns are closing odds.

| Season | Matches | Pinnacle pre-close / close | Betfair Exchange | Bet365 | William Hill | Max |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| 2021-22 | 1,826 | 1,824 / 1,826 | - | 1,825 | 1,825 | 1,825 |
| 2022-23 | 1,826 | 1,826 / 1,826 | - | 1,826 | 1,824 | 1,826 |
| 2023-24 | 1,752 | 1,752 / 1,752 | - | 1,752 | 1,752 | 1,752 |
| 2024-25 | 1,752 | 1,752 / 1,752 | 1,752 | 1,752 | 1,326 (stops Mar 2025) | 1,752 |
| 2025-26 | 1,752 | **902 / 898** (stops ~Jan 8-15, 2026) | 1,645 | 1,752 | 0 | 1,752 |
| 2026-27 (to Dec 21) | 744 | **0 / 0** | 744 | 744 | 0 | 744 |
| **Total** | **9,652** | **8,056 / 8,054** | 4,141 | 9,651 | 6,727 | 9,651 |

Pinnacle is the sharp reference wherever it exists (8,056 matches). For the **1,596 matches after Pinnacle disappears** (second half of 2025-26 and 2026-27), Betfair Exchange is used as a sharp proxy. On the 2,650-match overlap it tracks Pinnacle closely: closing log-loss **0.96066 (BFE) vs 0.96111 (Pinnacle)**, mean absolute probability difference **0.57 pts**, correlation **0.9989**.

**Market-max is not a stable object.** Through 2024-25, \`Max\` is >= Pinnacle on ~100% of outcomes and its 3-way overround is ~0.98-1.01, so it includes Pinnacle and/or exchange-like prices and outlier books. In 2025-26 and 2026-27, \`Max\` is >= Pinnacle on only ~64-67% of outcomes, >= Betfair Exchange on only ~26-30%, equals Bet365 ~20-25% of the time, and its overround rises to ~1.02-1.03. The bookmaker panel behind \`Max\` changed, so \`Max\` results are not comparable across seasons and \`Max\` is never a single book you can hold an account at.

Blind baseline (bet every outcome, flat): Pinnacle close -4.35%, Bet365 -7.0% / -7.2% close, William Hill -7.9%, market average -6.7%, Max -2.1% / -1.3% close.

---

## 2. Devigging Pinnacle

Three methods on the 3-way book: multiplicative (proportional), power (find k with sum (1/o_i)^k = 1), Shin (insider-trading model, z solved so probabilities sum to 1). All verified to sum to 1.

| Pinnacle | Method | Log-loss | Brier | ECE | dLL vs multiplicative [95% day CI] |
| :--- | :--- | ---: | ---: | ---: | :---: |
| Close (n=8,054, overround 2.72%) | multiplicative | 0.96591 | 0.57423 | 0.00746 | - |
| | **power** | **0.96554** | **0.57404** | **0.00305** | -0.00036 [-0.00078, +0.00006] |
| | Shin | 0.96559 | 0.57407 | 0.00419 | -0.00032 [-0.00060, -0.00002] |
| Pre-close (n=8,056, overround 3.09%) | multiplicative | 0.96798 | 0.57555 | 0.00724 | - |
| | **power** | **0.96755** | 0.57535 | 0.00445 | -0.00043 [-0.00085, +0.00001] |
| | Shin | 0.96759 | 0.57537 | 0.00508 | -0.00039 [-0.00068, -0.00008] |

**Power** is the primary method (best log-loss and calibration); all headline tests are repeated under all three. Multiplicative leaves the usual favourite-longshot tilt: closing longshots in the 0-10% bin are predicted 7.49% but win 6.27%, and 60-70% favourites are predicted 64.7% but win 67.0%. Power shrinks those gaps to -0.9 and +1.1 pts. This matters because multiplicative devig flags many soft-book longshots as "value" (e.g. 879 Bet365 pre-close bets vs 433 under power).

---

## 3. Test 1: same-snapshot execution, pre-closing Pinnacle vs pre-closing soft books (power devig)

Rule: for each outcome, EV = p_pinnacle_preclose * soft_odds - 1; bet 1 unit flat if EV >= threshold. CLV = p_pinnacle_close * soft_odds_taken - 1. 95% CIs: match-day cluster bootstrap, 2,000 resamples.

| Soft book | EV thr | Bets | Hit | Avg odds | ROI | 95% CI (day) | CLV vs Pinnacle close [95% CI] | Max DD (units) |
| :--- | :---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| Bet365 | >=0% | 433 | 36.0% | 4.09 | **+7.86%** | [-10.12%, +25.76%] | **-0.12%** [-0.98%, +0.74%] | 18.8 |
| Bet365 | >=1% | 188 | 29.3% | 5.18 | +21.65% | [-11.95%, +56.57%] | -0.31% | 11.4 |
| Bet365 | >=2% | 87 | 24.1% | 6.17 | +13.89% | [-32.21%, +67.22%] | -1.83% | 12.5 |
| Bet365 | >=3% | 48 | 22.9% | 6.66 | +27.15% | [-39.69%, +104.85%] | -0.64% | 15.0 |
| Bet365 | >=5% | 10 | 20.0% | 11.22 | +62.50% | n<20 | +1.58% | 4.0 |
| William Hill | >=0% | 279 | 35.1% | 4.92 | **-10.81%** | [-28.67%, +8.97%] | -0.69% | 50.8 |
| William Hill | >=2% | 69 | 11.6% | 8.26 | -50.43% | [-85.22%, -6.25%] | -2.18% | 43.5 |
| Max | >=0% | 8,271 | 41.3% | 3.36 | **+0.42%** | [-2.48%, +3.33%] | +1.62% [+1.45%, +1.79%] | 93.2 |
| Max | >=2% | 2,414 | 34.0% | 4.42 | -1.95% | [-8.27%, +4.59%] | +3.21% | 112.9 |
| Max | >=5% | 452 | 21.2% | 7.21 | -14.47% | [-31.27%, +3.24%] | +5.62% | 82.8 |
| Market avg | >=0% | 56 | 51.8% | 2.91 | -6.34% | [-31.48%, +21.14%] | -1.54% | 9.3 |

Other devig methods, EV >= 0%: Bet365 multiplicative +2.02% (n=879, CLV -0.25%), Shin +7.98% (n=464, CLV -0.37%). William Hill multiplicative -18.57%, Shin -20.64%. Max multiplicative -3.34% (CLV +2.47%), Shin -1.08%.

**Bet365 by season (EV >= 0%)**: 2021-22 +5.2% (n=140), 2022-23 +16.0% (73), 2023-24 +14.7% (92), 2024-25 +1.0% (93), 2025-26 +2.0% (35). CLV by season: -0.6%, +1.2%, +0.2%, -0.2%, -1.7%. By outcome: draws +17.5% (n=181), home +5.3% (133), away -4.0% (119). Odds <= 3.0: **-18.6%** (n=125); odds > 5: +22.2% (n=99). The profit sits in draws and longshots, the highest-variance bets, and CLV is ~0 everywhere.

**Why the Bet365 profit is not an edge:** the closing Pinnacle line implies about 154.8 winners out of these 433 bets; 156 actually won. Realised ROI exceeds CLV by +8.0 pts, CI [-9.8, +25.7]. If Bet365 pre-close prices were genuinely better than the eventual sharp close, CLV would be positive. It is not.

**Max CLV does not convert:** Max bets beat the Pinnacle close by +1.6% to +5.6% on paper, yet realised ROI is ~0 or negative, and longshots (odds > 5) at Max lose -9.0% (EV>=0) to -33.0% (EV>=2%) despite positive CLV. Part of "Max" is outlier or stale prices, and part is prices at books that are themselves sharp.

---

## 4. Test 2: closing Pinnacle vs closing soft books (power devig)

| Soft book | EV thr | Bets | ROI | 95% CI (day) | CLV (= EV at close) |
| :--- | :---: | ---: | ---: | :---: | :---: |
| Bet365 close | >=0% | 598 | **-12.43%** | **[-23.28%, -0.52%]** | +1.73% |
| Bet365 close | >=2% | 155 | -9.03% | [-31.45%, +16.81%] | +4.69% |
| William Hill close | >=0% | 707 | +4.60% | [-7.14%, +16.49%] | +2.00% |
| William Hill close | >=2% | 227 | +1.37% | [-20.74%, +25.32%] | +4.51% |
| Max close | >=0% | 11,442 | **-0.08%** | [-2.24%, +2.13%] | +2.91% |
| Max close | >=2% | 5,550 | -1.21% | [-5.30%, +3.11%] | +5.04% |
| Max close | >=5% | 1,939 | +0.83% | [-7.30%, +9.24%] | +8.44% |
| Market avg close | >=0% | 333 | -7.63% | [-19.95%, +4.65%] | +1.67% |

At the close, Bet365 prices that beat Pinnacle's no-vig close lose significantly. William Hill close is mildly positive but not significant, and WH is gone from the data after March 2025. Max close is flat. Because the Max edge over Bet365 is mostly the difference between "best of many books" and one mainstream book, and Max is ~0 while Bet365 is negative, the synchronous close shows **no exploitable soft-book mispricing at mainstream books**; the apparent Max CLV again fails to turn into realised profit (Max close EV>=0: realised minus CLV = -3.0 pts, CI [-5.2, -0.7]).

---

## 5. Post-Pinnacle period (Betfair Exchange proxy, 1,596 matches)

| Signal | Soft book | EV thr | Bets | ROI | 95% CI (day) |
| :--- | :--- | :---: | ---: | ---: | :---: |
| BFE pre-close | Bet365 | >=0% | 24 | -35.5% | [-93.3%, +36.4%] |
| BFE pre-close | Max | >=0% | 403 | +1.6% | [-15.9%, +21.2%] (2025-26 -23.1%, 2026-27 +22.3%) |
| BFE close | Bet365 close | >=0% | 64 | +11.8% | [-27.0%, +56.2%] |
| BFE close | Max close | >=0% | 618 | -2.5% | [-12.8%, +8.2%] |

Nothing here is distinguishable from zero, and the samples are small.

---

## 6. Walk-forward threshold selection (power devig)

For each season from 2022-23 on, pick the EV threshold with the best ROI on all prior seasons (min 100 bets), then bet the next season.

| Strategy | Pooled OOS bets | Pooled OOS ROI | 95% CI (day) | CLV |
| :--- | ---: | ---: | :---: | :---: |
| Bet365 pre-close | 221 | +12.50% | [-15.20%, +41.18%] | +0.06% [-1.25%, +1.23%] |
| William Hill pre-close | 144 | +1.83% | [-18.42%, +22.82%] | -0.48% |
| Max pre-close | 5,705 | +1.10% | [-2.39%, +4.74%] | +1.64% |
| Bet365 close | 238 | -13.39% | [-31.71%, +5.69%] | +2.78% |
| Max close | 1,180 | -1.10% | [-11.73%, +10.02%] | +8.70% |

Walk-forward Bet365 pre-close by test season: 2022-23 +16.0%, 2023-24 +14.7%, 2024-25 +15.9%, **2025-26 -16.5%**. Again CLV ~0.

---

## 7. 2021-2026 decay

| Strategy | Season ROI (n) | Slope per season [95% CI] |
| :--- | :--- | :---: |
| Bet365 pre-close EV>=0 | 21-22 +5.2% (140), 22-23 +16.0% (73), 23-24 +14.7% (92), 24-25 +1.0% (93), 25-26 +2.0% (35) | -1.15 pts [-14.0, +11.2] |
| Max pre-close EV>=0 | -1.1% (2,566), +4.1% (1,958), +0.9% (1,872), -1.5% (1,533), -3.5% (342) | -0.41 pts [-3.08, +2.10] |
| Bet365 close EV>=0 | -8.0%, -12.6%, -19.2%, +14.8%, -28.6% | -2.69 pts [-10.7, +4.8] |
| Max close EV>=0 | -0.3%, +3.2%, -1.3%, +0.1%, -12.9% | -1.26 pts [-3.07, +0.56] |

Early (2021-23) vs late (2023-26), power: Max close EV>=0 +1.36% vs -1.86%; Max close EV>=2% +2.08% vs -6.26%; Bet365 pre-close +8.9% vs +6.9%. Every slope is negative except William Hill EV>=0 (which is negative overall). None is significant, but there is no sign of an edge strengthening, and the late Max numbers are worse.

---

## 8. Test 3: stale-line / execution drag

Executed odds = quoted odds x (1 - drag). "Same selection" keeps the original bets and settles at the worse price; "reselected" only bets if EV at the worse price still clears the threshold.

| Strategy | Base ROI | 1% drag | 2% drag | 3% drag | Breakeven drag |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Bet365 pre-close EV>=0 | +7.86% | +6.78% | +5.70% | +4.63% | > 5% on the point estimate, but base CI includes 0 and CLV ~0 |
| Max pre-close EV>=0 | +0.42% | -0.59% | -1.59% | -2.60% | **0.41%** |
| Max pre-close EV>=2% | -1.95% | -2.93% | -3.91% | -4.89% | 0% |
| Bet365 close EV>=0 | -12.43% | -13.31% | -14.18% | -15.06% | 0% |
| Max close EV>=0 | -0.08% | -1.08% | -2.08% | -3.08% | 0% |
| William Hill pre-close EV>=0 | -10.81% | -11.71% | -12.60% | -13.49% | 0% |

Any strategy other than the unconfirmed Bet365 pre-close is wiped out by well under 1% of adverse line movement. Pre-closing snapshots are 1-3 days before kickoff, so in practice you would be racing line moves for hours or days, not seconds.

---

## 9. Test 4: practicality, bankroll, and limiting

| Strategy | Bets / season | Flat profit / season (units) | $ per season at $10 / $50 / $100 flat | Quarter-Kelly from $1,000: final | Median Kelly stake |
| :--- | ---: | ---: | :---: | :---: | ---: |
| Bet365 pre-close EV>=0 | 86.6 | +6.81 | +$68 / +$340 / +$681 | $1,063.70 (+6.4% over 5 seasons) | $1.00 |
| Bet365 pre-close EV>=2% | 17.4 | +2.42 | +$24 / +$121 / +$242 | $1,059.56 | $2.01 |
| Max pre-close EV>=0 | 1,654 | +6.87 | +$69 / +$343 / +$687 | $2,371 (44% max DD) | $2.31 |
| William Hill pre-close EV>=0 | 69.8 | -7.54 | -$75 / -$377 / -$754 | $950.90 | $1.08 |
| Bet365 close EV>=0 | 119.6 | -14.87 | -$149 / -$743 / -$1,487 | $875.46 | $1.30 |
| Max close EV>=0 | 2,288 | -1.83 | -$18 / -$92 / -$183 | $5,621 (Kelly weights; flat ROI -0.08%, 45% max DD) | $4.48 |

Blunt read on practicality:
- **Volume is tiny at single soft books.** Bet365 gives ~1.9 qualifying bets a week across five leagues. Even granting the +7.9% point estimate, $50 flat stakes earn ~$340 a season.
- **Quarter-Kelly stakes are $1-2 on a $1,000 bankroll** because the estimated edges are small and the odds are long. Scaling the bankroll scales stakes linearly, which runs straight into limits.
- **Account limiting.** Soft books restrict or close accounts that consistently take prices above the sharp line. A strategy whose only candidate edge is ~87 bets a season at one book cannot survive stake limits, and the Max strategy needs accounts at whichever book happens to post the outlier price, which is exactly the profile books limit. Nothing in this dataset identifies the book behind Max or its stake limits.
- **The Max "edge" is not executable as a single account** and its composition changed in 2025-26.

---

## 10. Verdict

**NO-GO.** Sharp-vs-soft line shopping on free football-data.co.uk prices does not show a statistically significant, CLV-confirmed out-of-sample ROI:
- Bet365 pre-close is positive on paper (+7.9%, walk-forward +12.5%) but its day-clustered CI spans zero and **CLV vs Pinnacle close is ~0**, so it is variance, not a sharp-vs-soft edge.
- William Hill pre-close loses; Bet365 close loses significantly (-12.4%).
- Market max is ~0 realised ROI at both snapshots despite +1.6% to +2.9% CLV, and is not a single executable book.
- Execution drag of <1% kills every non-negative strategy except the unconfirmed Bet365 one.
- Capacity is ~87 bets/season at Bet365, and soft-book limiting caps it further.

## 11. Unanswered questions and remaining tests

- **US soft books (DraftKings, FanDuel, BetMGM)**: not in this dataset. US books shade recreational sides and player props differently from European 1X2, and props/alt lines are where soft-book errors are usually claimed. Testing them needs a free historical US odds archive with timestamps; none was used here.
- **True opening lines and intraday timestamps**: football-data gives one pre-closing snapshot and one close. Whether soft books lag Pinnacle moves intraday (stale-line latency) cannot be measured from these files.
- **Other sports / markets**: totals and Asian handicaps are in the same files (Pinnacle O/U and AH columns) and were not tested here; lower-tier leagues may be softer but have lower limits.
- **Stake limits**: no public data on when or how fast books limit; the practicality section is therefore qualitative on that point.
