# Lower-Tier Soccer + Over/Under 2.5 + Asian Handicap Sharp-vs-Soft Line Shopping Falsification

**Verdict: NO-GO for executable single-book (Bet365) line shopping in every market and tier. CONDITIONAL only for lower-tier market-max prices, which are not one book.**

Across **37,286 matches** (Big 5: 9,652; 14 lower-tier/smaller leagues: 27,634; 2021-22 through 2026-27 to 23 Dec 2026), betting Bet365 prices that look +EV against devigged Pinnacle never produces a day-clustered 95% CI above zero, in 1X2, Over/Under 2.5, or Asian handicap, at either snapshot. Several lower-tier **market-max** cells are positive with CIs above zero (lower-tier Max pre-close AH +4.32% [+2.4%, +6.3%]; Max close 1X2 +3.60%, O/U +2.99%, AH at EV>=2% +3.61%), but \`Max\` is the best price across a changing panel of books (including Pinnacle/exchanges through 2024-25), not an account you can hold, and the lower-tier Max pre-close AH result has **negative** same-line CLV (-0.25%).

Cost: **$0 live capital, $0 BigQuery, $0 paid APIs** (84 free football-data.co.uk CSV downloads; Big-5 files reused from \`data/spl94/\`). Offline only.

Script: \`research/lower_tier_ah_totals_falsification.py\` (writes \`data/spl97/results.json\`, gitignored).

---

## 1. Data, timing, coverage

Source: \`https://www.football-data.co.uk/mmz4281/{season}/{league}.csv\`.
- Big 5 (reused from \`data/spl94/\`): E0, SP1, D1, I1, F1.
- Lower-tier / smaller (cached in \`data/spl97/\`): E1 Championship, E2 League One, E3 League Two, D2 2. Bundesliga, SP2 Segunda, I2 Serie B, F2 Ligue 2, N1 Eredivisie, B1 Belgium, P1 Portugal, T1 Turkey, G1 Greece, SC0 Scottish Premiership, SC1 Scottish Championship.

**Timing caveat:** non-"C" columns are a synchronous snapshot taken Friday afternoon for weekend games and Tuesday afternoon for midweek games (1-3 days before kickoff), not true opening odds. "C" columns are closing odds.

**Pinnacle dropout:** last Pinnacle closing price is **14 Jan 2026** in all three markets. Pinnacle closing coverage, all 19 leagues:

| Season | Matches | Pinnacle close 1X2 / O-U / AH | Betfair Exchange close (1X2) |
| :--- | ---: | :---: | :---: |
| 2021-22 | 6,956 | 6,955 / 6,951 / 6,954 | 0 |
| 2022-23 | 6,918 | 6,888 / 6,873 / 6,888 | 0 |
| 2023-24 | 6,887 | 6,887 / 6,867 / 6,887 | 0 |
| 2024-25 | 6,769 | 6,769 / 6,751 / 6,768 | 6,768 |
| 2025-26 | 6,734 | 2,674 / 2,666 / 2,675 | 6,326 |
| 2026-27 | 3,022 | 0 / 0 / 0 | 3,020 |
| **Total** | **37,286** | **30,173 / 30,108 / 30,172** | 16,114 |

Primary results are **Pinnacle-only**. Betfair Exchange (BFE) is used as a stand-in **only on matches where Pinnacle is absent**, reported separately.

**BFE stand-in is only verified at the close, and weakly for lower-tier AH.** Overlap of Pinnacle and BFE, power-devigged:

| Market | Snapshot | Big 5 mean abs prob diff / corr | Lower-tier mean abs prob diff / corr | Lower-tier BFE overround |
| :--- | :--- | :---: | :---: | :---: |
| 1X2 | pre | 0.52 pts / 0.9993 | **2.09 pts / 0.893** | 1.087 |
| 1X2 | close | 0.57 pts / 0.9989 | 0.70 pts / 0.997 | 1.008 |
| O/U 2.5 | pre | 0.61 pts / 0.990 | **1.55 pts / 0.856** | 1.066 |
| O/U 2.5 | close | 0.77 pts / 0.994 | 0.82 pts / 0.990 | 1.009 |
| AH | pre | 0.54 pts / 0.938 | **0.91 pts / 0.690** | 1.030 |
| AH | close | 0.74 pts / 0.897 | 0.91 pts / 0.848 | 1.008 |

Pre-closing BFE on lower tiers is a thin, wide market and is **not** a reliable sharp reference. BFE-stand-in results below are therefore weak evidence either way.

**Data-quality fix, market-max AH:** pre-closing \`MaxAHA\` contains placeholder values (**22.00** on 28 Nov-2 Dec 2025 across many leagues, **199.00** on 30 Dec 2025), which also leak into \`AvgAHA\` (e.g. 5.27, 34.77). Unfiltered, these produced absurd "edges" (lower-tier pre-close Max AH EV>=5%: +158% ROI, +252% CLV). Any Max AH quote more than 1.5x the market average on the same side is dropped: **121 pre-closing** and **1 closing** match. All Max AH numbers below are after this filter.

**Market-max composition changed.** Through 2024-25, \`Max\` >= Pinnacle on ~99.7-99.9% of outcomes in all three markets and its overround is ~1.00-1.02 (it includes Pinnacle and exchange-like prices). In 2025-26 \`Max\` >= Pinnacle on only 73% (1X2), 56% (O/U), 43% (AH) pre-close, and its overround rises to ~1.03-1.04. \`Max\` is never a single book.

---

## 2. Method

- **Sharp probability:** Pinnacle devigged with the **power** method (primary), multiplicative and Shin as checks.
- **Bet rule:** bet side *j* at the soft price if \`p_sharp_j * odds_soft_j - 1 >= threshold\`, thresholds 0%, 2%, 3%, 5%. Flat 1-unit stakes. For AH, \`p * odds - 1\` is proportional to true expected profit for half, whole and quarter lines (fair AH odds satisfy 1/o_H + 1/o_A = 1 at zero EV), so the EV>=0 sign rule is exact; thresholds are on this proxy.
- **AH settlement (exact):** quarter lines split the stake over the two adjacent lines, giving full win, half win, push, half loss, full loss. Unit tests pass (e.g. home -0.25 on a draw = -0.5; home +0.25 on a draw = +(o-1)/2; whole-ball push = 0). football-data quotes every book at one market handicap per snapshot (\`AHh\` pre, \`AHCh\` close).
- **CLV:** \`p_sharp_close * odds_taken - 1\`. For pre-close AH, same-line CLV is only defined when \`AHCh == AHh\` (about 55-60% of bets). A secondary model CLV handles line moves: independent Poisson fitted to closing sharp 1X2 + O/U 2.5, anchored to the closing sharp AH price at \`AHCh\` (model vs sharp close AH prob: mean abs diff 1.0 pts, corr 0.89). For **closing** bets, "CLV" is the selected edge vs the sharp close and is >= 0 by construction, so it is not evidence.
- **Uncertainty:** match-day clustered bootstrap, 2,000 resamples.
- **Walk-forward:** threshold chosen on prior seasons (min 100 bets), scored on the next season, pooled from 2022-23 on.
- **Execution drag:** executed odds = 1 + (quoted odds - 1) * (1 - drag), same selection.

Blind baseline (bet every side, flat): lower-tier Bet365 1X2 -8.0% / -8.1% close; O/U -5.5%; AH -3.4%. Lower-tier Pinnacle 1X2 -5.5%, AH -2.7%.

---

## 3. Primary results, Pinnacle reference, EV >= 0, power devig

ROI and CLV in % per unit staked; CI = match-day bootstrap 95%.

### Lower-tier (14 leagues)

| Market | Snapshot | Book | Bets | ROI [95% CI] | CLV [95% CI] | Max DD (units) |
| :--- | :--- | :--- | ---: | :---: | :---: | ---: |
| 1X2 | pre | Bet365 | 2,667 | **+5.36 [-1.0, +11.6]** | **-0.04 [-0.4, +0.3]** | 55.1 |
| 1X2 | pre | Max | 13,229 | +2.81 [+0.5, +5.1] | +1.00 [+0.9, +1.1] | 81.0 |
| 1X2 | close | Bet365 | 2,715 | +3.42 [-2.5, +9.1] | (n/a, close) | 46.9 |
| 1X2 | close | Max | 21,545 | +3.60 [+1.9, +5.4] | (n/a) | 65.5 |
| O/U 2.5 | pre | Bet365 | 296 | **-0.65 [-11.6, +10.1]** | +1.23 [+0.4, +2.0] | 18.2 |
| O/U 2.5 | pre | Max | 4,983 | +0.92 [-1.9, +3.6] | +1.39 [+1.2, +1.6] | 85.3 |
| O/U 2.5 | close | Bet365 | 445 | +5.52 [-2.8, +14.1] | (n/a) | 12.2 |
| O/U 2.5 | close | Max | 11,304 | +2.99 [+1.2, +4.7] | (n/a) | 56.8 |
| AH | pre | Bet365 | 601 | **+2.03 [-5.2, +9.4]** | **-0.62 [-1.4, +0.1]** same-line (n=335); model incl. moves +0.86 [+0.1, +1.6] | 16.3 |
| AH | pre | Max | 7,622 | +4.32 [+2.4, +6.3] | **-0.25 [-0.4, -0.1]** same-line (n=4,503); model +0.62 [+0.4, +0.8] | 29.9 |
| AH | close | Bet365 | 1,004 | +0.64 [-4.7, +6.0] | (n/a) | 11.2 |
| AH | close | Max | 13,838 | +1.41 [-0.0, +2.8] | (n/a) | 43.3 |

### Big 5 (for comparison with 7904534)

| Market | Snapshot | Book | Bets | ROI [95% CI] | CLV |
| :--- | :--- | :--- | ---: | :---: | :---: |
| 1X2 | pre | Bet365 | 433 | +7.86 [-10.1, +26.6] | -0.12 |
| 1X2 | pre | Max | 8,271 | +0.41 [-2.6, +3.3] | +1.62 |
| 1X2 | close | Bet365 | 598 | -12.43 [-23.3, -0.5] | (n/a) |
| 1X2 | close | Max | 11,442 | -0.08 [-2.2, +2.1] | (n/a) |
| O/U 2.5 | pre | Bet365 | 91 | -14.89 [-40.7, +13.3] | +2.57 |
| O/U 2.5 | pre | Max | 2,823 | -0.87 [-4.4, +2.6] | +1.47 |
| O/U 2.5 | close | Bet365 | 263 | -6.06 [-20.3, +7.3] | (n/a) |
| O/U 2.5 | close | Max | 6,392 | +0.87 [-1.2, +2.9] | (n/a) |
| AH | pre | Bet365 | 138 | -0.25 [-14.0, +13.9] | -1.40 |
| AH | pre | Max | 2,850 | +0.77 [-2.5, +4.0] | +0.07 |
| AH | close | Bet365 | 513 | -1.79 [-9.5, +5.5] | (n/a) |
| AH | close | Max | 6,742 | +1.38 [-0.4, +3.2] | (n/a) |

Big-5 1X2 reproduces 7904534 exactly. Big-5 O/U and AH add nothing: every Bet365 CI spans or sits below zero.

### Higher thresholds, lower tier, Pinnacle reference

| Market | Snapshot | Book | EV>=2% ROI [CI] | EV>=3% ROI [CI] | EV>=5% ROI [CI] |
| :--- | :--- | :--- | :---: | :---: | :---: |
| 1X2 | pre | Bet365 | +1.74 [-10.3, +14.2] (851) | +8.54 [-7.8, +26.4] (503) | +8.06 [-20.9, +35.1] (195) |
| 1X2 | close | Bet365 | +3.72 [-6.3, +14.4] (943) | +6.29 [-6.9, +19.9] (567) | +5.08 [-12.3, +24.6] (245) |
| O/U | close | Bet365 | +10.80 [-2.1, +22.6] (185) | +11.53 [-2.8, +25.6] (130) | +7.54 [-18.9, +32.8] (59) |
| AH | pre | Bet365 | +4.38 [-10.3, +19.2] (132) | -3.31 [-22.7, +16.8] (78) | -17.58 [-42.7, +9.9] (37) |
| AH | close | Bet365 | +3.15 [-4.4, +10.3] (483) | +3.43 [-5.7, +12.6] (369) | +2.17 [-9.7, +14.6] (215) |
| AH | pre | Max | +8.19 [+3.7, +12.9] (1,289) | +12.22 [+4.5, +19.4] (520) | +7.27 [-8.2, +22.2] (126) |
| AH | close | Max | +3.61 [+1.0, +6.2] (4,939) | +5.43 [+2.3, +8.5] (3,263) | +8.57 [+4.2, +13.0] (1,584) |
| 1X2 | close | Max | +4.81 [+1.8, +7.8] (10,360) | +4.51 [+0.5, +8.3] (7,011) | +6.96 [+0.9, +13.3] (3,378) |
| O/U | close | Max | +4.93 [+2.0, +7.8] (4,391) | +5.60 [+2.0, +9.1] (2,680) | +9.03 [+2.8, +15.3] (1,015) |

No Bet365 threshold cell has a CI above zero.

---

## 4. Betfair Exchange stand-in (matches without Pinnacle, Jan 2026 onward), EV >= 0

| Market | Snapshot | Tier | Book | Bets | ROI [95% CI] | CLV |
| :--- | :--- | :--- | :--- | ---: | :---: | :---: |
| 1X2 | pre | lower | Bet365 | 445 | -3.18 [-17.1, +10.2] | -5.06 |
| 1X2 | pre | lower | Max | 1,769 | +3.35 [-2.6, +9.3] | -0.22 |
| 1X2 | close | lower | Bet365 | 256 | -0.62 [-19.6, +18.5] | (n/a) |
| 1X2 | close | lower | Max | 1,754 | +4.59 [-2.5, +10.7] | (n/a) |
| O/U | pre | lower | Bet365 | 433 | -8.60 [-18.6, +0.6] | -4.43 |
| O/U | pre | lower | Max | 739 | -0.37 [-7.8, +6.7] | -2.08 |
| O/U | close | lower | Bet365 | 71 | -2.62 [-25.5, +19.0] | (n/a) |
| O/U | close | lower | Max | 566 | -3.36 [-13.0, +4.8] | (n/a) |
| AH | pre | lower | Bet365 | 135 | +0.14 [-13.4, +13.8] | -1.24 |
| AH | pre | lower | Max | 289 | +1.38 [-7.9, +10.0] | -0.92 |
| AH | close | lower | Bet365 | 153 | +4.66 [-8.9, +18.1] | (n/a) |
| AH | close | lower | Max | 477 | +10.42 [+2.0, +18.3] | (n/a) |

Bet365 after Pinnacle disappears is negative or flat in every lower-tier pre-close market, with negative CLV. The one CI above zero (AH close Max, 477 bets) is a Max cell in a period when the Max panel no longer includes sharp books, and its higher thresholds fall to +2.7% to +4.3% with CIs spanning zero.

---

## 5. Devig sensitivity (lower tier, EV >= 0)

| Cell | Power | Multiplicative | Shin |
| :--- | :---: | :---: | :---: |
| 1X2 pre Bet365 | +5.36 [-1.0, +11.6] | +3.09 [-3.5, +9.9] | +3.93 [-2.9, +10.4] |
| 1X2 pre Max | +2.81 [+0.5, +5.1] | **-0.79 [-3.8, +2.1]** | +2.33 [-0.3, +5.1] |
| 1X2 close Max | +3.60 [+1.9, +5.4] | +0.71 [-1.5, +2.7] | +3.55 [+1.8, +5.5] |
| O/U close Max | +2.99 [+1.2, +4.7] | +2.78 [+1.0, +4.6] | +3.13 [+1.5, +4.9] |
| AH pre Max | +4.32 [+2.4, +6.3] | +3.54 [+1.5, +5.5] | +4.34 [+2.4, +6.4] |
| AH close Max | +1.41 [-0.0, +2.8] | +1.77 [+0.4, +3.2] | +1.59 [+0.3, +3.1] |

The lower-tier 1X2 pre-close Max positive is devig-dependent (multiplicative flips it negative and Shin's CI touches zero).

---

## 6. Walk-forward threshold selection (power, pooled out-of-sample from 2022-23)

| Cell | Lower-tier pooled OOS ROI [95% CI] | Bets |
| :--- | :---: | ---: |
| 1X2 pre Bet365 | +0.75 [-20.2, +22.9] | 324 |
| 1X2 close Bet365 | +4.31 [-9.3, +18.0] | 551 |
| O/U pre Bet365 | -7.50 [-22.0, +7.5] | 175 |
| O/U close Bet365 | +7.02 [-2.6, +17.3] | 322 |
| AH pre Bet365 | +0.79 [-8.8, +10.8] | 326 |
| AH close Bet365 | +1.30 [-7.2, +8.9] | 456 |
| 1X2 close Max | +6.12 [+0.9, +11.5] | 3,917 |
| O/U close Max | +8.31 [+2.7, +14.2] | 1,104 |
| AH pre Max | +10.01 [+0.4, +19.2] | 321 |
| AH close Max | +10.58 [+5.0, +16.1] | 1,037 |

Walk-forward does not rescue Bet365 anywhere. It does keep the lower-tier Max cells positive, which is the CONDITIONAL part.

---

## 7. 2021-2026 decay (EV >= 0, Pinnacle reference)

| Cell | Season ROI (n) | Slope per season [95% CI] |
| :--- | :--- | :---: |
| Lower 1X2 pre Bet365 | 21-22 +5.2 (805), 22-23 +0.8 (645), 23-24 +8.7 (676), 24-25 +14.8 (439), 25-26 -27.2 (102) | +0.18 [-5.1, +5.4] pts |
| Lower 1X2 pre Max | +4.6, +0.2, +6.9, -1.0, +0.5 | -0.93 [-2.8, +0.9] |
| Lower 1X2 close Max | +2.8, +6.0, +3.3, +4.2, -4.2 | -0.48 [-1.9, +1.1] |
| Lower O/U close Max | +2.1, +1.0, +5.6, +3.5, +0.6 | +0.65 [-0.8, +2.0] |
| Lower AH pre Max | +5.0, +2.5, +6.6, +2.1, +10.7 | +0.02 [-1.5, +1.6] |
| Lower AH close Max | +1.3, +2.7, +1.2, +0.5, +0.0 | -0.36 [-1.5, +0.8] |
| Lower AH pre Bet365 | +3.5 (275), -4.6 (170), +17.7 (54), -6.3 (32), +4.2 (70) | +0.33 [-4.7, +6.0] |

No slope is significant. Lower-tier Max close 1X2 and AH drift toward zero by 2025-26, consistent with the Max panel losing sharp books.

---

## 8. Execution drag (same selection; executed odds = 1 + (odds - 1) * (1 - drag))

| Cell | Base ROI | 0.5% | 1% | 2% | 3% | Breakeven drag |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Lower 1X2 pre Bet365 EV>=0 | +5.36 | +5.02 | +4.68 | +4.00 | +3.31 | >5% (CI spans 0) |
| Lower 1X2 pre Max EV>=0 | +2.81 | +2.51 | +2.20 | +1.58 | +0.97 | 4.6% |
| Lower O/U pre Bet365 EV>=0 | -0.65 | -0.88 | -1.11 | -1.57 | -2.02 | 0% |
| Lower O/U pre Max EV>=0 | +0.92 | +0.68 | +0.44 | -0.04 | -0.52 | 1.9% |
| Lower AH pre Bet365 EV>=0 | +2.03 | +1.83 | +1.62 | +1.21 | +0.79 | 4.9% (CI spans 0) |
| Lower AH pre Max EV>=0 | +4.32 | +4.10 | +3.88 | +3.44 | +3.00 | >5% |
| Lower AH close Max EV>=0 | +1.41 | +1.20 | +0.98 | +0.55 | +0.11 | 3.3% |
| Lower AH close Bet365 EV>=0 | +0.64 | +0.43 | +0.21 | -0.21 | -0.63 | 1.5% |

Drag is not what kills Bet365; the absence of significant ROI and CLV is.

---

## 9. Verdict

**NO-GO** for executable single-book sharp-vs-soft shopping:
- **Bet365, lower tier:** 1X2 pre +5.36% [-1.0, +11.6] with CLV -0.04%; O/U pre -0.65%; AH pre +2.03% with same-line CLV -0.62%; all closing Bet365 cells span zero. Walk-forward OOS: +0.75%, +4.31%, -7.50%, +7.02%, +0.79%, +1.30%, all CIs span zero.
- **Bet365, Big 5 O/U and AH:** negative or flat.
- **Post-Pinnacle BFE stand-in:** Bet365 negative or flat with negative CLV.

**CONDITIONAL**, not actionable as-is: lower-tier **market-max** prices show positive ROI with CIs above zero in several cells (pre AH +4.32% [+2.4, +6.3], close 1X2 +3.60% [+1.9, +5.4], close O/U +2.99% [+1.2, +4.7], close AH EV>=2% +3.61% [+1.0, +6.2]), and walk-forward keeps them positive. But:
1. \`Max\` is the best of a panel, not a book; capturing it needs accounts at many books, and soft books limit winners.
2. Through 2024-25 \`Max\` includes Pinnacle/exchange prices; from 2025-26 the panel changed.
3. Lower-tier pre AH Max has **negative** same-line CLV (-0.25%), so its profit is not confirmed by the closing sharp line.
4. Lower-tier pre 1X2 Max is devig-dependent.
5. Closing bets cannot actually be placed at the recorded closing price after seeing it; treat closing cells as upper bounds.

To upgrade the CONDITIONAL, the next test is to identify which individual books make up \`Max\` on lower-tier AH/O-U (per-book columns exist for some books, e.g. B365, and older files carry more books) and re-run on a single holdable book, with a stake-limit haircut.

## 10. Unanswered questions and remaining tests

- Which book supplies the lower-tier Max price, and is it a book that accepts meaningful stakes?
- True opening lines and intraday timestamps are not in football-data; stale-line latency cannot be measured here.
- US books and player props are not in this dataset.
- Per-book AH lines can differ from the market line \`AHh\`; football-data records one line, so cross-line AH shopping is not testable from these files.
