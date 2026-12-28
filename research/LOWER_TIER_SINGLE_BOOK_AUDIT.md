# Lower-Tier Market Max: Single-Book Decomposition Audit

**Verdict: NO-GO. Lower-tier market-max is a non-executable multi-book / outlier-panel artifact, not an executable single-book or 2-3 book edge.**

The CONDITIONAL lower-tier \`Max\` cells from \`28c41d2\` (pre-close 1X2 +2.81%, pre-close AH +4.32%, close 1X2 +3.60%, close O/U 2.5 +2.99%) are reproduced exactly here. Decomposing them by book shows:

1. **\`Max\` is usually not offered by any named book.** On lower-tier 1X2, \`Max\` is strictly higher than every named soft book on **64.6%** of pre-closing outcomes and **69.3%** of closing outcomes (79-88% in 2021-24). Even counting Pinnacle and Betfair Exchange as named, it is still above all of them on 40.8% (pre) and 43.3% (close).
2. **The Max profit sits on prices no named book offered.** Of the pre-closing Max 1X2 bets, 67.3% were at a price above every named soft book; taking those same selections at the best named soft book returns **-2.12%**. At the close, 76.8% of Max bets were above every named soft book, and the same selections at the best named soft book return **-1.29%**. For O/U and AH, 90-95% of Max bets are above B365/Pinnacle/BFE, and the same selections at Bet365 return -4.30% (O/U pre), -3.54% (O/U close) and -3.00% (AH close).
3. **No single executable book clears the bar with confirming CLV.** Across 14 named soft books and both snapshots, the only pre-closing single-book CI above zero is Interwetten, **+7.11% [+1.1, +13.1]** (1,075 bets), but its CLV is only **+0.39% [-0.1, +0.9]**, and Interwetten disappears from the files after **4 Jan 2024**. William Hill is **+9.12% [+4.5, +14.1]** at the close only; its pre-closing ROI is +1.08% [-7.4, +9.1], and it disappears after March 2025. Closing prices are recorded after the fact and are upper bounds, not executable quotes.
4. **No pre-specified 2-3 book portfolio has a pre-closing CI above zero**, and every portfolio is flat-to-negative in 2024-26 (e.g. Bet365+Bet&Win pre-close: -0.67% [-10.2, +9.9] in 2024-26).
5. **The best-of-all-named-soft-books upper bound** (5-7 books, more than a realistic 2-3 book portfolio) is +3.93% [+0.3, +7.4] pre-close, but falls to +2.61% [-3.5, +8.5] in 2024-26 and to +0.18% [-4.5, +4.9] under multiplicative devig.

Cost: **$0 live capital, $0 BigQuery, $0 paid APIs.** The 84 cached lower-tier CSVs in \`data/spl97/\` were reused with no re-downloading. One free public fetch of football-data's \`notes.txt\` was used to map bookmaker codes. Offline only.

Script: \`research/lower_tier_single_book_audit.py\` (writes \`data/spl100/results.json\`, gitignored).

---

## 1. Bookmaker inventory (84 lower-tier CSVs, 27,634 matches, 23 Jul 2021 - 23 Dec 2026)

Individual bookmaker columns exist **only for 1X2**. The set of books changes by season:

| Code | Book (football-data notes) | Seasons present | Pre-close matches | Close matches | Mean 1X2 overround (pre) |
| :--- | :--- | :--- | ---: | ---: | ---: |
| B365 | Bet365 | 2021-22 .. 2026-27 | 27,561 | 27,604 | 1.068 |
| BW | Bet&Win | 2021-22 .. 2026-27 (partial 2024-25, to 10 Feb 2025) | 25,604 | 25,575 | 1.073 |
| IW | Interwetten | 2021-22 .. 2023-24 (to 4 Jan 2024) | 12,749 | 12,762 | 1.074 |
| PS | Pinnacle (sharp reference) | 2021-22 .. 2025-26 (to 12 Jan 2026) | 22,075 | 22,119 | 1.041 |
| WH | William Hill | 2021-22 .. 2024-25 (to 27 Mar 2025) | 17,882 | 17,943 | 1.079 |
| VC | VC Bet (notes: now BetVictor) | 2021-22 .. 2023-24 | 15,185 | 15,304 | 1.072 |
| BF | Betfair Sportsbook | 2024-25 only | 5,014 | 5,016 | 1.070 |
| 1XB | 1xBet | 2024-25 only | 4,897 | 5,017 | 1.053 |
| BFD | Betfred | 2025-26 .. 2026-27 | 7,245 | 7,174 | 1.080 |
| BMGM | BetMGM | 2025-26 only | 4,879 | 4,931 | 1.075 |
| BV | BetVictor | 2025-26 .. 2026-27 | 7,035 | 7,148 | 1.082 |
| CL | Coral | 2025-26 only | 3,523 | 3,438 | 1.080 |
| LB | Ladbrokes | 2025-26 only | 3,599 | 3,654 | 1.085 |
| PP | Paddy Power | 2026-27 only | 2,274 | 2,276 | 1.088 |
| SKB | SKB (not listed in football-data notes; likely Sky Bet) | 2026-27 only | 2,274 | 2,276 | 1.109 |
| BFE | Betfair Exchange | 2024-25 .. 2026-27 | 11,855 | 11,977 | 1.076 (close 1.009) |
| Max | Market maximum (panel aggregate) | all | 27,603 | 27,605 | 1.022 (close 1.012) |
| Avg | Market average (panel aggregate) | all | 27,603 | 27,605 | 1.069 |

**O/U 2.5 and Asian handicap:** the only per-book columns are **B365, Pinnacle (\`P\`), Betfair Exchange (\`BFE\`, from 2024-25), Max and Avg**. No other individual book is published for these markets, so they cannot be decomposed by soft book. The only executable soft book to test is Bet365.

Paddy Power and SKB appear only in 2026-27, after Pinnacle stopped (12 Jan 2026), so they cannot be scored against Pinnacle. They are scored against a same-snapshot Betfair Exchange stand-in in section 6.

---

## 2. Method

Same rules as \`28c41d2\`, restricted to the 14 lower-tier / smaller leagues:
- Sharp probability: Pinnacle at the same snapshot, **power** devig (multiplicative and Shin as checks for Max and portfolios).
- Rule: bet side *j* at the book's price if \`p_sharp_j * odds_j - 1 >= 0\`. Flat 1-unit stakes. Portfolios take the best price among their member books on each side.
- CLV: \`p_Pinnacle_close * odds_taken - 1\`. For pre-closing AH, same-line CLV only (where \`AHCh == AHh\`). For closing bets, CLV is the selected edge vs the sharp close and is >= 0 by construction, so it is **not** evidence.
- Uncertainty: match-day clustered bootstrap, 2,000 resamples.
- Splits: **2021-23** = seasons 2021-22 + 2022-23; **2024-26** = seasons 2024-25 + 2025-26 + 2026-27; 2023-24 is shown separately.
- Execution drag: executed odds = 1 + (odds - 1) * (1 - drag), same selection, at 0.5%, 1%, 2%.
- Portfolios were fixed before scoring: Bet365+Bet&Win; Bet365+Bet&Win+William Hill; Bet365+Bet&Win+VC Bet; Bet365+Bet&Win+BetVictor; Bet365+Betfred+BetVictor; Bet365+Bet&Win+Betfred; plus best-of-all-named-soft-books as an upper bound. Pinnacle and Betfair Exchange are excluded from portfolios.
- Max AH placeholder filter from \`28c41d2\` reapplied (83 lower-tier pre-closing matches dropped).

Sanity check: lower-tier Max and Bet365 reproduce \`28c41d2\` exactly (Max pre 1X2 +2.81% on 13,229 bets; Max close 1X2 +3.60% on 21,545; Max pre AH +4.32% on 7,622; Max close O/U +2.99% on 11,304; Bet365 pre 1X2 +5.36% on 2,667).

---

## 3. Lower-tier 1X2, Pinnacle reference, EV >= 0

ROI and CLV are % per unit staked. CI = match-day bootstrap 95%.

### Pre-closing snapshot

| Book / portfolio | Bets | ROI [95% CI] | CLV [95% CI] | 2021-23 ROI (n) | 2024-26 ROI [CI] (n) | ROI at 0.5% / 1% / 2% drag | Breakeven drag |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Bet365 | 2,667 | +5.36 [-1.0, +11.7] | -0.04 [-0.4, +0.3] | +3.26 (1,450) | +6.87 [-6.7, +20.1] (541) | +5.02 / +4.68 / +4.00 | 7.8% (CI spans 0) |
| Bet&Win | 1,333 | +2.71 [-3.4, +9.3] | +0.10 [-0.3, +0.5] | +10.06 (644) | **-13.69 [-25.1, -2.2]** (377) | +2.46 / +2.21 / +1.71 | 5.4% (CI spans 0) |
| Interwetten | 1,075 | **+7.11 [+1.1, +13.1]** | +0.39 [-0.1, +0.9] | +7.85 (906) | n/a (gone Jan 2024) | +6.86 / +6.61 / +6.11 | 14.2% |
| William Hill | 1,253 | +1.08 [-7.4, +9.1] | +1.54 [+0.9, +2.2] | -0.77 (566) | -2.41 [-15.2, +10.8] (448) | +0.78 / +0.49 / -0.11 | 1.8% |
| VC Bet | 659 | **-11.91 [-21.8, -1.5]** | -0.48 [-1.3, +0.3] | -9.96 (488) | n/a | -12.16 / -12.42 / -12.93 | 0% |
| Betfair Sportsbook | 333 | +3.75 [-17.0, +26.5] | -0.18 [-1.8, +1.5] | n/a | +3.75 (333) | +3.39 / +3.03 / +2.30 | 5.2% (CI spans 0) |
| 1xBet | 654 | -1.88 [-12.7, +8.6] | +0.86 [+0.3, +1.4] | n/a | -1.88 (654) | -2.16 / -2.45 / -3.01 | 0% |
| Betfred | 146 | -8.82 [-30.2, +14.3] | -0.72 [-2.0, +0.4] | n/a | -8.82 (146) | -9.08 / -9.34 / -9.86 | 0% |
| BetMGM | 333 | +1.59 [-12.1, +15.0] | +0.56 [-0.2, +1.3] | n/a | +1.59 (333) | +1.27 / +0.95 / +0.32 | 2.5% (CI spans 0) |
| BetVictor | 76 | -26.20 [-54.8, +10.2] | -1.14 [-3.2, +0.7] | n/a | -26.20 (76) | -26.46 / -26.71 / -27.23 | 0% |
| Coral | 199 | -1.24 [-18.5, +17.4] | +0.02 [-1.0, +1.0] | n/a | -1.24 (199) | -1.46 / -1.69 / -2.14 | 0% |
| Ladbrokes | 140 | +6.29 [-15.7, +29.8] | -0.07 [-1.1, +1.0] | n/a | +6.29 (140) | +6.06 / +5.82 / +5.35 | 13.4% (CI spans 0) |
| Paddy Power, SKB | 0 | not scoreable vs Pinnacle | | | | | |
| Betfair Exchange (diagnostic) | 3,844 | -1.34 [-6.1, +3.6] | +0.10 [-0.2, +0.4] | n/a | -1.34 (3,844) | -1.65 / -1.96 / -2.58 | 0% |
| **Market Max** | 13,229 | **+2.81 [+0.4, +5.2]** | +1.00 [+0.9, +1.1] | +2.75 (7,664) | -0.62 [-5.3, +4.2] (2,960) | +2.51 / +2.20 / +1.58 | 4.6% |
| Bet365 + Bet&Win | 3,598 | +4.48 [-0.4, +9.8] | +0.14 [-0.1, +0.4] | +4.78 (1,903) | -0.67 [-10.2, +9.9] (809) | +4.16 / +3.84 / +3.21 | 7.1% (CI spans 0) |
| Bet365 + Bet&Win + William Hill | 4,455 | +4.15 [-0.2, +8.5] | +0.63 [+0.3, +0.9] | +3.71 (2,319) | +0.04 [-8.4, +8.4] (1,121) | +3.83 / +3.51 / +2.88 | 6.6% (CI spans 0) |
| Bet365 + Bet&Win + VC Bet | 3,965 | +2.56 [-1.9, +7.4] | +0.18 [-0.1, +0.4] | +2.40 (2,181) | -0.67 [-10.2, +9.9] (809) | +2.25 / +1.93 / +1.31 | 4.1% (CI spans 0) |
| Bet365 + Bet&Win + BetVictor | 3,625 | +4.55 [-0.4, +9.5] | +0.15 [-0.1, +0.4] | +4.78 (1,903) | -0.17 [-9.9, +10.0] (836) | +4.24 / +3.92 / +3.28 | 7.2% (CI spans 0) |
| Bet365 + Betfred + BetVictor | 2,806 | +5.26 [-0.7, +11.2] | -0.07 [-0.4, +0.3] | +3.26 (1,450) | +6.13 [-5.1, +18.8] (680) | +4.92 / +4.58 / +3.90 | 7.7% (CI spans 0) |
| Bet365 + Bet&Win + Betfred | 3,689 | +4.43 [-0.4, +9.9] | +0.14 [-0.2, +0.4] | +4.78 (1,903) | -0.36 [-9.7, +10.1] (900) | +4.11 / +3.79 / +3.16 | 7.0% (CI spans 0) |
| All named soft books (upper bound) | 6,230 | +3.93 [+0.3, +7.4] | +0.88 [+0.7, +1.1] | +3.74 (2,974) | +2.61 [-3.5, +8.5] (2,082) | +3.62 / +3.31 / +2.69 | 6.3% |

Devig sensitivity, pre-close: Max -0.79% (multiplicative) / +2.33% (Shin); all-named-soft +0.18% / +3.11%; every 2-3 book portfolio has CIs spanning zero under both alternatives.

### Closing snapshot (upper bound: the recorded close cannot be bet after seeing it)

| Book / portfolio | Bets | ROI [95% CI] | 2021-23 ROI (n) | 2024-26 ROI [CI] (n) | ROI at 0.5% / 1% / 2% drag |
| :--- | ---: | :---: | :---: | :---: | :---: |
| Bet365 | 2,715 | +3.42 [-2.3, +9.4] | +3.40 (1,263) | -2.07 [-11.0, +7.4] (841) | +3.09 / +2.77 / +2.11 |
| Bet&Win | 1,597 | +4.67 [-1.0, +10.4] | +7.45 (901) | -0.64 [-10.7, +8.8] (435) | +4.40 / +4.14 / +3.60 |
| Interwetten | 1,420 | +5.61 [-0.1, +11.5] | +9.17 (1,111) | n/a | +5.36 / +5.12 / +4.62 |
| **William Hill** | 2,888 | **+9.12 [+4.5, +14.1]** | +10.01 (1,472) | +6.38 [-1.3, +14.4] (830) | +8.80 / +8.47 / +7.81 |
| VC Bet | 1,129 | +2.08 [-6.1, +10.1] | +0.39 (860) | n/a | +1.77 / +1.46 / +0.83 |
| Betfair Sportsbook | 319 | +5.98 [-13.4, +24.0] | n/a | +5.98 (319) | +5.64 / +5.30 / +4.62 |
| 1xBet | 1,622 | +1.58 [-5.3, +8.8] | n/a | +1.58 (1,622) | +1.28 / +0.98 / +0.38 |
| Betfred | 387 | -7.21 [-18.4, +3.9] | n/a | -7.21 (387) | -7.50 / -7.78 / -8.34 |
| BetMGM | 369 | -11.41 [-24.1, +1.3] | n/a | -11.41 (369) | -11.67 / -11.94 / -12.47 |
| BetVictor | 355 | -8.01 [-21.3, +7.3] | n/a | -8.01 (355) | -8.30 / -8.58 / -9.15 |
| Coral | 319 | -5.05 [-16.5, +5.4] | n/a | -5.05 (319) | -5.30 / -5.54 / -6.04 |
| Ladbrokes | 270 | -4.02 [-14.7, +6.8] | n/a | -4.02 (270) | -4.27 / -4.52 / -5.02 |
| Betfair Exchange (diagnostic) | 7,194 | +1.78 [-2.2, +5.6] | n/a | +1.78 (7,194) | +1.45 / +1.12 / +0.47 |
| **Market Max** | 21,545 | **+3.60 [+1.8, +5.3]** | +4.21 (11,630) | +2.45 [-1.4, +6.7] (5,018) | +3.28 / +2.96 / +2.33 |
| Bet365 + Bet&Win | 3,801 | +2.93 [-1.6, +7.6] | +3.28 (2,016) | -2.19 [-10.3, +6.2] (1,020) | +2.62 / +2.31 / +1.70 |
| Bet365 + Bet&Win + William Hill | 6,087 | **+4.62 [+1.3, +7.9]** | +5.81 (3,149) | +1.09 [-5.0, +7.3] (1,711) | +4.31 / +4.00 / +3.37 |
| Bet365 + Bet&Win + VC Bet | 4,523 | +3.27 [-1.0, +7.5] | +3.60 (2,562) | -2.19 [-10.3, +6.2] (1,020) | +2.96 / +2.65 / +2.03 |
| Bet365 + Bet&Win + BetVictor | 3,878 | +2.46 [-2.1, +7.0] | +3.28 (2,016) | -3.50 [-11.2, +4.8] (1,097) | +2.15 / +1.84 / +1.23 |
| Bet365 + Betfred + BetVictor | 2,923 | +2.73 [-2.6, +8.6] | +3.40 (1,263) | -2.89 [-11.3, +5.5] (1,049) | +2.41 / +2.08 / +1.44 |
| Bet365 + Bet&Win + Betfred | 3,914 | +2.90 [-1.7, +7.7] | +3.28 (2,016) | -1.77 [-9.5, +6.4] (1,133) | +2.59 / +2.28 / +1.67 |
| All named soft books (upper bound) | 9,033 | +3.97 [+1.1, +6.7] | +6.08 (4,130) | +1.13 [-3.4, +5.7] (3,356) | +3.66 / +3.36 / +2.74 |

William Hill closing is the only single-book closing CI above zero. It is not actionable: it is a closing price, William Hill's own pre-closing result is +1.08% [-7.4, +9.1], and William Hill is absent from the files after March 2025. The closing Bet365+Bet&Win+William Hill portfolio inherits the same problems and is +1.09% [-5.0, +7.3] in 2024-26.

---

## 4. Where does the Max price come from?

Share of lower-tier 1X2 outcomes where \`Max\` is strictly above the best named book:

| Season | Pre: Max > all named soft | Close: Max > all named soft | Pre: Max > all named incl. Pinnacle/BFE | Close: Max > all named incl. Pinnacle/BFE |
| :--- | ---: | ---: | ---: | ---: |
| 2021-22 | 81.1% | 83.9% | 68.1% | 71.8% |
| 2022-23 | 80.8% | 88.1% | 58.1% | 69.6% |
| 2023-24 | 79.5% | 86.6% | 53.6% | 66.7% |
| 2024-25 | 57.7% | 65.7% | 23.3% | 16.9% |
| 2025-26 | 31.7% | 32.2% | 12.1% | 6.4% |
| 2026-27 | 45.5% | 44.4% | 13.5% | 6.4% |
| **All** | **64.6%** | **69.3%** | **40.8%** | **43.3%** |

When Max is above the best named soft book, it is on average 3.5% (pre) / 4.6% (close) higher in odds terms. In 2021-24 the named soft books are only 5 (Bet365, Bet&Win, Interwetten, William Hill, VC Bet), so most of the Max panel is unpublished. From 2024-25 Betfair Exchange prices often exceed Max (Max below the best named incl. BFE on 41-78% of outcomes), which means the Max panel no longer consistently includes exchange prices.

**Max bets split by whether the Max price was available at a named soft book:**

| Snapshot | Max bets | Share at Max > all named soft | ROI at Max [CI] | Same selections at best named soft | Share at Max = a named soft book | ROI [CI] |
| :--- | ---: | ---: | :---: | :---: | ---: | :---: |
| Pre-close | 13,229 | 67.3% (8,899) | +1.53 [-1.1, +4.2] | **-2.12%** | 32.7% (4,330) | +5.46 [+1.2, +10.2] |
| Close | 21,545 | 76.8% (16,545) | +3.66 [+1.6, +5.8] | **-1.29%** | 23.2% (5,000) | +3.38 [-0.3, +7.4] |

Pre-close, 236 of Max's 372 profit units come from the 32.7% of bets where a named soft book matched Max; that subset is dominated by 2021-24 and its CLV is only +0.62%. The best-of-all-named rule that captures it (+3.93%) needs every named book and does not hold up in 2024-26.

---

## 5. O/U 2.5 and Asian handicap (only Bet365 is an executable named soft book)

| Market | Snapshot | Price | Bets | ROI [95% CI] | CLV | 2024-26 ROI [CI] (n) |
| :--- | :--- | :--- | ---: | :---: | :---: | :---: |
| O/U 2.5 | pre | Bet365 | 296 | -0.65 [-11.6, +9.6] | +1.23 | -5.63 [-34.7, +18.8] (43) |
| O/U 2.5 | pre | Max | 4,983 | +0.92 [-1.8, +3.6] | +1.39 | -1.61 [-7.8, +5.2] (965) |
| O/U 2.5 | close | Bet365 | 445 | +5.52 [-3.0, +14.3] | (close) | +4.12 [-6.0, +14.2] (295) |
| O/U 2.5 | close | Max | 11,304 | +2.99 [+1.3, +4.6] | (close) | +3.13 [-0.6, +6.8] (2,729) |
| AH | pre | Bet365 | 601 | +2.03 [-5.2, +9.2] | -0.62 (same-line) | +0.87 [-14.6, +18.2] (102) |
| AH | pre | Max | 7,622 | +4.32 [+2.4, +6.2] | -0.25 (same-line) | +3.30 [-1.1, +8.1] (1,333) |
| AH | close | Bet365 | 1,004 | +0.64 [-4.6, +6.0] | (close) | +1.75 [-5.4, +8.9] (584) |
| AH | close | Max | 13,838 | +1.41 [+0.1, +2.7] | (close) | +0.40 [-2.7, +3.4] (3,049) |
| AH | pre | Betfair Exchange (diagnostic) | 1,640 | +4.41 [-0.1, +8.8] | +0.05 | +4.41 (1,640) |

How often Max exceeds all named books (B365, Pinnacle, BFE) on O/U and AH: pre O/U 56.3%, close O/U 54.9%, pre AH 52.7%, close AH 55.9% overall. In 2021-24 it is 65-89%; from 2024-25 BFE often exceeds Max.

| Market / snapshot | Max bets above all named | ROI at Max [CI] | Same selections at Bet365 |
| :--- | ---: | :---: | :---: |
| O/U pre | 94.6% (4,714) | +0.84 [-2.0, +3.7] | **-4.30%** |
| O/U close | 92.2% (10,426) | +3.27 [+1.6, +5.0] | **-3.54%** |
| AH pre | 92.9% (7,082) | +4.42 [+2.3, +6.4] | +0.96% |
| AH close | 89.9% (12,435) | +1.64 [+0.2, +3.1] | **-3.00%** |

The lower-tier Max O/U and AH edges exist only at prices Bet365 did not offer, and the books that did offer them are not identified in the files.

---

## 6. Post-Pinnacle diagnostic (Jan 2026 onward, same-snapshot Betfair Exchange stand-in, 1X2)

Weak evidence: lower-tier pre-closing BFE is thin and wide (see \`28c41d2\`).

| Snapshot | Book | Bets | ROI [95% CI] |
| :--- | :--- | ---: | :---: |
| pre | Bet365 | 438 | -4.76 [-19.6, +8.3] |
| pre | Bet&Win | 585 | +4.91 [-6.9, +17.0] |
| pre | Betfred | 392 | -3.27 [-20.1, +12.6] |
| pre | BetVictor | 311 | -10.73 [-29.0, +5.6] |
| pre | Paddy Power | 136 | +1.17 [-27.3, +29.2] |
| pre | SKB | 107 | -5.28 [-31.3, +24.1] |
| pre | Max | 1,753 | +2.85 [-3.2, +8.9] |
| close | Bet&Win | 321 | +19.10 [+6.1, +30.9] |
| close | Bet365 | 256 | -0.62 [-19.0, +18.7] |
| close | Max | 1,754 | +4.59 [-2.4, +10.7] |

The one post-Pinnacle CI above zero (Bet&Win close, 321 bets) is a closing price on a weak reference, with a pre-closing Bet&Win result of +4.91% [-6.9, +17.0] and a Pinnacle-referenced 2024-26 Bet&Win pre-close of -13.69%. It is not evidence of an executable edge.

---

## 7. Verdict

**NO-GO.** Lower-tier market-max is **not** an executable single-book or 2-3 book edge. It is a non-executable multi-book / outlier-panel artifact:
- Most Max prices (65-69% of 1X2 outcomes; 90%+ of O/U and AH Max bets) are higher than any named book, so the supplier is an unpublished book in the panel.
- Repricing the Max selections at the best named book turns them negative in 1X2 pre (-2.12%), 1X2 close (-1.29%), O/U pre (-4.30%), O/U close (-3.54%) and AH close (-3.00%).
- No single named soft book has a pre-closing CI above zero together with confirming CLV. Interwetten (+7.11%) has CLV +0.39% [-0.1, +0.9] and left the data in Jan 2024. William Hill (+9.12%) is closing-only and left in Mar 2025.
- No pre-specified 2-3 book portfolio clears zero pre-close, and all are flat or negative in 2024-26.
- Multiple testing: ~25 book x snapshot cells were scored, so one or two CIs above zero is expected by chance.

This closes the CONDITIONAL left open by \`28c41d2\`.

## 8. Unanswered questions and remaining tests

- Which unpublished books supplied Max in 2021-24 cannot be recovered from these files; identifying them would not make them holdable without checking account limits.
- Paddy Power and SKB (2026-27) cannot be scored against Pinnacle; only the weak BFE stand-in is available.
- Stake limits at soft books are not observable here. They would only reduce any edge, and none was found.
- Intraday timestamps are not in football-data, so stale-line latency remains untestable from these files.
