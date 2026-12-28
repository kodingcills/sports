# Live-Slate Soft-Book +EV Audit: Lower-Hold Markets and Derivatives

**Date:** Monday, December 28, 2026. Three live snapshots at 10:23:49 AM, 10:28:37 AM, and 10:33:21 AM ET (4.8-minute spacing, 9.5-minute span).
**Slate:** 23 events, all matched across all four books: NBA (4), NFL MNF New York Giants @ Detroit Lions (1), NHL (7), NCAAB (11).
**Cost and footprint:** $0 live capital, $0 paid APIs, $0 BigQuery. Read-only public unauthenticated HTTP GETs only. Compressed snapshots in `data/spl148/` (476 KB, gitignored). `src/` untouched.
**Script:** `research/soft_book_derivatives_ev_audit.py`

---

## Executive Verdict: NO-GO

1. **The premise about hold is true.** Pinnacle's median two-way hold on these markets is well below its ~6.3-6.7% on player props: **2.99%** on full-game main sides, **3.35%** on 1st-half mains, **3.69%** on 1st-quarter/1st-period mains, **4.33%** on team totals, and **4.23%** on alternate lines.
2. **The premise about +EV is false.** Lower sharp hold did not produce more soft-book +EV. Soft books charge their own margin on top of the sharp price, and their median margin on these markets is 4.5-7.4%. The median net EV of a matched soft-book side against Pinnacle is **-6.3%**.
3. **Counts at >= +2% worst-case EV vs Pinnacle:** **2 / 3,034 (0.07%)** at T0, **14 / 2,992 (0.47%)** at T1, **2 / 3,034 (0.07%)** at T2. **Zero** sides reached >= +5% in any snapshot. For comparison, player props in the earlier audit had 8 / 1,162 (0.69%) at >= +2%. Lower-hold markets produced *fewer* +EV sides, not more.
4. **The T1 spike was a transient Bovada NCAAB board shift that fully reverted.** At T1, 612 of 869 Bovada NCAAB quotes differed from T0, and 592 of those were back to exactly their T0 prices at T2. Bovada moved NCAAB lines (for example Cornell @ Washington spread -15.5 to -14.5 and total 160.5 to 159.0, Washington State @ LSU spread -19.5 to -20.5) while Pinnacle, FanDuel, and BetRivers did not move, then moved them back. 12 of the 14 T1 >= +2% legs were new Bovada NCAAB legs, and none survived to T2.
5. **Leave-one-out consensus (>= 3 other books) kills almost everything:** **0** sides at >= +1% at T0 and T2, and 2 at T1 (both Bovada NCAAB, both gone at T2).
6. **The only two persistent >= +2% legs are both FanDuel and both fail the consensus check.** Washington State 1st-half moneyline +820 is a longshot where the three devig methods disagree sharply (fair probability 11.1%-14.0%), and its consensus EV is -7.0%. Raptors 1st-half -1.5 at -114 is +2.01% vs Pinnacle but -0.01% vs consensus.

---

## 1. Data and Matching

| Book | Endpoint | Status | Two-way quotes parsed (T0) |
|---|---|---|---|
| Pinnacle (guest API) | `guest.api.arcadia.pinnacle.com/0.1/leagues/{487,889,1456,493}/{matchups,markets/straight}` | 200 | 827 (NBA 300, NFL 59, NHL 181, NCAAB 287) |
| FanDuel NJ | `sbapi.nj.sportsbook.fanduel.com/api/{content-managed-page,event-page}` (period, team-prop, alternate tabs) | 200 | 2,521 |
| BetRivers / Kambi PA | `eu-offering-api.kambicdn.com/offering/v2018/rsiuspa/{listView,betoffer/event}` | 200 | 1,247 |
| Bovada | `www.bovada.lv/services/sports/event/coupon/events/A/description/...` (list payload includes Game Lines and Alternate Lines) | 200 | 1,794 |

Matching rules:
- Exact match on sport, event, period, market type, team (for team totals), and line. No interpolation and no line conversion.
- Spreads are keyed by the home team's handicap. Team totals are keyed by home/away.
- Periods: Pinnacle period 0 = full game, 1 = 1st half (NBA/NFL/NCAAB) or 1st period (NHL), 3 = 1st quarter (NBA/NFL). NHL regulation-time (period 6, 3-way) and all 3-way markets are excluded.
- Only two-way markets are used. A quote needs both sides priced, so one-sided ladders are dropped.
- Market groups: **alt_lines** = the exact line is not Pinnacle's main line for that market. Otherwise **team_totals**, **full_game**, **1H**, or **1Q_1P** (NBA/NFL 1st quarter, NHL 1st period).
- Bovada sometimes lists its main line again under Alternate Lines at a worse price. Duplicates keep the main-line quote.

Hold definition: hold = (q_a + q_b - 1) / (q_a + q_b), the same definition used in the player-prop audit. The overround (q_a + q_b - 1) is also shown.

EV of a soft-book side = p_fair x decimal odds - 1. **Worst-case** p_fair is the minimum of the multiplicative, power, and Shin devigged probabilities for that side.

---

## 2. Hold by Book, Sport, and Market Group (T0, median)

| Book | Sport | Full game | 1H | 1Q / 1P | Team totals | Alt lines |
|---|---|---|---|---|---|---|
| **Pinnacle** | ALL | **2.99%** (n=62) | **3.35%** (26) | **3.69%** (36) | **4.33%** (88) | **4.23%** (615) |
| Pinnacle | NBA | 2.71% | 3.15% | 3.97% | 3.75% | 3.70% |
| Pinnacle | NFL | 2.65% | 3.20% | 3.54% | 3.75% | 3.40% |
| Pinnacle | NHL | 2.80% | n/a | 3.66% | 4.33% | 4.52% |
| Pinnacle | NCAAB | 3.80% | 4.53% | n/a | 5.35% | 4.91% |
| FanDuel | ALL | 4.54% | 4.88% | 5.52% | 5.58% | 4.91% |
| BetRivers | ALL | 4.97% | 7.35% | 7.43% | 7.35% | 6.64% |
| Bovada | ALL | 4.55% | 4.55% | 6.11% | 6.37% | 6.25% |

Pinnacle derivatives are lower-hold than Pinnacle player props (~6.5%), as hypothesized. Soft-book derivatives are not low-hold: BetRivers charges 7.3-7.4% on 1H, 1Q/1P, and team totals, which is more than on player props. The gap between the sharp price and the soft price is what a bettor pays, and it stays around 5-7%.

---

## 3. Net-of-Vig EV vs Pinnacle (worst-case devig)

### By snapshot

| Snapshot | Matched soft sides | EV > 0 | >= +1% | >= +2% | >= +5% | Median EV | Max EV |
|---|---|---|---|---|---|---|---|
| T0 10:23:49 | 3,034 | 47 | 13 | **2** (0.07%) | 0 | -6.29% | +2.24% |
| T1 10:28:37 | 2,992 | 76 | 30 | **14** (0.47%) | 0 | -6.31% | +4.37% |
| T2 10:33:21 | 3,034 | 48 | 11 | **2** (0.07%) | 0 | -6.29% | +2.24% |

Under multiplicative devig alone (not conservative), T0 had 10 sides at >= +2% and 1 at >= +5%. That one is the Washington State 1st-half longshot at +28.8%, which falls to +2.24% under worst-case devig.

### By market group (worst-case EV vs Pinnacle)

| Group | T0 n | T0 >0 / >=1 / >=2 | T0 max | T1 n | T1 >=2 | T2 n | T2 >=2 |
|---|---|---|---|---|---|---|---|
| Full game (main spread/total/ML) | 298 | 5 / 3 / 0 | +1.44% | 294 | 0 | 298 | 0 |
| 1st half (main) | 110 | 3 / 1 / 1 | +2.24% | 110 | 2 | 110 | 1 |
| 1Q / 1P (main) | 184 | 1 / 0 / 0 | +0.43% | 184 | 0 | 184 | 0 |
| Team totals (main, FG and periods) | 386 | 1 / 0 / 0 | +0.05% | 376 | 0 | 384 | 0 |
| Alt spreads / alt totals | 2,056 | 37 / 9 / 1 | +2.01% | 2,028 | 12 | 2,058 | 1 |

### By book

| Book | T0 n | T0 >0 / >=1 / >=2 | T1 >=2 | T2 >=2 | T0 median EV |
|---|---|---|---|---|---|
| FanDuel | 786 | 23 / 6 / 2 | 2 | 2 | -5.84% |
| BetRivers | 998 | 22 / 6 / 0 | 0 | 0 | -6.88% |
| Bovada | 1,250 | 2 / 1 / 0 | 12 | 0 | -6.26% |

### By sport (T0)

| Sport | n | >0 | >=1% | >=2% | Max EV |
|---|---|---|---|---|---|
| NBA | 1,034 | 17 | 4 | 1 | +2.01% |
| NCAAB | 834 | 21 | 7 | 1 | +2.24% |
| NFL (MNF) | 254 | 9 | 2 | 0 | +1.49% |
| NHL | 912 | 0 | 0 | 0 | -0.48% |

NHL had **zero** positive-EV soft-book sides in all three snapshots.

### Leave-one-out consensus (>= 3 other books quoting the exact line)

| Snapshot | n | > 0 | >= +1% | >= +2% | Max |
|---|---|---|---|---|---|
| T0 | 1,800 | 3 | 0 | 0 | +0.93% |
| T1 | 1,800 | 6 | 4 | 2 | +2.94% |
| T2 | 1,812 | 3 | 0 | 0 | +0.93% |

---

## 4. Top Dislocations (worst-case EV vs Pinnacle)

Pinnacle prices are shown as home/away for spreads and moneylines, and over/under for totals. Fair probabilities are for the listed side.

| Snap | Book | Event | Market | Side | Soft odds | Pinnacle | p_mult | p_power | p_shin | EV worst | EV vs LOO consensus |
|---|---|---|---|---|---|---|---|---|---|---|---|
| T1 | Bovada | Washington State @ LSU | FG alt spread +20.5 | WSU +20.5 | -105 | +106 / -126 | 0.5346 | 0.5368 | 0.5360 | **+4.37%** | n/a (<3 others) |
| T1 | Bovada | Cornell @ Washington | FG alt total 159.0 | Over | -110 | -134 / +108 | 0.5436 | 0.5472 | 0.5459 | **+3.78%** | n/a |
| T1 | Bovada | Jackson State @ Mississippi | FG alt spread +34.5 | JSU +34.5 | -110 | +109 / -130 | 0.5416 | 0.5443 | 0.5434 | **+3.39%** | n/a |
| T1 | Bovada | Cornell @ Washington | FG alt total 160.5 | Over | +105 | -113 / -109 | 0.5043 | 0.5046 | 0.5045 | **+3.38%** | +2.94% |
| T1 | Bovada | Cornell @ Washington | 1H total 77.0 (main) | Over | +115 | -102 / -119 | 0.4817 | 0.4803 | 0.4808 | **+3.27%** | n/a |
| T0-T2 | FanDuel | Washington State @ LSU | 1H moneyline | WSU | +820 | -923 / +581 | 0.1400 | 0.1111 | 0.1223 | **+2.24%** | -7.02% (T1: -10.68%) |
| T0-T2 | FanDuel | Pelicans @ Raptors | 1H alt spread -1.5 | Raptors -1.5 | -114 | -128 / +112 | 0.5434 | 0.5456 | 0.5449 | **+2.01%** | -0.01% |
| T0-T2 | BetRivers | Cornell @ Washington | 1H alt spread +8.5 | Cornell +8.5 | -115 | +109 / -132 | 0.5432 | 0.5463 | 0.5452 | +1.55% | n/a |
| T0-T2 | BetRivers | Giants @ Lions | FG alt total 47.5 | Over | -148 | -168 / +145 | 0.6057 | 0.6112 | 0.6094 | +1.49% | -1.27% |
| T0-T2 | BetRivers | Incarnate Word @ Arizona | FG total 152.5 (main) | Over | +102 | -111 / -109 | 0.5022 | 0.5023 | 0.5023 | +1.44% | n/a |
| T0-T2 | FanDuel | Giants @ Lions | 1H alt spread +1.5 | Giants +1.5 | +158 | -166 / +142 | 0.3984 | 0.3927 | 0.3946 | +1.31% | n/a |

The five T1 Bovada rows were back to their T0 prices at T2. For example, WSU +20.5 was -125 at T0, -105 at T1, and -125 at T2 (EV -3.78% at T0 and T2).

---

## 5. Persistence and Price Discovery (T0 -> T1 -> T2)

### T0 legs at >= +2% EV vs Pinnacle (n = 2)

| Leg | T0 EV | T1 EV | T2 EV | Movement |
|---|---|---|---|---|
| FanDuel WSU 1H ML +820 (Pinnacle -923 / +581) | +2.24% | +2.24% | +2.24% | Unchanged at all books except Bovada's 1H ML, which moved at T1 and reverted |
| FanDuel Raptors 1H -1.5 at -114 (Pinnacle -128 / +112) | +2.01% | +2.01% | +2.01% | Unchanged |

Both stayed >= +2% for the full 9.5 minutes, and neither converged. Both fail the leave-one-out consensus (+2.24% vs -7.02%, and +2.01% vs -0.01%). A price that sits unchanged against Pinnacle for 10 minutes in the morning is a standing disagreement between books, not a stale quote that is about to be corrected. It is not evidence of edge without closing-line verification.

### T0 legs at >= +1% EV vs Pinnacle (n = 13)

| Horizon | Still >= +1% | Still > 0 | Unchanged | Soft book moved toward Pinnacle | Pinnacle moved toward soft book | Disappeared |
|---|---|---|---|---|---|---|
| T1 | 10 | 11 | 10 | 1 | 0 | 2 |
| T2 | 11 | 12 | 11 | 1 | 0 | 1 |

- The one soft-book convergence: BetRivers Timberwolves @ Nuggets over 231.5 went from +104 to +102, and EV fell from +1.03% to +0.03%.
- Disappeared: FanDuel Campbell @ Mississippi State alt over 151.5 (gone at T1 and T2). Bovada Jackson State @ Mississippi over 140.0 (gone at T1 during the Bovada NCAAB shift, back at T2).
- **No case of Pinnacle moving toward a soft book** was observed on these markets, unlike the player-prop audit, where 2 of 7 T0 legs lost their edge because Pinnacle moved.

### Legs appearing after T0

- T1: 14 legs at >= +2%, of which 12 were new since T0. All 12 were Bovada NCAAB and all were gone at T2.
- T2: 2 legs at >= +2%, 0 new since T0.

---

## 6. Critical Audit and Limits

**What this audit shows:**
1. Pinnacle's hold on full-game sides and derivatives (about 3-4.3%) is roughly half its player-prop hold. That part of the hypothesis is confirmed.
2. Soft books do not price these markets closer to fair value. Their median margin is 4.5-7.4%, and the median soft side is -6.3% EV against devigged Pinnacle. Lower sharp hold did not translate into more +EV.
3. Across about 3,000 matched sides per snapshot, >= +2% worst-case EV appeared on 0.07% of sides in stable snapshots. That is lower than the 0.69% on player props. >= +5% never appeared.
4. The one burst of apparent +EV (T1, Bovada NCAAB) was a transient Bovada line shift that fully reverted within about 5 minutes and was not confirmed by any other book.

**What this audit does not settle:**
1. **One morning window on one slate.** Lines move more near tipoff, and injury news can open short-lived gaps. A 10 AM ET window cannot rule out +EV windows later in the day.
2. **The T1 Bovada shift is unexplained.** It could be a real short-lived repricing, or a feed artifact. Either way it lasted under 10 minutes and reverted exactly, so it is not a dependable edge. Whether such shifts recur, and whether they can be hit in time, is untested.
3. **Books not covered:** DraftKings, Caesars, BetMGM, and Circa were not included (the earlier audit found DraftKings, Caesars, and BetMGM returned 403/400 unauthenticated). A softer book could show more dispersion.
4. **Settlement differences:** 2-way period moneylines can differ in tie handling across books. NHL 1st-period moneylines were included as quoted. No NHL side was positive EV, so this does not affect the verdict.
5. **No closing-line or settled-outcome check.** The two persistent FanDuel legs need closing-line value tracking before they could be called edge, and both fail the consensus check now.

**Verdict: NO-GO.** Lower-hold sides and derivatives do not produce materially more net-of-vig +EV on soft books on this slate. Live capital stays at $0.
