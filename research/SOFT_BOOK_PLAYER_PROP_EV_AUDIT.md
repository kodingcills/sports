# Live-Slate Soft-Book Player Prop & DFS Pick'em +EV Audit

**Date:** Monday, December 28, 2026 (three live snapshots at 10:02:47 AM, 10:07:26 AM, and 10:12:06 AM ET; 4.5-minute spacing)
**Slate covered:** NBA (4 games), NFL MNF (NYG @ DET), NHL (7 games). NCAAB checked and excluded (no public player props posted on Pinnacle or FanDuel NJ).
**Cost & footprint:** $0 live capital, $0 paid APIs, $0 BigQuery. Read-only public unauthenticated HTTP GETs only. Local compressed snapshots in `data/spl147/` (236 KB, gitignored). `src/` untouched.
**Script:** `research/soft_book_player_prop_ev_audit.py`

---

## Executive Verdict: CONDITIONAL / THIN (NO-GO on Underdog standard legs & blind morning execution; CONDITIONAL on pre-tipoff multi-book CLV tracking)

1. **Both sharp and soft books charge ~6.0%-7.0% hold on player props.** Even Pinnacle's player props carried `6.32%-6.69%` mean hold (median `6.5%`), nearly identical to FanDuel (`6.00%-6.50%`), Bovada (`6.17%-6.38%` across main and alt lines), and BetRivers/Kambi (`6.66%-7.04%`). Overcoming a 6.5% hold requires ~25-35+ cents of American-odds dislocation on a balanced prop.
2. **Underdog standard (1.0x/1.0x) independent legs: NO-GO.** Across all three snapshots, **0 of 98** standard Underdog legs matched to Pinnacle cleared the `54.34%` Flex hurdle (max `p_worst = 53.79%`; best 5-pick Flex EV `-4.93%` to `-6.15%`, best 6-pick Flex EV `-7.39%` to `-8.76%`).
3. **PrizePicks standard independent legs: THIN / FRAGILE.** Only **2/74 (T0) -> 2/108 (T1) -> 4/146 (T2)** standard legs matched to Pinnacle cleared `54.34%` under conservative worst-case devigging, and **0** cleared the `57.74%` 2-pick Power hurdle. Best 5-pick Flex slip EV vs Pinnacle reached `+3.11%` at T2 (`+3.44%` for 6-pick Flex), but the 5th and 6th legs did not individually clear `54.34%`, and the `+3.1%` theoretical edge sits inside book-to-book disagreement (`1.8%-5.6%`) and single-book devig uncertainty.
4. **Soft-book vs sharp/consensus player props: SPARSE & BOVADA-CONCENTRATED.** At T2 (`1,162` matched sides vs Pinnacle), only **8/1,162 (0.69%)** cleared `>= +2%` EV under worst-case devigging and only **2/1,162 (0.17%)** cleared `>= +5%` EV (`6` of the `8` were on Bovada). Regulated US books were tight: FanDuel had **1/502 (0.20%)** `>= +2%` EV vs Pinnacle (`1/468` vs leave-one-out >=3-book consensus), and BetRivers had **1/184 (0.54%)** vs Pinnacle (**0/252** vs LOO >=3-book consensus).
5. **Lead-lag persistence warning (T0 -> T2, 9.3 min):** Of the `7` legs at `>= +2%` EV vs Pinnacle at T0, `5/7` remained unchanged for the full 9.3 minutes, **0/7** saw the soft book move toward Pinnacle, and **2/7 saw Pinnacle move toward Bovada** (collapsing apparent `+3.16%` and `+3.90%` EVs to `-0.17%` and `+0.31%`). Early-morning Pinnacle player prop openers are low-limit and noisy—they cannot be treated as an infallible closing-line oracle without forward CLV verification.

---

## 1. Public Endpoint Accessibility Audit

All requests were standard read-only unauthenticated HTTP GETs with browser headers; blocked endpoints were recorded as-is without circumvention.

| Venue | Endpoint | Status | Live Player Props Parsed (T2) |
|---|---|---|---|
| **Pinnacle (Guest API)** | `guest.api.arcadia.pinnacle.com/0.1/leagues/{487,889,1456}/{matchups,markets/straight}` | 200 OK | 575 (NBA 138, NFL 41, NHL 396; NCAAB 0) |
| **FanDuel (NJ)** | `sbapi.nj.sportsbook.fanduel.com/api/{content-managed-page,event-page}` | 200 OK | 469 (NBA 342, NFL 30, NHL 97; NCAAB 0) |
| **BetRivers (Kambi PA)** | `eu-offering-api.kambicdn.com/offering/v2018/rsiuspa/{listView,betoffer/event}` | 200 OK | 200 (NBA 174, NFL 26, NHL 0 2-way) |
| **Bovada** | `www.bovada.lv/services/sports/event/coupon/events/A/description/...` | 200 OK | 1,199 (Main 432 + Alt 767 across NBA/NFL/NHL) |
| **PrizePicks (Partner API)** | `partner-api.prizepicks.com/projections?per_page=1000` | 200 OK | 5,708 (558 standard; 5,150 goblin/demon/promo excluded) |
| **Underdog (v1 API)** | `api.underdogfantasy.com/v1/over_under_lines` | 200 OK | 859 (253 standard 1.0x/1.0x; 606 variable-mult excluded) |
| PrizePicks (Main API) | `api.prizepicks.com/projections` | 403 Captcha | Excluded (blocked) |
| Underdog (beta v5/v6) | `api.underdogfantasy.com/beta/v{5,6}/over_under_lines` | 426 Upgrade | Excluded (superseded by v1) |
| DraftKings | `sportsbook-nash.draftkings.com` / `sportsbook.draftkings.com` | 403 Access Denied | Excluded (blocked) |
| Caesars | `api.americanwagering.com/.../czr/...` | 403 Access Denied | Excluded (blocked) |
| BetMGM | `sports.nj.betmgm.com/cds-api/bettingoffer/fixtures` | 400 Access ID | Excluded (gated) |

---

## 2. Player Prop Vig / Hold Distribution (T2 Snapshot)

Theoretical hold is computed as `(q_over + q_under - 1) / (q_over + q_under)` on exact two-way Over/Under pairs.

| Book / Sport / Tier | Markets (n) | Mean Hold | Median Hold | P90 Hold |
|---|---:|---:|---:|---:|
| Pinnacle NBA (main) | 138 | 6.51% | 6.51% | 6.66% |
| Pinnacle NFL (main) | 41 | 6.32% | 6.46% | 6.58% |
| Pinnacle NHL (main) | 396 | 6.69% | 6.54% | 7.35% |
| FanDuel NBA (main) | 342 | 6.50% | 6.51% | 6.65% |
| FanDuel NFL (main) | 30 | 6.00% | 5.75% | 6.56% |
| FanDuel NHL (main) | 97 | 6.32% | 6.19% | 6.74% |
| BetRivers NBA (main) | 174 | 7.04% | 7.02% | 7.23% |
| BetRivers NFL (main) | 26 | 6.66% | 6.71% | 6.87% |
| Bovada NBA (main) | 294 | 6.35% | 6.37% | 6.52% |
| Bovada NBA (alt) | 719 | 6.23% | 6.25% | 6.51% |
| Bovada NFL (main) | 38 | 6.38% | 6.50% | 6.52% |
| Bovada NFL (alt) | 48 | 6.26% | 6.29% | 6.43% |
| Bovada NHL (main) | 100 | 6.17% | 6.12% | 6.48% |

**Takeaway:** Unlike main-market spreads/totals (where Pinnacle operates at 2.0%-2.5% hold), player prop markets carry `6.0%-7.0%` hold everywhere—including Pinnacle. That dramatically compresses raw +EV frequency and amplifies devig-method sensitivity on lopsided lines.

---

## 3. Part 1 — Fixed-Payout DFS Pick'em vs Devigged Sportsbook Fair Value

### Exact Payout Breakevens (Independent Legs)
- **5-Pick Flex (10x / 2x / 0.4x):** `54.253%` per leg
- **6-Pick Flex (25x / 2x / 0.4x):** `54.206%` per leg
- **Audit threshold (brief):** `> 54.34%` per leg (Flex) and `> 57.74%` per leg (2-Pick Power, 3x = `57.735%`)

### Non-Standard / Demon / Goblin Exclusion Audit
- **PrizePicks:** `5,150 / 5,708` (`90.2%`) of parsed NBA/NFL/NHL lines at T2 were non-standard (`goblin`, `demon`, or `promo`). Of the `411` non-standard legs matched to Pinnacle, **365 (88.8%)** had `p_fair > 54.34%`—purely because goblins/demons carry discounted/boosted payout tables. Excluding them is mandatory.
- **Underdog:** `606 / 859` (`70.5%`) of parsed lines at T2 had non-1.0x or one-sided leg multipliers. Of the `376` variable-multiplier legs matched to Pinnacle, **280 (74.5%)** had `p_fair > 54.34%`—already offset by reduced leg multipliers (e.g., `0.64x-0.85x`).

### Standard-Leg Results Across T0, T1, T2

| Venue & Benchmark | Snap | Matched | Median `p_worst` | Max `p_worst` | `>54.34%` (Mult / Pow / Shin / Worst) | `>57.74%` (Worst) | Top-5 Flex EV | Top-6 Flex EV |
|---|---|---:|---:|---:|---|---:|---:|---:|
| **PrizePicks vs Pinnacle** | T0 | 74 | 52.02% | 54.85% | 2 / 2 / 2 / 2 | 0 | -0.71% | -1.83% |
| **PrizePicks vs Pinnacle** | T1 | 108 | 51.92% | 54.85% | 2 / 5 / 5 / 2 | 0 | +0.97% | +0.85% |
| **PrizePicks vs Pinnacle** | T2 | 146 | 51.63% | 55.41% | 4 / 6 / 5 / 4 | 0 | +3.11% | +3.44% |
| **PrizePicks vs Consensus** | T2 | 309 | 51.22% | 55.41% | 5 / 5 / 5 / 5 | 0 | +4.14% | +4.69% |
| **Underdog vs Pinnacle** | T0 | 43 | 51.42% | 53.79% | 0 / 0 / 0 / 0 | 0 | -6.15% | -8.76% |
| **Underdog vs Pinnacle** | T1 | 72 | 51.16% | 53.79% | 0 / 0 / 0 / 0 | 0 | -4.93% | -7.39% |
| **Underdog vs Pinnacle** | T2 | 98 | 51.16% | 53.79% | 0 / 0 / 0 / 0 | 0 | -4.93% | -7.39% |
| **Underdog vs Consensus** | T2 | 189 | 51.01% | 55.41% | 1 / 1 / 1 / 1 | 0 | -4.09% | -6.29% |

### Top PrizePicks Standard Legs vs Pinnacle (T2)

| Sport | Player | Stat | Line | Side | Pinnacle Odds | `p_mult` | `p_power` | `p_shin` | `p_worst` | Book Disagree | Books |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| NHL | Lucas Raymond | shots_on_goal | 2.5 | under | +110 / -145 | 55.41% | 55.98% | 55.78% | **55.41%** | 0.00% | 2 |
| NHL | Nikita Kucherov | assists | 0.5 | over | -142 / +107 | 54.85% | 55.37% | 55.18% | **54.85%** | 0.00% | 1 |
| NHL | Leon Draisaitl | assists | 0.5 | over | -140 / +106 | 54.58% | 55.07% | 54.89% | **54.58%** | 0.00% | 1 |
| NFL | Jahmyr Gibbs | receptions | 4.5 | under | +106 / -140 | 54.58% | 55.07% | 54.89% | **54.58%** | 1.75% | 3 |
| NBA | Cameron Johnson | points | 11.5 | under | +104 / -138 | 54.19% | 54.64% | 54.48% | 54.19% | 3.18% | 4 |
| NHL | Tom Wilson | shots_on_goal | 1.5 | over | -140 / +100 | 53.85% | 54.35% | 54.17% | 53.85% | 3.77% | 3 |

**Critical assessment:** Independent standard DFS pick'em mispricing is extremely thin. Underdog had zero Pinnacle-confirmed clears across all three snapshots. PrizePicks had 4 modest clears at T2 (all `54.58%-55.41%`), two of which were single-book Pinnacle NHL assists openers (`0.5 over`). The ~0.5% spread between multiplicative and power devig plus `1.75%-3.77%` cross-book disagreement is large enough to swing a `+3%` theoretical Flex slip to flat or negative. This confirms our prior conclusion: if DFS pick'em has scalable retail edge, it is far more likely to come from **same-game correlation stacks** (pending live app slip-builder multiplier check) than from independent standard-leg line shopping.

---

## 4. Part 2 — Soft Sportsbooks vs Sharp Pinnacle & Leave-One-Out Consensus

Every soft-book two-way prop is matched on exact `(sport, player, stat, line)` with zero interpolation. Conservative EV uses `p_worst = min(p_mult, p_power, p_shin)`.

### 4A. Soft Books vs Pinnacle (T2: 1,162 Matched Sides)

| Book & Tier | Matched Sides | `> 0%` EV (Worst) | `>= +2%` EV (Worst) | `>= +5%` EV (Worst) | Max EV (Worst) | Median EV (Worst) |
|---|---:|---:|---:|---:|---:|---:|
| **Bovada (main)** | 442 | 10 (2.26%) | 5 (1.13%) | 1 (0.23%) | +7.27% | -6.90% |
| **Bovada (alt)** | 34 | 5 (14.71%) | 1 (2.94%) | 0 (0.00%) | +3.59% | -7.10% |
| **FanDuel (main)** | 502 | 3 (0.60%) | 1 (0.20%) | 1 (0.20%) | +6.45% | -6.79% |
| **BetRivers (main)** | 184 | 5 (2.72%) | 1 (0.54%) | 0 (0.00%) | +3.24% | -7.53% |
| **Total** | **1,162** | **23 (1.98%)** | **8 (0.69%)** | **2 (0.17%)** | **+7.27%** | **-6.95%** |

*(Across snapshots: T0 had `7/602` >= +2% EV and `2` >= +5%; T1 had `8/988` >= +2% and `2` >= +5%; T2 had `8/1,162` >= +2% and `2` >= +5%. Using multiplicative devig instead of worst-case adds only 2 marginal legs at T2: `10` vs `8`.)*

### Top Soft-Book Dislocations vs Pinnacle (T2)

| Book | Tier | Sport | Player | Stat | Line | Side | Soft Odds | Pinnacle Odds | `p_worst` | EV (Worst) | EV (Mult / Pow / Shin) |
|---|---|---|---|---|---:|---|---:|---|---:|---:|---|
| Bovada | MAIN | NHL | Rasmus Dahlin | shots_on_goal | 2.5 | over | +135 | +104 / -135 | 45.65% | **+7.27%** | +8.20% / +7.27% / +7.60% |
| FanDuel | MAIN | NBA | Charles Bassey | points | 11.5 | over | +100 | -132 / +100 | 53.23% | **+6.45%** | +6.45% / +7.14% / +6.90% |
| Bovada | MAIN | NBA | RJ Barrett | assists | 4.5 | over | +125 | +101 / -134 | 46.11% | **+3.74%** | +4.60% / +3.74% / +4.05% |
| Bovada | ALT | NBA | Meleek Thomas | points | 8.5 | over | +110 | -112 / -118 | 49.33% | **+3.59%** | +3.73% / +3.59% / +3.64% |
| BetRivers | MAIN | NBA | Collin Murray-Boyles | assists | 2.5 | over | +104 | -118 / -112 | 50.61% | **+3.24%** | +3.24% / +3.37% / +3.32% |
| Bovada | MAIN | NHL | Joel Eriksson Ek | shots_on_goal | 2.5 | under | +110 | -118 / -110 | 49.10% | **+3.10%** | +3.28% / +3.10% / +3.17% |
| Bovada | MAIN | NBA | Jamal Murray | points | 26.5 | under | -110 | +102 / -136 | 53.79% | **+2.69%** | +2.69% / +3.49% / +3.21% |
| Bovada | MAIN | NFL | Cam Skattebo | rush_att | 12.5 | over | -115 | -140 / +106 | 54.58% | **+2.04%** | +2.04% / +2.95% / +2.63% |

### 4B. Leave-One-Out (LOO) Multi-Book Consensus (`>= 3` Total Books, T2: 1,576 Sides)

Excluding the target book from its own benchmark eliminates self-inclusion bias and exposes whether a sharp-vs-soft dislocation is genuinely one stale book or simply a two-way book disagreement:

| Book & Tier | Sides (`>=3` books) | `> 0%` EV (Worst) | `>= +2%` EV (Worst) | `>= +5%` EV (Worst) | Max EV (Worst) |
|---|---:|---:|---:|---:|---:|
| Bovada (main) | 406 | 7 | 4 | 1 | +5.47% |
| Bovada (alt) | 44 | 5 | 2 | 0 | +3.14% |
| FanDuel (main) | 468 | 2 | 1 | 0 | +2.83% |
| BetRivers (main) | 252 | 6 | 0 | 0 | +1.28% |
| Pinnacle (main) | 406 | 3 | 1 | 0 | +3.62% |
| **Total** | **1,576** | **23 (1.46%)** | **8 (0.51%)** | **1 (0.06%)** | **+5.47%** |

**Key diagnostic on FanDuel's sole `>= +5%` leg:** On `Charles Bassey points 11.5`, FanDuel (`+100` Over) showed `+6.45%` EV vs Pinnacle (`-132/+100`), **but Pinnacle itself showed `+3.62%` EV on the Under** against the BetRivers + FanDuel LOO consensus! That proves FanDuel and BetRivers agreed with each other and disagreed with Pinnacle—so treating Pinnacle alone as ground truth on morning NBA props overstates FanDuel's edge. By contrast, Bovada's `Rasmus Dahlin SOG 2.5 over (+135)` remained **`+5.47%` EV** even against the multi-book FanDuel + Pinnacle consensus.

---

## 5. Part 3 — Multi-Snapshot Staleness & Lead-Lag Persistence (T0 -> T2, 9.3 Min)

Tracking all `7` legs that cleared `>= +2%` EV vs Pinnacle at T0 (10:02:47 AM ET) through T2 (10:12:06 AM ET):

| Book | Sport | Player | Stat | Line | Side | EV T0 | EV T2 | Soft Move | Pinnacle Move | Direction |
|---|---|---|---|---|---:|---:|---:|---|---|---|
| Bovada | NHL | Rasmus Dahlin | shots_on_goal | 2.5 | over | +7.27% | +7.27% | +135 -> +135 | +104/-135 -> +104/-135 | Unchanged |
| FanDuel | NBA | Charles Bassey | points | 11.5 | over | +6.45% | +6.45% | +100 -> +100 | -132/+100 -> -132/+100 | Unchanged |
| Bovada | NHL | Brady Tkachuk | shots_on_goal | 3.5 | over | +3.90% | +0.31% | +115 -> +115 | -108/-123 -> -101/-131 | **Pin moved toward soft** |
| Bovada | NBA | RJ Barrett | assists | 4.5 | over | +3.74% | +3.74% | +125 -> +125 | +101/-134 -> +101/-134 | Unchanged |
| Bovada | NHL | Tage Thompson | shots_on_goal | 3.5 | over | +3.16% | -0.17% | +115 -> +115 | -106/-124 -> -100/-132 | **Pin moved toward soft** |
| Bovada | NHL | Joel Eriksson Ek | shots_on_goal | 2.5 | under | +3.10% | +3.10% | +110 -> +110 | -118/-110 -> -118/-110 | Unchanged |
| Bovada | NFL | Cam Skattebo | rush_att | 12.5 | over | +2.04% | +2.04% | -115 -> -115 | -140/106 -> -140/106 | Unchanged |

- **5 / 7 (71.4%)** persisted unchanged over 9.3 minutes (confirming executable latency—these are not 200ms HFT arbs).
- **0 / 7** saw the soft book move toward Pinnacle during the 9.3-minute window.
- **2 / 7 (28.6%)** saw **Pinnacle move toward Bovada**, erasing the apparent edge before any soft-book adjustment.

---

## 6. Critical Audit & Honest Limits

**What this live-slate audit proves:**
1. Exact two-way player-prop pricing dislocations (`+2%` to `+7%` conservative EV vs Pinnacle/consensus) **do exist** right now on today's live slate, and persist for minutes (executable by hand or simple polling).
2. They are **rare** (`0.5%-0.7%` of all quoted sides) because player-prop vig is `6-7%` across both sharp and soft books, and on our accessible feeds they are **heavily concentrated on Bovada** rather than FanDuel or BetRivers.
3. Independent standard-leg DFS pick'em mispricing is **absent on Underdog (0/98)** and **marginal on PrizePicks (4/146, `+3.1%` max Flex EV)**.

**What this audit does NOT prove yet (and why live capital stays at $0):**
1. **Forward CLV & settled realized ROI:** A 10 AM ET snapshot is not a closing line. Two of our seven T0 +EV legs disappeared because *Pinnacle* moved toward Bovada. We need pre-tipoff closing-line value (CLV) logging and settled-outcome tracking across at least 100-200 logged paper bets before claiming real net-of-vig edge.
2. **Missing soft US books:** DraftKings, Caesars, and BetMGM returned 403/400 on unauthenticated REST calls. Adding more regulated US books (and Circa/Pinnacle closer to tipoff) could materially increase the volume of genuine soft-book outliers.
3. **Account limiting & execution friction:** Soft books (especially regulated US books and Bovada on player props) rapidly limit winning prop accounts (often to $10-$50/bet after a few dozen +CLV wagers), which caps dollar capacity even if positive CLV is proven.
4. **DFS correlation-stack multipliers:** This audit tested *independent* standard legs only; the PrizePicks/Underdog NFL correlation-stack thesis still depends on observing live correlation-adjusted slip multipliers in the app slip builder.
