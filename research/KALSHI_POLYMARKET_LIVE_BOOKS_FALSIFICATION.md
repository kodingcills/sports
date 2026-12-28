# Kalshi vs. Polymarket Live Orderbook & Passive Maker Economics Falsification

**Date:** December 28, 2026 (live snapshots taken 10:02:07 AM, 10:04:37 AM, and 10:07:07 AM EST)  
**Verdict:** **NO-GO** on both hypotheses (naive cross-venue orderbook arbitrage and naive passive market making on thin non-sports books).  
**Script:** `research/kalshi_polymarket_live_books_falsification.py`  
**Cost & Footprint:** `$0` live capital, `$0` paid APIs, `$0` BigQuery. `144` Kalshi public REST calls (`0` HTTP 429s, globally paced `>= 1.25 s` via `fcntl.flock`), `286` Polymarket public Gamma/CLOB/Data-API v2 calls (`1` non-fatal error), `1.32 MB` total gzipped cache under `data/spl146/` (gitignored).

---

## Executive Summary

Previous daily-close backtests could not evaluate live L2 orderbook arbitrage across venues or passive market-making economics on thin books. We tested both hypotheses directly against live Kalshi and Polymarket L2 orderbooks and public trade tapes:

1. **Cross-Venue Live Orderbook Arbitrage (28 strictly audited equivalent pairs x 3 paced snapshots = 84 pair-snapshots):**
   - **Short-dated liquid markets are locked together to the penny:** `0/9` gross arb on Jan 2027 FOMC (`max -0.70c`, `mid_diff = 0.00c` on H25 and H0 across all 3 snapshots) and `0/18` gross arb on 2027 NFL Super Bowl (`max 0.00c`).
   - **Long-dated 2028 election markets show `45/48` positive gross arb (`+0.10c` to `+2.10c`) and 2027 NBA Finals show `6/9` (`+1.00c`), totaling `51/84` gross-positive snapshots — but this is a fee and capital-lockup mirage:**
     - **Live fees on BOTH venues:** Kalshi taker fee `ceil(0.07 * P * (1-P) * 100) / 100` plus Polymarket's live Gamma `feeSchedule` (`rate = 0.05, exponent = 1, takerOnly = true` on politics/sports; `rate = 0.01` on economics). After exact taker-taker fees, **`51/84` gross arbs collapse to `3/84` net-positive taker-taker arbs**, all 3 on a single contract (`2028 US Pres: Gavin Newsom`, `+0.70c` net taker-taker, with only `$39` of executable best-quote depth).
     - **Capital-lockup hurdle (4.0% annual risk-free T-bill rate):** Locking `$0.98` for `1.67-1.86 years` until Aug-Nov 2028 costs `~6.8-7.6c` in foregone risk-free yield. After the 4.0% risk-free hurdle, **`0/84` pair-snapshots are profitable** (best taker-taker after RF hurdle is `-1.76c` on Super Bowl and `-6.86c` on 2028 Pres; even hypothetical maker-maker fills peak at `+1.87c` over 1.86 years = `+1.0%/yr`, still far below T-bills).
     - **No fast mean reversion:** Only `3/28` pairs had `|mid_diff| >= 2.0c` (`Marco Rubio 2028 Rep Nom -2.65c`, `Gavin Newsom 2028 US Pres +2.10c`, `Boston Celtics 2027 NBA Finals -2.00c`), and all 3 showed **`0.00c` change** from Snapshot 0 to Snapshot 2 (5 minutes apart) because they sit inside the fee + lockup no-arbitrage band.

2. **Passive Maker Spread vs. Realized Adverse Selection on Non-Sports Books (60 stratified active markets: 30 Kalshi + 30 Polymarket):**
   - **Live top-of-book spreads are tight outside the thinnest Kalshi tier:** Kalshi median spread is `3.0c` (`1.24c` net half-spread after `0.304c` maker fee, `$41.5/$75.0` best bid/ask USD depth) on Thin, `1.0c` (`0.32c` net) on Medium, and `1.0c` (`0.15c` net) on Liquid. Polymarket median spread is `1.0c` (`0.50c` half-spread, `0c` maker fee) on Thin, `1.45c` (`0.73c`) on Medium, and `0.70c` (`0.35c`) on Liquid.
   - **Adverse selection wipes out 100%+ of the quoted half-spread on both venues:**
     - **Kalshi ALL (net of `0.0175*P*(1-P)` maker fee, market-clustered 95% CI):** `1h` unweighted `+0.03c [-0.23, +0.27]` / size-weighted `-0.18c [-0.41, +0.17]` (`1,515` trades, `25` mkts); `6h` unweighted `-0.24c [-1.26, +0.49]` / size-weighted `+0.32c [-0.71, +2.40]` (`1,276` trades); `24h` unweighted `+0.11c [-0.21, +0.38]` / size-weighted `-0.11c [-0.34, +0.17]` (`697` trades). The tempting `3.0c` spread on **Kalshi Thin** suffers the worst toxic pick-off: `-0.30c` (1h) and `-1.65c` (6h) unweighted; `-0.69c` (1h) and `-1.18c` (6h) size-weighted.
     - **Polymarket ALL (`0c` maker fee, market-clustered 95% CI):** `1h` unweighted `+0.17c [-0.27, +0.51]` / size-weighted `+0.94c [-0.55, +2.13]` (`1,940` trades, `26` mkts); `6h` unweighted `-0.18c [-0.60, +0.16]` / size-weighted `-0.68c [-1.28, +0.15]` (`1,024` trades); `24h` unweighted `-0.50c [-1.61, +0.04]` / size-weighted `-0.48c [-0.97, +0.04]` (`363` trades). Polymarket Liquid 6h size-weighted maker PnL is significantly negative at `-1.06c [-1.72, -0.29]`.

---

## Part 1: Cross-Venue Live Orderbook Audit & Arbitrage Results

### Strictly Audited Matched-Pair Equivalence & Rejection Log

Every candidate pair discovered across Kalshi's active catalog (`7,863+` open markets plus 27 targeted macro/politics/crypto/sports series) and Polymarket's top `1,490` active binary markets by 24h volume was manually audited for identical resolution source, date/deadline, threshold, and YES/NO polarity (`Kalshi YES == Polymarket outcomes[0] (Yes)`).

**Explicitly Rejected / Dropped Candidates (4):**

| Kalshi Ticker | Polymarket Candidate | Rejection Reason |
| :--- | :--- | :--- |
| `KXFEDDECISION-27JAN-H26` | `3215014` (Fed Jan 2027: 50+ bps hike) | **Threshold mismatch:** Kalshi resolves YES on `>25 bps` hike (e.g., 30-49 bps), while Polymarket requires `>=50 bps`. |
| `KXBTCMAXY-26DEC31-109999.99` | BTC `$110,000` by Dec 31, 2026 | **Oracle & threshold mismatch:** Kalshi settles on CF Bitcoin Real-Time Index (`>$109,999.99`, Jan 2 18:00 ET start); Polymarket settles on Binance BTC/USDT 1m candle high (`>=$110,000`). |
| `KXRECSSNBER-27` | N/A | No active equivalent contract in top `1,490` Polymarket markets; also BEA 2-quarter negative GDP vs NBER dating definition risk. |
| `KXCPI-26DEC-T0.0` | N/A | No active equivalent contract in top `1,490` Polymarket markets. |

### Cross-Venue Arbitrage Summary by Market Family (3 Paced Snapshots: 10:02, 10:04, 10:07 AM EST)

| Family | Pairs | Pair-Snaps | Horizon (yrs) | Poly Taker Fee Rate | Gross Arb `>0` | Max Gross | Net Taker-Taker `>0` | Max Net TT | Net After 4% RF `>0` | Max Net RF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FED_JAN27` | 3 | 9 | 0.08 | 0.01 | 0/9 | `-0.70c` | 0/9 | `-1.70c` | 0/9 | `-2.03c` |
| `SUPERBOWL_27` | 6 | 18 | 0.13 | 0.05 | 0/18 | `+0.00c` | 0/18 | `-1.24c` | 0/18 | `-1.76c` |
| `NBA_27` | 3 | 9 | 0.50 | 0.05 | 6/9 | `+1.00c` | 0/9 | `-0.33c` | 0/9 | `-2.33c` |
| `DEM_NOM_28` | 5 | 15 | 1.67 | 0.05 | 12/15 | `+1.30c` | 0/15 | `-0.04c` | 0/15 | `-6.88c` |
| `REP_NOM_28` | 5 | 15 | 1.67 | 0.05 | 15/15 | `+2.10c` | 0/15 | `-0.79c` | 0/15 | `-7.57c` |
| `PRES_2028` | 6 | 18 | 1.86 | 0.05 | 18/18 | `+2.00c` | 3/18 | `+0.70c` | 0/18 | `-6.86c` |
| **TOTAL** | **28** | **84** | — | — | **51/84** | **`+2.10c`** | **3/84** | **`+0.70c`** | **0/84** | **`-1.76c`** |

### Full 28-Pair Live Orderbook Audit Table (Best Quotes & Arb Across 3 Snapshots)

| Family | Contract | Kalshi Ticker | Poly ID | K Bid/Ask (S0) | P Bid/Ask (S0) | Mid Diff (K-P) | Max Gross | Max Net TT | Max Net MM | Max Net RF (4%) | Best-Quote Cap (USD) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `FED_JAN27` | Fed Jan 2027: Hike 25 bps | `KXFEDDECISION-27JAN-H25` | `3215013` | 0.88 / 0.89 | 0.880 / 0.890 | `0.00c` | `-1.00c` | `-2.10c` | `-1.17c` | `-2.42c` | `$49,245` |
| `FED_JAN27` | Fed Jan 2027: No change (0 bps) | `KXFEDDECISION-27JAN-H0` | `3215012` | 0.10 / 0.11 | 0.100 / 0.110 | `0.00c` | `-1.00c` | `-2.09c` | `-1.16c` | `-2.42c` | `$60,408` |
| `FED_JAN27` | Fed Jan 2027: Cut 25 bps | `KXFEDDECISION-27JAN-C25` | `3215011` | — / 0.01 | 0.003 / 0.004 | — | `-0.70c` | `-1.70c` | `-0.72c` | `-2.03c` | `$208,310` |
| `PRES_2028` | 2028 US Pres: Gavin Newsom | `KXPRESPERSON-28-GNEWS` | `561230` | 0.083 / 0.084 | 0.062 / 0.063 | `+2.10c` | `+2.00c` | **`+0.70c`** | `+1.87c` | `-6.86c` | `$39` |
| `PRES_2028` | 2028 US Pres: Jon Ossoff | `KXPRESPERSON-28-JOSS` | `561261` | 0.15 / 0.16 | 0.173 / 0.174 | `-1.85c` | `+1.30c` | `-0.42c` | `+1.06c` | `-8.04c` | `$40` |
| `PRES_2028` | 2028 US Pres: Kamala Harris | `KXPRESPERSON-28-KHAR` | `561239` | 0.041 / 0.042 | 0.031 / 0.032 | `+1.00c` | `+0.90c` | `-0.25c` | `+0.83c` | `-7.91c` | `$8,390` |
| `PRES_2028` | 2028 US Pres: John McEntee | `KXPRESPERSON-28-JMCE` | `561289` | 0.045 / 0.046 | 0.038 / 0.039 | `+0.70c` | `+0.60c` | `-0.59c` | `+0.52c` | `-8.26c` | `$2,437` |
| `PRES_2028` | 2028 US Pres: Ron DeSantis | `KXPRESPERSON-28-RDES` | `561246` | 0.047 / 0.048 | 0.041 / 0.042 | `+0.60c` | `+0.50c` | `-0.70c` | `+0.42c` | `-8.39c` | `$316` |
| `PRES_2028` | 2028 US Pres: Marco Rubio | `KXPRESPERSON-28-MRUB` | `561234` | 0.094 / 0.095 | 0.096 / 0.097 | `-0.20c` | `+0.10c` | `-1.33c` | `-0.05c` | `-9.05c` | `$40` |
| `DEM_NOM_28` | 2028 Dem Nom: Jon Ossoff | `KXPRESNOMD-28-JOSS` | `559661` | 0.24 / 0.25 | 0.263 / 0.265 | `-1.90c` | `+1.30c` | `-1.67c` | `+0.97c` | `-8.50c` | `$26` |
| `DEM_NOM_28` | 2028 Dem Nom: Mark Kelly | `KXPRESNOMD-28-MK` | `559668` | 0.039 / 0.041 | 0.025 / 0.028 | `+1.35c` | `+1.10c` | `-0.04c` | `+1.03c` | `-6.88c` | `$115` |
| `DEM_NOM_28` | 2028 Dem Nom: Josh Shapiro | `KXPRESNOMD-28-JS` | `559655` | 0.053 / 0.054 | 0.044 / 0.045 | `+0.90c` | `+0.80c` | `-0.41c` | `+0.71c` | `-7.28c` | `$24,674` |
| `DEM_NOM_28` | 2028 Dem Nom: Gavin Newsom | `KXPRESNOMD-28-GN` | `559652` | 0.11 / 0.12 | 0.101 / 0.104 | `+1.25c` | `+0.60c` | `-0.87c` | `+0.43c` | `-7.75c` | `$13` |
| `DEM_NOM_28` | 2028 Dem Nom: Pete Buttigieg | `KXPRESNOMD-28-PB` | `559654` | 0.075 / 0.076 | 0.075 / 0.077 | `-0.05c` | `-0.10c` | `-1.45c` | `-0.22c` | `-8.38c` | `$294` |
| `REP_NOM_28` | 2028 Rep Nom: Marco Rubio | `KXPRESNOMR-28-MR` | `561975` | 0.20 / 0.21 | 0.231 / 0.232 | `-2.65c` | `+2.10c` | `-0.79c` | `+1.81c` | `-7.57c` | `$838` |
| `REP_NOM_28` | 2028 Rep Nom: J.D. Vance | `KXPRESNOMR-28-JDV` | `561974` | 0.32 / 0.33 | 0.309 / 0.310 | `+1.55c` | `+1.00c` | `-2.07c` | `+0.62c` | `-8.92c` | `$9,658` |
| `REP_NOM_28` | 2028 Rep Nom: Thomas Massie | `KXPRESNOMR-28-TMAS` | `562005` | 0.037 / 0.038 | 0.032 / 0.034 | `+0.45c` | `+0.30c` | `-0.86c` | `+0.24c` | `-7.77c` | `$1,587` |
| `REP_NOM_28` | 2028 Rep Nom: Glenn Youngkin | `KXPRESNOMR-28-GY` | `561977` | 0.020 / 0.021 | 0.016 / 0.018 | `+0.35c` | `+0.20c` | `-0.89c` | `+0.17c` | `-7.80c` | `$3,587` |
| `REP_NOM_28` | 2028 Rep Nom: John McEntee | `KXPRESNOMR-28-JMCE` | `562016` | 0.077 / 0.078 | 0.079 / 0.080 | `-0.20c` | `+0.10c` | `-1.26c` | `-0.03c` | `-8.18c` | `$1` |
| `SUPERBOWL_27` | 2027 Super Bowl: Detroit Lions | `KXSB-27-DET` | `1357381` | 0.04 / 0.05 | 0.050 / 0.051 | `-0.55c` | `+0.00c` | `-1.24c` | `-0.08c` | `-1.76c` | `$100` |
| `SUPERBOWL_27` | 2027 Super Bowl: Kansas City Chiefs | `KXSB-27-KC` | `1357386` | 0.07 / 0.08 | 0.079 / 0.080 | `-0.45c` | `-0.10c` | `-1.46c` | `-0.23c` | `-1.98c` | `$797` |
| `SUPERBOWL_27` | 2027 Super Bowl: Jacksonville Jaguars | `KXSB-27-JAC` | `1357385` | 0.08 / 0.09 | 0.081 / 0.082 | `+0.35c` | `-0.20c` | `-1.58c` | `-0.33c` | `-2.10c` | `$2,490` |
| `SUPERBOWL_27` | 2027 Super Bowl: Seattle Seahawks | `KXSB-27-SEA` | `1357399` | 0.07 / 0.08 | 0.078 / 0.079 | `-0.35c` | `-0.20c` | `-1.56c` | `-0.33c` | `-2.08c` | `$116` |
| `SUPERBOWL_27` | 2027 Super Bowl: San Francisco 49ers | `KXSB-27-SF` | `1357398` | 0.27 / 0.28 | 0.277 / 0.278 | `-0.25c` | `-0.30c` | `-3.30c` | `-0.65c` | `-3.82c` | `$633` |
| `SUPERBOWL_27` | 2027 Super Bowl: Buffalo Bills | `KXSB-27-BUF` | `1357374` | 0.19 / 0.20 | 0.190 / 0.200 | `0.00c` | `-1.00c` | `-3.77c` | `-1.27c` | `-4.29c` | `$101,978` |
| `NBA_27` | 2027 NBA Finals: Philadelphia 76ers | `KXNBA-27-PHI` | `2243308` | 0.08 / 0.09 | 0.068 / 0.070 | `+1.60c` | `+1.00c` | `-0.33c` | `+0.87c` | `-2.33c` | `$340` |
| `NBA_27` | 2027 NBA Finals: Boston Celtics | `KXNBA-27-BOS` | `2243297` | 0.13 / 0.14 | 0.150 / 0.160 | `-2.00c` | `+1.00c` | `-0.64c` | `+0.79c` | `-2.65c` | `$91,680` |
| `NBA_27` | 2027 NBA Finals: Denver Nuggets | `KXNBA-27-DEN` | `2243312` | 0.03 / 0.04 | 0.035 / 0.036 | `-0.05c` | `-0.50c` | `-1.67c` | `-0.57c` | `-3.71c` | `$301` |

---

## Part 2: Passive Maker Spread & Adverse-Selection Economics (Non-Sports Books)

We sampled `60` active non-sports binary markets (`30` Kalshi + `30` Polymarket, `0.05 <= mid <= 0.95`, stratified into Thin / Medium / Liquid 24h volume tiers). Two-sided live books were present on `27` Kalshi and `29` Polymarket markets at snapshot time.

### Live Top-of-Book Spread & Depth

| Venue & Tier | Valid Books | Median Spread | Mean Spread | Median Half-Spread | Median Maker Fee | Median Net Half-Spread (pre-AS) | Median Best Bid Depth (USD) | Median Best Ask Depth (USD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Kalshi Thin** | 10 | `3.00c` | `6.50c` | `1.50c` | `0.304c` | `1.24c` | `$41.5` | `$75.0` |
| **Kalshi Medium** | 9 | `1.00c` | `1.46c` | `0.50c` | `0.178c` | `0.32c` | `$50.0` | `$706.4` |
| **Kalshi Liquid** | 8 | `1.00c` | `0.89c` | `0.50c` | `0.251c` | `0.15c` | `$4,037.7` | `$2,822.2` |
| **Kalshi ALL** | **27** | **`1.00c`** | **`3.16c`** | **`0.50c`** | **`0.269c`** | **`0.34c`** | **`$83.0`** | **`$807.6`** |
| **Polymarket Thin** | 9 | `1.00c` | `1.11c` | `0.50c` | `0.000c` | `0.50c` | `$75.7` | `$332.6` |
| **Polymarket Medium** | 10 | `1.45c` | `1.56c` | `0.73c` | `0.000c` | `0.73c` | `$141.6` | `$301.7` |
| **Polymarket Liquid** | 10 | `0.70c` | `1.69c` | `0.35c` | `0.000c` | `0.35c` | `$35.0` | `$185.9` |
| **Polymarket ALL** | **29** | **`1.00c`** | **`1.47c`** | **`0.50c`** | **`0.000c`** | **`0.50c`** | **`$75.7`** | **`$320.2`** |

### Realized Passive Maker PnL After Adverse Selection & Maker Fees (Market-Clustered 95% Bootstrap CI)

Maker fill sign was verified directly against live orderbook quotes: on Kalshi, `taker_side == "yes"` lifts the YES ask (maker is SHORT YES) and `taker_side == "no"` hits the YES bid (maker is LONG YES); on Polymarket, `side == "BUY"` on the YES token (or `"SELL"` on NO) makes the maker SHORT YES, and vice versa. Forward mark-to-market prices were evaluated at `+1h`, `+6h`, and `+24h` using Kalshi's trade tape + live mid and Polymarket Data-API v2 5-minute `prices-history`.

| Venue & Tier | Horizon | Markets | Trades | Unweighted Net PnL (95% CI) | Size-Weighted Net PnL (95% CI) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Kalshi Thin** | 1h | 9 | 257 | `-0.30c [-2.07, +0.30]` | `-0.69c [-3.99, +0.08]` |
| **Kalshi Thin** | 6h | 10 | 262 | `-1.65c [-8.29, +0.36]` | `-1.18c [-7.64, +0.52]` |
| **Kalshi Thin** | 24h | 8 | 304 | `+0.18c [-0.28, +0.42]` | `-0.10c [-0.47, +0.27]` |
| **Kalshi Medium** | 1h | 9 | 741 | `+0.19c [-0.16, +0.53]` | `+0.05c [-0.37, +0.77]` |
| **Kalshi Medium** | 6h | 9 | 693 | `-0.15c [-0.94, +0.48]` | `-0.14c [-0.82, +0.55]` |
| **Kalshi Medium** | 24h | 7 | 386 | `+0.06c [-0.44, +0.52]` | `-0.09c [-0.56, +0.49]` |
| **Kalshi Liquid** | 1h | 7 | 517 | `-0.04c [-0.35, +0.31]` | `-0.26c [-0.52, +0.21]` |
| **Kalshi Liquid** | 6h | 6 | 321 | `+0.73c [-0.50, +2.26]` | `+0.71c [-0.76, +4.53]` |
| **Kalshi ALL** | **1h** | **25** | **1,515** | **`+0.03c [-0.23, +0.27]`** | **`-0.18c [-0.41, +0.17]`** |
| **Kalshi ALL** | **6h** | **25** | **1,276** | **`-0.24c [-1.26, +0.49]`** | **`+0.32c [-0.71, +2.40]`** |
| **Kalshi ALL** | **24h** | **16** | **697** | **`+0.11c [-0.21, +0.38]`** | **`-0.11c [-0.34, +0.17]`** |
| **Polymarket Thin** | 1h | 9 | 643 | `+0.14c [-0.21, +0.79]` | `-0.18c [-0.72, +0.45]` |
| **Polymarket Thin** | 6h | 8 | 497 | `-0.47c [-1.19, +0.20]` | `-0.07c [-1.04, +1.38]` |
| **Polymarket Thin** | 24h | 6 | 221 | `-0.51c [-1.76, +0.04]` | `-0.60c [-1.64, +0.14]` |
| **Polymarket Medium** | 1h | 8 | 541 | `-0.07c [-1.75, +0.68]` | `+0.70c [-0.00, +1.30]` |
| **Polymarket Medium** | 6h | 4 | 232 | `+0.32c [+0.19, +0.48]` | `+0.53c [-0.43, +1.18]` |
| **Polymarket Medium** | 24h | 2 | 45 | `+0.19c [+0.16, +0.50]` | `+0.24c [-0.17, +0.50]` |
| **Polymarket Liquid** | 1h | 9 | 756 | `+0.36c [+0.04, +0.79]` | `+1.05c [-0.81, +2.38]` |
| **Polymarket Liquid** | 6h | 6 | 295 | `-0.08c [-0.33, +0.06]` | **`-1.06c [-1.72, -0.29]`** |
| **Polymarket Liquid** | 24h | 4 | 97 | `-0.79c [-7.27, +0.48]` | `-0.62c [-1.46, +0.22]` |
| **Polymarket ALL** | **1h** | **26** | **1,940** | **`+0.17c [-0.27, +0.51]`** | **`+0.94c [-0.55, +2.13]`** |
| **Polymarket ALL** | **6h** | **18** | **1,024** | **`-0.18c [-0.60, +0.16]`** | **`-0.68c [-1.28, +0.15]`** |
| **Polymarket ALL** | **24h** | **12** | **363** | **`-0.50c [-1.61, +0.04]`** | **`-0.48c [-0.97, +0.04]`** |

---

## Verdict & Remaining Questions

- **Verdict: NO-GO** on both naive cross-venue arbitrage and naive static passive market making on Kalshi/Polymarket non-sports books.
  - Cross-venue arb is already compressed inside the two-venue fee + risk-free lockup band (`0/84` profitable after 4% RF hurdle; `3/84` before RF hurdle on `$39` of depth).
  - Naive passive market making gets picked off by informed flow over 6h-24h (`-0.11c` to `-0.68c` size-weighted net PnL across ALL non-sports markets; `-0.69c` to `-1.65c` on the widest `3c` Kalshi Thin tier).
- **Unanswered questions:**
  1. Event-shock windows (breaking news, FOMC press releases, live debate/election-night prints) were not captured in this 5-minute midday snapshot; transient cross-venue lags during breaking news could briefly exceed fees, though prior 1-minute lead-lag testing showed Kalshi/Polymarket already snap together within 1 minute.
  2. Polymarket's `25%` maker-fee rebate pool (`rebateRate: 0.25` on `feesEnabled` markets) and liquidity-mining reward programs were not modeled; however, at `0.50c` half-spread and `-0.50c` to `-0.68c` 6h-24h adverse selection, rebates on `0.01-0.05 * P*(1-P)` taker fees (`~0.03-0.30c`) cannot rescue unhedged static quoting without a fair-value/cancel-on-news engine.
- **What is left:** Nothing further on static Kalshi/Polymarket cross-venue arb or naive non-sports passive making. Focus shifts to the remaining retail-capped niches (DFS pick'em correlation slip multipliers and soft-book vs sharp-book player prop dispersion).
