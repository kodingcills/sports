# Prediction Market Favorite-Longshot Bias (FLB) & Tail-Selling Falsification (2024–2026)

**Verdict: NO-GO on both Kalshi and Polymarket.**

Across `2,617` settled binary markets (`1,719` Polymarket with `vol >= $10,000` and `898` Kalshi with `vol >= 500` contracts, spanning `2024–2026` across Sports, Politics, Crypto, Econ/Finance, Culture/Mentions, and Tech/Companies), selling `1¢–20¢` longshots and/or buying `80¢–99¢` favorites using **strictly causal pre-resolution prices** (`72h`, `24h`, `6h`, `1h` before resolution) fails to produce a durable, scalable net-of-fee and net-of-carry edge out-of-sample.

- **Kalshi is decisively negative OOS at every horizon** (`-5.40%` Maker+Carry, `-7.11%` Taker+1¢+Carry, `-7.36%` actual book-ask Taker+Carry at `24h`; `-9.63% [-19.42%, -1.36%]` on tight-book `<= 5¢` markets; `-14.79%` on Sports).
- **Polymarket is flat-to-negative OOS after costs and collapses in liquid markets:** `BOTH_TAILS_FAV` was `-1.53%` IS and `+2.07% [-0.91%, +4.69%]` Maker+Carry / `+0.67%` Taker+1¢+Carry OOS at `24h` (CI spans zero; `-0.19%` at `2¢` half-spread), vanishes at `72h` (`+0.18%`), `6h` (`-0.06%`), and `1h` (`0.00%`), and **inverts to `-8.12%` Maker+Carry / `-9.35%` Taker+Carry in liquid `$100k+` markets** (`n = 70`, realized favorite win rate `85.7%` vs `92.6%` implied).
- **The extreme-tail "zero-loss" buckets (`95–99¢`, `1–10¢`) are a classic nonparametric bootstrap illusion:** when `0` crashes occur in `n = 29–50` markets, bootstrap resampling yields `p = 0.0000` because no draw contains a loss. Under the **exact Poisson-Binomial test** against the implied market probabilities, none of the extreme-tail buckets are statistically distinguishable from a fair market (Polymarket `95–99¢` OOS `35/35` vs `34.17` expected: `p = 0.4305`; Kalshi `1–10¢` OOS `0/50` vs `2.03` expected: `p = 0.1221`, full-sample `0/71` vs `2.50` expected: `p = 0.0761`; Kalshi `90–99¢` full-sample `58/60` vs `58.04` expected: `p = 0.6871`).

---

## 1. Data & Experimental Design

- **Zero lookahead:** All primary prices are observed strictly at `T - 24h` before settlement (`T - 72h`, `T - 6h`, `T - 1h` tested as sensitivities). Markets already pinned outside `[1¢, 99¢]` at entry (`464` Polymarket, `10` Kalshi) are excluded so already-decided markets cannot inflate win rates.
- **Polymarket panel (`data/spl161/polymarket_panel.parquet`):** `1,719` settled binary markets (`2024-01` to `2026-12`, `vol >= $10,000`), `1,564` with valid `h24` pre-resolution bars from `data-api.polymarket.com/v2/prices-history` (`1,100` strictly inside `[1¢, 99¢]`: **IS `423` markets / `231` dates** before `2025-09-05`, **OOS `677` markets / `347` dates** from `2025-09-05` onward). Categories: Politics (`557`), Culture/Mentions (`409`), Crypto (`373`), Sports (`298`), Econ/Finance (`82`).
- **Kalshi panel (`data/spl161/kalshi_panel.parquet`):** `898` settled binary markets (`2024-01` to `2026-12`, `vol >= 500` contracts, excluding `KXHIGH` weather), combining `335` non-sports multi-category markets with `563` freshly pulled live-tier Sports (`KXNBAGAME`, `KXNFLGAME`, `KXNHLGAME`, `KXNCAAFGAME`, `KXEPLGAME`, `KXATPMATCH`, `KXUFCFIGHT`), Mentions (`KXTRUMPMENTION`, `KXFEDMENTION`, `KXEARNINGSMENTIONNVDA`), and recent Econ/Crypto markets fetched via `70` globally paced (`>= 1.25s`, `fcntl.flock`) REST calls. `661` have valid `h24` candlestick midpoints (`651` in `[1¢, 99¢]`: **IS `94` markets / `71` dates** before `2025-11-19`, **OOS `557` markets / `107` dates** from `2025-11-19` onward). Categories: Sports (`415`), Culture/Mentions (`141`), Econ/Finance (`120`), Crypto (`91`), Tech/Companies (`83`), Politics (`48`).
- **Exact Venue Fees & Carry Hurdle:**
  - **Kalshi:** Taker `ceil(0.07 * p * (1 - p) * 100) / 100` + `1¢` half-spread (and actual candlestick `ask` / `1 - bid` sensitivity); Maker `ceil(0.0175 * p * (1 - p) * 100) / 100` on `quadratic_with_maker_fees` series (e.g., Sports) and `0` otherwise (plus `0`-maker upper bound).
  - **Polymarket:** Live Gamma `feeSchedule` verified on top 100 active markets (`86%` at `rate=0.05, exponent=1, takerOnly=true`, `7%` at `rate=0.01`, `7%` fee-free): Maker `0%`, Taker `rate * p * (1 - p)` (`1%` Econ/Finance, `5%` Politics/Sports/Crypto/Culture) + `1¢` half-spread (plus `rate * min(p, 1 - p)` and `2¢` half-spread stresses).
  - **Capital-Lockup Hurdle:** `4.0%` annualized T-bill carry (`-0.04 * lock_days / 365`) deducted directly from per-dollar capital ROI.
  - **Inference:** Chronological `40% / 60%` IS/OOS split by settlement date, `2,000`-draw **date-clustered 95% bootstrap CIs**, **BH-FDR `q`-values**, and **exact Poisson-Binomial tests** on extreme tails.

---

## 2. OOS 10-Bin Calibration & Net ROI (`24h` Pre-Resolution Primary)

### Polymarket OOS (`n = 677`, `347` dates, `2025-09-05` to `2026-12-27`)

| YES Bin | n | Implied YES | Realized YES | Cal Gap | Gross ROI | Maker+Carry ROI | Date-Clustered 95% CI | Taker+1¢+Carry | Worst Day |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `01-05c` | 142 | 2.5% | 1.4% | -1.0pp | +1.07% | +1.05% | [-1.23%, +2.57%] | -0.04% | -100.02% |
| `05-10c` | 74 | 7.3% | 2.7% | -4.6pp | +4.89% | +4.86% | [+0.21%, +7.93%] | +3.38% | -100.02% |
| `10-20c` | 80 | 15.3% | 11.2% | -4.1pp | +4.75% | +4.73% | [-4.93%, +13.22%] | +2.76% | -100.02% |
| `20-35c` | 126 | 27.0% | 24.6% | -2.4pp | +3.37% | +3.35% | [-6.86%, +14.01%] | +0.64% | -100.10% |
| `35-50c` | 99 | 42.2% | 43.4% | +1.3pp | -2.73% | -2.77% | [-20.16%, +14.31%] | -6.30% | -100.49% |
| `50-65c` | 52 | 55.8% | 53.8% | -2.0pp | -5.62% | -5.64% | [-28.94%, +18.19%] | -9.08% | -100.04% |
| `65-80c` | 34 | 71.5% | 76.5% | +5.0pp | +6.98% | +6.95% | [-12.95%, +25.15%] | +4.24% | -100.07% |
| `80-90c` | 20 | 83.7% | 75.0% | -8.7pp | -11.00% | -11.04% | [-34.69%, +12.39%] | -12.68% | -100.01% |
| `90-95c` | 15 | 93.0% | 93.3% | +0.3pp | +0.35% | +0.33% | [-14.17%, +7.99%] | -1.04% | -100.01% |
| `95-99c` | 35 | 97.6% | 100.0% | +2.4pp | +2.44% | +2.43% | [+2.04%, +2.84%]* | +1.35% | +1.00% |

**Zero-loss bootstrap artifact: exact Poisson-Binomial `P(35/35 | p_i) = 0.4305`.*

### Kalshi OOS (`n = 557`, `107` dates, `2025-11-19` to `2026-12-27`)

| YES Bin | n | Implied YES | Realized YES | Cal Gap | Gross ROI | Maker+Carry ROI | Date-Clustered 95% CI | Taker+1¢+Carry | Worst Day |
|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| `01-05c` | 31 | 1.7% | 0.0% | -1.7pp | +1.75% | +1.38% | [+1.06%, +1.68%]* | -0.05% | -0.01% |
| `05-10c` | 19 | 7.9% | 0.0% | -7.9pp | +8.60% | +8.22% | [+7.38%, +8.96%]* | +6.28% | +5.25% |
| `10-20c` | 51 | 14.9% | 23.5% | +8.7pp | -10.24% | -10.85% | [-24.63%, +1.87%] | -12.62% | -100.01% |
| `20-35c` | 96 | 27.1% | 34.4% | +7.3pp | -9.27% | -10.23% | [-19.25%, -0.97%] | -12.91% | -100.01% |
| `35-50c` | 108 | 43.1% | 38.9% | -4.2pp | +7.02% | +5.64% | [-11.62%, +22.94%] | +1.64% | -100.01% |
| `50-65c` | 133 | 57.4% | 51.1% | -6.3pp | -10.96% | -12.16% | [-24.78%, +0.19%] | -15.41% | -100.01% |
| `65-80c` | 73 | 71.6% | 58.9% | -12.7pp | -16.79% | -17.61% | [-34.92%, -2.85%] | -20.20% | -100.01% |
| `80-90c` | 17 | 85.1% | 58.8% | -26.3pp | -31.25% | -31.35% | [-55.27%, -0.78%] | -33.00% | -100.01% |
| `90-95c` | 6 | 92.7% | 100.0% | +7.3pp | +7.84% | +7.64% | [+6.15%, +8.93%]* | +5.55% | +5.81% |
| `95-99c` | 23 | 97.8% | 100.0% | +2.2pp | +2.23% | +2.09% | [+1.47%, +2.72%]* | +0.35% | +1.00% |

**Zero-loss bootstrap artifacts: exact Poisson-Binomial one-sided p-values are `0.5841` (`01-05c`), `0.2091` (`05-10c`), `0.6362` (`90-95c`), and `0.6033` (`95-99c`).*

---

## 3. Composite Tail Strategies (IS vs OOS) & YES/NO Asymmetry

| Venue | Strategy (`24h`) | IS n | IS Maker+Carry | OOS n (dates) | OOS Gross | OOS Maker+Carry [95% CI] | OOS Taker+Carry | Worst Multi-Mkt Day (`n>=3`) |
|---|---|---:|---:|---:|---:|---|---:|---|
| Polymarket | `SELL_YES_LONGSHOT_1_20` (buy NO) | 195 | -2.81% | 296 (210d) | +3.02% | +3.00% [-0.12%, +5.69%] | +1.57% | -63.58% (2026-06-25, n=3) |
| Polymarket | `BUY_YES_FAVORITE_80_99` (buy YES) | 56 | +2.93% | 70 (62d) | -1.85% | -1.87% [-9.52%, +4.80%] | -3.17% | +2.49% (single-day -100.01%) |
| Polymarket | `BOTH_TAILS_FAV` | 251 | -1.53% | 366 (237d) | +2.09% | +2.07% [-0.91%, +4.69%] | +0.67% | -63.58% (2026-06-25, n=3) |
| Polymarket | `EXTREME_YES_LONGSHOT_1_10` | 131 | -0.77% | 216 (163d) | +2.38% | +2.36% [-0.46%, +4.31%] | +1.13% | -100.02% (2026-05-10, n=2) |
| Kalshi | `SELL_YES_LONGSHOT_1_20` (buy NO) | 26 | +5.13% | 101 (55d) | -3.01% | -3.51% [-11.08%, +3.17%] | -5.21% (-5.17% book) | -62.77% (2026-11-29, n=3) |
| Kalshi | `BUY_YES_FAVORITE_80_99` (buy YES) | 38 | -0.03% | 46 (29d) | -9.41% | -9.55% [-19.54%, +3.34%] | -11.30% (-12.17% book) | -24.38% (2026-12-09, n=10) |
| Kalshi | `BOTH_TAILS_FAV` | 64 | +2.07% | 147 (69d) | -5.02% | -5.40% [-12.70%, +0.95%] | -7.11% (-7.36% book) | -72.08% (2026-11-29, n=4) |
| Kalshi | `EXTREME_YES_LONGSHOT_1_10` | 21 | +2.08% | 50 (34d) | +4.36% | +3.98%* (exact `p=0.1221`) | +2.36% (+2.29% book) | -0.01% (0/50 crashes; 29/50 2-sided) |

---

## 4. Category Breakdown, Horizon Sensitivity, and Skepticism Checks

### OOS Category Breakdown (`BOTH_TAILS_FAV`, `24h`)
- **Polymarket:** Politics `+5.86%` Maker+Carry / `+4.37%` Taker+Carry (`n = 55`), Crypto `+1.91%` / `+0.64%` (`n = 128`), Culture/Mentions `+1.77%` / `+0.30%` (`n = 112`), Sports `+0.64%` / `-1.00%` (`n = 49`), Econ/Finance `-1.79%` / `-2.88%` (`n = 22`). Dropping Politics leaves `+1.40% [-1.92%, +4.22%]` Maker+Carry and `+0.01%` Taker+Carry.
- **Kalshi:** Politics `+6.32%` / `+4.23%` (`n = 9`, tiny sample), Tech/Companies `+1.82%` / `-0.02%` (`n = 32`), Econ/Finance `-2.43%` / `-3.80%` (`n = 16`), Culture/Mentions `-4.26%` / `-6.34%` (`n = 39`), Crypto `-8.52%` / `-10.28%` (`n = 8`), **Sports `-14.79%` / `-16.10%` (`n = 43`)**.

### Horizon Sensitivity (`BOTH_TAILS_FAV` OOS)
- **Polymarket:** `72h` `+0.18%` Maker / `-1.21%` Taker (`n = 329`), `24h` `+2.07%` / `+0.67%` (`n = 366`), `6h` `-0.06%` / `-1.40%` (`n = 339`), `1h` `-0.00%` / `-1.36%` (`n = 285`). The slight `24h` bump does not replicate at `72h`, `6h`, or `1h`.
- **Kalshi:** `72h` `-10.72%` / `-12.28%` (`n = 76`), `24h` `-5.40%` / `-7.11%` (`n = 147`), `6h` `-4.58%` / `-6.28%` (`n = 203`), `1h` `-6.59%` / `-8.10%` (`n = 279`).

### Liquidity, Early-Resolution, and Lookahead Checks
1. **Polymarket liquidity inversion (fatal):** OOS `BOTH_TAILS_FAV` Maker+Carry by market volume: `$10k–$25k` `+4.04%` (`n = 167`), `$25k–$50k` `+6.45%` (`n = 85`), `$50k–$100k` `+2.31%` (`n = 44`), **`$100k+` `-8.12%` Maker+Carry / `-9.35%` Taker+Carry (`n = 70`, win rate `85.7%` vs `92.6%` implied)**. Pooled `$50k+` is `-4.09% [-10.33%, +1.66%]`. Whatever thin YES-longshot premium exists lives strictly in `$10k–$50k` illiquid micro-markets where maker fills suffer adverse selection and cannot scale.
2. **Kalshi liquidity check (fatal):** Restricting to tradable two-sided books with `spread <= 5¢` (`n = 103`) worsens OOS Maker+Carry from `-5.40%` to **`-9.63% [-19.42%, -1.36%]`** (`-11.33%` Taker+Carry).
3. **Early-resolution bias:** On Kalshi, early-resolved markets (`n = 15`) averaged `+3.55%` while non-early-resolved (`n = 132`) fell to `-6.42%`. On Polymarket, excluding early-resolved (`n = 327`) moved `BOTH_TAILS_FAV` slightly to `+2.47% [-0.49%, +4.90%]` (still spans zero).
4. **Last-price lookahead check:** Scoring Kalshi on naive `last_price` (`n = 677`) falsely turns `-5.40%` into `+0.46%` Maker+Carry, confirming why last-trade FLB backtests are invalid.

---

## 5. Conclusion

**Close the prediction-market FLB / tail-selling track as NO-GO.** Neither Kalshi nor Polymarket offers a scalable, net-of-fee, net-of-carry tail-selling edge across `2024–2026`. Capital and research effort should stay focused on our verified high-margin conditional DFS correlation leads (CS2 `MAPS 1-2 Kills`, Soccer `Passes Attempted`, CFB, LoL/Dota 2 `CS/Last Hits` & `Assists`) once live signed-in correlation multipliers are verified.
