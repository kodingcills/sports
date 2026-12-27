# NFL Yardage & Reception 0c-Maker Props Falsification

**Series tested:** `KXNFLRECYDS` (receiving yards), `KXNFLREC` (receptions), `KXNFLRSHYDS` (rushing yards)  
**Date:** 2026-12-27  
**Capital / External Cost:** $0 live capital, $0 BigQuery, $0 paid APIs (147 Kalshi public REST calls, 0 HTTP 429s)  
**Verdict:** **NO-GO**

---

## Executive Summary

Across a deterministic, unbiased 32-game panel spanning all 8 settled 2026 NFL weeks in Kalshi's live tier (Weeks 9–16, `2026-11-08` to `2026-12-27`; **9,184 markets** out of **31,347 settled markets / 111 games**), none of the three candidate edges survive rigorous offline falsification:

1. **No exploitable pregame miscalibration or favorite-longshot bias (FLB).** Every price bucket from `0–10c` to `90–100c` has a game-cluster bootstrap 95% CI spanning zero at both `T-2h` and `T-30m`. Taker EV net of Kalshi's quadratic taker fee (`0.07 * p * (1 - p)`) is negative across virtually all buckets and series (`-0.66c` to `-4.48c`/contract).
2. **Naive 0c-maker spread capture (`+0.92c` to `+0.95c`/contract) collapses to zero or negative once adverse selection is modeled.** Requiring subsequent pre-kickoff candles to cross through the resting quote cuts unconditional 2-sided maker EV from `+0.92c` naive down to `+0.05c` (`95% CI [-0.37c, +0.46c]`) at `T-2h` and `-0.24c` (`95% CI [-0.67c, +0.22c]`) at `T-30m`. Unfilled quotes outperform filled quotes by `+1.16c` to `+1.72c`/contract. On pre-kickoff news-jump markets (`|mid_close - mid_2h| >= 8c`, `n=156`), resting NO quotes get picked off at a **94.2% fill rate** for **`-7.45c`/contract**.
3. **Strictly causal walk-forward `nflverse` stats models lose decisively to Kalshi's midpoint.** Both a pure `nflverse` 2025–2026 player-usage/stats model (`ΔLL = -0.0264`, `95% CI [-0.0388, -0.0147]` at `T-2h`; `-0.0282`, `[-0.0428, -0.0150]` at `T-30m`) and a walk-forward blended `Kalshi logit(mid) + nflverse` model (`ΔLL = -0.0190`, `[-0.0342, -0.0044]` at `T-2h`; `-0.0198`, `[-0.0348, -0.0045]` at `T-30m`) underperform raw Kalshi midpoints across all three series, and neither produces statistically positive taker or adverse-selection-discounted maker EV.

---

## 1. Universe Inventory & Settlement Rules

- **Fee schedule (verified via `/series/{s}`):** All three series use `fee_type=quadratic`, `fee_multiplier=1` -> taker fee `0.07 * p * (1 - p)`, maker fee `0c`.
- **Kalshi historical cutoff (`/historical/cutoff`):** `market_settled_ts = 2026-11-17T00:00:00Z`. Live-tier `/markets?status=settled` covers Weeks 9–16 (`2026-11-08` to `2026-12-27`) with batch hourly candlesticks available on `/markets/candlesticks`. Historical-tier `/historical/markets` holds earlier 2026 weeks (`<= 2026-11-15`).
- **`scalar` settlement rule (critical for DNP / inactive markets):** Per `rules_secondary`, if a player is active but appears in 0 live plays (or is inactive/DNP under void rules), Kalshi settles the market as `result = "scalar"` at `settlement_value_dollars` (fair pregame price) rather than `0` or `1`. All PnL/EV calculations below use exact settlement payoff (`1.0` for `yes`, `0.0` for `no`, `settlement_value_dollars` for `scalar`), while log-loss scoring uses binary (`yes`/`no`) settlements.

| Series | Live-Tier Settled Markets | Games | Date Range | Volume > 0 | Total Volume (contracts) | Results (`no` / `yes` / `scalar`) | Candle Panel (32 games) |
|---|---:|---:|---|---:|---:|---|---:|
| `KXNFLRECYDS` | 15,000* | 109 | 2026-11-08..2026-12-27 | 99.1% | 124,458,004 | 9,437 / 5,275 / 288 | 4,403 |
| `KXNFLREC` | 9,865 | 110 | 2026-11-08..2026-12-27 | 99.3% | 59,185,246 | 6,642 / 3,159 / 64 | 2,900 |
| `KXNFLRSHYDS` | 6,482 | 108 | 2026-11-08..2026-12-26 | 99.3% | 116,396,545 | 4,102 / 2,249 / 131 | 1,881 |
| **Total** | **31,347** | **111** | **2026-11-08..2026-12-27** | **99.2%** | **300,039,795** | **20,181 / 10,683 / 483** | **9,184** |

* `KXNFLRECYDS` live-tier pagination was capped at 15 pages (15,000 markets), already spanning Weeks 9–16. The 32-game candlestick panel deterministically selects 4 complete games per week across Weeks 9–16 (1,092–1,265 markets/week, all thresholds, all 3 series, zero volume-filtering bias). All 95% CIs below use 1,000-resample game-cluster bootstraps over the 32 games.

---

## 2. Pregame Calibration & Taker EV (Net of `0.07 * p * (1 - p)`)

Valid two-sided pre-kickoff quotes (`0 < bid <= ask < 1`, candle age `<= 12h`): `N = 7,949` at `T-2h` (mean spread `1.84c`), `N = 8,012` at `T-30m` (mean spread `1.90c`).

### By Price Bucket (`T-2h`)

| Bucket | N | Mean Mid | Realized `y` | Mean Spread | Bias (`y - mid`) | 95% CI | Taker YES EV | Taker NO EV |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `0-10c` | 2,129 | 0.055 | 0.057 | 0.026 | `+0.0024` | `[-0.0084, +0.0141]` | `-0.0152` | `-0.0183` |
| `10-25c` | 1,844 | 0.166 | 0.178 | 0.017 | `+0.0117` | `[-0.0112, +0.0372]` | `-0.0066` | `-0.0292` |
| `25-50c` | 1,846 | 0.368 | 0.372 | 0.015 | `+0.0033` | `[-0.0269, +0.0344]` | `-0.0201` | `-0.0265` |
| `50-75c` | 1,447 | 0.620 | 0.598 | 0.014 | `-0.0217` | `[-0.0680, +0.0239]` | `-0.0448` | `-0.0017` |
| `75-90c` | 634 | 0.812 | 0.817 | 0.017 | `+0.0047` | `[-0.0337, +0.0460]` | `-0.0138` | `-0.0240` |
| `90-100c` | 49 | 0.918 | 0.857 | 0.023 | `-0.0608` | `[-0.1857, +0.0393]` | `-0.0768` | `+0.0435` |

### By Price Bucket (`T-30m`)

| Bucket | N | Mean Mid | Realized `y` | Mean Spread | Bias (`y - mid`) | 95% CI | Taker YES EV | Taker NO EV |
|---|---:|---:|---:|---:|---:|---|---:|---:|
| `0-10c` | 2,079 | 0.056 | 0.053 | 0.025 | `-0.0028` | `[-0.0142, +0.0088]` | `-0.0199` | `-0.0127` |
| `10-25c` | 1,862 | 0.165 | 0.171 | 0.017 | `+0.0058` | `[-0.0162, +0.0328]` | `-0.0126` | `-0.0233` |
| `25-50c` | 1,892 | 0.367 | 0.368 | 0.018 | `+0.0008` | `[-0.0319, +0.0334]` | `-0.0242` | `-0.0255` |
| `50-75c` | 1,483 | 0.620 | 0.603 | 0.016 | `-0.0178` | `[-0.0628, +0.0252]` | `-0.0416` | `-0.0062` |
| `75-90c` | 650 | 0.813 | 0.815 | 0.016 | `+0.0015` | `[-0.0393, +0.0442]` | `-0.0164` | `-0.0202` |
| `90-100c` | 46 | 0.921 | 0.891 | 0.026 | `-0.0300` | `[-0.1521, +0.0592]` | `-0.0471` | `+0.0114` |

### By Series & FLB Check (`T-2h` / `T-30m`)

- **`KXNFLRECYDS`:** `T-2h` bias `-0.0042 [-0.0336, +0.0227]`, longshot (`<25c`) bias `+0.0049 [-0.0207, +0.0301]`, favorite (`>75c`) bias `-0.0047 [-0.0663, +0.0514]`. Taker YES `-2.47c`, NO `-1.57c`.
- **`KXNFLREC`:** `T-2h` bias `-0.0104 [-0.0407, +0.0209]`, longshot bias `-0.0017 [-0.0226, +0.0207]`, favorite bias `-0.0031 [-0.0635, +0.0556]`. Taker YES `-3.00c`, NO `-0.85c`.
- **`KXNFLRSHYDS`:** `T-2h` bias `+0.0266 [-0.0162, +0.0733]`, longshot bias `+0.0252 [-0.0118, +0.0665]`, favorite bias `+0.0298 [-0.0428, +0.0972]`. Taker YES `+0.63c` (CI spans zero), NO `-4.64c`.
- **By threshold:** 12 of 13 series×threshold bands have 95% CIs spanning zero at both `T-2h` and `T-30m`. The sole cell outside zero (`KXNFLRSHYDS` `20-35` yds, `n=421`, bias `+0.0773 [+0.0183, +0.1314]`) is consistent with 1-in-13 multiple-testing variance over 32 games and is not supported by adjacent bands or overall series calibration.

**Takeaway:** Tightly calibrated (~1.8c spreads, zero FLB). Blind or bucket-based taking is dead on arrival after fees.

---

## 3. Passive 0c-Maker Test: Naive Upper Bound vs Adverse Selection

We compare three fill models for resting passive quotes at the touch (`YES bid = bid_t`, `NO bid -> sell YES at ask_t`, 0c maker fee):
- **Naive upper bound:** 100% fill at resting touch (`half-spread = +0.92c` at `T-2h`, `+0.95c` at `T-30m`).
- **Touch-or-cross:** fills if any subsequent pre-kickoff candle (`t < end_period_ts <= kickoff`) trades at/through the quote (`vol > 0`) or prints an opposing touch at/through it or moves the same-side touch strictly through it.
- **Strict cross-through (queue-safe):** fills only if subsequent pre-kickoff price/book strictly crosses through the resting quote.

### Pooled Passive 0c-Maker Economics

| Horizon | Fill Model | YES Fill % | NO Fill % | Filled YES PnL (Mid Drift) | Unfilled YES PnL | Filled NO PnL (Mid Drift) | Unfilled NO PnL | Uncond 2-Sided EV | 95% CI |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **T-2h** | Naive | 100% | 100% | `+0.0094` | — | `+0.0090` | — | `+0.0092` | `[+0.0087, +0.0098]` |
| **T-2h** | Touch-or-Cross | 61.3% | 77.6% | `+0.0049` (`+0.0018`) | `+0.0165` | `+0.0061` (`-0.0078`) | `+0.0184` | `+0.0039` | `[-0.0004, +0.0082]` |
| **T-2h** | Strict Cross | 52.8% | 56.0% | `+0.0035` (`+0.0013`) | — | `-0.0014` (`-0.0124`) | — | `+0.0005` | `[-0.0037, +0.0046]` |
| **T-30m** | Naive | 100% | 100% | `+0.0070` | — | `+0.0121` | — | `+0.0095` | `[+0.0088, +0.0105]` |
| **T-30m** | Touch-or-Cross | 48.1% | 67.9% | `-0.0007` (`-0.0034`) | `+0.0115` | `+0.0071` (`-0.0037`) | `+0.0243` | `+0.0022` | `[-0.0029, +0.0076]` |
| **T-30m** | Strict Cross | 39.3% | 42.0% | `-0.0098` (`-0.0047`) | — | `-0.0025` (`-0.0078`) | — | `-0.0024` | `[-0.0067, +0.0022]` |

*Mid Drift = pure mid-to-mid price move against the maker from quote time to closing pre-kickoff mid (`mid_close - mid_quote` for YES, `mid_quote - mid_close` for NO).*

### Per-Series Strict-Cross Unconditional 2-Sided EV
- **`T-2h`:** `KXNFLRECYDS` `+0.24c [-0.40c, +0.82c]`, `KXNFLREC` `+0.20c [-0.34c, +0.78c]`, `KXNFLRSHYDS` `-0.61c [-1.62c, +0.38c]`.
- **`T-30m`:** `KXNFLRECYDS` `-0.18c [-0.79c, +0.42c]`, `KXNFLREC` `+0.21c [-0.53c, +0.81c]`, `KXNFLRSHYDS` `-1.08c [-2.01c, -0.18c]` (significantly negative).
- **By price bucket:** The only bucket with a statistically positive strict-cross EV at `T-2h` is `0-10c` (`+0.61c [+0.28c, +0.93c]`, due to its wider `2.64c` spread), and even that disappears at `T-30m` (`+0.08c [-0.33c, +0.52c]`). Every bucket `>= 10c` is zero or negative at both horizons.

### Injury / Inactive / Lineup-News Pick-Off Test

1. **Large pre-kickoff news jumps (`|mid_close - mid_2h| >= 8c`, `n = 156` at `T-2h`):**
   - Resting NO quotes (selling YES) get swept at a **94.2% fill rate** and lose **`-7.45c`/contract** at settlement, dragging unconditional 2-sided EV to **`-0.63c`** (vs `+0.41c` on quiet markets). This is classic pre-kickoff lineup/teammate-inactive steam: when a starter is ruled out at T-90m, the backup's yardage/reception props surge through stale resting asks.
2. **DNP / inactive (`scalar`) markets (`n = 117` at `T-2h`, `n = 111` at `T-30m`):**
   - Fill rates spike to **87.1%–88.8%** at `T-2h`. Because Kalshi's `scalar` rule settles DNP players at the fair pregame price rather than `0.00`, passive quotes on the DNP player themselves are partially cushioned (`+1.98c` touch-or-cross at `T-2h`, wide `5.7c–16.6c` spreads), **whereas the real toxic pick-off lands on the *active teammates* whose usage jumps on the injury report** (captured in the `jump_ge_8c` NO-side `-7.45c` loss).
3. **Waiting until `T-30m` (post-inactives) does NOT rescue passive making:** Late sharp steam in the final 30–60 minutes before kickoff still imposes negative mid drift on both sides (`-0.47c` YES, `-0.78c` NO) and pushes strict-cross 2-sided EV negative (`-0.24c`).

**Takeaway:** The `~0.9c` half-spread on Kalshi's 0c-maker NFL yardage/reception books is completely consumed by adverse selection. Uninformed passive quoting is a zero-to-negative EV game.

---

## 4. Strictly Causal Walk-Forward `nflverse` Model vs Kalshi Midpoint

Using cached `nflverse` 2025–2026 weekly player stats (`stats_player_week_2025.parquet`, `stats_player_week_2026.parquet`, `games.csv`), **99.5%** of panel markets matched causal player history (strictly `t < game_week`, zero leakage). Features: shrunk season-weighted mean/std, normal-prior empirical exceedance rate, last-4-game mean, 6-game rolling targets/carries/target-share, position, pregame Vegas implied team total, opponent 8-game defense allowed, and `log(1 + threshold)`.

- **Pure `nflverse` model (Weeks 9–16):** L2-regularized logistic regression trained strictly on `nflverse` 2025 + earlier 2026 weeks (`t < w`).
- **Blended model (Weeks 11–16):** `Kalshi logit(mid) + nflverse` features trained walk-forward strictly on prior Kalshi weeks (`week < w`).

### Log-Loss Comparison (`ΔLL = LL_model - LL_kalshi`; positive = beats Kalshi)

| Horizon | Model | N (binary) | `LL_kalshi` | `LL_model` | Pooled `ΔLL` | 95% CI | `KXNFLRECYDS` | `KXNFLREC` | `KXNFLRSHYDS` |
|---|---|---:|---:|---:|---:|---|---:|---:|---:|
| **T-2h** | Pure `nflverse` | 7,832 | -0.4762 | -0.5027 | **`-0.0264`** | `[-0.0388, -0.0147]` | `-0.0141` | `-0.0110` | `-0.0793` |
| **T-2h** | Blend (Wk 11–16) | 5,874 | -0.4712 | -0.4902 | **`-0.0190`** | `[-0.0342, -0.0044]` | `-0.0187` | `-0.0220` | `-0.0152` |
| **T-30m** | Pure `nflverse` | 7,901 | -0.4735 | -0.5017 | **`-0.0282`** | `[-0.0428, -0.0150]` | `-0.0144` | `-0.0118` | `-0.0868` |
| **T-30m** | Blend (Wk 11–16) | 5,944 | -0.4677 | -0.4875 | **`-0.0198`** | `[-0.0348, -0.0045]` | `-0.0189` | `-0.0224` | `-0.0178` |

### Model-Directed Trading EV (Taker & Passive 0c-Maker)

| Horizon | Model | Edge Gate | Taker EV [95% CI] | Naive Maker EV [95% CI] | Touch/Cross Uncond EV [95% CI] | Strict-Cross Uncond EV [95% CI] |
|---|---|---|---:|---:|---:|---:|
| **T-2h** | Pure `nflverse` | `>=3c` | `-0.0106 [-0.0419, +0.0208]` | `+0.0176 [-0.0052, +0.0414]` | `+0.0102 [-0.0087, +0.0299]` | `+0.0054 [-0.0107, +0.0221]` |
| **T-2h** | Pure `nflverse` | `>=8c` | `+0.0028 [-0.0381, +0.0504]` | `+0.0211 [-0.0097, +0.0543]` | `+0.0092 [-0.0197, +0.0394]` | `+0.0029 [-0.0195, +0.0265]` |
| **T-2h** | Blend (Wk 11–16) | `>=3c` | `-0.0243 [-0.0694, +0.0238]` | `+0.0056 [-0.0276, +0.0391]` | `+0.0025 [-0.0263, +0.0292]` | `-0.0004 [-0.0231, +0.0222]` |
| **T-2h** | Blend (Wk 11–16) | `>=8c` | `-0.0485 [-0.1095, +0.0201]` | `-0.0072 [-0.0588, +0.0457]` | `-0.0072 [-0.0455, +0.0334]` | `-0.0035 [-0.0338, +0.0285]` |
| **T-30m** | Pure `nflverse` | `>=5c` | `-0.0103 [-0.0460, +0.0287]` | `+0.0134 [-0.0162, +0.0438]` | `+0.0112 [-0.0079, +0.0319]` | `+0.0039 [-0.0102, +0.0174]` |
| **T-30m** | Blend (Wk 11–16) | `>=5c` | `-0.0409 [-0.0904, +0.0185]` | `+0.0035 [-0.0398, +0.0461]` | `-0.0023 [-0.0354, +0.0297]` | `-0.0035 [-0.0290, +0.0209]` |

**Takeaway:** Public historical `nflverse` box-score & usage stats add **negative** out-of-sample log-loss value relative to Kalshi's pregame midpoint (especially on `KXNFLRSHYDS`, where backup/injury-driven depth-chart shifts that the market already prices make backward-looking carry averages badly stale). Every model-directed taker and adverse-selection-discounted maker CI spans zero or is negative.

---

## 5. Verdict & Open Questions

**Verdict: NO-GO** on `KXNFLRECYDS`, `KXNFLREC`, and `KXNFLRSHYDS` for:
- Pregame taker strategies (calibrated books + quadratic taker fee),
- Uninformed passive 0c-maker quoting (adverse selection erases the `~0.9c` half-spread), and
- Public `nflverse` historical-stats models (statistically worse than Kalshi midpoint in every series).

### What Remains Unanswered / Untested
1. **Intraday / tick-level queue priority & sub-minute WS L2 tape:** Hourly candlesticks bound fill rates between touch-or-cross and strict-cross, but cannot measure exact FIFO queue position or millisecond cancel-on-news latency. (Even under the optimistic touch-or-cross bound, pooled EV is statistically indistinguishable from zero.)
2. **Real-time sharp sportsbook lead-lag (e.g., Pinnacle/Circa player-prop fair value -> Kalshi 0c-maker quote shading) or T-90m injury/inactive feed speed:** This test ruled out static historical stats and passive touch-quoting; it did *not* test live cross-venue sharp-book prop feeds or sub-second T-90m inactive-list reactions (which require real-time feeds we do not currently have).
3. **Cross-strike ladder arbitrage / distribution shape inconsistency:** Within a single player-game ladder (e.g. `20+`, `30+`, `40+`, `50+` yards), we did not test simultaneous multi-leg ladder monotonicity or implied-distribution arbitrage across strikes.

---

## Reproducibility

```bash
OMP_NUM_THREADS=1 nice .venv/bin/python research/nfl_yardage_props_falsification.py
```

