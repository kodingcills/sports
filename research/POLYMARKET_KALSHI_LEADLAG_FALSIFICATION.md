# Polymarket -> Kalshi Non-Weather Cross-Venue Lead-Lag Falsification

**Verdict: NO-GO**

Public Polymarket prices (Gamma + Data API v2 `prices-history`) do **not** provide a tradeable Kalshi-only lead-lag edge on non-weather markets with verified identical settlement rules. Across **69 contested 1-minute markets (49 events, 23,562 aligned 1-minute bars)** spanning **NBA, NFL, NHL, EPL, and FOMC Fed rate decisions** (plus an **11-market, 3-event, 1,178-bar 60-minute Fed panel**), both venues already move contemporaneously (`lag=0` return correlation `r = +0.7109` at 1-minute resolution; `r = +0.4089` at 60-minute Fed resolution), median `|P_poly - P_kalshi_mid|` is **`0.00¢`** (mean `0.43¢`, p95 `1.00¢`), and **every strictly causal Kalshi-only taker and adverse-selection-disciplined passive maker rule is negative or statistically indistinguishable from zero after Kalshi fees**.

---

## 1. Test Scope, Universe & Settlement-Rule Parity Audit

- **Signal & Execution Rule:** Polymarket is US-geoblocked for live execution, so this test evaluates **Polymarket strictly as a free public price signal -> trading on Kalshi alone**.
- **Fee Schedule Verified (`data/nonweather_scout/series.json`):** All five matched Kalshi series (`KXNBAGAME`, `KXNFLGAME`, `KXNHLGAME`, `KXEPLGAME`, `KXFEDDECISION`) use `fee_type = quadratic_with_maker_fees` (`fee_multiplier = 1`):
  - Kalshi Taker Fee: `0.07 * p * (1 - p)` (up to `1.75¢`/contract at `p = 0.50`)
  - Kalshi Maker Fee: `0.0175 * p * (1 - p)` (up to `0.44¢`/contract at `p = 0.50`)
- **Cost & API Footprint:** `$0` live capital, `$0` BigQuery, `$0` paid APIs. Total public REST calls: **49 Kalshi calls** (`0` 429s, serialized via `fcntl.flock` at `>= 1.25s` spacing) and **203 Polymarket calls** (`0` 429s; migrated from retired `clob.polymarket.com/prices-history` [HTTP 410] to `data-api.polymarket.com/v2/prices-history`).

### Settlement-Rule Parity Audit

| Category | Kalshi Series | Polymarket Market | Rule Parity Audit | Matched Panel | Aligned 1m Contested (Events / Bars) |
| :--- | :--- | :--- | :--- | :---: | :---: |
| **NBA** | `KXNBAGAME` | NBA Moneyline | **Verified identical:** official final result including OT (no ties). `100%` settlement outcome match across settled games. | 13 | 12 (12 ev / 6,500 bars) |
| **NFL** | `KXNFLGAME` | NFL Moneyline | **Verified identical:** official final result including OT; **both venues resolve ties 50-50 (`$0.50` each)**. `100%` outcome match. | 20 | 8 (8 ev / 2,809 bars) |
| **NHL** | `KXNHLGAME` | NHL Moneyline | **Verified identical:** official final result including OT & shootout (no ties). `100%` outcome match. | 20 | 9 (9 ev / 3,860 bars) |
| **EPL** | `KXEPLGAME` | EPL 3-Way (Win / Draw) | **Verified identical:** 90 minutes + stoppage time (no extra time/penalties); exact 3-way Home/Draw/Away mapping. `100%` outcome match. | 42 | 36 (18 ev / 9,885 bars) |
| **FED** | `KXFEDDECISION` | Fed Rate Decision (Dec 2026, Jan/Mar 2027) | **Verified identical:** exact 5-bucket FOMC target range upper-bound change (`C26`, `C25`, `H0`, `H25`, `H26`). Earlier 4-bucket Poly events (`25+ bps increase`) excluded from 1-to-1 matching. | 15 | 4 at 1m (2 ev / 508 bars); 8 at 60m (3 ev / 1,178 bars) |
| **Crypto (Excluded)** | `KXBTCD` | Polymarket BTC Up/Down & Thresholds | **EXCLUDED (Rule Mismatch):** Kalshi settles on CF Benchmarks BRTI 60-second simple average vs fixed strike; Polymarket settles on Chainlink 60s TWAP (or Binance 1m close). | 0 | Excluded |

*Note: Polymarket `v2/prices-history` retains `bucketSeconds=60` for ~7–10 days, so Dec 18–27 games form the 1-minute aligned panel (71 aligned markets; 69 with contested two-sided quotes in `[5¢, 95¢]` and spread `<= 15¢`). Exact scheduled game start times were parsed from Polymarket event descriptions to separate **Sports Pregame** from **Sports In-Play**.*

---

## 2. Cross-Venue Divergence Distribution

Contested bars (`0.05 <= K_mid <= 0.95`, two-sided Kalshi spread `<= 15¢`):

| Slice | Markets / Events | Contested Bars | `|P - K|` Mean / Med / p90 / p95 | Kalshi Med Spread | `>= 2¢` / `>= 3¢` / `>= 5¢` | Clears Kalshi Taker Fee |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL_1M** | 69 / 49 | 23,562 | `0.43¢` / `0.00¢` / `1.00¢` / `1.00¢` | `1.0¢` | `2.7%` / `0.4%` / `0.2%` | `2.3%` |
| **SPORTS_PREGAME** | 55 / 44 | 16,289 | `0.30¢` / `0.00¢` / `1.00¢` / `1.00¢` | `1.0¢` | `0.3%` / `0.0%` / `0.0%` | **`0.0%`** |
| **SPORTS_INPLAY** | 65 / 47 | 6,765 | `0.63¢` / `0.50¢` / `1.00¢` / `1.50¢` | `1.0¢` | `2.5%` / `1.2%` / `0.8%` | `3.1%` |
| **FED_1M** | 4 / 2 | 508 | `1.97¢` / `2.00¢` / `3.00¢` / `3.00¢` | `1.0¢` | `78.3%` / `2.6%` / `0.0%` | `63.4%` |
| **FED_60M (14d)** | 8 / 3 | 1,178 | `1.10¢` / `1.00¢` / `2.00¢` / — | `1.0¢` | — | `25.8%` |
| *NBA (1m)* | 12 / 12 | 6,500 | `0.45¢` / `0.00¢` / `1.00¢` | `1.0¢` | — | `0.7%` |
| *NFL (1m)* | 8 / 8 | 2,809 | `0.39¢` / `0.00¢` / `1.00¢` | `1.0¢` | — | `0.9%` |
| *NHL (1m)* | 9 / 9 | 3,860 | `0.34¢` / `0.00¢` / `1.00¢` | `1.0¢` | — | `0.6%` |
| *EPL (1m)* | 36 / 18 | 9,885 | `0.39¢` / `0.00¢` / `1.00¢` | `1.0¢` | — | `1.3%` |

**Key takeaway:**
- In **pregame sports**, Polymarket and Kalshi are essentially locked together (`0.00¢` median divergence, `0.0%` of bars clear Kalshi's taker fee).
- In **FED**, the persistent `~1.0–2.0¢` gap is a **structural cross-venue favorite-longshot / capital-carry basis**, not a transient lag: Polymarket consistently prices longshot buckets ~`0.8–1.2¢` lower than Kalshi (`26DEC-H0`: `-1.19¢`, `26DEC-H26`: `-1.04¢`, `27JAN-H0`: `-0.78¢`, `27MAR-C25`: `-1.23¢`) and favorites ~`0.4–0.9¢` higher (`26DEC-H25`: `+0.86¢`, `27JAN-H25`: `+0.42¢`). Trading this basis does not converge profitably (see Section 4).

---

## 3. Lead-Lag Cross-Correlation, Granger Error-Correction & Conditional Catch-Up

### Timestamp Alignment & Cross-Correlation `corr(dP_poly[t], dP_kalshi[t + L])`

| Slice | `L = -3` | `L = -2` | `L = -1` | **`L = 0`** | `L = +1` | `L = +2` | `L = +3` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ALL_1M** | `-0.0178` | `-0.0037` | `+0.0148` | **`+0.7109`** | `+0.0424` | `-0.0046` | `-0.0157` |
| **SPORTS_PREGAME** | `+0.0063` | `+0.0913` | `-0.0023` | **`+0.4948`** | `+0.2228` | `+0.0493` | `+0.0064` |
| **SPORTS_INPLAY** | `-0.0179` | `-0.0041` | `+0.0148` | **`+0.7120`** | `+0.0420` | `-0.0048` | `-0.0158` |
| **FED_60M** | `-0.0869` | `-0.0290` | `+0.0570` | **`+0.4089`** | `+0.0715` | `-0.0054` | `+0.0223` |

The sharp peak at `L = 0` confirms exact timestamp alignment between Kalshi `end_period_ts` and Polymarket `timestamp`.

### Granger Error-Correction Asymmetry (Who Actually Leads?)

Estimating `dK[t+1] = a + b1*dP[t] + b2*dK[t] + g*(P[t] - K[t])` and symmetrically for `dP[t+1]`:
- **ALL_1M:**
  - `dK[t+1]` (`R² = 0.0061`): `dP[t] = +0.002 (t = +0.2)`, `(P - K)[t] = +0.112 (t = +8.4)`
  - `dP[t+1]` (`R² = 0.1541`): `dK[t] = +0.102 (t = +7.2)`, **`(P - K)[t] = -0.648 (t = -40.9)`**
- **SPORTS_INPLAY:**
  - `dK[t+1]` (`R² = 0.0066`): `dP[t] = -0.011 (t = -0.6)`, `(P - K)[t] = +0.138 (t = +4.7)`
  - `dP[t+1]` (`R² = 0.2254`): **`(P - K)[t] = -0.835 (t = -28.6)`**
- **Interpretation:** During live sports, when Polymarket and Kalshi diverge at bar `t`, **~83.5% of the next-minute convergence comes from Polymarket snapping back toward Kalshi**, vs only **~13.8%** from Kalshi moving toward Polymarket. At 1-minute resolution, Kalshi is already as fast or faster than Polymarket (or Polymarket's 1-minute price snapshots have more transitory noise).
- In **SPORTS_PREGAME**, `dP[t] -> dK[t+1]` is statistically positive (`b = +0.572, t = +37.8`), but pregame moves are microscopic (`0.30¢` mean `|P-K|`, `0.0%` fee-clearing bars) — far too small to clear spread + fees.

### Conditional Catch-Up After `>= 2¢ / 3¢ / 5¢` Single-Bar Moves (ALL_1M, Event-Clustered 95% CI)

| Direction & Move Size | `+1m` Catch-Up | `+2m` Catch-Up | `+5m` Catch-Up | `+15m` Catch-Up |
| :--- | :---: | :---: | :---: | :---: |
| **Poly -> Kalshi `>= 2¢`** | `+0.46¢ [+0.11, +0.85]` (n=1,082) | `+0.43¢ [-0.07, +0.92]` | `+0.53¢ [-0.10, +1.25]` | `-0.05¢ [-1.06, +1.06]` |
| **Poly -> Kalshi `>= 3¢`** | `+0.46¢ [-0.07, +1.00]` (n=704) | `+0.44¢ [-0.18, +1.13]` | `+0.47¢ [-0.28, +1.33]` | `-0.33¢ [-1.72, +1.21]` |
| **Poly -> Kalshi `>= 5¢`** | `+0.54¢ [-0.15, +1.21]` (n=408) | `+0.46¢ [-0.37, +1.36]` | `+0.32¢ [-0.68, +1.48]` | `-0.40¢ [-2.00, +1.32]` |
| **Kalshi -> Poly `>= 3¢`** | `+0.03¢ [-0.48, +0.50]` (n=715) | `-0.19¢ [-0.92, +0.52]` | `+0.03¢ [-0.79, +0.94]` | `-0.72¢ [-2.09, +0.73]` |

Even the upper bound of Kalshi's `+1m` catch-up (`~0.46–0.54¢`) is less than **one-third** of Kalshi's `1.0¢` spread + `~1.4–1.75¢` taker fee.

---

## 4. Kalshi-Only Tradeable EV (Net of Fees, 15-Bar Cooldown, Event-Clustered 95% CIs)

Signals trigger on `|P_poly[t] - K_mid[t]| >= thresh` with a 15-bar per-market cooldown. We report both **strictly causal `t+1` entry** (realistic execution after observing bar `t`) and **contemporaneous `t0` entry** (unrealistic zero-latency upper bound), plus **passive maker** (resting at Kalshi touch for up to 15 bars, scored under strict cross-through and touch-or-cross fill rules, net of `0.0175*p*(1-p)` maker fees).

### ALL_1M Panel

| Threshold | Execution Mode | Fill Rate | Net `+5m` Markout | Net `+15m` Markout | Net Settlement EV (Settled Markets) |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **`>= 2¢`** | **Taker `t+1` (causal)** | 100% | **`-2.09¢ [-3.21, -1.06]`** | `-0.40¢ [-2.21, +1.51]` | `-1.75¢ [-10.05, +6.72]` (n=120, ev=45) |
| `>= 2¢` | *Taker `t0` (upper bound)* | 100% | — | `+1.27¢ [-0.81, +3.44]` | `-0.87¢ [-8.22, +6.36]` (n=146, ev=45) |
| `>= 2¢` | **Maker (strict cross)** | `37.7%` | — | `+1.75¢ [-1.51, +4.61]` | **`-3.47¢ [-13.75, +7.01]`** filled / `-2.07¢` uncond |
| `>= 2¢` | *Maker (touch-or-cross)* | `59.3%` | — | — | `-1.51¢ [-10.19, +7.68]` (n=120, ev=45) |
| **`>= 3¢`** | **Taker `t+1` (causal)** | 100% | **`-1.10¢ [-2.12, -0.07]`** | `-0.51¢ [-3.00, +1.75]` | `+1.60¢ [-7.89, +10.52]` (n=66, ev=38) |
| `>= 3¢` | *Taker `t0` (upper bound)* | 100% | — | `+2.90¢ [-0.39, +6.28]` | `+4.61¢ [-4.10, +13.48]` (n=75, ev=39) |
| `>= 3¢` | **Maker (strict cross)** | `54.0%` | — | `+0.84¢ [-2.58, +4.40]` | **`-2.14¢ [-13.54, +9.08]`** filled / `-1.17¢` uncond |
| `>= 3¢` | *Maker (touch-or-cross)* | `77.6%` | — | — | `-0.06¢ [-9.83, +10.57]` (n=59, ev=37) |
| **`>= 5¢`** | **Taker `t+1` (causal)** | 100% | **`-1.34¢ [-2.07, -0.50]`** | `-1.88¢ [-4.22, +0.30]` | `-1.07¢ [-13.03, +10.43]` (n=46, ev=33) |
| `>= 5¢` | *Taker `t0` (upper bound)* | 100% | — | `+0.21¢ [-2.81, +3.07]` | `+2.13¢ [-9.79, +13.62]` (n=52, ev=34) |
| `>= 5¢` | **Maker (strict cross)** | `57.7%` | — | `-0.84¢ [-4.26, +2.70]` | **`-3.16¢ [-16.86, +11.52]`** filled / `-1.82¢` uncond |
| `>= 5¢` | *Maker (touch-or-cross)* | `92.3%` | — | — | `-0.22¢ [-12.48, +11.06]` (n=48, ev=34) |

### Regime & Per-Category Breakdown

- **SPORTS_PREGAME:** Virtually zero actionable signals (`n = 12` at `>= 2¢`, `n = 1` at `>= 3¢`, `n = 0` at `>= 5¢` across 44 events). At `>= 2¢`, causal `t+1` taker loses `-3.88¢ [-27.40, +21.80]` to settlement and `-1.34¢ [-2.19, -0.41]` to `+15m` markout; strict-cross maker has `0.0%` fill rate.
- **SPORTS_INPLAY:** Accounts for `>90%` of signals, and every causal `t+1` taker (`-1.52¢` at `2¢`, `+0.77¢ [-7.84, +9.47]` at `3¢`, `-1.07¢` at `5¢`) and strict-cross maker (`-3.47¢`, `-2.14¢`, `-3.16¢`) is negative or has a CI centered near zero.
- **FED_60M (14-day hourly panel, 3 FOMC meetings):** Trading `>= 2¢` divergences at `t+1` loses **`-1.27¢ [-1.97, -0.12]`** at `+15h` markout (`n=56`); `>= 3¢` loses `-0.68¢ [-2.59, +1.55]` (`n=13`); strict-cross maker fills only `12.4%` of signals for `+0.04¢ [-1.25, +1.96]` (`2¢`) and `-1.92¢` (`3¢`).
- **Per-Category (`>= 3¢` causal `t+1` taker / strict maker):** No category achieves a statistically positive 95% CI — `NBA` (`+2.62¢ [-25.44, +31.82]`, `+15m = -3.22¢`), `NFL` (`-0.03¢ [-30.53, +29.27]`), `NHL` (`+20.91¢ [-3.52, +47.13]`, only `n=8` / 7 events), `EPL` (`-2.22¢ [-12.96, +7.34]`, maker `-8.35¢`), `FED` (`n=0` settled at 1m).

---

## 5. Verdict & Unanswered Questions

**Verdict: NO-GO.**
1. **Markets are already tightly cross-venue arbitraged at 1-minute resolution:** Median `|P_poly - P_kalshi_mid| = 0.00¢`, contemporaneous `r = +0.7109`, and `0.0%` of pregame sports bars clear Kalshi's taker fee.
2. **Kalshi does not systematically lag Polymarket:** Granger error-correction shows Polymarket does `~65–84%` of the next-minute convergence back to Kalshi during live sports, not the other way around.
3. **Zero net-of-fee tradeable edge:** Strictly causal `t+1` taker `+5m` markouts are **statistically significantly negative** at every threshold (`-2.09¢`, `-1.10¢`, `-1.34¢`), settlement EVs are negative or noise, and passive maker fills suffer classic adverse selection (`-2.14¢` to `-3.47¢` on strict cross-through fills).

**Unanswered questions / residual scope:**
- **Sub-second WebSocket latency arbitrage (0.1s–5s):** Historical 1-minute bars cannot rule out millisecond/sub-second cross-venue latency during live plays or FOMC headline releases, though competing against colocated institutional cross-venue market makers on a fee-bearing venue (`1.75¢` taker / `0.44¢` maker) without Polymarket hedging access is structurally disadvantaged.
- **Unmatched long-tail / non-sports politics & culture markets:** Not tested here due to thin Kalshi liquidity or subtle settlement-rule differences; would require manual rule-by-rule legal review and would still face Kalshi's quadratic fee drag.
