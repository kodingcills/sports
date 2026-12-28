# Credit-Spread Regime Timing, Yield-Curve Duration Rotation, Cross-Bond Momentum, Credit-to-Equity Lead-Lag: Falsification

**Verdict: NO-GO.** 0 of 98 pre-registered sleeves clear the bar (held-out OOS excess-Sharpe 95% CI > 0, plus beating the natural buy-and-hold benchmark where the sleeve is a timing rule, plus Benjamini-Hochberg q < 0.05). **No sleeve has an OOS excess-over-T-bill Sharpe whose 95% CI is above 0.** The smallest BH q is 1.000 on the main hypothesis and 0.999 on excess > 0, at both 3 bps and 5 bps per side.

$0 live capital, $0 BigQuery, $0 paid APIs. Script: `research/credit_rates_timing_falsification.py`. Data cache: `data/spl130/` (gitignored).

## Data and the FRED outage

- **Real Yahoo Finance daily `adjclose` total returns** (distributions included) for `SHY, IEI, IEF, TLT, TIP, LQD, HYG, JNK, BKLN, EMB, MUB, AGG, SPY, IWM`, through 2026-12-24. The cached `data/spl117` copies of `SHY, IEF, TLT, TIP, LQD, HYG, SPY, IWM` start on 2008-06-02, so those eight were re-pulled with full history (`HYG` from 2007-04-11, the Treasuries from 2002). No missing trading days after inception and no bad prints were found.
- **FRED was unavailable.** `fredgraph.csv` for `BAMLH0A0HYM2`, `BAMLC0A0CM`, `T10Y2Y` and `T10Y3M` failed on every attempt on 2026-12-28 (curl HTTP/2 INTERNAL_ERROR, HTTP/1.1 and Python urllib read timeouts, from both the Mac and the box). A HEAD request returned headers, but the body never arrived. So the ICE BofA OAS series were **not** used.
- **Curve slopes** come from the US Treasury daily par yield curve CSVs (home.treasury.gov, 2002-2026): 10Y-2Y and 10Y-3M. These are the same constant-maturity yields behind FRED `T10Y2Y`/`T10Y3M`.
- **HY credit-spread regime proxy:** `spread_proxy = -log(HYG/IEF)` from total-return prices. It rises when HY underperforms intermediate Treasuries. "Calm/tightening" means the proxy is below its 60d or 120d moving average. The proxy widens in the known credit shocks: +0.27 (log) Sep-Dec 2008, +0.31 over 2020-02-19..2020-03-23. **Its weakness:** in 2022 it *fell* 0.04, because IEF's duration losses were larger than HYG's, so the regime read "calm" on 68% of 2022 days. An IG proxy (`-log(LQD/IEF)`) is reported as a sensitivity.
- `DGS3MO` from `data/spl117/DGS3MO.csv.gz` (through 2026-12-22, forward-filled).

## Design

- Sample from inception (2007 where available) to 2026-12-24. IS = inception-2020. **Held-out OOS = 2021-01-04..2026-12-24.**
- **Anti-leakage, literal reading of the pre-registration:** a credit-spread-proxy signal observed at close t-2 sets the position held over close t -> close t+1. An ETF-price or Treasury-curve signal observed at close t-1 sets the position held over close t -> close t+1. This was checked in code: the stored targets match the 2-day-shifted proxy gate and the 1-day-shifted ETF/curve gates on 100% of decision rows.
- Costs: **3 bps per side** primary, **5 bps** stress. Short legs pay **100 bps/yr** borrow. Idle cash and short proceeds earn DGS3MO. Sharpe is excess over DGS3MO. 20-day circular block bootstrap, 2,000 draws, for Sharpe CIs and paired Sharpe-difference CIs.
- Rebalance: HY momentum gates and TLT TSMOM monthly. Spread-regime, curve and lead-lag gates daily. Rotation monthly and weekly, as specified.
- BH family: all 98 sleeves. L/S sleeves are tested on excess > 0. Timing and long-only rotation sleeves are tested on beating their natural benchmark: HYG for HY timing, TLT or IEF for duration timing and long-only TLT TSMOM, the monthly equal-weight 8-bond basket (EW8) for rotation, and SPY or IWM for lead-lag.
- Sleeve counts: HY timing 20 (16 momentum-gated, 4 spread-regime), HYG/IEF L/S 2, curve duration timing 12, TLT TSMOM 8, long-only/dual rotation 32, L/S rotation 16, credit-to-equity lead-lag 8.

## Benchmarks (excess-over-T-bill Sharpe)

| Benchmark | IS Sharpe | OOS Sharpe | OOS CAGR | OOS MaxDD |
|---|---:|---:|---:|---:|
| HYG | 0.43 | 0.01 | 3.32% | -15.8% |
| SHY | 0.73 | -0.96 | 1.63% | -5.7% |
| IEF | 0.62 | -0.68 | -1.82% | -22.2% |
| TLT | 0.46 | -0.68 | -7.74% | -44.0% |
| AGG | 0.65 | -0.64 | -0.41% | -18.0% |
| EW8 bonds | 0.87 | -0.58 | -0.46% | -19.4% |
| SPY | 0.50 | 0.64 | 13.65% | -24.5% |
| IWM | 0.42 | 0.25 | 6.67% | -31.9% |
| DGS3MO T-bills | | | 3.52% | |

Bonds had a lost OOS period: T-bills beat every Treasury and aggregate bond benchmark on excess Sharpe over 2021-2026.

## Results by family (3 bps/side, OOS)

1. **HY credit timing (20 + 2 sleeves): NO-GO.** OOS excess Sharpe ranges from -0.92 to +0.27.
   - Spread-regime gates were the worst: -0.67 to -0.92, and significantly *worse* than buy-and-hold HYG (for example ma120/off-SHY: -0.93 vs HYG, CI [-1.43, -0.46]). The proxy flips often, and parking in SHY during 2021-2023 was costly.
   - Best: 6m absolute HYG momentum to T-bills, OOS Sharpe 0.27 [-0.39, 0.95], vs HYG +0.26 [-0.35, 0.89], CAGR 4.65%. It is basically HYG with a small 2022 dodge (2022: -0.7% vs HYG -11.0%). Ex-2022 its Sharpe trails HYG by -0.09.
   - HYG/IEF L/S gated by the spread regime: 0.09 and -0.16.
2. **Yield-curve duration timing and TLT TSMOM (12 + 8): NO-GO.** OOS excess Sharpe ranges from -0.83 to +0.01 for curve timing, and from -1.13 to -0.06 for TLT TSMOM.
   - The closest candidate is **TLT when 10Y-2Y rose over 60d, else T-bills**: OOS Sharpe 0.01 [-0.75, 0.82], CAGR 3.17% vs T-bills 3.52%. It "beats" TLT by +0.69 [+0.09, +1.30] (p = 0.011) only because TLT lost -7.7%/yr. It trailed TLT in-sample (Sharpe difference -0.18). Next-open execution drops it to -0.31, 10 bps/side to -0.12, and it is -0.02 at 5 bps. BH q = 1.000.
   - Slope-sign rules (10Y-2Y > 0, 10Y-3M > 0) were hurt because the curve was inverted for all of 2023 and most of 2022 and 2024, so they sat out the 2023-2025 bond carry.
3. **Cross-bond momentum rotation (32 + 16): NO-GO.** Every long-only/dual sleeve has a negative OOS excess Sharpe (-1.03 to -0.15). The best L/S top-2 minus bottom-2 is 12m weekly, at 0.19 [-0.55, 0.92], with IS -0.18 to -0.24.
4. **Credit-to-equity lead-lag (8): NO-GO.** Every sleeve trails buy-and-hold SPY or IWM on OOS Sharpe.
   - Best: SPY gated by HYG-IEF 20d excess > 0, OOS Sharpe 0.38 [-0.45, 1.20] vs SPY 0.64, difference -0.26 [-0.77, +0.24]. It lost -21.7% in 2022.
   - The spread-regime gates on SPY scored 0.33 and 0.15. On IWM, all four scored between -0.41 and 0.03.

## Non-registered sensitivity worth recording (not a pass)

The IG proxy gate (`-log(LQD/IEF)` < its 120d MA, 2-day lag) applied to SPY, with T-bills otherwise, is the only variant with an OOS excess-Sharpe CI above 0: **1.01 [0.31, 1.71]**, CAGR 14.3%, MaxDD -8.3%, and +0.2% in 2022 (it held SPY on only 17% of 2022 days). It still fails the bar that matters:
- Sharpe minus SPY is +0.37 [-0.21, +1.00] OOS, +0.10 [-0.37, +0.56] IS, and +0.19 [-0.19, +0.56] over the full sample.
- Full-sample CAGR is 9.1% vs SPY 10.6%.
- At 10 bps/side, the OOS difference falls to +0.29. With next-open execution, it falls to +0.09.
- Ex-2022, it is 1.21 vs SPY 1.12, so most of the OOS Sharpe gain comes from sitting out 2022.
- The 60d version scores only 0.68 OOS (difference vs SPY +0.05).
- It was not pre-registered, and it uses a proxy rather than IG OAS.

It is a drawdown-reduction overlay, not demonstrated alpha. If FRED becomes reachable, rerunning it on actual `BAMLC0A0CM` with the 2-day publication lag is the one follow-up worth doing. It would still need to beat SPY with CI > 0.

Other sensitivities: the HY proxy with a 1-day lag gives HY timing -0.59/-0.82 and SPY lead-lag 0.23/-0.06. The IG proxy on HY timing gives -0.46/+0.10.

## Robustness checks on the closest pre-registered sleeves (none qualified as a survivor)

| Sleeve | OOS Sharpe | Next-open | 10 bps/side | Ex-2022 | IS diff vs bench | OOS diff vs bench |
|---|---:|---:|---:|---:|---:|---:|
| curve TLT, 10Y-2Y rising 60d, else T-bills | 0.01 | -0.31 | -0.12 | -0.00 | -0.18 | +0.69 |
| curve IEF, 10Y-2Y rising 60d, else T-bills | -0.08 | -0.40 | -0.37 | -0.13 | -0.33 | +0.60 |
| HYG 6m momentum, else T-bills | 0.27 | 0.38 | 0.25 | 0.42 | +0.07 | +0.26 |
| SPY gated by HYG-IEF 20d excess | 0.38 | 0.44 | 0.22 | 1.00 | +0.25 | -0.26 |
| dual top-2 6m monthly rotation | -0.15 | -0.12 | -0.22 | 0.01 | -0.11 | +0.44 |

## Caveats

- The credit-spread regime uses an ETF proxy, not ICE BofA OAS, because of the FRED outage. The proxy is contaminated by duration in 2022, as described above. The actual-OAS test remains unrun. Given that every OAS-style proxy variant and the direct HYG-IEF excess-return gates failed, and that the lead-lag bar is beating SPY, a reversal looks unlikely, but it is not proven.
- Short proceeds are credited DGS3MO (the institutional convention). A retail zero-rebate case would only make the L/S sleeves worse.
- Timing gates trade at the close under the stated lag. Next-open checks were run on the closest sleeves.

## Unanswered questions and tests left

- Actual ICE BofA HY/IG OAS regimes once FRED `fredgraph.csv` serves bodies again, especially the IG-OAS -> SPY overlay above.
- Credit-to-equity lead-lag at weekly/monthly horizons, or with credit as a cross-sectional signal across equity sectors. Daily gating mostly reproduces equity beta with extra turnover (lead-lag turnover is about 26x/yr).
- Nothing here supports moving capital. The $0 live-capital gate stays in place.

## Full results (3 bps/side primary; Sharpe = excess over DGS3MO)

| Sleeve | IS Sharpe | OOS Sharpe [95% CI] | Bench | OOS Sharpe − bench [95% CI] | OOS Sharpe − SPY | BH q | OOS CAGR | OOS MaxDD | Corr SPY | OOS Sharpe @5bps | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `hy_mom_1m_abs_offSHY` | 0.76 | -0.77 [-1.49, -0.06] | HYG | -0.78 [-1.27, -0.29] | -1.41 | 1.000 | -0.6% | -18.6% | 0.49 | -0.82 | +0.3% | -14.7% | +2.7% | +4.4% | +7.6% | -2.3% |
| `hy_mom_1m_abs_offTBILL` | 0.69 | -0.68 [-1.40, 0.01] | HYG | -0.69 [-1.25, -0.16] | -1.32 | 1.000 | -0.0% | -14.8% | 0.50 | -0.71 | +1.0% | -11.4% | +1.9% | +4.5% | +7.1% | -2.2% |
| `hy_mom_1m_relSHY_offSHY` | 0.58 | -0.87 [-1.59, -0.16] | HYG | -0.88 [-1.35, -0.36] | -1.51 | 1.000 | -1.1% | -22.6% | 0.49 | -0.92 | -0.9% | -17.9% | +2.8% | +6.0% | +7.4% | -1.8% |
| `hy_mom_1m_relSHY_offTBILL` | 0.48 | -0.75 [-1.43, -0.03] | HYG | -0.76 [-1.28, -0.24] | -1.39 | 1.000 | -0.4% | -19.6% | 0.51 | -0.78 | -0.2% | -15.2% | +2.0% | +6.7% | +7.0% | -1.0% |
| `hy_mom_3m_abs_offSHY` | 0.59 | -0.17 [-0.84, 0.47] | HYG | -0.18 [-0.70, +0.31] | -0.81 | 1.000 | 2.6% | -11.2% | 0.56 | -0.19 | +1.2% | -7.7% | +8.1% | +8.0% | +7.4% | -0.7% |
| `hy_mom_3m_abs_offTBILL` | 0.51 | 0.04 [-0.62, 0.66] | HYG | +0.03 [-0.55, +0.62] | -0.60 | 1.000 | 3.6% | -6.3% | 0.55 | 0.03 | +1.4% | -2.8% | +8.5% | +8.0% | +7.5% | -0.6% |
| `hy_mom_3m_relSHY_offSHY` | 0.66 | -0.14 [-0.83, 0.48] | HYG | -0.15 [-0.72, +0.43] | -0.78 | 1.000 | 2.7% | -9.0% | 0.47 | -0.16 | +1.2% | -4.6% | +7.2% | +8.0% | +5.7% | -0.7% |
| `hy_mom_3m_relSHY_offTBILL` | 0.56 | 0.09 [-0.56, 0.71] | HYG | +0.08 [-0.54, +0.67] | -0.54 | 1.000 | 3.8% | -5.1% | 0.47 | 0.08 | +1.4% | +0.1% | +8.8% | +8.0% | +5.8% | -0.6% |
| `hy_mom_6m_abs_offSHY` | 0.53 | 0.07 [-0.61, 0.74] | HYG | +0.06 [-0.47, +0.58] | -0.57 | 1.000 | 3.7% | -7.2% | 0.55 | 0.06 | +3.8% | -5.8% | +8.0% | +8.0% | +8.6% | +0.6% |
| `hy_mom_6m_abs_offTBILL` | 0.51 | 0.27 [-0.39, 0.95] | HYG | +0.26 [-0.35, +0.89] | -0.36 | 1.000 | 4.7% | -4.6% | 0.56 | 0.27 | +3.8% | -0.7% | +7.4% | +8.0% | +8.6% | +1.0% |
| `hy_mom_6m_relSHY_offSHY` | 0.96 | -0.08 [-0.74, 0.57] | HYG | -0.09 [-0.58, +0.40] | -0.72 | 1.000 | 3.0% | -7.2% | 0.56 | -0.09 | +3.8% | -5.8% | +7.3% | +8.0% | +6.3% | -0.9% |
| `hy_mom_6m_relSHY_offTBILL` | 0.87 | 0.14 [-0.49, 0.81] | HYG | +0.13 [-0.46, +0.74] | -0.50 | 1.000 | 4.1% | -4.9% | 0.55 | 0.13 | +3.8% | -0.7% | +6.7% | +8.0% | +7.0% | -0.3% |
| `hy_mom_12m_abs_offSHY` | 0.55 | 0.05 [-0.63, 0.76] | HYG | +0.04 [-0.46, +0.54] | -0.59 | 1.000 | 3.6% | -7.8% | 0.59 | 0.05 | +3.8% | -6.1% | +7.7% | +8.0% | +8.6% | +0.6% |
| `hy_mom_12m_abs_offTBILL` | 0.50 | 0.23 [-0.44, 0.92] | HYG | +0.22 [-0.35, +0.78] | -0.40 | 1.000 | 4.5% | -7.7% | 0.59 | 0.23 | +3.8% | -2.9% | +9.4% | +8.0% | +8.6% | +0.6% |
| `hy_mom_12m_relSHY_offSHY` | 0.58 | -0.08 [-0.79, 0.65] | HYG | -0.09 [-0.56, +0.39] | -0.71 | 1.000 | 3.0% | -11.3% | 0.57 | -0.08 | +3.8% | -9.6% | +7.7% | +8.0% | +8.6% | +0.8% |
| `hy_mom_12m_relSHY_offTBILL` | 0.53 | 0.07 [-0.61, 0.81] | HYG | +0.06 [-0.47, +0.64] | -0.56 | 1.000 | 3.8% | -9.0% | 0.58 | 0.07 | +3.8% | -7.0% | +9.4% | +8.0% | +8.6% | +0.6% |
| `hy_spreadregime_ma60_offSHY` | 0.44 | -0.75 [-1.46, -0.01] | HYG | -0.76 [-1.24, -0.35] | -1.39 | 1.000 | -1.2% | -26.3% | 0.52 | -0.86 | -0.5% | -20.8% | +6.8% | +4.6% | +6.2% | -0.2% |
| `hy_spreadregime_ma60_offTBILL` | 0.38 | -0.67 [-1.40, 0.08] | HYG | -0.68 [-1.17, -0.24] | -1.31 | 1.000 | -0.6% | -26.0% | 0.55 | -0.73 | +0.5% | -20.7% | +8.0% | +4.1% | +6.4% | +1.0% |
| `hy_spreadregime_ma120_offSHY` | 0.75 | -0.92 [-1.74, -0.10] | HYG | -0.93 [-1.43, -0.46] | -1.55 | 1.000 | -2.2% | -30.8% | 0.55 | -1.01 | -0.5% | -25.0% | +7.5% | +4.4% | +5.8% | -1.0% |
| `hy_spreadregime_ma120_offTBILL` | 0.66 | -0.82 [-1.66, 0.04] | HYG | -0.82 [-1.36, -0.36] | -1.45 | 1.000 | -1.5% | -30.9% | 0.58 | -0.86 | +0.3% | -25.7% | +8.6% | +4.9% | +6.9% | +0.7% |
| `hy_ief_ls_spreadregime_ma60` | 0.08 | 0.09 [-0.60, 0.82] | — | — (L/S: excess test) | -0.54 | 1.000 | 3.9% | -8.9% | 0.41 | -0.04 | +2.0% | -2.3% | +9.3% | +8.4% | +2.7% | +3.5% |
| `hy_ief_ls_spreadregime_ma120` | 0.25 | -0.16 [-0.82, 0.57] | — | — (L/S: excess test) | -0.79 | 1.000 | 2.4% | -12.2% | 0.43 | -0.26 | -0.2% | -2.9% | +8.3% | +8.3% | +0.3% | +1.2% |
| `curve_TLT_t10y2y_pos_offSHY` | 0.49 | -0.79 [-1.42, -0.13] | TLT | -0.11 [-0.64, +0.43] | -1.42 | 1.000 | -5.5% | -31.5% | 0.01 | -0.79 | -4.6% | -20.3% | +4.2% | -9.5% | +4.2% | -4.2% |
| `curve_TLT_t10y2y_pos_offTBILL` | 0.49 | -0.73 [-1.38, -0.07] | TLT | -0.05 [-0.61, +0.53] | -1.36 | 1.000 | -4.8% | -28.5% | 0.00 | -0.73 | -4.6% | -18.0% | +5.4% | -9.2% | +4.2% | -4.2% |
| `curve_TLT_t10y3m_pos_offSHY` | 0.40 | -0.71 [-1.37, 0.02] | TLT | -0.03 [-0.56, +0.50] | -1.35 | 1.000 | -4.8% | -38.6% | 0.02 | -0.73 | -4.6% | -32.4% | +4.2% | +0.5% | +15.7% | -4.2% |
| `curve_TLT_t10y3m_pos_offTBILL` | 0.40 | -0.65 [-1.35, 0.07] | TLT | +0.03 [-0.58, +0.60] | -1.29 | 1.000 | -4.1% | -38.5% | 0.01 | -0.66 | -4.6% | -32.2% | +5.4% | +1.9% | +17.2% | -4.2% |
| `curve_TLT_t10y2y_rise60_offSHY` | 0.31 | -0.19 [-1.00, 0.57] | TLT | +0.48 [-0.08, +1.05] | -0.83 | 1.000 | 1.0% | -21.8% | 0.06 | -0.27 | -6.9% | -3.1% | +4.5% | +2.3% | +3.2% | +6.7% |
| `curve_TLT_t10y2y_rise60_offTBILL` | 0.31 | 0.01 [-0.75, 0.82] | TLT | +0.69 [+0.09, +1.30] | -0.62 | 1.000 | 3.2% | -15.9% | 0.04 | -0.02 | -6.2% | +2.9% | +5.5% | +4.2% | +3.7% | +9.4% |
| `curve_IEF_t10y2y_pos_offSHY` | 0.63 | -0.83 [-1.56, -0.15] | IEF | -0.15 [-0.60, +0.30] | -1.46 | 1.000 | -1.0% | -16.0% | 0.01 | -0.84 | -3.3% | -9.7% | +4.2% | -2.1% | +8.0% | -1.8% |
| `curve_IEF_t10y2y_pos_offTBILL` | 0.65 | -0.72 [-1.41, -0.01] | IEF | -0.04 [-0.62, +0.55] | -1.35 | 1.000 | -0.2% | -15.8% | -0.02 | -0.72 | -3.3% | -7.2% | +5.4% | -1.7% | +8.0% | -1.8% |
| `curve_IEF_t10y3m_pos_offSHY` | 0.56 | -0.82 [-1.57, -0.05] | IEF | -0.14 [-0.59, +0.29] | -1.46 | 1.000 | -1.1% | -20.5% | 0.06 | -0.86 | -3.3% | -15.7% | +4.2% | +2.6% | +9.4% | -1.8% |
| `curve_IEF_t10y3m_pos_offTBILL` | 0.55 | -0.72 [-1.47, 0.09] | IEF | -0.04 [-0.62, +0.53] | -1.36 | 1.000 | -0.4% | -20.3% | 0.07 | -0.74 | -3.3% | -15.4% | +5.4% | +4.1% | +10.9% | -1.8% |
| `curve_IEF_t10y2y_rise60_offSHY` | 0.32 | -0.51 [-1.29, 0.27] | IEF | +0.17 [-0.30, +0.65] | -1.15 | 1.000 | 0.9% | -10.8% | 0.03 | -0.67 | -3.6% | -3.0% | +4.3% | +1.3% | +4.9% | +1.7% |
| `curve_IEF_t10y2y_rise60_offTBILL` | 0.34 | -0.08 [-0.88, 0.71] | IEF | +0.60 [-0.02, +1.28] | -0.72 | 1.000 | 3.0% | -6.3% | -0.00 | -0.17 | -2.8% | +3.0% | +5.3% | +3.2% | +5.3% | +4.2% |
| `tlt_tsmom_ls_1m` | -0.08 | -0.06 [-0.84, 0.75] | — | — (L/S: excess test) | -0.69 | 1.000 | 1.5% | -33.5% | -0.06 | -0.07 | +15.1% | +24.1% | +1.8% | -11.8% | +8.8% | -21.8% |
| `tlt_tsmom_lo_1m` | 0.27 | -0.56 [-1.36, 0.21] | TLT | +0.11 [-0.57, +0.77] | -1.20 | 1.000 | -2.3% | -22.1% | 0.00 | -0.58 | +5.5% | -5.8% | +4.1% | -9.7% | +6.8% | -13.0% |
| `tlt_tsmom_ls_3m` | 0.30 | -0.06 [-0.84, 0.68] | — | — (L/S: excess test) | -0.69 | 1.000 | 1.4% | -32.9% | -0.06 | -0.07 | +4.5% | +34.1% | -8.0% | +1.2% | -8.0% | -9.4% |
| `tlt_tsmom_lo_3m` | 0.50 | -0.68 [-1.32, -0.02] | TLT | -0.00 [-0.74, +0.72] | -1.32 | 1.000 | -2.1% | -18.8% | -0.00 | -0.69 | +0.7% | -2.0% | -0.5% | -2.8% | -1.7% | -6.1% |
| `tlt_tsmom_ls_6m` | -0.00 | -0.08 [-0.88, 0.68] | — | — (L/S: excess test) | -0.72 | 1.000 | 1.1% | -31.9% | -0.08 | -0.09 | +3.3% | +34.1% | -10.0% | -9.3% | -4.9% | -0.8% |
| `tlt_tsmom_lo_6m` | 0.29 | -0.67 [-1.35, -0.02] | TLT | +0.01 [-0.70, +0.71] | -1.30 | 1.000 | -2.3% | -18.0% | -0.02 | -0.67 | +0.2% | -2.0% | -1.7% | -8.5% | +0.2% | -1.9% |
| `tlt_tsmom_ls_12m` | 0.20 | -0.30 [-1.04, 0.45] | — | — (L/S: excess test) | -0.93 | 1.000 | -2.2% | -44.3% | 0.00 | -0.30 | -15.0% | +45.1% | +2.8% | -7.6% | -15.7% | -11.3% |
| `tlt_tsmom_lo_12m` | 0.39 | -1.13 [-1.81, -0.40] | TLT | -0.45 [-1.28, +0.35] | -1.77 | 1.000 | -3.9% | -24.6% | 0.08 | -1.14 | -9.2% | +2.1% | +5.4% | -7.2% | -5.7% | -7.6% |
| `rot_lo_top2_1m_M` | 0.74 | -0.67 [-1.49, 0.14] | EW8 | -0.08 [-0.54, +0.35] | -1.30 | 1.000 | -1.7% | -21.3% | 0.24 | -0.71 | +0.9% | -15.8% | +5.1% | -0.8% | +9.0% | -6.7% |
| `rot_dual_top2_1m_M` | 0.74 | -0.64 [-1.48, 0.14] | EW8 | -0.06 [-0.63, +0.48] | -1.28 | 1.000 | -1.4% | -17.7% | 0.21 | -0.68 | +0.8% | -11.0% | +3.1% | -0.8% | +8.5% | -7.5% |
| `rot_lo_top2_3m_M` | 0.71 | -0.73 [-1.43, -0.03] | EW8 | -0.14 [-0.58, +0.32] | -1.36 | 1.000 | -1.6% | -18.2% | 0.30 | -0.76 | -2.2% | -12.9% | +5.9% | +0.1% | +5.2% | -4.4% |
| `rot_dual_top2_3m_M` | 0.68 | -0.70 [-1.37, 0.01] | EW8 | -0.12 [-0.73, +0.49] | -1.34 | 1.000 | -1.1% | -14.3% | 0.24 | -0.73 | -2.2% | -9.8% | +5.6% | +0.1% | +4.4% | -3.7% |
| `rot_lo_top2_6m_M` | 0.80 | -0.32 [-1.03, 0.41] | EW8 | +0.26 [-0.20, +0.75] | -0.96 | 1.000 | 1.4% | -14.6% | 0.35 | -0.35 | +3.2% | -10.5% | +7.1% | +5.3% | +7.1% | -2.7% |
| `rot_dual_top2_6m_M` | 0.78 | -0.15 [-0.80, 0.56] | EW8 | +0.44 [-0.17, +1.07] | -0.78 | 1.000 | 2.5% | -6.5% | 0.28 | -0.17 | +3.2% | -3.0% | +4.6% | +5.3% | +6.9% | -1.5% |
| `rot_lo_top2_12m_M` | 0.48 | -0.38 [-1.12, 0.41] | EW8 | +0.20 [-0.25, +0.63] | -1.02 | 1.000 | 1.1% | -16.8% | 0.50 | -0.39 | -1.5% | -13.2% | +8.0% | +6.8% | +10.5% | -2.1% |
| `rot_dual_top2_12m_M` | 0.48 | -0.29 [-1.07, 0.51] | EW8 | +0.29 [-0.32, +0.92] | -0.93 | 1.000 | 1.7% | -13.4% | 0.46 | -0.30 | -1.5% | -9.8% | +8.1% | +6.8% | +10.5% | -2.1% |
| `rot_lo_top3_1m_M` | 0.77 | -0.66 [-1.49, 0.12] | EW8 | -0.08 [-0.44, +0.28] | -1.30 | 1.000 | -1.2% | -21.8% | 0.28 | -0.70 | -0.0% | -15.6% | +8.2% | -0.5% | +8.3% | -5.6% |
| `rot_dual_top3_1m_M` | 0.74 | -0.76 [-1.57, 0.09] | EW8 | -0.18 [-0.77, +0.38] | -1.40 | 1.000 | -1.5% | -18.2% | 0.23 | -0.80 | -0.3% | -11.3% | +3.7% | -0.5% | +8.1% | -7.1% |
| `rot_lo_top3_3m_M` | 0.77 | -0.76 [-1.45, 0.01] | EW8 | -0.18 [-0.55, +0.18] | -1.40 | 1.000 | -1.3% | -16.9% | 0.30 | -0.79 | -0.7% | -12.4% | +5.2% | +0.4% | +4.1% | -3.3% |
| `rot_dual_top3_3m_M` | 0.72 | -0.69 [-1.39, 0.01] | EW8 | -0.11 [-0.69, +0.49] | -1.33 | 1.000 | -0.4% | -11.4% | 0.24 | -0.71 | -1.3% | -8.5% | +5.5% | +0.4% | +3.4% | -1.2% |
| `rot_lo_top3_6m_M` | 0.82 | -0.56 [-1.27, 0.14] | EW8 | +0.02 [-0.31, +0.35] | -1.20 | 1.000 | 0.1% | -15.2% | 0.40 | -0.58 | +1.6% | -11.4% | +5.9% | +2.6% | +6.5% | -3.4% |
| `rot_dual_top3_6m_M` | 0.79 | -0.33 [-1.03, 0.36] | EW8 | +0.26 [-0.37, +0.91] | -0.96 | 1.000 | 1.7% | -5.9% | 0.27 | -0.35 | +1.6% | -2.2% | +2.9% | +2.4% | +6.2% | -0.4% |
| `rot_lo_top3_12m_M` | 0.61 | -0.64 [-1.42, 0.15] | EW8 | -0.06 [-0.40, +0.29] | -1.28 | 1.000 | -0.2% | -16.9% | 0.51 | -0.65 | -1.8% | -13.2% | +6.8% | +3.9% | +7.4% | -2.6% |
| `rot_dual_top3_12m_M` | 0.60 | -0.57 [-1.33, 0.23] | EW8 | +0.02 [-0.62, +0.60] | -1.20 | 1.000 | 0.6% | -13.3% | 0.41 | -0.58 | -1.8% | -8.9% | +6.0% | +3.9% | +7.3% | -2.0% |
| `rot_ls_top2bot2_1m_EW_M` | -0.06 | -0.42 [-1.21, 0.35] | — | — (L/S: excess test) | -1.06 | 1.000 | -0.3% | -14.3% | -0.03 | -0.51 | +1.5% | +3.0% | -0.1% | -3.4% | +7.5% | -9.7% |
| `rot_ls_top2bot2_1m_IV_M` | -0.01 | -0.41 [-1.17, 0.35] | — | — (L/S: excess test) | -1.05 | 1.000 | 0.1% | -14.5% | -0.03 | -0.51 | +3.1% | +2.9% | -1.0% | -2.8% | +8.0% | -8.8% |
| `rot_ls_top2bot2_3m_EW_M` | -0.06 | -0.19 [-1.05, 0.60] | — | — (L/S: excess test) | -0.83 | 1.000 | 1.6% | -12.5% | -0.06 | -0.25 | +1.3% | +11.2% | +0.5% | +4.9% | -0.4% | -6.8% |
| `rot_ls_top2bot2_3m_IV_M` | -0.23 | -0.19 [-1.03, 0.64] | — | — (L/S: excess test) | -0.82 | 1.000 | 1.9% | -11.2% | -0.13 | -0.25 | -0.1% | +11.2% | +1.8% | +5.2% | -0.3% | -6.0% |
| `rot_ls_top2bot2_6m_EW_M` | 0.09 | 0.11 [-0.65, 0.87] | — | — (L/S: excess test) | -0.53 | 1.000 | 4.1% | -11.7% | 0.01 | 0.07 | +4.8% | +11.8% | +1.7% | +4.9% | +2.5% | -0.9% |
| `rot_ls_top2bot2_6m_IV_M` | -0.01 | 0.11 [-0.65, 0.88] | — | — (L/S: excess test) | -0.53 | 1.000 | 4.1% | -11.8% | -0.06 | 0.06 | +4.7% | +12.7% | +1.3% | +5.2% | +2.4% | -1.5% |
| `rot_ls_top2bot2_12m_EW_M` | -0.18 | 0.15 [-0.52, 0.84] | — | — (L/S: excess test) | -0.49 | 1.000 | 4.4% | -12.3% | 0.10 | 0.13 | -4.5% | +8.8% | +5.8% | +9.5% | +6.6% | +1.0% |
| `rot_ls_top2bot2_12m_IV_M` | -0.16 | 0.13 [-0.54, 0.84] | — | — (L/S: excess test) | -0.50 | 1.000 | 4.3% | -12.9% | 0.07 | 0.11 | -3.6% | +9.9% | +4.9% | +8.7% | +5.9% | +0.3% |
| `rot_lo_top2_1m_W` | 0.62 | -0.91 [-1.74, -0.15] | EW8 | -0.33 [-0.84, +0.11] | -1.55 | 1.000 | -3.5% | -24.9% | 0.20 | -1.01 | +0.5% | -17.6% | +4.6% | -5.7% | +5.5% | -6.1% |
| `rot_dual_top2_1m_W` | 0.63 | -0.90 [-1.70, -0.11] | EW8 | -0.32 [-0.89, +0.25] | -1.54 | 1.000 | -3.1% | -21.6% | 0.15 | -0.99 | +0.6% | -13.2% | +3.3% | -6.3% | +4.4% | -6.0% |
| `rot_lo_top2_3m_W` | 0.49 | -1.03 [-1.79, -0.28] | EW8 | -0.45 [-0.97, +0.06] | -1.67 | 1.000 | -3.5% | -25.2% | 0.24 | -1.10 | -4.5% | -17.5% | +3.4% | -1.1% | +6.3% | -5.8% |
| `rot_dual_top2_3m_W` | 0.41 | -0.98 [-1.70, -0.27] | EW8 | -0.39 [-1.05, +0.20] | -1.61 | 1.000 | -2.8% | -22.1% | 0.21 | -1.04 | -4.8% | -14.0% | +2.2% | -1.1% | +5.7% | -3.6% |
| `rot_lo_top2_6m_W` | 0.62 | -0.58 [-1.31, 0.20] | EW8 | +0.00 [-0.42, +0.45] | -1.22 | 1.000 | -0.2% | -13.4% | 0.32 | -0.64 | -0.1% | -9.2% | +5.4% | +3.1% | +5.2% | -4.5% |
| `rot_dual_top2_6m_W` | 0.56 | -0.42 [-1.16, 0.29] | EW8 | +0.17 [-0.41, +0.76] | -1.05 | 1.000 | 1.0% | -7.5% | 0.28 | -0.47 | -0.1% | -3.6% | +4.5% | +3.1% | +5.8% | -3.5% |
| `rot_lo_top2_12m_W` | 0.48 | -0.31 [-1.11, 0.48] | EW8 | +0.27 [-0.17, +0.69] | -0.95 | 1.000 | 1.5% | -13.0% | 0.42 | -0.34 | -0.9% | -10.2% | +8.5% | +5.4% | +8.9% | -1.1% |
| `rot_dual_top2_12m_W` | 0.49 | -0.26 [-1.04, 0.51] | EW8 | +0.32 [-0.32, +0.91] | -0.90 | 1.000 | 1.9% | -10.5% | 0.40 | -0.29 | -0.9% | -7.3% | +8.1% | +5.5% | +8.2% | -1.0% |
| `rot_lo_top3_1m_W` | 0.81 | -0.86 [-1.68, -0.04] | EW8 | -0.27 [-0.67, +0.10] | -1.49 | 1.000 | -2.5% | -21.4% | 0.25 | -0.95 | +0.8% | -14.5% | +5.4% | -4.9% | +4.5% | -4.8% |
| `rot_dual_top3_1m_W` | 0.84 | -0.86 [-1.74, 0.03] | EW8 | -0.27 [-0.87, +0.31] | -1.49 | 1.000 | -2.0% | -17.0% | 0.18 | -0.94 | +0.9% | -10.1% | +4.8% | -4.8% | +2.5% | -4.5% |
| `rot_lo_top3_3m_W` | 0.71 | -0.80 [-1.53, -0.07] | EW8 | -0.22 [-0.64, +0.19] | -1.44 | 1.000 | -1.6% | -19.9% | 0.28 | -0.86 | -1.0% | -13.4% | +4.5% | -0.3% | +5.1% | -3.4% |
| `rot_dual_top3_3m_W` | 0.61 | -0.85 [-1.63, -0.12] | EW8 | -0.27 [-0.91, +0.36] | -1.49 | 1.000 | -1.3% | -18.1% | 0.21 | -0.91 | -2.1% | -11.5% | +3.8% | -0.1% | +5.1% | -2.2% |
| `rot_lo_top3_6m_W` | 0.75 | -0.69 [-1.44, 0.01] | EW8 | -0.11 [-0.44, +0.22] | -1.33 | 1.000 | -0.5% | -17.1% | 0.39 | -0.74 | +0.6% | -12.5% | +5.3% | +1.5% | +6.7% | -3.5% |
| `rot_dual_top3_6m_W` | 0.68 | -0.48 [-1.23, 0.17] | EW8 | +0.11 [-0.46, +0.69] | -1.11 | 1.000 | 1.0% | -6.4% | 0.25 | -0.52 | +0.6% | -2.6% | +4.4% | +1.4% | +5.6% | -3.0% |
| `rot_lo_top3_12m_W` | 0.63 | -0.68 [-1.54, 0.17] | EW8 | -0.10 [-0.46, +0.24] | -1.32 | 1.000 | -0.3% | -18.3% | 0.46 | -0.72 | -0.8% | -13.4% | +5.4% | +3.6% | +6.2% | -1.4% |
| `rot_dual_top3_12m_W` | 0.62 | -0.53 [-1.39, 0.30] | EW8 | +0.05 [-0.57, +0.65] | -1.17 | 1.000 | 0.9% | -12.0% | 0.37 | -0.57 | -0.8% | -7.8% | +6.6% | +3.5% | +5.3% | -1.0% |
| `rot_ls_top2bot2_1m_EW_W` | -0.28 | -0.61 [-1.35, 0.12] | — | — (L/S: excess test) | -1.25 | 1.000 | -2.0% | -18.3% | -0.13 | -0.79 | -0.8% | +1.8% | +1.5% | -7.0% | -2.2% | -4.7% |
| `rot_ls_top2bot2_1m_IV_W` | -0.25 | -0.68 [-1.46, 0.06] | — | — (L/S: excess test) | -1.32 | 1.000 | -2.1% | -17.8% | -0.15 | -0.91 | -1.7% | +3.2% | +1.4% | -7.9% | -2.0% | -5.0% |
| `rot_ls_top2bot2_3m_EW_W` | -0.29 | -0.65 [-1.49, 0.22] | — | — (L/S: excess test) | -1.29 | 1.000 | -2.0% | -21.8% | -0.10 | -0.76 | -5.5% | +1.3% | -2.6% | +1.3% | +0.5% | -6.6% |
| `rot_ls_top2bot2_3m_IV_W` | -0.42 | -0.59 [-1.46, 0.26] | — | — (L/S: excess test) | -1.23 | 1.000 | -1.1% | -18.2% | -0.15 | -0.74 | -6.1% | +1.5% | -0.3% | +2.9% | +1.5% | -5.3% |
| `rot_ls_top2bot2_6m_EW_W` | -0.17 | -0.22 [-0.95, 0.47] | — | — (L/S: excess test) | -0.86 | 1.000 | 1.3% | -14.4% | -0.04 | -0.30 | +1.7% | +13.9% | -3.7% | +1.1% | +0.2% | -4.3% |
| `rot_ls_top2bot2_6m_IV_W` | -0.15 | -0.14 [-0.84, 0.56] | — | — (L/S: excess test) | -0.78 | 1.000 | 2.2% | -12.7% | -0.08 | -0.25 | +1.4% | +14.9% | -2.8% | +2.2% | +1.9% | -3.6% |
| `rot_ls_top2bot2_12m_EW_W` | -0.24 | 0.19 [-0.55, 0.89] | — | — (L/S: excess test) | -0.45 | 1.000 | 4.8% | -11.4% | 0.03 | 0.14 | -5.2% | +13.7% | +5.0% | +7.0% | +7.0% | +2.0% |
| `rot_ls_top2bot2_12m_IV_W` | -0.18 | 0.19 [-0.55, 0.92] | — | — (L/S: excess test) | -0.44 | 1.000 | 4.8% | -12.3% | 0.00 | 0.13 | -2.4% | +14.8% | +3.6% | +7.0% | +6.2% | +0.2% |
| `leadlag_SPY_spreadregime_ma60` | 0.56 | 0.33 [-0.46, 1.12] | SPY | -0.31 [-0.79, +0.17] | -0.31 | 1.000 | 7.0% | -34.3% | 0.74 | 0.30 | +17.4% | -26.8% | +14.8% | +18.5% | +10.5% | +15.5% |
| `leadlag_SPY_spreadregime_ma120` | 0.72 | 0.15 [-0.68, 0.99] | SPY | -0.48 [-0.94, -0.06] | -0.48 | 1.000 | 4.7% | -38.4% | 0.78 | 0.13 | +16.4% | -31.9% | +17.6% | +15.7% | +9.7% | +11.1% |
| `leadlag_SPY_hyief_ex20` | 0.74 | 0.38 [-0.45, 1.20] | SPY | -0.26 [-0.77, +0.24] | -0.26 | 1.000 | 7.6% | -28.4% | 0.72 | 0.33 | +20.3% | -21.7% | +14.1% | +12.5% | +9.8% | +16.4% |
| `leadlag_SPY_hyief_ex60` | 0.51 | -0.09 [-0.86, 0.77] | SPY | -0.73 [-1.22, -0.28] | -0.73 | 1.000 | 1.4% | -42.0% | 0.76 | -0.12 | +10.1% | -29.8% | +3.3% | +19.2% | +5.7% | +8.2% |
| `leadlag_IWM_spreadregime_ma60` | 0.45 | -0.01 [-0.78, 0.76] | IWM | -0.26 [-0.67, +0.13] | -0.65 | 1.000 | 1.7% | -45.3% | 0.61 | -0.03 | +8.7% | -30.1% | +11.5% | +4.5% | +6.6% | +17.4% |
| `leadlag_IWM_spreadregime_ma120` | 0.64 | -0.12 [-0.96, 0.66] | IWM | -0.37 [-0.77, -0.01] | -0.76 | 1.000 | -0.6% | -48.6% | 0.64 | -0.14 | +4.8% | -36.3% | +14.5% | +4.7% | +6.5% | +13.3% |
| `leadlag_IWM_hyief_ex20` | 0.60 | 0.03 [-0.75, 0.79] | IWM | -0.22 [-0.72, +0.24] | -0.61 | 1.000 | 2.5% | -36.1% | 0.59 | -0.01 | +14.9% | -28.2% | +8.8% | +3.5% | +10.0% | +13.2% |
| `leadlag_IWM_hyief_ex60` | 0.43 | -0.41 [-1.20, 0.34] | IWM | -0.65 [-1.09, -0.24] | -1.04 | 1.000 | -5.3% | -57.4% | 0.63 | -0.43 | -0.6% | -33.8% | -3.2% | +2.2% | +0.2% | +10.7% |

| Benchmark | IS Sharpe | OOS Sharpe | OOS CAGR | OOS MaxDD | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HYG | 0.43 | 0.01 | 3.32% | -15.8% | +3.8% | -11.0% | +11.5% | +8.0% | +8.6% | +0.6% |
| SHY | 0.73 | -0.96 | 1.63% | -5.7% | -0.7% | -3.9% | +4.2% | +3.9% | +5.0% | +1.6% |
| IEF | 0.62 | -0.68 | -1.82% | -22.2% | -3.3% | -15.2% | +3.6% | -0.6% | +8.0% | -1.8% |
| TLT | 0.46 | -0.68 | -7.74% | -44.0% | -4.6% | -31.2% | +2.8% | -8.1% | +4.2% | -4.2% |
| AGG | 0.65 | -0.64 | -0.41% | -18.0% | -1.8% | -13.0% | +5.7% | +1.3% | +7.2% | -0.5% |
| SPY | 0.50 | 0.64 | 13.65% | -24.5% | +28.7% | -18.2% | +26.2% | +24.9% | +17.7% | +9.8% |
| IWM | 0.42 | 0.25 | 6.67% | -31.9% | +14.5% | -20.5% | +16.8% | +11.4% | +12.7% | +10.1% |
| EW8 | 0.87 | -0.58 | -0.46% | -19.4% | -0.2% | -14.9% | +6.5% | +1.5% | +7.3% | -1.3% |
