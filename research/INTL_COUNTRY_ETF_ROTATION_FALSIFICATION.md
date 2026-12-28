# International Country ETF Momentum, Dual Momentum, Reversal and USD-Regime Rotation: Falsification

**Verdict: NO-GO.** 0 of 45 pre-registered sleeves clear the held-out bar (OOS lower 95% CI > 0 on the
relevant metric AND Benjamini-Hochberg q < 0.05). No sleeve even has a positive lower CI bound on its
gate metric. Smallest OOS BH q = 0.957.

Script: research/intl_country_etf_rotation_falsification.py
Reproduce: OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/intl_country_etf_rotation_falsification.py
Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Yahoo chart JSON cached in data/spl132 (3.8 MB, gitignored);
DGS3MO reused from data/spl117.

## Design

- **Data.** Real Yahoo daily open, close and adjclose (total return including distributions) for 26
  single-country iShares MSCI ETFs: developed EWJ, EWG, EWU, EWQ, EWC, EWA, EWL, EWP, EWI, EWN, EWD, EWH, EWS;
  emerging EWY, EWT, EWZ, EWW, EZA, INDA, FXI, MCHI, EWM, EIDO, THD, TUR, plus EPOL (available, so included).
  Benchmarks EFA, EEM, UUP, SPY; cash DGS3MO. Adjusted open = open * adjclose / close.
- **Audit.** 0 missing trading days after inception, 0 bad/missing opens, 0 isolated bad prints repaired.
  Overnight + intraday identity holds exactly (max error 0). Close moves > 15% are crisis days
  (Oct 2008, Mar 2020), the Brexit vote (2016-06-24), Brazil 2017-05-18, China 2022-03-16, Turkey 2021,
  and a few 2026 moves (EWT 2026-11-23 +18%, EWZ 2026-10-26 -20%); none is a one-day reversal artifact.
- **Staggered inceptions, causal.** INDA (2012-02), MCHI (2011-03), EIDO (2010-05), EPOL (2010-05),
  THD (2008-04), TUR (2008-03) enter the cross-section only once they have a full lookback of their own
  history. No backfill. UUP starts 2007-03, so USD-regime sleeves start once the moving average exists.
- **Sample.** 2007-01-03 to 2026-12-24. In-sample 2007-2020, held-out OOS 2021-01-04 to 2026-12-24.
- **Execution.** Every signal is computed at the close of day t and traded at the OPEN of day t+1, for all
  sleeves (not only reversal). This removes bid-ask bounce and stale international closes from the
  decision price. Monthly sleeves decide on the last trading day of the month.
- **Costs.** Primary 5 bps per side on traded notional + 100 bps/yr borrow on short legs. Stress 10 bps/side
  + 200 bps/yr. Idle cash and short proceeds earn DGS3MO (institutional). Small-retail case: short proceeds
  earn 0%. Sharpe = excess over DGS3MO.
- **Inference.** 20-day circular block bootstrap, 2,000 draws. L/S sleeves are gated on excess-Sharpe CI and
  a one-sided p for mean excess <= 0. Long-only / rotation sleeves are gated on the CI of
  (Sharpe - Sharpe_SPY) and a one-sided p for mean(strategy - SPY) <= 0. BH across all 45 sleeves.

### Pre-registered sleeves (45)

1. Cross-country momentum, monthly. Dollar-neutral L/S top-4 / bottom-4: 1m, 3m, 6m, 12m, 12-1m x EW / inverse-60d-vol (10).
   Long-only top-4: 3m, 6m, 12m, 12-1m x EW / IV (8).
2. Dual momentum. Country dual momentum top-4 by 3m/6m/12m, slot held only if its trailing return exceeds the
   T-bill return over the same window, otherwise that slot sits in DGS3MO (3). Antonacci GEM: SPY vs EFA and
   SPY vs EFA vs EEM, 6m and 12m, to T-bills if the winner trails T-bills (4). 25+1-country TSMOM, inverse-vol,
   L/S and long-only, multi (1+3+12m), 6m, 12m (6).
3. Short-term reversal, L/S long bottom-4 / short top-4, lookback = holding period, every 5d and every 20d,
   t+1 open execution (2).
4. USD regime: UUP vs its 60d / 120d moving average; USD falling -> EEM, EFA or 50/50 EFA+EEM; USD rising ->
   SPY or T-bills. Trades only on regime change (12).

## Benchmarks

| Benchmark | IS Sharpe | OOS CAGR | OOS vol | OOS Sharpe | OOS MaxDD |
|---|---|---|---|---|---|
| SPY | 0.50 | 13.7% | 16.9% | 0.64 | -24.5% |
| EW 26-country basket (monthly) | 0.25 | 8.1% | 16.3% | 0.35 | -27.0% |
| T-bills (DGS3MO) | | 3.5% OOS | | | |

SPY OOS yearly: 2021 +28.7%, 2022 -18.2%, 2023 +26.2%, 2024 +24.9%, 2025 +17.7%, 2026 +9.8%.
EW country basket OOS yearly: +5.5%, -8.5%, +14.1%, +2.9%, +35.3%, +3.9%.

## Results (primary costs, t+1 open)

Sharpe = excess over T-bills. "Diff" = Sharpe - Sharpe_SPY. Gate CI is the excess-Sharpe CI for L/S and the
diff CI for long-only / rotation.

| Sleeve | IS Sharpe | OOS Sharpe | OOS excess CI | OOS diff vs SPY | Diff CI | p | BH q | OOS CAGR | OOS MaxDD | corr SPY |
|---|---|---|---|---|---|---|---|---|---|---|
| XSLS_1m_EW | -0.58 | 0.20 | [-0.56, 0.93] | -0.44 | | 0.297 | 0.957 | 5.5% | -34.3% | -0.03 |
| XSLS_3m_EW | -0.28 | -0.10 | [-0.90, 0.68] | -0.74 | | 0.587 | 0.957 | -0.4% | -38.7% | 0.00 |
| XSLS_6m_EW | -0.53 | 0.39 | [-0.37, 1.16] | -0.24 | | 0.163 | 0.957 | 9.4% | -26.2% | 0.04 |
| XSLS_12m_EW | -0.47 | 0.06 | [-0.74, 0.85] | -0.58 | | 0.438 | 0.957 | 2.7% | -32.6% | 0.11 |
| XSLS_12-1m_EW | -0.47 | 0.02 | [-0.70, 0.81] | -0.61 | | 0.485 | 0.957 | 2.0% | -34.6% | 0.09 |
| XSLS_1m_IV | -0.63 | 0.18 | [-0.57, 0.94] | -0.46 | | 0.312 | 0.957 | 5.2% | -31.8% | -0.05 |
| XSLS_3m_IV | -0.24 | -0.18 | [-1.01, 0.67] | -0.81 | | 0.668 | 0.957 | -1.1% | -37.4% | -0.01 |
| XSLS_6m_IV | -0.50 | 0.42 | [-0.31, 1.22] | -0.22 | | 0.147 | 0.957 | 9.4% | -25.9% | 0.02 |
| XSLS_12m_IV | -0.44 | 0.06 | [-0.77, 0.89] | -0.58 | | 0.441 | 0.957 | 2.9% | -33.8% | 0.09 |
| XSLS_12-1m_IV | -0.43 | -0.01 | [-0.77, 0.77] | -0.65 | | 0.520 | 0.957 | 1.7% | -35.7% | 0.09 |
| XSLO_3m_EW | 0.18 | 0.19 | | -0.45 | [-1.11, 0.19] | 0.858 | 0.957 | 5.4% | -32.0% | 0.63 |
| XSLO_6m_EW | 0.14 | 0.51 | | -0.12 | [-0.74, 0.50] | 0.511 | 0.957 | 12.9% | -28.2% | 0.65 |
| XSLO_12m_EW | 0.09 | 0.41 | | -0.23 | [-0.86, 0.41] | 0.638 | 0.957 | 10.5% | -25.6% | 0.67 |
| XSLO_12-1m_EW | 0.19 | 0.32 | | -0.31 | [-0.91, 0.25] | 0.736 | 0.957 | 8.4% | -27.4% | 0.66 |
| XSLO_3m_IV | 0.19 | 0.09 | | -0.54 | [-1.23, 0.05] | 0.941 | 0.972 | 3.4% | -32.2% | 0.66 |
| XSLO_6m_IV | 0.15 | 0.45 | | -0.18 | [-0.74, 0.37] | 0.643 | 0.957 | 10.9% | -26.7% | 0.68 |
| XSLO_12m_IV | 0.10 | 0.39 | | -0.25 | [-0.85, 0.35] | 0.710 | 0.957 | 9.7% | -24.0% | 0.70 |
| XSLO_12-1m_IV | 0.21 | 0.25 | | -0.39 | [-0.96, 0.17] | 0.868 | 0.957 | 6.7% | -26.6% | 0.70 |
| DUAL_country_3m | 0.23 | 0.22 | | -0.42 | [-1.11, 0.31] | 0.811 | 0.957 | 6.0% | -29.5% | 0.61 |
| DUAL_country_6m | 0.19 | 0.48 | | -0.16 | [-0.78, 0.46] | 0.575 | 0.957 | 11.8% | -25.5% | 0.63 |
| DUAL_country_12m | 0.03 | 0.35 | | -0.29 | [-0.95, 0.36] | 0.720 | 0.957 | 9.0% | -25.6% | 0.64 |
| GEM_SPY_EFA_6m | 0.36 | 0.49 | | -0.14 | [-0.68, 0.36] | 0.848 | 0.957 | 9.5% | -17.3% | 0.69 |
| GEM_SPY_EFA_EEM_6m | 0.34 | 0.41 | | -0.23 | [-0.83, 0.36] | 0.810 | 0.957 | 9.1% | -22.9% | 0.62 |
| GEM_SPY_EFA_12m | 0.33 | 0.49 | | -0.14 | [-0.62, 0.36] | 0.842 | 0.957 | 10.0% | -20.4% | 0.79 |
| GEM_SPY_EFA_EEM_12m | 0.36 | 0.35 | | -0.29 | [-0.85, 0.28] | 0.853 | 0.957 | 8.2% | -21.8% | 0.68 |
| TSMOM_LS_multi | 0.10 | -0.02 | [-0.79, 0.72] | -0.66 | | 0.544 | 0.957 | 3.0% | -19.8% | 0.16 |
| TSMOM_LO_multi | 0.27 | 0.23 | | -0.41 | [-1.10, 0.25] | 0.972 | 0.972 | 5.0% | -12.0% | 0.60 |
| TSMOM_LS_6m | 0.17 | 0.28 | [-0.46, 1.03] | -0.36 | | 0.230 | 0.957 | 6.0% | -17.8% | 0.06 |
| TSMOM_LO_6m | 0.34 | 0.41 | | -0.22 | [-0.90, 0.46] | 0.902 | 0.967 | 7.4% | -13.7% | 0.63 |
| TSMOM_LS_12m | -0.17 | 0.05 | [-0.72, 0.87] | -0.58 | | 0.440 | 0.957 | 3.5% | -22.9% | 0.22 |
| TSMOM_LO_12m | 0.10 | 0.28 | | -0.35 | [-0.99, 0.27] | 0.952 | 0.972 | 6.1% | -15.9% | 0.66 |
| REV_LS_reb5d | 0.10 | -0.43 | [-1.14, 0.29] | -1.07 | | 0.866 | 0.957 | -6.3% | -44.9% | 0.08 |
| REV_LS_reb20d | 0.23 | 0.30 | [-0.38, 0.95] | -0.33 | | 0.184 | 0.957 | 7.7% | -22.0% | 0.08 |
| USD_ma60_EEM_offSPY | 0.37 | 0.72 | | 0.09 | [-0.29, 0.43] | 0.278 | 0.957 | 15.6% | -22.3% | 0.89 |
| USD_ma60_EEM_offTBILL | 0.30 | 0.51 | | -0.12 | [-0.91, 0.63] | 0.827 | 0.957 | 8.8% | -15.0% | 0.40 |
| USD_ma60_EFA_offSPY | 0.19 | 0.72 | | 0.08 | [-0.20, 0.37] | 0.340 | 0.957 | 14.9% | -22.7% | 0.94 |
| USD_ma60_EFA_offTBILL | 0.05 | 0.52 | | -0.12 | [-0.92, 0.65] | 0.866 | 0.957 | 8.1% | -14.1% | 0.48 |
| USD_ma60_EFA_EEM_offSPY | 0.29 | 0.73 | | 0.10 | [-0.18, 0.39] | 0.299 | 0.957 | 15.3% | -22.5% | 0.93 |
| USD_ma60_EFA_EEM_offTBILL | 0.19 | 0.55 | | -0.09 | [-0.91, 0.68] | 0.860 | 0.957 | 8.5% | -14.4% | 0.46 |
| USD_ma120_EEM_offSPY | 0.45 | 0.64 | | 0.00 | [-0.36, 0.33] | 0.480 | 0.957 | 13.8% | -24.5% | 0.90 |
| USD_ma120_EEM_offTBILL | 0.37 | 0.54 | | -0.10 | [-1.04, 0.84] | 0.792 | 0.957 | 8.7% | -15.0% | 0.38 |
| USD_ma120_EFA_offSPY | 0.31 | 0.61 | | -0.03 | [-0.26, 0.20] | 0.696 | 0.957 | 12.8% | -24.5% | 0.94 |
| USD_ma120_EFA_offTBILL | 0.17 | 0.52 | | -0.12 | [-0.92, 0.69] | 0.872 | 0.957 | 7.8% | -14.1% | 0.45 |
| USD_ma120_EFA_EEM_offSPY | 0.38 | 0.63 | | -0.00 | [-0.25, 0.26] | 0.569 | 0.957 | 13.3% | -24.5% | 0.94 |
| USD_ma120_EFA_EEM_offTBILL | 0.29 | 0.55 | | -0.08 | [-0.96, 0.82] | 0.843 | 0.957 | 8.2% | -14.4% | 0.44 |

### OOS yearly returns (2021 .. 2026)

| Sleeve | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|
| SPY | 28.7% | -18.2% | 26.2% | 24.9% | 17.7% | 9.8% |
| XSLS_6m_IV (best L/S) | 6.7% | -14.0% | 11.6% | 7.0% | 14.9% | 35.9% |
| XSLS_6m_EW | 4.6% | -15.0% | 6.1% | 9.0% | 15.1% | 44.7% |
| XSLO_6m_EW | 1.9% | -5.2% | 18.1% | 5.7% | 50.7% | 13.3% |
| DUAL_country_6m | 1.9% | -10.2% | 18.1% | 5.7% | 50.7% | 13.2% |
| GEM_SPY_EFA_12m | 28.7% | -11.3% | 3.9% | 24.9% | 13.4% | 4.9% |
| TSMOM_LS_6m | 5.6% | -6.2% | -1.2% | 8.5% | 19.5% | 11.3% |
| REV_LS_reb5d | -7.0% | -10.3% | 16.6% | -11.6% | -0.7% | -20.4% |
| REV_LS_reb20d | 1.3% | 38.1% | 8.0% | -5.9% | -0.4% | 9.8% |
| USD_ma60_EFA_EEM_offSPY (best long-only) | 30.2% | -11.9% | 20.7% | 19.2% | 20.8% | 17.3% |
| USD_ma60_EEM_offSPY | 30.4% | -12.5% | 14.8% | 20.0% | 23.8% | 22.2% |

## Why NO-GO

- **Cross-country L/S momentum lost money in-sample.** All 10 L/S momentum sleeves have IS Sharpe between
  -0.63 and -0.24 (IS CAGR -4% to -10%/yr). The best OOS one, 6m inverse-vol, is 0.42 [-0.31, 1.22],
  and 57% of its OOS log growth came from 2026 alone (+35.9%). Dropping the top-2 contributors (EWY, EWT)
  takes its OOS Sharpe to -0.03. With a 0% retail short-proceeds rebate it falls to 0.21; at stress costs
  plus 0% rebate, 0.09.
- **Long-only country momentum never beats SPY.** Best is 6m EW top-4: OOS Sharpe 0.51 vs SPY 0.64,
  diff -0.12 [-0.74, 0.50]. Its +50.7% in 2025 is the international catch-up year, not a persistent edge,
  and IS Sharpe was 0.14. Versus the EW country basket it adds only +0.16 Sharpe.
- **Dual momentum and GEM trail SPY.** Classic GEM (SPY vs EFA, 12m) OOS Sharpe 0.49, CAGR 10.0% vs SPY 13.7%,
  diff -0.14 [-0.62, 0.36]; IS diff -0.16. Country dual momentum 6m: diff -0.16. GEM did cut drawdowns
  (OOS MaxDD -17% to -22%), but that is lower exposure, not higher risk-adjusted return versus SPY.
- **TSMOM is flat to negative.** Best L/S 6m OOS 0.28 [-0.46, 1.03]; long-only versions hold a lot of T-bills
  (avg gross 0.4-0.6) and trail SPY by 0.22-0.41 Sharpe.
- **Short-term reversal fails at t+1 open.** 5d reversal OOS Sharpe -0.43, CAGR -6.3%, MaxDD -44.9%, with
  ~164x/yr turnover. 20d reversal OOS 0.30 [-0.38, 0.95], and most of that is 2022 (+38.1%).
- **USD-regime rotation is SPY in disguise.** The best long-only sleeve, USD_ma60_EFA_EEM_offSPY, has OOS
  Sharpe 0.73 vs SPY 0.64, diff +0.10 [-0.18, 0.39], correlation 0.93 to SPY, and IS diff -0.21 (it lost to
  SPY in 2007-2020). The excess-Sharpe CI of USD_ma60_EFA_offSPY is [0.04, 1.46], but that only says it beat
  T-bills, which SPY also did; the pre-registered gate for rotation sleeves is beating SPY, and that CI is
  [-0.20, 0.37]. Variants that park in T-bills when the dollar rises have OOS Sharpe 0.51-0.55 and trail SPY.
  Turnover is ~35x/yr for the 60d versions.

## Robustness diagnostics (no sleeve triggered the survivor rule; run on the best L/S and best long-only)

| Check | XSLS_6m_IV OOS Sharpe | USD_ma60_EFA_EEM_offSPY OOS Sharpe (diff vs SPY) |
|---|---|---|
| Primary, t+1 open | 0.42 | 0.73 (+0.10) |
| t+1 close | 0.39 | 0.71 (+0.07) |
| Same-day close (MOC) | 0.31 | 0.75 (+0.11) |
| Stress 10 bps + 200 bp borrow | 0.30 | 0.65 (+0.01) |
| Primary, 0% retail rebate | 0.21 | 0.73 (+0.10) |
| Stress + 0% retail rebate | 0.09 | 0.65 (+0.01) |
| Drop top-2 countries (EWY, EWT) | -0.03 | n/a (holds EFA/EEM/SPY) |
| IS 2007-2020 | -0.50 | 0.29 (diff -0.21) |

## Unanswered questions / limitations

- Current-listing universe: these are surviving, liquid iShares funds. That flatters long-only results, which
  makes the NO-GO stronger, and has an ambiguous effect on L/S.
- Currency-hedged country ETFs (e.g. DXJ, HEWG) and country momentum on local-currency returns were not tested;
  USD moves are a large part of unhedged country returns.
- GEM with aggregate bonds instead of T-bills as the defensive asset (Antonacci's original uses bonds) was not
  tested; T-bills were the specified defensive asset.
- Intraday execution quality at the open for less liquid country ETFs (TUR, EPOL, EIDO) is not modeled beyond
  the 5-10 bps cost grid.

## Tests left

Nothing here justifies more tuning of these 45 sleeves. Untried adjacent ideas, if pursued, should be
pre-registered separately: currency-hedged country momentum, country value / dividend-yield rotation, and
cross-country earnings-revision momentum. None of those is supported by evidence on disk yet.
