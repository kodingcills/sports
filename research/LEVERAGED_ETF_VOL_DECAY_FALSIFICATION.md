# Leveraged & Inverse ETF Volatility-Decay Pairs: Falsification

**Verdict: NO-GO for small US retail. CONDITIONAL, unproven, for large accounts that receive the full short-proceeds rebate.**

Shorting both the leveraged long and the leveraged short ETF in a pair is not a free volatility-decay harvest once real short-sale accounting is applied. The pure, daily-rebalanced version of the trade — the one that isolates the "mathematical" decay — earned only about **1–3% a year gross** before 2020 and has been **negative** for most pairs since 2023. What makes the 2021–2026 window look good under full rebate is mostly the interest credited on short proceeds when T-bills pay 4–5%, not decay.

Under the realistic small-retail assumption that the broker keeps the interest on short-sale proceeds (Case B), **no pre-registered sleeve passes** the held-out test: none has both an OOS excess-Sharpe 95% CI above zero and a Benjamini-Hochberg q < 0.05. The best Case-B candidate, weekly-rebalanced `SOXL/SOXS`, has a positive OOS Sharpe (0.90) with a CI above zero, but its BH q is 0.104, it fails to beat the FDR threshold, and it is a single-pair, high-variance, path-dependent rebalance trade rather than a stable decay harvest.

Script: `research/leveraged_etf_vol_decay_falsification.py`
Reproduce: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/leveraged_etf_vol_decay_falsification.py`

Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Yahoo chart JSONs for the 16 ETFs cached in `data/spl129/` (gitignored). SPY and DGS3MO reused from `data/spl117/`.

## Data audit

| Ticker | First date | Last date | Splits | Distributions |
|---|---|---|---|---|
| TQQQ | 2010-02-11 | 2026-12-24 | 8 (forward 2:1/3:1) | 23 |
| SQQQ | 2010-02-11 | 2026-12-24 | 8 (reverse 1:4/1:5) | 27 |
| UPRO | 2009-06-25 | 2026-12-24 | 5 | 48 |
| SPXU | 2009-06-25 | 2026-12-24 | 6 | 27 |
| TNA | 2008-11-19 | 2026-12-24 | 2 | 32 |
| TZA | 2008-11-19 | 2026-12-24 | 7 (incl. 1:8 in 2021, 1:10 in 2026) | 22 |
| SOXL | 2010-03-11 | 2026-12-24 | 2 (incl. 15:1 in 2021) | 32 |
| SOXS | 2010-03-11 | 2026-12-24 | 10 (incl. 1:20 in 2026) | 26 |
| LABU | 2015-05-28 | 2026-12-24 | 2 | 17 |
| LABD | 2015-05-28 | 2026-12-24 | 3 | 25 |
| FAS | 2008-11-19 | 2026-12-24 | 5 | 41 |
| FAZ | 2008-11-19 | 2026-12-24 | 7 | 23 |
| TMF | 2009-04-16 | 2026-12-24 | 2 | 50 |
| TMV | 2009-04-16 | 2026-12-24 | 3 | 24 |
| BOIL | 2011-10-06 | 2026-12-24 | 7 | 0 |
| KOLD | 2011-10-06 | 2026-12-24 | 6 | 0 |

- **Splits are already handled in Yahoo `close`.** On every split date the adjusted and unadjusted daily returns match the ordinary move; there is no 2x/5x/10x/20x jump. `adjclose` differs from `close` only by the cumulative distribution adjustment, so `adjclose` is the correct split- and distribution-adjusted total-return series.
- **Distributions matter for the short.** A short seller must pay the dividend. Using price-only `close` would drop that cost. The implied dividend from the `adjclose/close` factor matches the recorded dividend amounts, including the large split-adjusted historical amounts on the inverse ETFs (e.g. SQQQ, SOXS), so the distribution adjustment is internally consistent.
- No missing sessions on the SPY calendar after each ETF's first date, no duplicate timestamps, no NaN closes.
- Large daily moves that remain are real: March 2020, April 2025 tariff rebound (SOXL +54.8%, SOXS −56.0% on 2025-04-09), and the 2026 semiconductor swings (SOXL −38.7% on 2026-11-05, +39.9% on 2026-11-23). A reversal flag fired on 15 dates, all of them genuine multi-day crash/rebound sequences; **no price was modified**.

## Strategy and accounting

Position per pair: short 50% of equity in the bull ETF and 50% in the bear ETF, so gross short notional is 100% of equity. In a basket, each pair gets a share of that 100%.

Daily P&L on $1 of equity, with holdings `h_i` (negative) at the previous close:

- Price P&L `= sum_i h_i * r_i`, where `r_i` is the adjclose total return (includes the dividend the short must pay).
- **Case A, full rebate (institutional / large account):** cash equity earns DGS3MO and short proceeds earn DGS3MO. Total return `= price P&L + rf*(1 + S) - S*borrow - costs`. Excess over T-bills `= price P&L + rf*S - S*borrow - costs`.
- **Case B, small US retail:** the broker pays 0% on short-sale proceeds. Total return `= price P&L + rf - S*borrow - costs`. Excess over T-bills `= price P&L - S*borrow - costs`.
- The brief's Case A formula (`-0.5*r_bull - 0.5*r_bear - borrow - costs`, with no `+rf*S`) is exactly Case B here. The short-proceeds credit is the difference between the two cases and is worth roughly the T-bill rate on the full short notional, about 3.5–5.3% a year in 2022–2026.
- Borrow fee is charged on the actual short notional. Costs are 5 bps per unit of turnover. DGS3MO is the prior close, accrued ACT/365.
- Rebalance rules are causal. Daily, weekly (last session of the week) and monthly (last session of the month) reset to target at the close. The drift rule resets at the close when any pair's two legs differ by more than 10% of equity, i.e. `|w_bull - w_bear| > 0.10`, as written in the brief. A relative version, `|w_bull - w_bear| / (|w_bull| + |w_bear|) > 0.10`, is reported as a sensitivity because the literal 10%-of-equity threshold almost never triggers inside a basket, where each leg is only about 6% of equity.
- Inverse-vol baskets weight pairs by the inverse of the trailing 60-day volatility of each pair's own short-both return, known at the decision close.
- Baskets include a pair only once both legs have prices. LABU/LABD enters in 2015.
- Sharpe is the annualized mean excess return divided by its standard deviation. The 95% CI is a 20-day circular block bootstrap, 2,000 draws. The one-sided p-value is the bootstrap share of non-positive mean excess. BH is applied across the 26 pre-registered sleeves, separately for Case A and Case B.

Pre-registered sleeves (26): each of the 8 pairs at weekly and drift rebalance (16); the equal-weight 8-pair basket at daily, weekly, monthly and drift (4); the inverse-vol 8-pair basket at weekly and drift (2); the equity-only 6-pair basket at daily, weekly, monthly and drift (4).

## Main result: the decay itself is small and has turned negative

Gross price P&L of shorting both legs, rebalanced daily back to 50/50, before any financing credit, borrow fee or trading cost. This is the cleanest measure of the volatility decay a short actually collects, in percent per year.

| Pair | 2012 | 2013 | 2014 | 2015 | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| TQQQ/SQQQ | +1.7 | +1.4 | +1.5 | +1.4 | +0.9 | +0.5 | -0.1 | -0.4 | +6.4 | +1.9 | +2.4 | -2.3 | -3.0 | -1.7 | -1.6 |
| UPRO/SPXU | +1.1 | +1.2 | +1.2 | +1.1 | +1.0 | +0.3 | -0.4 | -0.9 | +3.3 | +1.4 | +0.5 | -2.8 | -3.3 | -2.3 | -2.0 |
| TNA/TZA | +3.8 | +3.2 | +3.4 | +3.4 | +2.9 | +1.3 | +0.2 | -0.7 | +12.1 | +1.5 | +0.6 | -3.1 | -3.3 | -2.3 | -2.1 |
| SOXL/SOXS | +3.2 | +2.0 | +2.1 | +2.6 | +2.3 | +1.3 | +0.7 | -0.3 | +12.2 | +2.8 | +4.3 | -1.8 | -1.2 | +1.2 | +2.4 |
| LABU/LABD | – | – | – | +3.7 | +5.1 | +2.4 | +2.8 | +1.2 | +10.8 | +4.5 | +5.5 | -0.5 | -2.3 | -2.2 | -1.9 |
| FAS/FAZ | +3.1 | +2.9 | +2.8 | +3.0 | +2.5 | +1.1 | +0.3 | -0.7 | +9.2 | +1.5 | +0.5 | -3.1 | -3.8 | -3.0 | -2.1 |
| TMF/TMV | +2.2 | +2.5 | +2.6 | +3.0 | +1.8 | +1.0 | +0.1 | -0.3 | +0.7 | +2.3 | +0.4 | -2.5 | -3.2 | -2.9 | -2.1 |
| BOIL/KOLD | +5.0 | +2.6 | +9.2 | +7.2 | +2.4 | +5.7 | +0.9 | +4.2 | +4.7 | +6.4 | +21.3 | +3.5 | -0.5 | -0.1 | +1.1 |

The daily-rebalanced short of both legs made only low single digits in the 2012–2017 low-rate years, and from 2018 on it is near zero or negative for most pairs except in the 2020 crash. Since 2023, when T-bill rates were high, the daily-rebalanced short lost money on price for TQQQ/SQQQ, UPRO/SPXU, TNA/TZA, LABU/LABD, FAS/FAZ and TMF/TMV, by about 2–3% a year. The leveraged ETFs' own costs and distributions, which the short pays through the total return, and the path of the underlying, have eaten the decay. High rates did not create a larger decay for the short; they mainly raised the value of the short-proceeds rebate, which small retail does not receive.

Weekly and monthly rebalancing do better than daily in several pairs, but that extra return is not decay. Between rebalances the short book drifts toward the leg that has risen, so a less frequent reset adds a path-dependent, short-term-reversal exposure. That is why the weekly and monthly versions can post large years while the pure daily harvest is small or negative, and why they also carry much larger drawdowns.

## Case A: full short-proceeds rebate (institutional)

Primary costs: 5 bps per turn plus 200 bps/yr borrow. Sharpe is excess over DGS3MO. OOS is 2021-01-04 to 2026-12-24. CAGR is the total account return, including T-bill interest on equity. OOS T-bill CAGR is 3.52%.

| Sleeve | IS Sharpe | OOS Sharpe | OOS 95% CI | OOS CAGR | OOS vol | OOS MaxDD | Worst 1d / 5d / 20d | Corr SPY | BH q | BE borrow OOS (bp) | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pair_TQQQ_SQQQ_W` | 0.42 | 0.70 | [0.06, 1.38] | 6.72% | 4.47% | -3.5% | -2.8% / -3.4% / -2.3% | 0.07 | 0.033 | 513 | +2.4% | +13.8% | +5.6% | +4.4% | +8.5% | +5.7% |
| `pair_TQQQ_SQQQ_drift` | -0.04 | 1.11 | [0.43, 1.78] | 7.23% | 3.22% | -3.1% | -1.0% / -1.4% / -1.7% | 0.09 | 0.006 | 558 | +3.8% | +10.4% | +6.1% | +6.6% | +10.2% | +6.1% |
| `pair_UPRO_SPXU_W` | 0.13 | 0.19 | [-0.56, 0.85] | 4.02% | 2.78% | -3.6% | -2.1% / -2.4% / -2.8% | 0.07 | 0.372 | 252 | +0.1% | +4.9% | +5.1% | +5.1% | +6.1% | +2.8% |
| `pair_UPRO_SPXU_drift` | -0.26 | 0.72 | [0.02, 1.35] | 5.30% | 2.41% | -3.0% | -0.9% / -1.0% / -1.5% | 0.11 | 0.038 | 374 | -0.3% | +7.4% | +6.7% | +7.6% | +7.2% | +3.3% |
| `pair_TNA_TZA_W` | 0.14 | 0.48 | [-0.28, 1.14] | 5.51% | 4.16% | -3.5% | -2.1% / -2.3% / -3.2% | 0.12 | 0.142 | 399 | +1.4% | +9.3% | +2.7% | +5.0% | +9.9% | +4.8% |
| `pair_TNA_TZA_drift` | 0.41 | -0.11 | [-0.89, 0.61] | 3.11% | 3.20% | -4.6% | -1.4% / -1.8% / -2.3% | 0.03 | 0.629 | 166 | -2.8% | +6.5% | +6.3% | +3.7% | +4.3% | +0.9% |
| `pair_SOXL_SOXS_W` | 0.52 | 1.13 | [0.54, 1.75] | 20.96% | 14.67% | -11.3% | -7.4% / -8.2% / -9.9% | 0.04 | 0.000 | 1858 | +16.6% | +25.5% | +7.6% | +7.2% | +23.0% | +49.8% |
| `pair_SOXL_SOXS_drift` | 0.21 | 1.10 | [0.39, 1.77] | 10.10% | 5.75% | -5.3% | -2.1% / -2.5% / -4.3% | 0.09 | 0.006 | 835 | +7.0% | +7.5% | +10.1% | +4.8% | +16.8% | +14.5% |
| `pair_LABU_LABD_W` | 0.41 | 0.99 | [0.26, 1.76] | 12.36% | 8.66% | -7.4% | -4.3% / -5.6% / -6.2% | 0.12 | 0.006 | 1055 | +12.4% | +41.2% | +5.5% | +2.3% | +7.6% | +8.6% |
| `pair_LABU_LABD_drift` | 1.03 | 1.18 | [0.47, 1.88] | 9.40% | 4.79% | -2.9% | -1.4% / -2.4% / -2.1% | -0.02 | 0.000 | 766 | +6.1% | +17.9% | +11.1% | +7.7% | +7.1% | +6.5% |
| `pair_FAS_FAZ_W` | 0.14 | -0.29 | [-0.97, 0.33] | 2.43% | 3.50% | -4.2% | -2.0% / -2.1% / -3.2% | 0.08 | 0.815 | 100 | +1.0% | +0.7% | +1.8% | +5.7% | +2.6% | +2.7% |
| `pair_FAS_FAZ_drift` | 0.52 | 0.12 | [-0.54, 0.81] | 3.84% | 2.87% | -2.6% | -1.0% / -1.5% / -2.0% | 0.08 | 0.405 | 235 | +2.7% | +4.0% | +3.3% | +5.8% | +4.0% | +3.2% |
| `pair_TMF_TMV_W` | 0.03 | 0.45 | [-0.11, 0.98] | 4.64% | 2.50% | -2.2% | -1.1% / -1.7% / -1.7% | 0.08 | 0.081 | 311 | +2.6% | +4.9% | +8.5% | +4.2% | +3.9% | +3.6% |
| `pair_TMF_TMV_drift` | 0.15 | 0.31 | [-0.24, 0.87] | 4.31% | 2.52% | -2.2% | -0.8% / -0.9% / -1.6% | 0.04 | 0.172 | 279 | +2.7% | +2.9% | +8.5% | +5.7% | +3.5% | +2.5% |
| `pair_BOIL_KOLD_W` | 0.34 | 0.53 | [-0.12, 1.25] | 9.93% | 12.95% | -19.6% | -7.7% / -9.7% / -13.8% | -0.00 | 0.085 | 882 | +14.5% | +23.1% | +3.9% | +15.4% | +2.6% | +1.4% |
| `pair_BOIL_KOLD_drift` | 0.59 | 1.23 | [0.45, 2.05] | 11.10% | 5.90% | -6.9% | -2.6% / -2.6% / -3.9% | 0.03 | 0.002 | 926 | +0.4% | +9.6% | +20.5% | +17.9% | +9.1% | +9.7% |
| `basket8_EW_D` | 0.73 | 1.50 | [0.86, 2.12] | 4.62% | 0.74% | -0.3% | -0.2% / -0.2% / -0.2% | 0.18 | 0.000 | 306 | +0.5% | +6.1% | +6.8% | +5.6% | +4.4% | +4.3% |
| `basket8_EW_W` | 0.39 | 1.19 | [0.56, 1.85] | 8.41% | 3.95% | -2.4% | -2.4% / -2.3% / -1.9% | 0.10 | 0.000 | 668 | +6.3% | +15.2% | +5.2% | +6.2% | +8.1% | +9.4% |
| `basket8_EW_M` | 0.49 | 0.71 | [0.08, 1.27] | 10.17% | 9.43% | -10.7% | -3.0% / -5.0% / -7.9% | 0.32 | 0.028 | 866 | +10.9% | +8.8% | -0.5% | +14.7% | +20.7% | +7.2% |
| `basket8_EW_drift` | 0.01 | 0.59 | [-0.14, 1.35] | 9.02% | 9.46% | -12.7% | -3.4% / -5.7% / -7.9% | -0.03 | 0.081 | 818 | +1.2% | +28.3% | -6.1% | +16.5% | -1.0% | +18.9% |
| `basket8_IV_W` | 0.35 | 1.10 | [0.43, 1.77] | 7.10% | 3.14% | -2.1% | -2.1% / -1.7% / -1.6% | 0.11 | 0.003 | 543 | +5.5% | +12.4% | +5.3% | +5.8% | +7.0% | +6.5% |
| `basket8_IV_drift` | -0.47 | 0.09 | [-0.57, 0.76] | 3.92% | 11.07% | -19.3% | -5.3% / -8.0% / -8.1% | 0.07 | 0.448 | 305 | +1.7% | +16.8% | -0.9% | +5.1% | -11.8% | +15.1% |
| `basket6eq_EW_D` | 0.48 | 0.60 | [0.26, 0.97] | 3.96% | 0.75% | -0.2% | -0.2% / -0.1% / -0.1% | 0.22 | 0.000 | 243 | -0.1% | +3.9% | +6.1% | +5.3% | +4.4% | +4.1% |
| `basket6eq_EW_W` | 0.33 | 1.04 | [0.38, 1.71] | 8.64% | 4.76% | -3.2% | -3.2% / -3.1% / -2.7% | 0.10 | 0.002 | 692 | +5.5% | +15.4% | +4.7% | +5.0% | +9.6% | +11.7% |
| `basket6eq_EW_M` | 0.42 | 0.76 | [0.18, 1.30] | 12.27% | 11.56% | -14.5% | -3.4% / -6.0% / -10.5% | 0.32 | 0.015 | 1077 | +13.0% | +17.9% | -0.6% | +14.9% | +20.9% | +8.3% |
| `basket6eq_EW_drift` | -0.01 | 0.16 | [-0.54, 0.85] | 4.72% | 10.45% | -13.7% | -6.1% / -7.3% / -7.0% | 0.10 | 0.404 | 380 | +0.7% | +15.5% | -10.2% | +14.9% | -4.7% | +15.1% |

15 of 26 sleeves clear the Case A OOS screen (CI > 0 and BH q < 0.05). That screen is not the economic test, because Case A credits the T-bill rate on the short proceeds. The daily-rebalanced baskets show this most clearly: the 8-pair daily basket has OOS Sharpe 1.50, but its OOS CAGR is only 4.62% against a 3.52% T-bill, and its annualized volatility is 0.74%. The high Sharpe comes from a very small, very smooth excess, not from a large decay harvest.

In-sample (through 2020) the same sleeves are much weaker. The 8-pair weekly basket has IS Sharpe 0.39 versus OOS 1.19. Several single pairs are negative in-sample under the drift rule (TQQQ/SQQQ drift IS −0.04, UPRO/SPXU drift IS −0.26). The OOS improvement is concentrated in the high-rate years, which is what the short-proceeds credit predicts.

## Case B: small US retail, 0% on short-sale proceeds

Primary costs: 5 bps per turn plus 200 bps/yr borrow, and no interest on the short proceeds.

| Sleeve | IS Sharpe | OOS Sharpe | OOS 95% CI | OOS CAGR | OOS vol | OOS MaxDD | Worst 1d / 5d / 20d | Corr SPY | BH q | BE borrow OOS (bp) | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `pair_TQQQ_SQQQ_W` | 0.32 | -0.07 | [-0.87, 0.64] | 3.09% | 4.47% | -3.7% | -2.9% / -3.5% / -2.6% | 0.07 | 1.000 | 168 | +2.3% | +11.4% | +0.2% | -0.9% | +4.0% | +1.7% |
| `pair_TQQQ_SQQQ_drift` | -0.29 | 0.04 | [-0.77, 0.75] | 3.60% | 3.22% | -3.1% | -1.0% / -1.4% / -1.8% | 0.09 | 1.000 | 213 | +3.7% | +8.1% | +0.7% | +1.3% | +5.7% | +2.1% |
| `pair_UPRO_SPXU_W` | 0.03 | -1.06 | [-2.08, -0.28] | 0.47% | 2.78% | -4.4% | -2.1% / -2.5% / -2.9% | 0.07 | 1.000 | -93 | +0.0% | +2.8% | -0.3% | -0.2% | +1.7% | -1.1% |
| `pair_UPRO_SPXU_drift` | -0.52 | -0.71 | [-1.50, -0.02] | 1.74% | 2.40% | -3.1% | -0.9% / -1.1% / -1.8% | 0.11 | 1.000 | 29 | -0.3% | +5.2% | +1.2% | +2.2% | +2.8% | -0.6% |
| `pair_TNA_TZA_W` | 0.07 | -0.35 | [-1.18, 0.35] | 1.92% | 4.17% | -4.4% | -2.2% / -2.3% / -3.5% | 0.12 | 1.000 | 54 | +1.3% | +7.0% | -2.6% | -0.3% | +5.4% | +0.8% |
| `pair_TNA_TZA_drift` | 0.24 | -1.18 | [-1.97, -0.37] | -0.37% | 3.19% | -8.4% | -1.4% / -1.8% / -2.3% | 0.03 | 1.000 | -179 | -2.9% | +4.3% | +0.9% | -1.5% | +0.1% | -2.9% |
| `pair_SOXL_SOXS_W` | 0.46 | 0.90 | [0.28, 1.48] | 16.85% | 14.68% | -11.7% | -7.4% / -8.3% / -10.2% | 0.04 | 0.104 | 1513 | +16.5% | +22.9% | +2.1% | +1.8% | +17.9% | +44.1% |
| `pair_SOXL_SOXS_drift` | 0.09 | 0.50 | [-0.29, 1.20] | 6.38% | 5.75% | -5.6% | -2.1% / -2.5% / -4.6% | 0.09 | 0.462 | 489 | +6.9% | +5.3% | +4.5% | -0.4% | +12.0% | +10.2% |
| `pair_LABU_LABD_W` | 0.33 | 0.59 | [-0.22, 1.36] | 8.54% | 8.67% | -9.8% | -4.3% / -5.7% / -6.6% | 0.12 | 0.462 | 710 | +12.4% | +38.3% | +0.1% | -2.9% | +3.2% | +4.5% |
| `pair_LABU_LABD_drift` | 0.87 | 0.46 | [-0.26, 1.22] | 5.71% | 4.79% | -4.2% | -1.5% / -2.4% / -2.4% | -0.02 | 0.462 | 421 | +6.1% | +15.5% | +5.5% | +2.3% | +2.7% | +2.5% |
| `pair_FAS_FAZ_W` | 0.07 | -1.28 | [-2.03, -0.60] | -1.06% | 3.50% | -8.7% | -2.0% / -2.2% / -3.3% | 0.08 | 1.000 | -244 | +1.0% | -1.4% | -3.5% | +0.4% | -1.6% | -1.2% |
| `pair_FAS_FAZ_drift` | 0.34 | -1.08 | [-1.81, -0.33] | 0.32% | 2.87% | -5.0% | -1.0% / -1.5% / -2.1% | 0.07 | 1.000 | -110 | +2.7% | +1.9% | -2.0% | +0.5% | -0.3% | -0.7% |
| `pair_TMF_TMV_W` | -0.23 | -0.94 | [-1.58, -0.32] | 1.08% | 2.50% | -3.6% | -1.1% / -1.8% / -1.8% | 0.08 | 1.000 | -34 | +2.6% | +2.8% | +2.9% | -1.0% | -0.4% | -0.3% |
| `pair_TMF_TMV_drift` | -0.11 | -1.05 | [-1.73, -0.46] | 0.78% | 2.53% | -3.5% | -0.8% / -1.0% / -2.0% | 0.04 | 1.000 | -66 | +2.7% | +0.8% | +3.0% | +0.4% | -0.8% | -1.4% |
| `pair_BOIL_KOLD_W` | 0.28 | 0.26 | [-0.39, 0.99] | 6.19% | 12.96% | -20.1% | -7.7% / -9.7% / -14.0% | -0.00 | 0.576 | 537 | +14.5% | +20.5% | -1.5% | +9.6% | -1.6% | -2.5% |
| `pair_BOIL_KOLD_drift` | 0.46 | 0.65 | [-0.13, 1.39] | 7.35% | 5.90% | -7.0% | -2.6% / -2.6% / -4.0% | 0.03 | 0.462 | 582 | +0.4% | +7.4% | +14.4% | +12.0% | +4.7% | +5.5% |
| `basket8_EW_D` | 0.24 | -3.31 | [-4.56, -2.13] | 1.06% | 0.73% | -0.5% | -0.2% / -0.2% / -0.2% | 0.18 | 1.000 | -39 | +0.4% | +3.9% | +1.3% | +0.2% | +0.1% | +0.4% |
| `basket8_EW_W` | 0.28 | 0.31 | [-0.44, 1.00] | 4.72% | 3.95% | -2.8% | -2.4% / -2.3% / -2.2% | 0.10 | 0.576 | 323 | +6.3% | +12.9% | -0.2% | +0.9% | +3.6% | +5.3% |
| `basket8_EW_M` | 0.43 | 0.34 | [-0.36, 0.95] | 6.43% | 9.43% | -11.8% | -3.0% / -5.0% / -8.2% | 0.32 | 0.563 | 521 | +10.9% | +6.6% | -5.6% | +8.9% | +15.8% | +3.1% |
| `basket8_EW_drift` | -0.05 | 0.27 | [-0.50, 1.02] | 5.69% | 9.47% | -15.5% | -3.4% / -5.7% / -8.3% | -0.03 | 0.576 | 477 | +1.2% | +26.4% | -10.6% | +11.2% | -4.8% | +14.9% |
| `basket8_IV_W` | 0.24 | -0.01 | [-0.86, 0.71] | 3.45% | 3.15% | -2.3% | -2.1% / -1.7% / -1.6% | 0.11 | 1.000 | 198 | +5.4% | +10.1% | -0.1% | +0.4% | +2.6% | +2.5% |
| `basket8_IV_drift` | -0.53 | -0.21 | [-0.86, 0.46] | 0.55% | 11.07% | -25.1% | -5.3% / -8.1% / -8.5% | 0.07 | 1.000 | -41 | +1.7% | +14.7% | -5.8% | +0.1% | -15.4% | +11.0% |
| `basket6eq_EW_D` | 0.09 | -4.17 | [-5.09, -3.35] | 0.42% | 0.74% | -0.8% | -0.2% / -0.2% / -0.2% | 0.22 | 1.000 | -102 | -0.1% | +1.7% | +0.6% | +0.0% | +0.1% | +0.2% |
| `basket6eq_EW_W` | 0.25 | 0.31 | [-0.43, 1.03] | 4.94% | 4.77% | -3.3% | -3.3% / -3.2% / -2.9% | 0.10 | 0.576 | 347 | +5.5% | +13.0% | -0.6% | -0.3% | +5.1% | +7.4% |
| `basket6eq_EW_M` | 0.37 | 0.46 | [-0.18, 1.00] | 8.46% | 11.56% | -15.6% | -3.4% / -6.1% / -10.8% | 0.32 | 0.462 | 732 | +13.0% | +15.6% | -5.7% | +9.1% | +16.0% | +4.2% |
| `basket6eq_EW_drift` | -0.08 | -0.15 | [-0.85, 0.54] | 1.37% | 10.45% | -19.3% | -6.1% / -7.3% / -7.3% | 0.10 | 1.000 | 35 | +0.7% | +13.3% | -14.6% | +9.6% | -8.5% | +11.0% |

**No sleeve survives Case B.** The only Case B sleeve with a positive OOS Sharpe and a 95% CI that excludes zero is `pair_SOXL_SOXS_W` (Sharpe 0.90, CI [0.28, 1.48]), but its BH q is 0.104, so it does not pass the pre-registered multiple-testing bar. Every basket is at or below zero once the proceeds rebate is removed, or its CI crosses zero. The daily-rebalanced baskets are strongly negative: 8-pair daily −3.31 and 6-pair daily −4.17.

## Borrow-fee sweep, OOS excess Sharpe

| Sleeve | Case A OOS Sharpe at 100 / 200 / 400 / 600 / 1000 bp borrow | Case B OOS Sharpe at 100 / 200 / 400 / 600 / 1000 bp |
|---|---|---|
| `pair_TQQQ_SQQQ_W` | 0.93 / 0.70 / 0.25 / -0.20 / -1.09 | 0.15 / -0.07 / -0.52 / -0.97 / -1.86 |
| `pair_TQQQ_SQQQ_drift` | 1.42 / 1.11 / 0.49 / -0.13 / -1.37 | 0.35 / 0.04 / -0.58 / -1.20 / -2.42 |
| `pair_UPRO_SPXU_W` | 0.55 / 0.19 / -0.54 / -1.26 / -2.70 | -0.70 / -1.06 / -1.78 / -2.50 / -3.92 |
| `pair_UPRO_SPXU_drift` | 1.14 / 0.72 / -0.11 / -0.94 / -2.60 | -0.29 / -0.71 / -1.54 / -2.37 / -4.01 |
| `pair_TNA_TZA_W` | 0.72 / 0.48 / -0.00 / -0.49 / -1.45 | -0.11 / -0.35 / -0.83 / -1.31 / -2.27 |
| `pair_TNA_TZA_drift` | 0.20 / -0.11 / -0.73 / -1.36 / -2.60 | -0.87 / -1.18 / -1.81 / -2.43 / -3.66 |
| `pair_SOXL_SOXS_W` | 1.20 / 1.13 / 1.00 / 0.86 / 0.59 | 0.97 / 0.90 / 0.76 / 0.62 / 0.35 |
| `pair_SOXL_SOXS_drift` | 1.27 / 1.10 / 0.75 / 0.41 / -0.29 | 0.68 / 0.50 / 0.16 / -0.19 / -0.88 |
| `pair_LABU_LABD_W` | 1.11 / 0.99 / 0.76 / 0.53 / 0.06 | 0.71 / 0.59 / 0.36 / 0.13 / -0.34 |
| `pair_LABU_LABD_drift` | 1.39 / 1.18 / 0.76 / 0.35 / -0.49 | 0.67 / 0.46 / 0.04 / -0.37 / -1.20 |
| `pair_FAS_FAZ_W` | 0.00 / -0.29 / -0.86 / -1.43 / -2.57 | -0.99 / -1.28 / -1.85 / -2.42 / -3.54 |
| `pair_FAS_FAZ_drift` | 0.47 / 0.12 / -0.57 / -1.27 / -2.65 | -0.73 / -1.08 / -1.77 / -2.46 / -3.82 |
| `pair_TMF_TMV_W` | 0.85 / 0.45 / -0.36 / -1.16 / -2.75 | -0.54 / -0.94 / -1.74 / -2.53 / -4.08 |
| `pair_TMF_TMV_drift` | 0.71 / 0.31 / -0.48 / -1.27 / -2.83 | -0.65 / -1.05 / -1.83 / -2.61 / -4.14 |
| `pair_BOIL_KOLD_W` | 0.61 / 0.53 / 0.37 / 0.22 / -0.09 | 0.34 / 0.26 / 0.11 / -0.05 / -0.36 |
| `pair_BOIL_KOLD_drift` | 1.40 / 1.23 / 0.89 / 0.55 / -0.12 | 0.82 / 0.65 / 0.31 / -0.03 / -0.71 |
| `basket8_EW_D` | 2.90 / 1.50 / -1.33 / -4.12 / -9.22 | -1.94 / -3.31 / -5.97 / -8.45 / -12.70 |
| `basket8_EW_W` | 1.44 / 1.19 / 0.68 / 0.17 / -0.84 | 0.57 / 0.31 / -0.19 / -0.70 / -1.71 |
| `basket8_EW_M` | 0.81 / 0.71 / 0.49 / 0.28 / -0.14 | 0.45 / 0.34 / 0.13 / -0.08 / -0.51 |
| `basket8_EW_drift` | 0.69 / 0.59 / 0.40 / 0.21 / -0.17 | 0.36 / 0.27 / 0.07 / -0.12 / -0.50 |
| `basket8_IV_W` | 1.42 / 1.10 / 0.46 / -0.18 / -1.45 | 0.31 / -0.01 / -0.64 / -1.27 / -2.53 |
| `basket8_IV_drift` | 0.18 / 0.09 / -0.08 / -0.25 / -0.60 | -0.12 / -0.21 / -0.38 / -0.55 / -0.90 |
| `basket6eq_EW_D` | 1.99 / 0.60 / -2.21 / -4.98 / -10.06 | -2.80 / -4.17 / -6.83 / -9.31 / -13.55 |
| `basket6eq_EW_W` | 1.25 / 1.04 / 0.62 / 0.19 / -0.65 | 0.52 / 0.31 / -0.11 / -0.53 / -1.37 |
| `basket6eq_EW_M` | 0.84 / 0.76 / 0.59 / 0.41 / 0.07 | 0.55 / 0.46 / 0.29 / 0.11 / -0.23 |
| `basket6eq_EW_drift` | 0.25 / 0.16 / -0.02 / -0.20 / -0.56 | -0.06 / -0.15 / -0.33 / -0.51 / -0.87 |

## Break-even borrow and margin

Break-even borrow is the annual fee, in bps of short notional, that drives the average excess return to zero.

- Case A break-evens are higher because the rebate is included. They are still modest for the broad baskets: the 8-pair daily basket breaks even near 306 bps OOS, and the weekly 8-pair basket near 668 bps.
- Case B break-evens are much lower. The 8-pair daily basket is already negative at zero borrow (−39 bps). The weekly 8-pair basket breaks even around 323 bps, and the monthly basket around 521 bps, but those monthly numbers include the path-dependent rebalance effect and come with drawdowns of 10% or more.
- Lowest close-to-close margin ratio (Case A equity divided by short market value) across the sample is about 0.74, on the TNA/TZA weekly pair during the March 2020 crash. That is still above a 30% maintenance requirement, so the 100% gross short did not produce a close-to-close margin call in this sample. Intraday gaps are not visible in daily bars, and a broker that raises leveraged-ETF maintenance to 50% or 100% would be a different constraint.

## Checks requested if a sleeve survived

Several Case A sleeves passed the statistical screen, so the extra checks were run. They do not rescue a retail trade.

**Case B.** Removing the short-proceeds rebate drops the 8-pair weekly basket from OOS Sharpe 1.19 to 0.31, with the CI crossing zero. The daily 8-pair basket falls from 1.50 to −3.31.

**Dropping BOIL/KOLD and LABU/LABD**, the hardest-to-borrow names:

| Sleeve | Case A, drop both pairs, OOS Sharpe | Case B, drop both pairs, OOS Sharpe |
|---|---|---|
| 8-pair weekly | 0.91 | 0.06 |
| 8-pair monthly | 0.54 | 0.19 |
| 8-pair daily | 0.27 | −5.16 |
| 8-pair drift | −0.07 | −0.42 |

Without those two pairs the residual is small and does not beat T-bills for a retail account.

**Next-day open execution versus close-to-close.** Rebalancing at the next open, instead of the signal close, changes the weekly baskets only modestly (8-pair weekly Case A 1.19 to 1.10; Case B 0.31 to 0.23). The drift-rule single pairs are more sensitive: TQQQ/SQQQ drift falls from Case A 1.11 to −0.46 when the trade is delayed to the next open, and SOXL/SOXS drift falls from 1.10 to −0.21. Those drift results depend on trading at the same close that generates the signal, which is not a realistic retail fill.

**SOXL/SOXS weekly**, the only Case B sleeve with a CI above zero:

- Case B OOS Sharpe 0.90, but BH q = 0.104, so it is not a multiple-testing survivor.
- Case B excess was negative in 2023 and 2024, and 2026 contributed a large share of the OOS profit (+44.1% total return in 2026, while the daily-rebalanced decay was only about +2.4% gross that year).
- At the next open, Case B OOS Sharpe is 0.67, and excluding 2026 the open-execution result is 0.63 with a CI that crosses zero [−0.07, 1.28].
- The daily-rebalanced SOXL/SOXS short, the pure decay, has Case B OOS Sharpe −0.55. The weekly profit is therefore mostly the intraweek drift of the two legs, not a steady decay.
- SOXL and SOXS are among the most expensive and least stable borrows. A flat 200 bps/yr assumption is generous. At 1000 bps/yr the Case B OOS Sharpe falls to 0.35, and a spike toward 40%/yr would wipe it out.

## What remains unanswered

- Historical borrow fees for these ETFs are not on disk. The 100–1000 bp grid covers ordinary fees, but it does not model locate failures or 10–40% spikes on SOXS, LABD, KOLD or BOIL.
- Daily bars cannot measure intraday margin or the price at which a retail short could actually be opened.
- A large account that truly receives the full short-proceeds rebate could still earn a small spread, but that spread is mostly the rebate itself and is thin relative to borrow, execution and capacity. It is not a separate, verified decay edge.

## Verdict

**NO-GO for a realistic small US retail account.** Under 0% interest on short proceeds, no pre-registered sleeve clears both OOS CI > 0 and BH q < 0.05 at 200 bps/yr borrow. The pure daily decay harvest is small and has been negative for most pairs since 2023.

**CONDITIONAL and unproven for a large account that receives the full short-proceeds rebate.** Case A produces 15 statistical survivors at 200 bps, but the excess is largely the T-bill credit on short proceeds, the in-sample record is weak, and the result does not survive the retail rebate test. It is not a GO.
