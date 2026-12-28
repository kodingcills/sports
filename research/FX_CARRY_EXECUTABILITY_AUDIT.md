# EM FX Carry: Real US-Retail Executability Audit

**Verdict: NO-GO.** The \`147efcf\` G10+EM carry lead (OOS 2021–2026 Sharpe 0.94 [0.24, 1.70], BH q = 0.041) does not survive contact with real US-listed instruments, realistic EM financing, or the full 2000–2026 cycle. The lead is closed.

- Script: \`research/fx_carry_executability_audit.py\` (imports the \`147efcf\` engine \`research/fx_carry_momentum_falsification.py\` unchanged, so the base sleeve is reproduced exactly)
- Reproduce: \`OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/fx_carry_executability_audit.py\` (writes \`data/spl126/results.json\`, not committed)
- Cost: $0 live capital, $0 BigQuery, $0 paid APIs. Data: \`data/spl125/\` FRED files, \`data/spl117/DGS3MO.csv.gz\`, \`data/spl117/yahoo_SPY.json.gz\`, and Yahoo daily \`adjclose\` (total return) for CEW, EMLC, ELD, FXY, FXF, FXE, UUP, FXA, FXB, FXC cached in \`data/spl126/\` (1.3 MB).

## Why NO-GO (the three kill conditions)

| kill condition | result | fails? |
|---|---|---|
| Real US-listed ETF replication (CEW / EMLC vs FXY / FXF) | Long CEW / short 50% FXY + 50% FXF, 100 bp borrow: OOS Sharpe 0.70 [0.01, 1.48], but IS (2009–2020) Sharpe **-0.06**, full-sample 0.15 [-0.25, 0.58]. At 200 bp borrow the OOS CI spans 0 (0.57 [-0.11, 1.34]). EMLC and ELD versions: OOS CI spans 0 at every borrow level. **CEW itself earned -1.06%/yr vs T-bills OOS**; the pair's OOS gain came from the short FXY/FXF leg (+3.5%/yr), i.e. the yen/franc collapse, not EM carry. | **Yes** |
| Full-sample 2000–2026 Sharpe | Primary 5 bp + 50 bp/yr: 0.42 [0.06, 0.80]. At 100 bp/yr: 0.33 [-0.02, 0.71]. The full-sample lower 95% CI crosses 0 at a **88 bp/yr** financing haircut, below the 150–300 bp/yr EM retail/NDF friction range. | **Yes** at realistic EM costs |
| Ex-NDF US-retail subset (G10 + MXN + ZAR, no BRL/KRW) | Primary: OOS 0.77 [0.08, 1.51], full-sample 0.30 [-0.05, 0.67]. OOS lower CI crosses 0 at **82 bp/yr**; full-sample lower CI crosses 0 at **23 bp/yr**. | **Yes** |

## Reproduction of 147efcf

\`carry_G10EM_M_EW\` at 5 bp/turn + 50 bp/yr: IS Sharpe 0.31, OOS Sharpe 0.94 [0.24, 1.70], OOS CAGR 8.65%, OOS years +4.1%, +14.8%, +11.8%, +0.6%, +11.7%, +8.8%. Matches \`147efcf\`.

## 1. Real US-listed ETF total-return replication

Yahoo \`adjclose\` includes distributions. **DBV** (Invesco DB G10 Currency Harvest): Yahoo returns "No data found, symbol may be delisted". The fund was liquidated on 2023-03-10 (SEC post-effective amendment), so the only US-listed G10 carry ETF is gone and cannot be tested.

**Accounting.** Returns are excess over cash, the same convention as \`147efcf\`. A fully collateralised book that is long 1x and short 1x earns T-bill interest on equity plus short proceeds and forgoes it on the long leg, so the net DGS3MO credit is zero. A long-only ETF is charged DGS3MO (excess = ETF total return − T-bill). Portfolios rebalance monthly; 5 bp per unit of turnover; borrow fee on short notional. Bootstrap: 20-day circular blocks, 2,000 draws.

Primary table, **100 bp/yr borrow on the short leg, 5 bp/turn**:

| portfolio | IS window | IS Sharpe [95% CI] | OOS Sharpe [95% CI] | OOS CAGR (excess) | OOS maxDD | full Sharpe [95% CI] | corr SPY OOS |
|---|---|---|---|---|---|---|---|
| Long CEW / short 50% FXY + 50% FXF | 2009-06 → 2020 | -0.06 [-0.52, 0.43] | 0.70 [0.01, 1.48] | 5.23% | -9.3% | 0.15 [-0.25, 0.58] | 0.36 |
| Long EMLC / short 50% FXY + 50% FXF | 2010-07 → 2020 | 0.09 [-0.44, 0.67] | 0.43 [-0.24, 1.22] | 3.24% | -13.1% | 0.18 [-0.27, 0.62] | 0.47 |
| Long ELD / short 50% FXY + 50% FXF | 2010-08 → 2020 | 0.10 [-0.43, 0.69] | 0.41 [-0.18, 1.07] | 3.86% | -12.9% | 0.20 [-0.22, 0.66] | 0.36 |
| Long CEW / short (FXY, FXF, FXE)/3 | 2009-06 → 2020 | -0.00 [-0.50, 0.49] | 0.69 [0.02, 1.44] | 4.47% | -8.6% | 0.19 [-0.22, 0.59] | 0.34 |
| Long CEW / short UUP | 2009-06 → 2020 | -0.10 [-0.64, 0.47] | -0.36 [-1.13, 0.46] | -5.17% | -35.0% | -0.18 [-0.65, 0.28] | 0.39 |
| CEW long-only (excess over T-bill) | 2009-06 → 2020 | -0.00 [-0.59, 0.54] | -0.11 [-0.86, 0.70] | -0.99% | -16.1% | -0.04 [-0.49, 0.43] | 0.44 |
| EMLC long-only (excess over T-bill) | 2010-07 → 2020 | 0.10 [-0.53, 0.79] | -0.30 [-1.05, 0.55] | -3.06% | -27.3% | -0.03 [-0.58, 0.47] | 0.46 |
| Dynamic ETF carry, top-2 / bottom-2, with CEW | 2007-03 → 2020 | 0.02 [-0.44, 0.52] | 0.62 [-0.08, 1.37] | 4.88% | -10.0% | 0.16 [-0.20, 0.56] | 0.16 |
| Dynamic ETF carry, top-1 / bottom-1, with CEW | 2007-03 → 2020 | -0.09 [-0.51, 0.38] | 0.44 [-0.27, 1.17] | 3.69% | -14.0% | 0.01 [-0.32, 0.41] | 0.29 |
| Dynamic ETF carry, top-2 / bottom-2, no CEW | 2007-03 → 2020 | -0.20 [-0.66, 0.29] | 0.39 [-0.36, 1.20] | 3.12% | -15.3% | -0.05 [-0.41, 0.35] | 0.04 |

Borrow sensitivity, OOS Sharpe [95% CI]:

| portfolio | 50 bp/yr | 100 bp/yr | 200 bp/yr | 100 bp, short proceeds earn no rebate |
|---|---|---|---|---|
| CEW / short FXY+FXF | 0.77 [0.08, 1.55] | 0.70 [0.01, 1.48] | 0.57 [-0.11, 1.34] | 0.25 |
| EMLC / short FXY+FXF | 0.49 [-0.18, 1.29] | 0.43 [-0.24, 1.22] | 0.31 [-0.35, 1.08] | 0.01 |
| ELD / short FXY+FXF | 0.46 [-0.13, 1.12] | 0.41 [-0.18, 1.07] | 0.32 [-0.27, 0.97] | 0.08 |
| CEW / short FXY+FXF+FXE | 0.76 [0.09, 1.52] | 0.69 [0.02, 1.44] | 0.54 [-0.12, 1.28] | 0.17 |

The "no rebate" column is the pessimistic retail case where short-sale proceeds earn nothing: the excess return is then lower by roughly the T-bill yield (about 3.5%/yr OOS).

OOS yearly excess returns, 100 bp borrow:

| portfolio | 2021 | 2022 | 2023 | 2024 | 2025 | 2026 (to 12-24) |
|---|---|---|---|---|---|---|
| CEW / short FXY+FXF | -0.3% | +4.6% | +6.9% | +7.3% | +5.6% | +7.4% |
| EMLC / short FXY+FXF | -3.4% | -4.4% | +9.2% | +5.4% | +9.6% | +3.8% |
| ELD / short FXY+FXF | -3.5% | -3.0% | +11.9% | +3.6% | +12.3% | +2.9% |
| CEW long-only (excess) | -6.6% | -3.7% | +3.5% | -6.0% | +9.7% | -1.8% |

IS yearly, CEW / short FXY+FXF at 100 bp: 2009 +2.3%, 2010 -7.0%, 2011 -11.0%, 2012 +11.1%, 2013 +2.5%, 2014 +3.4%, 2015 -10.1%, 2016 +2.7%, 2017 +6.4%, 2018 -6.5%, 2019 +3.1%, 2020 -7.1%.

Total-return view (excess + DGS3MO on equity), CEW / short FXY+FXF at 100 bp: IS -0.6%/yr, OOS +8.9%/yr, full +2.6%/yr. That total return is mostly T-bill yield in the OOS period.

10% inverse-vol targeting does not rescue the ETFs: CEW / short FXY+FXF (100 bp) IS Sharpe -0.10, OOS 0.61 [-0.11, 1.39]; EMLC version IS 0.06, OOS 0.40 [-0.30, 1.16].

Dynamic ETF carry ranks the available currency ETFs each month-end by the 45-day-lagged short rate of the currency each one holds (CEW is scored with the average lagged MXN/BRL/ZAR rate; the returns are still real ETF returns). OOS it mostly longs CEW (70 of ~71 months for k = 1) and shorts FXF/FXY, so it is close to the static pair, and no dynamic variant has an OOS CI above 0.

### Where the ETF pair's OOS profit came from

| leg, 2021-01-04 → 2026-12-18 | CAGR |
|---|---|
| CEW total return | +2.42% |
| DGS3MO | +3.52% |
| **CEW excess over T-bill** | **-1.06%** |
| EMLC excess / ELD excess | -3.16% / -2.54% |
| FXY total return (≈ JPY spot -7.26%, JPY total excess -10.00%) | -7.76% |
| FXF total return (≈ CHF spot +0.37%, CHF total excess -2.62%) | -0.30% |
| Short 50% FXY + 50% FXF | **+3.53%** |
| Gross long CEW + short FXY/FXF | +6.30% (Sharpe 0.83) |
| Synthetic long EW MXN/BRL/ZAR + short 50/50 JPY/CHF (onshore rates) | +10.78% (Sharpe 1.03) |

IS 2009–2020: CEW excess -0.31%/yr, short FXY/FXF -0.76%/yr, gross pair -0.41%/yr (Sharpe 0.01); synthetic MXN/BRL/ZAR vs JPY/CHF +0.51%/yr (Sharpe 0.10).

So in the real instruments the long EM leg lost to cash, and the whole OOS profit is the short low-yielder leg. That is a USD/JPY/CHF trend bet over one dollar-bull regime, not an EM carry premium a retail trader could have harvested through CEW.

### CEW vs the synthetic onshore-rate EM basket (MXN + BRL + ZAR)

| period | CEW total CAGR | CEW excess CAGR | synthetic EM excess CAGR | gap (synthetic − CEW excess), CAGR | gap, arithmetic annual | corr (daily) | CEW vol | synthetic vol |
|---|---|---|---|---|---|---|---|---|
| IS 2009-06 → 2020 | +0.02% | -0.50% | +0.84% | 1.3 pp | 1.8 pp | 0.74 | 7.8% | 12.1% |
| **OOS 2021 → 2026-12-18** | +2.31% | **-1.15%** | **+4.14%** | **5.3 pp** | **5.5 pp** | 0.67 | 6.8% | 10.2% |
| Full 2009 → 2026 | +0.80% | -0.72% | +1.95% | 2.7 pp | 3.0 pp | | 7.5% | 11.5% |

Against the 4-EM basket including KRW, the synthetic OOS excess CAGR is +2.15% vs CEW -1.15%.

The raw gap is **not** pure NDF + fee leakage. CEW is a diversified EM basket with less than full exposure to MXN/BRL/ZAR. Monthly regression of ETF returns on EM spot returns (monthly sampling avoids the FRED-noon vs ETF-close timing mismatch):

| period | ETF | beta MXN | beta BRL | beta ZAR | beta KRW | beta sum | R² | vol ratio vs EW MXN/BRL/ZAR |
|---|---|---|---|---|---|---|---|---|
| OOS | CEW | 0.12 | 0.15 | 0.21 | 0.23 | 0.70 | 0.79 | 0.76 |
| OOS | EMLC | 0.24 | 0.11 | 0.20 | 0.37 | 0.92 | 0.66 | 1.04 |
| OOS | ELD | 0.26 | 0.14 | 0.23 | 0.38 | 1.02 | 0.67 | 1.13 |
| IS | CEW | 0.22 | 0.13 | 0.17 | 0.28 | 0.80 | 0.90 | 0.69 |

Daily regression OOS gives beta 0.45 of CEW on the synthetic basket and alpha +0.46%/yr, but daily betas are attenuated by the timing mismatch, so the monthly numbers are the reliable ones. Even allowing for CEW's lower EM exposure and its 0.55% expense ratio, the conclusion stands on the direct measurement: the instrument a US retail trader can actually buy to hold EM currency carry returned less than T-bills over 2021–2026 (-1.06%/yr) and over 2009–2026 (-0.72%/yr). EMLC and ELD, which have near-full EM FX exposure (beta sum 0.92–1.02) plus local bond duration and credit risk, did worse (-3.16% and -2.54%/yr excess OOS).

Same-day OOS comparison with the synthetic sleeve (100 bp borrow): synthetic Sharpe 0.92 / CAGR 8.46%; CEW pair 0.68 / 5.01%, correlation 0.55; EMLC pair 0.43 / 3.19%; ELD pair 0.41 / 3.88%.

## 2. Brazil T-bill sensitivity, cost stress, retail-tradable subset

**Brazil T-bill.** Replacing Brazil's overnight rate (\`IRSTCI01BRM156N\`) with \`INTGSTBRM193N\` (same 45-day lag) changes almost nothing: the T-bill averages +0.15 pp above the overnight rate in 2000–2020 and +0.32 pp in 2021–2026. Primary cost: OOS Sharpe 0.95 [0.26, 1.71], IS 0.32, full 0.43 [0.07, 0.81]. The Brazil rate proxy is not the problem.

**Cost-stress grid** (cells: OOS Sharpe / full-sample Sharpe):

| variant | spot cost | 0 bp/yr | 50 | 100 | 150 | 200 | 300 | 400 |
|---|---|---|---|---|---|---|---|---|
| base (overnight BRL) | 5 bp | 1.05 / 0.51 | 0.94 / 0.42 | 0.83 / 0.33 | 0.72 / 0.25 | 0.61 / 0.16 | 0.40 / -0.01 | 0.18 / -0.18 |
| base | 15 bp | 1.03 / 0.49 | 0.92 / 0.41 | 0.81 / 0.32 | 0.71 / 0.23 | 0.60 / 0.15 | 0.38 / -0.02 | 0.17 / -0.20 |
| base | 25 bp | 1.01 / 0.48 | 0.91 / 0.39 | 0.80 / 0.31 | 0.69 / 0.22 | 0.58 / 0.13 | 0.37 / -0.04 | 0.15 / -0.21 |
| Brazil T-bill | 5 bp | 1.06 / 0.51 | 0.95 / 0.43 | 0.84 / 0.34 | 0.73 / 0.25 | 0.63 / 0.17 | 0.41 / -0.01 | 0.19 / -0.18 |
| Brazil T-bill | 25 bp | 1.03 / 0.48 | 0.92 / 0.40 | 0.81 / 0.31 | 0.70 / 0.23 | 0.59 / 0.14 | 0.38 / -0.03 | 0.16 / -0.21 |
| retail subset ex-BRL ex-KRW | 5 bp | 0.90 / 0.40 | 0.77 / 0.30 | 0.64 / 0.20 | 0.50 / 0.10 | 0.37 / -0.01 | 0.10 / -0.21 | -0.17 / -0.42 |
| retail subset ex-BRL ex-KRW | 15 bp | 0.88 / 0.38 | 0.74 / 0.28 | 0.61 / 0.18 | 0.47 / 0.07 | 0.34 / -0.03 | 0.07 / -0.23 | -0.20 / -0.44 |
| retail subset ex-BRL ex-KRW | 25 bp | 0.85 / 0.36 | 0.71 / 0.26 | 0.58 / 0.16 | 0.44 / 0.05 | 0.31 / -0.05 | 0.04 / -0.25 | -0.23 / -0.46 |

**Break-even annual financing haircut (bp/yr on gross exposure ≈ 2.0):**

| variant | spot | OOS Sharpe lower CI crosses 0 | full-sample Sharpe lower CI crosses 0 | IS Sharpe lower CI crosses 0 | OOS CAGR < 0 | full CAGR < 0 |
|---|---|---|---|---|---|---|
| base | 5 bp | 165 | **88** | already < 0 at 0 (-6) | 463 | 260 |
| base | 15 bp | 160 | 79 | -14 | 456 | 252 |
| base | 25 bp | 153 | 71 | -21 | 448 | 244 |
| Brazil T-bill | 5 bp | 169 | 91 | -3 | 468 | 263 |
| Brazil T-bill | 25 bp | 155 | 73 | -18 | 454 | 247 |
| retail subset | 5 bp | **82** | **23** | -64 | 323 | 173 |
| retail subset | 15 bp | 70 | 13 | -73 | 312 | 163 |
| retail subset | 25 bp | 58 | 3 | -83 | 301 | 153 |

The IS lower CI is below 0 even at zero financing cost, in every variant.

**Retail-tradable subset (G10 + MXN + ZAR).** Primary cost: IS Sharpe 0.21 [-0.21, 0.63], OOS 0.77 [0.08, 1.51], OOS CAGR 5.64%, full 0.30 [-0.05, 0.67], corr SPY OOS 0.24. OOS years: +5.5%, +6.7%, +4.9%, +1.6%, +7.7%, +7.1%. OOS long book: MXN 100%, ZAR 100%, NZD 51%, NOK 46%. At 100 bp/yr the OOS CI already spans 0 (0.64 [-0.05, 1.37]). Removing BRL removes about a third of the OOS return, and the full-cycle result is not distinguishable from zero at any realistic cost.

## 3. Full-cycle 2000–2026 regime and crash audit

| cost | full Sharpe [95% CI] | full CAGR | full maxDD | IS Sharpe | OOS Sharpe | 10% vol-target full Sharpe [95% CI] | vol-target IS | vol-target OOS |
|---|---|---|---|---|---|---|---|---|
| gross, 0 bp + 0 | 0.51 [0.15, 0.90] | 5.44% | -27.8% | 0.40 | 1.05 | 0.57 [0.21, 0.95] | 0.42 | 1.10 |
| retail 5 bp + 50 bp/yr | 0.42 [0.06, 0.80] | 4.30% | -28.8% | 0.31 | 0.94 | 0.47 [0.10, 0.84] | 0.32 | 0.98 |
| retail 5 bp + 100 bp/yr | 0.33 [-0.02, 0.71] | 3.26% | -29.7% | 0.23 | 0.83 | 0.37 [0.01, 0.74] | 0.22 | 0.87 |
| EM stress 15 bp + 200 bp/yr | 0.15 [-0.20, 0.52] | 1.04% | -41.3% | 0.05 | 0.60 | 0.16 [-0.20, 0.53] | 0.02 | 0.64 |
| EM stress 25 bp + 300 bp/yr | -0.04 [-0.38, 0.32] | -1.12% | -55.6% | -0.13 | 0.37 | -0.05 [-0.40, 0.31] | -0.18 | 0.40 |

Vol targeting uses the 60-day trailing volatility of the net strategy return, lagged one day, leverage capped at 3x (average leverage 0.99 IS, 1.16 OOS). Charging 5 bp on leverage changes gives full-sample Sharpe 0.44 at the primary cost. Vol targeting lifts full-sample Sharpe by about 0.05 and cuts the GFC loss, but IS stays at 0.32 and it does nothing for the COVID crash, which happened too fast for trailing vol to react.

Crash windows (window return / worst drawdown inside the window):

| cost | 2008-08 → 2009-03 GFC | 2011–2015 EM bear | 2020-02-15 → 2020-04-30 COVID | 2024-07-15 → 2024-08-15 JPY unwind |
|---|---|---|---|---|
| gross | -18.5% / -27.2% | -6.1% / -19.5% | -20.0% / -21.5% | -4.2% / -10.3% |
| retail 5 bp + 50 | -19.1% / -27.4% | -11.0% / -20.1% | -20.2% / -21.7% | -4.3% / -10.3% |
| retail 5 bp + 100 | -19.7% / -27.6% | -15.4% / -21.7% | -20.4% / -21.8% | -4.4% / -10.4% |
| EM stress 15 bp + 200 | -20.9% / -27.9% | -24.0% / -27.6% | -20.7% / -22.1% | -4.6% / -10.5% |
| primary, vol-targeted | -13.4% / -17.8% | -8.9% / -18.3% | -19.7% / -20.6% | -5.5% / -10.4% |
| retail subset, primary | -16.3% / -26.1% | -8.1% / -16.3% | -16.9% / -18.7% | -5.2% / -9.3% |
| CEW / short FXY+FXF, 100 bp | n/a (CEW starts 2009-06) | -5.7% / -18.8% | -10.4% / -13.0% | -3.4% / -8.3% |
| EMLC / short FXY+FXF, 100 bp | n/a | -0.7% / -24.9% | -14.6% / -20.8% | -2.8% / -7.7% |

A retail account holding this through 2008 or 2020 would have lost about 20% in a few months, and the 2011–2015 EM bear erased five years of carry.

### US retail execution realities

- **Spot FX at IBKR.** KRW cannot be opened as a currency position by IBKR clients (IBKR FAQ: "IBKR does not allow clients to open currency positions denominated in Korean Won"). BRL is generally accessed offshore through NDFs rather than deliverable retail spot, with wider pricing than G10. The ex-BRL/KRW subset above is the honest retail universe, and it fails the full-cycle test.
- **Financing.** The haircut is charged on gross exposure (about 2.0), so 150–300 bp/yr on gross is 3–6%/yr of equity. The full-sample lower CI is already below 0 at 88 bp/yr, and the retail subset's at 23 bp/yr.
- **CME futures.** Contract units: MXN 500,000 (CME EM FX brochure), ZAR 500,000 (same brochure); JPY 12,500,000 and CHF 125,000 are the standard CME sizes. At 2026-12-18 FRED rates that is about $24.9k per MXN contract, $77.3k per JPY contract, $144.0k per CHF contract and $28.2k per ZAR contract. A BRL futures contract of 100,000 BRL would be about $17.6k, but I did not verify that CME lists a liquid BRL future, so treat it as unverified. One contract per leg is already large for a small account, and futures embed the forward discount, roll costs and margin.
- **Tax.** Currency ETFs such as CEW and the CurrencyShares trusts are grantor trusts whose income is generally ordinary; spot FX is typically Section 988 ordinary income unless a capital-gain election is made; CME futures are Section 1256 (60/40). Tax drag is not modelled and would reduce every net figure above.
- **Margin interest.** IBKR charges a spread over benchmark on debit balances, which is part of the financing haircut above.

## Verdict: NO-GO

1. **Real instruments do not deliver the EM carry.** CEW, the US-listed EM currency ETF, returned -1.06%/yr versus T-bills in 2021–2026. EMLC and ELD returned -3.16% and -2.54%/yr. The best ETF pair (CEW vs FXY/FXF) has IS Sharpe -0.06 and full-sample Sharpe 0.15 [-0.25, 0.58]; its OOS gain is the short yen/franc leg.
2. **The full 27-year record is not robust.** Full-sample Sharpe 0.42 [0.06, 0.80] at the optimistic 50 bp/yr haircut; the lower CI crosses 0 at 88 bp/yr, and at 200 bp/yr the full-sample Sharpe is 0.16 [-0.19, 0.53].
3. **The retail-tradable subset fails.** Ex-BRL/KRW full-sample Sharpe 0.30 [-0.05, 0.67]; its OOS lower CI crosses 0 at 82 bp/yr.
4. **Crash risk is large.** About -20% in the GFC and COVID windows, and a losing 2011–2015. Vol targeting barely helps.

Not answered, and not worth pursuing for this lead: exact historical NDF discounts for BRL, and historical ETF borrow fees (the 50/100/200 bp grid covers the range). Capital: $0. Disk: \`data/spl126/\` is 1.3 MB.
