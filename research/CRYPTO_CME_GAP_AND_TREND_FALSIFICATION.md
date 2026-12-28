# CME Weekend Gap Fill and Multi-Horizon Crypto Time-Series Trend: Falsification (2021-2026)

**Verdict: NO-GO.** 518 pre-registered sleeves were scored out of sample (2023-01-01 to 2026-12-25) at 10 bps/side. **0/518** pass. The smallest Benjamini-Hochberg q across all sleeves is **0.777**. Five sleeves have an OOS excess-Sharpe CI above zero versus T-bills, but every one of them lost money or was flat in-sample (2021-2022), and none beats BTC buy-and-hold with a Sharpe-difference CI above zero.

- Script: `research/crypto_cme_gap_and_trend_falsification.py` (rerun: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/crypto_cme_gap_and_trend_falsification.py`)
- Cost: $0 live capital, $0 BigQuery, $0 paid APIs, zero downloads. Offline falsification only.

## Data

- **1h prices:** `data/spl133/hourly_1h_wide_delta.parquet`, Binance USDT-M perpetual 1h opens and closes, 2020-11-01 to 2026-12-27, for 20 US-accessible majors: BTC, ETH, SOL, BNB, XRP, ADA, DOGE, AVAX, LINK, LTC, BCH, DOT, UNI, AAVE, ATOM, NEAR, ARB, OP, SUI, APT. The hourly opens and closes match the daily archive exactly (max difference 0).
- **Daily high/low:** the 1h panel stores only open and close. Donchian channels and the gap-fill touch check therefore use the daily high/low from `data/spl108/<SYM>USDT_klines.csv`, which was already on disk. Those daily opens and closes also match the 1h panel exactly.
- **T-bills:** FRED `DGS3MO` (`data/spl125/DGS3MO.csv`). Idle cash earns this rate, which is generous because idle exchange margin usually earns nothing.
- **Gaps:** LTC, NEAR, SOL and XRP have no 1h bars from 2022-02-26 to 2022-04-02. Daily closes for signals come from the daily files. For hourly marking, the last price is carried forward, so those coins show a zero return across the gap and one jump when data resumes. This affects only the in-sample period.
- **Splits:** in-sample 2021-01-01 to 2022-12-31, held-out OOS 2023-01-01 to 2026-12-25, and post-BTC-ETF 2024-01-11 to 2026-12-25.
- **Benchmarks, OOS:** BTC buy-and-hold +31.9%/yr, Sharpe 0.72, MaxDD -65.4%. 20-major equal weight (daily rebalanced, gross) +4.1%/yr, Sharpe 0.33, MaxDD -81.1%. T-bills +4.75%/yr. Post-ETF: BTC +2.3%/yr (Sharpe 0.20), EW20 -22.0%/yr (Sharpe -0.07).
- **BTC by year:** 2023 +155.9%, 2024 +120.6%, 2025 -6.4%, 2026 (to Dec 25) -43.6%.

## Method

- **Sharpe** is computed on daily returns in excess of T-bills, annualised with sqrt(365).
- **Confidence intervals** use a stationary block bootstrap with mean block 20 days and 2,000 resamples. They cover the excess Sharpe over T-bills and the Sharpe difference versus BTC and versus EW20. The one-sided bootstrap p-value for excess Sharpe > 0 feeds the BH correction across all 518 sleeves.
- **Costs** are 10 bps/side primary and 20 bps/side stress. The break-even fee is the per-side fee at which the OOS mean daily net return is zero.
- **Funding is not charged.** Price-only returns flatter long legs in contango and flatter short legs when funding is positive. Short legs on US-accessible venues also face borrow or the lack of a regulated perp.
- **Weights** drift between trades. Turnover is measured against the drifted weights.

## Family A: CME weekend gap (420 sleeves)

**Clocks** (exact America/New_York timestamps, DST-aware):
- **CME clock:** gap = Sunday 18:00 ET open / Friday 17:00 ET close - 1. Entry at the Sunday 19:00 ET open, one hour after the CME reopen.
- **ETF clock:** gap = Monday 09:00 ET close / Friday 16:00 ET close - 1. Entry at the Monday 10:00 ET open, after the 09:30 ET US equity open.

There are 313 weekends, 104 in-sample and 208 OOS. The median absolute CME-clock gap is 1.01% for BTC and 1.43% for ETH. On the ETF clock it is 1.88% for BTC and 2.50% for ETH.

**Grid:**
- Direction: fade or continuation.
- Threshold: |gap| > 0%, 1%, 2%, 3% or 5%.
- Asset: BTC, ETH, or BTC+ETH (half weight per leg).
- Exit: fixed hold of 4h, 12h, 24h, 48h, 72h or 120h, or target-fill.

That is 2 x 2 x 5 x 3 x 7 = 420 sleeves.

**Target-fill exit:** exit when price returns to Friday's close, or at 72h at the latest.
- A trade is skipped if the gap had already filled by the entry open. That happened 552 times across all fill sleeves.
- A touch is detected from hourly opens and closes, plus the daily high/low of any UTC day that lies entirely inside the holding window.
- The exit is never assumed at the target price. After a close through the target, the exit is the next hourly open. After a daily-range touch, the exit is the next day's 00:00 UTC open. This is conservative on exit timing.

**Event-level scoring:** mean net return per trade, hit rate, fill rate, and a 95% CI from a bootstrap clustered by weekend.

### Family A results (OOS, 10 bps/side)

| Group | Sleeves | Median OOS Sharpe | Share of sleeves with event net mean > 0 | Median event net mean per trade |
|---|---|---|---|---|
| CME clock, fade | 105 | -0.38 | 22% | -0.36% |
| CME clock, continuation | 105 | -0.07 | 45% | -0.04% |
| ETF clock, fade | 105 | +0.05 | 53% | +0.05% |
| ETF clock, continuation | 105 | -0.66 | 4% | -0.45% |

- **Fill rates:** the median OOS fill rate within 72h is 47% on the CME clock and 45% on the ETF clock. Gaps fill less than half the time, so "gaps always fill" is false on this sample.
- **CME clock:** neither fade nor continuation works after costs. The best CME fade is ETH, threshold 2%, 72h: OOS Sharpe 0.48, event net +0.73% per trade. The best CME continuation is the in-sample pick, BTC, threshold 5%, 120h: IS Sharpe 1.43 on only 9 trades, OOS Sharpe 0.61 [-0.31, 1.43], +14.9%/yr, and it lost in 2025 (Sharpe -1.17).
- **Best Family A sleeve:** ETF clock, ETH fade, |gap| > 5%, target-fill exit. OOS Sharpe **1.13 [0.26, 1.86]**, +25.3%/yr, MaxDD -15.1%, break-even 148 bps/side, 1.03 at 20 bps/side, post-ETF Sharpe 1.46. Event level: 35 OOS trades, net **+2.18% per trade [+0.74%, +3.46%]**, 80% hit rate, 34% fill rate.
- **Why it still fails:**
  - **In-sample it lost:** IS Sharpe -0.33, -22.6%/yr, 39 trades, event net -1.03% per trade [-3.45%, +1.29%].
  - **Multiple testing:** p = 0.0015, but BH q = 0.777 across the 518 sleeves (0.63 within Family A).
  - **Does not beat BTC:** Sharpe difference vs BTC +0.41 [-0.93, +1.72].
  - **Mostly cash:** average gross exposure is 6%, so the portfolio return is mostly T-bills.
  - **Uneven by year:** 2023 Sharpe -0.59, 2024 +0.92, 2025 +2.43, 2026 +0.44.
  - **Isolated:** the neighbours do not confirm it. BTC at the same threshold and exit has OOS Sharpe 0.05. ETH at threshold 3% with the fill exit has 0.50. BTC+ETH at threshold 5% with the fill exit has 0.74 [-0.12, 1.59]. The fixed 48h and 72h ETH exits at threshold 5% also clear CI > 0 (0.91 and 0.93), with the same in-sample losses (-0.66 and -0.17).

## Family B: multi-horizon time-series trend (98 sleeves)

**Timing:** the signal uses the completed 00:00 UTC close, which is the daily bar of the previous UTC day. Execution is at the 01:00 UTC open, a strict one-hour lag.

**Long-only (78 sleeves):** BTC, ETH, and the equal-weight 20-major universe, each plain and scaled to 20% annualised volatility using trailing 20-day realised vol, capped at 1.0x.
- TSMOM: L = 3, 7, 14, 30, 60 days, plus a blend equal to the mean sign over 7, 14, 30 and 60 days. The blend sets a partial long weight.
- Donchian: (10, 5), (20, 10), (30, 15), (50, 20). The channel uses the prior N days, excluding the signal day.
- SMA crossover: (5, 20), (10, 30), (20, 50).
- Cash not invested earns T-bills.

**Long-short (20 sleeves):** TSMOM (6) and Donchian (4), equal-weight and vol-scaled, across the 20 majors, gross capped at 1.0x.

### Family B results (OOS, 10 bps/side)

| Sleeve | IS Sharpe | OOS CAGR | OOS Sharpe [95% CI] | Sharpe diff vs BTC [95% CI] | MaxDD | Turnover/yr | Break-even bps/side | 20 bps Sharpe | 2023 / 2024 / 2025 / 2026 Sharpe | Post-ETF Sharpe |
|---|---|---|---|---|---|---|---|---|---|---|
| BTC TSMOM 14d plain | 0.22 | +44.0% | 1.15 [0.04, 2.19] | +0.42 [-0.34, 1.22] | -29.3% | 45.9x | 100.5 | 1.00 | 2.05 / 1.43 / 0.17 / 0.53 | 0.76 |
| BTC TSMOM 14d vol-scaled | -0.03 | +25.7% | 1.17 [0.02, 2.27] | +0.45 [-0.38, 1.26] | -12.6% | 27.2x | 98.9 | 1.01 | 2.05 / 1.51 / -0.02 / 0.78 | 0.76 |
| BTC TSMOM blend plain | 0.54 | +33.9% | 1.07 [-0.01, 2.02] | +0.35 [-0.49, 1.14] | -26.8% | 37.3x | 97.2 | 0.93 | 2.08 / 1.08 / 0.24 / 0.33 | 0.65 |
| BTC SMA 5/20 plain | -0.24 | +32.6% | 0.90 [-0.25, 1.99] | +0.18 [-0.63, 0.97] | -31.1% | 21.3x | 165.6 | 0.83 | 1.66 / 1.37 / -0.44 / 0.50 | 0.59 |
| ETH TSMOM 60d plain | 1.03 | +43.8% | 0.94 [-0.04, 1.90] | +0.22 [-0.62, 1.10] | -38.9% | 15.1x | 315.3 | 0.90 | 1.14 / 1.01 / 1.25 / 0.15 | 0.79 |
| EW20 TSMOM blend vol-scaled | 1.59 | +12.3% | 0.95 [-0.22, 2.01] | +0.23 [-0.73, 1.11] | -7.2% | 11.3x | 114.4 | 0.80 | 1.58 / 1.81 / -0.26 / 0.30 | 0.74 |
| EW20 Donchian 20/10 plain (IS pick) | 1.85 | +18.9% | 0.55 [-0.66, 1.62] | -0.17 [-1.16, 0.77] | -46.8% | 12.8x | 186.0 | 0.51 | 1.53 / 1.19 / -0.90 / -0.31 | 0.18 |
| LS TSMOM blend vol-scaled | 1.42 | +12.8% | 0.68 [-0.21, 1.52] | -0.04 [-1.45, 1.34] | -9.5% | 26.2x | 58.5 | 0.46 | 0.72 / 0.97 / -0.22 / 1.25 | 0.71 |
| LS TSMOM 3d plain | 0.10 | -27.0% | -0.44 [-1.28, 0.34] | -1.17 [-2.47, 0.10] | -80.0% | 213.2x | 1.4 | -0.86 | -0.48 / 0.22 / -0.98 / -0.47 | -0.36 |
| BTC buy-and-hold | -0.03 | +31.9% | 0.72 | | -65.4% | | | | 2.23 / 1.65 / -0.05 / -0.98 | 0.20 |
| EW20 buy-and-hold | 1.03 | +4.1% | 0.33 | | -81.1% | | | | 1.74 / 1.09 / -0.52 / -0.77 | -0.07 |

- **Long-only trend cuts drawdowns.** 23 of 78 long-only sleeves have a higher OOS Sharpe than BTC buy-and-hold as a point estimate. **None** has a Sharpe-difference CI above zero versus BTC. The best difference is BTC TSMOM 14d vol-scaled, +0.45 [-0.38, +1.26].
- **The two BTC TSMOM 14d sleeves clear CI > 0 against T-bills, but they were not in-sample winners.** IS Sharpe was 0.22 plain and -0.03 vol-scaled. BH q = 0.891. Most of the OOS gain came in 2023-2024. In 2025 the Sharpe was 0.17 plain and -0.02 vol-scaled.
- **The in-sample pick fails OOS.** EW20 Donchian 20/10 plain had IS Sharpe 1.85 and OOS Sharpe 0.55, trailing BTC.
- **Ex-top-3 coins:** dropping each sleeve's top three OOS contributors lowers it. EW20 Donchian 20/10 plain falls from 0.55 to 0.37. EW20 TSMOM blend vol-scaled falls from 0.95 to 0.78. LS TSMOM blend vol-scaled falls from 0.68 to 0.55.
- **Long-short trend is weak.** The best LS sleeve, TSMOM blend vol-scaled, has OOS Sharpe 0.68 [-0.21, 1.52] and trails BTC. Short 3-day TSMOM loses heavily to turnover. Short legs also ignore funding and borrow.

## Decision

The gate requires OOS excess-Sharpe CI > 0 and BH q < 0.05 at 10 bps/side, and for long-only sleeves a win over buy-and-hold. No sleeve meets it: the minimum q is 0.777. The five sleeves with CI > 0 are post-hoc OOS winners that failed in-sample, and none beats BTC with CI > 0. The 20 bps stress, the post-ETF window and the parameter neighbourhood were computed for every sleeve anyway. They do not change the verdict. **NO-GO.**

## Caveats and open questions

- The weekend gap is measured on Binance perpetual prices, not on CME futures settlement prices. The perpetual trades through the weekend, so the "gap" is the weekend move of the perpetual between the CME close and reopen timestamps.
- Gap-fill touches use hourly opens and closes plus daily ranges. Intraday touches inside partial days at the start or end of a hold can be missed unless an hourly open or close crosses. Exits are delayed to the next open, which is conservative.
- The universe is the 20 majors that are liquid in December 2026. ARB, OP, SUI and APT list during 2022-2023. This survivorship bias favours long-only alt trend, and those sleeves still fail.
- Funding, borrow, taxes and maker execution were not modelled.
