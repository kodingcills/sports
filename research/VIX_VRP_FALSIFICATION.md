# VIX term-structure / volatility risk premium (VRP) harvest: falsification

**Verdict: NO-GO.** With strictly causal execution, no regime-filtered short-volatility strategy beats SPY, or even buy-and-hold SVXY, on a risk-adjusted basis out of sample (2021–2026). The variant picked on 2015–2020, which holds SVXY only when VIX/VIX3M < 0.90 and otherwise sits in T-bills, **lost money OOS**: −2.4%/yr with next-close execution and −0.6%/yr with next-open execution, against T-bills at +3.5%/yr. The plain textbook contango rule (VIX/VIX3M < 1.0) made money but trailed both SPY and buy-and-hold SVXY, with a worse drawdown than SPY. Pre-registered contango-filtered SVIX lost money in 2022–2026 under next-close execution. The filters did cut the Feb 2018 and Mar 2020 crashes, but the Aug 2024 spike came overnight while the curve was still in contango, so the plain rule lost more than buy-and-hold.

Reproduce with: `OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/vix_vrp_falsification.py` (writes `data/spl103/results.json`, gitignored).

## Data

- Yahoo Finance public chart JSON, daily OHLCV plus adjusted close, **2015-01-02 to 2026-12-24**, 3,013 NYSE sessions: `^VIX`, `^VIX3M`, `^VVIX`, SVXY, SVIX, VIXY, VXX, SPY, TLT, SHY. `^VXV` (the old VIX3M symbol) returns no rows on Yahoo, so `^VIX3M` is used. `^VIX` rows on exchange holidays are empty and are dropped by aligning to the SPY calendar. `^VVIX` has 8 missing sessions, forward-filled from the prior close.
- SVIX starts 2022-03-30. VXX on Yahoo starts 2018-01-25 (the relaunched series), so VIXY is the long-vol reference.
- Yahoo prices are split-adjusted. SVXY splits: 2:1 on 2017-07-17, 1:4 on 2018-09-18, 2:1 on 2024-04-11. No discontinuities remain.
- Risk-free hurdle: FRED DGS3MO, reused from `data/spl101/`, previous close / 252. Idle cash earns the T-bill.
- $0, no keys. This run made 0 new downloads because the files were already cached under `data/spl103/` from the first pull in this session (10 Yahoo files plus the copied FRED CSV).

### SVXY leverage change (accounted for)

SVXY targeted **−1x** short VIX futures until the Feb 27, 2018 close and **−0.5x** from Feb 28, 2018. Daily beta of SVXY to VIXY confirms it: −1.005 (2015), −1.007 (2016), −1.009 (2017), −0.51 to −0.50 (2019–2026). SVIX beta to VIXY is −0.92 to −0.98 (about −1x). So the in-sample window is mostly the −1x product that lost 83% overnight on Feb 5–6, 2018, while **the whole OOS window is the −0.5x product**. The in-sample selection was driven by a leverage regime that no longer exists.

## Protocol

- **Signals at the close of day t**, using data through t only:
  - `ratio = VIX / VIX3M` (contango < 1, backwardation > 1)
  - `vrp = VIX − rv21`, where rv21 is the 21-day annualized realized volatility of SPY
  - VIX level and VVIX level filters
- **Execution, both tested, never same-close:**
  - **Next-close:** the signal from close t is traded at close t+1, so the position held over day d was decided at close d−2.
  - **Next-open:** the signal from close t is traded at open t+1. The overnight leg into t+1 is still held by the old position, and the new position starts at the open.
- **Selection:** strictly on 2015-03-02 to 2020-12-31 (1,472 days), by net Sharpe at 5 bp round trip with next-close execution. **Held-out OOS: 2021-01-04 to 2026-12-24 (1,502 days).** SVIX: pre-registered rules only, 2022-03-31 to 2026-12-24 (1,189 days).
- **Grid (SVXY):**
  - ratio threshold {0.85, 0.90, 0.95, 1.00, 1.05, 1.10}
  - ratio < 1 plus VRP > {0, 2, 4}
  - ratio < 1 plus VIX < {20, 25, 30}
  - ratio < 1 plus VVIX < {100, 120}
  - VIX < {20, 25, 30} alone
  - each with the risk-off leg in {T-bills, TLT, SPY, 50/50 SPY+TLT}
  - plus buy-and-hold SVXY
- **Costs:** 5 and 15 bp round trip, charged as half per side on traded notional. A switch from SVXY to TLT trades 2x notional.
- **Uncertainty:** 10-day circular block bootstrap, 2,000 resamples, 95% CIs. Sharpe is excess over the T-bill. Alpha is the annualized intercept from regressing strategy excess returns on SPY excess returns.
- **Diagnostic ceiling:** a non-executable same-close fill (trade at the close that produced the signal). It is reported only to show how much of the result depends on execution lag.

### Benchmarks

| | Window | CAGR | Sharpe [95% CI] | Max DD | Calmar |
|---|---|---|---|---|---|
| SPY buy & hold | OOS 2021–2026 | 13.65% | 0.64 [−0.09, 1.40] | −24.5% | 0.56 |
| T-bill (DGS3MO) | OOS 2021–2026 | 3.51% | n/a | 0 | n/a |
| SVXY buy & hold (−0.5x) | OOS 2021–2026 | 18.29% | 0.56 | −46.5% | 0.39 |
| SPY buy & hold | 2022-03-31 to 2026-12-24 | 12.18% | 0.50 [−0.28, 1.34] | −21.3% | 0.57 |
| T-bill | 2022-03-31 to 2026-12-24 | 4.42% | n/a | 0 | n/a |
| SVXY buy & hold | 2015–2020 (includes −1x era) | −17.63% | 0.19 | −95.3% | n/a |

## Headline, OOS 2021–2026

| Strategy | Exec | Net CAGR 5 bp | Excess vs T-bill | Sharpe [95% CI] | Sharpe diff vs SPY [95% CI] | Alpha vs SPY [95% CI] | Beta | Max DD | Calmar | One-way turnover/yr | CAGR 15 bp | Sharpe 15 bp |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY buy & hold | | 13.65% | +10.15% | 0.64 [−0.09, 1.40] | | | 1 | −24.5% | 0.56 | | | |
| (a) Buy & hold SVXY | | 18.29% | +14.78% | 0.56 [−0.15, 1.33] | −0.08 [−0.56, +0.40] | +2.2% [−14.3, +18.3] | 1.65 | −46.5% | 0.39 | 0 | 18.29% | 0.56 |
| (b) IS-selected: SVXY if ratio < 0.90, else T-bills | next-close | **−2.43%** | **−5.94%** | −0.16 [−0.87, 0.62] | **−0.80 [−1.65, −0.02]** | −9.3% [−24.7, +5.6] | 0.54 | −39.0% | −0.06 | 13.1x | −3.69% | −0.22 |
| (b) same | next-open | −0.61% | −4.12% | −0.07 [−0.73, 0.70] | −0.71 [−1.52, +0.08] | −7.5% [−22.3, +8.2] | 0.55 | −38.2% | −0.02 | 13.1x | −1.90% | −0.13 |
| (c) IS-selected: SVXY if ratio < 0.90, else 50/50 SPY+TLT | next-close | −0.87% | −4.38% | −0.06 [−0.78, 0.70] | **−0.70 [−1.35, −0.11]** | −11.2% [−25.6, +2.2] | 0.90 | −41.7% | −0.02 | 26.2x | −3.44% | −0.17 |
| (c) same | next-open | +0.60% | −2.91% | 0.00 [−0.67, 0.77] | **−0.64 [−1.25, −0.04]** | −9.8% [−23.4, +4.3] | 0.91 | −31.4% | 0.02 | 26.2x | −1.99% | −0.11 |
| Plain contango: SVXY if ratio < 1.00, else T-bills | next-close | 7.29% | +3.78% | 0.28 [−0.46, 1.14] | −0.36 [−0.93, +0.22] | −5.1% [−24.9, +12.5] | 1.33 | −57.7% | 0.13 | 5.4x | 6.72% | 0.26 |
| Plain contango, same | next-open | 11.86% | +8.35% | 0.40 [−0.35, 1.23] | −0.23 [−0.80, +0.32] | −0.8% [−20.8, +15.9] | 1.33 | −43.4% | 0.27 | 5.4x | 11.26% | 0.39 |
| Plain contango: SVXY if ratio < 1.00, else 50/50 SPY+TLT | next-close | 9.12% | +5.61% | 0.33 [−0.40, 1.17] | −0.31 [−0.87, +0.27] | −4.5% [−23.5, +12.9] | 1.44 | −59.5% | 0.15 | 10.7x | 7.95% | 0.30 |
| Plain contango, same | next-open | 12.59% | +9.08% | 0.42 [−0.33, 1.24] | −0.21 [−0.76, +0.33] | −1.3% [−20.5, +15.2] | 1.44 | −47.1% | 0.27 | 10.7x | 11.39% | 0.39 |
| Plain contango: SVXY if ratio < 1.00, else TLT | next-close | 6.30% | +2.79% | 0.25 [−0.49, 1.11] | −0.39 [−0.98, +0.22] | −6.0% [−26.4, +12.4] | 1.34 | −61.9% | 0.10 | 10.7x | 5.20% | 0.22 |
| Plain contango, same | next-open | 8.90% | +5.39% | 0.33 [−0.42, 1.15] | −0.31 [−0.87, +0.26] | −3.4% [−24.3, +14.0] | 1.34 | −49.3% | 0.18 | 10.7x | 7.80% | 0.29 |

Breakeven round-trip cost versus T-bills, OOS: (b) −21.6 bp next-close and −6.9 bp next-open, so it loses to T-bills even at zero cost. (c) −0.7 bp and +5.1 bp. Plain contango / T-bills: 178 bp and 257 bp. Costs are not what kills the plain rule. What kills it is that it earns less per unit of risk than SPY and has deeper drawdowns.

### Why the in-sample pick failed

- In-sample, ratio < 0.90 / T-bills had Sharpe 0.91 and CAGR +29.2%, the best of every T-bill-exit filter. It was in SVXY only 62% of in-sample days. It won in-sample largely because it was already out of SVXY before Feb 2, 2018 (ratio 0.934 on Jan 30), so it skipped most of Volmageddon.
- OOS it was in SVXY 60% of days, and it lost to T-bills in 2021 (−9.0%), 2022 (−19.8%), 2024 (−27.4%) and 2026 (−1.0%). Only 2023 (+44.3%) and 2025 (+14.1%) were good.
- The relationship flipped sign. Mean SVXY return on the day a next-close trade would earn (t+2), by VIX/VIX3M bucket:

| VIX/VIX3M | ≤0.85 | 0.85–0.90 | 0.90–0.95 | 0.95–1.00 | 1.00–1.05 | >1.05 |
|---|---|---|---|---|---|---|
| IS 2015–2020 | +11.7 bp | +34.2 bp | −19.5 bp | +20.6 bp | −88.4 bp | −17.7 bp |
| OOS 2021–2026 | −1.0 bp | +0.4 bp | +10.7 bp | +21.9 bp | **+63.5 bp** | **+149.0 bp** |

  In-sample, stepping out when the curve flattened or inverted avoided losses. OOS, the days after the curve flattened or inverted were the best days for short vol, because they were followed by rebounds. A filter tuned on the −1x era learned to dodge crashes and then gave up the rebounds.
- Every one of the 136 grid variants has an OOS Sharpe at 5 bp of at most 0.57 (next-open, ratio < 1.10, off-leg SPY: 0.568). That is the loosest filter, which is almost buy-and-hold SVXY. **No variant beats SPY's 0.64.** The best OOS variants are the ones in-sample selection ranked near the bottom, which is the opposite of a stable edge.

## Stress windows (net 5 bp, cumulative)

| Window | SPY | SVXY B&H | (b) ratio<0.90 / T-bill, next-close | (b) next-open | Plain ratio<1.00 / T-bill, next-close | Plain next-open | Plain ratio<1.00 / blend, next-close | Plain next-open |
|---|---|---|---|---|---|---|---|---|
| Feb 1–9, 2018 Volmageddon | −7.2% | **−90.8%** | 0.0% | 0.0% | −39.2% | −15.3% | −40.2% | −17.6% |
| Feb 19 – Mar 23, 2020 COVID | −33.4% | −54.9% | +0.9% | +1.1% | −17.1% | −11.2% | −25.2% | −21.0% |
| Jul 31 – Aug 9, 2024 yen-carry spike | −1.7% | −16.6% | +0.2% | +0.2% | **−32.8%** | **−28.9%** | −32.8% | −28.9% |
| Apr 2–10, 2025 tariffs | −6.5% | −25.2% | +0.1% | +0.1% | −12.4% | −4.4% | −15.7% | −9.3% |
| Full year 2022 | −18.2% | −4.7% | −19.8% | −3.5% | −21.8% | −13.1% | −15.5% | −12.0% |

How the lag played out:

- **Volmageddon.** VIX/VIX3M crossed 1.0 at the Feb 2, 2018 close (1.016). With next-close execution the plain rule was still holding on Feb 5 (−32.0% that day) and only got out at the Feb 5 close, before the −83.7% overnight gap into Feb 6. With next-open execution it sold at the Feb 5 open, so it took only the −5.3% overnight leg on Feb 5. The selected 0.90 rule was already out.
- **COVID.** The curve inverted at the Feb 24, 2020 close (1.142). Next-close stayed in through Feb 25, next-open exited at the Feb 25 open. Both were out for the March crash.
- **Aug 2024.** This is the case the filter cannot handle. The ratio was 0.971 on Aug 1, still contango, and SVXY lost −4.4%. It hit 1.002 at the Aug 2 close, after SVXY had already lost −11.8% that day. Then SVXY lost **−21.4% on Aug 5, almost all of it overnight (−21.5% close-to-open)**. Both next-open and next-close were still holding through that gap, because the exit could only happen after the Aug 2 signal. The rule then sat out the Aug 6–9 rebound (SVXY +9.7%, +2.3%, +3.9%, +6.6%). The result is a filtered loss about twice as large as buy-and-hold SVXY (−32.8% vs −16.6%).
- **Next-open vs next-close overall.** Next-open is consistently better for the plain contango rule: OOS CAGR 11.9% vs 7.3% for the T-bill exit, and smaller stress losses in every window above. For the selected 0.90 rule the gap is small (−0.6% vs −2.4%). Neither execution choice changes the verdict.

## SVIX, pre-registered, 2022-03-31 to 2026-12-24

No tuning. The rules were fixed in advance: buy-and-hold, and ratio < 1.00 with the exit leg in T-bills, TLT or the 50/50 blend. Two extra pre-registered variants: ratio < 0.95, and ratio < 1.00 plus VRP > 0.

| Strategy | Exec | Net CAGR 5 bp | Excess vs T-bill | Sharpe [95% CI] | Sharpe diff vs SPY [95% CI] | Alpha vs SPY [95% CI] | Max DD | Calmar | CAGR 15 bp | Aug 2024 window | Apr 2025 window |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SPY buy & hold | | 12.18% | +7.75% | 0.50 | | | −21.3% | 0.57 | | −1.7% | −6.5% |
| Buy & hold SVIX | | 7.29% | +2.86% | 0.40 [−0.38, 1.28] | −0.10 [−0.63, +0.47] | +1.1% [−33.1, +35.5] | −79.3% | 0.09 | 7.29% | −37.2% | −48.2% |
| SVIX if ratio < 1, else T-bills | next-close | **−10.03%** | −14.45% | 0.08 [−0.73, 1.00] | −0.42 [−1.07, +0.24] | −15.1% [−59.1, +21.6] | −84.3% | −0.12 | −10.53% | −55.2% | −23.8% |
| same | next-open | +0.42% | −4.00% | 0.26 [−0.55, 1.16] | −0.24 [−0.89, +0.42] | −4.1% [−44.6, +32.0] | −74.7% | 0.01 | −0.14% | −50.7% | −7.0% |
| SVIX if ratio < 1, else TLT | next-close | −10.58% | −15.05% | 0.07 | −0.43 [−1.10, +0.24] | −15.8% | −85.7% | −0.12 | −11.65% | −56.4% | −28.5% |
| same | next-open | −1.42% | −5.84% | 0.23 | −0.26 [−0.92, +0.40] | −5.8% | −76.8% | −0.02 | −2.49% | −52.3% | −12.4% |
| SVIX if ratio < 1, else blend | next-close | −8.34% | −12.76% | 0.11 | −0.39 [−1.04, +0.27] | −14.2% | −84.8% | −0.10 | −9.35% | −55.2% | −26.7% |
| same | next-open | +1.24% | −3.18% | 0.28 | −0.22 [−0.87, +0.43] | −4.2% | −74.7% | 0.02 | +0.13% | −50.7% | −11.8% |
| SVIX if ratio < 0.95, else T-bills | next-close | −9.04% | −13.46% | −0.05 | −0.55 [−1.20, +0.14] | −15.4% | −66.6% | −0.14 | −9.99% | +0.2% | +0.1% |
| SVIX if ratio < 1 and VRP > 0, else T-bills | next-close | −12.28% | −16.69% | −0.01 | −0.51 [−1.27, +0.26] | −16.9% | −82.3% | −0.15 | −13.18% | −55.2% | −23.8% |

Over the same 2022–2026 window, SVXY buy-and-hold made 15.99%/yr (Sharpe 0.48), and SVXY with the plain contango / T-bill rule made 3.3% next-close and 9.0% next-open. The −1x SVIX is worse than the −0.5x SVXY on every filtered version, because the same timing mistakes are twice as large.

## Non-executable same-close ceiling

If the signal could be traded at the same close that produced it, which is not attainable (the VIX close is final after the equity close, and market-on-close orders have to be entered earlier):

| Strategy, OOS or SVIX window, 5 bp | CAGR | Sharpe | Max DD | Sharpe diff vs SPY [95% CI] |
|---|---|---|---|---|
| SVXY plain ratio < 1 / T-bills | 17.0% | 0.55 | −33.1% | −0.09 [−0.67, +0.44] |
| SVXY plain ratio < 1 / blend | 16.5% | 0.53 | −32.4% | −0.11 [−0.64, +0.39] |
| SVXY selected ratio < 0.90 / T-bills | −3.7% | −0.22 | −43.6% | −0.86 [−1.69, −0.03] |
| SVIX plain ratio < 1 / T-bills (2022–2026) | 14.1% | 0.45 | −55.4% | −0.05 [−0.67, +0.59] |

Even with impossible fills, the plain rule only matches buy-and-hold SVXY's Sharpe (0.55) with a smaller drawdown, and still sits below SPY (0.64 OOS; SPY 0.50 in the SVIX window vs SVIX filtered 0.45). The selected 0.90 rule fails even with same-close fills, so its failure is not an execution-lag artifact.

## Blunt verdict

- **(a) Buy-and-hold SVXY: NO-GO as an edge.** OOS 18.3%/yr looks good, but Sharpe 0.56 vs SPY 0.64, max drawdown −46.5% vs −24.5%, beta 1.65, and −90.8% in Feb 2018 when it was −1x. It is levered short-vol equity beta.
- **(b) IS-selected contango-filtered SVXY / T-bills: NO-GO.** Negative OOS return, below T-bills, Sharpe difference vs SPY −0.80 with the CI below zero (next-close).
- **(c) IS-selected contango-filtered SVXY / SPY-TLT blend: NO-GO.** About 0% OOS, Sharpe difference vs SPY CI below zero under both executions.
- **Plain contango (ratio < 1) SVXY: NO-GO.** Positive but Sharpe 0.28–0.42 vs SPY 0.64, alpha negative, max drawdown −43% to −62%. It lost more than buy-and-hold SVXY in Aug 2024.
- **(d) Pre-registered contango SVIX 2022–2026: NO-GO.** −10.0%/yr next-close, +0.4%/yr next-open, max drawdown −75% to −84%.

**Overall: NO-GO.** The volatility risk premium shows up in buy-and-hold short-vol returns, but the term-structure filter does not turn it into a better risk-adjusted return than SPY once execution is causal. The in-sample winner failed outright OOS.

## What is still open

1. Intraday execution: VIX futures trade nearly around the clock, so a rule acting on intraday term-structure moves could exit before an overnight gap. Daily bars cannot test that, and it would need VIX futures tick or minute data.
2. Option-based VRP (selling SPX variance or delta-hedged straddles) instead of VIX-futures ETPs. That needs historical option chains, which are not free at this scale.
3. Taxes: short-vol ETP gains are short-term for any filter that switches several times a year. Not modeled.
4. Nothing here changes the broader conclusion that liquid, well-studied premia are hard to beat net of realistic execution.

## Cost and safety

$0 live capital, $0 BigQuery, $0 paid APIs. Public Yahoo chart JSON and the FRED CSV already on disk. No edits to `src/`. Scratch data only under `data/spl103/` (gitignored).
