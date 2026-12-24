# Track 1: Multi-NWP physical + AI fusion on KXHIGH

Date: Thu Dec 24, 2026 (evaluation finished 11:27 ET). Scope: strictly climate dates **<= 2026-12-18**. The post-Dec-18 holdout was not read. Spend: **$0 BigQuery, 0 Kalshi REST calls, $0 live capital**. The only network use was the free Open-Meteo Previous-Runs API during the earlier feature pull (168 calls). `src/` and the live daemons (`l2daemon` 5445, `compa_daemon` 62756, `ws_recorder` 52645) were not touched. All working data is in gitignored `data/track1_multinwp/`.

## Executive verdict: **NO-GO**

- **Adding Open-Meteo multi-NWP to the frozen champion made it worse.** `champ_multi` (champion + causal day-2 ECMWF IFS, ECMWF AIFS, GFS, ICON, GEM, NBM) lost **−$31.81/day** vs `champ_frozen` on the full year at 1.0× slippage. The date-cluster 95% CI is [−49.10, −13.85], and log loss on 06h+10h was worse by +0.00078 [+0.00031, +0.00126].
- **The "fresher" day-1 variant does not rescue it.** `champ_multi_d1` was −$30.19/day [−47.83, −12.45] vs the champion on the full year. Its difference from `champ_multi` is +$1.62/day [−14.10, +16.97], which is noise.
- **Physical-only models are far behind WN3.** `phys_disk` made $25.42/day and `phys_multi` $22.50/day, vs $133.81/day for the champion (full year, 1.0×). The Open-Meteo multi-NWP features add nothing measurable to the in-house physical set: `phys_multi − phys_disk` is −$2.91/day [−17.00, +10.53].
- **No blend or stack beats the champion on the full year or on Apr 17–Dec 18.** The best blend, the logit-average `avg_champ_champmulti`, was −$12.71/day [−23.21, −1.89] on the full year.
- The only positive deltas are in **Dec 1–18 (18 days)**. For example, `wf_stack_champ_physmulti` was +$12.67/day [+1.20, +26.05]. But the control `wf_stack_champ_only`, which applies the same recalibration to the champion alone, was +$9.88/day [−3.16, +23.50] there. So the gain is not attributable to the new NWP. On Oct–Dec the same stack was −$0.24/day [−13.85, +12.94].
- **Reproduction check:** `repro_champ` matches `champ_frozen` exactly (max |Δp| = 0.0, identical nulls, identical PnL). The harness is sound.

## What was already in `d0_00z_rev` vs what was added

**Already in the champion** (`step2b_arm2_wn3_rev`, 103 event + 24 bracket features):
- In-house physical NWP: NBM (tmax, sd, jump), HRRR (day/remaining max, cycles, slope), GEFS (mean, spread), LAMP, GFS MOS, NBS, NBE, **AIGFS** (NOAA AI-GFS), and the consensus stats `cons_*` (mean/median/std/range over the physical set), plus NWP-minus-NBM spreads and ages.
- Observations (running max, temps, dewpoint, wind, sky), calendar/peak-hour features, and bracket geometry.
- WN3 at d0 00Z: mean, spread, skews, DTR, peak hour, WN3-minus-NBM/HRRR/now, spread ratio, bracket probs.
- WN3 revision features vs d-1 17Z: `wn3_rev_mean`, `wn3_rev_spread`, `wn3_rev_prob`.

So the champion already fuses a physical multi-NWP consensus, including an AI model (AIGFS), with WN3. That is the context for the redundancy result below.

**Added (Open-Meteo Previous-Runs, 24 stations):** ECMWF IFS 0.25°, ECMWF AIFS 0.25°, ICON global, GEM global, plus Open-Meteo GFS, HRRR and NBM, at fixed leads day1/day2. Coverage is 99.6–99.7% of station-days.
- **Causal set (day2):** bias-corrected d2 daily maxima for IFS/AIFS/GFS/ICON/GEM/NBM. Bias is the per station×model rolling median error over the previous 60 station-days with climate_date <= D−2. Also added: multi-model mean/median/std/range/IQR over d2 + the in-house physical set, spreads (mean−market, IFS−GFS, AIFS−IFS, ICON−IFS, OM-NBM−in-house NBM, std ratio), WN3−multi disagreement, and a Gaussian multi-model bracket probability.
- **Day1 set (upper-bound arm only):** d1 maxima, d2→d1 revisions and revision agreement, d1 spreads, and d1 bracket probability.

| Arm | Feature set |
|---|---|
| `repro_champ` | champion `step2b_arm2_wn3_rev` (reproduction) |
| `phys_disk` | `step2b_arm2`: champion minus all WN3 (in-house physical + obs only) |
| `phys_multi` | `phys_disk` + causal d2 multi-NWP |
| `champ_multi` | champion + causal d2 multi-NWP + WN3-vs-multi disagreement |
| `champ_multi_d1` | `champ_multi` + day1 features (upper bound) |

All arms used the same 21-block rolling 5-head procedure, 3-day embargo, causal ACI and h5 stack as the champion. Every arm produced 139,440 rows covering 2026-03-06..2026-12-18.

Saved-prediction blends and stacks (no retraining):
- `avg_*`: logit-average of the champion with one arm.
- `wf_stack_*`: expanding-window logistic stack on the logits of the saved OOS predictions plus the market logit. Blocks are 14 days starting 2026-04-17, with a 3-day purge. Because of this start date, the stacks have no predictions before Apr 17, so their **full-year PnL is understated**. Judge them on Apr 17–Dec 18.

## Leakage audit (Open-Meteo leads)

Open-Meteo `previous_dayK` at valid time T is the forecast made 24K h before T, i.e. from a run initialized at about T − 24K h.

| Lead | Hourly share with run init after 00Z of D | Station-model-days where the full daily max exceeds the 00Z-causal max | vs 06:00 local entry, publication lag 0/3/4/6 h | Use |
|---|---|---|---|---|
| day0 | 100.0% | n/a (99.66% of days have no causal hour at 00Z) | n/a | **Excluded from all arms** |
| day1 | 21.33% | **1.42%** (mean +0.022 °F) | **0.0% differ at every lag, including 6 h** | Upper-bound arm `champ_multi_d1` only |
| day2 | 0.0% | **0.0%** | n/a | Used in `phys_multi`, `champ_multi`, `champ_multi_d1` |

- The day1 leak at 00Z is concentrated in winter: 4.57% of January days, 5.03% of December days, and 0.3–0.7% of June–August days.
- The causal day2 set is clean for every entry hour.
- Day1 is clean relative to the 06h entry, even with a 6 h publication lag. It is not clean relative to 00Z.
- Caveat: Open-Meteo's lead semantics are documented, not independently verified against model-run timestamps.

Station-day MAE vs the settled CLI high (°F):

| Source | day1 | day2 |
|---|---|---|
| ICON | 2.203 | 2.449 |
| NBM (OM) | 2.274 | 2.553 |
| HRRR | 2.455 | n/a |
| GFS | 2.603 | 2.855 |
| IFS | 2.757 | 3.002 |
| GEM | 2.918 | 3.144 |
| AIFS | 2.946 | 3.128 |

For comparison, the in-house sources score: NBM 1.811, WN3 1.901, HRRR 2.467, GEFS 2.863, AIGFS 4.108. The new global models are individually **worse** than the in-house NBM and WN3. That fits the result that they add no information.

## Probability metrics

Log loss / Brier. "Contested" means 06h+10h with a market price of 20–80¢.

### Full year (Mar 6–Dec 18)

| Model | All hours | 06h | 10h | Contested 06h+10h |
|---|---|---|---|---|
| market | 0.20445 / 0.06450 | 0.29755 / 0.09525 | 0.28316 / 0.09092 | 0.63240 / 0.22086 |
| **champ_frozen** | **0.19502 / 0.06265** | **0.28564 / 0.09230** | **0.27333 / 0.08857** | **0.61933 / 0.21519** |
| repro_champ | 0.19502 / 0.06265 | 0.28564 / 0.09230 | 0.27333 / 0.08857 | 0.61933 / 0.21519 |
| phys_disk | 0.19834 / 0.06353 | 0.29245 / 0.09416 | 0.27782 / 0.08968 | 0.62668 / 0.21828 |
| phys_multi | 0.19841 / 0.06354 | 0.29216 / 0.09406 | 0.27794 / 0.08971 | 0.62649 / 0.21821 |
| champ_multi | 0.19568 / 0.06285 | 0.28626 / 0.09248 | 0.27426 / 0.08886 | 0.62106 / 0.21592 |
| champ_multi_d1 | 0.19551 / 0.06281 | 0.28608 / 0.09243 | 0.27379 / 0.08874 | 0.62073 / 0.21586 |
| avg_champ_physmulti | 0.19578 / 0.06283 | 0.28713 / 0.09268 | 0.27424 / 0.08873 | 0.62064 / 0.21572 |
| avg_champ_physdisk | 0.19579 / 0.06283 | 0.28731 / 0.09274 | 0.27429 / 0.08875 | 0.62085 / 0.21580 |
| avg_champ_champmulti | 0.19516 / 0.06269 | 0.28569 / 0.09231 | 0.27355 / 0.08864 | 0.61978 / 0.21538 |
| wf_stack_* (4 variants, from Apr 17 only) | 0.19231–0.19234 | 0.28400–0.28409 | 0.27099–0.27109 | 0.61879–0.61891 |

The wf_stack rows are scored on Apr 17–Dec 18 only. On that window the champion scores 0.19211 all-hours and 0.61845 contested, so the stacks are **not** better there.

### Apr 17–Dec 18

| Model | All hours | 06h | 10h | Contested 06h+10h |
|---|---|---|---|---|
| market | 0.20147 / 0.06352 | 0.29532 / 0.09452 | 0.28063 / 0.09009 | 0.63157 / 0.22045 |
| **champ_frozen** / repro | **0.19211 / 0.06167** | 0.28370 / 0.09166 | 0.27075 / 0.08771 | **0.61845 / 0.21480** |
| phys_disk | 0.19555 / 0.06258 | 0.29082 / 0.09358 | 0.27518 / 0.08877 | 0.62571 / 0.21786 |
| phys_multi | 0.19535 / 0.06249 | 0.29015 / 0.09333 | 0.27496 / 0.08867 | 0.62460 / 0.21738 |
| champ_multi | 0.19276 / 0.06188 | 0.28427 / 0.09185 | 0.27173 / 0.08800 | 0.62009 / 0.21550 |
| champ_multi_d1 | 0.19269 / 0.06186 | 0.28429 / 0.09185 | 0.27140 / 0.08793 | 0.62016 / 0.21559 |
| avg_champ_physmulti | 0.19297 / 0.06187 | 0.28544 / 0.09209 | 0.27173 / 0.08786 | 0.61971 / 0.21530 |
| avg_champ_physdisk | 0.19307 / 0.06191 | 0.28577 / 0.09221 | 0.27188 / 0.08793 | 0.62029 / 0.21555 |
| avg_champ_champmulti | 0.19229 / 0.06173 | 0.28378 / 0.09170 | 0.27104 / 0.08780 | 0.61895 / 0.21501 |
| wf_stack_champ_physmulti | 0.19232 / 0.06171 | 0.28409 / 0.09175 | 0.27099 / 0.08775 | 0.61879 / 0.21492 |
| wf_stack_champ_champmulti | 0.19233 / 0.06173 | 0.28400 / 0.09173 | 0.27109 / 0.08779 | 0.61891 / 0.21497 |
| wf_stack_champ_physmulti_champmulti | 0.19234 / 0.06173 | 0.28402 / 0.09173 | 0.27106 / 0.08778 | 0.61887 / 0.21496 |
| wf_stack_champ_only (control) | 0.19231 / 0.06171 | 0.28406 / 0.09174 | 0.27102 / 0.08777 | 0.61884 / 0.21494 |

### Oct 1–Dec 18

| Model | All hours | 06h | 10h | Contested 06h+10h |
|---|---|---|---|---|
| market | 0.17297 / 0.05416 | 0.26723 / 0.08575 | 0.25247 / 0.08084 | 0.62337 / 0.21662 |
| **champ_frozen** / repro | **0.16736 / 0.05346** | 0.26103 / 0.08450 | 0.24662 / 0.07987 | 0.61801 / 0.21401 |
| phys_disk | 0.16881 / 0.05380 | 0.26405 / 0.08528 | 0.24853 / 0.08020 | 0.62041 / 0.21523 |
| phys_multi | 0.16870 / 0.05373 | 0.26376 / 0.08518 | 0.24822 / 0.08007 | 0.61969 / 0.21494 |
| champ_multi | 0.16802 / 0.05368 | 0.26205 / 0.08484 | 0.24748 / 0.08017 | 0.62043 / 0.21500 |
| champ_multi_d1 | 0.16782 / 0.05358 | 0.26184 / 0.08470 | 0.24708 / 0.08002 | 0.61941 / 0.21467 |
| avg_champ_physmulti | 0.16747 / 0.05344 | 0.26127 / 0.08453 | 0.24657 / 0.07973 | 0.61721 / 0.21380 |
| avg_champ_physdisk | 0.16754 / 0.05348 | 0.26143 / 0.08459 | 0.24677 / 0.07982 | 0.61763 / 0.21397 |
| avg_champ_champmulti | 0.16758 / 0.05354 | 0.26138 / 0.08463 | 0.24690 / 0.07997 | 0.61894 / 0.21438 |
| wf_stack_champ_physmulti | 0.16750 / 0.05348 | 0.26114 / 0.08452 | 0.24664 / 0.07987 | 0.61803 / 0.21401 |
| wf_stack_champ_champmulti | 0.16756 / 0.05351 | 0.26131 / 0.08457 | 0.24679 / 0.07992 | 0.61853 / 0.21419 |
| wf_stack_champ_physmulti_champmulti | 0.16756 / 0.05350 | 0.26125 / 0.08456 | 0.24673 / 0.07990 | 0.61837 / 0.21414 |
| wf_stack_champ_only (control) | 0.16749 / 0.05348 | 0.26119 / 0.08453 | 0.24671 / 0.07988 | 0.61817 / 0.21405 |

### Dec 1–18

| Model | All hours | 06h | 10h | Contested 06h+10h |
|---|---|---|---|---|
| market | 0.16351 / 0.05117 | 0.26970 / 0.08746 | 0.24700 / 0.07908 | 0.62284 / 0.21644 |
| champ_frozen / repro | 0.15912 / 0.05121 | 0.26586 / 0.08701 | 0.24285 / 0.07893 | 0.62312 / 0.21641 |
| phys_disk | 0.15970 / 0.05108 | 0.26642 / 0.08670 | 0.24361 / 0.07863 | 0.62022 / 0.21478 |
| phys_multi | 0.15989 / 0.05115 | 0.26720 / 0.08701 | 0.24336 / 0.07854 | 0.62014 / 0.21489 |
| champ_multi | 0.15982 / 0.05140 | 0.26702 / 0.08744 | 0.24389 / 0.07923 | 0.62541 / 0.21742 |
| champ_multi_d1 | 0.15968 / 0.05124 | 0.26732 / 0.08729 | 0.24320 / 0.07888 | 0.62318 / 0.21644 |
| avg_champ_physmulti | 0.15911 / 0.05107 | 0.26575 / 0.08678 | 0.24249 / 0.07856 | 0.62034 / 0.21509 |
| avg_champ_physdisk | 0.15904 / 0.05104 | 0.26538 / 0.08663 | 0.24266 / 0.07862 | 0.62043 / 0.21505 |
| avg_champ_champmulti | 0.15940 / 0.05128 | 0.26632 / 0.08718 | 0.24324 / 0.07904 | 0.62400 / 0.21680 |
| wf_stack_champ_physmulti | 0.15918 / 0.05123 | 0.26594 / 0.08700 | 0.24280 / 0.07890 | 0.62294 / 0.21629 |
| wf_stack_champ_champmulti | 0.15925 / 0.05125 | 0.26615 / 0.08710 | 0.24300 / 0.07898 | 0.62355 / 0.21658 |
| wf_stack_champ_physmulti_champmulti | 0.15923 / 0.05125 | 0.26604 / 0.08704 | 0.24288 / 0.07894 | 0.62322 / 0.21642 |
| wf_stack_champ_only (control) | 0.15919 / 0.05123 | 0.26605 / 0.08705 | 0.24292 / 0.07895 | 0.62327 / 0.21646 |

In Dec 1–18 the champion's contested log loss (0.62312) is **worse than the market's** (0.62284). The physical arms and the phys blends are slightly better than the market on contested rows in that window, but the differences are within noise at n = 1,484 contested rows.

## Simulated trading

Setup: $5k fixed bankroll, ¼-Kelly, morning entries at 06h+10h with edge >= 8¢, Kalshi taker fee, and the 3-day WS L2 slippage curves at 1.0× and 1.5×. PnL is in $/day. "Δ" is the paired daily difference vs `champ_frozen`, with a date-cluster bootstrap 95% CI. "DD" is the true max drawdown in % of peak bankroll. All of this is simulated; live capital was $0.

### Full year (Mar 6–Dec 18, 288 days)

| Model | $/day 1.0× | Total 1.0× | Δ 1.0× [95% CI] | DD 1.0× | $/day 1.5× | Δ 1.5× [95% CI] | DD 1.5× |
|---|---|---|---|---|---|---|---|
| **champ_frozen** / repro | **133.81** | 38,537 | — | 11.70 | 106.92 | — | 11.96 |
| phys_disk | 25.42 | 7,320 | −108.39 [−139.85, −77.48] | 17.01 | 17.07 | −89.85 [−117.29, −62.62] | 19.99 |
| phys_multi | 22.50 | 6,480 | −111.31 [−142.23, −81.11] | 18.39 | 16.18 | −90.74 [−118.51, −63.49] | 15.08 |
| champ_multi | 102.00 | 29,375 | −31.81 [−49.10, −13.85] | 14.91 | 87.91 | −19.01 [−33.52, −4.02] | 10.05 |
| champ_multi_d1 | 103.62 | 29,843 | −30.19 [−47.83, −12.45] | 12.93 | 87.74 | −19.18 [−34.80, −3.61] | 14.63 |
| avg_champ_physmulti | 84.56 | 24,352 | −49.25 [−70.73, −28.22] | 8.17 | 65.32 | −41.60 [−60.61, −23.48] | 8.68 |
| avg_champ_physdisk | 79.85 | 22,998 | −53.96 [−76.00, −32.56] | 8.92 | 60.61 | −46.31 [−65.79, −27.64] | 10.34 |
| avg_champ_champmulti | 121.10 | 34,877 | −12.71 [−23.21, −1.89] | 9.85 | 100.30 | −6.62 [−14.61, +2.15] | 10.28 |
| wf_stack_champ_physmulti* | 109.65 | 31,580 | −24.16 [−43.80, −5.80] | 11.53 | 85.83 | −21.09 [−38.31, −4.55] | 12.97 |
| wf_stack_champ_champmulti* | 106.58 | 30,696 | −27.23 [−46.50, −8.57] | 12.02 | 85.08 | −21.83 [−39.20, −4.84] | 12.64 |
| wf_stack_champ_physmulti_champmulti* | 105.33 | 30,334 | −28.48 [−47.83, −9.78] | 11.92 | 84.08 | −22.84 [−40.02, −5.73] | 12.76 |
| wf_stack_champ_only* (control) | 110.68 | 31,875 | −23.13 [−42.25, −4.96] | 10.87 | 86.14 | −20.77 [−37.93, −4.39] | 12.18 |

\*No stack predictions before Apr 17, so the full-year figures are understated. Use the Apr 17–Dec 18 table for the stacks.

### Apr 17–Dec 18 (246 days)

| Model | $/day 1.0× | Total 1.0× | Δ 1.0× [95% CI] | DD 1.0× | $/day 1.5× | Δ 1.5× [95% CI] | DD 1.5× |
|---|---|---|---|---|---|---|---|
| **champ_frozen** / repro | **140.06** | 34,455 | — | 10.17 | 110.15 | — | 11.47 |
| phys_disk | 21.36 | 5,255 | −118.70 [−151.95, −86.92] | 22.63 | 14.55 | −95.60 [−123.86, −68.27] | 22.58 |
| phys_multi | 25.36 | 6,237 | −114.71 [−147.96, −82.12] | 19.10 | 17.44 | −92.71 [−121.36, −64.16] | 16.04 |
| champ_multi | 102.24 | 25,150 | −37.83 [−56.74, −18.87] | 13.85 | 86.23 | −23.93 [−39.77, −8.32] | 11.02 |
| champ_multi_d1 | 102.69 | 25,261 | −37.37 [−55.97, −18.55] | 12.70 | 85.88 | −24.27 [−40.44, −8.33] | 10.32 |
| avg_champ_physmulti | 77.81 | 19,142 | −62.25 [−84.98, −40.79] | 12.80 | 60.05 | −50.11 [−69.53, −32.16] | 12.77 |
| avg_champ_physdisk | 72.00 | 17,712 | −68.06 [−90.93, −46.10] | 13.47 | 52.91 | −57.24 [−76.97, −38.47] | 15.85 |
| avg_champ_champmulti | 123.28 | 30,328 | −16.78 [−28.57, −4.87] | 12.50 | 99.32 | −10.83 [−19.91, −1.66] | 10.87 |
| wf_stack_champ_physmulti | 128.38 | 31,580 | −11.69 [−23.65, −0.61] | 11.53 | 100.48 | −9.67 [−18.48, −1.39] | 12.97 |
| wf_stack_champ_champmulti | 124.78 | 30,696 | −15.28 [−27.72, −3.48] | 12.02 | 99.61 | −10.54 [−19.94, −1.22] | 12.64 |
| wf_stack_champ_physmulti_champmulti | 123.31 | 30,334 | −16.75 [−29.15, −4.90] | 11.92 | 98.43 | −11.72 [−20.62, −2.89] | 12.76 |
| wf_stack_champ_only (control) | 129.58 | 31,875 | −10.49 [−21.80, +0.21] | 10.87 | 100.85 | −9.30 [−17.62, −1.57] | 12.18 |

### Oct 1–Dec 18 (79 days)

| Model | $/day 1.0× | Total 1.0× | Δ 1.0× [95% CI] | DD 1.0× | $/day 1.5× | Δ 1.5× [95% CI] | DD 1.5× |
|---|---|---|---|---|---|---|---|
| **champ_frozen** / repro | **82.41** | 6,510 | — | 13.57 | 51.21 | — | 13.37 |
| phys_disk | 9.00 | 711 | −73.41 [−129.60, −15.70] | 11.67 | 6.12 | −45.09 [−92.79, +4.03] | 9.36 |
| phys_multi | 16.01 | 1,265 | −66.40 [−123.89, −5.57] | 7.84 | 10.01 | −41.20 [−89.86, +9.05] | 6.76 |
| champ_multi | 38.54 | 3,045 | −43.87 [−80.52, −7.71] | 19.88 | 24.93 | −26.28 [−55.62, +3.29] | 18.00 |
| champ_multi_d1 | 34.84 | 2,753 | −47.57 [−80.15, −13.27] | 14.38 | 21.86 | −29.35 [−56.14, −1.37] | 16.06 |
| avg_champ_physmulti | 26.10 | 2,062 | −56.31 [−97.59, −13.99] | 8.86 | 18.30 | −32.92 [−66.81, +1.31] | 7.84 |
| avg_champ_physdisk | 23.33 | 1,843 | −59.08 [−102.44, −15.14] | 11.94 | 15.57 | −35.64 [−69.99, −0.09] | 9.57 |
| avg_champ_champmulti | 69.46 | 5,488 | −12.95 [−34.81, +8.25] | 12.12 | 39.52 | −11.70 [−28.99, +5.20] | 14.74 |
| wf_stack_champ_physmulti | 82.17 | 6,491 | −0.24 [−13.85, +12.94] | 12.43 | 53.21 | +2.00 [−8.44, +12.64] | 13.38 |
| wf_stack_champ_champmulti | 76.20 | 6,020 | −6.21 [−23.02, +10.46] | 14.34 | 54.51 | +3.29 [−10.49, +17.77] | 12.44 |
| wf_stack_champ_physmulti_champmulti | 73.15 | 5,779 | −9.25 [−25.96, +7.69] | 12.70 | 49.32 | −1.89 [−15.18, +11.67] | 12.90 |
| wf_stack_champ_only (control) | 83.31 | 6,582 | +0.90 [−14.02, +15.17] | 12.42 | 55.88 | +4.67 [−6.61, +15.86] | 13.17 |

### Dec 1–18 (18 days)

| Model | $/day 1.0× | Total 1.0× | Δ 1.0× [95% CI] | DD 1.0× | $/day 1.5× | Δ 1.5× [95% CI] | DD 1.5× |
|---|---|---|---|---|---|---|---|
| champ_frozen / repro | 27.42 | 494 | — | 11.16 | 13.23 | — | 12.11 |
| phys_disk | 19.74 | 355 | −7.68 [−126.92, +115.12] | 6.47 | 15.59 | +2.36 [−94.02, +104.01] | 4.42 |
| phys_multi | −0.01 | 0 | −27.42 [−145.49, +101.46] | 6.50 | −0.66 | −13.89 [−107.01, +90.13] | 4.59 |
| champ_multi | −15.58 | −280 | −42.99 [−123.95, +37.83] | 12.90 | −12.82 | −26.05 [−87.44, +37.69] | 12.15 |
| champ_multi_d1 | −28.36 | −510 | −55.77 [−130.29, +18.58] | 13.14 | −25.55 | −38.78 [−94.29, +17.48] | 10.22 |
| avg_champ_physmulti | 5.67 | 102 | −21.75 [−103.83, +58.37] | 4.37 | 0.04 | −13.19 [−83.27, +55.98] | 3.91 |
| avg_champ_physdisk | 9.18 | 165 | −18.24 [−95.88, +57.85] | 5.81 | 3.75 | −9.49 [−79.20, +58.92] | 4.19 |
| avg_champ_champmulti | 47.67 | 858 | +20.25 [−9.94, +50.98] | 9.65 | 16.52 | +3.29 [−20.90, +27.75] | 10.21 |
| wf_stack_champ_physmulti | 40.09 | 722 | +12.67 [+1.20, +26.05] | 9.43 | 22.63 | +9.40 [+2.27, +17.15] | 10.97 |
| wf_stack_champ_champmulti | 29.67 | 534 | +2.25 [−14.59, +18.66] | 10.74 | 13.27 | +0.04 [−8.84, +9.35] | 12.24 |
| wf_stack_champ_physmulti_champmulti | 32.36 | 582 | +4.94 [−5.76, +15.63] | 10.25 | 17.82 | +4.59 [−2.51, +12.31] | 11.44 |
| wf_stack_champ_only (control) | 37.29 | 671 | +9.88 [−3.16, +23.50] | 9.59 | 21.27 | +8.04 [+1.73, +15.54] | 12.32 |

Eighteen days cannot separate these models. The champion's Dec 1–18 profit is concentrated: the top city is 67.6% of it.

## Ablation: physical-only vs WN3 + NWP

| Comparison (1.0×) | Full year Δ$/day [CI] | Apr 17–Dec 18 | Oct–Dec | Dec 1–18 | Full-year Δ log loss, 06h+10h [CI] |
|---|---|---|---|---|---|
| phys_disk − repro_champ (value of WN3 on top of in-house physical) | −108.39 [−139.85, −77.48] | −118.70 [−151.95, −86.92] | −73.41 [−129.60, −15.70] | −7.68 [−126.92, +115.12] | +0.00564 [+0.00421, +0.00700] |
| phys_multi − repro_champ | −111.31 [−142.23, −81.11] | −114.71 [−147.96, −82.12] | −66.40 [−123.89, −5.57] | −27.42 [−145.49, +101.46] | +0.00555 [+0.00413, +0.00692] |
| phys_multi − phys_disk (value of OM multi-NWP without WN3) | −2.91 [−17.00, +10.53] | +3.99 [−8.76, +17.54] | +7.01 [−13.52, +27.42] | −19.74 [−55.83, +15.92] | −0.00009 [−0.00061, +0.00042] |
| champ_multi − repro_champ (value of OM multi-NWP on top of WN3) | −31.81 [−49.10, −13.85] | −37.83 [−56.74, −18.87] | −43.87 [−80.52, −7.71] | −42.99 [−123.95, +37.83] | +0.00078 [+0.00031, +0.00126] |
| champ_multi_d1 − champ_multi (value of day1) | +1.62 [−14.10, +16.97] | +0.45 [−17.79, +18.82] | −3.70 [−39.67, +33.46] | −12.78 [−90.36, +64.77] | −0.00033 [−0.00078, +0.00013] |

Reading:
1. **WN3 carries the edge.** Removing it costs about 80% of the champion's simulated PnL (−$108/day on the full year) and +0.0056 log loss.
2. **The Open-Meteo multi-NWP set is redundant without WN3.** It does not improve the physical-only model in any window (all CIs span 0). On Apr 17–Dec 18 its log loss did improve slightly: −0.00044 [−0.00086, −0.00005]. That gain did not turn into PnL.
3. **On top of WN3 it is actively harmful.** It is significantly worse on the full year, Apr 17–Dec 18 and Oct–Dec. The likely cause is that the champion already contains NBM, HRRR, GEFS, LAMP, MOS, NBS, NBE, AIGFS and the consensus. The extra, individually less accurate global models (d2 MAE 2.45–3.14 °F) add noise and about 20 more features, which dilutes the trees.
4. Blending the physical model into the champion lowers drawdown (8.17% vs 11.70% on the full year) but cuts PnL by about $49/day. That is a worse risk-adjusted trade, not an edge.

## Caveats

- **Dev-set reuse.** These are <= Dec 18 dev dates that have been used for many earlier iterations. The absolute PnL levels are optimistic for every arm. The paired deltas are more trustworthy than the levels, and they are negative.
- **Walk-forward stacks start on Apr 17**, so their full-year numbers are not comparable. They were judged on Apr 17–Dec 18.
- **Multiple comparisons.** About 12 models × 4 windows × 2 slippage levels were examined. The one significant positive (wf_stack_champ_physmulti, Dec 1–18) is matched by the champion-only control and would not survive a multiplicity correction.
- **Slippage curves** come from 3 days of WS L2 tape and are applied to the whole year. They are a proxy for historical depth.
- The day1 lead is clean vs the 06h entry but not vs 00Z. It was kept as an upper bound only, and even so it did not help.
- Open-Meteo lead semantics and publication timing come from its documentation. They were not checked against archived run timestamps.

## Unanswered questions

- Why does adding features hurt `champ_multi`? Is it dilution from extra features, or a genuine regime effect? A feature-importance or permutation check on the added columns would tell us, but it would not change the GO/NO-GO.
- Does the champion's edge decay in December for structural reasons? In Dec 1–18 the champion's contested log loss is worse than the market's, and its PnL is concentrated in one city. This matters more than multi-NWP.
- Would a genuinely fresher physical source help, such as same-day 00Z/06Z ECMWF or ICON runs pulled with real availability timestamps? Day2 leads are stale by construction, and day1 did not help.

## Next steps

1. Close Track 1 as NO-GO. Keep `d0_00z_rev` as the champion. Do not add Open-Meteo multi-NWP features.
2. Do not spend more compute on multi-NWP fusion variants (more leads, more blends) unless a new source is demonstrably fresher and more accurate than the in-house NBM.
3. Prioritize diagnosing the December weakness of the champion on dev data (<= Dec 18), and keep the post-Dec-18 holdout sealed.
4. The $0 live-capital gate and the `src/`/daemon freeze stay in place.
