# Track 3: KXHIGH cross-bracket joint structure and spatial cluster structure

Written 2026-12-24 (ET). 100% offline: $0 BigQuery, zero network calls, $0 live capital.
Only rows with climate_date <= 2026-12-18 were read (predicate pushdown plus an assert). Holdout rows read: 0.
No src/ edits, no daemon touched. Script: research/track3_bracket_spatial_structure.py
(OMP_NUM_THREADS=1 nice -n 10). Outputs are gitignored under data/track3_structure/ (about 61 MB, mostly a
rebuildable joined parquet).

## Data and benchmark reproduction

- Locked dev OOS predictions: data/train_wn3_d0_00z_preds.parquet, 139,440 rows, 2026-03-06..2026-12-18,
  column d0_rev_h5_stack (non-null from 2026-03-20). The "185k-row" figure is the union of the four feature
  frames (187,680 rows including 2025 dates); bracket metadata (strike type, rank, overround, market mean)
  was joined from those frames, and every prediction row matched.
- Cost model: data/sim_l2_book_walk_3day.json with the locked harness logic from
  research/eval_holdout_d0_rev.py (fixed $5k, quarter-Kelly, 5% city / 25% day caps, 3c buffer, >= 8c tier,
  06h+10h, first signal per market).
- Reproduction: Oct 1 - Dec 18 $82.41/d at 1.0x and $51.21/d at 1.5x. Dec 1-18 $27.42 / $13.23.
  Full year (Mar 6 - Dec 18) $133.81 / $106.92. All exact.
- Drawdown definition note: the locked harness reports max_drawdown_pct as the percentage drawdown at the
  largest DOLLAR drawdown. On Oct-Dec 1.0x that is 8.52%. The true maximum percentage drawdown on the same
  path is 13.57% (1.5x: 13.37% vs 10.33%). This report uses the true max percentage drawdown everywhere;
  the locked-definition value is also stored in the JSON.
- Meta-model evaluation window: expanding 14-day blocks starting 2026-04-17 (so each block has at least
  4 weeks of d0_rev OOS history), training on climate_date <= block_start - 3 days. Windows:
  full_oos = Apr 17 - Dec 18 (baseline $140.06/d at 1.0x, $110.15/d at 1.5x), oct_dec, dec1_18.
  Every variant is compared with the baseline on the same window.

## Part A: cross-bracket joint distribution and structural mispricing

### A1. Coherence audit (23,240 city-day-hour snapshots, 6 brackets each)

| hour | sum raw mids mean / median | share sum mids > 1 | median sum asks / sum bids | sum asks < 1 | sum bids > 1 | profitable baskets after taker fees |
|---|---|---|---|---|---|---|
| 06h | 1.031 / 1.020 | 66.8% | 1.07 / 0.96 | 187 | 868 | 0 |
| 10h | 1.028 / 1.020 | 68.8% | 1.07 / 0.97 | 121 | 691 | 2 (total $0.02 per basket unit) |
| 14h | 1.025 / 1.020 | 71.7% | 1.08 / 0.96 | 63 | 344 | 1 (total $0.03) |
| 17h | 1.023 / 1.020 | 89.5% | 1.05 / 0.99 | 7 | 60 | 0 |

The normalized p_market sums to exactly 1 by construction, but raw mids carry about a 2-3% overround.
Gross ask/bid violations exist (378 ask-side, 1,963 bid-side), but taker fees wipe out all but 3 of them,
and those 3 earn 3c or less per basket. There is no usable structural arbitrage at the touch.
Depth was not checked, because the fee-adjusted touch prices already rule it out.

Unimodality: market raw mids are multimodal (2+ peaks) in 13.9% of 06h and 17.6% of 10h city-days.
The model is multimodal in 6.2% / 10.5%. Most market multimodality is 1c quote granularity in thin wings.

Wing vs center (mid minus realized frequency, 95% date-block CI):

| rank | 06h | 10h |
|---|---|---|
| 1 (lower tail) | -0.02c [-0.69, +0.68] | -0.32c [-0.93, +0.31] |
| 2 | +0.64c [-0.32, +1.59] | +0.29c [-0.66, +1.24] |
| 3 (modal) | +1.64c [+0.44, +2.83] | +1.97c [+0.86, +3.07] |
| 4 | +0.43c [-0.50, +1.36] | +0.69c [-0.19, +1.60] |
| 5 | -0.39c [-1.14, +0.31] | -0.44c [-1.12, +0.21] |
| 6 (upper tail) | +0.85c [+0.34, +1.39] | +0.63c [+0.20, +1.10] |

The modal bracket is overpriced by about 1.6-2.0c and the upper tail by about 0.6-0.9c, but spreads
(median 1-2c, wider in wings) plus fees absorb this. By price bucket (morning, two-sided), longshots
(mid <= 20c) realize below their mid, and favorites (>= 65c) realize above it. But buying NO on longshots
still loses 0.9-1.6c per contract after the spread and fee, and buying YES on favorites earns only
about +1.8c in the 80-100c bucket (509 rows), which is outside the tradable 20-80c universe.

### A2. Joint calibration of the full city-day bracket vector

The model's vector already sums to 1 across each city-day's 6 brackets, so "normalizing" changes nothing.
Four expanding-window recalibrations were fit on event-level multiclass log loss:

- temp_model: temperature scaling of the model vector.
- logpool: softmax(a log p_model + b log p_market).
- rank_cal: temperature plus 5 bracket-rank offsets.
- logpool_rank: log-pool plus rank offsets.

Delta log loss vs d0_rev (positive = worse), 06h+10h:

| variant | full_oos all rows | oct_dec all rows | oct_dec 20-80c | oct_dec multiclass |
|---|---|---|---|---|
| temp_model | +0.00006 [-0.00005, +0.00017] | +0.00007 | +0.00007 [-0.00024, +0.00039] | +0.00032 |
| logpool | +0.00030 [+0.00010, +0.00054] | +0.00016 | +0.00028 [-0.00008, +0.00063] | +0.00061 |
| rank_cal | +0.00051 [-0.00019, +0.00114] | +0.00131 [+0.00056, +0.00208] | +0.00345 [+0.00146, +0.00560] | +0.00459 |
| logpool_rank | +0.00041 [-0.00021, +0.00100] | +0.00080 [+0.00013, +0.00150] | +0.00225 [+0.00055, +0.00416] | +0.00264 |

Fitted temperatures stay within 0.97-1.07, and the log-pool market weight b drifts from about +0.30 in
April to about -0.01..-0.06 in Oct-Dec. The market adds nothing on top of the stack.

Economics ($/day, $5k, 3-day L2 curves):

| variant | full_oos 1.0x / 1.5x | oct_dec 1.0x / 1.5x | dec1_18 1.0x / 1.5x | oct_dec paired diff vs base 1.0x [CI] |
|---|---|---|---|---|
| baseline d0_rev | 140.06 / 110.15 | 82.41 / 51.21 | 27.42 / 13.23 | - |
| temp_model | 137.21 / 108.04 | 77.18 / 50.46 | 37.12 / 20.21 | -5.22 [-21.55, +9.55] |
| logpool | 128.88 / 101.63 | 84.45 / 56.88 | 37.66 / 19.39 | +2.05 [-14.57, +16.47] |
| rank_cal | 137.42 / 115.19 | 42.01 / 32.98 | 1.30 / 4.65 | -40.40 [-76.85, -8.03] |
| logpool_rank | 133.77 / 112.85 | 61.13 / 43.29 | 4.79 / 6.60 | -21.28 [-54.64, +8.89] |

The logpool variant is the only one above baseline on Oct-Dec and Dec 1-18. It is below baseline on the
full OOS window (-11.18/d [-22.63, -1.19] at 1.0x), its Oct-Dec CI crosses zero, and it does not improve
log loss. Treat it as noise, not an upgrade.

### A3. Relative-value, basket and overround-conditioned selection (baseline probabilities)

| rule | full_oos 1.0x / 1.5x | oct_dec 1.0x / 1.5x | dec1_18 1.0x / 1.5x | oct_dec max DD 1.0x |
|---|---|---|---|---|
| baseline (all >= 8c signals) | 140.06 / 110.15 | 82.41 / 51.21 | 27.42 / 13.23 | 13.57% |
| rv1: only most under- and most over-priced bracket per city-hour | 137.79 / 109.01 | 82.07 / 50.99 | 27.42 / 13.23 | 13.57% |
| rv2: only city-hours with both a YES and a NO signal (pair) | 98.64 / 79.96 | 66.49 / 48.82 | 17.24 / 16.22 | 12.71% |
| rv3: YES signal plus complement NO on most overpriced other bracket | 140.06 / 110.15 | 82.41 / 51.21 | 27.42 / 13.23 | 13.57% |
| rv4: high-overround city-hours NO only, low-overround YES only | 102.69 / 80.29 | 64.24 / 45.73 | 4.52 / 6.18 | 6.17% |
| rv5: drop YES signals in high-overround city-hours | 120.56 / 95.04 | 68.34 / 46.92 | 5.40 / 4.60 | 11.62% |

- rv1 changes almost nothing, because a city-hour rarely has more than 2 qualifying brackets.
- rv3's complement legs all have |edge| < 8c, so the locked >= 8c tier never fills them. Their 1-lot PnL
  averages only +0.76c per contract (688 legs).
- rv2 has higher per-contract EV (Oct-Dec 9.09c vs 5.57c) but half the trades, so $/day falls.
- rv4/rv5: the in-sample pattern (NO trades in high-overround events +12.7c, YES +5.8c) does not survive
  as a filter. Both cut $/day, and both turn Dec 1-18 down to about $5/d.

Part A verdict: NO-GO. No cross-bracket lever beats single-bracket independent selection.

## Part B: spatial clusters

Clusters: Northeast KNYC/KEWR/KPHL/KBOS/KDCA/KTTN; Texas/South-Central KDFW/KAUS/KSAT/KHOU/KOKC;
West Coast KLAX/KSAN/KSFO/KSEA; Midwest KMDW/KMSP/KSDF; Southeast KATL/KMIA/KMSY; Inland West KDEN/KLAS/KPHX.

### B1. Same-day error correlation (realized high proxy minus forecast or market mean, 06h)

| quantity | mean within-cluster corr | mean cross-cluster corr | Northeast | Texas | West | Midwest | Southeast | Inland West |
|---|---|---|---|---|---|---|---|---|
| WN3 00Z error | 0.185 | 0.041 | 0.275 | 0.186 | 0.051 | 0.213 | 0.042 | 0.112 |
| market-mean error | 0.102 | -0.007 | 0.155 | 0.109 | 0.037 | 0.098 | 0.027 | 0.026 |
| WN3 revision d0-d1 | 0.318 | 0.054 | 0.521 | 0.281 | 0.235 | 0.100 | 0.003 | 0.130 |

Neighboring stations share forecast revisions and WN3 errors, but the market has already absorbed most of
that: market-mean errors are only weakly correlated. Pairs: KAUS/KSAT 0.45, KNYC/KEWR 0.36, KNYC/KPHL 0.23
(market error). Station daily 1-lot PnL of baseline trades: within-cluster -0.004, across +0.011.

### B2. Cross-station spatial features (strictly causal)

Features per station snapshot at 06h/10h:
- Cluster and 4-nearest-neighbor means of the WN3 d0-d1 revision. These are known everywhere by 03:30 ET.
- Neighbor market-vs-WN3 discrepancy, using only neighbor snapshots with as_of_ts <= the target as_of_ts.
- Cluster market mean minus own market mean.
- Regional synoptic shock: the mean absolute revision and the mean signed revision across stations.

Causality matters here: local 06h is 10:00-14:00 UTC depending on the time zone, so using neighbors'
same-local-hour markets would leak future prices for eastern cities (about 7 of 19 neighbor books per
target are later in UTC). At 06h only 12.4 of about 19.8 other stations have a same-day snapshot at or
before the target time; at 10h it is 19.7.

Expanding-window LightGBM meta-models on the logit scale, renormalized per city-hour:
- meta_ctrl: model logit, market logit, their difference, rank, hour, own revision, own discrepancy.
- meta_spatial: meta_ctrl plus all spatial features.
- meta_spatial_fcst_only: meta_ctrl plus the revision and shock features only.

| model | full_oos dLL vs base (all rows) | oct_dec dLL vs base | oct_dec $/d 1.0x / 1.5x | dec1_18 $/d 1.0x / 1.5x |
|---|---|---|---|---|
| baseline d0_rev | 0 | 0 | 82.41 / 51.21 | 27.42 / 13.23 |
| meta_ctrl | +0.00264 [+0.00163, +0.00362] | +0.00144 [+0.00041, +0.00243] | 68.49 / 38.67 | 35.05 / -2.70 |
| meta_spatial | +0.00267 [+0.00164, +0.00376] | +0.00054 [-0.00039, +0.00150] | 73.98 / 63.10 | 28.17 / 19.34 |
| meta_spatial_fcst_only | +0.00271 [+0.00172, +0.00375] | +0.00096 [+0.00002, +0.00191] | 57.31 / 40.72 | 40.07 / 15.39 |

Spatial minus control dLL: full_oos +0.00004 [-0.00045, +0.00058]; oct_dec -0.00090 [-0.00149, -0.00030];
dec1_18 -0.00025 [-0.00103, +0.00076]. Spatial features give a small Oct-Dec log-loss gain over the
control meta-model, but every meta-model is worse than the untouched d0_rev stack. On $/day, meta_spatial
reaches 63.10 at 1.5x on Oct-Dec vs 51.21, but the paired CI is [-23.22, +46.03], and it loses at 1.0x
(-8.42 [-42.51, +24.02]). All meta-model $/day CIs are wide and overlap the baseline.

### B3. Portfolio sizing ($5k fixed, same trades as baseline)

| sizing | full_oos 1.0x ($/d, DD, Sharpe) | oct_dec 1.0x | oct_dec 1.5x | dec1_18 1.0x / 1.5x |
|---|---|---|---|---|
| baseline quarter-Kelly, independent | 140.06, 10.17%, 9.93 | 82.41, 13.57%, 5.98 | 51.21, 13.37%, 4.38 | 27.42 / 13.23 |
| joint Kelly across a city-day's brackets | 132.67, 8.18%, 10.02 | 72.56, 9.75%, 5.82 | 48.52, 9.53%, 4.54 | 32.75 / 18.85 |
| cluster cap 10% | 139.82, 10.33%, 10.03 | 83.57, 13.38%, 6.24 | 53.32, 13.31%, 4.65 | 21.56 / 13.23 |
| cluster cap 7.5% | 137.59, 10.57%, 10.05 | 84.42, 13.98%, 6.41 | 57.19, 12.81%, 5.06 | 25.44 / 11.30 |
| cov-scaled Kelly (market-error corr, expanding) | 140.05, 10.17%, 9.93 | 82.37, 13.57%, 5.98 | 51.21, 13.37%, 4.38 | 27.42 / 13.23 |
| cluster share: 2nd+ city in a cluster capped at 2.5% | 133.47, 9.62%, 9.73 | 81.87, 13.40%, 6.13 | 54.60, 12.65%, 4.79 | 20.86 / 10.80 |
| cluster proportional 1/sqrt(1+n_same_cluster) | 139.87, 10.17%, 9.92 | 82.08, 13.55%, 5.97 | 51.17, 13.37%, 4.38 | 27.07 / 13.23 |

Paired oct_dec differences vs baseline at 1.0x: cluster cap 10% +1.16 [-5.25, +8.22]; cluster cap 7.5%
+2.01 [-12.32, +16.96]; joint event Kelly -9.85 [-30.39, +10.73]; cov-scaled -0.04 [-0.10, 0.00].

Why covariance scaling does nothing: the scale factor has median 0.85, but order size is set by the
L2 depth/edge limit (the 3c buffer) and the 5% city / 25% day caps. Kelly binds for only about 45% of
orders. Raising the Kelly fraction from 0.25 to 0.375, 0.5 or 0.75 leaves the baseline exactly unchanged
($82.41/d), so there is no unused Kelly headroom for correlation-aware sizing to unlock.

Joint event Kelly is the one sizing change with a real risk effect: oct_dec max DD falls from 13.57% to
9.75%, and Dec 1-18 improves to $32.75 / $18.85. But oct_dec $/day drops by about $10, and at Kelly
fraction 0.75 it only recovers to $77.11/d (DD 9.21%). It does not unlock higher PnL.

Part B verdict: NO-GO for spatial features and for covariance-aware or cluster sizing as a PnL lever.
Joint within-event Kelly is a drawdown-reduction option only.

## Summary (6 items)

1. Test completed: offline cross-bracket coherence, joint calibration, relative-value/basket/overround
   rules, causal spatial neighbor features, same-day error correlations, and covariance/cluster/joint
   Kelly sizing on locked KXHIGH dev <= 2026-12-18, with the 3-day L2 curves. The baseline reproduces exactly.
2. What it tested: whether trading all 6 brackets of a city-day jointly, or using correlated neighboring
   stations, beats single-bracket d0_00z_rev selection and independent quarter-Kelly.
3. Results: no fee-surviving basket arbitrage (3 baskets total, <= 3c each). Modal bracket overpriced
   by about 1.6-2.0c at the mid, which is inside the spread and fees. No joint calibration, relative-value,
   pair or overround rule beats baseline $/day out-of-sample. Spatial meta-models are worse on log loss
   than d0_rev. Market-error correlation within clusters is about 0.10. Covariance/cluster sizing is
   within noise of baseline. Joint event Kelly cuts DD (13.57% to 9.75%) for about $10/d less.
4. Capital and profitability: $0 live capital, $0 BigQuery. Simulated $5k: best non-baseline oct_dec
   cells are logpool calibration $84.45 / $56.88 per day and cluster cap 7.5% $84.42 / $57.19 per day,
   both with paired CIs crossing zero, and both weaker on Dec 1-18 or full OOS.
5. Unanswered: whether logpool or cluster caps help on the unseen Dec 19-25 holdout (not touched);
   L2 depth for basket legs (irrelevant, since no basket survived fees); spatial features inside the
   base heads rather than as a post-hoc meta-model (low priority given the control comparison).
6. Left / next: keep the locked d0_00z_rev policy and sizing unchanged for Saturday's holdout. Do not add
   Track 3 levers to it. Optionally record joint-event Kelly as a lower-drawdown sizing alternative.
