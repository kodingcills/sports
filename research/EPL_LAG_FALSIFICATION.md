# Pregame EPL Sportsbook-Consensus Lag Falsification (KXEPLGAME vs Betfair Exchange / market average)

Date: Dec 25, 2026 (ET). Cost: $0 BigQuery, $0 live capital, 0 orders. `src/` and live daemons untouched.
Script: `research/epl_lag_falsification.py` (scores cached public data in `data/sportsbook_lag/` and `data/epl_lag/`, not committed).

## Verdict: NO-GO for pregame EPL match odds (`KXEPLGAME`).

Kalshi EPL prices do not lag the sportsbook consensus. Against the opening odds, which are the causal control
at T-2h, T-30m and T-5m, the de-vigged book never beats the Kalshi mid on log loss or Brier with a CI that
excludes zero. Taker trades against the opening line lose money at T-2h and T-30m, and at T-5m they are
indistinguishable from zero.

The closing odds are an upper bound because they are observed after the decision time. Even with that
advantage they do not beat Kalshi. By T-5m the Betfair Exchange close and the Kalshi mid are the same price:
median gap 0.36c, and 0 of 213 contracts differ by more than 3c.

The gap to the opening line grows as kickoff approaches (Betfair median 0.41c at T-24h, 1.08c at T-5m).
That is the market updating after the opening odds were collected. It is not Kalshi lagging.

## Alignment and settlement parity

| Item | Result |
|---|---|
| Settled live-tier `KXEPLGAME` events, Nov 2 - Dec 21, 2026 | 71 events, 213 contracts (home / draw / away) |
| Matched to football-data `E0.csv` 2026-27 | 71/71 (100%) |
| Settlement parity (Kalshi YES contract = E0 full-time result) | 71/71 agree |
| Outcomes | Home 33, Draw 22, Away 16 |
| Kickoff | E0 `Date` + `Time` as Europe/London. UK is on GMT in Nov-Dec, so London time = UTC |
| Kalshi close_time minus kickoff | 1.85h to 2.12h (consistent with scheduled kickoff; no kickoff is off by an hour) |
| Kalshi expected_expiration_time minus kickoff | 3.00h for 70/71 events (one event 1.42h); not used as kickoff |
| Missing Kalshi quotes | 0 at every horizon |
| Quote age (decision time minus candle end) | T-24h median 0, max 35 min (60-min candles); T-2h max 6 min; T-30m max 2 min; T-5m max 0 |
| Lookahead check | Every quote has `end_period_ts <= kickoff - h < kickoff` (asserted per row) |

Candles: T-2h, T-30m and T-5m come from 1-minute candles over [kickoff-2h20m, kickoff-4m]. T-24h comes from
60-minute candles around kickoff-24h, which the task allows for T-24h.

## Opening-odds timing caveat

football-data says: "Betting odds for weekend games are collected Friday afternoons, and on Tuesday afternoons
for midweek games." Treating afternoon as 12:00-18:00 UK:

- At T-2h and later, the opening odds were collected before the decision for all 71 matches, even at the late
  edge of the afternoon. The Friday (2) and Tuesday (1) evening kickoffs are exactly 2.0h after 18:00, so they
  sit on the boundary at T-2h. They are safely before T-30m.
- At T-24h the opening odds are **not** reliably causal. Only 39/71 matches have the late edge of collection
  before T-24h. Most Saturday kickoffs are collected Friday afternoon, 18.5-26h before kickoff. So the T-24h
  opening comparison can contain lookahead, and it is not used for the verdict.

Closing odds are collected at kickoff, after every decision horizon. They are an upper bound on the book.

## De-vig

Multiplicative normalization is primary. The power method (find k such that sum p_i^k = 1 over home/draw/away)
is the sensitivity check. Mean overround: Betfair Exchange open 0.67%, close 0.54%; market average open 6.49%,
close 6.12%.

## Discrepancy |p_book - Kalshi mid|, multiplicative de-vig, 213 contracts

| Book | Horizon | median | p75 | p90 | max | >2.1c | >3c | >5c |
|---|---|---|---|---|---|---|---|---|
| Betfair open | T-24h | 0.41c | 0.74c | 1.23c | 2.93c | 1.9% | 0.0% | 0.0% |
| Betfair open | T-2h | 0.63c | 1.28c | 1.98c | 3.73c | 8.9% | 2.8% | 0.0% |
| Betfair open | T-30m | 0.70c | 1.53c | 2.48c | 6.02c | 17.4% | 6.1% | 0.9% |
| Betfair open | T-5m | 1.08c | 1.82c | 2.90c | 7.02c | 19.2% | 8.5% | 0.9% |
| Avg open | T-24h | 0.66c | 1.26c | 1.79c | 2.94c | 5.2% | 0.0% | 0.0% |
| Avg open | T-2h | 0.95c | 1.87c | 2.69c | 3.94c | 22.1% | 4.7% | 0.0% |
| Avg open | T-30m | 1.01c | 2.14c | 3.08c | 5.10c | 25.4% | 11.3% | 0.9% |
| Avg open | T-5m | 1.27c | 2.33c | 3.42c | 6.03c | 31.5% | 15.5% | 1.4% |
| Betfair close | T-24h | 1.04c | 1.80c | 3.10c | 7.17c | 20.2% | 10.8% | 2.3% |
| Betfair close | T-2h | 0.84c | 1.44c | 2.18c | 10.17c | 12.7% | 6.6% | 1.9% |
| Betfair close | T-30m | 0.55c | 0.98c | 1.44c | 4.26c | 4.2% | 0.9% | 0.0% |
| Betfair close | T-5m | 0.36c | 0.65c | 0.96c | 2.39c | 0.5% | 0.0% | 0.0% |
| Avg close | T-24h | 0.89c | 1.67c | 3.08c | 7.15c | 18.8% | 10.3% | 1.9% |
| Avg close | T-2h | 0.82c | 1.62c | 2.63c | 10.15c | 14.6% | 8.9% | 1.9% |
| Avg close | T-30m | 0.68c | 1.31c | 1.79c | 3.64c | 5.6% | 1.4% | 0.0% |
| Avg close | T-5m | 0.68c | 1.28c | 1.80c | 3.64c | 5.2% | 0.5% | 0.0% |

Median Kalshi spread is 1c at every horizon.

Kalshi moves toward the eventual close during the day before kickoff. The correlation between
(close - Kalshi at T-24h) and the Kalshi move from T-24h to T-5m is 0.95 for the Betfair close and 0.81 for the
average close. For the opening lines it is 0.23 (Betfair) and 0.01 (average). The opening line does not predict
where Kalshi goes. Median absolute Kalshi move from T-24h to T-5m is 1.0c (p90 3.0c). Median absolute
open-to-close move is 1.04c (Betfair) and 0.91c (average).

## Calibration, book minus Kalshi mid (negative = book better), match-cluster bootstrap 95% CI, 5,000 reps

Multiplicative de-vig:

| Book | Horizon | LL book | LL Kalshi | dLL [95% CI] | dBrier [95% CI] |
|---|---|---|---|---|---|
| Betfair open | T-24h | 0.6092 | 0.6074 | +0.0018 [-0.0009, +0.0044] | +0.0008 [-0.0004, +0.0019] |
| Betfair open | T-2h | 0.6092 | 0.6093 | -0.0001 [-0.0042, +0.0041] | +0.0000 [-0.0017, +0.0018] |
| Betfair open | T-30m | 0.6092 | 0.6099 | -0.0008 [-0.0067, +0.0053] | -0.0001 [-0.0025, +0.0024] |
| Betfair open | T-5m | 0.6092 | 0.6117 | -0.0025 [-0.0091, +0.0044] | -0.0009 [-0.0037, +0.0019] |
| Avg open | T-24h | 0.6093 | 0.6074 | +0.0019 [-0.0021, +0.0057] | +0.0008 [-0.0007, +0.0023] |
| Avg open | T-2h | 0.6093 | 0.6093 | -0.0000 [-0.0062, +0.0060] | +0.0000 [-0.0024, +0.0023] |
| Avg open | T-30m | 0.6093 | 0.6099 | -0.0007 [-0.0083, +0.0067] | -0.0001 [-0.0029, +0.0026] |
| Avg open | T-5m | 0.6093 | 0.6117 | -0.0024 [-0.0111, +0.0058] | -0.0009 [-0.0041, +0.0023] |
| Betfair close | T-24h | 0.6099 | 0.6074 | +0.0025 [-0.0042, +0.0093] | +0.0010 [-0.0021, +0.0039] |
| Betfair close | T-2h | 0.6099 | 0.6093 | +0.0006 [-0.0067, +0.0070] | +0.0002 [-0.0029, +0.0030] |
| Betfair close | T-30m | 0.6099 | 0.6099 | -0.0001 [-0.0031, +0.0030] | +0.0001 [-0.0012, +0.0014] |
| Betfair close | T-5m | 0.6099 | 0.6117 | -0.0018 [-0.0039, +0.0001] | -0.0007 [-0.0016, +0.0001] |
| Avg close | T-24h | 0.6095 | 0.6074 | +0.0021 [-0.0044, +0.0082] | +0.0007 [-0.0020, +0.0033] |
| Avg close | T-2h | 0.6095 | 0.6093 | +0.0002 [-0.0070, +0.0067] | -0.0001 [-0.0031, +0.0026] |
| Avg close | T-30m | 0.6095 | 0.6099 | -0.0005 [-0.0047, +0.0035] | -0.0002 [-0.0018, +0.0012] |
| Avg close | T-5m | 0.6095 | 0.6117 | -0.0022 [-0.0066, +0.0020] | -0.0010 [-0.0026, +0.0005] |

Power de-vig does not change the picture. Every power-de-vig CI straddles zero except market-average open at
T-24h, where the book is significantly **worse** than Kalshi (dLL +0.0037 [+0.0004, +0.0069]).

The Kalshi mid gets slightly worse from T-24h (LL 0.6074) to T-5m (LL 0.6117). The opening lines sit between
those values. With 71 matches this is noise, and no CI separates them.

## Simulated EV, 1 contract per signal, multiplicative de-vig

- `quote`: taker pays the displayed ask (YES) or hits the displayed bid (NO), plus fee 0.07*p*(1-p).
- `mid_half`: taker at mid +/- 0.5c plus the same fee. Nearly identical to `quote` because the median spread is 1c.
- `maker`: resting at the bid (YES) or ask (NO), minus fee 0.0175*p*(1-p). **Assumes a fill**, so it is optimistic
  and ignores adverse selection.

Mean PnL in cents per contract [95% match-cluster CI]; n = trades / matches.

### Opening odds (causal at T-2h and later)

| Book | Horizon | Mode | >=2c | >=3c | >=5c |
|---|---|---|---|---|---|
| Betfair open | T-24h | quote | n=2/2 +44.36 [+32.43, +56.29] | 0 | 0 |
| Betfair open | T-24h | maker | n=12/10 -5.32 [-38.23, +21.33] | n=3/3 +16.92 [-42.43, +58.58] | 0 |
| Betfair open | T-2h | quote | n=10/7 -12.46 [-54.02, +23.64] | n=1/1 -43.71 | 0 |
| Betfair open | T-2h | mid_half | n=10/7 -12.46 [-53.96, +25.64] | n=1/1 -43.71 | 0 |
| Betfair open | T-2h | maker | n=39/26 +3.32 [-11.68, +18.11] | n=10/7 -10.22 [-51.80, +26.29] | 0 |
| Betfair open | T-30m | quote | n=21/13 -10.30 [-35.60, +16.21] | n=11/8 -3.27 [-38.07, +31.95] | n=1/1 -45.72 |
| Betfair open | T-30m | maker | n=55/36 +6.90 [-6.45, +20.88] | n=21/13 -8.15 [-33.77, +18.73] | n=5/3 -9.40 [-56.90, +59.11] |
| Betfair open | T-5m | quote | n=32/22 +1.46 [-16.75, +21.39] | n=15/12 +6.38 [-21.65, +34.79] | n=2/2 -48.73 |
| Betfair open | T-5m | maker | n=73/43 +9.14 [-3.22, +21.63] | n=32/22 +3.57 [-15.22, +23.86] | n=3/2 -54.41 |
| Avg open | T-24h | quote | n=4/4 +15.01 [-28.30, +58.32] | 0 | 0 |
| Avg open | T-2h | quote | n=28/23 -3.98 [-22.50, +16.36] | n=2/2 -19.03 | 0 |
| Avg open | T-2h | maker | n=71/41 +3.00 [-9.04, +15.39] | n=30/25 -0.63 [-18.03, +17.71] | 0 |
| Avg open | T-30m | quote | n=39/27 -6.56 [-24.26, +13.76] | n=11/8 -1.73 [-36.11, +29.66] | 0 |
| Avg open | T-30m | maker | n=74/43 +2.00 [-9.75, +14.62] | n=39/27 -4.46 [-22.07, +16.32] | n=5/5 +8.24 [-34.57, +51.06] |
| Avg open | T-5m | quote | n=45/30 +2.47 [-14.48, +20.47] | n=20/17 -3.09 [-23.90, +19.95] | n=2/2 -32.40 |
| Avg open | T-5m | maker | n=93/49 +3.89 [-7.24, +14.72] | n=45/30 +4.52 [-12.30, +22.64] | n=7/7 +10.93 [-21.81, +41.37] |

### Closing odds (upper bound, timing advantage for the book)

| Book | Horizon | Mode | >=2c | >=3c | >=5c |
|---|---|---|---|---|---|
| Betfair close | T-24h | quote | n=33/21 -5.97 [-22.19, +10.46] | n=17/13 +8.82 [-15.13, +31.28] | n=3/2 +54.06 [+43.27, +59.45] |
| Betfair close | T-2h | quote | n=15/11 -1.24 [-31.90, +25.50] | n=13/10 +4.27 [-28.16, +31.83] | n=3/2 +55.75 [+43.27, +61.99] |
| Betfair close | T-2h | maker | n=50/29 -8.17 [-23.91, +8.07] | n=15/11 +0.99 [-28.84, +28.22] | n=6/4 +38.78 [+15.32, +61.27] |
| Betfair close | T-30m | quote | n=2/2 -15.46 | n=1/1 -50.75 | 0 |
| Betfair close | T-5m | quote | 0 | 0 | 0 |
| Avg close | T-24h | quote | n=35/23 -1.58 [-19.09, +16.41] | n=16/11 +6.78 [-16.96, +32.87] | n=3/2 +54.06 [+43.27, +59.45] |
| Avg close | T-2h | quote | n=24/17 -1.91 [-24.72, +19.92] | n=12/7 +17.58 [-15.39, +52.88] | n=3/2 +55.75 [+43.27, +61.99] |
| Avg close | T-30m | quote | n=7/5 +10.93 [-33.38, +47.20] | n=1/1 -14.84 | 0 |
| Avg close | T-5m | quote | n=6/6 +2.82 [-24.03, +31.25] | n=1/1 -14.84 | 0 |
| Avg close | T-5m | maker | n=40/28 +12.28 [-2.70, +27.64] | n=6/6 +4.84 [-21.96, +33.30] | 0 |

Positive cells that should not be read as edge:

- Closing >=5c at T-24h and T-2h: 3 trades from **2 matches** (Dec 2 Bournemouth-Brighton, Nov 8 Sunderland-Chelsea).
  The CI is narrow only because all 3 won, and the signal uses the closing line, which was not known at T-24h or T-2h.
- Betfair open at T-24h >=2c: 2 trades, both won. The opening line is not reliably known before T-24h (see timing caveat).
- Power-de-vig Betfair open maker at T-5m >=2c: +12.75 [+0.23, +25.16], 70 trades. This assumes every resting
  order fills. The same signals as a taker make +0.97 [-18.05, +20.97], and the multiplicative maker CI crosses zero
  (+9.14 [-3.22, +21.63]).

Total 1-lot PnL is within a few dollars in every cell. The largest opening-line taker cell at T-2h or later is
Avg open T-5m >=2c, +$1.11 over 45 contracts.

## Data pulls and pacing

- Reused the cached settled `KXEPLGAME` market list, the 71-event match plan, and `E0.csv` from the earlier
  sportsbook-lag pull. No market-list calls were repeated.
- 27 new public Kalshi REST calls, all HTTP 200, no 429s: 22 batch 1-minute requests (grouped by match date) and
  5 batch 60-minute requests (grouped across consecutive dates). Every request was under the 10,000-period batch cap
  (max 9,177) and at most 60 tickers.
- Own request starts were >= 1.70s apart. **Cross-worker pacing was not achieved.** The parallel player-props worker
  paces on its own stamp and does not see this worker's starts. It began a request about 0.10s after 9 of these 27
  requests, so the combined start gap fell below 1.6s in those cases. No 429s resulted. This worker has made no
  further Kalshi calls.
- Cache footprint: `data/epl_lag/` is 1.7 MB (gzipped candles).

## Capital

$0 staked. No profitability claim. Nothing here supports live or paper trading.

## Daemon health after the pulls (19:15 ET)

- `ws_recorder` (52645): connected, seq_gaps 0, write_errors 0, free_disk_gib 11.88, disk_mode normal.
- `l2daemon` (5445): status ok, rate_limited 0. `compa_daemon` (62756): status ok, rate_limited 0.
- `wn3_00z_lag_logger` (15325): alive, last poll 19:15 ET, 0 errors, 0 bytes billed, dry-run only. Dec 26 00Z not yet present.
- PIDs 5445, 62756, 52645, 14816, 15325 all running and untouched.
- Free disk fell from about 13.8 GiB earlier today to 11.88 GiB. This pull added 1.7 MB, so the drop comes from elsewhere.

## What remains unanswered

- Earlier-season EPL (Aug-Oct 2026) is in Kalshi's historical tier, where candles are one request per market. Not pulled.
- EPL spreads/totals and correct-score markets were not tested.
- A true timestamped opening line (rather than football-data's Friday/Tuesday afternoon snapshot) would make the
  T-24h opening control clean. It would not change the T-2h to T-5m conclusion.

