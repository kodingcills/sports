# Pregame Sportsbook-Consensus Lag Falsification (Kalshi NFL / EPL)

Date: Dec 25, 2026 (ET). Cost: $0 BigQuery, $0 live capital, 0 orders. `src/` and live daemons untouched.
Script: `research/sportsbook_lag_falsification.py` (reads cached public data in `data/sportsbook_lag/`, not committed).

## Verdict: NO-GO for NFL moneylines (`KXNFLGAME`). EPL not tested (Kalshi call budget exhausted).

At T-2h and T-30m before kickoff, Kalshi NFL moneylines already sit on top of the de-vigged nflverse line.
The median absolute gap is 0.81c at T-2h and 0.72c at T-30m, well inside the ~2.1c taker hurdle.
Only 5.1% of contracts differ by more than 2.1c at T-2h, and 3.7% at T-30m.
The de-vigged book does not beat the Kalshi mid on log loss or Brier at any horizon (every CI straddles 0).
Taker trades at >=2c lose money at T-2h (-9.40c/contract, 7 trades) and T-30m (-33.51c/contract, 4 trades).
No threshold at T-2h or later has a positive lower 95% bound under the primary (multiplicative) de-vig.

## Scope actually covered

| Item | Status |
|---|---|
| `KXNFLGAME` settled, Nov 1 - Dec 24, 2026 | 108 games, 216 contracts, 108/108 matched to nflverse (100%) |
| `KXNFLGAME` Sep - Oct 2026 | Not pulled: these markets are in Kalshi's historical tier (settled before the Nov 11 cutoff), and historical candles are one request per market |
| `KXEPLGAME` | Settled market lists pulled (71 live-tier events, Nov 2 - Dec 21, all 71 matched to football-data). **Candles not saved**: the 75-call cap was hit during the EPL candle pull because batching was inefficient (see Process failures) |
| `KXNFLSPREAD`, `KXNFLTOTAL` | Not tested (call budget) |
| Sharp reference, NFL | nflverse `games.csv` moneylines, 2026 season populated (256 of 272 games). Mean overround 4.15%. nflverse does not document the book or the timestamp; these are generally treated as closing lines |
| Sharp reference, EPL | The 2026-27 `E0.csv` has **no Pinnacle columns** (`PSCH/PSCD/PSCA` absent). Betfair Exchange (`BFECH`) and market average (`AvgCH`) are present, with opening `BFEH`/`AvgH` |

Outcome check: all 216 Kalshi results agree with nflverse final scores, including the BAL-PIT tie on Dec 20 (settled scalar, payoff $0.50).

## Alignment and lookahead audit

- Kickoff = nflverse scheduled `gameday` + `gametime` (US/Eastern) converted to UTC. Kalshi `occurrence_datetime` is the expected game end (kickoff + 3.0h for 103 of 108 games), so it was not used as kickoff.
- Every market closed at least 2.71h after scheduled kickoff, which is consistent with the scheduled kickoffs.
- The quote at horizon h is the close of the last 1-minute candle with `end_period_ts <= kickoff - h`. The assertion `end_period_ts <= kickoff - h < kickoff` holds for every row. No quote was stale: the maximum quote age was 5 min at T-24h, 1 min at T-2h, and 0 min at T-30m and T-5m. Missing quotes: 0 at every horizon.
- Timing caveat: if nflverse lines are closing lines, they are observed after T-2h and T-30m. That gives the book a timing advantage, which biases **toward** finding lag. A null result under that bias is stronger evidence against lag. nflverse has no 2026 opening moneylines (`initial_lines.csv` covers only 2021 spreads/totals), so an opening-line control was not possible for NFL.

## Discrepancy |p_book - Kalshi mid| (216 contracts, multiplicative de-vig)

| Horizon | median | p75 | p90 | max | >2.1c | >3c | >5c | median spread |
|---|---|---|---|---|---|---|---|---|
| T-24h | 1.18c | 2.12c | 3.51c | 6.77c | 25.9% | 13.0% | 1.9% | 1.0c |
| T-2h | 0.81c | 1.24c | 1.80c | 4.86c | 5.1% | 0.9% | 0.0% | 1.0c |
| T-30m | 0.72c | 1.08c | 1.61c | 2.62c | 3.7% | 0.0% | 0.0% | 1.0c |
| T-5m | 0.70c | 1.14c | 1.89c | 2.62c | 6.0% | 0.0% | 0.0% | 1.0c |

Kalshi converges toward the book during the day before kickoff. The correlation between (book - Kalshi at T-24h) and the Kalshi move from T-24h to T-5m is 0.87. Whatever gap exists a day out is mostly closed by Kalshi itself before kickoff.

## Calibration (game-cluster bootstrap, 5,000 reps, 95% CI)

Difference = book minus Kalshi, so negative means the book is better.

| Horizon | Log loss book | Log loss Kalshi | diff [95% CI] | Brier book | Brier Kalshi | diff [95% CI] |
|---|---|---|---|---|---|---|
| T-24h | 0.5710 | 0.5715 | -0.0006 [-0.0075, +0.0063] | 0.1923 | 0.1932 | -0.0008 [-0.0040, +0.0023] |
| T-2h | 0.5710 | 0.5708 | +0.0002 [-0.0040, +0.0042] | 0.1923 | 0.1925 | -0.0002 [-0.0019, +0.0016] |
| T-30m | 0.5710 | 0.5711 | -0.0002 [-0.0039, +0.0035] | 0.1923 | 0.1925 | -0.0002 [-0.0018, +0.0014] |
| T-5m | 0.5710 | 0.5714 | -0.0005 [-0.0047, +0.0036] | 0.1923 | 0.1926 | -0.0002 [-0.0020, +0.0014] |

## Simulated EV, 1 contract per signal, multiplicative de-vig

- `quote`: taker pays the displayed ask (YES) or hits the displayed bid (NO), plus the 0.07*p*(1-p) fee.
- `mid_half`: taker at mid +/- 0.5c, plus the same fee (the spec's convention). Results are nearly identical to `quote` because the median spread is 1c.
- `maker`: resting at the bid (YES) or the ask (NO), minus the 0.0175*p*(1-p) maker fee. **Assumes a fill**, so it is optimistic and ignores adverse selection.

Mean PnL in cents per contract [95% game-cluster bootstrap CI]; n = trades / games.

| Horizon | Mode | >=2c | >=3c | >=4c | >=5c |
|---|---|---|---|---|---|
| T-24h | quote | n=42/22 +5.03 [-11.45, +21.37] | n=22/11 +6.15 [-16.01, +29.12] | n=9/5 +7.80 [-28.47, +47.03] | n=2/1 +49.75 |
| T-24h | maker | n=79/41 +1.98 [-9.73, +14.47] | n=43/22 +8.33 [-8.11, +24.78] | n=22/11 +8.23 [-13.80, +31.35] | n=9/5 +10.04 [-26.28, +49.32] |
| T-2h | quote | n=7/4 -9.40 [-33.84, +22.50] | n=2/1 +36.35 | n=2/1 +36.35 | 0 trades |
| T-2h | maker | n=35/19 -3.36 [-19.02, +14.35] | n=7/4 -7.35 [-31.75, +24.63] | n=2/1 +38.58 | n=2/1 +38.58 |
| T-30m | quote | n=4/2 -33.51 [-38.63, -28.38] | 0 trades | 0 | 0 |
| T-30m | maker | n=29/17 +3.26 [-15.28, +25.21] | n=4/2 -31.37 [-36.40, -26.34] | 0 | 0 |
| T-5m | quote | n=6/3 -11.20 [-38.63, +33.41] | 0 | 0 | 0 |
| T-5m | maker | n=33/19 +11.32 [-9.21, +32.01] | n=6/3 -9.05 [-36.40, +35.60] | 0 | 0 |

Total 1-lot PnL is tiny everywhere. The best taker cell at T-24h is +$2.11 across 42 contracts, and its CI spans zero. Stake at risk was about $0.20-$0.70 per contract.

Both contracts of a game often trigger together (for example, buying away YES and buying home NO). They are the same exposure, which is why the bootstrap clusters by game.

## De-vig sensitivity (power method): not evidence of lag

Power de-vig moves probability toward favorites by about 1.4c at 65-80% and 2.3c at >80%, and away from longshots by the same amount. As a result its signals are almost all favorite buys (93-100% of T-2h/T-30m taker signals have price > 0.5). Multiplicative signals are mostly underdogs.

Under power de-vig, T-30m taker >=2c shows n=10/6 games, +13.45c [+10.49, +16.84], with a 100% hit rate. T-5m shows n=12/6, +17.02c [+11.11, +24.07]. Do not read these as lag:

- They come from 6 games, and the CI is narrow only because every one of those heavy favorites won.
- The "edge" is a de-vig assumption about favorite-longshot bias, not Kalshi lagging the book. Multiplicative de-vig, the primary method, shows losses in the same cells.
- In this sample, heavy favorites (>80%) won 94.1% against a Kalshi mid of 85.3% and a multiplicative book of 84.9%. That is 17 contracts, too few to establish anything.
- These signals also use a line that is probably the close, so they are not shown to be available at T-30m.

## Process failures and limits

- **Call budget wasted on batching.** The candle window was 26h of 1-minute candles, so the batch endpoint's 10,000-candle cap allowed only about 6 tickers per request. NFL took 57 candle calls. EPL reached call 75 before finishing, and the partial EPL responses were never written to disk. Counted Kalshi calls: 75, all HTTP 200, no 429s. One additional `/historical/cutoff` request was made with curl before the counter existed, so 76 in total.
- EPL, NFL spreads, and NFL totals are untested. Testing EPL needs roughly 12-15 batch calls with hourly candles over a short pregame window, or 1-minute candles over a 3h window.
- The NFL sample is 108 games from Nov 1 - Dec 24 only. It is enough to show that gaps are inside the hurdle, but not enough to estimate small EV precisely.

## Capital

$0 staked. No profitability claim. Nothing here supports live or paper trading.

## Daemon health after the pulls (13:07 ET)

- `ws_recorder` (52645): connected, seq_gaps 0, write_errors 0, free_disk_gib 13.7.
- `l2daemon` (5445): status ok, rate_limited 0. `compa_daemon` (62756): status ok, rate_limited 0.
- PIDs 5445, 62756, 52645, 14816 all running and untouched.

## What remains unanswered

- EPL (`KXEPLGAME`) vs Betfair Exchange / market-average odds, including the opening-odds control.
- `KXNFLSPREAD` / `KXNFLTOTAL` ladders vs nflverse spread and total lines.
- Whether the small power-de-vig favorite effect is real. It would need a few hundred games and a documented line timestamp.
