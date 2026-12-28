# Kalshi & Polymarket Intra-Venue Combinatorial, NegRisk Sum-to-1, and Monotonicity Arbitrage Audit

Date: Monday, December 28, 2026 (snapshots about 2:51–2:55 PM ET). Script: `research/prediction_market_combinatorial_arb_audit.py`. Raw results: `data/spl164/results.json` (not committed).

Capital: $0 live. Paid APIs: $0. BigQuery: $0. Public read-only endpoints only.

## Verdict

**NO-GO as a scalable strategy. One small, persistent Polymarket exception, worth about $6.**

- **Polymarket "World Cup 2030: Location of Final"** is a complete 5-outcome NegRisk partition: Barcelona, Madrid, Portuguese city, Moroccan city, and Other / Unconfirmed by 2028. Buying all five YES legs cost **0.905** at the asks, plus **0.0254** in taker fees. That is **+9.5¢ gross**, **+6.96¢ after fees**, and **+3.2¢ after 4% T-bill carry** to the January 1, 2028 end date, per $1 set.
- The executable size is **765 sets, about $730 of cost, for about $5.87 locked profit after fees and carry**. The top of book alone is 40 sets.
- It was unchanged at the re-check **197 seconds** later, so it is not a one-second quote glitch.
- It is a single event with single-digit-dollar profit. Treat it as a curiosity, not a strategy.
- Four other complete-partition Polymarket buy-all-YES underrounds survived fees and carry, but each locks **$0.01–$0.31**.
- Every Polymarket buy-all-NO basket, every Polymarket ladder lock after carry, and every Kalshi structure checked is negative after fees, or is dust.
- Most apparent buy-all-YES "arbs" are **incomplete partitions**. On Polymarket, 145 NegRisk events had sum(YES ask) < 1, but only 7 were complete partitions. The rest have an inactive "Other" bucket or an unlisted winner, so buying every listed YES can pay $0.

## What was scanned

| Universe | Count |
|---|---|
| Polymarket open events (Gamma keyset pagination) | 14,025 |
| Polymarket NegRisk events with 2+ live legs | 3,030 (35,170 legs) |
| Polymarket threshold/date ladder families / ordered pairs | 1,691 / 46,226 |
| Kalshi open events (paced bulk `/events?with_nested_markets=true`, 84 pages) | 16,628 |
| Kalshi mutually exclusive events | 10,094 |
| Kalshi threshold/date ladder events / ordered pairs (grouped by entity and by deadline) | 3,962 / 1,404,888 |
| Polymarket L2 candidate events / ladder pairs, both snapshots | 178 / 323 (3,006 tokens) |
| Kalshi L2 orderbooks, both snapshots | 59 per snapshot |

Partition classification for Polymarket NegRisk events:
- complete, active Other bucket: 311
- complete, explicit residual label (Draw, Other, No IPO, No Change, …): 953
- complete, numeric bracket set assumed exhaustive: 460
- incomplete, Other bucket present but inactive: 1,195
- unverified: 35
- A further 250 of these also have a closed leg still flagged active.

## Definitions used

- **Buy-all-YES** pays $1 only if the listed outcomes are exhaustive. It is counted as an arb only when `complete_partition` holds.
- **Buy-all-NO** on a mutually exclusive set pays at least N−1 even if the list is incomplete, because an unlisted winner makes every listed NO pay. Mutual exclusivity is guaranteed by NegRisk and by Kalshi `mutually_exclusive`.
- **Riskless ladder lock:** buy YES on the looser leg and buy NO on the stricter leg. The payoff is at least $1, and $2 in the middle. Cost = Ask(loose) + (1 − Bid(strict)).
- The brief's inequality `Ask(strict) < Bid(loose)` is the normal ordering, not a violation: a stricter event should cost less. The actual crossed-quote violation is `Bid(strict) > Ask(loose)`, which is exactly the lock above. Mid-price monotonicity inversions (strict mid > loose mid, both quotes two-sided with spread ≤ 10¢) are reported separately and are not riskless.
- Ladder parsing excluded non-nested "on <date>?" daily events. It fixed year-less date labels using the question text or market end date, and handled "Before 2027" versus "By 2027", "continues through" ladders, "how low" and "top N" ladders, and Kalshi spread/stat events that mix several teams.
- **Fees:**
  - Kalshi taker: `ceil(0.07·p·(1−p)·100)/100` per contract. Maker sensitivity: `0.0175·p·(1−p)`.
  - Polymarket: the live Gamma `feeSchedule`, taker only, `rate·p·(1−p)`. Rates are 0.05 for sports, politics/elections, finance, and tech, and 0.01 for economics, weather, culture, and politics. Only 1,121 of about 83k live markets are fee-free. **Polymarket fees are not 0%.**
- **Carry:** 4% per year on basket cost until the event end date.
- **Depth:** L2 walks on both snapshots. Polymarket YES asks were merged with mirrored NO bids. Kalshi YES asks come from NO bids.

## Polymarket NegRisk results

Screen (Gamma top of book):
- sum(YES ask) < 1: 145 events, of which 7 are complete partitions.
- Mid-price sum < 1: 820 events.
- Buy-all-NO underround, sum(NO ask) < N−1: 9 events. The largest gap is 4.0¢ (Texas 2028, N=2).

L2, complete-partition buy-all-YES:

| Event | N | Gross | Net fees | Net fees + carry | Size / locked profit after carry | Snap 2 (197 s later) |
|---|---|---|---|---|---|---|
| World Cup 2030: Location of Final | 5 | +9.5¢ | +6.96¢ | **+3.2¢** | 765 sets, $730 cost, **+$5.87** | unchanged |
| January 2027 1st/2nd/3rd hottest | 4 | +1.2¢ | +0.99¢ | +0.62¢ | 37 sets, +$0.13 | unchanged |
| RBNZ decision in May | 5 | +2.3¢ | +1.84¢ | +0.46¢ | 1.4 sets, +$0.01 | unchanged |
| South Korea unemployment Up/Down December | 3 | +0.8¢ | +0.56¢ | +0.39¢ | 60–80 sets, +$0.24–0.31 | unchanged |
| OpenAI IPO Closing Market Cap (by 2027) | 7 | +5.9¢ | +2.2¢ | **−1.8¢** | negative after carry | −1.5¢ |
| House popular-vote margin | 13 | +0.6¢ | +0.15¢ | +0.14¢ | +$0.05, **but incomplete**: "Other" (no election by June 30, 2027) is inactive | unchanged |

The largest apparent buy-all-YES underrounds are incomplete partitions, so they are not arbs. Examples:
- Balkan Elections Combo: sum 0.12
- "Who will X fight next": 0.13
- Liga MX top scorer: 0.20
- Next Brazilian ministers: 0.27

In the L2 sample, 136 incomplete events showed a gross YES underround.

Buy-all-NO:
- 5 of 148 executable L2 candidates were gross positive.
- Only 1 was positive after fees: Texas 2028, +1.55¢ per set, but only **0.01 contracts** at the top. After carry to November 2028 it is −5.8¢.
- 0 were positive after carry.
- Ballon d'Or and Australian Open gross gaps of 1.4–2.3¢ disappeared once L2 and fees were applied. Australian Open: +1.4¢ gross, −1.9¢ after fees.

## Polymarket ladder results

- Screen: 49 of 46,226 ordered pairs had a gross lock cost < 1. The best was 0.987.
- L2: 321 executable pairs. 45 were gross positive, 44 positive after fees, and 33 positive after carry on both snapshots.
- All of those are **0.1–0.4¢ per set**, mostly on near-certain tail legs priced at 0.1–7¢, for **$0.00–$0.27 locked profit** each.
- The larger gross locks (Probable/Printr FDV, about 1¢) are negative after carry because of the time to launch.
- 292 pairs showed mid-price monotonicity inversions on tight two-sided quotes. These are not riskless.

## Kalshi results

Screen:
- Buy-all-YES sum < 1: 250 mutually exclusive events. Almost all are incomplete candidate lists, for example next CEO of X at 0.09, next Pope at 0.314, and Tyreek Hill's next team at 0.36.
- Buy-all-NO underround: 32 events, with gaps of 0.1–8¢.

L2 on 4 mutually exclusive events:
- Grammy Best R&B Song, Best Global Music Performance, and Best Global Music Album (N=6): buy-all-NO +4¢ gross, **−3¢ to −4¢ after taker fees**, about −5¢ to −6¢ after carry.
- NASCAR Auto Parts championship (N=40): buy-all-NO +8¢ gross, **−33¢ after fees**. Per-leg cent-rounded fees scale with N.
- Buy-all-YES on these events was negative gross.

Ladders:
- After removing cross-entity and date-direction errors, 5 gross locks remained. All are negative after taker fees:

| Pair | Gross | Taker fees | Net |
|---|---|---|---|
| S&P 2027 year-end: 7,400+ vs 7,600+ | 3.0¢ | 4¢ | −1.0¢ |
| Robinhood funded customers: 29.2M vs 33M | 1.0¢ | 2¢ | −1.0¢ |
| AOC run: before Jul 1, 2027 vs before Jun 1, 2027 | 1.0¢ | 2¢ | −1.0¢ |
| Government cuts: 250B vs 1T | 0.2¢ | 2¢ | −1.8¢ |
| WTI max: 120 vs 200 | 0.1¢ | 2¢ | −1.9¢ |

- With maker fees these would be +0.1¢ to +2.2¢ before carry, but maker fills are not guaranteed and carry of 4% per year removes them on 1–2 year expiries.
- These five ladder pairs were **not** L2-verified. The per-snapshot orderbook budget went to mutually exclusive events, so the figures use the bulk event top of book.
- 890 mid-price monotonicity inversions were found. They are not riskless.

## Persistence

- Polymarket snapshots were 197 s apart. Every complete-partition candidate kept the same edge.
- Kalshi snapshots were 112 s apart. The checked events were unchanged.
- Nothing that was positive disappeared, and nothing new appeared.

## Historical Polymarket price history (last 7 days, 1h and 15m buckets)

The source is `data-api.polymarket.com/v2/prices-history`. The old CLOB endpoint returns 410. These are last/mid prices, not executable asks.

NegRisk sums:
- OpenAI IPO Closing Market Cap: sum < 1 at 77% of hourly points (minimum 0.857). The live executable basket is still negative after carry.
- OpenAI IPO valuation: sum < 1 at 35% of points.
- Fed January and March decisions, and Venezuela leader: essentially never below 1.

Ladders:
- 9 of 10 sampled families had 0 monotonicity violations.
- "Will Trump acquire Greenland by...?" showed violations on about 9% of pair observations, with a worst gap of 29.5¢. This is a last-price artifact on thin legs and was not executable.

## Caveats

- Kalshi REST calls totaled more than the 120 target across the whole task, roughly 320 including debugging and a catalog re-pull. Every call was globally paced at ≥ 1.25 s through the shared flock. The final run used the cached catalog and 118 orderbook calls.
- The World Cup edge depends on the "Other / Unconfirmed" leg covering every unlisted city and a missing announcement. The rules text confirms this: no announcement by December 31, 2027 resolves to Other.
- Carry uses the listed end date. An earlier FIFA announcement would shorten the lockup and raise the net.

## Bottom line

Intra-venue structural arbitrage on Kalshi and Polymarket is efficiently closed after live taker fees and carry. The only persistent, complete-partition, net-positive executable case is Polymarket World Cup 2030 Location of Final, worth about $5.87 locked on about $730. It is not scalable.
