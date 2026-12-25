# Kalshi Sports and Non-Weather Market Scout

Snapshot: Fri Dec 25, 2026, 9:21–9:25 AM ET. Public unauthenticated Kalshi REST only.
Cost: $0 BigQuery, $0 live capital, 0 edits to `src/` or the live daemons.
Scripts: `research/scout_kalshi_pull.py` (paced pull) and `research/scout_non_weather_markets.py` (offline aggregation). Raw snapshot lives in `data/nonweather_scout/` and is not committed.

## 1. What already exists in this repo

Nothing for sports betting. The package is named `sports`, but every module, database and report is Kalshi weather:

- `src/sports/` covers weather ingestion (IEM, NOAA, MOS, AIFS), bracket math, CLI rounding, fees, EMOS/GBM/hurdle-BQN/MLX models, the backtest arena, and the shadow daemons.
- `data/sports.duckdb` and `data/dev_1y.duckdb` hold only KXHIGH tables (ASOS, CLI, DSM, Kalshi candles/markets, NWP).
- `research/` and `reports/` are all KXHIGH / KXRAIN / Polymarket weather.

Reusable pieces: the Kalshi public client and candle tier handling (`src/sports/ingest/kalshi.py`), the fee contract (`src/sports/contracts/fees.py`), the scorecard/bootstrap machinery, and the L2 tape tooling. There is no sports odds, play-by-play, or injury data on disk.

## 2. Universe scan

- `/series`: 18,356 series. By category: Sports 4,492, Politics 2,925, Elections 2,829, Entertainment 2,694, Financials 1,641, Economics 1,058, Climate and Weather 706, Crypto 347.
- Open markets, multivariate combos excluded (`mve_filter=exclude`): 97 pages x 1,000 = 97,000 markets. The listing runs newest-created first and the last page reached markets created on Oct 29, 2026, so older open markets were not reached. The cursor was still live when the call budget ran out.
- Fix for the gap: 6 targeted `series_ticker` queries. KXSB (created Feb 2026), KXFEDDECISION (Sep 2025) and KXNBA (Jun 2026) were missing and are added. KXMLBGAME, KXATPMATCH and KXNCAAMBSPREAD returned 0 open markets (MLB and ATP are offseason; college basketball spreads were not listed).
- Total after the supplement: 97,093 open markets, 30.79M contracts of 24h volume.

| Category | Open markets | 24h volume (contracts) | Share | Approx $ volume | Open interest | Median contested spread |
|---|---:|---:|---:|---:|---:|---:|
| Sports | 45,473 | 19,660,269 | 63.8% | $7.87M | 270.5M | 5¢ |
| Crypto | 4,061 | 4,277,872 | 13.9% | $1.51M | 6.43M | 8¢ |
| Elections | 17,304 | 1,541,794 | 5.0% | $0.07M | 77.0M | 8¢ |
| Climate and Weather | 1,599 | 1,283,590 | 4.2% | $0.59M | 2.37M | 7¢ |
| Entertainment | 6,807 | 1,260,829 | 4.1% | $0.39M | 8.77M | 10¢ |
| Politics | 3,006 | 952,205 | 3.1% | $0.33M | 8.76M | 8¢ |
| Economics | 3,258 | 756,740 | 2.5% | $0.39M | 7.57M | 10¢ |
| Financials | 10,916 | 378,102 | 1.2% | $0.18M | 6.88M | 31¢ |
| Science and Tech | 921 | 328,459 | 1.1% | $0.14M | 1.43M | 10¢ |
| Companies | 444 | 252,053 | 0.8% | $0.06M | 0.63M | 10¢ |
| Commodities | 885 | 97,704 | 0.3% | $0.05M | 0.48M | 4¢ |
| Mentions | 2,416 | 3,021 | 0.0% | $0.00M | 0.07M | 8¢ |

"Contested" means a two-sided quote with mid between 10¢ and 90¢. The category median spread is pulled up by thin tail markets; the top series are far tighter (below). Approx $ volume = contracts x last price.

Sports by family, 24h contracts: NFL (incl. Super Bowl) 12.10M, NBA 3.30M, soccer 1.70M, NCAAF 0.92M, other 0.76M, tennis 0.55M, NCAAMB 0.21M, NHL 0.11M. All KXHIGH series combined: 0.40M. NFL alone is about 30x the KXHIGH universe today, but today is Christmas with three NFL games, so treat NFL's share as a holiday-slate upper reading, not a typical day.

### Top series by 24h volume

| Series | Category | Events | 24h contracts | Open interest | Contested markets | Median contested spread | Median min touch (contracts) | Fee type |
|---|---|---:|---:|---:|---:|---:|---:|---|
| KXNFLGAME | Sports | 31 | 3,663,895 | 7.16M | 59 | 1¢ | 2,627 | maker fees |
| KXBTCD | Crypto | 2 | 2,671,283 | 1.98M | 12 | 1¢ | 656 | standard |
| KXNFLSPREAD | Sports | 16 | 2,004,382 | 4.93M | 344 | 1¢ | 766 | maker fees |
| KXNFLTD | Sports | 15 | 1,595,789 | 2.46M | 261 | 1¢ | 200 | standard |
| KXNBAGAME | Sports | 31 | 1,564,719 | 1.73M | 62 | 2¢ | 77 | maker fees |
| KXSB | Sports | 1 | 1,338,005 | 171.8M | 2 | 1¢ | 88,864 | maker fees |
| KXNFLTOTAL | Sports | 16 | 992,607 | 1.33M | 242 | 1¢ | 600 | maker fees |
| KXRT (Rotten Tomatoes) | Entertainment | 17 | 724,686 | 2.41M | 94 | 1¢ | 2,337 | standard |
| KXNBASPREAD | Sports | 5 | 618,105 | 0.63M | 112 | 1¢ | 368 | maker fees |
| KXNCAAFGAME | Sports | 25 | 615,749 | 2.23M | 50 | 1¢ | 321 | maker fees |
| KXUAEPLGAME | Sports | 5 | 594,941 | 0.44M | 12 | 2.5¢ | 1 | standard |
| KXITFWDOUBLES | Sports | 3 | 511,495 | 0.37M | 4 | 13.5¢ | 20 | standard |
| KXBTC15M | Crypto | 1 | 502,344 | 0.21M | 1 | 1¢ | 779 | standard |
| KXNBATOTAL | Sports | 5 | 281,663 | 0.28M | 102 | 1¢ | 528 | maker fees |
| KXNFLRECYDS | Sports | 15 | 267,083 | 0.33M | 1,246 | 5¢ | 32 | standard |
| KXNCAAMBGAME | Sports | 26 | 209,028 | 0.20M | 4 | 2¢ | 177 | maker fees |
| KXAAAGASW | Economics | 1 | 205,805 | 0.34M | 1 | 1¢ | 3 | standard |
| KXNBA (champion) | Sports | 1 | 148,802 | 63.8M | 2 | 1¢ | 110,548 | maker fees |
| KXFEDDECISION | Economics | 9 | 141,164 | 4.52M | 15 | 3¢ | 108 | maker fees |
| KXEPLGAME | Sports | 40 | 128,436 | 0.43M | 119 | 2¢ | 500 | maker fees |
| KXNBAPTS | Sports | 5 | 114,483 | 0.12M | 211 | 1¢ | 24 | standard |
| KXNHLGAME | Sports | 49 | 63,911 | 0.11M | 98 | 3¢ | 2 | maker fees |
| KXCPI | Economics | 12 | 61,383 | 0.14M | 74 | 1¢ | 3,302 | maker fees |

## 3. Fees

The assumption that sports get reduced fees is wrong for today. From the live `/series` metadata:

- Taker fee is the standard `0.07 x C x P x (1-P)` on every major series (multiplier 1). At 50¢ that is 1.75¢ per contract.
- The MLB half-fee (multiplier 0.5) was reverted to 1 on Dec 14, 2026, per the fee-change history saved in the probe-1 evidence. The only remaining half-fee sports series is KXMLBEXTRAS.
- What is different about sports is worse, not better: 107 sports series, including NFL/NBA/NHL/college/EPL/La Liga game, spread and total markets and the championship futures, charge makers `0.0175 x C x P x (1-P)` (0.44¢ at 50¢). Most other series charge makers nothing.
- Player props (KXNFLTD, KXNBAPTS, KXNFLRECYDS), KXBTCD, KXBTC15M and KXRT have no maker fee.
- 14 series are fee-free (multiplier 0): mostly politics/Iran one-offs plus KXBTCY, KXETHY, KXGDPYEAR, KXLAYOFFSYINFO. None is a liquid trading vertical.

## 4. Sampled orderbooks (14 books, one per series)

| Market | Bid x size | Ask x size | Spread | Bid depth within 2¢ | Ask depth within 2¢ | Taker fee at mid | Maker fee at mid | Taker hurdle (half spread + fee) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| KXNFLGAME GB@CHI, CHI | 0.63 x 316,238 | 0.64 x 12,268,814 | 1¢ | 938,799 | 19,447,836 | 1.62¢ | 0.41¢ | 2.12¢ |
| KXSB-27 SF | 0.31 x 140,867 | 0.32 x 658,709 | 1¢ | 801,051 | 1,296,075 | 1.51¢ | 0.38¢ | 2.01¢ |
| KXBTCD Dec 25 5PM >$49,499.99 | 0.54 x 6,302 | 0.55 x 1,079 | 1¢ | 7,846 | 4,791 | 1.74¢ | 0 | 2.24¢ |
| KXNFLSPREAD CHI by >3.5 | 0.47 x 1,146,072 | 0.48 x 2,173,764 | 1¢ | 3,155,673 | 4,771,540 | 1.75¢ | 0.44¢ | 2.25¢ |
| KXNFLTD Perine 1+ | 0.34 x 2,314 | 0.35 x 254 | 1¢ | 27,672 | 1,567 | 1.58¢ | 0 | 2.08¢ |
| KXNBAGAME SAS@NYK, SAS | 0.65 x 14,249 | 0.66 x 925,263 | 1¢ | 71,265 | 1,819,933 | 1.58¢ | 0.40¢ | 2.08¢ |
| KXNFLTOTAL GB@CHI over 48.5 | 0.48 x 384,620 | 0.49 x 638,885 | 1¢ | 1,263,242 | 1,710,768 | 1.75¢ | 0.44¢ | 2.25¢ |
| KXRT ANIF above 45 | 0.13 x 3,853 | 0.15 x 492 | 2¢ | 4,003 | 5,849 | 0.84¢ | 0 | 1.84¢ |
| KXNBASPREAD SAS by >5.5 | 0.48 x 615 | 0.49 x 39,662 | 1¢ | 131,823 | 213,062 | 1.75¢ | 0.44¢ | 2.25¢ |
| KXNCAAFGAME Miami-Utah, Utah | 0.49 x 442 | 0.50 x 14,179 | 1¢ | 36,287 | 30,825 | 1.75¢ | 0.44¢ | 2.25¢ |
| KXEPLGAME AVL-LEE, AVL | 0.44 x 12,440 | 0.45 x 81,914 | 1¢ | 128,697 | 290,736 | 1.73¢ | 0.43¢ | 2.23¢ |
| KXNHLGAME NJ@BUF, NJ | 0.56 x 4,553 | 0.57 x 7,084 | 1¢ | 19,917 | 36,845 | 1.72¢ | 0.43¢ | 2.22¢ |
| KXNBAPTS Wembanyama 30+ | 0.50 x 119 | 0.51 x 3,697 | 1¢ | 1,317 | 7,582 | 1.75¢ | 0 | 2.25¢ |
| KXFEDDECISION Jan 27 +25bp | 0.87 x 169,309 | 0.88 x 950 | 1¢ | 218,683 | 106,237 | 0.77¢ | 0.19¢ | 1.27¢ |

Depth is in contracts. The headline NFL books carry six- to seven-figure displayed size, which is market-maker size, not retail. One snapshot each; books move, and the BTC book had already moved from 0.63/0.64 at listing time to 0.54/0.55 when sampled.

Reading the hurdle: a taker needs roughly 2.0–2.3¢ of true edge per contract at mid prices on every liquid series. A maker on a no-maker-fee series pays 0 fee but must earn the spread and survive adverse selection. On maker-fee sports series a filled resting order still pays about 0.4¢.

## 5. Five-criterion assessment

| Vertical | Capacity | Fee + spread hurdle | Public sharp benchmark / edge potential | Free leak-free history | Speed needed |
|---|---|---|---|---|---|
| NFL/NBA/NCAAF/EPL game, spread, total | Very high (NFL books show $100k–$1M+ within 2¢) | ~2.1–2.25¢ taker; maker pays ~0.4¢ | Low. Deep books quoted at 1¢ by professional makers; prices almost certainly track sportsbook consensus. Edge only if Kalshi lags books, which is a latency question | Yes: Kalshi settled markets + candles via public historical tier; nflverse has free NFL closing lines; soccer closing odds at football-data.co.uk. NBA/NHL closing odds are harder to get free | Pregame is fine for a lag test; in-play is sub-second |
| NFL/NBA player props (TD, points, yards) | Medium (TD touch ~250–2,300; Wemby points touch 119–3,697) | ~2.1–2.25¢ taker; no maker fee | Medium. Props are priced less uniformly across books, and sportsbook props carry more vig, so disagreements are more likely. But yardage props show 4–5¢ median spreads | Kalshi history yes; free historical prop lines are scarce | Pregame; lineup news moves prices |
| Super Bowl / NBA champion futures | High displayed depth, but capital locked for months | ~2.0¢ taker | Low. Futures are heavily traded and quoted off sportsbook futures | Yes, but few independent events per season | Slow |
| BTC hourly/daily above-below (KXBTCD) | Medium (touch ~1k–6k contracts) | ~2.24¢ taker; no maker fee | Low-medium. Price is a function of spot, time and volatility; options-implied and realized-vol models are public, but so are they to the makers | Yes: Kalshi candles + free exchange candles (Coinbase/Binance public) | Minutes for hourly; 15-minute markets are a latency race |
| Fed decision / CPI | Low daily volume (Fed 141k, CPI 61k contracts), but deep books | Fed 1.27¢ at 87¢; CPI ~2¢ | Low-medium. CME FedWatch and Cleveland Fed nowcasts are public and already watched by everyone | Yes, but only ~8 Fed meetings and 12 CPI prints a year: too few events to prove edge quickly | Slow |
| Rotten Tomatoes (KXRT) | Medium (724k contracts/day, touch ~500–3,900) | ~1.8¢ | Unknown. Score trajectory from public reviews is observable; settlement timing rules matter | Kalshi history yes; review histories need scraping | Slow |
| NHL, ITF doubles, UAE league, mentions, long-tail financials | Low or wide | NHL 3¢ median, ITF doubles 13.5¢, financials 31¢ median | Low | Varies | — |

## 6. Ranked next research tracks

1. **Sportsbook-consensus lag test on pregame NFL/NBA/college/EPL game, spread and total markets.** Falsification: pull settled markets and hourly candles for the last full season(s) from Kalshi's public historical tier, join to free closing lines (nflverse for NFL; football-data.co.uk for soccer), and measure (a) how far Kalshi's pregame mid sits from the no-vig consensus at fixed horizons (24h, 3h, 30m before start) and (b) whether betting the side where Kalshi is cheaper than consensus earns more than the ~2.1¢ taker hurdle out of sample, with date-clustered bootstrap CIs. Kill if the mean absolute gap is inside the hurdle or net PnL CI includes zero. Cost $0. Not fluff: it decides in one pass whether the largest vertical on the exchange (63.8% of volume is sports) is even worth modeling, and it reuses the existing candle and scorecard code.
2. **Player props mispricing vs sportsbook prop lines (KXNFLTD, KXNBAPTS, KXNFLRECYDS/RSHYDS/PASSYDS).** Falsification: same design as track 1, but on props, and scored separately for maker entry (no maker fee on props) vs taker. Kill if Kalshi prop mids track consensus within the hurdle. Cost $0 for Kalshi data; the risk is free historical prop lines. If no free archive exists, log Kalshi prop books plus public sportsbook prop pages going forward for a few weeks instead of buying data. Not fluff: props have the volume of a major series (KXNFLTD 1.60M contracts/day) with less uniform pricing and no maker fee.
3. **BTC hourly above/below (KXBTCD) fair-value test.** Falsification: build a point-in-time probability from free exchange spot and realized/short-horizon volatility, compare log loss against the Kalshi mid at fixed minutes before expiry, and simulate taker PnL net of the ~2.2¢ hurdle on settled hours. Kill if the model does not beat the mid on log loss. Cost $0. Not fluff: 2.67M contracts/day, settles every hour so hundreds of independent events accumulate fast, and it does not depend on sportsbook data.

Run these alongside tomorrow's KXHIGH holdout, not instead of it.

## 7. Traps

- **NFL/NBA/college game winners, spreads and totals as a modeling project.** Huge volume and 1¢ spreads look attractive, but the books are deep, professionally quoted, and the taker hurdle is ~2.1–2.25¢. Building our own game model to beat that is low-ROI; the only plausible angle is lag versus sportsbooks, which track 1 tests directly.
- **Championship futures (KXSB, KXNBA).** Deep and tight, but one or a few outcomes per season and capital locked for months.
- **15-minute crypto (KXBTC15M) and 15-minute commodities.** Latency race against faster participants.
- **Holiday or novelty volume.** KXITFWDOUBLES (511k contracts but 13.5¢ median spread), KXUAEPLGAME (median min touch 1 contract), snow/rain-on-Christmas markets.
- **Presidential futures by contract count.** Hundreds of thousands of contracts traded, but almost all at 1–2¢ prices, so dollar volume is tiny and there are no contested quotes.
- **Long-tail financials and mentions.** Median contested spreads of 31¢ and 8¢.
- **Assuming sports fees are discounted.** They are not today; major sports series add maker fees.

## 8. Request pacing and system health

- 120 public Kalshi REST requests, all HTTP 200, no 429s. Start-to-start gaps were >= 1.0 s except 5 gaps between 0.954 s and 0.999 s during market pagination (the first version of the puller used a 1.05 s gap; it is now 1.15 s).
- Live daemons after the scan: l2daemon (PID 5445) and compa_daemon (PID 62756) both `status: ok`, `rate_limited: 0`, cycle errors 0.
- ws_recorder (PID 52645): connected, `seq_gaps: 0`. Free disk 15.3 GiB (97% used).
- No post-Dec-18 KXHIGH holdout data was read.
