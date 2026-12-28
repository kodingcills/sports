# Sleeper Picks Public Multiplier Audit & Football DFS Stack Topology / Correlation-Haircut Frontier

- **Run timestamp (UTC):** `2026-12-28T16:34:47.172675+00:00` (Sleeper pull `2026-12-28T16:34:22.963755+00:00`, 11:34 AM ET)
- **Capital / Paid APIs / BigQuery:** `$0` live capital, `$0` paid APIs, `$0` BigQuery. Read-only public GETs and one read-only GraphQL schema-introspection query. No login, no slip built, no entry. `src/` untouched.
- **Script:** `research/sleeper_picks_and_stack_haircuts_audit.py` (cached inputs: `data/spl147/snapshot_2.json.gz`, `data/spl151/live_midday_board.json.gz`, `data/spl151/cfb_boxscores_2022_2026.parquet`, `data/spl95/stats_player_week_*.parquet`).

## Verdict

- **Part 1 — Sleeper Picks: NO-GO as a way around the multiplier gate.** Sleeper's public board (`api.sleeper.app/lines/available`, HTTP 200) lists live `NYG @ DET` and Dec 28 CFB bowl `Passing Yards` / `Receiving Yards` with **per-leg** decimal multipliers (median `1.78` over / `1.78` under; two-way hold `~12.4%`, about double Pinnacle/FanDuel's `~6%`). It does **not** publish a slip-level or correlation-adjusted multiplier. Sleeper's public payout tables (`/payouts`, `/payouts/flex`) are leg-count templates with no correlation term, and the GraphQL schema has **no quote/preview query**; correlation enters only as the `correlation_config_ids` argument of the `create_parlay` **mutation**, i.e. inside entry creation, which we did not call. `my_picks_init` returns `unauthorized` without login. Sleeper also bans two picks on the same player and requires 2+ teams.
- **Part 2 — Topology frontier: CFB stays CONDITIONAL and is robust to realistic haircuts; the NFL yardage-only topologies are NOT a surviving lead.**
  - **CFB 6-pick Flex (OOS 2024–2026, `oos_exact_50`):** T1 `+44.53%` (breakeven top rung `15.04x`, breakeven all-rung scale `0.692`); T2 `+56.82%` (breakeven top rung `13.32x`, breakeven all-rung scale `0.638`); T3 `+50.33%` (breakeven top rung `14.15x`, breakeven all-rung scale `0.665`); T4 `+57.35%` (breakeven top rung `13.66x`, breakeven all-rung scale `0.635`).
  - **CFB at vig-penalized `oos_exact_485`:** T1 `+23.38%` (beTop `18.70x`, beScale `0.810`); T2 `+36.65%` (beTop `16.17x`, beScale `0.732`); T3 `+27.59%` (beTop `17.71x`, beScale `0.784`); T4 `+43.26%` (beTop `15.61x`, beScale `0.698`).
  - **NFL yardage-only (OOS 2024–2026, `oos_exact_50`):** T1 `-2.40%` [-29.3, +26.9]; T2 `+20.59%` [-7.9, +51.5]; T3 `+49.86%` [-2.5, +119.8]; T4 `+8.90%` [-25.2, +45.2]. At `oos_exact_485`: T1 `-5.47%`; T2 `-24.02%`; T3 `+0.17%`; T4 `+1.00%`. The NFL conditional lead from `9104ade` (`+83.7%`, beTop `11.00x`) depends on the **same-player WR yards + receptions** pair (phi `~0.70`), which none of these yardage-only topologies contains; NFL QB–WR1 yardage phi is only `~0.15–0.18`.
  - **3-/4-pick slips are not dominant on CFB (`oos_exact_50`):** 3-pick Power trio `+23.08%`, 3-pick Flex `-9.46%`, 4-pick Power `+26.98%` (shootout) / `+27.11%` (2-game pairs), 4-pick Flex `+6.23%` / `+8.75%`, versus `+44.5%` to `+57.4%` for 6-pick Flex. At `oos_exact_485` the 4-pick Flex slips fall to `-1.28%` / `+1.36%`. 6-pick Flex remains the best structure at base payouts.

## Part 1: Public Pick'em Multiplier Audit

### 1.1 Endpoint probe (read-only, unauthenticated)

| Endpoint | HTTP | What it exposes |
|---|---:|---|
| `api.sleeper.app/lines/available` | 200 | Standard (`normal`) lines, per-side `payout_multiplier` (decimal). **Per leg only.** |
| `api.sleeper.app/lines/available_alt` | 200 | Alternate lines (`alt_*`), per-side multipliers. Per leg only. |
| `api.sleeper.app/payouts` | 200 | Payout templates `all_in`, `all_in_pick_8`, `classic` (version 7). No correlation term. |
| `api.sleeper.app/payouts/flex` | 200 | Flex adjustment factors `adj[n_picks][lost]` plus `max_limit`. No correlation term. |
| `api.sleeper.app/players/nfl` | 200 | Player id -> name map. |
| `api.sleeper.app/players/cfb` | 200 | Player id -> name map. |
| `api.sleeper.app/schedule/nfl/regular/2026` | 200 | Game ids (MNF `NYG @ DET` = `202611611`). |
| `api.sleeper.app/graphql (introspection)` | 200 | Schema metadata only. |
| `api.prizepicks.com/projections` | 403 | Captcha challenge; not bypassed. |
| `partner-api.prizepicks.com/projections` | 429 | Public board (cached midday copy in `data/spl151/` used for comparison; later re-probe returned 429). |
| `api.underdogfantasy.com/v1/over_under_lines` | 200 | Public board, per-leg multipliers only (cached copy used). |
| `parlayplay.io` | 200 | Homepage reachable; no public projections/payout API identified. |
| `api.betr.app` | 404 | No public board at root. |
| `api.dabble.com` | 403 | Forbidden; not bypassed. |
| `api.chalkboard.io` | no response | No response. |

GraphQL schema: `250` queries / `371` mutations. No query name contains `quote`, `correl`, `multiplier` or `preview`. `my_picks_init` unauthenticated: `unauthorized`. The `create_parlay` mutation takes `correlation_config_ids`, `client_possible_multipliers`, `payout_version` and `boost_adjustment_version`, which shows correlation adjustment is computed when an entry is created/priced server-side, not published. We did not call any mutation.

### 1.2 Sleeper public payout tables

| Picks | `all_in` | `classic` top rung | `classic` next rung | Flex `adj` lost0 / lost1 / lost2 |
|---:|---|---|---|---|
| 2 | 2.0 | 1.0 | -0.5 | — / — / — |
| 3 | 5.0 | 2.0 | 0.0 | 2.25 / 1.9 / — |
| 4 | 9.0 | 4.0 | 0.5 | 1.9 / 2.1 / — |
| 5 | 19.0 | 9.0 | 1.0 | 2.236 / 2.925 / 9.49 |
| 6 | 34.0 | 19.0 | 1.5 | 1.61 / 3.1 / 6.9 |
| 7 | 49.0 | 29.0 | 2.0 | 1.5 / 4.5 / 6.5 |
| 8 | 99.0 | 59.0 | 3.0 | 2.05 / 4.5 / 6.5 |

Flex `max_limit`: `{"lost0": "600.00", "lost1": "45.00", "lost2": "10.00"}`. Sleeper prices each leg as decimal odds and the legs multiply, so there is no fixed 25x 6-pick Flex table like PrizePicks; the slip multiplier is a function of the chosen legs' multipliers. Sleeper does not document how `adj` maps onto the product, so we do not infer a Flex payout formula from it. Neither table carries a correlation field.

Published correlation rules elsewhere: Underdog help center "Correlated Picks" says correlated picks (example: Mahomes over passing yards + Kelce over receiving) "decrease your multiplier" and the change "will be displayed when building your entry"; "Shifted Payouts" says a payout shift is a modifier on the entry payout that holds across rungs when a pick voids, which supports testing a proportional all-rung haircut rather than a top-rung-only haircut. ParlayPlay says payouts "are calculated based on the specific combination of picks" and are "always displayed before you submit". PrizePicks says same-game lineups "may have reduced payout rates". None publishes a numeric correlation table.

### 1.3 Sleeper live NFL MNF `NYG @ DET` yardage lines vs Pinnacle/FanDuel (10:12 AM ET) and PrizePicks/Underdog (11:20 AM ET)

| Team | Player | Stat | Sleeper line | Sleeper over/under mult | Sleeper devig P(over) | Pinnacle line (Shin P(over)) | FanDuel line (Shin P(over)) | PrizePicks std | Underdog std |
|---|---|---|---:|---|---:|---|---|---:|---:|
| DET | Sam LaPorta | rec_yds | 42.5 | 1.76 / 1.8 | 50.6% | — | 42.5 (50.1%) | 45.5 | 42.5 |
| NYG | J.J. McCarthy | pass_yds | 223.5 | 1.78 / 1.78 | 50.0% | 223.5 (49.9%) | 223.5 (50.1%) | 223.5 | 223.5 |
| NYG | Malik Nabers | rec_yds | 73.5 | 1.78 / 1.78 | 50.0% | 71.5 (50.1%) | 73.5 (50.1%) | 69.5 | 74.5 |
| NYG | Tyrone Tracy Jr. | rec_yds | 7.5 | 1.73 / 1.83 | 51.4% | 7.5 (51.9%) | 7.5 (51.6%) | 7.5 | 7.5 |
| NYG | Cam Skattebo | rec_yds | 9.5 | 1.82 / 1.74 | 48.9% | 9.5 (48.8%) | 9.5 (48.5%) | 8.5 | 9.5 |
| NYG | Malachi Fields | rec_yds | 39.5 | 1.8 / 1.76 | 49.4% | 39.5 (50.1%) | 39.5 (50.1%) | 40.5 | 39.0 |
| DET | Jared Goff | pass_yds | 258.5 | 1.77 / 1.79 | 50.3% | 260.5 (50.1%) | 260.5 (50.1%) | 257.5 | 257.5 |
| DET | Amon-Ra St. Brown | rec_yds | 68.5 | 1.78 / 1.78 | 50.0% | 67.5 (50.1%) | 67.5 (50.1%) | 67.5 | 67.5 |
| NYG | Isaiah Likely | rec_yds | 54.5 | 1.77 / 1.79 | 50.3% | 53.5 (50.1%) | 53.5 (50.1%) | 52.5 | 53.5 |
| DET | Jameson Williams | rec_yds | 64.5 | 1.78 / 1.78 | 50.0% | — | 64.5 (50.1%) | 64.5 | 64.5 |
| DET | Jahmyr Gibbs | rec_yds | 35.5 | 1.77 / 1.79 | 50.3% | 35.5 (51.6%) | 35.5 (50.1%) | 34.5 | 35.5 |

MNF yardage legs: `11`; over multiplier min/median/max `[1.73, 1.78, 1.82]`; median two-way hold `12.36%`; median devigged P(over) `0.5`. Six median legs multiplied: `31.81x` before any Flex reduction or correlation adjustment.

### 1.4 Sleeper live Dec 28 CFB bowls (Army @ Virginia Tech, Duke @ Arizona) vs PrizePicks/Underdog

No CFB player props were captured from Pinnacle/FanDuel in `data/spl147/`, so CFB is compared with the DFS boards only.

| Team | Player | Stat | Sleeper line | Sleeper over/under mult | Sleeper devig P(over) | PrizePicks std | Underdog std |
|---|---|---|---:|---|---:|---:|---:|
| VT | Marlion Jackson | rec_yds | 24.5 | 1.77 / 1.79 | 50.3% | 25.5 | 25.5 |
| ARMY | Cale Hellums | pass_yds | 41.5 | 1.77 / 1.79 | 50.3% | 45.5 | 45.5 |
| ARMY | Parker Poloskey | rec_yds | 10.5 | 1.78 / 1.78 | 50.0% | 8.5 | — |
| ARMY | Brady Anderson | rec_yds | 6.5 | 1.78 / 1.79 | 50.1% | 7.5 | — |
| VT | Luke Reynolds | rec_yds | 42.5 | 1.83 / 1.73 | 48.6% | 41.5 | 41.5 |
| VT | Ethan Grunkemeyer | pass_yds | 180.5 | 1.78 / 1.78 | 50.0% | 185.5 | 185.5 |
| VT | Jeffrey Overton Jr. | rec_yds | 10.5 | 1.76 / 1.8 | 50.6% | 10.5 | 10.5 |
| VT | Davion Brown | rec_yds | 22.5 | 1.82 / 1.74 | 48.9% | — | — |
| DUKE | Javen Nicholas | rec_yds | 23.5 | 1.77 / 1.8 | 50.4% | 22.5 | — |
| DUKE | Jeremiah Hasley | rec_yds | 28.5 | 1.83 / 1.74 | 48.7% | 28.5 | 28.5 |
| ARIZ | Isaiah Mizell | rec_yds | 76.5 | 1.77 / 1.79 | 50.3% | 73.5 | 73.5 |
| DUKE | Nate Sheppard | rec_yds | 24.5 | 1.82 / 1.74 | 48.9% | 25.5 | 25.5 |
| DUKE | Dan Mahan | pass_yds | 166.5 | 1.75 / 1.81 | 50.8% | 169.5 | 169.5 |
| DUKE | Brody Keefe | rec_yds | 9.5 | 1.82 / 1.75 | 49.0% | 9.5 | — |
| DUKE | Jonah Burton | rec_yds | 30.5 | 1.77 / 1.79 | 50.3% | 28.5 | 28.5 |
| ARIZ | Chris Hunter III | rec_yds | 33.5 | 1.78 / 1.78 | 50.0% | 32.5 | 32.5 |

Dec 28 CFB yardage legs: `16`; over multiplier min/median/max `[1.75, 1.78, 1.83]`; median hold `12.36%`. All CFB yardage legs on Sleeper (`127`): over multiplier `[1.65, 1.78, 1.85]`.

Sleeper lines sit within a few yards of PrizePicks/Underdog/FanDuel and its devigged P(over) is `48.6–51.4%` on every listed leg, so Sleeper is not posting softer lines; its extra cost is the `~12.4%` two-way hold inside the per-leg multipliers. Some Sleeper CFB lines moved between pulls (Cale Hellums passing yards `45.5 -> 42.5 -> 41.5`), so comparisons are time-stamped snapshots.

## Part 2: Stack Topology & Correlation-Haircut Frontier

- **CFB panel:** FBS-vs-FBS games with both teams' causal QB1/REC1/REC2 roles, `1318` games 2022–2026, OOS `819` ({'2024': 280, '2025': 295, '2026': 244}), `132` dates. Roles/lines identical to `b6e2c96` (imported).
- **NFL panel:** nflverse weekly stats, `1584` games 2021–2026, OOS `769` ({'2024': 272, '2025': 272, '2026': 225}), `52` season-week clusters. Roles/causal trailing lines identical to `9104ade` (imported).
- **Calibration:** `oos_exact_50` / `oos_exact_485` shift each role's line so the OOS over rate is ~50% / ~48.5% (CFB residual quantiles as in `b6e2c96`; NFL margin thresholds as in `9104ade`). NFL margins are integer yards, so per-side hit rates are not exactly 50%.
- **Slip construction:** cross-game topologies pair distinct games within the same date (CFB) or season-week (NFL) by cyclic pairing, both team orientations, as in `b6e2c96`.
- **Payouts:** PrizePicks base tables: 6-pick Flex `25/2/0.4`, 3-pick Power `6x`, 3-pick Flex `3/1`, 4-pick Power `10x`, 4-pick Flex `6/1.5`.
- **Haircuts:** (a) top-rung-only: 6/6 pays `25/20/18/15/12x`, 5/6 `2.0x`, 4/6 `0.4x` unchanged; (b) proportional: every rung multiplied by `0.90…0.50`; (c) per-pair: every rung multiplied by `h^k`, `k` = same-team QB–WR pairs (T1 `k=3`, T2 `k=4`, T3 `k=4`, T4 `k=3`, 3-/4-pick `k=2`).
- **Reproduction check:** CFB 6-pick base ROIs match `b6e2c96` exactly (T2 = CFB-6P-B `+56.82%`, T3 = CFB-6P-A `+50.33%`, T1 = CFB-6P-C1 `+44.53%`, T4 = CFB-6P-C2 `+57.35%` at `oos_exact_50`).

### CFB (FBS vs FBS) — `oos_exact_50` (taus {'qb': -5.619, 'r1': -14.0, 'r2': -7.683})

Joint hit distribution (% of slips):

| Topology | Payout | n | P(0) | P(1) | P(2) | P(3) | P(4) | P(5) | P(6) | Leg hit % | All-hit lift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | 1454 | 5.37 | 10.80 | 20.91 | 23.32 | 23.45 | 11.69 | 4.47 | 50.28 | 2.77x |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | 1542 | 3.70 | 12.84 | 22.11 | 23.15 | 19.65 | 13.68 | 4.86 | 50.45 | 2.95x |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | 819 | 4.76 | 13.06 | 20.27 | 23.69 | 20.51 | 13.06 | 4.64 | 49.98 | 2.98x |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | 1542 | 4.21 | 11.41 | 22.50 | 23.15 | 22.76 | 10.90 | 5.06 | 50.29 | 3.13x |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | 1638 | 20.09 | 30.40 | 29.00 | 20.51 | — | — | — | 49.98 | 1.64x |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | 1638 | 20.09 | 30.40 | 29.00 | 20.51 | — | — | — | 49.98 | 1.64x |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | 819 | 11.60 | 22.34 | 33.33 | 20.02 | 12.70 | — | — | 49.97 | 2.04x |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | 819 | 11.60 | 22.34 | 33.33 | 20.02 | 12.70 | — | — | 49.97 | 2.04x |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | 1542 | 12.32 | 21.27 | 32.04 | 21.66 | 12.71 | — | — | 50.29 | 1.99x |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | 1542 | 12.32 | 21.27 | 32.04 | 21.66 | 12.71 | — | — | 50.29 | 1.99x |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | 1274 | 1.41 | 9.42 | 22.68 | 33.20 | 21.12 | 9.65 | 2.51 | 50.37 | 1.54x |

Base ROI and breakeven lookup (compare the app's quoted slip multiplier against these):

| Topology | Payout | Base ROI [95% CI] | By season | Breakeven top rung | Breakeven all-rung scale | k | Breakeven per-pair h |
|---|---|---|---|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | +44.53% [+15.7, +76.3] | 2024: +82.7%, 2025: +24.9%, 2026: +25.8% | 15.04x | 0.692 | 3 | 0.884 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | +56.82% [+25.1, +88.5] | 2024: +84.0%, 2025: +62.4%, 2026: +19.0% | 13.32x | 0.638 | 4 | 0.894 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | +50.33% [+21.7, +80.2] | 2024: +34.5%, 2025: +51.6%, 2026: +67.0% | 14.15x | 0.665 | 4 | 0.903 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | +57.35% [+26.3, +89.1] | 2024: +67.8%, 2025: +57.5%, 2026: +45.2% | 13.66x | 0.635 | 3 | 0.860 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | +23.08% [+11.5, +34.5] | 2024: +29.6%, 2025: +23.1%, 2026: +15.6% | 4.88x | 0.812 | 2 | 0.901 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | -9.46% [-15.1, -3.9] | 2024: -8.4%, 2025: -9.0%, 2026: -11.3% | 3.46x | 1.105 | 2 | 1.051 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | +26.98% [+8.7, +44.7] | 2024: +28.6%, 2025: +22.0%, 2026: +31.1% | 7.88x | 0.787 | 2 | 0.887 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | +6.23% [-5.4, +17.4] | 2024: +6.6%, 2025: +3.2%, 2026: +9.4% | 5.51x | 0.941 | 2 | 0.970 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | +27.11% [+9.8, +44.7] | 2024: +47.2%, 2025: +20.0%, 2026: +12.6% | 7.87x | 0.787 | 2 | 0.887 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | +8.75% [-2.5, +19.9] | 2024: +18.3%, 2025: +4.2%, 2026: +3.2% | 5.31x | 0.919 | 2 | 0.959 |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | -9.45% [-36.6, +19.3] | 2024: -15.7%, 2025: -18.0%, 2026: +8.4% | 28.76x | 1.104 | 0 | — |

Top-rung-only haircut, 6-pick Flex (ROI %):

| Topology | 25x | 20x | 18x | 15x | 12x |
|---|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | +44.53 | +22.17 | +13.23 | -0.18 | -13.59 |
| T2 2-game trios 2x(QB1+WR1+WR2) | +56.82 | +32.50 | +22.78 | +8.18 | -6.41 |
| T3 1-game shootout 3+3 | +50.33 | +27.13 | +17.85 | +3.93 | -9.99 |
| T4 hybrid 4+2 (CFB-6P-C2) | +57.35 | +32.06 | +21.95 | +6.77 | -8.40 |
| CTRL 6 independent legs | -9.45 | -22.01 | -27.03 | -34.57 | -42.10 |

Proportional all-rung haircut (ROI %):

| Topology | Payout | 1.00 | 0.90 | 0.80 | 0.70 | 0.60 | 0.50 |
|---|---|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | +44.53 | +30.07 | +15.62 | +1.17 | -13.28 | -27.74 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | +56.82 | +41.14 | +25.46 | +9.78 | -5.91 | -21.59 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | +50.33 | +35.30 | +20.26 | +5.23 | -9.80 | -24.84 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | +57.35 | +41.62 | +25.88 | +10.15 | -5.59 | -21.32 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | +23.08 | +10.77 | -1.54 | -13.85 | -26.15 | -38.46 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | -9.46 | -18.52 | -27.57 | -36.62 | -45.68 | -54.73 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | +26.98 | +14.29 | +1.59 | -11.11 | -23.81 | -36.51 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | +6.23 | -4.40 | -15.02 | -25.64 | -36.26 | -46.89 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | +27.11 | +14.40 | +1.69 | -11.02 | -23.74 | -36.45 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | +8.75 | -2.12 | -13.00 | -23.87 | -34.75 | -45.62 |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | -9.45 | -18.51 | -27.56 | -36.62 | -45.67 | -54.73 |

Per-pair multiplicative haircut `h^k` on all rungs (ROI %):

| Topology | Payout | k | h=1.00 | 0.95 | 0.90 | 0.85 | 0.80 | 0.75 | 0.70 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | 3 | +44.53 | +23.91 | +5.36 | -11.24 | -26.00 | -39.03 | -50.43 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | 4 | +56.82 | +27.73 | +2.89 | -18.14 | -35.77 | -50.38 | -62.35 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | 4 | +50.33 | +22.44 | -1.37 | -21.53 | -38.42 | -52.43 | -63.91 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | 3 | +57.35 | +34.91 | +14.71 | -3.36 | -19.43 | -33.62 | -46.03 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | 2 | +23.08 | +11.08 | -0.31 | -11.08 | -21.23 | -30.77 | -39.69 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | 2 | -9.46 | -18.29 | -26.66 | -34.59 | -42.06 | -49.07 | -55.64 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | 2 | +26.98 | +14.60 | +2.86 | -8.25 | -18.73 | -28.57 | -37.78 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | 2 | +6.23 | -4.13 | -13.96 | -23.25 | -32.01 | -40.25 | -47.95 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | 2 | +27.11 | +14.71 | +2.96 | -8.16 | -18.65 | -28.50 | -37.72 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | 2 | +8.75 | -1.85 | -11.91 | -21.42 | -30.40 | -38.83 | -46.71 |

### CFB (FBS vs FBS) — `oos_exact_485` (taus {'qb': -3.105, 'r1': -12.6, 'r2': -6.4})

Joint hit distribution (% of slips):

| Topology | Payout | n | P(0) | P(1) | P(2) | P(3) | P(4) | P(5) | P(6) | Leg hit % | All-hit lift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | 1454 | 5.50 | 12.45 | 21.11 | 23.80 | 22.70 | 10.73 | 3.71 | 48.80 | 2.75x |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | 1542 | 4.35 | 13.81 | 22.63 | 23.15 | 19.33 | 12.58 | 4.15 | 48.94 | 3.02x |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | 819 | 5.86 | 13.06 | 21.73 | 23.44 | 19.54 | 12.58 | 3.79 | 48.43 | 2.93x |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | 1542 | 4.60 | 12.52 | 22.96 | 23.86 | 21.73 | 9.73 | 4.60 | 48.87 | 3.38x |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | 1638 | 21.31 | 30.89 | 29.00 | 18.80 | — | — | — | 48.43 | 1.66x |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | 1638 | 21.31 | 30.89 | 29.00 | 18.80 | — | — | — | 48.43 | 1.66x |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | 819 | 12.45 | 23.93 | 32.60 | 19.41 | 11.60 | — | — | 48.44 | 2.11x |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | 819 | 12.45 | 23.93 | 32.60 | 19.41 | 11.60 | — | — | 48.44 | 2.11x |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | 1542 | 12.97 | 22.57 | 32.30 | 20.36 | 11.80 | — | — | 48.87 | 2.07x |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | 1542 | 12.97 | 22.57 | 32.30 | 20.36 | 11.80 | — | — | 48.87 | 2.07x |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | 1274 | 1.88 | 10.67 | 24.25 | 32.42 | 19.39 | 9.34 | 2.04 | 48.82 | 1.51x |

Base ROI and breakeven lookup (compare the app's quoted slip multiplier against these):

| Topology | Payout | Base ROI [95% CI] | By season | Breakeven top rung | Breakeven all-rung scale | k | Breakeven per-pair h |
|---|---|---|---|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | +23.38% [-6.0, +51.9] | 2024: +61.9%, 2025: -0.3%, 2026: +9.2% | 18.70x | 0.810 | 3 | 0.932 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | +36.65% [+8.6, +67.4] | 2024: +80.5%, 2025: +30.4%, 2026: -6.3% | 16.17x | 0.732 | 4 | 0.925 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | +27.59% [+2.2, +51.4] | 2024: +14.6%, 2025: +42.0%, 2026: +25.0% | 17.71x | 0.784 | 4 | 0.941 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | +43.26% [+15.1, +70.8] | 2024: +55.1%, 2025: +38.2%, 2026: +35.6% | 15.61x | 0.698 | 3 | 0.887 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | +12.82% [+1.5, +24.2] | 2024: +23.2%, 2025: +12.9%, 2026: +0.8% | 5.32x | 0.886 | 2 | 0.942 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | -14.59% [-20.3, -9.1] | 2024: -12.1%, 2025: -13.7%, 2026: -18.4% | 3.78x | 1.171 | 2 | 1.082 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | +16.00% [-2.0, +33.0] | 2024: +17.9%, 2025: +15.2%, 2026: +14.8% | 8.62x | 0.862 | 2 | 0.928 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | -1.28% [-12.3, +9.3] | 2024: -1.4%, 2025: -1.9%, 2026: -0.4% | 6.11x | 1.013 | 2 | 1.006 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | +18.03% [-0.2, +35.6] | 2024: +39.6%, 2025: +10.9%, 2026: +1.7% | 8.47x | 0.847 | 2 | 0.920 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | +1.36% [-9.5, +13.3] | 2024: +11.8%, 2025: -1.8%, 2026: -6.8% | 5.88x | 0.987 | 2 | 0.993 |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | -22.54% [-43.5, +0.2] | 2024: -23.2%, 2025: -24.5%, 2026: -19.4% | 36.05x | 1.291 | 0 | — |

Top-rung-only haircut, 6-pick Flex (ROI %):

| Topology | 25x | 20x | 18x | 15x | 12x |
|---|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | +23.38 | +4.81 | -2.61 | -13.76 | -24.90 |
| T2 2-game trios 2x(QB1+WR1+WR2) | +36.65 | +15.90 | +7.60 | -4.85 | -17.30 |
| T3 1-game shootout 3+3 | +27.59 | +8.67 | +1.10 | -10.26 | -21.61 |
| T4 hybrid 4+2 (CFB-6P-C2) | +43.26 | +20.23 | +11.02 | -2.79 | -16.60 |
| CTRL 6 independent legs | -22.54 | -32.75 | -36.83 | -42.95 | -49.07 |

Proportional all-rung haircut (ROI %):

| Topology | Payout | 1.00 | 0.90 | 0.80 | 0.70 | 0.60 | 0.50 |
|---|---|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | +23.38 | +11.05 | -1.29 | -13.63 | -25.97 | -38.31 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | +36.65 | +22.99 | +9.32 | -4.34 | -18.01 | -31.67 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | +27.59 | +14.84 | +2.08 | -10.68 | -23.44 | -36.20 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | +43.26 | +28.93 | +14.60 | +0.28 | -14.05 | -28.37 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | +12.82 | +1.54 | -9.74 | -21.03 | -32.31 | -43.59 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | -14.59 | -23.13 | -31.67 | -40.21 | -48.75 | -57.30 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | +16.00 | +4.40 | -7.20 | -18.80 | -30.40 | -42.00 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | -1.28 | -11.15 | -21.03 | -30.90 | -40.77 | -50.64 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | +18.03 | +6.23 | -5.58 | -17.38 | -29.18 | -40.99 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | +1.36 | -8.77 | -18.91 | -29.05 | -39.18 | -49.32 |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | -22.54 | -30.29 | -38.03 | -45.78 | -53.53 | -61.27 |

Per-pair multiplicative haircut `h^k` on all rungs (ROI %):

| Topology | Payout | k | h=1.00 | 0.95 | 0.90 | 0.85 | 0.80 | 0.75 | 0.70 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | 3 | +23.38 | +5.79 | -10.05 | -24.23 | -36.83 | -47.95 | -57.68 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | 4 | +36.65 | +11.31 | -10.34 | -28.67 | -44.03 | -56.76 | -67.19 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | 4 | +27.59 | +3.93 | -16.29 | -33.39 | -47.74 | -59.63 | -69.36 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | 3 | +43.26 | +22.82 | +4.43 | -12.02 | -26.65 | -39.56 | -50.86 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | 2 | +12.82 | +1.82 | -8.62 | -18.49 | -27.79 | -36.54 | -44.72 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | 2 | -14.59 | -22.92 | -30.82 | -38.29 | -45.34 | -51.96 | -58.15 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | 2 | +16.00 | +4.69 | -6.04 | -16.19 | -25.76 | -34.75 | -43.16 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | 2 | -1.28 | -10.91 | -20.04 | -28.68 | -36.82 | -44.47 | -51.63 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | 2 | +18.03 | +6.52 | -4.40 | -14.72 | -24.46 | -33.61 | -42.17 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | 2 | +1.36 | -8.52 | -17.90 | -26.77 | -35.13 | -42.98 | -50.33 |

### NFL — `oos_exact_50` (taus {'qb': 8.0, 'r1': -1.0, 'r2': -1.0})

Joint hit distribution (% of slips):

| Topology | Payout | n | P(0) | P(1) | P(2) | P(3) | P(4) | P(5) | P(6) | Leg hit % | All-hit lift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | 1140 | 2.63 | 11.14 | 19.12 | 29.39 | 22.72 | 12.46 | 2.54 | 50.99 | 1.45x |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | 1154 | 2.69 | 10.05 | 19.93 | 27.21 | 24.61 | 12.04 | 3.47 | 51.83 | 1.79x |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | 574 | 2.27 | 10.98 | 20.21 | 27.88 | 22.30 | 11.67 | 4.70 | 51.80 | 2.44x |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | 1141 | 2.19 | 10.17 | 22.35 | 27.26 | 23.58 | 11.39 | 3.07 | 51.05 | 1.73x |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | 1330 | 14.96 | 33.01 | 34.36 | 17.67 | — | — | — | 51.58 | 1.29x |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | 1330 | 14.96 | 33.01 | 34.36 | 17.67 | — | — | — | 51.58 | 1.29x |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | 628 | 7.48 | 25.64 | 31.69 | 25.16 | 10.03 | — | — | 51.15 | 1.47x |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | 628 | 7.48 | 25.64 | 31.69 | 25.16 | 10.03 | — | — | 51.15 | 1.47x |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | 1257 | 8.35 | 23.31 | 33.02 | 26.49 | 8.83 | — | — | 51.03 | 1.30x |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | 1257 | 8.35 | 23.31 | 33.02 | 26.49 | 8.83 | — | — | 51.03 | 1.30x |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | 1143 | 1.14 | 8.22 | 20.04 | 31.67 | 24.85 | 11.90 | 2.19 | 52.55 | 1.04x |

Base ROI and breakeven lookup (compare the app's quoted slip multiplier against these):

| Topology | Payout | Base ROI [95% CI] | By season | Breakeven top rung | Breakeven all-rung scale | k | Breakeven per-pair h |
|---|---|---|---|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | -2.40% [-29.3, +26.9] | 2024: -26.2%, 2025: +0.6%, 2026: +22.9% | 25.94x | 1.025 | 3 | 1.008 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | +20.59% [-7.9, +51.5] | 2024: +47.1%, 2025: -15.1%, 2026: +29.8% | 19.06x | 0.829 | 4 | 0.954 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | +49.86% [-2.5, +119.8] | 2024: +102.5%, 2025: +7.5%, 2026: +35.4% | 14.40x | 0.667 | 4 | 0.904 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | +8.90% [-25.2, +45.2] | 2024: -14.1%, 2025: +17.4%, 2026: +27.1% | 22.10x | 0.918 | 3 | 0.972 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | +6.02% [-5.7, +19.0] | 2024: +8.9%, 2025: -1.7%, 2026: +11.7% | 5.66x | 0.943 | 2 | 0.971 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | -12.63% [-18.8, -6.7] | 2024: -11.8%, 2025: -17.5%, 2026: -7.9% | 3.71x | 1.145 | 2 | 1.070 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | +0.32% [-28.6, +31.8] | 2024: +7.1%, 2025: -7.8%, 2026: +1.6% | 9.97x | 0.997 | 2 | 0.998 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | -2.07% [-18.3, +15.8] | 2024: -4.9%, 2025: -3.2%, 2026: +2.7% | 6.21x | 1.021 | 2 | 1.010 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | -11.69% [-27.8, +5.8] | 2024: -22.6%, 2025: -8.1%, 2026: -2.7% | 11.32x | 1.132 | 2 | 1.064 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | -7.28% [-19.7, +5.1] | 2024: -15.4%, 2025: -3.8%, 2026: -1.5% | 6.82x | 1.079 | 2 | 1.038 |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | -11.58% [-32.7, +9.4] | 2024: -26.7%, 2025: -14.5%, 2026: +9.8% | 30.30x | 1.131 | 0 | — |

Top-rung-only haircut, 6-pick Flex (ROI %):

| Topology | 25x | 20x | 18x | 15x | 12x |
|---|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | -2.40 | -15.12 | -20.21 | -27.84 | -35.47 |
| T2 2-game trios 2x(QB1+WR1+WR2) | +20.59 | +3.26 | -3.67 | -14.07 | -24.47 |
| T3 1-game shootout 3+3 | +49.86 | +26.34 | +16.93 | +2.82 | -11.29 |
| T4 hybrid 4+2 (CFB-6P-C2) | +8.90 | -6.43 | -12.57 | -21.77 | -30.97 |
| CTRL 6 independent legs | -11.58 | -22.52 | -26.89 | -33.46 | -40.02 |

Proportional all-rung haircut (ROI %):

| Topology | Payout | 1.00 | 0.90 | 0.80 | 0.70 | 0.60 | 0.50 |
|---|---|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | -2.40 | -12.16 | -21.92 | -31.68 | -41.44 | -51.20 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | +20.59 | +8.53 | -3.53 | -15.59 | -27.65 | -39.71 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | +49.86 | +34.87 | +19.89 | +4.90 | -10.08 | -25.07 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | +8.90 | -1.99 | -12.88 | -23.77 | -34.66 | -45.55 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | +6.02 | -4.59 | -15.19 | -25.79 | -36.39 | -46.99 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | -12.63 | -21.37 | -30.11 | -38.84 | -47.58 | -56.32 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | +0.32 | -9.71 | -19.75 | -29.78 | -39.81 | -49.84 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | -2.07 | -11.86 | -21.66 | -31.45 | -41.24 | -51.04 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | -11.69 | -20.53 | -29.36 | -38.19 | -47.02 | -55.85 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | -7.28 | -16.55 | -25.82 | -35.10 | -44.37 | -53.64 |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | -11.58 | -20.43 | -29.27 | -38.11 | -46.95 | -55.79 |

Per-pair multiplicative haircut `h^k` on all rungs (ROI %):

| Topology | Payout | k | h=1.00 | 0.95 | 0.90 | 0.85 | 0.80 | 0.75 | 0.70 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | 3 | -2.40 | -16.32 | -28.85 | -40.06 | -50.03 | -58.83 | -66.52 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | 4 | +20.59 | -1.78 | -20.88 | -37.05 | -50.61 | -61.84 | -71.05 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | 4 | +49.86 | +22.06 | -1.68 | -21.77 | -38.62 | -52.58 | -64.02 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | 3 | +8.90 | -6.63 | -20.61 | -33.12 | -44.24 | -54.06 | -62.65 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | 2 | +6.02 | -4.32 | -14.13 | -23.40 | -32.15 | -40.37 | -48.05 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | 2 | -12.63 | -21.15 | -29.23 | -36.88 | -44.08 | -50.86 | -57.19 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | 2 | +0.32 | -9.46 | -18.74 | -27.52 | -35.80 | -43.57 | -50.84 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | 2 | -2.07 | -11.62 | -20.68 | -29.25 | -37.32 | -44.91 | -52.01 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | 2 | -11.69 | -20.30 | -28.47 | -36.20 | -43.48 | -50.33 | -56.73 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | 2 | -7.28 | -16.32 | -24.90 | -33.01 | -40.66 | -47.84 | -54.57 |

### NFL — `oos_exact_485` (taus {'qb': 11.0, 'r1': -1.0, 'r2': 0.0})

Joint hit distribution (% of slips):

| Topology | Payout | n | P(0) | P(1) | P(2) | P(3) | P(4) | P(5) | P(6) | Leg hit % | All-hit lift |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | 1140 | 2.81 | 11.05 | 20.00 | 29.65 | 21.84 | 12.19 | 2.46 | 50.51 | 1.48x |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | 1154 | 3.73 | 11.87 | 23.40 | 25.74 | 24.00 | 9.36 | 1.91 | 48.35 | 1.49x |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | 574 | 2.79 | 12.89 | 23.00 | 29.27 | 20.04 | 9.06 | 2.96 | 48.32 | 2.33x |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | 1141 | 2.19 | 10.34 | 23.05 | 27.17 | 23.75 | 10.69 | 2.80 | 50.54 | 1.68x |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | 1330 | 17.44 | 35.04 | 33.23 | 14.29 | — | — | — | 48.12 | 1.28x |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | 1330 | 17.44 | 35.04 | 33.23 | 14.29 | — | — | — | 48.12 | 1.28x |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | 628 | 7.48 | 25.80 | 33.28 | 23.57 | 9.87 | — | — | 50.64 | 1.50x |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | 628 | 7.48 | 25.80 | 33.28 | 23.57 | 9.87 | — | — | 50.64 | 1.50x |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | 1257 | 8.51 | 23.79 | 33.09 | 26.25 | 8.35 | — | — | 50.54 | 1.28x |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | 1257 | 8.51 | 23.79 | 33.09 | 26.25 | 8.35 | — | — | 50.54 | 1.28x |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | 1143 | 1.84 | 10.41 | 23.97 | 30.88 | 22.57 | 9.27 | 1.05 | 48.99 | 0.76x |

Base ROI and breakeven lookup (compare the app's quoted slip multiplier against these):

| Topology | Payout | Base ROI [95% CI] | By season | Breakeven top rung | Breakeven all-rung scale | k | Breakeven per-pair h |
|---|---|---|---|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | -5.47% [-31.1, +22.3] | 2024: -27.8%, 2025: -5.7%, 2026: +21.8% | 27.23x | 1.058 | 3 | 1.019 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | -24.02% [-45.2, +0.1] | 2024: -4.3%, 2025: -63.9%, 2026: -1.7% | 37.60x | 1.316 | 4 | 1.071 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | +0.17% [-37.4, +45.9] | 2024: +71.3%, 2025: -49.2%, 2026: -28.2% | 24.94x | 0.998 | 4 | 1.000 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | +1.00% [-31.9, +38.0] | 2024: -27.0%, 2025: +9.7%, 2026: +25.0% | 24.64x | 0.990 | 3 | 0.997 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | -14.29% [-25.4, -1.9] | 2024: -11.4%, 2025: -21.1%, 2026: -9.7% | 7.00x | 1.167 | 2 | 1.080 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | -23.91% [-29.1, -18.2] | 2024: -21.7%, 2025: -28.7%, 2026: -20.9% | 4.67x | 1.314 | 2 | 1.146 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | -1.27% [-30.1, +28.7] | 2024: +7.1%, 2025: -12.4%, 2026: +1.6% | 10.13x | 1.013 | 2 | 1.006 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | -5.41% [-21.0, +11.5] | 2024: -6.9%, 2025: -8.8%, 2026: +0.3% | 6.55x | 1.057 | 2 | 1.028 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | -16.47% [-32.0, +0.9] | 2024: -31.4%, 2025: -10.3%, 2026: -5.4% | 11.97x | 1.197 | 2 | 1.094 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | -10.50% [-22.8, +1.9] | 2024: -19.7%, 2025: -6.2%, 2026: -4.3% | 7.26x | 1.117 | 2 | 1.057 |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | -46.18% [-61.3, -29.9] | 2024: -56.8%, 2025: -52.7%, 2026: -26.0% | 68.98x | 1.858 | 0 | — |

Top-rung-only haircut, 6-pick Flex (ROI %):

| Topology | 25x | 20x | 18x | 15x | 12x |
|---|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | -5.47 | -17.75 | -22.67 | -30.04 | -37.40 |
| T2 2-game trios 2x(QB1+WR1+WR2) | -24.02 | -33.55 | -37.37 | -43.08 | -48.80 |
| T3 1-game shootout 3+3 | +0.17 | -14.63 | -20.56 | -29.44 | -38.33 |
| T4 hybrid 4+2 (CFB-6P-C2) | +1.00 | -13.02 | -18.63 | -27.05 | -35.46 |
| CTRL 6 independent legs | -46.18 | -51.43 | -53.53 | -56.68 | -59.83 |

Proportional all-rung haircut (ROI %):

| Topology | Payout | 1.00 | 0.90 | 0.80 | 0.70 | 0.60 | 0.50 |
|---|---|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | -5.47 | -14.93 | -24.38 | -33.83 | -43.28 | -52.74 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | -24.02 | -31.62 | -39.22 | -46.81 | -54.41 | -62.01 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | +0.17 | -9.84 | -19.86 | -29.88 | -39.90 | -49.91 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | +1.00 | -9.10 | -19.20 | -29.30 | -39.40 | -49.50 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | -14.29 | -22.86 | -31.43 | -40.00 | -48.57 | -57.14 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | -23.91 | -31.52 | -39.13 | -46.74 | -54.35 | -61.95 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | -1.27 | -11.15 | -21.02 | -30.89 | -40.76 | -50.64 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | -5.41 | -14.87 | -24.33 | -33.79 | -43.25 | -52.71 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | -16.47 | -24.82 | -33.17 | -41.53 | -49.88 | -58.23 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | -10.50 | -19.45 | -28.40 | -37.35 | -46.30 | -55.25 |
| CTRL 6 independent legs | 6-pick Flex 25/2/0.4 | -46.18 | -51.56 | -56.94 | -62.32 | -67.71 | -73.09 |

Per-pair multiplicative haircut `h^k` on all rungs (ROI %):

| Topology | Payout | k | h=1.00 | 0.95 | 0.90 | 0.85 | 0.80 | 0.75 | 0.70 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| T1 3-game pairs 3x(QB1+WR1) | 6-pick Flex 25/2/0.4 | 3 | -5.47 | -18.96 | -31.09 | -41.95 | -51.60 | -60.12 | -67.58 |
| T2 2-game trios 2x(QB1+WR1+WR2) | 6-pick Flex 25/2/0.4 | 4 | -24.02 | -38.11 | -50.15 | -60.34 | -68.88 | -75.96 | -81.76 |
| T3 1-game shootout 3+3 | 6-pick Flex 25/2/0.4 | 4 | +0.17 | -18.41 | -34.28 | -47.71 | -58.97 | -68.30 | -75.95 |
| T4 hybrid 4+2 (CFB-6P-C2) | 6-pick Flex 25/2/0.4 | 3 | +1.00 | -13.41 | -26.37 | -37.97 | -48.29 | -57.39 | -65.36 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Power 6x | 2 | -14.29 | -22.64 | -30.57 | -38.07 | -45.14 | -51.79 | -58.00 |
| T5a 3-pick trio QB1+WR1+WR2 | 3-pick Flex 3/1 | 2 | -23.91 | -31.33 | -38.37 | -45.02 | -51.30 | -57.20 | -62.72 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Power 10x | 2 | -1.27 | -10.90 | -20.03 | -28.67 | -36.82 | -44.47 | -51.62 |
| T5b 4-pick shootout QB1+WR1+oQB1+oWR1 | 4-pick Flex 6/1.5 | 2 | -5.41 | -14.64 | -23.39 | -31.66 | -39.46 | -46.80 | -53.65 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Power 10x | 2 | -16.47 | -24.61 | -32.34 | -39.65 | -46.54 | -53.01 | -59.07 |
| T5c 4-pick 2-game pairs 2x(QB1+WR1) | 4-pick Flex 6/1.5 | 2 | -10.50 | -19.23 | -27.51 | -35.34 | -42.72 | -49.66 | -56.15 |

## How to read the lookup in the app (10 seconds)

1. Build the slip (do not submit) and read the quoted multiplier for a perfect slip, and for 5/6 and 4/6 if shown.
2. If only the top rung is cut: **GO only if the quoted 6/6 multiplier is above the `Breakeven top rung`** for that topology and regime.
3. If the whole slip is scaled (Underdog-style shift): compute `scale = quoted perfect payout / base perfect payout` (PrizePicks base 25x for 6-pick Flex). **GO only if `scale` is above `Breakeven all-rung scale`.** Equivalently, if the cut is per correlated pair, **GO only if the implied per-pair factor is above `Breakeven per-pair h`**.
4. Use the `oos_exact_485` column as the conservative case, because real legs carry vig.

## Caveats

- Calibration uses OOS outcomes to set the ~50%/~48.5% thresholds (same convention as `b6e2c96`); it is a fairness normalization, not a tradable line.
- NFL side A/B marginal hit rates differ (integer-yard margins), which adds noise; NFL CIs are wide.
- Cross-game slips on the same date are dependent; CIs are date/week cluster bootstraps (2,000 resamples).
- Pushes, DNPs and reverted slips are not modeled.
- The per-pair model assumes each same-team QB–WR pair is charged the same factor; real pricing may charge trios, shootouts and cross-team pairs differently.
- Topology 3 (1-game shootout) puts all six legs in one game, which satisfies the 2+ teams requirement on PrizePicks, Underdog and Sleeper because both teams are included.

## Remaining gate

The exact correlation-adjusted slip multiplier for CFB (and for the NFL same-player stack) is still only visible inside a signed-in PrizePicks/Underdog slip builder. Sleeper does not expose it publicly and is a poor substitute (per-leg pricing with ~12.4% hold, no same-player picks).
