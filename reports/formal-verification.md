# Formal verification: safety, leakage, probability, execution and sizing invariants

Branch `formal-verification` (base `main` @ `c881b21`). Suite: `tests/formal/` (`pytest tests/formal/`).
Toolchain: Python 3.12.13, z3-solver 5.5.0, hypothesis 6.177.1. Run time: about 25 s.
No data file, holdout file, date after 2026-08-20 (dev guards) or untouched city was read.
Every input is synthetic, and the shadow configuration is read only from `configs/`.

**Result: 93 passed, 2 xfailed (strict, documented below), 0 failed.**
That is 66 Z3 proof tests plus 27 Hypothesis properties. Each Hypothesis property runs 500 to 1,000 examples. 

## Method

* **Layer 1 (Z3).** Each theorem is proven by counterexample search. Z3 gets the model of the production
  rule plus the negated claim, and must answer `unsat`. Constants are imported from the production modules,
  never retyped. When a rule is code structure rather than arithmetic, the model is checked against the
  production AST (for example the `if mk.order_live_at(...) and mk.trade_fills(...)` guard on every
  `_fill` call). Boundary witnesses (`sat`) show that no guard holds vacuously.
* **Layer 2 (Hypothesis).** Each property calls the real function, and `max_examples` is set explicitly.
  These properties are the differential tie between each Z3 model and the implementation (Decimal money,
  IEEE floats, pandas, duckdb). They also pin edge cases with `@example`:
  * prices 0.01 and 0.99, and tied probabilities;
  * timestamps :50:59, :51:00, :56:59, :57:00 and 17:00;
  * dates 2026-08-20 and 2026-08-21;
  * NaN, inf and 0 inputs.
* **Call graph (theorem A1).** `tests/formal/callgraph.py` parses every `sports.*` module that the shadow
  entry modules import transitively, including function-local imports. It never imports them. The closure
  is 58 modules and 636 functions. Edges over-approximate dynamic dispatch by resolving names: a reference
  to `n` links to every function or method named `n`, and a reference to a class links to all of its
  methods. Of the 636 functions, 561 are reachable from the daemon entry points.
  * Sinks are HTTP mutations, `request`/`urlopen` with a method that is not a literal GET or HEAD, raw
    `send`, order-API names, order or account path literals passed to a call, and constructs that defeat
    static analysis (`exec`, `eval`, `compile`, `__import__`, `import_module`, `getattr(...)(...)`).
  * Reachability is computed as a least fixpoint in Z3's Datalog engine.

## Layer 1: Z3 theorems (all UNSAT = proven)

| # | Theorem | Production source verified | Z3 result |
|---|---|---|---|
| A1 | No order-placement or account endpoint call (`POST /orders`, `create_order`, batch, amend, decrease, `/portfolio`, raw send, dynamic call) is reachable from `l2daemon.main`, `daemon.run`, `shadow.__main__` or any module top level. The analysis is not vacuous: the read path, `_fill` and `solve_event` are all reachable. | `src/sports/shadow/*` and their 58-module import closure; `client.PAPER_ONLY` | UNSAT (no sinks) |
| A1-ctl | Negative controls: an injected reachable `session.post('/portfolio/orders')`, `api.create_order`, `api.batch_create_orders` (in `fees.taker_fee`), `GET /portfolio/orders/batched`, `request('POST', …)`, `getattr(s, x)(…)` or `put(…/amend)` is detected (7/7 SAT, each with a concrete path). An unreferenced order function is flagged as a sink but is unreachable (UNSAT). Removing the guard from `ReadOnlySession.send` makes it a reachable sink (SAT). | same | SAT / UNSAT as expected |
| A1-guard | The only non-literal `request`/`send` sites, `ReadOnlySession.request` and `.send`, run `refusal_reason` and raise before forwarding. | `client.py` (AST) | checked |
| A2a | Every method other than GET or HEAD is refused, for any URL and headers. | `client.refusal_reason`, `ReadOnlySession.ALLOWED` | UNSAT (string theory) |
| A2b | All 13 Kalshi order and account endpoint templates (orders, batched, `{id}`, `{id}/amend`, `{id}/decrease`, order_groups, positions, balance, fills, rfqs, quotes, api_keys) are refused for every method, host, order id and query string. Proven as two lemmas plus a composition: the query split yields the path, and the path hits a forbidden fragment. | `client.refusal_reason`, `FORBIDDEN_PATH_FRAGMENTS` | UNSAT |
| A2c | A signed or `Authorization` request is refused even as a public GET. | `client.refusal_reason` | UNSAT |
| A3 | Paper-only facts: `PAPER_ONLY`, `taker_orders: false`, `touch_fills: false`, maker fee 0, and `KalshiReader` asserts `ReadOnlySession`. | `m4_config.load_frozen`, `l2daemon.py` | checked |
| B1 | A frame of 1 to 8 dates passes the dev guard only if every date is ≤ 2026-08-20. No date in 2026-08-21..2026-12-18 passes. Witness: 2026-08-20 is accepted. | `backtest/holdout.assert_dev_frame`, `analysis/m3_dev_diagnosis.assert_dev_dates` | UNSAT |
| B2 | An accepted M4 config never watches KXHIGHPHIL, KXHIGHLAX or any series outside {NY, CHI, MIA, AUS, DEN}. Its forward start is after 2026-12-18 and its model is fit on dev_end ≤ 2026-08-20. Witness: the real frozen config satisfies the model. | `shadow/m4_config.M4Config._invariants` | UNSAT |
| B3 | Every market the L2 daemon watches or decides on has climate date ≥ forward_start (> 2026-12-18) and a development series. This covers both development and burned-holdout dates. | `l2daemon.refresh_markets`, `L2ShadowDaemon.anchors` (AST + model) | UNSAT |
| C1 | In IEEE binary64, a, b ≥ 0 implies fl(a+b) ≥ a and fl(a+b) ≥ b. So any summation of non-negative masses is at least each addend, and cumulative bracket probabilities never decrease. | float semantics of `np.cumsum` / `bincount` | UNSAT (QF_FP, bit-precise) |
| C2 | In binary64, 0 ≤ x ≤ s with s > 0 implies fl(x/s) ∈ [0, 1]. | `_piece_probabilities`, `simplex_normalize`, `HybridStack.predict` | UNSAT (QF_FP, bit-precise) |
| C3 | With the floor `P_FLOOR` = 1e-6, x ∈ [1e-6, 1] and s ≥ fl(x + 1e-6), we get 0 < fl(x/s) < 1. The `> 0` half is bit-precise. The `< 1` half composes a bit-precise rounding lemma (RNE of any real < 1 − 2⁻⁵⁴ is < 1) with linear arithmetic under the IEEE standard rounding model for one addition, which is assumed rather than re-proven bit by bit (see Limitations). | `models/common.simplex_normalize` | UNSAT |
| C4 | If w ≥ 0 and max w = 1, then p = w/Σw lies in [0, 1], sums to exactly 1, and its cumulative sums never decrease and end at 1 (k = 2..24). Strictly interior iff every w > 0. Exact 0 and exact 1 are attainable (SAT witnesses). | `bracket_math._piece_probabilities` | UNSAT (+ lemma) |
| D1 | Taker fee (both units): fee ≥ 0; fee ≥ the exact 0.07·C·P(1−P); fee < exact + one unit; fee < 0.0175·C + unit; fee = 0 iff C·P(1−P) = 0; fee + C·P is a whole unit. Prices are on the 1/20,000 grid, C ≤ 100,000. | `contracts/fees._quadratic_fee`, `taker_fee` | UNSAT |
| D2 | At whole-cent prices the repo fee equals `ceil(0.07·C·P(1−P)·100)/100` (whole cents). At sub-penny prices it does not: see spec note 1. | `fees.taker_fee` | UNSAT + SAT witness |
| D3 | The maker fee is 0 for every price and size at the default multiplier 0, and `maker_l2.settle_net` has no fee term. | `fees.maker_fee`, `maker_l2.settle_net` | UNSAT |
| D4 | A YES bid at q never fills at a trade or best ask ≥ q. A NO bid (YES offer at q) never fills at a trade or best bid ≤ q, i.e. the NO trade price must be strictly below the NO bid. A touch never fills. | `maker_l2.trade_fills`, `book_fills` | UNSAT |
| D5 | A fill is recorded only under `order_live_at`, which excludes every instant from hh:51:00 through hh:56:59. Both `_fill` sites are gated (AST). Witnesses: :50:59 and :57:00 remain fillable. | `l2daemon._trade_fills` / `_book_fills`, `maker_l2.order_live_at`, `CANCEL_MINUTES` | UNSAT |
| D6 | After any `order_lifecycle` tick, no order with an open rest window is `resting` inside the window, and an order posted inside the window starts `pulled`. | `l2daemon.order_lifecycle`, `_decide_event` | UNSAT |
| D7 | 17:00 is never an entry hour, for any allowed set once 17 is excluded. No accepted config lists it. | `maker_l2.entry_hour_allowed`, `M4Config` | UNSAT |
| D8 | Taker: net = payout − cost − fee, and YES plus NO legs pay exactly C together. Maker: YES at b plus NO at 1−a nets exactly a − b. | `fees.taker_round_trip_to_settlement`, `maker_l2.settle_net` | UNSAT |
| E1 | 0.25× Kelly sizing: C is an integer ≥ 0; C·c_eff ≤ f·B + 1e-9 ≤ B; C = 0 whenever net EV q − c_eff ≤ 0 (c_eff includes the 7% fee). | `backtest/arena_score.selective_trades` | UNSAT |
| E1b | The greedy per-event cap keeps event cost ≤ event_cap ($50), as an inductive invariant. | `arena_score.selective_trades` | UNSAT |
| E2 | Multinomial Kelly: if no side of any bracket has positive net EV, the objective's directional derivative at 0 is ≤ 0 in every feasible direction, so by concavity no position is optimal (k = 2..24; gradient lemmas checked against the code's gradient). | `backtest/kelly.solve_event` | UNSAT |
| E3 | The Baker-McHale shrink s lies in [0, 1], and p_s stays on the simplex. | `kelly.shrink_baker_mchale` | UNSAT |
| E4 | After clip and floor, every size is an integer in [0, cap], and 0 on untradeable sides. The synoptic rescale never increases a size. | `kelly.solve_event`, `m3_score.kelly_trades` | UNSAT |

## Layer 2: Hypothesis properties (real functions)

| Property | Function(s) | Examples | Result |
|---|---|---|---|
| Taker fee equals the exact integer model, and its bounds hold (D1/D2 tie) | `fees.taker_fee` | 1,000 | pass |
| Maker fee is 0; with multiplier 1 it equals the model | `fees.maker_fee` | 600 | pass |
| Float, NaN, ±inf and out-of-range inputs raise | `fees.taker_fee` | 600 | pass |
| Taker round-trip cash conservation (YES + NO pays exactly C) | `fees.taker_round_trip_to_settlement` | 800 | pass |
| Depth walk never exceeds depth or limit; cost and fee are exact sums | `shadow/book.walk_taker` | 600 | pass |
| Maker spread conservation; markout antisymmetry | `maker_l2.settle_net`, `markout`, `mid_move` | 600 | pass |
| Strict trade-through, touches included | `maker_l2.trade_fills`, `book_fills` | 1,000 | pass |
| Window is exactly :51:00–:56:59 | `maker_l2.in_cancel_window`, `order_live_at`, `book.in_adverse_window` | 1,000 | pass |
| Daemon trade fills are strict, live and complete (first qualifying print) | `L2ShadowDaemon._trade_fills` | 800 | pass |
| Daemon book fills are strict and live | `L2ShadowDaemon._book_fills` | 800 | pass |
| Lifecycle never leaves a live quote resting in the window | `L2ShadowDaemon.order_lifecycle` | 800 | pass |
| v1 maker simulator never fills or quotes in the window | `shadow/book.MakerSimulator.step` | 800 | pass after fix (bug 1) |
| 17:00 is never an entry hour; configs listing it are rejected | `entry_hour_allowed`, `M4Config` | 600 | pass |
| Dev date guards raise iff a date is > 2026-08-20 | `holdout.assert_dev_frame`, `m3_dev_diagnosis.assert_dev_dates` | 800 | pass |
| M4 config validation matches the Z3 model exactly | `M4Config.model_validate` | 800 | pass |
| Market refresh admits no holdout date or city | `L2ShadowDaemon.refresh_markets` | 600 | pass |
| Read-only session only ever transmits public reads, via request() and send() | `client.ReadOnlySession`, `refusal_reason` | 800 | pass |
| Bracket probabilities: finite, in [0, 1], sum to 1 ± 1e-12, monotone CDF, exact 0 below the running max | `bracket_math.bracket_probabilities` | 800 | pass |
| Conditional CDF is monotone and bounded | `bracket_math.conditional_cdf` | 600 | pass |
| simplex_normalize contract, NaN/inf/overflow included | `models/common.simplex_normalize` | 1,000 | pass after fix (bug 2) |
| Hybrid stack output is a probability simplex | `models/stack.HybridStack.predict` | 600 | pass |
| Fractional Kelly bounds and cash identity | `arena_score.selective_trades` | 600 | pass |
| solve_event bounds; zero without edge; worst-case loss of the continuous optimum < bankroll | `kelly.solve_event` | 500 | pass |
| Floored Kelly worst-case loss < bankroll at the frozen config ($50, cap 10, taker fee) | `kelly.solve_event` | 500 | pass |
| Shrink stays on the simplex, NaN variance included | `kelly.shrink_baker_mchale` | 600 | pass |
| `decide` follows the pre-registered rule; NaN or None p never trades | `maker_l2.decide` | 600 | pass |
| Floored Kelly < bankroll in general | `kelly.solve_event` | 1 counterexample | **xfail (spec note 3)** |
| Dev simulator window equals the live rule | `analysis/dev_stats.maker_fills` | 1st example fails | **xfail (spec note 2)** |

## Bugs found and fixed (each with a regression test)

1. **`shadow/book.MakerSimulator.step` filled quotes inside the ASOS cancel window.** Fills were processed
   before the adverse-selection cancel. A quote resting from hh:50 therefore filled on the first book seen
   inside :51–:56, for example at 10:51:10.
   * Fix: the cancel now runs first. Inside the window quotes are only cancelled, and fills and new quotes
     happen only outside it.
   * This affects only the v1 shadow (`python -m sports.shadow`). The M4 L2 daemon gates every fill on
     `order_live_at` (D5) and was already correct.
   * Regression tests: `tests/test_shadow.py::test_maker_quote_never_fills_on_a_book_inside_the_window`
     and the Hypothesis property (with an explicit `@example`).
2. **`models/common.simplex_normalize` leaked non-finite "probabilities".** An input of `+inf` produced an
   `inf` entry next to denormal values, because `np.nan_to_num` mapped inf to 1.8e308 in the total. Finite
   inputs whose total overflows came out as silent zeros.
   * Fix: an event with any non-finite input or a non-finite total becomes all-NaN, the same treatment as
     NaN. The result is bit-identical for every finite event, so frozen M3 outputs are unchanged.
   * Production inputs are sigmoid or model outputs in [0, 1], so this was an edge-case contract violation,
     not an observed failure.
   * Regression tests:
     `tests/test_arena_components.py::test_simplex_normalize_non_finite_inputs_give_a_nan_event` and the
     Hypothesis contract.

## Spec notes (reported, not changed)

1. **The whole-cent fee is "fee + position cost rounded up to a cent".** That is the Kalshi formula text
   adopted in `fees.py` (SPEC 4.5).
   * At whole-cent prices this equals `ceil(0.07·C·P(1−P)·100)/100` (D2, proven).
   * At sub-penny prices the fee itself is not a whole number of cents. Example: P = $0.385, C = 1 gives a
     fee of $0.025, where the per-fee ceiling formula gives $0.02. Z3 supplies the witness.
   * Both readings are bounded by D1 (less than one cent above the exact fee). The repo's reading is never
     below the exact fee.
2. **The dev simulator's cancel window is offset by one minute from the live rule.**
   * `dev_stats.maker_fills` ignores 1-minute candles that *end* at :52–:56, i.e. prints in :51:00–:55:59.
     A print at :56:00–:56:59 (candle ending :57) can still fill there.
   * The pre-registered live rule ignores :51:00–:56:59.
   * The live daemon's daily reconciliation replays `maker_fills` with its default window for the realism
     gate. Its simulated fill rate can therefore be slightly above what the live rule allows.
   * Not changed: this is frozen, pre-registered M3/M4 evaluation code. It is recorded as a strict xfail.
     Aligning it means passing `cancel_minutes=(52, …, 57)` in `_reconcile_day`, which needs a
     pre-registration decision.
3. **The Kelly bankroll bound is guaranteed only before integer rounding.**
   * `solve_event`'s barrier keeps wealth positive in every outcome for the continuous optimum (worst-case
     loss < bankroll: property passes).
   * Rounding a fractional hedge leg down to whole contracts can raise the loss of the outcome it hedged by
     d·(1 − c). The guaranteed floored bound is therefore worst-case loss < bankroll + Σ d·(1 − c), which
     is asserted.
   * Toy counterexample (bankroll $1.50, cap 2): the floored worst-case loss is $1.532.
   * At the frozen config ($50, cap 10, 7% fee) no violation appeared in 500 Hypothesis events or 4,000
     extra random events.
   * The M3 cross-city synoptic cap ($60) is applied after rounding, so total exposure stays bounded.
   * Not changed, because it is frozen M3 sizing (the holdout has already been scored).
4. **The dev date guard has no station filter.** `holdout.assert_dev_frame` and `assert_dev_dates` check
   dates only (B1). The spatial holdout (KXHIGHPHIL, KXHIGHLAX) is enforced in code only by `M4Config` and
   the daemon's series filter (B2, B3). In the development pipeline it rests on which cities were ingested.
5. **Probabilities are guaranteed in [0, 1], not (0, 1), except for `simplex_normalize`.**
   * Bracket probabilities can be exactly 0. This is by design: under hard censoring, a bracket below the
     running max is impossible. Probabilities can also be exactly 1 when every other mass underflows.
   * `simplex_normalize` is strictly interior for inputs ≤ 1 and two or more brackets (C3).
   * `HybridStack.predict` is strictly interior only while the log-pool spread ‖w‖₁·ln(10⁶) stays below
     about 36.7 nats. Beyond that, the other brackets' mass drops under 2⁻⁵³ and the top bracket rounds to
     1.0. The property asserts interior values for ‖w‖₁ ≤ 2.5 and allows [0, 1] beyond that.

## Limitations

* **A1 is a sound over-approximation, not a precise analysis.** It is static and name-based, and it
  covers Python source in the `sports.*` closure. Third-party libraries are trusted only through their
  call sites, which are sinks when they write. Runtime refusal (A2) is the second line of defence.
* **C3's `< 1` half relies on one assumption.** It assumes the IEEE standard rounding model for one
  addition, |fl(a) − a| ≤ 2⁻⁵³|a| for normal results. The fully bit-precise query does not terminate in
  10 minutes. All other floating-point theorems (C1, C2, C3 `> 0`, and the rounding lemma) are
  bit-precise.
* **Integer and real models are tied to code by differential tests.** Z3 models of Decimal, numpy and
  pandas code are linked to the implementation by the Hypothesis properties above, not by compilation.

## Regression runs

* `pytest tests/formal/`: 93 passed, 2 xfailed.
* Targeted regressions (`test_shadow_m4`, `test_shadow`, `test_leakage_invariance`, `test_bracket_math`,
  `test_kalshi_contracts`): 233 passed.
* Whole suite excluding `tests/formal` and the three `test_real_data_*` files (which need
  `data/sports.duckdb` and, for M3, holdout scoring): 357 passed, 0 failed, 0 skipped.
