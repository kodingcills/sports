"""Layer 1: Z3 SMT proofs of the core safety, leakage, probability, execution and sizing invariants.

Every theorem is proven by counterexample search: the negation of the claim is asserted together with the
model of the production rule and Z3 must answer ``unsat`` (no counterexample exists). The models are built
from the production constants (imported, never retyped) and, where a rule is code structure rather than
arithmetic, from the production AST. Where Python semantics (floats, Decimal, pandas) cannot be encoded
directly, ``test_hypothesis_properties.py`` ties the model to the real function with differential checks.

Sections (see reports/formal-verification.md for the theorem list):
  A  read-only shadow safety (static call graph + Z3 Datalog reachability; runtime guard in string theory)
  B  holdout / spatial out-of-sample guards
  C  probability and bracket normalisation (IEEE-754 binary64 and real arithmetic)
  D  fees, payouts, strict trade-through fills, the :51-:56 cancel window, the 17:00 exclusion
  E  Kelly and exposure sizing
"""

from __future__ import annotations

import ast
import datetime as dt
from pathlib import Path

import pytest
import z3

from sports.backtest import arena_score, holdout, kelly
from sports.contracts import fees
from sports.contracts.schemas import STATIONS
from sports.shadow import client, l2daemon, m4_config, maker_l2

from . import callgraph as cg
from . import fee_model as fm

TIMEOUT_MS = 300_000


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------
def prove(claim, *hyps, timeout_ms: int = TIMEOUT_MS, logic: str | None = None) -> None:
    """Assert ``hyps -> claim`` is valid: ``hyps and not claim`` must be unsat."""
    s = z3.SolverFor(logic) if logic else z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(*hyps)
    s.add(z3.Not(claim))
    r = s.check()
    assert r == z3.unsat, f"not proven ({r}); counterexample: {s.model() if r == z3.sat else s.reason_unknown()}"


def witness(*constraints, timeout_ms: int = TIMEOUT_MS) -> z3.ModelRef:
    """Assert the constraints are satisfiable (used for boundary witnesses and negative controls)."""
    s = z3.Solver()
    s.set("timeout", timeout_ms)
    s.add(*constraints)
    r = s.check()
    assert r == z3.sat, f"expected a witness, got {r}"
    return s.model()


def ordinal(d: dt.date) -> int:
    return d.toordinal()


# ==================================================================================================
# A. Read-only shadow safety
# ==================================================================================================
def datalog_order_reachable(g: cg.Graph) -> z3.CheckSatResult:
    """Least-fixpoint reachability in Z3's Datalog engine: can any order sink be reached from an entry?"""
    ids = {n: i for i, n in enumerate(g.nodes)}
    S = z3.BitVecSort(max(1, len(ids).bit_length()))
    B = z3.BoolSort()
    edge, entry = z3.Function("edge", S, S, B), z3.Function("entry", S, B)
    reach, sink = z3.Function("reach", S, B), z3.Function("sink", S, B)
    bad = z3.Bool("order_endpoint_reachable")
    fp = z3.Fixedpoint()
    fp.set(engine="datalog")
    for r in (edge, entry, reach, sink, bad.decl()):
        fp.register_relation(r)
    x, y = z3.Consts("x y", S)
    fp.declare_var(x, y)
    v = lambda n: z3.BitVecVal(ids[n], S)  # noqa: E731
    for a, b in g.edges:
        fp.fact(edge(v(a), v(b)))
    for e in g.entries:
        fp.fact(entry(v(e)))
    for s in g.sinks:
        fp.fact(sink(v(s)))
    fp.rule(reach(x), entry(x))
    fp.rule(reach(y), [reach(x), edge(x, y)])
    fp.rule(bad, [reach(x), sink(x)])
    return fp.query(bad)


def _inject(module: str, func: str | None, call_src: str, def_src: str = "") -> dict[str, str]:
    """Source override for a negative control: add ``def_src`` and insert ``call_src`` at the top of ``func``."""
    path = cg.module_file(module)
    tree = ast.parse(path.read_text())
    if func is not None:
        cls, _, name = func.rpartition(".")
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and cls and node.name == cls:
                for f in node.body:
                    if isinstance(f, ast.FunctionDef) and f.name == name:
                        f.body.insert(0, ast.parse(call_src).body[0])
            if not cls and node in tree.body and isinstance(node, ast.FunctionDef) and node.name == name:
                node.body.insert(0, ast.parse(call_src).body[0])
    if def_src:
        tree.body.extend(ast.parse(def_src).body)
    return {module: ast.unparse(tree)}


def test_a1_no_order_endpoint_reachable_from_shadow_daemons():
    """THEOREM A1: no Kalshi order-placement / account endpoint call is reachable from the shadow daemons."""
    assert client.PAPER_ONLY is True
    g = cg.build_graph()
    reach = g.reachable()
    # the analysis is not vacuous: the real read path and the fill bookkeeping are in the reachable set
    for n in ("sports.shadow.l2daemon:main", "sports.shadow.l2daemon:KalshiReader.get",
              "sports.shadow.client:ReadOnlySession.request", "sports.shadow.client:ReadOnlySession.send",
              "sports.shadow.l2daemon:L2ShadowDaemon._fill", "sports.shadow.daemon:run",
              "sports.shadow.client:KalshiPublic.orderbook", "sports.backtest.kelly:solve_event"):
        assert n in reach, n
    assert len(g.modules) >= 40 and len(reach) >= 400
    assert g.sinks == {}, f"order / write sinks present in the shadow closure: {g.sinks}"
    assert datalog_order_reachable(g) == z3.unsat


def test_a1_chokepoints_guard_before_forwarding():
    """The only non-literal-method request / send sites run refusal_reason and raise before forwarding."""
    tree = ast.parse(cg.module_file("sports.shadow.client").read_text())
    assert cg.guard_is_first(tree, "ReadOnlySession", "request")
    assert cg.guard_is_first(tree, "ReadOnlySession", "send")
    # ... and a guard removed from either method makes it a reachable sink again
    src = cg.module_file("sports.shadow.client").read_text()
    stripped = src.replace("        why = refusal_reason(request.method, request.url, request.headers)\n"
                           "        if why:\n"
                           "            raise LiveOrderRefused(f\"paper mode: refused {request.method} {request.url}: {why}\")\n", "")
    assert stripped != src
    g = cg.build_graph(overrides={"sports.shadow.client": stripped})
    assert "sports.shadow.client:ReadOnlySession.send" in g.sinks
    assert datalog_order_reachable(g) == z3.sat


NEGATIVE_CONTROLS = [
    # (module, function to call it from, call, definition) -> each must make an order sink reachable
    ("sports.shadow.l2daemon", "main", "_formal_nc_post(None)",
     "def _formal_nc_post(session):\n    return session.post(KALSHI_API + '/portfolio/orders', json={'action': 'buy'})\n"),
    ("sports.shadow.maker_l2", "decide", "_formal_nc_api(None)",
     "def _formal_nc_api(api):\n    return api.create_order(ticker='KXHIGHNY-26DEC20-B40.5', side='yes', count=1)\n"),
    ("sports.contracts.fees", "taker_fee", "_formal_nc_batch(None)",
     "def _formal_nc_batch(api):\n    return api.batch_create_orders([])\n"),
    ("sports.shadow.l2daemon", "L2ShadowDaemon.settlements", "self.kalshi.get('/portfolio/orders/batched')", ""),
    ("sports.shadow.l2daemon", "KalshiReader.get", "self.s.request('POST', KALSHI_API + path)", ""),
    ("sports.shadow.l2daemon", "KalshiReader.get", "getattr(self.s, path)(KALSHI_API)", ""),
    ("sports.shadow.client", "KalshiPublic.orderbook", "self.s.put(f'{KALSHI_API}/portfolio/orders/x/amend')", ""),
]


@pytest.mark.parametrize("module,func,call,defn", NEGATIVE_CONTROLS)
def test_a1_negative_control_detects_injected_order_call(module, func, call, defn):
    """Negative control: an injected, reachable order call is found (Z3 answers sat) with a concrete path."""
    g = cg.build_graph(overrides=_inject(module, func, call, defn))
    assert g.sinks, "injected order call not detected as a sink"
    assert datalog_order_reachable(g) == z3.sat
    paths = [g.path_to(s) for s in g.sinks]
    assert any(p is not None for p in paths)


def test_a1_negative_control_unreachable_order_code_is_not_flagged():
    """Precision control: order code that nothing references is a sink but unreachable (unsat)."""
    g = cg.build_graph(overrides=_inject(
        "sports.shadow.l2daemon", None, "",
        "def _formal_nc_dead(session):\n    return session.post(KALSHI_API + '/portfolio/orders', json={})\n"))
    assert "sports.shadow.l2daemon:_formal_nc_dead" in g.sinks
    assert datalog_order_reachable(g) == z3.unsat


def _path_of(L):
    """`str(url).split("?", 1)[0]` in String theory."""
    q = z3.IndexOf(L, z3.StringVal("?"), 0)
    return z3.If(q >= 0, z3.SubString(L, 0, q), L)


def _frag_hit(path):
    """`frag in u or u.endswith(frag.rstrip("/"))` for some FORBIDDEN_PATH_FRAGMENTS entry."""
    return z3.Or([z3.Or(z3.Contains(path, z3.StringVal(f)), z3.SuffixOf(z3.StringVal(f.rstrip("/")), path))
                  for f in client.FORBIDDEN_PATH_FRAGMENTS])


def _refusal_model(M, L, signed):
    """client.refusal_reason over an upper-cased method M and a lower-cased URL L (String theory)."""
    path = _path_of(L)
    allowed = z3.Or([M == z3.StringVal(m) for m in sorted(client.ReadOnlySession.ALLOWED)])
    return z3.Or(z3.Not(allowed), _frag_hit(path), signed), path


KALSHI_ORDER_TEMPLATES = [  # trade-api v2 order / account endpoints (path after the API root)
    ("/portfolio/orders", ""), ("/portfolio/orders/batched", ""), ("/portfolio/orders/", "{id}"),
    ("/portfolio/orders/", "{id}/amend"), ("/portfolio/orders/", "{id}/decrease"), ("/portfolio/order_groups", ""),
    ("/portfolio/order_groups/", "{id}"), ("/portfolio/positions", ""), ("/portfolio/balance", ""),
    ("/portfolio/fills", ""), ("/communications/rfqs", ""), ("/communications/quotes", ""), ("/api_keys", ""),
]


def test_a2_runtime_guard_refuses_every_write_method():
    """THEOREM A2a: any method other than GET / HEAD is refused, whatever the URL and headers."""
    M, L = z3.Strings("M L")
    signed = z3.Bool("signed")
    refuse, _ = _refusal_model(M, L, signed)
    prove(refuse, M != z3.StringVal("GET"), M != z3.StringVal("HEAD"))
    assert client.ReadOnlySession.ALLOWED == frozenset({"GET", "HEAD"})


@pytest.mark.parametrize("prefix,suffix", KALSHI_ORDER_TEMPLATES)
def test_a2_runtime_guard_refuses_every_order_endpoint(prefix, suffix):
    """THEOREM A2b: every order / account endpoint path is refused for every method, host, id and query.

    Composed from two lemmas (one monolithic query exhausts the string solver): (i) for L = P ++ Q with no
    '?' in P and Q empty or starting with '?', the guard's path is exactly P; (ii) P = host ++ endpoint(id)
    hits a forbidden fragment. refusal_reason refuses whenever the path hits a fragment, whatever the method."""
    L, P, H, ID, Q = z3.Strings("L P H ID Q")
    no_q = lambda s: z3.Not(z3.Contains(s, z3.StringVal("?")))  # noqa: E731
    query_ok = z3.Or(Q == z3.StringVal(""), z3.PrefixOf(z3.StringVal("?"), Q))
    prove(_path_of(L) == P, L == z3.Concat(P, Q), no_q(P), query_ok)  # lemma (i)
    parts = (prefix + suffix).split("{id}")
    pieces = [H, z3.StringVal(parts[0])] + ([ID, z3.StringVal(parts[1])] if len(parts) == 2 else [])
    endpoint = z3.Concat(*[x for x in pieces if not (z3.is_string_value(x) and x.as_string() == "")])
    prove(_frag_hit(P), P == endpoint)  # lemma (ii)
    M = z3.String("M")
    refuse, path = _refusal_model(M, L, z3.Bool("signed"))
    prove(refuse, _frag_hit(path))  # composition: a fragment hit is refused for every method


def test_a2_runtime_guard_refuses_signed_requests():
    """THEOREM A2c: a request carrying a signed / Authorization header is refused even as a public GET."""
    M, L = z3.Strings("M L")
    refuse, _ = _refusal_model(M, L, z3.BoolVal(True))
    prove(refuse, M == z3.StringVal("GET"))


def test_a3_paper_only_configuration():
    """The frozen M4 configuration is paper only: no taker orders, maker fee 0, session type enforced."""
    cfg, _ = m4_config.load_frozen()
    assert client.PAPER_ONLY is True and l2daemon.PAPER_ONLY is True
    assert cfg.execution.taker_orders is False and cfg.execution.touch_fills is False
    assert cfg.execution.maker_fee_rate == 0.0 and cfg.kelly.fee_rate == 0.0
    src = cg.module_file("sports.shadow.l2daemon").read_text()
    assert 'assert isinstance(session, ReadOnlySession), "the shadow reader only accepts a ReadOnlySession"' in src
    assert 'assert PAPER_ONLY, "the shadow daemon is paper-only"' in src


# ==================================================================================================
# B. Holdout and spatial out-of-sample guards
# ==================================================================================================
HOLDOUT_LO, HOLDOUT_HI = dt.date(2026, 8, 21), dt.date(2026, 12, 18)


def test_b0_guard_constants_match_the_preregistration():
    assert holdout.DEV_END == dt.date(2026, 8, 20)
    assert (holdout.HOLDOUT_START, holdout.HOLDOUT_END) == (HOLDOUT_LO, HOLDOUT_HI)
    assert m4_config.BURNED_HOLDOUT == (HOLDOUT_LO, HOLDOUT_HI)
    assert m4_config.DEV_SERIES == frozenset({"KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHDEN"})
    assert m4_config.SPATIAL_HOLDOUT_SERIES == frozenset({"KXHIGHPHIL", "KXHIGHLAX"})


@pytest.mark.parametrize("n", [1, 2, 3, 5, 8])
def test_b1_dev_date_guard_rejects_every_post_dev_date(n):
    """THEOREM B1: a frame passes holdout.assert_dev_frame / m3_dev_diagnosis.assert_dev_dates only if every
    climate date is <= 2026-08-20; in particular no date in 2026-08-21..2026-12-18 ever passes."""
    d = z3.Ints(" ".join(f"d{i}" for i in range(n)))
    mx = z3.Int("max_date")
    is_max = z3.And(z3.And([mx >= x for x in d]), z3.Or([mx == x for x in d]))
    accept = mx <= ordinal(holdout.DEV_END)  # `if d.max() > DEV_END: raise`
    prove(z3.Not(z3.Or([x > ordinal(holdout.DEV_END) for x in d])), is_max, accept)
    prove(z3.Not(z3.Or([z3.And(x >= ordinal(HOLDOUT_LO), x <= ordinal(HOLDOUT_HI)) for x in d])), is_max, accept)
    # boundary witness: the last development date is accepted (the guard is not vacuous)
    witness(is_max, accept, d[0] == ordinal(dt.date(2026, 8, 20)))


def _series_universe() -> list[str]:
    return sorted(set(STATIONS) | m4_config.SPATIAL_HOLDOUT_SERIES | m4_config.DEV_SERIES | {"<any other string>"})


def _m4_accept(watch, excl, fwd, b_lo, b_hi, dev_end, ev_start, entry17, excl17):
    """M4Config._invariants (universe, dates, 17:00) as a Z3 predicate."""
    S = _series_universe()
    return z3.And(
        z3.And([z3.Not(watch[s]) for s in S if s in m4_config.SPATIAL_HOLDOUT_SERIES]),
        z3.And([z3.Implies(watch[s], z3.BoolVal(s in m4_config.DEV_SERIES)) for s in S]),
        z3.And([excl[s] for s in m4_config.SPATIAL_HOLDOUT_SERIES]),
        b_lo == ordinal(m4_config.BURNED_HOLDOUT[0]), b_hi == ordinal(m4_config.BURNED_HOLDOUT[1]),
        fwd > ordinal(m4_config.BURNED_HOLDOUT[1]),
        ev_start == fwd,
        dev_end < ordinal(m4_config.BURNED_HOLDOUT[0]),
        z3.Not(entry17), excl17,
    )


def _m4_vars():
    S = _series_universe()
    watch = {s: z3.Bool(f"watch[{s}]") for s in S}
    excl = {s: z3.Bool(f"excluded[{s}]") for s in S}
    fwd, b_lo, b_hi, dev_end, ev = z3.Ints("forward_start burned_lo burned_hi dev_end eval_start")
    e17, x17 = z3.Bools("entry_has_17 excluded_has_17")
    return watch, excl, fwd, b_lo, b_hi, dev_end, ev, e17, x17


def test_b2_m4_universe_guard_rejects_spatial_holdout_and_non_dev_series():
    """THEOREM B2: an accepted M4 config watches only the five development series, never KXHIGHPHIL /
    KXHIGHLAX, starts after 2026-12-18 and fits the model on dates < 2026-08-21."""
    watch, excl, fwd, b_lo, b_hi, dev_end, ev, e17, x17 = v = _m4_vars()
    acc = _m4_accept(*v)
    for s in ("KXHIGHPHIL", "KXHIGHLAX"):
        prove(z3.Not(watch[s]), acc)
    prove(z3.And([z3.Not(watch[s]) for s in _series_universe() if s not in m4_config.DEV_SERIES]), acc)
    prove(fwd > ordinal(HOLDOUT_HI), acc)
    prove(dev_end <= ordinal(holdout.DEV_END), acc)
    # the real frozen configuration satisfies the model (witness)
    cfg, _ = m4_config.load_frozen()
    u = cfg.universe
    witness(acc, *[watch[s] == (s in u.series) for s in _series_universe()],
            *[excl[s] == (s in u.excluded_series) for s in _series_universe()],
            fwd == ordinal(u.forward_start), dev_end == ordinal(cfg.model.dev_end),
            ev == ordinal(cfg.pass_fail.evaluation_window.start),
            e17 == (17 in cfg.strategy.entry_local_hours), x17 == (17 in cfg.strategy.excluded_entry_local_hours))


def _compare_present(func_src: ast.AST, left: str, right_src: str) -> bool:
    for n in ast.walk(func_src):
        if isinstance(n, ast.Compare) and isinstance(n.ops[0], ast.Lt) and ast.unparse(n.left) == left \
                and ast.unparse(n.comparators[0]) == right_src:
            return True
    return False


def test_b3_shadow_market_filter_never_processes_holdout_dates_or_cities():
    """THEOREM B3: with an accepted config, every market the L2 daemon watches or decides on has a climate
    date >= forward_start (> 2026-12-18: no development or burned-holdout date) and a development series."""
    tree = ast.parse(cg.module_file("sports.shadow.l2daemon").read_text())
    fns = {n.name: n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert _compare_present(fns["refresh_markets"], "cd", "start")  # `if cd < start ...: continue`
    assert "start = self.cfg.universe.forward_start" in ast.unparse(fns["refresh_markets"])
    assert "assert ser not in self.cfg.universe.excluded_series" in ast.unparse(fns["refresh_markets"])
    assert _compare_present(fns["anchors"], "cd", "self.cfg.universe.forward_start")
    watch, excl, fwd, b_lo, b_hi, dev_end, ev, e17, x17 = v = _m4_vars()
    acc = _m4_accept(*v)
    cd = z3.Int("climate_date")
    ser = {s: z3.Bool(f"series_is[{s}]") for s in _series_universe()}
    one_series = z3.And(z3.PbEq([(b, 1) for b in ser.values()], 1))
    processed = z3.And(cd >= fwd, z3.Or([z3.And(ser[s], watch[s]) for s in _series_universe()]))
    prove(cd > ordinal(HOLDOUT_HI), acc, one_series, processed)
    prove(z3.Not(z3.And(cd >= ordinal(HOLDOUT_LO), cd <= ordinal(HOLDOUT_HI))), acc, one_series, processed)
    prove(z3.Or([ser[s] for s in m4_config.DEV_SERIES]), acc, one_series, processed)


# ==================================================================================================
# C. Probability and bracket normalisation
# ==================================================================================================
F64 = z3.Float64()
RNE = z3.RNE()  # numpy / CPython float arithmetic: IEEE-754 binary64, round to nearest even


def _finite(*xs):
    return z3.And([z3.Not(z3.Or(z3.fpIsNaN(x), z3.fpIsInf(x))) for x in xs])


def _f(v: float):
    return z3.FPVal(v, F64)


def test_c1_fp_addition_of_masses_is_monotone():
    """THEOREM C1 (binary64): a, b >= 0 finite -> fl(a + b) >= a and fl(a + b) >= b. Hence every summation
    tree of non-negative masses (np.sum's pairwise sum, np.bincount, np.cumsum) is >= each addend, and running
    cumulative bracket probabilities are non-decreasing across ordered brackets."""
    a, b = z3.FPs("a b", F64)
    s = z3.fpAdd(RNE, a, b)
    prove(z3.And(z3.fpGEQ(s, a), z3.fpGEQ(s, b)), _finite(a, b), z3.fpGEQ(a, _f(0.0)), z3.fpGEQ(b, _f(0.0)),
          logic="QF_FP")


def test_c2_fp_normalised_mass_in_unit_interval():
    """THEOREM C2 (binary64): 0 <= x <= s, s > 0 finite -> fl(x / s) in [0, 1] (no normalised bracket
    probability can leave [0, 1] through rounding; with C1, x <= s holds for every addend of s)."""
    x, s = z3.FPs("x s", F64)
    q = z3.fpDiv(RNE, x, s)
    prove(z3.And(z3.fpGEQ(q, _f(0.0)), z3.fpLEQ(q, _f(1.0))),
          _finite(x, s), z3.fpGEQ(x, _f(0.0)), z3.fpLEQ(x, s), z3.fpGT(s, _f(0.0)), logic="QF_FP")


def test_c3_fp_floored_simplex_is_strictly_interior():
    """THEOREM C3 (binary64, models.common.simplex_normalize): with the production floor P_FLOOR = 1e-6, a
    probability x in [1e-6, 1] and an event total s >= fl(x + 1e-6) (some other bracket is floored at >= 1e-6;
    by C1 any summation order gives this), s finite -> 0 < fl(x / s) < 1 strictly.

    `> 0` is bit-precise. `< 1` is composed (the monolithic bit-precise query does not finish in 10 min):
    (i) bit-precise: rounding (RNE) any real r in [0, 1 - 2^-54) to binary64 gives < 1; IEEE-754 defines
    fl(x / s) as the correctly rounded exact quotient, so it suffices that x / s < 1 - 2^-54;
    (ii) linear real arithmetic: that holds whenever s >= S >= (x + 1e-6)(1 - 2^-53), where the last
    inequality is the IEEE standard rounding model for the addition S = fl(x + 1e-6) (relative error <= 2^-53
    for a normal result; assumed, not re-proven bit by bit)."""
    from sports.models.common import P_FLOOR

    assert P_FLOOR == 1e-6
    x, s = z3.FPs("x s", F64)
    q = z3.fpDiv(RNE, x, s)
    pre = [_finite(x, s), z3.fpGEQ(x, _f(P_FLOOR)), z3.fpLEQ(x, _f(1.0)), z3.fpGEQ(s, z3.fpAdd(RNE, x, _f(P_FLOOR)))]
    prove(z3.fpGT(q, _f(0.0)), *pre, logic="QF_FP")
    u = z3.RealVal(2) ** -53
    r = z3.Real("r")
    prove(z3.fpLT(z3.fpRealToFP(RNE, r, F64), _f(1.0)), r >= 0, r < 1 - u / 2)  # (i)
    xr, sr, S = z3.Reals("xr sr S")
    fr = z3.fpToReal(_f(P_FLOOR))
    prove(xr / sr < 1 - u / 2, xr >= fr, xr <= 1, S >= (xr + fr) * (1 - u), sr >= S)  # (ii)


def test_c4_division_lemma():
    """Lemma for C4: for T > 0, x / T in [0, 1] <=> 0 <= x <= T, x / T in (0, 1) <=> 0 < x < T, and division by T
    is monotone and additive (so sums / cumulative sums of p = w / T are those of w, divided by T)."""
    x, y, T = z3.Reals("x y T")
    prove((z3.And(x / T >= 0, x / T <= 1)) == z3.And(x >= 0, x <= T), T > 0)
    prove((z3.And(x / T > 0, x / T < 1)) == z3.And(x > 0, x < T), T > 0)
    prove((x / T <= y / T) == (x <= y), T > 0)
    prove(x / T + y / T == (x + y) / T, T > 0)


@pytest.mark.parametrize("k", [2, 3, 5, 8, 12, 24])
def test_c4_normalisation_real_arithmetic(k):
    """THEOREM C4 (reals): w_i >= 0 with max_i w_i = 1 (``_piece_probabilities``: w = exp(logm - max logm))
    -> p_i = w_i / T (T = sum w) in [0, 1], sum p = 1, cumulative sums non-decreasing and ending at exactly
    1. Strictly interior (0 < p_i < 1) needs every w_i > 0 (``simplex_normalize``'s floor) and k >= 2.
    Stated through the division lemma as linear facts about w and T (exact for every k)."""
    w = z3.Reals(" ".join(f"w{i}" for i in range(k)))
    T = z3.Sum(w)
    pre = [z3.And([wi >= 0 for wi in w]), z3.And([wi <= 1 for wi in w]), z3.Or([wi == 1 for wi in w])]
    prove(T > 0, *pre)
    prove(z3.And([z3.And(wi >= 0, wi <= T) for wi in w]), *pre)  # p_i in [0, 1]
    cum = [z3.Sum(w[: i + 1]) for i in range(k)]
    prove(z3.And(z3.And([cum[i] <= cum[i + 1] for i in range(k - 1)]), cum[-1] == T), *pre)  # CDF, ends at 1
    if k >= 2:
        prove(z3.And([z3.And(wi > 0, wi < T) for wi in w]), *pre, z3.And([wi >= 1e-6 for wi in w]))
    # what the bracket code does NOT guarantee: exact 0 (and so exact 1) is attainable once a mass is 0,
    # e.g. hard censoring below the running max (logm = -inf -> w = 0)
    witness(*pre, w[0] == 0)
    witness(*pre, w[0] == T)


# ==================================================================================================
# D. Fees, payouts, strict trade-through fills, the cancel window, 17:00
# ==================================================================================================
CMAX = 100_000  # contracts per fill in the proofs (the live rule trades 1; Kelly caps at 10 / $50)


def _fee_vars(unit, rate=fm.TAKER, m=1):
    k, c, q = z3.Ints("k c q")
    G, rn, rd = fm.G, rate.numerator, rate.denominator
    raw = m * rn * c * k * (G - k)
    pc = c * k * rd * G
    u = fm.unit_n(unit, rate)
    # q = ceil((raw + pc) / u) by definition of the ceiling (q * u >= x > (q - 1) * u)
    ceil_def = z3.And(q * u >= raw + pc, (q - 1) * u < raw + pc)
    fee = z3.If(raw == 0, 0, q * u - pc)
    dom = z3.And(k >= 0, k <= G, c >= 0, c <= CMAX)
    return k, c, raw, pc, u, fee, z3.And(dom, ceil_def)


def test_d0_fee_model_constants_are_the_production_ones():
    assert fees.TAKER_FEE_RATE == fees.Decimal("0.07") and fees.MAKER_FEE_RATE == fees.Decimal("0.0175")
    assert fees.DEFAULT_FEE_UNIT == fees.CENT == fees.Decimal("0.01")
    assert fees.MAKER_MULTIPLIER_DEFAULT == 0 and fees.TAKER_MULTIPLIER_WEATHER == 1 and fees.SETTLEMENT_FEE == 0
    assert arena_score.U == fm.G == 20000


@pytest.mark.parametrize("unit", [fees.CENT, fees.CENTICENT], ids=["cent", "centicent"])
def test_d1_taker_fee_nonnegative_and_bounded(unit):
    """THEOREM D1: taker_fee >= 0; never below the exact quadratic fee 0.07 C P (1-P); less than one rounding
    unit above it; hence 0 <= fee < 0.0175 C + unit; fee = 0 iff C P (1-P) = 0; fee + C P is a whole unit."""
    k, c, raw, pc, u, fee, pre = _fee_vars(unit)
    prove(fee >= 0, pre)
    prove(fee >= raw, pre)
    prove(fee < raw + u, pre)
    rn, G = fm.TAKER.numerator, fm.G
    prove(4 * fee < rn * c * G * G + 4 * u, pre)  # 0.07 * C * P(1-P) <= 0.0175 C
    prove((fee == 0) == (raw == 0), pre)
    prove(z3.Implies(raw > 0, (fee + pc) % u == 0), pre)


def test_d2_whole_cent_fee_on_cent_prices_and_the_subpenny_mismatch():
    """THEOREM D2: for whole-cent prices the repo fee equals ceil(0.07 C P (1-P) * 100) / 100 (a whole-cent
    fee). SPEC NOTE: for sub-penny prices the repo rounds fee + position cost (Kalshi formula text), so the
    fee itself is not always a whole number of cents; Z3 returns a concrete witness."""
    k, c, raw, pc, u, fee, pre = _fee_vars(fees.CENT)
    on_cent = k % (fm.G // 100) == 0
    ceil_raw = z3.Int("ceil_raw")
    ceil_raw_def = z3.And(ceil_raw * u >= raw, (ceil_raw - 1) * u < raw)
    prove(fee == ceil_raw * u, pre, on_cent, ceil_raw_def)
    prove(fee % u == 0, pre, on_cent)
    m = witness(pre, z3.Not(on_cent), raw > 0, fee % u != 0, c == 1)
    kk = m.eval(k).as_long()
    assert fm.fee_n(kk, 1, fees.CENT) % fm.unit_n(fees.CENT, fm.TAKER) != 0
    assert fees.taker_fee(fees.Decimal(kk) / fm.G, 1) % fees.CENT != 0


def test_d3_maker_fee_is_zero():
    """THEOREM D3: with the default maker multiplier 0 the maker fee is 0 for every price and size; the live
    rule's settlement net carries no fee term."""
    for unit in (fees.CENT, fees.CENTICENT):
        k, c, raw, pc, u, fee, pre = _fee_vars(unit, rate=fm.MAKER, m=int(fees.MAKER_MULTIPLIER_DEFAULT))
        prove(fee == 0, pre)
    tree = ast.parse(cg.module_file("sports.shadow.maker_l2").read_text())
    settle = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "settle_net")
    assert "fee" not in {getattr(n, "id", getattr(n, "attr", None)) for n in ast.walk(settle)}


def test_d4_strict_trade_through_fills():
    """THEOREM D4: a YES bid at q fills only on a print / best ask strictly below q (never at >= q); a NO bid
    (YES offer at a, NO price 1 - a) only on a print / best bid strictly above a (never at <= a), i.e. a NO
    price strictly below its NO bid. A touch never fills."""
    t, q, bb, ba = z3.Reals("trade_yes_price post_yes_px best_bid best_ask")
    yes_trade, no_trade = t < q, t > q  # maker_l2.trade_fills
    yes_book, no_book = ba < q, bb > q  # maker_l2.book_fills
    prove(z3.Not(yes_trade), t >= q)
    prove(z3.Not(no_trade), t <= q)
    prove(z3.Not(yes_book), ba >= q)
    prove(z3.Not(no_book), bb <= q)
    prove(z3.Not(z3.Or(yes_trade, no_trade)), t == q)  # touch
    n_bid, n_trade = 1 - q, 1 - t
    prove(n_trade < n_bid, no_trade)  # NO side in NO prices: strictly through the NO bid
    # tie the model to the code text
    tree = ast.parse(cg.module_file("sports.shadow.maker_l2").read_text())
    src = {n.name: ast.unparse(n) for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
    assert "return trade_yes_price < o.post_yes_px" in src["trade_fills"]
    assert "return trade_yes_price > o.post_yes_px" in src["trade_fills"]
    assert "best_yes_ask < o.post_yes_px" in src["book_fills"] and "best_yes_bid > o.post_yes_px" in src["book_fills"]


def _fill_sites_gated(tree: ast.Module) -> list[str]:
    """Every `self._fill(...)` call must sit under `if mk.order_live_at(...) and mk.<trade|book>_fills(...)`."""
    parents = {}
    for p in ast.walk(tree):
        for ch in ast.iter_child_nodes(p):
            parents[ch] = p
    bad, n_sites = [], 0
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "_fill":
            n_sites += 1
            p, ok = parents.get(n), False
            while p is not None and not isinstance(p, ast.FunctionDef):
                if isinstance(p, ast.If) and isinstance(p.test, ast.BoolOp) and isinstance(p.test.op, ast.And):
                    calls = {ast.unparse(v.func) for v in p.test.values if isinstance(v, ast.Call)}
                    if "mk.order_live_at" in calls and calls & {"mk.trade_fills", "mk.book_fills"}:
                        ok = True
                p = parents.get(p)
            if not ok:
                bad.append(f"line {n.lineno}")
    assert n_sites >= 2
    return bad


def test_d5_no_fill_inside_the_asos_cancel_window():
    """THEOREM D5: a paper fill is recorded only when order_live_at holds, which excludes every instant from
    hh:51:00 through hh:56:59; hh:50:59 and hh:57:00 remain fillable (the window is exactly :51:00-:56:59)."""
    tree = ast.parse(cg.module_file("sports.shadow.l2daemon").read_text())
    assert _fill_sites_gated(tree) == []
    cfg, _ = m4_config.load_frozen()
    assert maker_l2.CANCEL_MINUTES == tuple(cfg.execution.cancel_window_minutes) == (51, 52, 53, 54, 55, 56)
    T, posted, expires = z3.Ints("ts posted expires")  # epoch seconds (UTC; US offsets are whole hours)
    minute = (T % 3600) / 60
    in_win = z3.Or([minute == m for m in maker_l2.CANCEL_MINUTES])
    live = z3.And(posted < T, T <= expires, z3.Not(in_win))  # maker_l2.order_live_at
    through = z3.Bool("strictly_through")
    fill = z3.And(live, through)
    sec = T % 3600
    prove(z3.Not(fill), sec >= 51 * 60, sec <= 56 * 60 + 59)
    prove(z3.Not(fill), z3.Or([minute == m for m in (51, 52, 53, 54, 55, 56)]))
    witness(fill, sec == 50 * 60 + 59)
    witness(fill, sec == 57 * 60)


def test_d6_no_resting_quote_inside_the_window():
    """THEOREM D6: after any order_lifecycle tick at `now`, no order whose rest window is open is `resting`
    while `now` is inside the cancel window; an order posted inside the window starts `pulled`."""
    st, new = z3.Ints("status new_status")
    RESTING, PULLED, FILLED, EXPIRED = 0, 1, 2, 3
    now, exp, grace = z3.Ints("now expires grace")
    win = z3.Bool("in_window_now")
    nxt = z3.If(z3.And(z3.Or(st == RESTING, st == PULLED), now > exp + grace), EXPIRED,
                z3.If(z3.And(st == RESTING, win, now <= exp), PULLED,
                      z3.If(z3.And(st == PULLED, z3.Not(win), now <= exp), RESTING, st)))
    prove(z3.Not(z3.And(nxt == RESTING, win, now <= exp)), grace >= 0, st >= 0, st <= 3)
    posted_status = z3.If(win, PULLED, RESTING)  # _decide_event
    prove(posted_status != RESTING, win)
    assert l2daemon.EXPIRY_GRACE >= dt.timedelta(0)
    src = ast.unparse(ast.parse(cg.module_file("sports.shadow.l2daemon").read_text()))
    assert "o.status = 'pulled' if pulled else 'resting'" in src
    assert "elif o.status == 'resting' and mk.in_cancel_window(now, cm) and (now <= o.expires_ts):" in src


def test_d7_1700_is_never_an_entry_hour():
    """THEOREM D7: entry_hour_allowed(17, allowed, excluded) is false for every allowed set once 17 is
    excluded (the default and an M4Config invariant), and no accepted M4 config lists 17 as an entry hour."""
    allowed = [z3.Bool(f"allowed[{h}]") for h in range(24)]
    excluded = [z3.Bool(f"excluded[{h}]") for h in range(24)]
    ok = lambda h: z3.And(allowed[h], z3.Not(excluded[h]))  # noqa: E731
    prove(z3.Not(ok(17)), excluded[17])
    watch, excl, fwd, b_lo, b_hi, dev_end, ev, e17, x17 = v = _m4_vars()
    prove(z3.And(z3.Not(e17), x17), _m4_accept(*v))
    assert maker_l2.entry_hour_allowed.__defaults__ == ((17,),)


def test_d8_payout_and_pnl_conservation():
    """THEOREM D8: taker net = payout - cost - fee with payout in {0, C}; YES and NO legs on one market pay
    exactly C together whatever the outcome; maker YES-at-b plus NO-at-(1-a) nets exactly the spread a - b."""
    C, a, b, fee_y, fee_n = z3.Reals("C a b fee_y fee_n")
    yes_won = z3.Bool("outcome_yes")
    pay_y = z3.If(yes_won, C, 0)
    pay_n = z3.If(yes_won, 0, C)
    net_y = pay_y - C * a - fee_y
    net_n = pay_n - C * (1 - b) - fee_n
    pre = [C > 0, 0 < b, b <= a, a < 1, fee_y >= 0, fee_n >= 0]
    prove(pay_y + pay_n == C, *pre)
    prove(net_y + net_n == C * (b - a) - fee_y - fee_n, *pre)  # buying both sides loses spread + fees
    prove(z3.And(net_y <= C * (1 - a), net_y >= -(C * a + fee_y)), *pre)
    # maker_l2.settle_net: (1 if win else 0) - cost, cost = b (YES) or 1 - a (NO)
    mk_y = z3.If(yes_won, 1, 0) - b
    mk_n = z3.If(yes_won, 0, 1) - (1 - a)
    prove(mk_y + mk_n == a - b, *pre)


# ==================================================================================================
# E. Kelly and exposure sizing
# ==================================================================================================
def test_e1_fractional_kelly_bounds_arena_score():
    """THEOREM E1 (arena_score.selective_trades, 0.25x Kelly): with c = a + 0.07 a (1-a), kel = clip((q-c)/(1-c),
    0, 1) and C = floor(f kel B / c + 1e-9): C is a finite integer >= 0; C c <= f B + 1e-9 <= B (+1e-9);
    C = 0 whenever the net expected value per contract q - c <= 0."""
    a, q, f, B, X = z3.Reals("a q f B X")
    C = z3.Int("C")
    r = float(fees.TAKER_FEE_RATE)
    c = a + r * a * (1 - a)
    kel = z3.Real("kel")
    kel_def = z3.Or(z3.And(q - c <= 0, kel == 0),
                    z3.And(q - c > 0, q - c >= 1 - c, kel == 1),
                    z3.And(q - c > 0, q - c < 1 - c, kel * (1 - c) == q - c))
    pre = [a > 0, a < 1, q >= 0, q <= 1, f > 0, f <= 1, B > 0, kel_def, X * c == f * kel * B,
           C == z3.ToInt(X + 1e-9)]
    prove(1 - c > 0, a > 0, a < 1)
    prove(C >= 0, *pre)
    prove(C * c <= f * B + 1e-9, *pre)
    prove(C * c <= B + 1e-9, *pre)
    prove(C == 0, *pre, q - c <= 0)
    pr = arena_score.PREREGISTERED
    assert (pr.kelly_fraction, pr.bankroll, pr.event_cap) == (0.25, 1000, 50)


def test_e1b_event_cost_cap_invariant():
    """THEOREM E1b: the per-event greedy cap keeps the event's cost <= event_cap: if used <= cap before an
    allocation C' = min(C, (cap - used) // fill) with C >= 0, then C' >= 0 and used + C' fill <= cap."""
    used, cap, fill, C = z3.Ints("used cap fill C")
    room = cap - used
    Cp = z3.If(C < room / fill, C, room / fill)
    pre = [used >= 0, used <= cap, fill >= 1, fill < arena_score.U, C >= 0]
    prove(Cp >= 0, *pre)
    prove(used + Cp * fill <= cap, *pre)


def test_e2_lemmas():
    """Lemmas for E2: (i) d >= 0, g <= 0 -> d g <= 0; (ii) with sum p = 1 the gradient of solve_event's
    objective at x = 0 (W_j = B; code: g = p / W, gy = -(g.sum() cy) + g, gn = -(g.sum() cn) + (g.sum() - g))
    is gy_i = (p_i - cy_i) / B and gn_i = ((1 - p_i) - cn_i) / B: the per-contract net EV of each side / B."""
    d, gv, p, sp, cy, cn, B = z3.Reals("d g p sp cy cn B")
    prove(d * gv <= 0, d >= 0, gv <= 0)
    prove(-(sp / B) * cy + p / B == (p - cy) / B, sp == 1, B > 0)
    prove(-(sp / B) * cn + (sp / B - p / B) == ((1 - p) - cn) / B, sp == 1, B > 0)
    prove(((p - cy) / B <= 0) == (p - cy <= 0), B > 0)


@pytest.mark.parametrize("k", [2, 3, 5, 8, 12, 24])
def test_e2_multinomial_kelly_zero_without_edge(k):
    """THEOREM E2 (kelly.solve_event): if no bracket has positive net EV on either side (p_i <= c^Y_i and
    1 - p_i <= c^N_i), the directional derivative of sum_j p_j log W_j at x = 0 is <= 0 in every feasible
    direction d >= 0; by concavity x = 0 (no position) is the global optimum. Composed from the E2 lemmas:
    each term t_i = d_i * (gradient component) is <= 0 (lemma i), so the linear sum is <= 0 for every k."""
    p = z3.Reals(" ".join(f"p{i}" for i in range(k)))
    cy = z3.Reals(" ".join(f"cy{i}" for i in range(k)))
    cn = z3.Reals(" ".join(f"cn{i}" for i in range(k)))
    ty = z3.Reals(" ".join(f"ty{i}" for i in range(k)))  # dy_i * gy_i
    tn = z3.Reals(" ".join(f"tn{i}" for i in range(k)))  # dn_i * gn_i
    no_edge = [*[p[i] - cy[i] <= 0 for i in range(k)], *[(1 - p[i]) - cn[i] <= 0 for i in range(k)]]
    # lemma (ii): gradient components are the EVs (/ B > 0, sign preserved); lemma (i): d >= 0 times <= 0
    terms = [*[z3.Implies(p[i] - cy[i] <= 0, ty[i] <= 0) for i in range(k)],
             *[z3.Implies((1 - p[i]) - cn[i] <= 0, tn[i] <= 0) for i in range(k)]]
    prove(z3.Sum(ty) + z3.Sum(tn) <= 0, z3.Sum(p) == 1, *[x >= 0 for x in p], *no_edge, *terms)


def test_e3_baker_mchale_shrink_stays_on_simplex():
    """THEOREM E3 (kelly.shrink_baker_mchale): s = E2 / (E2 + V) in [0, 1] and p_s = m + s (p - m) is a
    probability vector whenever p and m are."""
    k = 4
    p, m = z3.Reals("p0 p1 p2 p3"), z3.Reals("m0 m1 m2 m3")
    e2, v, s = z3.Reals("e2 v s")
    s_def = z3.If(e2 + v > 0, s * (e2 + v) == e2, s == 0)
    pre = [e2 >= 0, v >= 0, s_def, z3.Sum(p) == 1, z3.Sum(m) == 1, *[x >= 0 for x in p + m]]
    prove(z3.And(s >= 0, s <= 1), *pre)
    ps = [m[i] + s * (p[i] - m[i]) for i in range(k)]
    prove(z3.And(z3.Sum(ps) == 1, z3.And([z3.And(x >= 0, x <= 1) for x in ps])), *pre)


def test_e4_solve_event_box_and_integer_sizes():
    """THEOREM E4: after `np.clip(res.x, 0, ub)` and `floor(x + 1e-9)` every size is an integer in [0, cap]
    (0 where the side is not tradeable), and the synoptic rescale floor(n sc + 1e-9), sc in (0, 1), never
    increases a size."""
    x, ub, sc = z3.Reals("x_opt ub sc")
    cap = z3.Int("cap")
    xc = z3.If(x < 0, 0, z3.If(x > ub, ub, x))
    n = z3.ToInt(xc + 1e-9)
    ok = z3.Bool("side_ok")
    pre = [cap >= 0, ub == z3.If(ok, z3.ToReal(cap), 0)]
    prove(z3.And(n >= 0, n <= cap), *pre)
    prove(n == 0, *pre, z3.Not(ok))
    n2 = z3.ToInt(z3.ToReal(n) * sc + 1e-9)
    prove(z3.And(n2 >= 0, n2 <= n), *pre, sc > 0, sc < 1)
    assert kelly.KellyConfig().depth_cap == 10


def test_report_inventory_is_complete():
    """Guard: this module's theorem docstrings are the report's theorem list (keeps the report honest)."""
    here = Path(__file__).read_text()
    for tag in ("A1", "A2a", "A2b", "A2c", "B1", "B2", "B3", "C1", "C2", "C3", "C4",
                "D1", "D2", "D3", "D4", "D5", "D6", "D7", "D8", "E1", "E1b", "E2", "E3", "E4"):
        assert f"THEOREM {tag}" in here, tag
