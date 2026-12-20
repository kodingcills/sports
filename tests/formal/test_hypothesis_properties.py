"""Layer 2: Hypothesis property-based tests of the production functions (no data files, no network).

Every property calls the real function. Where a Z3 theorem in ``test_z3_invariants.py`` models a rule,
the matching property here is the differential tie between that model and the implementation (Decimal
money, IEEE floats, pandas / numpy / duckdb code paths). Every property sets ``max_examples`` explicitly
(>= 500) and pins the boundary cases with ``@example``: prices 0.01 / 0.99, tied probabilities,
timestamps :50:59 / :51:00 / :56:59 / :57:00 / 17:00, dates 2026-08-20 / 2026-08-21, NaN / inf / 0.
"""

from __future__ import annotations

import copy
import datetime as dt
import json
import math
import types
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pydantic
import pytest
import requests
from hypothesis import HealthCheck, assume, example, given, settings
from hypothesis import strategies as st

from sports.analysis.dev_stats import maker_fills
from sports.backtest import arena_score, holdout
from sports.backtest.kelly import FEE_RATE as KELLY_FEE_RATE
from sports.backtest.kelly import KellyConfig, shrink_baker_mchale, solve_event, worst_case_loss
from sports.contracts import fees
from sports.contracts.bracket_math import (HARD, Bracket, NumericalPrecisionError, bracket_probabilities,
                                           conditional_cdf, make_grid, normal)
from sports.models.common import P_FLOOR, simplex_normalize
from sports.models.stack import HybridStack, StackConfig
from sports.shadow import client, l2daemon, m4_config
from sports.shadow import maker_l2 as mk
from sports.shadow.book import Book, Level, MakerSimulator, in_adverse_window, walk_taker
from sports.shadow.l2daemon import L2, L2ShadowDaemon

from . import fee_model as fm

UTC = dt.timezone.utc
CFG, _ = m4_config.load_frozen()
RAW_CFG = json.loads(m4_config.CONFIG_PATH.read_text())
DEV_END = holdout.DEV_END


def prop(n: int = 500):
    assert n >= 500
    return settings(max_examples=n, deadline=None, database=None,
                    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much, HealthCheck.data_too_large])


def sec_of_hour(ts: dt.datetime) -> int:
    return ts.minute * 60 + ts.second


def in_window_spec(ts: dt.datetime) -> bool:
    """The pre-registered window: hh:51:00 through hh:56:59."""
    return 51 * 60 <= sec_of_hour(ts) <= 56 * 60 + 59


T0 = dt.datetime(2026, 12, 21, 0, 0, tzinfo=UTC)
instants = st.integers(0, 7 * 86400 - 1).map(lambda s: T0 + dt.timedelta(seconds=s))
grid_k = st.integers(0, fm.G)
cc = st.integers(1, 9999).map(lambda k: Decimal(k) / 10000)  # centicent prices strictly inside (0, 1)


class FakeCon:
    def __init__(self):
        self.calls = []

    def execute(self, sql, params=None):
        self.calls.append((sql, params))
        return self

    def executemany(self, sql, rows):
        self.calls.append((sql, rows))
        return self

    def fetchall(self):
        return []


def fake_daemon(orders=(), cfg=CFG):
    d = types.SimpleNamespace(cfg=cfg, orders={o.order_id: o for o in orders}, con=FakeCon(), markets={},
                              series=tuple(cfg.universe.series), errors=0)
    d._fill = types.MethodType(L2ShadowDaemon._fill, d)
    d._err = lambda where, e: None
    return d


def make_order(side, px, posted, minutes=60, oid="o1"):
    cost = px if side == mk.YES else Decimal(1) - px
    return mk.Order(oid, "KXHIGHNY-26DEC21-B40.5", "KXHIGHNY-26DEC21", posted.date(), 10, side, px, cost, 0.5, px,
                    posted, posted + dt.timedelta(minutes=minutes))


# ==================================================================================================
# D. Fees, payouts and accounting
# ==================================================================================================
@prop(1000)
@given(k=grid_k, c=st.integers(0, 1_000_000), unit=st.sampled_from([fees.CENT, fees.CENTICENT]))
@example(k=200, c=1, unit=fees.CENT)  # $0.01
@example(k=19800, c=1, unit=fees.CENT)  # $0.99
@example(k=10000, c=1, unit=fees.CENT)  # $0.50 -> $0.02 (schedule table)
@example(k=0, c=5, unit=fees.CENT)
@example(k=fm.G, c=5, unit=fees.CENT)
@example(k=7700, c=1, unit=fees.CENT)  # sub-penny price $0.385
def test_taker_fee_matches_the_exact_model_and_bounds(k, c, unit):
    """D1/D2 tie: fees.taker_fee equals the integer model Z3 reasons about, is >= 0, >= the exact quadratic fee
    and < it + one unit."""
    price = Decimal(k) / fm.G
    got = Fraction(fees.taker_fee(price, c, unit=unit))
    assert got == fm.fee_dollars(k, c, unit)
    exact = Fraction(fees.TAKER_FEE_RATE) * c * Fraction(price) * (1 - Fraction(price))
    assert 0 <= exact <= got < exact + Fraction(unit)
    assert (got == 0) == (exact == 0)
    if unit == fees.CENT and k % (fm.G // 100) == 0:  # whole-cent price: a whole-cent fee
        assert got == math.ceil(exact * 100) / Fraction(100)


@prop(600)
@given(k=grid_k, c=st.integers(0, 1_000_000), unit=st.sampled_from([fees.CENT, fees.CENTICENT]))
@example(k=10000, c=1, unit=fees.CENT)
def test_maker_fee_is_zero(k, c, unit):
    """D3 tie: the maker fee (default multiplier 0) is exactly 0; with multiplier 1 it matches the model."""
    price = Decimal(k) / fm.G
    assert fees.maker_fee(price, c, unit=unit) == 0
    assert Fraction(fees.maker_fee(price, c, 1, unit=unit)) == fm.fee_dollars(k, c, unit, rate=fm.MAKER)


@prop(600)
@given(bad=st.one_of(st.floats(allow_nan=True, allow_infinity=True), st.sampled_from(
    [Decimal("NaN"), Decimal("Infinity"), Decimal("-Infinity"), Decimal("-0.01"), Decimal("1.0001"), Decimal("2")])))
@example(bad=float("nan"))
@example(bad=0.0)
def test_fee_rejects_floats_nonfinite_and_out_of_range(bad):
    """NaN / inf / float / out-of-range inputs never produce a fee."""
    with pytest.raises((TypeError, ValueError)):
        fees.taker_fee(bad, 1)
    with pytest.raises((TypeError, ValueError)):
        fees.taker_fee(Decimal("0.5"), bad if not isinstance(bad, Decimal) or not bad.is_finite() else Decimal(-1))


@prop(800)
@given(bk=st.integers(0, 10000), spread=st.integers(0, 10000), c=st.integers(1, 1000), yes=st.booleans(),
       unit=st.sampled_from([fees.CENT, fees.CENTICENT]))
@example(bk=100, spread=9800, c=1, yes=True, unit=fees.CENT)  # bid 0.01 / ask 0.99
@example(bk=0, spread=10000, c=3, yes=False, unit=fees.CENT)  # empty book bounds -> untradeable
@example(bk=5000, spread=0, c=1, yes=True, unit=fees.CENT)  # locked
def test_taker_round_trip_cash_conservation(bk, spread, c, yes, unit):
    """D8 tie: net = payout - cost - fee exactly; cost = C x fill; YES + NO legs pay exactly C together."""
    assume(bk + spread <= 10000)
    bid, ask = Decimal(bk) / 10000, Decimal(bk + spread) / 10000
    legs = {s: fees.taker_round_trip_to_settlement(s, bid, ask, c, yes, unit=unit) for s in ("yes", "no")}
    for s, t in legs.items():
        fill = ask if s == "yes" else 1 - bid
        if not (0 < fill < 1):
            assert t is None
            continue
        assert t.cost == c * t.fill_price and t.fill_price == fill
        assert t.payout in (0, c) and t.payout == (c if (yes if s == "yes" else not yes) else 0)
        assert t.net == t.payout - t.cost - t.fee - fees.SETTLEMENT_FEE
        assert t.fee == fees.taker_fee(fill, c, unit=unit) >= 0
    if legs["yes"] and legs["no"]:
        assert legs["yes"].payout + legs["no"].payout == c
        assert legs["yes"].net + legs["no"].net == c * (bid - ask) - legs["yes"].fee - legs["no"].fee


levels = st.lists(st.tuples(st.integers(1, 99), st.integers(1, 50)), max_size=6, unique_by=lambda x: x[0])


@prop(600)
@given(yb=levels, nb=levels, side=st.sampled_from(["yes", "no"]), qty=st.integers(1, 200),
       limit=st.one_of(st.none(), st.integers(1, 99)))
def test_walk_taker_never_exceeds_depth_or_limit_and_conserves_cost(yb, nb, side, qty, limit):
    book = Book("T", T0, tuple(sorted((Level(Decimal(p) / 100, q) for p, q in yb), key=lambda lv: -lv.price)),
                tuple(sorted((Level(Decimal(p) / 100, q) for p, q in nb), key=lambda lv: -lv.price)))
    lim = None if limit is None else Decimal(limit) / 100
    f = walk_taker(book, side, qty, lim)
    asks = book.yes_asks() if side == "yes" else book.no_asks()
    assert 0 <= f.filled <= min(qty, sum(lv.qty for lv in asks))
    assert f.filled == sum(t for _, t in f.levels)
    assert f.cost == sum(p * t for p, t in f.levels)
    assert f.fees == sum(fees.taker_fee(p, t) for p, t in f.levels) >= 0
    assert all(lim is None or p <= lim for p, _ in f.levels)
    if f.filled:
        assert min(p for p, _ in f.levels) <= f.vwap <= max(p for p, _ in f.levels)


@prop(600)
@given(b=cc, a=cc, res=st.sampled_from(["yes", "no"]), m=cc)
@example(b=Decimal("0.01"), a=Decimal("0.99"), res="yes", m=Decimal("0.5"))
def test_maker_settlement_and_markout_conservation(b, a, res, m):
    """D8 tie: maker YES at b + NO at 1 - a nets exactly a - b in both outcomes (fee 0); markouts are antisymmetric."""
    assume(b <= a)
    assert mk.settle_net(mk.YES, b, res) + mk.settle_net(mk.NO, 1 - a, res) == a - b
    assert mk.markout(mk.YES, m, b) == -mk.markout(mk.NO, m, b)
    assert mk.mid_move(mk.YES, m, b) == -mk.mid_move(mk.NO, m, b)
    with pytest.raises(ValueError):
        mk.settle_net(mk.YES, b, "")


# ==================================================================================================
# D. Strict trade-through fills, the cancel window, 17:00
# ==================================================================================================
@prop(1000)
@given(side=st.sampled_from([mk.YES, mk.NO]), q=cc, t=cc, tie=st.booleans(), bb=st.one_of(st.none(), cc),
       ba=st.one_of(st.none(), cc))
@example(side=mk.YES, q=Decimal("0.01"), t=Decimal("0.01"), tie=True, bb=None, ba=Decimal("0.01"))
@example(side=mk.NO, q=Decimal("0.99"), t=Decimal("0.99"), tie=True, bb=Decimal("0.99"), ba=None)
def test_strict_trade_through(side, q, t, tie, bb, ba):
    """D4 tie: YES bid at q fills only on t < q / ask < q; NO bid (YES offer at q) only on t > q / bid > q."""
    t = q if tie else t
    o = make_order(side, q, T0)
    assert mk.trade_fills(o, t) == ((t < q) if side == mk.YES else (t > q))
    assert mk.book_fills(o, bb, ba) == ((ba is not None and ba < q) if side == mk.YES else (bb is not None and bb > q))
    if t == q:
        assert not mk.trade_fills(o, t)  # a touch never fills


BOUNDARY_TIMES = [T0.replace(hour=16, minute=50, second=59), T0.replace(hour=16, minute=51), T0.replace(hour=16, minute=56, second=59),
                  T0.replace(hour=16, minute=57), T0.replace(hour=17), T0.replace(hour=16, minute=56, second=0)]


@prop(1000)
@given(ts=instants, posted_off=st.integers(-7200, 7200))
@example(ts=BOUNDARY_TIMES[0], posted_off=-600)
@example(ts=BOUNDARY_TIMES[1], posted_off=-600)
@example(ts=BOUNDARY_TIMES[2], posted_off=-600)
@example(ts=BOUNDARY_TIMES[3], posted_off=-600)
@example(ts=BOUNDARY_TIMES[4], posted_off=-600)
def test_cancel_window_is_exactly_51_00_to_56_59(ts, posted_off):
    """D5 tie: in_cancel_window is true exactly on hh:51:00-hh:56:59 and order_live_at is false there."""
    assert mk.in_cancel_window(ts) == in_window_spec(ts) == in_adverse_window(ts)
    o = make_order(mk.YES, Decimal("0.40"), ts + dt.timedelta(seconds=posted_off))
    assert mk.order_live_at(o, ts) == (o.posted_ts < ts <= o.expires_ts and not in_window_spec(ts))


trades = st.lists(st.tuples(st.integers(-900, 4500), st.integers(1, 9999)), max_size=12)


@prop(800)
@given(side=st.sampled_from([mk.YES, mk.NO]), pk=st.integers(1, 9999), post=instants, tr=trades,
       tie_every=st.booleans())
@example(side=mk.YES, pk=4000, post=T0.replace(hour=16, minute=40), tr=[(11 * 60 + 30, 3000), (17 * 60, 3500)],
         tie_every=False)  # print through at :51:30 (ignored), then at :57:00 (fills)
@example(side=mk.NO, pk=6000, post=T0.replace(hour=16, minute=40), tr=[(16 * 60 + 59, 7000)], tie_every=False)
def test_l2daemon_trade_fills_strict_live_and_complete(side, pk, post, tr, tie_every):
    """D4 + D5 on the daemon itself: a fill is recorded iff some print is inside the rest window, outside the
    cancel window and strictly through; the first such print (in time order) is the fill; never in :51-:56."""
    px = Decimal(pk) / 10000
    o = make_order(side, px, post)
    d = fake_daemon([o])
    rows = sorted([(f"t{i}", o.ticker, post + dt.timedelta(seconds=s), px if tie_every else Decimal(k) / 10000,
                    None, Decimal(1), None) for i, (s, k) in enumerate(tr)], key=lambda r: r[2])
    L2ShadowDaemon._trade_fills(d, o.ticker, rows, post + dt.timedelta(hours=3))
    first = next((r for r in rows if o.posted_ts < r[2] <= o.expires_ts and not in_window_spec(r[2])
                  and ((r[3] < px) if side == mk.YES else (r[3] > px))), None)
    if first is None:
        assert o.status == "resting" and o.fill_ts is None
    else:
        assert o.status == "filled" and o.fill_ts == first[2] and not in_window_spec(o.fill_ts)


@prop(800)
@given(side=st.sampled_from([mk.YES, mk.NO]), pk=st.integers(2, 9998), post=instants, off=st.integers(-300, 4000),
       bk=st.integers(1, 9998), spread=st.integers(1, 500))
@example(side=mk.YES, pk=4000, post=T0.replace(hour=16, minute=40), off=11 * 60, bk=3000, spread=500)
@example(side=mk.YES, pk=4000, post=T0.replace(hour=16, minute=40), off=10 * 60 + 59, bk=3000, spread=500)
def test_l2daemon_book_fills_strict_and_live(side, pk, post, off, bk, spread):
    px = Decimal(pk) / 10000
    assume(bk + spread <= 9999)
    bid, ask = Decimal(bk) / 10000, Decimal(bk + spread) / 10000
    o = make_order(side, px, post)
    d = fake_daemon([o])
    ts = post + dt.timedelta(seconds=off)
    book = L2(((bid, Decimal(5)),), ((1 - ask, Decimal(5)),))
    assert (book.yes_bid, book.yes_ask) == (bid, ask)
    L2ShadowDaemon._book_fills(d, o.ticker, book, ts)
    expect = mk.order_live_at(o, ts) and ((ask < px) if side == mk.YES else (bid > px))
    assert (o.status == "filled") == expect
    if expect:
        assert not in_window_spec(ts) and o.fill_ts == ts


statuses = st.sampled_from(["resting", "pulled", "filled", "expired"])


@prop(800)
@given(now=instants, specs=st.lists(st.tuples(statuses, st.integers(-5400, 600), st.integers(1, 120)), min_size=1,
                                    max_size=6))
@example(now=BOUNDARY_TIMES[1], specs=[("resting", -300, 60)])
@example(now=BOUNDARY_TIMES[3], specs=[("pulled", -600, 60)])
@example(now=BOUNDARY_TIMES[2], specs=[("resting", -3600, 60)])
def test_order_lifecycle_never_leaves_a_live_quote_resting_in_the_window(now, specs):
    """D6 tie: after L2ShadowDaemon.order_lifecycle(now), no order with an open rest window is `resting` while
    now is inside :51:00-:56:59, and outside the window every pulled order with an open rest window is re-posted."""
    orders = []
    for i, (stt, off, mins) in enumerate(specs):
        o = make_order(mk.YES, Decimal("0.40"), now + dt.timedelta(seconds=off), mins, oid=f"o{i}")
        o.status = stt
        if stt == "filled":
            o.fill_ts = o.posted_ts
        orders.append(o)
    d = fake_daemon(orders)
    L2ShadowDaemon.order_lifecycle(d, now)
    for o in orders:
        if o.status == "resting" and now <= o.expires_ts:
            assert not in_window_spec(now)
        if o.status == "pulled" and now <= o.expires_ts:
            assert in_window_spec(now)


books = st.lists(st.tuples(st.integers(1, 1200), st.integers(5, 95), st.integers(1, 30), st.integers(1, 3)),
                 min_size=1, max_size=10)


@prop(800)
@given(start=instants, seq=books, p=st.one_of(st.none(), st.floats(0.01, 0.99)))
@example(start=T0.replace(hour=16, minute=50, second=30), seq=[(1, 40, 10, 1), (40, 40, 20, 1)], p=0.6)
@example(start=T0.replace(hour=16, minute=50, second=30), seq=[(1, 40, 10, 1), (30, 40, 1, 1), (390, 40, 1, 1)],
         p=0.6)
def test_maker_simulator_never_fills_or_quotes_in_the_adverse_window(start, seq, p):
    """book.MakerSimulator (shadow v1): no quote is placed or filled at a book time inside hh:51:00-hh:56:59.
    Regression: before the fix a quote resting from :50 filled on the first book inside the window."""
    sim = MakerSimulator(edge=Decimal("0.03"))
    ts = start
    for gap, bid, spread, q in seq:
        ts = ts + dt.timedelta(seconds=gap)
        ask = min(bid + spread, 99)
        bk = Book("T", ts, (Level(Decimal(bid) / 100, q),), (Level(Decimal(100 - ask) / 100, q),))
        for e in sim.step(bk, p):
            if e["action"] in ("fill", "place"):
                assert not in_adverse_window(e["ts"]), e


@prop(600)
@given(h=st.integers(0, 23), allowed=st.sets(st.integers(0, 23)), extra_excl=st.sets(st.integers(0, 23)))
@example(h=17, allowed={6, 10, 14, 17}, extra_excl=set())
def test_1700_is_never_an_entry_hour(h, allowed, extra_excl):
    """D7 tie: entry_hour_allowed never admits 17:00; a config listing 17 as an entry hour is rejected."""
    assert mk.entry_hour_allowed(h, tuple(sorted(allowed))) == (h in allowed and h != 17)
    assert not mk.entry_hour_allowed(17, tuple(sorted(allowed)), tuple(sorted(extra_excl | {17})))
    raw = copy.deepcopy(RAW_CFG)
    raw["strategy"]["entry_local_hours"] = sorted(allowed)
    raw["strategy"]["excluded_entry_local_hours"] = sorted(extra_excl | {17}) if h % 2 else sorted(extra_excl)
    ok = 17 not in allowed and 17 in raw["strategy"]["excluded_entry_local_hours"]
    try:
        m4_config.M4Config.model_validate(raw)
        assert ok
    except pydantic.ValidationError:
        assert not ok


# ==================================================================================================
# B. Holdout and spatial guards
# ==================================================================================================
dates = st.dates(dt.date(2026, 1, 1), dt.date(2027, 6, 30))


@prop(800)
@given(ds=st.lists(dates, min_size=1, max_size=20))
@example(ds=[dt.date(2026, 8, 20)])
@example(ds=[dt.date(2026, 8, 21)])
@example(ds=[dt.date(2026, 1, 1), dt.date(2026, 12, 18)])
@example(ds=[dt.date(2026, 8, 20), dt.date(2026, 8, 21)])
def test_dev_date_guard_rejects_any_date_after_2026_08_20(ds):
    """B1 tie: holdout.assert_dev_frame and m3_dev_diagnosis.assert_dev_dates raise iff a date > 2026-08-20."""
    from sports.analysis.m3_dev_diagnosis import assert_dev_dates

    frame = pd.DataFrame({"climate_date": ds})
    bad = max(ds) > DEV_END
    for guard in (holdout.assert_dev_frame, lambda f: assert_dev_dates(f, "climate_date")):
        if bad:
            with pytest.raises(holdout.HoldoutViolation):
                guard(frame)
        else:
            guard(frame)
    with pytest.raises(holdout.HoldoutViolation):
        assert_dev_dates(frame.iloc[:0], "climate_date")  # an empty frame cannot be certified


ALL_SERIES = sorted(set(l2daemon._ST) | m4_config.SPATIAL_HOLDOUT_SERIES | {"KXHIGHFOO", "kxhighny", ""})


def m4_model_accepts(raw) -> bool:
    """The Z3 model of M4Config._invariants (universe / dates / 17:00) in Python."""
    u, s = raw["universe"], raw["strategy"]
    d = dt.date.fromisoformat
    return (not set(u["series"]) & m4_config.SPATIAL_HOLDOUT_SERIES
            and set(u["series"]) <= m4_config.DEV_SERIES
            and m4_config.SPATIAL_HOLDOUT_SERIES <= set(u["excluded_series"])
            and tuple(map(d, u["burned_holdout"])) == m4_config.BURNED_HOLDOUT
            and d(u["forward_start"]) > m4_config.BURNED_HOLDOUT[1]
            and d(raw["pass_fail"]["evaluation_window"]["start"]) == d(u["forward_start"])
            and d(raw["model"]["dev_end"]) < m4_config.BURNED_HOLDOUT[0]
            and 17 not in s["entry_local_hours"] and 17 in s["excluded_entry_local_hours"])


@prop(800)
@given(series=st.lists(st.sampled_from(ALL_SERIES), unique=True, max_size=8),
       excl=st.lists(st.sampled_from(ALL_SERIES), unique=True, max_size=8),
       fwd=st.dates(dt.date(2026, 8, 1), dt.date(2027, 3, 1)), same_eval=st.booleans(),
       dev_end=st.dates(dt.date(2026, 6, 1), dt.date(2026, 12, 31)))
@example(series=["KXHIGHNY", "KXHIGHPHIL"], excl=["KXHIGHPHIL", "KXHIGHLAX"], fwd=dt.date(2026, 12, 19),
         same_eval=True, dev_end=dt.date(2026, 8, 20))
@example(series=["KXHIGHNY"], excl=["KXHIGHPHIL", "KXHIGHLAX"], fwd=dt.date(2026, 12, 18), same_eval=True,
         dev_end=dt.date(2026, 8, 20))
@example(series=["KXHIGHNY"], excl=["KXHIGHPHIL", "KXHIGHLAX"], fwd=dt.date(2026, 12, 19), same_eval=True,
         dev_end=dt.date(2026, 8, 21))
def test_m4_universe_guard_matches_the_z3_model(series, excl, fwd, same_eval, dev_end):
    """B2 tie: M4Config.model_validate accepts a config iff the Z3 model of its invariants does."""
    raw = copy.deepcopy(RAW_CFG)
    raw["universe"]["series"], raw["universe"]["excluded_series"] = series, excl
    raw["universe"]["forward_start"] = fwd.isoformat()
    raw["pass_fail"]["evaluation_window"]["start"] = (fwd if same_eval else fwd + dt.timedelta(days=1)).isoformat()
    raw["model"]["dev_end"] = dev_end.isoformat()
    try:
        cfg = m4_config.M4Config.model_validate(raw)
        accepted = True
    except pydantic.ValidationError:
        accepted = False
    assert accepted == m4_model_accepts(raw)
    if accepted:
        assert set(cfg.universe.series) <= m4_config.DEV_SERIES and cfg.universe.forward_start > dt.date(2026, 12, 18)


@prop(600)
@given(mk_list=st.lists(st.tuples(st.sampled_from(ALL_SERIES), st.sampled_from(ALL_SERIES), dates), max_size=15))
@example(mk_list=[("KXHIGHNY", "KXHIGHNY", dt.date(2026, 12, 18)), ("KXHIGHNY", "KXHIGHNY", dt.date(2026, 12, 19)),
                  ("KXHIGHNY", "KXHIGHPHIL", dt.date(2026, 12, 20)), ("KXHIGHNY", "KXHIGHNY", dt.date(2026, 8, 20))])
def test_shadow_market_refresh_never_admits_holdout_dates_or_cities(mk_list):
    """B3 tie: L2ShadowDaemon.refresh_markets keeps a market only if its series is watched (development),
    its event ticker belongs to that series and its climate date is >= forward_start (2026-12-19)."""
    by_series: dict[str, list[dict]] = {}
    want = set()
    for i, (ser, ev_ser, cd) in enumerate(mk_list):
        ev = f"{ev_ser}-" + f"{cd:%y%b%d}".upper()
        tk = f"{ev}-B{40 + i}.5"
        by_series.setdefault(ser, []).append({"ticker": tk, "event_ticker": ev, "close_time": "2099-01-01T00:00:00Z"})
        if ser in CFG.universe.series and ev.startswith(ser + "-") and cd >= CFG.universe.forward_start:
            want.add(tk)
    d = fake_daemon()
    d.kalshi = types.SimpleNamespace(open_markets=lambda s: by_series.get(s, []))
    L2ShadowDaemon.refresh_markets(d, T0)
    for rec in d.markets.values():
        assert rec["series"] in m4_config.DEV_SERIES and rec["event_ticker"].startswith(rec["series"] + "-")
        assert rec["climate_date"] >= CFG.universe.forward_start > dt.date(2026, 12, 18)
        assert rec["series"] not in m4_config.SPATIAL_HOLDOUT_SERIES
    assert set(d.markets) == want


# ==================================================================================================
# A. Read-only session
# ==================================================================================================
class RecordingAdapter(requests.adapters.BaseAdapter):
    """Stands in for the network: records what would have been sent."""

    def __init__(self):
        super().__init__()
        self.sent = []

    def send(self, request, **kw):
        self.sent.append((request.method, request.url, dict(request.headers)))
        r = requests.Response()
        r.status_code, r._content, r.url = 200, b"{}", request.url
        return r

    def close(self):
        pass


METHODS = ["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE", "OPTIONS", "get", "post", "Delete", "TRACE", "CONNECT"]
PATHS = ["/markets", "/markets/KXHIGHNY-26DEC21-B40.5/orderbook", "/markets/trades", "/portfolio/orders",
         "/portfolio/orders/batched", "/portfolio/orders/abc/amend", "/portfolio/orders/abc/decrease",
         "/PORTFOLIO/Orders", "/portfolio/balance", "/portfolio/positions", "/communications/rfqs",
         "/communications/quotes", "/api_keys", "/portfolio/order_groups", "/series/KXHIGHNY/markets/X/candlesticks"]


@prop(800)
@given(method=st.one_of(st.sampled_from(METHODS), st.text(min_size=1, max_size=8)),
       path=st.one_of(st.sampled_from(PATHS), st.text(alphabet="abcdefghijklmnopqrstuvwxyz/_-", max_size=30)),
       query=st.sampled_from(["", "?status=open", "?x=/portfolio/orders"]), signed=st.booleans(),
       prepared=st.booleans())
@example(method="POST", path="/portfolio/orders", query="", signed=False, prepared=False)
@example(method="GET", path="/portfolio/orders", query="", signed=False, prepared=True)
@example(method="GET", path="/markets", query="", signed=True, prepared=False)
def test_readonly_session_only_ever_sends_public_reads(method, path, query, signed, prepared):
    """A2 tie: ReadOnlySession refuses (before any I/O) every non GET / HEAD method, every order / account path and
    every signed request, through request() and through send(); whatever reaches the transport is a public read."""
    assume(method.strip() and all(c.isprintable() and not c.isspace() for c in method))
    s = client.ReadOnlySession()
    ad = RecordingAdapter()
    s.mount("https://", ad)
    s.mount("http://", ad)
    url = f"{client.KALSHI_API}{path}{query}"
    hdrs = {"KALSHI-ACCESS-KEY": "k"} if signed else {}
    why = client.refusal_reason(method, url, hdrs)
    try:
        if prepared:
            s.send(requests.Request(method.upper(), url, headers=hdrs).prepare())
        else:
            s.request(method, url, headers=hdrs)
        refused = False
    except client.LiveOrderRefused:
        refused = True
    except (ValueError, requests.exceptions.RequestException):
        assume(False)  # malformed URL text: requests itself rejects it
    assert refused == (why is not None)
    p = path.lower()
    if method.upper() not in ("GET", "HEAD") or signed or any(f in p for f in ("/portfolio", "/orders", "/batched",
                                                                               "/rfqs", "/quotes", "/api_keys")):
        assert refused and ad.sent == []
    for m, u, h in ad.sent:
        assert m in ("GET", "HEAD") and client.refusal_reason(m, u, h) is None


# ==================================================================================================
# C. Probability and bracket normalisation
# ==================================================================================================
@prop(800)
@given(mu=st.floats(-30, 120), sigma=st.floats(0.3, 20), lo=st.integers(-20, 110), n=st.integers(0, 8),
       rm=st.one_of(st.none(), st.floats(-40, 140)), p_set=st.floats(0, 1))
@example(mu=50.0, sigma=3.0, lo=45, n=4, rm=None, p_set=0.0)
@example(mu=50.0, sigma=3.0, lo=45, n=4, rm=60.0, p_set=1.0)
@example(mu=50.0, sigma=3.0, lo=45, n=4, rm=48.5, p_set=0.5)  # running max on a bracket edge
@example(mu=50.0, sigma=0.3, lo=45, n=4, rm=139.0, p_set=0.0)  # censoring far in the upper tail
def test_bracket_probabilities_are_a_cdf_consistent_distribution(mu, sigma, lo, n, rm, p_set):
    """C tie: bracket_probabilities on an open grid: finite, in [0, 1] (exact 0 allowed), sum to 1 within 1e-12,
    non-decreasing cumulative sums; under hard censoring a bracket wholly below the running max is exactly 0."""
    grid = make_grid(lo, lo + 1 + 2 * n)
    p_set = p_set if rm is not None else 0.0
    try:
        p = bracket_probabilities(normal(mu, sigma), grid, rm, HARD, p_already_set=p_set)
    except NumericalPrecisionError:
        pytest.fail("NumericalPrecisionError on an open grid")
    assert np.all(np.isfinite(p)) and np.all(p >= 0) and np.all(p <= 1)
    assert abs(p.sum() - 1) <= 1e-12
    c = np.cumsum(p)
    assert np.all(np.diff(c) >= 0) and abs(c[-1] - 1) <= 1e-12
    if rm is not None:
        for i, b in enumerate(grid):
            if b.upper_edge <= rm:
                assert p[i] == 0.0


@prop(600)
@given(mu=st.floats(-30, 120), sigma=st.floats(0.3, 20), x1=st.floats(-60, 160), dx=st.floats(0, 50),
       rm=st.one_of(st.none(), st.floats(-40, 140)))
@example(mu=50.0, sigma=3.0, x1=50.0, dx=0.0, rm=None)
def test_conditional_cdf_is_monotone_and_bounded(mu, sigma, x1, dx, rm):
    d = normal(mu, sigma)
    a, b = conditional_cdf(d, x1, rm), conditional_cdf(d, x1 + dx, rm)
    assert 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0
    assert a <= b + 1e-15, (a, b)


special = st.sampled_from([np.nan, np.inf, -np.inf, 0.0, -0.0, -1.0, 1.0, 1e-300, 5e-324, P_FLOOR, 1e308])
probs = st.one_of(st.floats(0, 1), special)


@prop(1000)
@given(ps=st.lists(st.tuples(probs, st.integers(0, 3)), min_size=1, max_size=16))
@example(ps=[(0.2, 0), (np.inf, 0), (0.3, 0), (0.5, 1), (0.5, 1)])  # +inf in event 0
@example(ps=[(1e308, 0), (1e308, 0), (0.5, 0)])  # finite inputs whose sum overflows
@example(ps=[(0.0, 0), (0.0, 0)])  # tied zeros -> uniform via the floor
@example(ps=[(0.25, 0), (0.25, 0), (0.25, 0), (0.25, 0)])  # tied
@example(ps=[(np.nan, 0), (0.5, 0)])
def test_simplex_normalize_contract(ps):
    """C3 tie (models.common.simplex_normalize): each event sums to 1 with every value in (0, 1] (strictly < 1
    with >= 2 brackets and inputs <= 1); an event with any non-finite input or a non-finite total is all NaN.
    Regression: +inf used to give an `inf` probability and overflowing totals silent zeros."""
    p = np.array([x for x, _ in ps], dtype="float64")
    raw_codes = np.array([c for _, c in ps])
    codes = pd.factorize(raw_codes)[0]
    out = simplex_normalize(p, codes)
    for e in np.unique(codes):
        m = codes == e
        floored = np.maximum(p[m], P_FLOOR)
        with np.errstate(over="ignore"):
            total_ok = np.isfinite(floored.sum())
        if not np.all(np.isfinite(floored)) or not total_ok:
            assert np.all(np.isnan(out[m]))
            continue
        v = out[m]
        assert np.all(np.isfinite(v)) and np.all(v > 0) and np.all(v <= 1)
        assert abs(v.sum() - 1) <= 1e-12
        if m.sum() >= 2 and np.all(p[m] <= 1):
            assert np.all(v < 1)


@prop(600)
@given(n_ev=st.integers(1, 4), k=st.integers(2, 7), w=st.lists(st.floats(-2, 2), min_size=2, max_size=2),
       seed=st.integers(0, 2**31 - 1), big=st.booleans())
def test_hybrid_stack_outputs_are_a_probability_simplex(n_ev, k, w, seed, big):
    """C tie (models.stack.HybridStack.predict): per event sums to 1, values in [0, 1]. Strictly interior only
    while the log-pool spread |w|_1 * ln(1e6) stays below ~36.7 nats (the others' mass must exceed 2^-53 or the
    top bracket rounds to exactly 1.0): asserted for |w|_1 <= 2.5; with very large weights exact 0 / 1 occur."""
    rng = np.random.default_rng(seed)
    n = n_ev * k
    df = pd.DataFrame({"event_ticker": np.repeat([f"E{i}" for i in range(n_ev)], k), "as_of_ts": "t",
                       "local_hour": 10, "p_market": rng.uniform(0, 1, n), "p_a": rng.uniform(0, 1, n)})
    hs = HybridStack(["p_market", "p_a"], StackConfig(per_hour=False))
    W = np.array([w]) * (400.0 if big else 1.0)
    hs.W, hs.hours_ = W, np.array([0])
    out = hs.predict(df)
    assert np.all(np.isfinite(out)) and np.all(out >= 0) and np.all(out <= 1)
    for e in range(n_ev):
        assert abs(out[e * k:(e + 1) * k].sum() - 1) <= 1e-12
    if not big and np.abs(W).sum() <= 2.5:
        assert np.all(out > 0) and np.all(out < 1)


# ==================================================================================================
# E. Kelly and exposure sizing
# ==================================================================================================
@prop(600)
@given(rows=st.lists(st.tuples(st.integers(0, 3), st.integers(2, 19990), st.integers(2, 2000), st.integers(0, 1),
                               st.one_of(st.floats(0, 1), st.sampled_from([np.nan, 0.0, 1.0]))),
                     min_size=1, max_size=12),
       theta=st.floats(0, 0.2), f=st.floats(0.01, 1), B=st.integers(1, 5000), cap=st.integers(1, 200))
@example(rows=[(0, 200, 2, 1, 0.99), (0, 19798, 2, 0, 0.01)], theta=0.0, f=1.0, B=1000, cap=50)
@example(rows=[(0, 10000, 200, 1, 0.5)], theta=0.0, f=0.25, B=1000, cap=50)  # tied p = price: no edge
def test_fractional_kelly_sizing_bounds(rows, theta, f, B, cap):
    """E1 tie (arena_score.selective_trades, Kelly sizing): integer contracts >= 1 on traded rows; C c_eff <=
    f B (+1e-9); per-event cost <= event_cap; no trade unless q > c_eff (positive net EV incl. fee); cash
    identity net = payout - cost - fee per trade."""
    U = arena_score.U
    n = len(rows)
    bid = np.array([r[1] for r in rows])
    ask = np.minimum(bid + np.array([r[2] for r in rows]), U - 1)
    assume(np.all(ask > bid))
    t = pd.DataFrame({"snapshot_id": np.arange(n), "climate_date": "2026-08-01", "eid": [f"e{r[0]}" for r in rows],
                      "local_hour": 10, "y": [r[3] for r in rows], "fresh": True, "bid_u": bid, "ask_u": ask})
    t["two_sided"] = True
    t["spread"] = (t["ask_u"] - t["bid_u"]) / U
    p = np.array([r[4] for r in rows], dtype="float64")
    cfg = arena_score.SelectiveConfig(theta, None, None, "kelly", kelly_fraction=f, bankroll=B, event_cap=cap)
    tr = arena_score.selective_trades(t, p, cfg, arena_score._FeeTable(fees.CENT))
    r = float(fees.TAKER_FEE_RATE)
    for x in tr.itertuples(index=False):
        assert x.contracts >= 1
        a = x.fill_u / U
        c_eff = a + r * a * (1 - a)
        q = p[x.snapshot_id] if x.side == 1 else 1 - p[x.snapshot_id]
        assert q - c_eff > 0
        assert x.contracts * c_eff <= f * B + 1e-9 * (1 + c_eff)
        assert x.cost_u == x.contracts * x.fill_u and x.fee_u >= 0
        assert x.net_u == (x.contracts * U if x.win else 0) - x.cost_u - x.fee_u
    if len(tr):
        ev = tr.merge(t[["snapshot_id", "eid"]], on="snapshot_id")
        assert (ev.groupby("eid")["cost_u"].sum() <= cap * U).all()


@prop(500)
@given(k=st.integers(2, 6), seed=st.integers(0, 2**31 - 1), bankroll=st.floats(1, 1000), cap=st.integers(1, 20),
       fee_rate=st.sampled_from([0.0, KELLY_FEE_RATE]), no_edge=st.booleans(), tied=st.booleans())
def test_solve_event_sizes_are_bounded_and_zero_without_edge(k, seed, bankroll, cap, fee_rate, no_edge, tied):
    """E2/E4 tie (kelly.solve_event): sizes finite, 0 <= y, n <= cap, 0 where a side is untradeable; the
    continuous optimum leaves positive wealth in every outcome (worst-case loss < bankroll); all zero when no
    side has positive net EV. After rounding down to whole contracts the guaranteed bound is weaker: dropping
    a fraction d of a leg costing c raises the loss of the outcome it hedged by d (1 - c), so the floored
    worst-case loss is < bankroll + sum d (1 - c) (see the xfail below: it can exceed the bankroll)."""
    rng = np.random.default_rng(seed)
    p = np.full(k, 1.0 / k) if tied else rng.dirichlet(np.ones(k))
    bid = rng.uniform(0.01, 0.95, k)
    ask = np.minimum(bid + rng.uniform(0.0, 0.1, k), 0.99)
    if no_edge:  # quotes that leave no positive-EV side: ask >= p and 1 - bid >= 1 - p
        bid = np.clip(p - rng.uniform(0, 0.05, k), 0.001, 0.999)
        ask = np.clip(p + rng.uniform(0, 0.05, k), 0.001, 0.999)
    yes_ok, no_ok = rng.random(k) < 0.8, rng.random(k) < 0.8
    y, n, g = solve_event(p, ask, bid, yes_ok, no_ok, bankroll, cap, fee_rate=fee_rate)
    assert np.all(np.isfinite(y)) and np.all(np.isfinite(n)) and math.isfinite(g)
    assert np.all((y >= 0) & (y <= cap)) and np.all((n >= 0) & (n <= cap))
    assert np.all(y[~yes_ok] == 0) and np.all(n[~no_ok] == 0)
    cy = ask + fee_rate * ask * (1 - ask)
    cn = (1 - bid) + fee_rate * bid * (1 - bid)
    assert worst_case_loss(y, n, cy, cn) < bankroll
    yi, ni = np.floor(y + 1e-9), np.floor(n + 1e-9)
    slack = float(np.clip(y - yi, 0, None) @ (1 - cy) + np.clip(n - ni, 0, None) @ (1 - cn))
    assert worst_case_loss(yi, ni, cy, cn) < bankroll + slack + 1e-9
    if np.all(p <= cy + 1e-12) and np.all(1 - p <= cn + 1e-12):
        assert np.all(yi == 0) and np.all(ni == 0)


@prop(500)
@given(k=st.integers(2, 8), seed=st.integers(0, 2**31 - 1), conc=st.sampled_from([0.3, 1.0, 3.0]),
       noise=st.floats(0, 0.15), spread=st.floats(0.01, 0.08))
def test_floored_kelly_within_bankroll_at_the_frozen_config(k, seed, conc, noise, spread):
    """E (production config, KellyConfig(): bankroll $50, depth cap 10, taker fee): the rounded-down sizes'
    worst-case loss stays below the bankroll on every generated event. Not guaranteed by construction (see
    the xfail below); this checks the frozen configuration empirically."""
    cfg = KellyConfig()
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.ones(k) * conc)
    mid = np.clip(p + rng.normal(0, noise, k) if noise else p, 0.01, 0.99)
    bid, ask = np.clip(mid - spread / 2, 0.01, 0.98), np.clip(mid + spread / 2, 0.02, 0.99)
    ok = np.ones(k, dtype=bool)
    y, n, _ = solve_event(p, ask, bid, ok, ok, cfg.bankroll, cfg.depth_cap)
    cy = ask + KELLY_FEE_RATE * ask * (1 - ask)
    cn = (1 - bid) + KELLY_FEE_RATE * bid * (1 - bid)
    assert worst_case_loss(np.floor(y + 1e-9), np.floor(n + 1e-9), cy, cn) < cfg.bankroll


@pytest.mark.xfail(strict=True, reason="SPEC NOTE (reported): kelly.solve_event keeps every outcome's wealth > 0 "
                   "only for the continuous optimum; rounding a fractional hedge leg down to whole contracts can "
                   "push the worst-case loss above the bankroll (toy scale: bankroll $1.50, cap 2)")
def test_floored_kelly_worst_case_loss_below_bankroll_counterexample():
    p, ask, bid = np.array([0.10721994, 0.89278006]), np.array([0.22365406, 0.76612304]), np.array([0.16594745, 0.68850799])
    y, n, _ = solve_event(p, ask, bid, np.array([True, True]), np.array([False, True]), 1.5, 2, fee_rate=0.0)
    assert worst_case_loss(y, n, ask, 1 - bid) < 1.5  # continuous optimum: fine
    assert worst_case_loss(np.floor(y + 1e-9), np.floor(n + 1e-9), ask, 1 - bid) < 1.5  # floored: fails


@prop(600)
@given(k=st.integers(2, 8), seed=st.integers(0, 2**31 - 1), nan_var=st.booleans(), zero=st.booleans())
def test_baker_mchale_shrink_stays_on_the_simplex(k, seed, nan_var, zero):
    rng = np.random.default_rng(seed)
    p, m = rng.dirichlet(np.ones(k)), rng.dirichlet(np.ones(k))
    if zero:
        m = p.copy()
    var = rng.uniform(0, 0.01, k)
    if nan_var:
        var[0] = np.nan
    ps, s = shrink_baker_mchale(p, m, var)
    assert 0.0 <= s <= 1.0 and np.all(np.isfinite(ps))
    assert np.all(ps >= -1e-15) and np.all(ps <= 1 + 1e-15) and abs(ps.sum() - 1) <= 1e-12


@prop(600)
@given(p=st.one_of(st.none(), st.floats(0, 1), st.just(float("nan"))), b=cc, a=cc, theta=st.floats(0.001, 0.49))
@example(p=0.5, b=Decimal("0.48"), a=Decimal("0.52"), theta=0.02)  # p at the mid: no edge
@example(p=0.60, b=Decimal("0.58"), a=Decimal("0.62"), theta=0.02)  # p - b == theta exactly
@example(p=float("nan"), b=Decimal("0.40"), a=Decimal("0.60"), theta=0.02)
def test_decide_follows_the_preregistered_rule(p, b, a, theta):
    d = mk.decide(p, b, a, theta)
    if p is None or a <= b or (isinstance(p, float) and math.isnan(p)):
        assert d.side == 0
        return
    mid = float((a + b) / 2)
    if d.side == mk.YES:
        assert p > mid and p - float(b) >= theta - 1e-12 and d.post_yes_px == b and d.cost == b
    elif d.side == mk.NO:
        assert p < mid and float(a) - p >= theta - 1e-12 and d.post_yes_px == a and d.cost == 1 - a
    else:
        assert not (p > mid and p - float(b) >= theta - 1e-12) and not (p < mid and float(a) - p >= theta - 1e-12)


# ==================================================================================================
# Spec mismatch (reported, not silently weakened): dev simulator vs live cancel window
# ==================================================================================================
@pytest.mark.xfail(strict=True, reason="SPEC MISMATCH (reported): dev_stats.maker_fills, replayed by the live daemon's "
                   "daily reconciliation, ignores only candles ending :52-:56, so a print at hh:56:00-hh:56:59 (candle "
                   "ending :57) can fill there while the pre-registered live rule ignores :51:00-:56:59")
@prop(500)
@given(sec=st.integers(56 * 60 + 1, 56 * 60 + 59), pk=st.integers(1000, 9000), side=st.sampled_from([1, -1]))
def test_dev_simulator_cancel_window_matches_the_live_rule(sec, pk, side):
    px = pk / 10000
    as_of = pd.Timestamp("2026-08-01 16:30:00")
    orders = pd.DataFrame({"snapshot_id": [1], "market_ticker": ["T"], "as_of_ts": [as_of], "side": [side],
                           "post_yes_px": [px], "mid0": [px], "payoff": [1.0], "fill": [px]})
    end = as_of.floor("h") + pd.Timedelta(seconds=sec)
    candle_end = end.ceil("min")  # Kalshi 1-minute candle covering the print (inclusive end)
    trade = px - 0.01 if side == 1 else px + 0.01
    c1 = pd.DataFrame({"market_ticker": ["T"], "end_period_ts": [candle_end], "price_low": [trade],
                       "price_high": [trade], "bid_close": [px], "ask_close": [px], "volume": [1]})
    sim_filled = bool(maker_fills(orders, c1, window_min=60)["filled"].iloc[0])
    o = make_order(mk.YES if side == 1 else mk.NO, Decimal(pk) / 10000, as_of.to_pydatetime().replace(tzinfo=UTC))
    live_filled = mk.order_live_at(o, end.to_pydatetime().replace(tzinfo=UTC))
    assert sim_filled == live_filled


def test_bracket_grid_helpers_used_above():
    """Sanity for the generators: make_grid's open tails make the bracket probabilities a full partition."""
    g = make_grid(49, 60)
    assert g[0] == Bracket(None, 49) and g[-1] == Bracket(60, None)
