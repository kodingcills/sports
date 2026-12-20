"""Portfolio risk caps (``sports.v2.portfolio``): unit tests and exhaustive property tests.

The property tests build random multi-event, multi-region portfolios through ``PortfolioRiskCap`` (random quotes,
random admissions, random partial fills) and, after every step, enumerate **every** joint settlement of the events
and **every** fill subset of the still-resting orders: the realised daily, regional and gross losses never exceed
their caps, whatever the correlation of the outcomes.
"""

from __future__ import annotations

import itertools

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from sports.v2 import amm
from sports.v2 import portfolio as pf
from sports.v2.config import AMMConfig

ACFG = AMMConfig()
N = 3


def q(j, side, px, edge=0.05):
    return amm.Quote(j, side, px, 0.5, edge, 0, "direct", 0.5)


# ---------------------------------------------------------------- unit
def test_regions_are_disjoint_and_cover_the_dev_and_phl_lax_stations():
    for s in ("KNYC", "KPHL", "KMDW", "KMIA", "KAUS", "KDEN", "KLAX"):
        assert pf.region_of(s) != pf.UNKNOWN_REGION
    assert pf.region_of("KNYC") == pf.region_of("KPHL") == "Northeast"
    assert pf.region_of("KZZZ") == pf.UNKNOWN_REGION
    with pytest.raises(ValueError):
        pf.PortfolioCapConfig(regions={"a": ("KNYC",), "b": ("KNYC",)})
    with pytest.raises(ValueError):
        pf.PortfolioCapConfig(daily_wc_cents=-1)


def test_date_key_and_station_lookup():
    assert pf.date_key("KXHIGHNY-26DEC21") == "26DEC21"
    assert pf._station_of_ticker("KXHIGHPHIL-26DEC21") == "KPHL"
    with pytest.raises(KeyError):
        pf._station_of_ticker("KXNOPE-26DEC21")


def test_event_wc_is_floored_and_gross_counts_resting_cost():
    pos = amm.Position(N).add(0, 1, 1, 40).add(0, -1, 1, 70)  # YES@40 + NO@30 (YES price 70): locked +30c
    assert amm.worst_case_loss_cents(pos) == -30
    assert pf.event_wc(pos, []) == 0
    assert pf.event_gross(pos, [(1, 1, 2, 20), (2, -1, 1, 90)]) == 40 + 30 + 40 + 10


def test_select_orders_equals_component_a_when_no_cap_binds():
    held = amm.Position(N)
    quotes = [q(0, 1, 30), q(1, -1, 60), q(2, 1, 10), q(0, -1, 50)]
    loose = pf.PortfolioCapConfig(daily_wc_cents=10**6, region_wc_cents=10**6, date_gross_cents=10**6)
    a = amm.select_orders(quotes, held, ACFG, 0, None)
    b = pf.select_orders(quotes, held, ACFG, "Northeast", [], loose)
    assert [(x.bracket, x.side, z) for x, z in a] == [(x.bracket, x.side, z) for x, z in b]


def test_region_cap_blocks_the_second_correlated_event_but_not_another_region():
    cap = pf.PortfolioRiskCap(pf.PortfolioCapConfig(daily_wc_cents=None, region_wc_cents=300))
    ny, phl, den = "KXHIGHNY-26DEC21", "KXHIGHPHIL-26DEC21", "KXHIGHDEN-26DEC21"
    for ev in (ny, phl, den):
        cap.set_event(ev, amm.Position(N))
    cap.set_event(ny, amm.Position(N).add(0, 1, 3, 90))       # wc 270c in the Northeast
    assert cap.admit(phl, (1, 1, 1, 20))                       # +20c -> 290 <= 300
    assert not cap.admit(phl, (1, 1, 1, 40))                   # +40c -> 310 > 300
    assert cap.admit(den, (1, 1, 1, 40))                       # Mountain: own budget


def test_daily_and_gross_caps():
    c = pf.PortfolioRiskCap(pf.PortfolioCapConfig(daily_wc_cents=200, region_wc_cents=None, date_gross_cents=250))
    a, b, other_day = "KXHIGHNY-26DEC21", "KXHIGHDEN-26DEC21", "KXHIGHDEN-26DEC22"
    c.set_event(a, amm.Position(N).add(0, 1, 2, 90))           # wc 180, gross 180
    c.set_event(b, amm.Position(N))
    c.set_event(other_day, amm.Position(N).add(0, 1, 3, 99))   # another climate date never counts
    assert c.admit(b, (1, 1, 1, 20))                            # wc 200, gross 200
    assert not c.admit(b, (1, 1, 1, 30))                        # wc 210 > 200
    c2 = pf.PortfolioRiskCap(pf.PortfolioCapConfig(daily_wc_cents=None, region_wc_cents=None, date_gross_cents=250))
    c2.set_event(a, amm.Position(N).add(0, 1, 1, 90).add(0, -1, 1, 20))  # wc 10, gross 170
    c2.set_event(b, amm.Position(N))
    assert c2.admit(b, (1, 1, 1, 80))                           # gross 250
    assert not c2.admit(b, (1, 1, 1, 81))                       # gross 251


def test_on_fill_moves_contracts_and_rejects_unknown_orders():
    c = pf.PortfolioRiskCap(pf.PortfolioCapConfig())
    ev = "KXHIGHNY-26DEC21"
    c.set_event(ev, amm.Position(N), [(0, 1, 2, 40)])
    c.on_fill(ev, (0, 1, 2, 40), 1)
    assert c.resting[ev] == [(0, 1, 1, 40)] and c.held[ev].yes_n[0] == 1
    with pytest.raises(ValueError):
        c.on_fill(ev, (0, 1, 2, 40), 1)
    c.cancel(ev)
    assert c.resting[ev] == []


# ---------------------------------------------------------------- exhaustive property test
STATIONS = ["KNYC", "KPHL", "KMDW", "KDEN"]  # two Northeast events + two singleton regions


def _event_max_loss(held: amm.Position, rest: list) -> int:
    """Largest realised loss of one event over every outcome and every (partial) fill of its resting orders."""
    best = None
    for fills in itertools.product(*[range(o[2] + 1) for o in rest]):
        fl = [(o[0], o[1], z, o[3]) for o, z in zip(rest, fills) if z]
        for k in range(held.n):
            x = pf.realised_loss_cents(held, k, fl)
            best = x if best is None else max(best, x)
    return best


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    caps=st.tuples(st.sampled_from([150, 300, 450, None]), st.sampled_from([100, 200, 300, None]),
                   st.sampled_from([300, 500, None])),
    steps=st.lists(st.tuples(st.integers(0, 3), st.integers(0, N - 1), st.sampled_from([1, -1]),
                             st.integers(1, 99), st.booleans(), st.integers(0, 2)), min_size=1, max_size=16),
)
def test_portfolio_caps_hold_for_every_joint_settlement_and_fill_subset(caps, steps):
    """Events settle on different stations, so the outcome space is the product of the events' outcome spaces and
    the joint worst case (perfect correlation) is the sum of the per-event worst cases, each found here by
    enumerating every outcome and every fill subset of the event's resting orders."""
    cfg = pf.PortfolioCapConfig(daily_wc_cents=caps[0], region_wc_cents=caps[1], date_gross_cents=caps[2])
    c = pf.PortfolioRiskCap(cfg, ACFG)
    evs = [f"X{i}-26DEC21" for i in range(4)]
    c.station_of = lambda ev: STATIONS[int(ev[1])]
    for ev in evs:
        c.set_event(ev, amm.Position(N))
    for (e, j, side, px, fill, z) in steps:
        ev = evs[e]
        for x, size in c.plan(ev, [q(j, side, px)]):
            c.resting[ev].append((x.bracket, x.side, size, x.price_cents))
        if fill and c.resting[ev]:
            o = c.resting[ev][0]
            if z and z <= o[2]:
                c.on_fill(ev, o, z)
        assert c.audit() == []
        worst = {ev: _event_max_loss(c.held[ev], c.resting[ev]) for ev in evs}
        for ev in evs:  # each event's bound covers every outcome / fill subset
            assert worst[ev] <= pf.event_wc(c.held[ev], c.resting[ev])
        joint = sum(worst.values())
        if cfg.daily_wc_cents is not None:
            assert joint <= cfg.daily_wc_cents
        if cfg.region_wc_cents is not None:
            for r in {c.region(ev) for ev in evs}:
                assert sum(worst[ev] for ev in evs if c.region(ev) == r) <= cfg.region_wc_cents
        if cfg.date_gross_cents is not None:
            assert joint <= cfg.date_gross_cents
            assert joint <= sum(pf.event_gross(c.held[ev], c.resting[ev]) for ev in evs)
        if all(not c.resting[ev] for ev in evs):  # nothing rests: the bound is attained exactly
            assert joint == sum(amm.worst_case_loss_cents(c.held[ev]) for ev in evs)


def test_uncapped_portfolio_reaches_44_events_times_3_dollars():
    """Without a portfolio cap the per-event cap alone admits 44 x $3.00 = $132 of same-day worst case; a $24 daily
    cap admits exactly 8 such events."""
    orders = [(0, 1, 3, 99), (1, 1, 1, 3)]  # worst case exactly 300c (bracket 2..5 settles)
    total = 0
    for _ in range(44):
        held, rest = amm.Position(6), []
        for o in orders:
            ok, _ = amm.fits_caps(held, rest, o, ACFG, 0, 10**9)
            assert ok
            rest.append(o)
        total += amm.conservative_worst_case_cents(held, rest)
    assert total == 44 * 300
    c = pf.PortfolioRiskCap(pf.PortfolioCapConfig(daily_wc_cents=2400, region_wc_cents=None))
    c.station_of = lambda ev: "KNYC"
    admitted = 0
    for i in range(44):
        ev = f"E{i}-26DEC21"
        c.set_event(ev, amm.Position(6))
        ok = True
        for o in orders:
            ok = ok and c.admit(ev, o)
            if ok:
                c.resting[ev].append(o)
        admitted += int(ok)
    assert admitted == 8 and c.totals()["26DEC21"]["wc"] <= 2400 and c.audit() == []
