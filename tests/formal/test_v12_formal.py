"""Challenger v1.2 formal gate: Z3 proofs on the production guard predicates, mutation controls, Hypothesis.

Each Z3 proof executes the production function from ``sports.v12.guard`` on symbolic values (the predicates
take an ``ops`` namespace), asserts the negation of the claim and requires ``unsat``. Each mutation control
weakens one predicate the way a real bug would and requires ``sat`` (the proof would have caught it).
Hypothesis checks that the concrete guards equal their specification and that the point-in-time feature
builder ignores rows that become available after a random cutoff.

    PYTHONPATH=src python -m pytest tests/formal/test_v12_formal.py -q      (needs ``import z3``: dev group)
"""

from __future__ import annotations

import datetime as dt
import re

import pandas as pd
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

z3 = pytest.importorskip("z3")

from sports.contracts import leakage  # noqa: E402
from sports.v12 import features as F  # noqa: E402
from sports.v12 import guard  # noqa: E402

HYP = settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.too_slow])
PROOFS: list[str] = []
DEV_END_ORD = dt.date(2026, 8, 20).toordinal()
HOLDOUT = (dt.date(2026, 8, 21).toordinal(), dt.date(2026, 12, 18).toordinal())


class Z3Ops:
    And = staticmethod(z3.And)
    Or = staticmethod(z3.Or)
    Not = staticmethod(z3.Not)
    ite = staticmethod(z3.If)

    @staticmethod
    def eq(a, b):
        return a == (z3.StringVal(b) if isinstance(b, str) else b)


def prove(name: str, claim, *assumptions) -> None:
    s = z3.Solver()
    s.set("timeout", 60_000)
    s.add(*assumptions)
    s.add(z3.Not(claim))
    r = s.check()
    assert r == z3.unsat, f"{name}: {r}; counterexample {s.model() if r == z3.sat else ''}"
    PROOFS.append(name)


def refuted(claim, *assumptions) -> bool:
    """True if ``assumptions => claim`` has a counterexample (the mutation is detectable)."""
    s = z3.Solver()
    s.add(*assumptions)
    s.add(z3.Not(claim))
    return s.check() == z3.sat


# ======================================================================== Z3: dates
def test_z3_date_guard_never_admits_after_dev_end():
    d = z3.Int("d")
    ok = guard.date_ordinal_allowed(d, Z3Ops)
    prove("date: admitted => d <= 2026-08-20", z3.Implies(ok, d <= DEV_END_ORD))
    prove("date: admitted => d >= 2024-12-18", z3.Implies(ok, d >= guard.DATA_FIRST_ORDINAL))
    prove("date: whole burned holdout refused", z3.Not(ok), d >= HOLDOUT[0], d <= HOLDOUT[1])
    prove("date: every dev date admitted", ok, d >= guard.DATA_FIRST_ORDINAL, d <= DEV_END_ORD)


def test_z3_date_guard_mutation_is_detected():
    d = z3.Int("d")
    weak = z3.And(guard.DATA_FIRST_ORDINAL <= d, d <= DEV_END_ORD + 1)  # off-by-one bug
    assert refuted(z3.Implies(weak, d <= DEV_END_ORD))


# ======================================================================== Z3: stations
def test_z3_station_guard_five_dev_stations_only():
    s = z3.String("s")
    ok = guard.station_allowed(s, Z3Ops)
    prove("station: admitted => one of five", z3.Implies(ok, z3.Or(*[s == z3.StringVal(x) for x in guard.DEV_STATIONS])))
    for bad in ("KPHL", "KXHIGHPHIL", "KLAX", "KXHIGHLAX", "PHL", "LAX"):
        prove(f"station: {bad} refused", z3.Not(ok), s == z3.StringVal(bad))
    for good in guard.DEV_STATIONS:
        prove(f"station: {good} admitted", ok, s == z3.StringVal(good))


def test_z3_station_guard_mutation_is_detected():
    s = z3.String("s")
    weak = z3.Or(*[s == z3.StringVal(x) for x in guard.DEV_STATIONS + ("KPHL",)])  # a sixth station slipped in
    assert refuted(z3.Implies(weak, z3.Not(s == z3.StringVal("KPHL"))))


# ======================================================================== Z3: point in time
def test_z3_pit_and_row_admissible():
    a, d, o = z3.Ints("a d o")
    s = z3.String("s")
    prove("pit: admitted => available <= decision", z3.Implies(guard.pit_allowed(a, d, Z3Ops), a <= d))
    row = guard.row_admissible(o, s, a, d, Z3Ops)
    prove("row: admitted => date, station and pit all hold",
          z3.Implies(row, z3.And(o <= DEV_END_ORD, a <= d, z3.Or(*[s == z3.StringVal(x) for x in guard.DEV_STATIONS]))))
    prove("row: a future row is never admitted", z3.Not(row), a > d)


def test_z3_pit_mutation_is_detected():
    a, d = z3.Ints("a d")
    assert refuted(z3.Implies(a <= d + 600, a <= d))  # a 10-minute slack in the comparison


def test_z3_lamp_lag_never_before_publication():
    c, d = z3.Ints("c d")
    av = guard.lamp_available_s(c)
    prove("lamp: used no earlier than published (HH:36Z)", av >= c + guard.LAMP_PUBLISH_S)
    prove("lamp: used exactly from HH:40Z", av == c + 600)
    # an admitted bulletin for an on-the-hour decision was issued at least 40 min before it
    prove("lamp: admitted at decision d => cycle <= d - 600", z3.Implies(guard.pit_allowed(av, d, Z3Ops), c <= d - 600))
    # ordering bulletins by cycle time = ordering by availability (SQL picks the newest admissible by cycle_ts)
    c2 = z3.Int("c2")
    prove("lamp: availability strictly increasing in cycle time", z3.Implies(c < c2, av < guard.lamp_available_s(c2)))


def test_z3_ifs_lag_and_monotone_over_the_12h_grid():
    k, d = z3.Ints("k d")
    init = 43200 * k
    hour = z3.If(k % 2 == 0, 0, 12)
    av = guard.ifs_available_s(init, hour, Z3Ops)
    prove("ifs: 00Z available 08:45Z", z3.Implies(k % 2 == 0, av == init + 31500))
    prove("ifs: 12Z available 19:45Z", z3.Implies(k % 2 == 1, av == init + 27900))
    prove("ifs: never before 7h45m after init", av >= init + 27900)
    k2 = z3.Int("k2")
    av2 = guard.ifs_available_s(43200 * k2, z3.If(k2 % 2 == 0, 0, 12), Z3Ops)
    prove("ifs: availability strictly increasing in init time", z3.Implies(k < k2, av < av2))
    prove("ifs: admitted cycle => init + lag <= decision", z3.Implies(guard.pit_allowed(av, d, Z3Ops), init + 27900 <= d))


def test_z3_ifs_mutation_is_detected():
    k, k2 = z3.Ints("k k2")
    # bug: 12Z treated as available at init + 8h45m like 00Z -> monotonicity still holds, but the 19:45Z bound breaks
    av = 43200 * k + 31500
    assert refuted(z3.Implies(k % 2 == 1, av == 43200 * k + 27900))
    # bug: 12Z available 08:45Z of the next day + 12h -> later cycles can become available before earlier ones
    bad = lambda kk: 43200 * kk + z3.If(kk % 2 == 0, 31500, 86400 + 31500)  # noqa: E731
    assert refuted(z3.Implies(k < k2, bad(k) < bad(k2)))


def test_z3_newest_admissible_selection_is_point_in_time():
    """Model of the SQL selection: among N bulletins, the one with the largest cycle time whose availability
    is <= d. With availability = lamp_available_s(cycle), the selected bulletin is admissible and no admissible
    bulletin is newer."""
    n = 6
    cs = z3.Ints(" ".join(f"c{i}" for i in range(n)))
    d, sel = z3.Ints("d sel")
    adm = [guard.pit_allowed(guard.lamp_available_s(c), d, Z3Ops) for c in cs]
    pick = z3.And(z3.Or(*[z3.And(sel == i, adm[i]) for i in range(n)]),
                  *[z3.Implies(adm[j], z3.Or(*[z3.And(sel == i, cs[j] <= cs[i]) for i in range(n)])) for j in range(n)])
    chosen_av = z3.Sum(*[z3.If(sel == i, guard.lamp_available_s(cs[i]), 0) for i in range(n)])
    prove("selection: chosen bulletin available at decision", z3.Implies(pick, chosen_av <= d))


# ======================================================================== static: every reader goes through AVAIL
def test_feature_sql_reads_only_through_availability():
    for sql, table in ((F.LAMP_SQL, "lamp_hourly"), (F.IFS_SQL, "ifs_point")):
        q = sql.format(ev="EV", table=table, max_age=F.LAMP_MAX_AGE_H, avail=F.AVAIL)
        segs = re.split(rf"JOIN {table} r\s+ON", q)[1:]
        assert len(segs) == 2, q
        for seg in segs:
            on = re.split(r"\n\s*(?:GROUP BY|QUALIFY)|\)\s*\n", seg)[0]
            assert "r.available_at_ts <= e.as_of_ts" in on, on
    assert F.AVAIL == "r.available_at_ts"


# ======================================================================== Hypothesis
@HYP
@given(st.dates(min_value=dt.date(2020, 1, 1), max_value=dt.date(2030, 12, 31)))
def test_hyp_date_guard_matches_spec(d):
    spec = guard.DATA_FIRST <= d <= dt.date(2026, 8, 20)
    assert guard.date_ordinal_allowed(d.toordinal()) == spec
    if not spec:
        with pytest.raises(guard.DevGuardViolation):
            guard.assert_date(d)


@HYP
@given(st.one_of(st.sampled_from(guard.DEV_STATIONS + guard.FORBIDDEN), st.text(min_size=0, max_size=8)))
def test_hyp_station_guard_matches_spec(s):
    assert guard.station_allowed(s) == (s in guard.DEV_STATIONS)


@HYP
@given(st.lists(st.tuples(st.integers(0, 10_000), st.integers(-200, 200)), min_size=1, max_size=30))
def test_hyp_assert_pit_raises_iff_future(rows):
    base = pd.Timestamp("2026-06-01")
    df = pd.DataFrame({"as_of_ts": [base + pd.Timedelta(minutes=m) for m, _ in rows],
                       "a": [base + pd.Timedelta(minutes=m + o) for m, o in rows]})
    if any(o > 0 for _, o in rows):
        with pytest.raises(guard.DevGuardViolation):
            guard.assert_pit(df, ["a"])
    else:
        assert guard.assert_pit(df, ["a"]) == len(rows)


@settings(max_examples=12, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.integers(0, 4 * 24 - 1))
def test_hyp_v12_features_invariant_to_future_rows(h):
    from tests.test_v12_leakage import _fn, _store

    cut = dt.datetime(2026, 6, 6, 0, tzinfo=dt.timezone.utc) + dt.timedelta(hours=h)
    con = _store(cut)
    if con.execute("SELECT count(*) FROM decision_snapshots").fetchone()[0] == 0:
        return
    leakage.assert_future_perturbation_invariant(con, _fn(), cut, tables=("lamp_hourly", "ifs_point"), trials=2,
                                                 seed=h)


def test_zz_proof_count():
    assert len(PROOFS) >= 25, PROOFS
