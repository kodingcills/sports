"""Place-versus-time diagnostic: frozen spec, stores, isolation, contrasts, verdict rule, ledger."""

from __future__ import annotations

import datetime as dt
import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from sports.placetime import config as C
from sports.placetime import ingest as I
from sports.placetime import run as R
from sports.placetime import score as S
from sports.v2 import backtest as bt


def test_frozen_files_hash():
    spec = C.frozen()
    assert spec["trials"] == {"before": 1391, "this_diagnostic": 1, "after": 1392}
    assert spec["verdict_rule"]["order"] == ["TIME", "PLACE", "MIXED", "INCONCLUSIVE"]


def test_frozen_refuses_changed_spec(tmp_path, monkeypatch):
    p = tmp_path / "spec.md"
    p.write_text(C.SPEC_PATH.read_text() + "\n")
    monkeypatch.setattr(C, "SPEC_PATH", p)
    with pytest.raises(C.FrozenChanged):
        C.frozen()


def test_stores_match_the_spec():
    st = C.stores()
    assert st["dev5"].stations == tuple(sorted(C.DEV_STATIONS)) and st["dev5"].scope_name is None
    assert st["phllax"].stations == ("KLAX", "KPHL") and st["phllax"].scope_name == "phl_lax"
    p13 = st["p13"]
    assert len(p13.series) == 13 and set(p13.series) == set(S.OOS17_13)
    assert not {"KXHIGHTSAN", "KXHIGHTSDF", "KXHIGHTTTN", "KXHIGHTEWR"} & set(p13.series)
    assert p13.kalshi == (dt.date(2026, 1, 1), dt.date(2026, 8, 20))
    assert st["phllax"].kalshi == C.LATE and st["dev5"].kalshi[1] == C.LATE[1]
    assert p13.g1_cutoffs() == ("2026-05-12T19:00:00", "2026-05-12T21:00:00")
    # the three stores never share a station
    assert not (set(st["dev5"].stations) & set(st["phllax"].stations) | set(st["dev5"].stations) & set(p13.stations)
                | set(st["phllax"].stations) & set(p13.stations))


def _store_con(stations, series, lo, hi):
    con = duckdb.connect(":memory:")
    con.execute("CREATE TABLE asos_observations (station_id VARCHAR)")
    con.execute("CREATE TABLE kalshi_markets (series_ticker VARCHAR, climate_date DATE)")
    con.execute("CREATE TABLE kalshi_candles (market_ticker VARCHAR)")
    for s in stations:
        con.execute("INSERT INTO asos_observations VALUES (?)", [s])
    for s in series:
        con.execute("INSERT INTO kalshi_markets VALUES (?, ?), (?, ?)", [s, lo, s, hi])
        con.execute("INSERT INTO kalshi_candles VALUES (?)", [f"{s}-26JAN15-B50.5"])
    return con


def test_store_assertion_refuses_foreign_rows():
    st = C.stores()["phllax"]
    ok = _store_con(st.stations, st.series, *st.kalshi)
    assert R.assert_store(ok, st)["series"] == list(st.series)
    with pytest.raises(R.PlaceTimeLeak):
        R.assert_store(_store_con(st.stations + ("KNYC",), st.series, *st.kalshi), st)
    with pytest.raises(R.PlaceTimeLeak):
        R.assert_store(_store_con(st.stations, st.series + ("KXHIGHNY",), *st.kalshi), st)
    with pytest.raises(R.PlaceTimeLeak):
        R.assert_store(_store_con(st.stations, st.series, dt.date(2026, 8, 20), st.kalshi[1]), st)


def test_ledger_one_shot(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "LEDGER", tmp_path / "a.json")
    monkeypatch.setattr(C, "ROOT_LEDGER", tmp_path / "b.json")
    R.assert_unscored()
    R.ledger_record({"test": C.TEST_NAME, "status": "scored", "scored_at": "x"})
    assert json.loads((tmp_path / "b.json").read_text())["entries"][0]["status"] == "scored"
    with pytest.raises(R.LedgerRefused):
        R.assert_unscored()
    (tmp_path / "a.json").unlink()
    with pytest.raises(R.LedgerRefused):  # either copy blocks
        R.assert_unscored()


def _ci(est, lo, hi):
    return {"est": est, "lo": lo, "hi": hi}


def _con(tau, tau_usd, pi, pip, tau13):
    return {"tau": tau, "tau_usd": tau_usd, "pi": pi, "pi_prime": pip, "tau13": tau13}


def test_verdict_rule_branches():
    sig_up, null, sig_down = _ci(3, 1, 5), _ci(0.2, -1, 1.5), _ci(-3, -5, -1)
    neg, pos = _ci(-100, -200, -10), _ci(100, 10, 200)
    # TIME: familiar cities got worse and stopped paying; no place gap in either period; unseen cities also worse
    assert S.verdict(_con(sig_up, sig_down, null, null, sig_up), neg, neg)["call"] == "TIME"
    # TIME needs tau13 to point the same way
    assert S.verdict(_con(sig_up, sig_down, null, null, _ci(-1, -3, 1)), neg, neg)["call"] == "INCONCLUSIVE"
    # PLACE: no time effect, Arm T profitable, unseen more toxic on the same dates, Arm P negative
    assert S.verdict(_con(null, null, sig_up, null, null), pos, neg)["call"] == "PLACE"
    assert S.verdict(_con(null, null, null, sig_up, null), pos, neg)["call"] == "PLACE"
    assert S.verdict(_con(null, null, sig_up, null, null), _ci(50, -5, 100), neg)["call"] == "INCONCLUSIVE"
    assert S.verdict(_con(null, null, sig_up, null, null), pos, _ci(5, -50, 60))["call"] == "INCONCLUSIVE"
    # MIXED: both effects
    assert S.verdict(_con(sig_up, sig_down, sig_up, null, sig_up), neg, neg)["call"] == "MIXED"
    assert S.verdict(_con(sig_up, null, null, sig_up, null), pos, neg)["call"] == "MIXED"
    # nothing detected
    assert S.verdict(_con(null, null, null, null, null), neg, neg)["call"] == "INCONCLUSIVE"


def test_verdict_outcomes_are_exclusive():
    rng = np.random.default_rng(0)
    for _ in range(2000):
        cis = []
        for _k in range(5):
            lo = rng.normal()
            cis.append(_ci(lo + 0.5, lo, lo + 1))
        t7 = _ci(rng.normal(), *sorted(rng.normal(size=2)))
        p13 = _ci(rng.normal(), *sorted(rng.normal(size=2)))
        v = S.verdict(_con(*cis), t7, p13)
        hits = [k for k, c in v["checks"].items() if all(c.values())]
        assert len(hits) <= 1 and (v["call"] == (hits[0] if hits else "INCONCLUSIVE"))


def _cell(name, dates, as_posted, as_filled, pnl_per_fill=0.01, cities=("KXHIGHNY",)):
    """Synthetic cell: every date one posted + one filled order per city with fixed realised edges."""
    rows = []
    for d in dates:
        for c in cities:
            rows.append({"climate_date": d, "filled": False, "gated": False, "contracts": 1, "net1": as_posted,
                         "cost": 0.5, "local_hour": 10, "city": c, "event_ticker": f"{c}-{d:%y%b%d}",
                         "bracket": 0, "side": 1, "price_cents": 50})
            rows.append({"climate_date": d, "filled": True, "gated": False, "contracts": 1, "net1": as_filled,
                         "cost": 0.5, "local_hour": 10, "city": c, "event_ticker": f"{c}-{d:%y%b%d}",
                         "bracket": 0, "side": 1, "price_cents": 50})
    o = pd.DataFrame(rows)
    f = pd.DataFrame({"climate_date": dates, "city": cities[0]})
    cd = pd.Series(len(cities), index=dates)
    return S.Cell(name, f, {"mid_A": o, "d1_A": o}, pd.DataFrame(), pd.DataFrame(), cd)


def test_adverse_selection_contrast_paired_and_independent():
    d1 = [dt.date(2026, 9, 1) + dt.timedelta(days=i) for i in range(40)]
    d0 = [dt.date(2025, 9, 1) + dt.timedelta(days=i) for i in range(40)]
    # posted edge = mean(posted, filled); AS = 100 * (mean posted - mean filled)
    a = _cell("a", d1, 0.04, -0.06)  # posted mean -0.01, filled -0.06 -> AS 5c
    b = _cell("b", d1, 0.04, 0.00)   # posted mean 0.02, filled 0.00 -> AS 2c
    c = _cell("c", d0, 0.04, 0.00)
    p = S.contrast(a, "mid_A", b, "mid_A", "as", True, 200)
    assert p["est"] == pytest.approx(3.0) and p["lo"] == pytest.approx(3.0) and p["pairing"] == "paired"
    q = S.contrast(a, "mid_A", c, "mid_A", "as", False, 200)
    assert q["est"] == pytest.approx(3.0) and q["pairing"] == "independent"
    usd = S.contrast(a, "mid_A", b, "mid_A", "pcd", True, 200)
    assert usd["est"] == pytest.approx(-6.0)  # filled net -6c vs 0c per city-day


def test_independent_contrast_uses_two_seeds():
    d = [dt.date(2026, 1, 1) + dt.timedelta(days=i) for i in range(30)]
    a, b = bt.BlockBoot(d, B=50, seed=S.SEED), bt.BlockBoot(d, B=50, seed=S.SEED_EARLY)
    assert not np.array_equal(a.IDX, b.IDX)


def test_daemon_monitor_pauses_on_429_share(tmp_path, monkeypatch):
    beats = iter([{"baseline": {"cycle": 1, "requests": 100, "rate_limited": 5},
                   "challenger": {"cycle": 1, "requests": 100, "rate_limited": 0}}])
    monkeypatch.setattr(I, "daemon_heartbeats", lambda: next(beats))
    m = I.DaemonMonitor(tmp_path / "m.jsonl")
    m.sample(1000.0)
    sh = m.shares()
    assert sh["baseline"]["share_5m"] == pytest.approx(0.05) and sh["challenger"]["share_5m"] == 0.0
    assert sh["baseline"]["requests_5m"] >= 50 and sh["baseline"]["share_5m"] > I.SHARE_MAX


def test_pause_wraps_rate_limiter():
    from sports.ingest import http

    I.install_pause()
    I.install_pause()  # idempotent
    assert getattr(http.RateLimiter.wait, "_placetime", False)
    I.PAUSE_UNTIL[0] = 0.0
    http.RateLimiter(1000.0).wait()  # no pause active: returns at once
