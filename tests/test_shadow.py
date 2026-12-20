"""Shadow daemon: L2 depth walker, adverse-selection cancel window, maker fills, hard read-only mode,
and one full daemon cycle against a fake transport (no network)."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal

import duckdb
import pytest
import requests
from requests.adapters import BaseAdapter

from sports.contracts import fees
from sports.shadow import client as sc
from sports.shadow.book import Book, MakerSimulator, in_adverse_window, walk_taker
from sports.shadow.daemon import ShadowDaemon, today_event_prefix

UTC = dt.timezone.utc
T0 = dt.datetime(2026, 12, 19, 18, 40, tzinfo=UTC)
D = Decimal


def _book(ts=T0):
    # YES bids 0.40 x 5, 0.38 x 10; NO bids 0.55 x 4, 0.52 x 6, 0.50 x 20  => YES asks 0.45 x 4, 0.48 x 6, 0.50 x 20
    return Book.from_api("KXHIGHNY-26DEC19-B40.5", ts, {"yes_dollars": [["0.3800", "10"], ["0.4000", "5"]],
                                                        "no_dollars": [["0.5000", "20"], ["0.5500", "4"], ["0.5200", "6"]]})


def test_book_parses_both_formats_and_derives_asks():
    b = _book()
    assert b.best_yes_bid() == D("0.40") and b.best_yes_ask() == D("0.45")
    assert [(lv.price, lv.qty) for lv in b.yes_asks()] == [(D("0.45"), 4), (D("0.48"), 6), (D("0.50"), 20)]
    c = Book.from_api("X", T0, {"yes": [[40, 5]], "no": [[55, 4]]})
    assert c.best_yes_bid() == D("0.40") and c.best_yes_ask() == D("0.45")


def test_depth_walker_fills_level_by_level_with_exact_fees():
    f = walk_taker(_book(), "yes", 12)
    assert f.filled == 12 and f.levels == ((D("0.45"), 4), (D("0.48"), 6), (D("0.50"), 2))
    assert f.cost == D("0.45") * 4 + D("0.48") * 6 + D("0.50") * 2
    assert f.fees == sum((fees.taker_fee(p, q, unit=fees.CENT) for p, q in f.levels), D(0))
    assert f.vwap == f.cost / 12
    lim = walk_taker(_book(), "yes", 12, limit=D("0.48"))
    assert lim.filled == 10 and lim.partial
    deep = walk_taker(_book(), "no", 100)  # NO asks from YES bids: 0.60 x 5, 0.62 x 10
    assert deep.filled == 15 and deep.partial and deep.levels[0] == (D("0.60"), 5)
    with pytest.raises(ValueError):
        walk_taker(_book(), "maybe", 1)


def test_adverse_selection_window():
    base = dt.datetime(2026, 12, 19, 18, 0, tzinfo=UTC)
    for m in range(60):
        assert in_adverse_window(base.replace(minute=m)) == (51 <= m <= 56)
    drop = base.replace(minute=20)
    assert in_adverse_window(base.replace(minute=23), [drop]) and not in_adverse_window(base.replace(minute=24), [drop])


def test_maker_quotes_cancel_in_the_window_and_fill_only_on_a_cross():
    mk = MakerSimulator(edge=D("0.02"))
    ev = mk.step(_book(T0), 0.47)  # fair 0.47 -> YES bid 0.45? no: must be inside the spread (> 0.40)
    placed = [e for e in ev if e["action"] == "place"]
    assert placed and all(e["price"] > D("0.40") or e["side"] == "no" for e in placed)
    assert mk.quotes
    ev = mk.step(_book(T0.replace(minute=52)), 0.47)
    assert {e["action"] for e in ev} == {"cancel"} and not mk.quotes
    assert mk.step(_book(T0.replace(minute=55)), 0.47) == []  # nothing placed inside the window
    mk.step(_book(T0.replace(minute=58)), 0.47)
    yes_q = mk.quotes[("KXHIGHNY-26DEC19-B40.5", "yes")]
    touch = Book.from_api("KXHIGHNY-26DEC19-B40.5", T0.replace(minute=59),
                          {"yes_dollars": [["0.4000", "5"]], "no_dollars": [[str(1 - yes_q.price), "3"]]})
    assert not any(e["action"] == "fill" for e in mk.step(touch, None))  # ask == our bid: a touch, no fill
    crossed = Book.from_api("KXHIGHNY-26DEC19-B40.5", T0.replace(minute=59, second=30),
                            {"yes_dollars": [["0.4000", "5"]], "no_dollars": [[str(1 - yes_q.price + D("0.01")), "3"]]})
    ev = mk.step(crossed, None)
    assert any(e["action"] == "fill" and e["side"] == "yes" for e in ev)


def test_maker_quote_never_fills_on_a_book_inside_the_window():
    """Regression: a quote resting from :50 used to fill on the first book inside :51-:56 (fills ran before the
    adverse-selection cancel). It must be cancelled there instead, and only a later book may fill a re-post."""
    mk = MakerSimulator(edge=D("0.02"))
    mk.step(_book(T0.replace(minute=50, second=30)), 0.47)
    yes_q = mk.quotes[("KXHIGHNY-26DEC19-B40.5", "yes")]
    through = {"yes_dollars": [["0.4000", "5"]], "no_dollars": [[str(1 - yes_q.price + D("0.01")), "3"]]}
    for ts in (T0.replace(minute=51, second=0), T0.replace(minute=56, second=59)):
        mk.quotes[("KXHIGHNY-26DEC19-B40.5", "yes")] = yes_q
        ev = mk.step(Book.from_api("KXHIGHNY-26DEC19-B40.5", ts, through), None)
        assert {e["action"] for e in ev} == {"cancel"} and not mk.quotes
    mk.quotes[("KXHIGHNY-26DEC19-B40.5", "yes")] = yes_q
    ev = mk.step(Book.from_api("KXHIGHNY-26DEC19-B40.5", T0.replace(minute=57), through), None)
    assert any(e["action"] == "fill" for e in ev)  # :57:00 is outside the window


def test_read_only_session_refuses_every_write_and_portfolio_path():
    s = sc.ReadOnlySession()
    for m in ("POST", "PUT", "DELETE", "PATCH"):
        with pytest.raises(sc.LiveOrderRefused):
            s.request(m, f"{sc.KALSHI_API}/portfolio/orders")
    with pytest.raises(sc.LiveOrderRefused):
        s.get(f"{sc.KALSHI_API}/portfolio/balance")
    assert sc.PAPER_ONLY is True


def test_feed_selection_falls_back_to_public_rest():
    assert sc.select_feed({}).kind == "rest"
    assert sc.select_feed({sc.ENV_KEY_ID: "k", sc.ENV_KEY_PATH: "/nonexistent.pem"}).kind == "rest"
    assert sc.ws_auth_message(1700000000000) == b"1700000000000GET/trade-api/ws/v2"


# --------------------------------------------------------------------------
# one full cycle against a fake transport
# --------------------------------------------------------------------------
class FakeAdapter(BaseAdapter):
    def __init__(self, routes):
        super().__init__()
        self.routes, self.calls = routes, []

    def send(self, request, **kw):
        self.calls.append((request.method, request.url))
        body = b""
        for key, payload in self.routes.items():
            if key in request.url:
                body = payload(request.url) if callable(payload) else payload
                break
        r = requests.Response()
        r.status_code, r._content, r.url, r.request = 200, body, request.url, request
        return r

    def close(self):
        pass


def test_daemon_cycle_records_books_obs_predictions_and_simulated_fills(tmp_path):
    ev = today_event_prefix("KXHIGHNY", T0)
    mk = [{"ticker": f"{ev}-B40.5", "event_ticker": ev, "strike_type": "between", "floor_strike": 40, "cap_strike": 41},
          {"ticker": f"{ev}-T42", "event_ticker": ev, "strike_type": "greater", "floor_strike": 41, "cap_strike": None},
          {"ticker": f"{ev}-T40", "event_ticker": ev, "strike_type": "less", "floor_strike": None, "cap_strike": 40}]
    asos = ("station,valid,metar\nNYC,2026-12-19 17:51,KNYC 191751Z 31010KT 10SM CLR 05/M03 A3010 RMK T00500033\n")
    nbs = ("runtime,ftime,model,tmp,txn,xnd,station\n2026-12-19 13:00:00,2026-12-20 00:00:00,NBS,45,44,1.0,KNYC\n")
    book = json.dumps({"orderbook": {"yes_dollars": [["0.0500", "50"]], "no_dollars": [["0.2000", "40"]]}}).encode()
    routes = {"/markets/": book, "/markets?": json.dumps({"markets": mk, "cursor": ""}).encode(),
              "asos.py": lambda u: asos.encode() if "report_type=3" in u else b"station,valid,metar\n",
              "mos.py": nbs.encode()}
    s = sc.ReadOnlySession()
    fake = FakeAdapter(routes)
    s.mount("https://", fake)
    d = ShadowDaemon(str(tmp_path / "shadow.duckdb"), series=("KXHIGHNY",), session=s, clock=lambda: T0)
    d.iem.min_gap = 0.0
    out = d.cycle()
    d.close()
    assert out["markets"] == 3 and out["feed"] == "rest"
    assert fake.calls and all(m == "GET" for m, _ in fake.calls)
    assert not any("/portfolio" in u for _, u in fake.calls)
    con = duckdb.connect(str(tmp_path / "shadow.duckdb"))
    n = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
         for t in ("shadow_orderbook", "shadow_obs", "shadow_predictions", "shadow_fills", "shadow_cycles")}
    assert n["shadow_orderbook"] == 6 and n["shadow_obs"] == 1 and n["shadow_predictions"] == 3 and n["shadow_cycles"] == 1
    p = con.execute("SELECT sum(p_yes), min(running_max_f) FROM shadow_predictions").fetchone()
    assert p[0] == pytest.approx(1.0) and p[1] == pytest.approx(41.0)
    fills = con.execute("SELECT mode, filled FROM shadow_fills").fetchall()
    assert fills and all(m == "taker_l2_walk" and 0 < f <= 10 for m, f in fills)
    assert con.execute("SELECT bool_and(paper_only) FROM shadow_cycles").fetchone()[0] is True
    assert con.execute("SELECT bool_and(backfill) FROM shadow_obs").fetchone()[0] is True  # first cycle = backlog


def test_iem_client_paces_requests_and_retries_429():
    calls, slept = [], []

    class Adapter(BaseAdapter):
        def send(self, request, **kw):
            calls.append(request.url)
            r = requests.Response()
            r.status_code = 429 if len(calls) == 1 else 200
            r._content, r.url, r.request = b"station,valid,metar\n", request.url, request
            r.headers["Retry-After"] = "7"
            return r

        def close(self):
            pass

    s = sc.ReadOnlySession()
    s.mount("https://", Adapter())
    iem = sc.IemLive(s, min_gap=2.0, sleep=slept.append)
    iem.recent_obs("KNYC")
    iem.recent_obs("KNYC")
    assert len(calls) == 3 and 7.0 in slept and any(0 < x <= 2.0 for x in slept)
