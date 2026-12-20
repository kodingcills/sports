"""City-agnostic M3 + Component A challenger shadow: frozen config (apples-to-apples with the baseline M4 shadow),
storage isolation from the baseline, the hardened read-only reader (reconnects, 429 slow-down, circuit breaker),
live Component A decisions identical to the backtest's ``amm.quote_event`` / ``select_orders`` on the same inputs,
post-fill worst-case enforcement and the kill switch, restart restore, settlement-source metadata, and a full
fake-transport day (post -> strict fill -> markouts -> settlement -> reconciliation)."""

from __future__ import annotations

import datetime as dt
import json
from decimal import Decimal
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import duckdb
import numpy as np
import pytest
import requests
from requests.adapters import BaseAdapter

from sports.shadow import client as sc
from sports.shadow import compa_config as cc
from sports.shadow import compa_daemon as cd
from sports.shadow import compa_l2 as ca
from sports.shadow import l2daemon as l2
from sports.shadow.agn_runtime import AgnPredictor
from sports.shadow.stack_live import Prediction
from sports.v2 import amm

UTC = dt.timezone.utc
D = Decimal
EV = "KXHIGHNY-26DEC20"
# six mutually exclusive brackets, deliberately listed out of strike order
MKTS = [
    {"ticker": f"{EV}-B42.5", "strike_type": "between", "floor_strike": 42, "cap_strike": 43},
    {"ticker": f"{EV}-T40", "strike_type": "less", "floor_strike": None, "cap_strike": 40},
    {"ticker": f"{EV}-B40.5", "strike_type": "between", "floor_strike": 40, "cap_strike": 41},
    {"ticker": f"{EV}-B44.5", "strike_type": "between", "floor_strike": 44, "cap_strike": 45},
    {"ticker": f"{EV}-T47", "strike_type": "greater", "floor_strike": 47, "cap_strike": None},
    {"ticker": f"{EV}-B46.5", "strike_type": "between", "floor_strike": 46, "cap_strike": 47},
]
ORDERED = [f"{EV}-T40", f"{EV}-B40.5", f"{EV}-B42.5", f"{EV}-B44.5", f"{EV}-B46.5", f"{EV}-T47"]
# market touch (YES bid, YES ask) per ordered bracket and the model vector (sums to 1)
TOUCH = [(0.04, 0.06), (0.14, 0.17), (0.29, 0.32), (0.27, 0.30), (0.13, 0.16), (0.04, 0.07)]
P = [0.02, 0.10, 0.45, 0.25, 0.13, 0.05]
RULES = ("If the maximum temperature recorded at New York City (CLINYC) for Dec 20, 2026, is greater than 46 "
         "fahrenheit according to The Weather Company, then the market resolves to Yes.")


def _book(bid: float, ask: float) -> dict:
    return {"yes_dollars": [[f"{bid - 0.01:.4f}", "20"], [f"{bid:.4f}", "7"]], "no_dollars": [[f"{1 - ask:.4f}", "9"]]}


class FakeKalshi(BaseAdapter):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.books = {t: _book(*TOUCH[i]) for i, t in enumerate(ORDERED)}
        self.trades = {t: [] for t in ORDERED}
        self.results: dict = {}
        self.candles = {t: [] for t in ORDERED}

    def send(self, request, **kw):
        self.calls.append((request.method, request.url))
        u = urlparse(request.url)
        q = parse_qs(u.query)
        path = u.path.split("/trade-api/v2", 1)[1]
        if path == "/markets":
            body = {"markets": [{**m, "event_ticker": EV, "close_time": "2026-12-21T04:59:00Z", "rules_primary": RULES,
                                 "rules_secondary": "official value ... as reported by the Weather Company."}
                                for m in MKTS] if q["series_ticker"][0] == "KXHIGHNY" else [], "cursor": ""}
        elif path.endswith("/orderbook"):
            body = {"orderbook_fp": self.books[path.split("/")[2]]}
        elif path == "/markets/trades":
            t, mn = q["ticker"][0], int(q.get("min_ts", ["0"])[0])
            body = {"trades": [x for x in self.trades[t] if l2.parse_ts(x["created_time"]).timestamp() >= mn], "cursor": ""}
        elif path.endswith("/candlesticks"):
            body = {"candlesticks": self.candles[path.split("/")[4]]}
        elif path.startswith("/events/"):
            body = {"event": {"event_ticker": path.split("/")[2],
                              "settlement_sources": [{"name": "The Weather Company", "url": "https://weather.com/kalshi"}]}}
        elif path.startswith("/series/"):
            body = {"series": {"settlement_sources": [{"name": "The Weather Company", "url": "https://weather.com/kalshi"}]}}
        elif path.startswith("/markets/"):
            t = path.split("/")[2]
            body = {"market": {"ticker": t, "status": "finalized" if t in self.results else "closed",
                               "result": self.results.get(t, "")}}
        else:
            body = {}
        r = requests.Response()
        r.status_code, r._content, r.url, r.request = 200, json.dumps(body).encode(), request.url, request
        return r

    def close(self):
        pass


class StubStack:
    name = "m3_agn_hybrid_stack"

    def __init__(self, probs):
        self.probs, self.calls = probs, []

    def status(self):
        return "ready"

    def predict(self, series, ev, cdate, as_of, markets):
        self.calls.append((series, ev, cdate, as_of))
        return Prediction({m["ticker"]: self.probs[m["ticker"]] for m in markets}, "ready")


def _trade(t, ts, yes_px, i):
    return {"trade_id": f"tr{i}", "ticker": t, "created_time": ts.isoformat().replace("+00:00", "Z"),
            "yes_price_dollars": f"{yes_px:.4f}", "no_price_dollars": f"{1 - yes_px:.4f}", "count_fp": "2.00",
            "taker_side": "no"}


def _candle(ts, lo, hi, bid, ask):
    return {"end_period_ts": int(ts.timestamp()), "open_interest_fp": "10", "volume_fp": "3",
            "price": {"low_dollars": f"{lo:.4f}", "high_dollars": f"{hi:.4f}", "open_dollars": None,
                      "close_dollars": None, "mean_dollars": None, "previous_dollars": None},
            "yes_bid": {"open_dollars": f"{bid:.4f}", "low_dollars": f"{bid:.4f}", "high_dollars": f"{bid:.4f}",
                        "close_dollars": f"{bid:.4f}"},
            "yes_ask": {"open_dollars": f"{ask:.4f}", "low_dollars": f"{ask:.4f}", "high_dollars": f"{ask:.4f}",
                        "close_dollars": f"{ask:.4f}"}}


def _daemon(tmp_path, probs=None, fake=None, clock=None):
    cfg, sha = cc.load_challenger()
    fake = fake or FakeKalshi()
    s = sc.ReadOnlySession()
    s.mount("https://", fake)
    clock = clock or [dt.datetime(2026, 12, 20, 10, 59, 30, tzinfo=UTC)]
    stack = StubStack(probs or dict(zip(ORDERED, P)))
    root = tmp_path / "data"
    (root / cc.CHALLENGER_DIR).mkdir(parents=True, exist_ok=True)
    d = cd.CompAShadowDaemon(cfg=cfg, config_sha256=sha, session=s, clock=lambda: clock[0], sleep=lambda x: None,
                             predictor=stack, db_path=str(root / cc.CHALLENGER_DIR / "shadow_l2.duckdb"),
                             write_heartbeat_file=False, root=root)
    return d, fake, clock, stack, root


def _run(d, clock, at):
    clock[0] = at
    hb = d.cycle()
    if d.jobs:
        for fut, *_ in list(d.jobs.values()):
            fut.result(timeout=10)
        hb = d.cycle()
    return hb


def _expected(p, held, others=0):
    """What the backtest's Component A (v2.backtest.simulate, components {"A"}) admits on the same snapshot."""
    cfg, _ = cc.load_challenger()
    acfg = ca.amm_config(cfg.strategy.amm)
    bb = [int(round(b * 100)) for b, _ in TOUCH]
    ba = [int(round(a * 100)) for _, a in TOUCH]
    pv = np.array(p, dtype="float64")
    qe = amm.quote_event(pv / pv.sum(), bb, ba, [True] * 6, held, acfg, 0.0, None)
    return [(q.bracket, q.side, q.price_cents) for q, _ in amm.select_orders(qe["quotes"], held, acfg, others, None)]


# --------------------------------------------------------------------------
# config + storage isolation
# --------------------------------------------------------------------------
def test_challenger_config_loads_and_matches_the_baseline_feed():
    cfg, sha = cc.load_challenger()
    base = json.loads(cc.BASELINE_CONFIG_PATH.read_text())
    assert cfg.paper_only is True and cfg.model.step == "d1_m3_agn" and cfg.model.feature_set == "m3+agn"
    assert {"lamp_hourly", "ifs_point"} <= set(cfg.model.excluded_signals)
    pol = json.loads(cfg.polling.model_dump_json())
    assert pol["max_requests_per_second"] < base["polling"]["max_requests_per_second"]  # shared IP: slower, never faster
    assert {**pol, "max_requests_per_second": base["polling"]["max_requests_per_second"]} == base["polling"]
    assert json.loads(cfg.universe.model_dump_json()) == base["universe"]
    assert cfg.strategy.amm.max_event_loss_cents == 300 and cfg.strategy.amm.portfolio_cap_cents == 1200
    assert len(sha) == 64


@pytest.mark.parametrize("path, mutate", [
    (("strategy", "amm", "max_event_loss_cents"), 500),
    (("strategy", "amm", "use_router"), True),
    (("polling", "cycle_seconds"), 10),
    (("polling", "max_requests_per_second"), 8.0),
    (("strategy", "entry_local_hours"), [6, 10, 14, 17]),
    (("universe", "series"), ["KXHIGHNY", "KXHIGHPHIL"]),
    (("storage", "db"), "shadow_l2/shadow_l2.duckdb"),
    (("storage", "lock"), "shadow_l2_m3_compA/../shadow_l2/daemon.lock"),
    (("model", "model_config_sha256"), "0" * 64),
    (("comparison", "baseline_config_sha256"), "0" * 64),
])
def test_config_refuses_off_registration_changes(tmp_path, path, mutate):
    raw = json.loads(cc.CONFIG_PATH.read_text())
    x = raw
    for k in path[:-1]:
        x = x[k]
    x[path[-1]] = mutate
    p = tmp_path / "c.json"
    p.write_text(json.dumps(raw))
    with pytest.raises(Exception):
        cc.load_challenger(p)


def test_storage_is_confined_and_disjoint_from_the_baseline(tmp_path):
    root = tmp_path / "data"
    (root / "shadow_l2").mkdir(parents=True)
    ok = cc.assert_challenger_path("shadow_l2_m3_compA/shadow_l2.duckdb", root)
    assert ok == (root / "shadow_l2_m3_compA" / "shadow_l2.duckdb").resolve()
    for bad in ("shadow_l2/shadow_l2.duckdb", "shadow_l2/daemon.lock", "shadow_l2.log", "sports.duckdb",
                "shadow_l2_m3_compA", "shadow_l2_m3_compA/../shadow_l2/x", "shadow_l2_m3_compAx/y", tmp_path / "x.db",
                root / "shadow_l2" / "heartbeat.json", "shadow_l2_m3_compA/sports.duckdb"):
        with pytest.raises(ValueError):
            cc.assert_challenger_path(bad, root)
    # a symlink escaping into the baseline directory is refused after resolution
    (root / "shadow_l2_m3_compA").mkdir()
    (root / "shadow_l2_m3_compA" / "link").symlink_to(root / "shadow_l2")
    with pytest.raises(ValueError):
        cc.assert_challenger_path("shadow_l2_m3_compA/link/shadow_l2.duckdb", root)
    base = cc.baseline_paths(root)
    assert base["db"] == (root / "shadow_l2" / "shadow_l2.duckdb").resolve()
    assert base["lock"] == (root / "shadow_l2" / "daemon.lock").resolve()


def test_daemon_refuses_a_store_inside_the_baseline_directory(tmp_path):
    cfg, sha = cc.load_challenger()
    root = tmp_path / "data"
    (root / "shadow_l2").mkdir(parents=True)
    with pytest.raises(ValueError):
        cd.CompAShadowDaemon(cfg=cfg, config_sha256=sha, session=sc.ReadOnlySession(), predictor=StubStack({}),
                             db_path=str(root / "shadow_l2" / "shadow_l2.duckdb"), write_heartbeat_file=False, root=root)
    assert not (root / "shadow_l2" / "shadow_l2.duckdb").exists()


def test_missing_agn_artifact_reports_model_unavailable(tmp_path):
    cfg, _ = cc.load_challenger()
    root = tmp_path / "data" / cc.CHALLENGER_DIR
    root.mkdir(parents=True)
    import os

    os.environ["SPORTS_DATA_DIR"] = str(tmp_path / "data")
    try:
        pr = AgnPredictor(root / "model", cfg.model.model_config_sha256, cfg.model.dev_end, cache_root=root / "cache",
                          history_root=root / "history")
        assert pr.status().startswith("model_unavailable")
        assert pr.predict("KXHIGHNY", EV, dt.date(2026, 12, 20), dt.datetime.now(UTC), []).probs is None
        (root / "model").mkdir()
        (root / "model" / "manifest.json").write_text(json.dumps({"model_config_sha256": cfg.model.model_config_sha256,
                                                                  "step": "d1_m3_agn", "train_end": "2026-10-01"}))
        pr = AgnPredictor(root / "model", cfg.model.model_config_sha256, cfg.model.dev_end, cache_root=root / "cache",
                          history_root=root / "history")
        assert "past the development end" in pr.status()
        (root / "model" / "manifest.json").write_text(json.dumps({"model_config_sha256": "m3", "step": "s4_agn",
                                                                  "train_end": "2026-08-19"}))
        pr = AgnPredictor(root / "model", cfg.model.model_config_sha256, cfg.model.dev_end, cache_root=root / "cache",
                          history_root=root / "history")
        assert "not the pre-registered d1_m3_agn" in pr.status()
    finally:
        os.environ.pop("SPORTS_DATA_DIR", None)


# --------------------------------------------------------------------------
# hardened reader
# --------------------------------------------------------------------------
class Scripted(BaseAdapter):
    def __init__(self, script):
        super().__init__()
        self.script, self.calls, self.closed = list(script), [], 0

    def send(self, request, **kw):
        self.calls.append((request.method, request.url))
        x = self.script.pop(0) if self.script else (200, {"ok": True}, {})
        if isinstance(x, Exception):
            raise x
        code, body, headers = x
        r = requests.Response()
        r.status_code, r.url, r.request = code, request.url, request
        r._content = body if isinstance(body, bytes) else json.dumps(body).encode()
        r.headers.update(headers)
        return r

    def close(self):
        self.closed += 1


def _reader(script, clock=None):
    ad = Scripted(script)
    s = sc.ReadOnlySession()
    s.mount("https://", ad)
    slept = []
    t = clock or [0.0]
    r = cd.HardenedKalshiReader(s, 1000.0, 5.0, sleep=slept.append, retries=3, clock=lambda: t[0], circuit_after=2)
    return r, ad, slept, t


def test_reader_reconnects_after_connection_errors_and_recovers():
    r, ad, slept, _ = _reader([requests.ConnectionError("reset"), requests.Timeout("slow"), (200, {"v": 1}, {})])
    assert r.get("/markets") == {"v": 1}
    assert r.network_errors == 2 and r.reconnects == 2 and ad.closed >= 2 and len(slept) >= 2
    assert all(m == "GET" for m, _ in ad.calls)


def test_reader_slows_down_on_429_and_honours_retry_after():
    r, ad, slept, t = _reader([(429, {}, {"Retry-After": "7"}), (429, {}, {}), (200, {"v": 2}, {})])
    g0 = r.limiter.gap
    assert r.get("/markets") == {"v": 2}
    assert r.rate_limited == 2 and 7.0 in slept and r.limiter.gap > g0
    t[0] += 1000  # after the slow-down period successes restore the base pace
    for _ in range(4):
        r.s.adapters["https://"].script.append((200, {}, {}))
        r.get("/markets")
    assert r.limiter.gap == pytest.approx(g0)


def test_reader_malformed_json_is_retried_and_4xx_is_not():
    r, ad, _, _ = _reader([(200, b"{trunc", {}), (200, {"v": 3}, {})])
    assert r.get("/markets") == {"v": 3}
    r, ad, _, _ = _reader([(404, {}, {})])
    with pytest.raises(requests.HTTPError):
        r.get("/markets/X")
    assert len(ad.calls) == 1


def test_circuit_breaker_stops_requests_then_half_opens():
    r, ad, _, t = _reader([(503, {}, {})] * 8)
    for _ in range(2):
        with pytest.raises(l2.RateLimitExhausted):
            r.get("/markets")
    n = len(ad.calls)
    assert r.circuit_open
    with pytest.raises(cd.CircuitOpen):
        r.get("/markets")
    assert len(ad.calls) == n  # nothing sent while open
    t[0] += 31
    ad.script = [(200, {"v": 4}, {})]
    assert r.get("/markets") == {"v": 4} and not r.circuit_open


# --------------------------------------------------------------------------
# pure Component A helpers
# --------------------------------------------------------------------------
def test_bracket_order_and_settlement_source_classification():
    assert [m["ticker"] for m in sorted(MKTS, key=ca.bracket_key)] == ORDERED
    c = ca.classify_settlement_source(RULES)
    assert c == {"source_class": "TWC", "mentions_twc": True, "mentions_nws": False, "cli_code": "CLINYC"}
    assert ca.classify_settlement_source("per the National Weather Service CLI")["source_class"] == "NWS"
    assert ca.classify_settlement_source(RULES, "NWS Daily Climate Report")["source_class"] == "TWC+NWS"
    assert ca.classify_settlement_source(None, "")["source_class"] == "unknown"


def test_event_view_requires_fresh_two_sided_on_grid_books():
    now = dt.datetime(2026, 12, 20, 11, 0, tzinfo=UTC)
    books = {"a": l2.L2.parse(_book(0.30, 0.33)), "b": l2.L2.parse(_book(0.30, 0.33)),
             "c": l2.L2.parse({"yes_dollars": [["0.3000", "1"]], "no_dollars": []}),
             "d": l2.L2.parse({"yes_dollars": [["0.3050", "1"]], "no_dollars": [["0.6000", "1"]]})}
    ts = {"a": now, "b": now - dt.timedelta(seconds=120), "c": now, "d": now}
    v = ca.event_view(["a", "b", "c", "d", "e"], books, ts, now, 60)
    assert v.quotable == (True, False, False, False, False)
    assert (v.bid_c[0], v.ask_c[0]) == (30, 33)
    assert "stale" in v.why[1] and "two-sided" in v.why[2] and "grid" in v.why[3] and v.why[4] == "no book"


def test_select_orders_live_equals_backtest_admission_without_resting_orders():
    cfg, _ = cc.load_challenger()
    acfg = ca.amm_config(cfg.strategy.amm)
    rng = np.random.default_rng(7)
    for _ in range(200):
        p = rng.dirichlet(np.ones(6))
        bb = rng.integers(1, 90, 6)
        ba = bb + rng.integers(1, 9, 6)
        held = amm.Position(6)
        for _ in range(rng.integers(0, 4)):
            held = held.add(int(rng.integers(0, 6)), int(rng.choice([1, -1])), 1, int(rng.integers(5, 95)))
        if amm.worst_case_loss_cents(held) > 300:
            continue
        others = int(rng.integers(0, 900))
        qe = amm.quote_event(p, bb.tolist(), ba.tolist(), [True] * 6, held, acfg, 0.0, None)
        a = [(q.bracket, q.side, q.price_cents) for q, _ in amm.select_orders(qe["quotes"], held, acfg, others, None)]
        b = [(q.bracket, q.side, q.price_cents) for q, _ in ca.select_orders_live(qe["quotes"], held, [], acfg, others, 1200)]
        assert a == b


# --------------------------------------------------------------------------
# a full simulated day against a fake Kalshi
# --------------------------------------------------------------------------
def test_full_day_component_a_matches_backtest_enforces_caps_and_reconciles(tmp_path):
    d, fake, clock, stack, root = _daemon(tmp_path)
    hb = _run(d, clock, clock[0])
    assert hb["markets"] == 6 and hb["books_polled"] == 6 and hb["decisions"] == 0 and hb["errors"] == 0
    t_post = dt.datetime(2026, 12, 20, 11, 0, 5, tzinfo=UTC)  # 06:00 EST anchor
    hb = _run(d, clock, t_post)
    assert hb["decisions"] == 6 and stack.calls[0][3] == dt.datetime(2026, 12, 20, 11, 0, tzinfo=UTC)
    con = duckdb.connect(str(d.db_path))
    orders = con.execute("""SELECT order_id, ticker, bracket, side, price_cents, post_yes_px, cost, contracts, status, edge
                            FROM l2_orders ORDER BY posted_ts, order_id""").fetchall()
    risk = con.execute("SELECT trigger, held_wc_cents, conservative_wc_cents, breach FROM l2_event_risk").fetchall()
    dec = con.execute("SELECT ticker, p, action, reservation, quotable FROM l2_decisions ORDER BY ticker").fetchall()
    src = con.execute("SELECT source_class, cli_code, market_class, mentions_twc, mentions_nws FROM l2_settlement_sources").fetchall()
    state = con.execute("SELECT tickers FROM l2_event_state").fetchone()
    con.close()
    # live orders == the backtest's Component A admission on the same probabilities and touch
    want = _expected(P, amm.Position(6))
    assert want, "the fixture must produce quotes"
    assert sorted((j, s, pc) for _, _, j, s, pc, *_ in orders) == sorted(want)
    assert json.loads(state[0]) == ORDERED
    for _, t, j, s, pc, px, cost, n, st, edge in orders:
        assert ORDERED[j] == t and n == 1 and st == "resting" and edge >= 0.02 - 1e-9
        assert float(px) == pc / 100 and float(cost) == pytest.approx(pc / 100 if s == 1 else 1 - pc / 100)
        bid, ask = TOUCH[j]
        assert pc < round(ask * 100) if s == 1 else pc > round(bid * 100)  # post-only: never crosses
    assert risk[-1][0] == "post" and risk[-1][1] == 0 and 0 < risk[-1][2] <= 300 and not risk[-1][3]
    assert len(dec) == 6 and all(q for *_, q in dec)
    assert src == [("TWC", "CLINYC", "TWC", True, False)]

    # a YES bid fills only on a strictly-through print outside the :51-:56 window
    yes = [o for o in orders if o[3] == 1][0]
    oid, t, j, _, pc = yes[:5]
    px = pc / 100
    fake.trades[t] = [_trade(t, dt.datetime(2026, 12, 20, 11, 10, tzinfo=UTC), px, 1)]  # touch: no fill
    _run(d, clock, dt.datetime(2026, 12, 20, 11, 10, 20, tzinfo=UTC))
    fake.trades[t].append(_trade(t, dt.datetime(2026, 12, 20, 11, 52, tzinfo=UTC), px - 0.01, 2))  # in the pull window
    hb = _run(d, clock, dt.datetime(2026, 12, 20, 11, 52, 20, tzinfo=UTC))
    assert hb["fills_total"] == 0 and hb["orders_pulled"] == len(orders)
    fill_ts = dt.datetime(2026, 12, 20, 11, 58, tzinfo=UTC)
    fake.trades[t].append(_trade(t, fill_ts, px - 0.01, 3))
    hb = _run(d, clock, dt.datetime(2026, 12, 20, 11, 58, 20, tzinfo=UTC))
    assert hb["fills_total"] == 1
    assert hb["max_event_wc_cents"] <= 300 and hb["portfolio_wc_cents"] <= 1200 and not hb["kill_switch"]
    for m in (1, 5, 15):
        _run(d, clock, fill_ts + dt.timedelta(minutes=m, seconds=10))
    hb = _run(d, clock, dt.datetime(2026, 12, 20, 12, 3, tzinfo=UTC))
    assert hb["orders_resting"] == 0 and hb["fills_total"] == 1

    # 10:00 EST anchor: the held YES contract skews the reservation prices exactly as in the backtest
    held = amm.Position(6).add(j, 1, 1, pc)
    t2 = dt.datetime(2026, 12, 20, 15, 0, 5, tzinfo=UTC)
    _run(d, clock, t2)
    con = duckdb.connect(str(d.db_path))
    o2 = con.execute("SELECT bracket, side, price_cents FROM l2_orders WHERE local_hour = 10").fetchall()
    fill_risk = con.execute("SELECT held_wc_cents, breach FROM l2_event_risk WHERE trigger = 'fill'").fetchall()
    mo = con.execute("SELECT horizon_s FROM l2_markouts ORDER BY 1").fetchall()
    con.close()
    assert sorted(o2) == sorted(_expected(P, held))
    assert fill_risk == [(pc, False)]  # the held YES contract can lose its cost and no more
    assert [h for (h,) in mo] == [60, 300, 900]

    # restart: positions, bracket order and resting orders come back from the store
    d.close()
    d2 = cd.CompAShadowDaemon(cfg=d.cfg, config_sha256=d.config_sha256, session=d.session, clock=lambda: clock[0],
                              sleep=lambda x: None, predictor=stack, db_path=d.db_path, write_heartbeat_file=False,
                              root=root)
    assert d2.ev_tickers[EV] == tuple(ORDERED) and d2.positions[EV].net_yes() == held.net_yes()
    assert {k for k, o in d2.orders.items() if o.status in ("resting", "pulled")} == \
           {k for k, o in d.orders.items() if o.status in ("resting", "pulled")}

    # settlement + reconciliation (the filled bracket loses: worst event loss = its cost)
    for m in (16, 17):
        _run(d2, clock, t2 + dt.timedelta(minutes=m * 4))
    fake.results = {x: ("yes" if x == ORDERED[(j + 1) % 6] else "no") for x in ORDERED}
    fake.candles[t] = [_candle(fill_ts, px - 0.01, px, px - 0.01, px + 0.02)]
    d2.t_settle = None
    _run(d2, clock, dt.datetime(2026, 12, 21, 13, 0, tzinfo=UTC))
    con = duckdb.connect(str(d.db_path))
    daily = con.execute("""SELECT orders, fills, contracts, net_pnl, worst_event_loss, worst_event_pnl, cap_breaches,
                                  kill_switch, settlement_sources, sim_fills, detail FROM l2_daily""").fetchone()
    hb_rows = con.execute("SELECT count(*), sum(errors), sum(rate_limited) FROM l2_heartbeat").fetchone()
    con.close()
    assert daily[1] == 1 and daily[2] == 1
    assert daily[3] == pytest.approx(-px) and daily[4] == pytest.approx(px) and daily[5] == pytest.approx(-px)
    assert daily[4] <= 3.0 and daily[6] == 0 and daily[7] is False
    assert json.loads(daily[8]) == {"TWC": 1} and daily[9] is not None
    assert hb_rows[0] >= 10 and hb_rows[1] == 0 and hb_rows[2] == 0
    # hard read-only: every request was a GET to a market-data path; only the challenger store was written
    assert fake.calls and all(m == "GET" for m, _ in fake.calls)
    assert not any(sc.refusal_reason(m, u) for m, u in fake.calls)
    assert sorted(p.name for p in (root / cc.CHALLENGER_DIR).iterdir()) == ["shadow_l2.duckdb"]
    assert not (root / "shadow_l2").exists()
    d2.close()


def test_kill_switch_withdraws_the_dates_orders_and_blocks_new_ones(tmp_path):
    d, fake, clock, stack, root = _daemon(tmp_path)
    _run(d, clock, clock[0])
    _run(d, clock, dt.datetime(2026, 12, 20, 11, 0, 5, tzinfo=UTC))
    live = [o for o in d.orders.values() if o.status == "resting"]
    assert live
    # tighten the cap below the current conservative worst case: a (simulated) breach must trip the switch
    d.acfg = ca.replace_cfg(d.acfg, max_event_loss_cents=1)
    with d.db():
        d._risk(EV, dt.date(2026, 12, 20), "test", clock[0])
    assert dt.date(2026, 12, 20) in d.killed and not [o for o in d.orders.values() if o.status == "resting"]
    d.acfg = ca.replace_cfg(d.acfg, max_event_loss_cents=300)
    hb = _run(d, clock, dt.datetime(2026, 12, 20, 15, 0, 5, tzinfo=UTC))
    con = duckdb.connect(str(d.db_path))
    st = {s for (s,) in con.execute("SELECT DISTINCT status FROM l2_orders WHERE local_hour = 6").fetchall()}
    n10 = con.execute("SELECT count(*) FROM l2_orders WHERE local_hour = 10").fetchone()[0]
    why = con.execute("SELECT DISTINCT reason FROM l2_decisions WHERE local_hour = 10").fetchall()
    kills = con.execute("SELECT count(*) FROM l2_kill").fetchone()[0]
    con.close()
    assert st == {"withdrawn"} and n10 == 0 and kills == 1 and hb["kill_switch"] is True
    assert why == [("kill switch active for the climate date",)]
    d.close()


def test_17_local_is_never_an_anchor_and_missing_probabilities_post_nothing(tmp_path):
    probs = dict(zip(ORDERED, P))
    probs[ORDERED[0]] = float("nan")
    d, fake, clock, stack, root = _daemon(tmp_path, probs=probs)
    _run(d, clock, clock[0])
    _run(d, clock, dt.datetime(2026, 12, 20, 11, 0, 5, tzinfo=UTC))
    for h in (15, 19, 22):  # 10:00 (missed > 15 min: recorded), 14:00, 17:00 EST
        _run(d, clock, dt.datetime(2026, 12, 20, h, 30, tzinfo=UTC))
    con = duckdb.connect(str(d.db_path))
    hours = {h for (h,) in con.execute("SELECT DISTINCT local_hour FROM l2_decisions").fetchall()}
    n = con.execute("SELECT count(*) FROM l2_orders").fetchone()[0]
    reasons = {r for (r,) in con.execute("SELECT DISTINCT reason FROM l2_decisions").fetchall()}
    con.close()
    assert 17 not in hours and hours <= {6, 10, 14} and n == 0
    assert "model probabilities incomplete or invalid for the event's brackets" in reasons
    d.close()


def test_circuit_open_is_one_error_row_per_cycle(tmp_path):
    d, fake, clock, stack, root = _daemon(tmp_path)
    _run(d, clock, clock[0])
    d.kalshi.circuit_until = d.kalshi.clock() + 1e6
    hb = _run(d, clock, clock[0] + dt.timedelta(seconds=20))
    assert hb["errors"] == 1 and hb["circuit_open"] and hb["status"] == "degraded"
    d.close()


def test_no_order_entry_names_in_the_challenger_modules():
    import re

    pat = re.compile(r"\.(post|put|patch|delete)\(|create_order|cancel_order|amend_order|batch_create", re.I)
    for f in ("compa_daemon.py", "compa_l2.py", "compa_config.py", "agn_runtime.py", "compa_telemetry.py",
              "dummy_control.py", "scorecard.py"):
        src = (Path(sc.__file__).parent / f).read_text()
        for i, line in enumerate(src.splitlines(), 1):
            assert not pat.search(line), f"{f}:{i}: {line.strip()}"
