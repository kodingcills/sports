"""Milestone-4 maker shadow: frozen config schema, strict trade-through fills, the :51-:56 cancel window,
the 17:00 local exclusion, markout math and sign, the read-only guard, storage isolation, the single
instance lock, and a full fake-transport day (post -> touch / window prints ignored -> strict fill ->
1/5/15 min markouts -> settlement -> daily reconciliation with the candle-simulator replay)."""

from __future__ import annotations

import datetime as dt
import json
import re
import shutil
from decimal import Decimal
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import duckdb
import numpy as np
import pandas as pd
import pytest
import requests
from requests.adapters import BaseAdapter

from sports.analysis.dev_stats import maker_orders
from sports.shadow import client as sc
from sports.shadow import l2daemon as l2
from sports.shadow import maker_l2 as mk
from sports.shadow.m4_config import CONFIG_PATH, REPO, M4Config, assert_shadow_path, load_frozen
from sports.shadow.stack_live import FrozenStackPredictor, Prediction

D = Decimal
UTC = dt.timezone.utc
SHADOW_PKG = REPO / "src" / "sports" / "shadow"


# --------------------------------------------------------------------------
# config schema
# --------------------------------------------------------------------------
def _raw() -> dict:
    return json.loads(CONFIG_PATH.read_text())


def test_frozen_config_loads_and_records_the_m3_reference():
    cfg, sha = load_frozen()
    assert len(sha) == 64
    assert cfg.model.name == "hybrid_stack" and cfg.model.frozen_config == "configs/m3_frozen.json"
    m3 = json.loads((REPO / "configs" / "m3_frozen.json").read_text())
    assert cfg.model.model_config_sha256 == m3["model_config_sha256"]
    assert cfg.strategy.entry_local_hours == (6, 10, 14) and 17 in cfg.strategy.excluded_entry_local_hours
    assert cfg.execution.fill_rule == "strict_trade_through" and cfg.execution.touch_fills is False
    assert cfg.execution.cancel_window_minutes == (51, 52, 53, 54, 55, 56)
    assert cfg.execution.maker_fee_rate == 0.0 and cfg.kelly.shrink == "none"
    assert cfg.telemetry.markout_horizons_seconds == (60, 300, 900)
    pf = cfg.pass_fail
    assert pf.evaluation_window.start == dt.date(2026, 12, 19)
    assert (pf.evaluation_window.max_days, pf.evaluation_window.max_fills) == (180, 6000)
    assert pf.bar2.psr0_min == 0.95 and pf.bar2.net_per_fill_min_dollars == 0.01
    assert pf.realism.fill_rate_reference == 0.53 and pf.realism.fill_rate_tolerance_pp == 10.0
    assert pf.realism.edge_per_fill_tolerance_dollars == 0.02
    assert not {"KXHIGHPHIL", "KXHIGHLAX"} & set(cfg.universe.series)


@pytest.mark.parametrize("mutate, msg", [
    (lambda c: c["universe"]["series"].append("KXHIGHPHIL"), "spatial-holdout"),
    (lambda c: c["universe"]["series"].append("KXHIGHLAX"), "spatial-holdout"),
    (lambda c: c["universe"]["series"].append("KXHIGHTBOS"), "development cities"),
    (lambda c: c["strategy"]["entry_local_hours"].append(17), "17:00"),
    (lambda c: c["execution"].__setitem__("touch_fills", True), "touch_fills"),
    (lambda c: c["execution"].__setitem__("cancel_window_minutes", [50, 51, 52]), "cancel window"),
    (lambda c: c["execution"].__setitem__("maker_fee_rate", 0.0175), "maker fee"),
    (lambda c: c["kelly"].__setitem__("shrink", "baker_mchale"), "shrink"),
    (lambda c: c["universe"].__setitem__("forward_start", "2026-11-01"), "burned holdout"),
    (lambda c: c["storage"].__setitem__("db", "data/sports.duckdb"), "research store"),
    (lambda c: c["storage"].__setitem__("db", "data/other.duckdb"), "data/shadow_l2"),
    (lambda c: c["storage"].__setitem__("heartbeat", "/tmp/hb.json"), "inside the repository"),
    (lambda c: c.__setitem__("surprise", 1), "Extra inputs"),
    (lambda c: c["telemetry"].__setitem__("markout_horizons_seconds", [60, 300]), "markouts"),
])
def test_config_schema_rejects_off_registration_changes(mutate, msg):
    c = _raw()
    mutate(c)
    with pytest.raises(ValueError, match=msg):
        M4Config.model_validate(c)


def test_config_refuses_a_changed_m3_model_config(tmp_path):
    (tmp_path / "configs").mkdir()
    m3 = json.loads((REPO / "configs" / "m3_frozen.json").read_text())
    m3["flat_theta"]["fixed_25m"]["hybrid_stack"] = 0.03
    (tmp_path / "configs" / "m3_frozen.json").write_text(json.dumps(m3))
    with pytest.raises(ValueError, match="hash"):
        load_frozen(CONFIG_PATH, repo=tmp_path)


# --------------------------------------------------------------------------
# rule, strict fills, cancel window, 17:00, markouts
# --------------------------------------------------------------------------
def _order(side=mk.YES, px="0.40", posted=dt.datetime(2026, 12, 20, 11, 0, 30, tzinfo=UTC), rest=60):
    return mk.Order("o1", "T", "E", dt.date(2026, 12, 20), 6, side, D(px), D(px) if side == mk.YES else 1 - D(px),
                    0.5, D("0.42"), posted, posted + dt.timedelta(minutes=rest))


def test_strict_trade_through_touch_never_fills():
    y = _order(mk.YES, "0.40")
    assert not mk.trade_fills(y, D("0.40"))  # touch
    assert not mk.trade_fills(y, D("0.41"))
    assert mk.trade_fills(y, D("0.39"))
    n = _order(mk.NO, "0.45")  # offer to sell YES at 0.45
    assert not mk.trade_fills(n, D("0.45"))
    assert not mk.trade_fills(n, D("0.44"))
    assert mk.trade_fills(n, D("0.46"))
    # book cross: strictly through only
    assert not mk.book_fills(y, D("0.38"), D("0.40")) and mk.book_fills(y, D("0.38"), D("0.39"))
    assert not mk.book_fills(n, D("0.45"), D("0.47")) and mk.book_fills(n, D("0.46"), D("0.47"))
    assert not mk.book_fills(y, None, None) and not mk.book_fills(n, None, None)


def test_cancel_window_51_to_56_pulls_the_quote():
    base = dt.datetime(2026, 12, 20, 11, 0, tzinfo=UTC)
    for m in range(60):
        assert mk.in_cancel_window(base.replace(minute=m)) == (51 <= m <= 56)
    o = _order(posted=base.replace(minute=30))
    assert mk.order_live_at(o, base.replace(minute=45))
    assert not mk.order_live_at(o, base.replace(minute=51))
    assert not mk.order_live_at(o, base.replace(minute=56, second=59))
    assert mk.order_live_at(o, base.replace(minute=57))
    assert not mk.order_live_at(o, base.replace(minute=30))  # strictly after posting
    assert not mk.order_live_at(o, base.replace(hour=12, minute=30, second=1))  # rest window over


def test_17_local_is_never_an_entry_and_anchors_follow_local_time():
    cfg, _ = load_frozen()
    hrs = tuple(cfg.strategy.entry_local_hours)
    assert [h for h in range(24) if mk.entry_hour_allowed(h, hrs, tuple(cfg.strategy.excluded_entry_local_hours))] == [6, 10, 14]
    assert not mk.entry_hour_allowed(17, hrs + (17,), (17,))  # excluded wins even if listed
    a = dict(mk.entry_anchors_utc("America/New_York", dt.date(2026, 12, 20), (6, 10, 14)))
    assert a[6] == dt.datetime(2026, 12, 20, 11, 0, tzinfo=UTC)
    a = dict(mk.entry_anchors_utc("America/Denver", dt.date(2026, 7, 1), (6,)))
    assert a[6] == dt.datetime(2026, 7, 1, 12, 0, tzinfo=UTC)  # MDT


def test_markout_math_and_sign_convention():
    # YES bid filled at 0.40: mid falls to 0.37 -> adverse (-3c); rises to 0.44 -> favourable (+4c)
    assert mk.markout(mk.YES, D("0.37"), D("0.40")) == D("-0.03")
    assert mk.markout(mk.YES, D("0.44"), D("0.40")) == D("0.04")
    # NO bid = YES offer at 0.60 filled: YES mid rises to 0.63 -> adverse (-3c); falls to 0.55 -> +5c
    assert mk.markout(mk.NO, D("0.63"), D("0.60")) == D("-0.03")
    assert mk.markout(mk.NO, D("0.55"), D("0.60")) == D("0.05")
    assert mk.mid_move(mk.YES, D("0.40"), D("0.42")) == D("-0.02")
    assert mk.mid_move(mk.NO, D("0.40"), D("0.42")) == D("0.02")
    assert mk.settle_net(mk.YES, D("0.40"), "yes") == D("0.60") and mk.settle_net(mk.YES, D("0.40"), "no") == D("-0.40")
    assert mk.settle_net(mk.NO, D("0.40"), "no") == D("0.60") and mk.settle_net(mk.NO, D("0.40"), "yes") == D("-0.40")
    with pytest.raises(ValueError):
        mk.settle_net(mk.YES, D("0.40"), "")


def test_live_rule_matches_the_development_simulator_rule():
    rng = np.random.default_rng(7)
    n = 4000
    b = rng.integers(1, 97, n) / 100
    a = np.minimum(b + rng.integers(1, 8, n) / 100, 0.99)
    p = rng.uniform(0, 1, n)
    f = pd.DataFrame({"two_sided": True, "quote_fresh": True, "yes_bid": b, "yes_ask": a, "raw_mid": (a + b) / 2,
                      "y": 0, "snapshot_id": np.arange(n), "market_ticker": "T", "as_of_ts": pd.Timestamp("2026-12-20"),
                      "climate_date": dt.date(2026, 12, 20), "local_hour": 10})
    ref = maker_orders(f, p, 0.02).set_index("snapshot_id")
    for i in range(n):
        d = mk.decide(float(p[i]), D(f"{b[i]:.2f}"), D(f"{a[i]:.2f}"), 0.02)
        if i in ref.index:
            assert d.side == ref.loc[i, "side"] and float(d.post_yes_px) == pytest.approx(ref.loc[i, "post_yes_px"])
            assert float(d.cost) == pytest.approx(ref.loc[i, "fill"])
        else:
            assert d.side == 0, (p[i], b[i], a[i])
    assert mk.decide(0.9, None, D("0.5"), 0.02).side == 0  # one-sided: no quote


# --------------------------------------------------------------------------
# read-only guard
# --------------------------------------------------------------------------
def test_read_only_guard_refuses_every_order_and_account_path():
    s = sc.ReadOnlySession()
    for m in ("POST", "PUT", "DELETE", "PATCH"):
        for path in ("/portfolio/orders", "/markets/X/orderbook", "/markets"):
            with pytest.raises(sc.LiveOrderRefused):
                s.request(m, f"{sc.KALSHI_API}{path}")
    for path in ("/portfolio/balance", "/portfolio/orders", "/portfolio/orders/batched", "/portfolio/positions",
                 "/portfolio/fills", "/orders", "/communications/rfqs", "/communications/quotes", "/api_keys"):
        with pytest.raises(sc.LiveOrderRefused):
            s.get(f"{sc.KALSHI_API}{path}")
    with pytest.raises(sc.LiveOrderRefused, match="signed"):
        s.get(f"{sc.KALSHI_API}/markets", headers={"KALSHI-ACCESS-KEY": "k"})
    # a prepared request that skips Session.request is still refused at send()
    with pytest.raises(sc.LiveOrderRefused):
        s.send(requests.Request("POST", f"{sc.KALSHI_API}/portfolio/orders", json={}).prepare())
    assert sc.refusal_reason("GET", f"{sc.KALSHI_API}/markets/KXHIGHNY-26DEC20-T48/orderbook") is None
    assert sc.refusal_reason("GET", f"{sc.KALSHI_API}/markets/trades?ticker=X") is None
    assert s.trust_env is False
    with pytest.raises(AssertionError):
        l2.KalshiReader(requests.Session(), 5.0, 5.0)  # the reader only accepts the read-only session


def test_no_order_entry_code_in_the_shadow_package():
    """Static guard: no HTTP write verbs or order-entry calls anywhere in the shadow package."""
    pat = re.compile(r"\.(post|put|patch|delete)\(|create_order|cancel_order|amend_order|batch_create", re.I)
    for f in SHADOW_PKG.glob("*.py"):
        for i, line in enumerate(f.read_text().splitlines(), 1):
            assert not pat.search(line), f"{f.name}:{i}: {line.strip()}"


# --------------------------------------------------------------------------
# storage isolation + single instance
# --------------------------------------------------------------------------
def test_storage_paths_are_confined_to_data_shadow_l2(tmp_path):
    assert assert_shadow_path("data/shadow_l2/shadow_l2.duckdb")
    assert assert_shadow_path(REPO / "data" / "shadow_l2" / "model" / "manifest.json")
    assert assert_shadow_path("data/shadow_l2.log", allow_log=True)
    for bad in ("data/sports.duckdb", "data/shadow_l2/../sports.duckdb", "data/shadow_l2/sports.duckdb",
                "data/other.duckdb", "data/shadow_l2.log", "shadow_l2/x.duckdb", tmp_path / "x.duckdb", "data/shadow_l2"):
        with pytest.raises(ValueError):
            assert_shadow_path(bad)
    with pytest.raises(ValueError):
        l2.check_test_db_path(tmp_path / "sports.duckdb")
    with pytest.raises(ValueError):
        l2.check_test_db_path(REPO / "data" / "scratch.duckdb")
    l2.check_test_db_path(tmp_path / "ok.duckdb")
    # .gitignore covers the shadow store, log and model artifacts
    ign = (REPO / ".gitignore").read_text().splitlines()
    assert "data/" in ign and "*.duckdb" in ign and "*.log" in ign


def test_single_instance_lock(tmp_path):
    lk = tmp_path / "daemon.lock"
    h = l2.acquire_lock(lk)
    with pytest.raises(l2.AlreadyRunning):
        l2.acquire_lock(lk)
    h.close()
    l2.acquire_lock(lk).close()


def test_missing_artifact_reports_model_unavailable(tmp_path):
    cfg, _ = load_frozen()
    pr = FrozenStackPredictor(tmp_path / "model", cfg.model.model_config_sha256, cfg.model.dev_end)
    assert pr.status().startswith("model_unavailable")
    assert pr.predict("KXHIGHNY", "E", dt.date(2026, 12, 20), dt.datetime.now(UTC), []).probs is None
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "manifest.json").write_text(json.dumps({"model_config_sha256": cfg.model.model_config_sha256,
                                                                   "train_end": "2026-10-01"}))
    pr = FrozenStackPredictor(tmp_path / "model", cfg.model.model_config_sha256, cfg.model.dev_end)
    assert "past the development end" in pr.status()


# --------------------------------------------------------------------------
# one simulated day against a fake Kalshi
# --------------------------------------------------------------------------
EV = "KXHIGHNY-26DEC20"
TK = [f"{EV}-B40.5", f"{EV}-B42.5", f"{EV}-T43"]


class FakeKalshi(BaseAdapter):
    def __init__(self):
        super().__init__()
        self.calls = []
        self.books = {t: {"yes_dollars": [["0.3800", "10"], ["0.4000", "5"]], "no_dollars": [["0.5500", "4"]]} for t in TK}
        self.trades = {t: [] for t in TK}
        self.results = {}
        self.candles = {t: [] for t in TK}

    def send(self, request, **kw):
        self.calls.append((request.method, request.url))
        u = urlparse(request.url)
        q = parse_qs(u.query)
        path = u.path.split("/trade-api/v2", 1)[1]
        if path == "/markets":
            body = {"markets": [{"ticker": t, "event_ticker": EV, "strike_type": "between", "floor_strike": 40 + i,
                                 "cap_strike": 41 + i, "close_time": "2026-12-21T04:59:00Z"} for i, t in enumerate(TK)]
                    if q["series_ticker"][0] == "KXHIGHNY" else [], "cursor": ""}
        elif path.endswith("/orderbook"):
            body = {"orderbook_fp": self.books[path.split("/")[2]]}
        elif path == "/markets/trades":
            t, mn = q["ticker"][0], int(q.get("min_ts", ["0"])[0])
            body = {"trades": [x for x in self.trades[t] if l2.parse_ts(x["created_time"]).timestamp() >= mn], "cursor": ""}
        elif path.endswith("/candlesticks"):
            body = {"candlesticks": self.candles[path.split("/")[4]]}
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


def _trade(t, ts, yes_px, i):
    return {"trade_id": f"tr{i}", "ticker": t, "created_time": ts.isoformat().replace("+00:00", "Z"),
            "yes_price_dollars": f"{yes_px:.4f}", "no_price_dollars": f"{1 - yes_px:.4f}", "count_fp": "3.00",
            "taker_side": "no"}


def _candle(ts, lo, hi, bid, ask):
    return {"end_period_ts": int(ts.timestamp()), "open_interest_fp": "10", "volume_fp": "3",
            "price": {"low_dollars": f"{lo:.4f}", "high_dollars": f"{hi:.4f}", "open_dollars": None,
                      "close_dollars": None, "mean_dollars": None, "previous_dollars": None},
            "yes_bid": {"open_dollars": f"{bid:.4f}", "low_dollars": f"{bid:.4f}", "high_dollars": f"{bid:.4f}",
                        "close_dollars": f"{bid:.4f}"},
            "yes_ask": {"open_dollars": f"{ask:.4f}", "low_dollars": f"{ask:.4f}", "high_dollars": f"{ask:.4f}",
                        "close_dollars": f"{ask:.4f}"}}


class StubStack:
    name = "hybrid_stack"

    def __init__(self, probs):
        self.probs, self.calls = probs, []

    def status(self):
        return "ready"

    def predict(self, series, ev, cd, as_of, markets):
        self.calls.append((series, ev, cd, as_of))
        return Prediction({m["ticker"]: self.probs[m["ticker"]] for m in markets}, "ready")


def test_full_day_post_strict_fill_markouts_settlement_and_reconciliation(tmp_path):
    cfg, sha = load_frozen()
    fake = FakeKalshi()
    s = sc.ReadOnlySession()
    s.mount("https://", fake)
    clock = [dt.datetime(2026, 12, 20, 10, 59, 30, tzinfo=UTC)]  # 05:59:30 EST: before the 06:00 anchor
    stack = StubStack({TK[0]: 0.70, TK[1]: 0.20, TK[2]: 0.10})
    db = tmp_path / "shadow_l2.duckdb"
    d = l2.L2ShadowDaemon(cfg, sha, session=s, clock=lambda: clock[0], sleep=lambda x: None, predictor=stack,
                          db_path=str(db), write_heartbeat_file=False)

    def cycle(at):
        clock[0] = at
        hb = d.cycle()
        if d.jobs:  # let the predictor thread finish, then decide in the next cycle at the same instant
            for fut, *_ in list(d.jobs.values()):
                fut.result(timeout=10)
            hb = d.cycle()
        return hb

    hb = cycle(clock[0])
    assert hb["markets"] == 3 and hb["books_polled"] == 3 and hb["decisions"] == 0 and hb["errors"] == 0
    t_post = dt.datetime(2026, 12, 20, 11, 0, 5, tzinfo=UTC)
    hb = cycle(t_post)
    assert hb["decisions"] == 3 and stack.calls and stack.calls[0][1] == EV
    assert stack.calls[0][3] == dt.datetime(2026, 12, 20, 11, 0, tzinfo=UTC)  # predicted as of the anchor itself
    con = duckdb.connect(str(db))
    orders = con.execute("SELECT ticker, side, post_yes_px, cost, status, queue_ahead_qty FROM l2_orders ORDER BY ticker").fetchall()
    con.close()
    # book: YES bid 0.40, YES ask 0.45, mid 0.425. B40.5 p=0.70 -> YES bid at 0.40; B42.5 p=0.20 and T43 p=0.10 -> NO bids (offer YES at 0.45)
    assert [(t, sd, float(px)) for t, sd, px, *_ in orders] == [(TK[0], 1, 0.40), (TK[1], -1, 0.45), (TK[2], -1, 0.45)]
    assert all(st == "resting" for *_, st, _ in orders) and float(orders[0][5]) == 5.0  # queue ahead at 0.40

    # prints for the YES bid at 0.40 on TK[0]: a touch (0.40) at 11:10, a strictly-through print inside the
    # :51-:56 window (0.39 at 11:53), then a strictly-through print at 11:58 -> fills at 11:58 only
    fake.trades[TK[0]] = [_trade(TK[0], dt.datetime(2026, 12, 20, 11, 10, tzinfo=UTC), 0.40, 1)]
    cycle(dt.datetime(2026, 12, 20, 11, 10, 20, tzinfo=UTC))
    fake.trades[TK[0]].append(_trade(TK[0], dt.datetime(2026, 12, 20, 11, 53, tzinfo=UTC), 0.39, 2))
    hb = cycle(dt.datetime(2026, 12, 20, 11, 53, 20, tzinfo=UTC))
    assert hb["orders_pulled"] == 3 and hb["fills_total"] == 0
    fill_ts = dt.datetime(2026, 12, 20, 11, 58, tzinfo=UTC)
    fake.trades[TK[0]].append(_trade(TK[0], fill_ts, 0.39, 3))
    hb = cycle(dt.datetime(2026, 12, 20, 11, 58, 20, tzinfo=UTC))
    assert hb["fills_total"] == 1 and hb["orders_resting"] == 2

    # markouts: book moves against the YES bid (bid 0.36 / ask 0.38 -> mid 0.37)
    fake.books[TK[0]] = {"yes_dollars": [["0.3600", "5"]], "no_dollars": [["0.6200", "4"]]}
    for m in (1, 5, 15):
        cycle(fill_ts + dt.timedelta(minutes=m, seconds=10))
    # the two NO bids: only a touch at 0.45 -> never fill, expire after the 60 min rest
    fake.trades[TK[1]] = [_trade(TK[1], dt.datetime(2026, 12, 20, 11, 30, tzinfo=UTC), 0.45, 4)]
    hb = cycle(dt.datetime(2026, 12, 20, 12, 3, tzinfo=UTC))
    assert hb["fills_total"] == 1 and hb["orders_resting"] == 0

    con = duckdb.connect(str(db))
    mo = con.execute("SELECT horizon_s, mid_yes, markout, mid_move FROM l2_markouts ORDER BY 1").fetchall()
    st = dict(con.execute("SELECT ticker, status FROM l2_orders").fetchall())
    fill = con.execute("SELECT fill_ts, fill_trigger, fill_ref FROM l2_orders WHERE status = 'filled'").fetchone()
    ev = [e for (e,) in con.execute("SELECT event FROM l2_order_events ORDER BY ts").fetchall()]
    con.close()
    assert [h for h, *_ in mo] == [60, 300, 900]
    assert all(float(m) == pytest.approx(0.37) and float(x) == pytest.approx(-0.03) and float(mm) == pytest.approx(-0.055)
               for _, m, x, mm in mo)
    assert l2.aware(fill[0]) == fill_ts and fill[1] == "trade_print" and "tr3" in fill[2]
    assert st == {TK[0]: "filled", TK[1]: "expired", TK[2]: "expired"}
    assert {"post", "pull", "repost", "fill", "expire"} <= set(ev)

    # settlement + daily reconciliation (with the 1-minute candle simulator replay on the same orders)
    fake.results = {TK[0]: "yes", TK[1]: "no", TK[2]: "no"}
    fake.candles[TK[0]] = [_candle(fill_ts, 0.39, 0.40, 0.38, 0.40)]
    fake.candles[TK[1]] = [_candle(dt.datetime(2026, 12, 20, 11, 30, tzinfo=UTC), 0.45, 0.45, 0.44, 0.45)]
    d.t_settle = None
    cycle(dt.datetime(2026, 12, 21, 13, 0, tzinfo=UTC))
    con = duckdb.connect(str(db))
    daily = con.execute("SELECT orders, fills, fill_rate, net_pnl, net_per_fill, markout_60, sim_fills, sim_net_per_fill, "
                        "edge_gate, detail FROM l2_daily").fetchone()
    dec_hours = {h for (h,) in con.execute("SELECT DISTINCT local_hour FROM l2_decisions").fetchall()}
    hb_rows = con.execute("SELECT count(*), sum(errors), sum(rate_limited) FROM l2_heartbeat").fetchone()
    con.close()
    assert daily[:3] == (3, 1, pytest.approx(1 / 3))
    assert daily[3] == pytest.approx(0.60) and daily[4] == pytest.approx(0.60) and daily[5] == pytest.approx(-0.03)
    assert daily[6] == 1 and daily[7] == pytest.approx(0.60) and daily[8] is True
    assert json.loads(daily[9])["bar1"]["event_anchors"] >= 1
    assert 17 not in dec_hours and dec_hours <= {6, 10, 14}
    assert hb_rows[0] >= 10 and hb_rows[1] == 0 and hb_rows[2] == 0
    # hard read-only: every request was a GET to a market-data path; nothing else was written
    assert fake.calls and all(m == "GET" for m, _ in fake.calls)
    assert not any(sc.refusal_reason(m, u) for m, u in fake.calls)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["shadow_l2.duckdb"]
    d.close()


def test_17_local_anchor_is_skipped_and_missed_anchors_are_recorded(tmp_path):
    cfg, sha = load_frozen()
    fake = FakeKalshi()
    s = sc.ReadOnlySession()
    s.mount("https://", fake)
    stack = StubStack({TK[0]: 0.70, TK[1]: 0.20, TK[2]: 0.10})
    at = dt.datetime(2026, 12, 20, 22, 5, tzinfo=UTC)  # 17:05 EST: 06/10/14 long past, 17:00 not an entry
    d = l2.L2ShadowDaemon(cfg, sha, session=s, clock=lambda: at, sleep=lambda x: None, predictor=stack,
                          db_path=str(tmp_path / "s.duckdb"), write_heartbeat_file=False)
    d.cycle()
    d.close()
    con = duckdb.connect(str(tmp_path / "s.duckdb"))
    rows = con.execute("SELECT local_hour, model_status, action FROM l2_decisions").fetchall()
    n_orders = con.execute("SELECT count(*) FROM l2_orders").fetchone()[0]
    preds = con.execute("SELECT local_hour, status, probs FROM l2_predictions ORDER BY 1").fetchall()
    con.close()
    assert [(h, st.split(":")[0], pr) for h, st, pr in preds] == [(6, "missed_anchor", None), (10, "missed_anchor", None),
                                                                 (14, "missed_anchor", None)]
    assert {h for h, *_ in rows} == {6, 10, 14} and not stack.calls and n_orders == 0
    assert all(s.startswith("missed_anchor") and a == "none" for _, s, a in rows)


def test_depth_recording_is_capped_throttled_and_disk_guarded(tmp_path, monkeypatch):
    cfg, sha = load_frozen()
    fake = FakeKalshi()
    deep = {"yes_dollars": [[f"{x / 100:.4f}", "1"] for x in range(1, 31)],
            "no_dollars": [[f"{x / 100:.4f}", "1"] for x in range(1, 31)]}
    s = sc.ReadOnlySession()
    s.mount("https://", fake)
    clock = [dt.datetime(2026, 12, 20, 8, 0, tzinfo=UTC)]
    d = l2.L2ShadowDaemon(cfg, sha, session=s, clock=lambda: clock[0], sleep=lambda x: None,
                          predictor=StubStack({t: 1 / 3 for t in TK}), db_path=str(tmp_path / "s.duckdb"),
                          write_heartbeat_file=False)
    fake.books = {t: dict(deep) for t in TK}
    hb = d.cycle()
    assert hb["levels_written"] == 3 * 2 * cfg.recording.levels_per_side and hb["recording"] == "full"
    fake.books = {t: {"yes_dollars": deep["yes_dollars"][:-1], "no_dollars": deep["no_dollars"]} for t in TK}
    clock[0] += dt.timedelta(seconds=20)
    hb = d.cycle()
    assert hb["books_changed"] == 3 and hb["levels_written"] == 0  # changed, but within the 60 s throttle
    clock[0] += dt.timedelta(seconds=60)
    assert d.cycle()["levels_written"] == 3 * 2 * cfg.recording.levels_per_side
    Usage = type("U", (), {})
    for free_gb, mode in ((2.0, "tops"), (0.5, "paused")):
        u = Usage()
        u.free = free_gb * 1e9
        monkeypatch.setattr(l2.shutil, "disk_usage", lambda p, u=u: u)
        fake.books = {t: dict(deep) for t in TK}
        clock[0] += dt.timedelta(seconds=90)
        hb = d.cycle()
        if mode == "tops":
            assert hb["recording"] == "tops" and hb["levels_written"] == 0 and hb["books_polled"] == 3
        else:
            assert hb["status"] == "paused_low_disk"
    d.close()


def test_trade_sweep_is_spread_round_robin(tmp_path):
    cfg, sha = load_frozen()
    s = sc.ReadOnlySession()
    s.mount("https://", FakeKalshi())
    d = l2.L2ShadowDaemon(cfg, sha, session=s, clock=lambda: dt.datetime(2026, 12, 20, 8, tzinfo=UTC),
                          sleep=lambda x: None, predictor=StubStack({}), db_path=str(tmp_path / "s.duckdb"),
                          write_heartbeat_file=False)
    d.markets = {f"M{i:02d}": {} for i in range(60)}
    per_cycle = [d.sweep_slice() for _ in range(6)]  # 60 markets, 20 s cycles, 120 s sweep -> 10 per cycle
    assert all(len(x) == 10 for x in per_cycle) and sorted(sum(per_cycle, [])) == sorted(d.markets)
    d.close()


def test_tampered_artifact_is_refused_and_caches_are_pruned(tmp_path, monkeypatch):
    cfg, _ = load_frozen()
    md = tmp_path / "model"
    md.mkdir()
    (md / "train.parquet").write_bytes(b"not the frozen frame")
    (md / "stack.pkl").write_bytes(b"x")
    (md / "manifest.json").write_text(json.dumps({"model_config_sha256": cfg.model.model_config_sha256,
                                                  "train_end": "2026-08-19", "train_sha256": "0" * 64,
                                                  "stack_sha256": "0" * 64, "aci_tau": 1.0}))
    pr = FrozenStackPredictor(md, cfg.model.model_config_sha256, cfg.model.dev_end)
    assert pr.status().startswith("model_unavailable: artifact failed to load") and "hashes" in pr.status()
    from sports.shadow import live_features as lf

    monkeypatch.setattr(lf, "REPO", tmp_path)
    root = tmp_path / "data" / "shadow_l2" / "cache"
    for name in ("20261215T1100Z", "20261219T1100Z", "skew"):
        (root / name).mkdir(parents=True)
    assert lf.prune_cache(keep_days=2, now=dt.datetime(2026, 12, 20, 12, tzinfo=UTC)) == 1
    assert sorted(p.name for p in root.iterdir()) == ["20261219T1100Z", "skew"]
