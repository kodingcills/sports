"""Challenger telemetry and the in-process zero-weather control: ``depth_ahead`` at post / re-post / fill, 1 / 5 / 30
minute post-fill markouts by entry-anchor bucket, the dummy midpoint engine (same view, caps, pull window and strict
fills as Component A, separate tables), zero extra Kalshi requests, restart restore, settlement, and the lock-free
side-by-side scorecard."""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
from decimal import Decimal

import duckdb
import pytest

from sports.shadow import client as sc
from sports.shadow import compa_config as cc
from sports.shadow import compa_daemon as cd
from sports.shadow import compa_l2 as ca
from sports.shadow import compa_telemetry as tm
from sports.shadow import dummy_control as dc
from sports.shadow import l2daemon as l2
from sports.shadow import scorecard as scd
from sports.shadow.stack_live import Prediction
from sports.v2 import amm

from .test_shadow_compa import EV, ORDERED, P, TOUCH, FakeKalshi, StubStack, _expected, _run, _trade

UTC = dt.timezone.utc
D = Decimal


def T(h, m, s=0, day=20):
    return dt.datetime(2026, 12, day, h, m, s, tzinfo=UTC)


def _mk(tmp_path, telemetry=True, fake=None, clock=None):
    cfg, sha = cc.load_challenger()
    fake = fake or FakeKalshi()
    s = sc.ReadOnlySession()
    s.mount("https://", fake)
    clock = clock or [T(10, 59, 30)]
    root = tmp_path / "data"
    (root / cc.CHALLENGER_DIR).mkdir(parents=True, exist_ok=True)
    d = cd.CompAShadowDaemon(cfg=cfg, config_sha256=sha, session=s, clock=lambda: clock[0], sleep=lambda x: None,
                             predictor=StubStack(dict(zip(ORDERED, P))),
                             db_path=str(root / cc.CHALLENGER_DIR / "shadow_l2.duckdb"), write_heartbeat_file=False,
                             root=root, telemetry=telemetry)
    return d, fake, clock, root


def _view():
    books = {t: l2.L2.parse(FakeKalshi().books[t]) for t in ORDERED}
    now = T(11, 0, 5)
    return ca.event_view(ORDERED, books, {t: now for t in ORDERED}, now, 60), books


def _dummy_expected():
    cfg, _ = cc.load_challenger()
    acfg = ca.amm_config(cfg.strategy.amm)
    view, _ = _view()
    return [(q.bracket, q.side, q.price_cents) for q, _ in
            ca.select_orders_live(dc.dummy_quotes(view, acfg), amm.Position(6), [], acfg, 0, 1200)]


def _targets():
    """The challenger YES order and a control order on another market that the scenario fills."""
    c = next(x for x in _expected(P, amm.Position(6)) if x[1] == 1)
    chall_j = {j for j, *_ in _expected(P, amm.Position(6))}
    dm = _dummy_expected()
    d = next((x for x in dm if x[0] not in chall_j), None) or next(x for x in dm if x[0] != c[0])
    return c, d


def _through(side, pc):
    """A print strictly through a resting order's YES price."""
    return pc / 100 - 0.01 if side == 1 else pc / 100 + 0.01


SCHEDULE = ([T(10, 59, 30), T(11, 0, 5)] + [T(11, 10, 20) + dt.timedelta(seconds=20 * i) for i in range(9)]
            + [T(11, 15, 10), T(11, 40, 10), T(11, 52, 0), T(11, 57, 10)])


def _play(d, fake, clock, start=0, upto=None):
    (cj, cs, cpc), (dj, ds, dpc) = _targets()
    for at in SCHEDULE[start:upto]:
        if at == T(11, 10, 20):
            fake.trades[ORDERED[cj]] = [_trade(ORDERED[cj], T(11, 10), _through(cs, cpc), 1)]
            fake.trades[ORDERED[dj]] = [_trade(ORDERED[dj], T(11, 10), _through(ds, dpc), 2)]
        hb = _run(d, clock, at)
        assert hb["errors"] == 0, hb
    return hb


# --------------------------------------------------------------------------
# pure helpers
# --------------------------------------------------------------------------
def test_depth_ahead_counts_our_side_at_or_better_than_our_price():
    b = l2.L2.parse({"yes_dollars": [["0.2800", "5"], ["0.2900", "20"], ["0.3000", "7"]],
                     "no_dollars": [["0.6700", "9"], ["0.6600", "4"]]})  # touch 30 / 33
    cases = [(1, "0.29", 27, 20), (1, "0.30", 7, 7), (1, "0.31", 0, 0), (1, "0.28", 32, 5),
             (-1, "0.33", 9, 9), (-1, "0.34", 13, 4), (-1, "0.32", 0, 0)]
    for side, px, ahead, at in cases:
        x = tm.book_depth(b, side, D(px))
        assert (x.depth_ahead, x.qty_at_price) == (ahead, at), (side, px)
        assert x.top_of_book_depth == (7 if side == 1 else 9) and x.spread_cents == pytest.approx(3.0)
    empty = l2.L2.parse({"yes_dollars": [["0.3000", "7"]], "no_dollars": []})
    assert tm.book_depth(empty, -1, D("0.40")) == tm.Depth(0, 0, 0, None)


def test_microprice_and_time_of_day_buckets():
    assert tm.microprice(D("0.30"), D("10"), D("0.34"), D("30")) == pytest.approx((0.30 * 30 + 0.34 * 10) / 40)
    assert tm.microprice(D("0.30"), D("0"), D("0.34"), D("30")) is None
    assert [tm.tod_bucket(h) for h in (6, 10, 14, 17, None)] == ["06:00", "10:00", "14:00", "other", "other"]
    assert tm.local_hour(EV, T(11, 10)) == 6 and tm.local_hour("KXHIGHDEN-26DEC20", T(19, 0)) == 12


def test_dummy_quotes_are_midpoint_plus_spread_inside_component_a_band():
    cfg, _ = cc.load_challenger()
    acfg = ca.amm_config(cfg.strategy.amm)
    view, _ = _view()
    qs = dc.dummy_quotes(view, acfg)
    assert qs and {q.route for q in qs} == {"dummy_mid"}
    for q in qs:
        bid, ask = (round(x * 100) for x in TOUCH[q.bracket])
        mid = (bid + ask) / 2
        if q.side == 1:
            assert q.price_cents == min(math.floor(mid - 2), bid + 1, ask - 1) >= bid - acfg.max_depth_ticks
        else:
            assert q.price_cents == max(math.ceil(mid + 2), ask - 1, bid + 1) <= ask + acfg.max_depth_ticks
        assert q.edge >= 0.02 - 1e-12
    keys = [(-(q.edge * q.fill_prob), q.bracket, q.side) for q in qs]
    assert keys == sorted(keys)
    # no inventory skew: the quotes do not depend on any model or position
    assert dc.params(acfg, 1200)["weather_inputs"] == "none"


# --------------------------------------------------------------------------
# a simulated day
# --------------------------------------------------------------------------
def test_telemetry_and_control_make_no_extra_kalshi_request(tmp_path):
    on, fon, con_, _ = _mk(tmp_path / "on")
    off, foff, coff, _ = _mk(tmp_path / "off", telemetry=False)
    _play(on, fon, con_)
    _play(off, foff, coff)
    assert fon.calls == foff.calls and len(fon.calls) > 100
    assert all(m == "GET" for m, _ in fon.calls) and not any(sc.refusal_reason(m, u) for m, u in fon.calls)
    on.close()
    off.close()


def test_full_day_depth_markouts_and_isolated_dummy_control(tmp_path):
    d, fake, clock, root = _mk(tmp_path)
    (cj, cs, cpc), (dj, ds, dpc) = _targets()
    _play(d, fake, clock, upto=2)
    con = duckdb.connect(d.db_path)
    orders = con.execute("SELECT order_id, ticker, side, post_yes_px, bracket, price_cents FROM l2_orders").fetchall()
    dorders = con.execute("""SELECT order_id, ticker, side, post_yes_px, bracket, price_cents, strategy_id, status,
                                    n_brackets FROM dummy_orders""").fetchall()
    depth = {r[0]: r[1:] for r in con.execute("""SELECT order_id, event, depth_ahead, qty_at_price, top_of_book_depth,
                                                        spread_cents, strategy_id FROM l2_depth_ahead""").fetchall()}
    ddepth = {r[0]: r[1:] for r in con.execute("""SELECT order_id, event, depth_ahead, qty_at_price, top_of_book_depth,
                                                         spread_cents, strategy_id FROM dummy_depth_ahead""").fetchall()}
    ddec = con.execute("SELECT count(*), sum(n_orders) FROM dummy_decisions").fetchone()
    con.close()
    # the challenger is untouched by the control: its orders are still exactly Component A's admission
    assert sorted((j, s, pc) for _, _, s, _, j, pc in orders) == sorted(_expected(P, amm.Position(6)))
    assert sorted((j, s, pc) for _, _, s, _, j, pc, *_ in dorders) == sorted(_dummy_expected())
    assert {r[6] for r in dorders} == {"dummy_midpoint"} and {r[7] for r in dorders} == {"resting"}
    assert {r[8] for r in dorders} == {6} and ddec == (6, len(dorders))
    assert not {r[0] for r in orders} & {r[0] for r in dorders}
    _, books = _view()
    for rows, dep, sid in ((orders, depth, "m3_compA"), (dorders, ddepth, "dummy_midpoint")):
        assert set(dep) == {r[0] for r in rows}
        for oid, t, side, px, *_ in rows:
            x = tm.book_depth(books[t], side, D(str(px)))
            bid, ask = TOUCH[ORDERED.index(t)]
            assert dep[oid] == ("post", x.depth_ahead, x.qty_at_price, x.top_of_book_depth,
                                pytest.approx((ask - bid) * 100), sid)

    hb = _play(d, fake, clock, start=2)  # the rest of the schedule: fills, markouts, pull and re-post
    assert hb["fills_total"] >= 1 and hb["dummy_fills_total"] >= 1 and hb["markouts_pending"] == 0
    con = duckdb.connect(d.db_path)
    cf = con.execute("""SELECT o.order_id, o.ticker, o.side, o.post_yes_px, o.fill_ts FROM l2_orders o
                        WHERE status = 'filled'""").fetchall()
    df = con.execute("""SELECT o.order_id, o.ticker, o.side, o.post_yes_px, o.fill_ts, o.fill_seen_ts FROM dummy_orders o
                        WHERE status = 'filled'""").fetchall()
    mo = con.execute("""SELECT strategy_id, order_id, horizon_s, tod_bucket, fill_local_hour, source, mid_yes,
                               microprice_yes, markout_mid_cents, markout_micro_cents, due_ts, measured_ts
                        FROM l2_markouts_tod""").fetchall()
    dmo = con.execute("""SELECT strategy_id, order_id, horizon_s, tod_bucket, fill_local_hour, source, mid_yes,
                                microprice_yes, markout_mid_cents, markout_micro_cents, due_ts, measured_ts
                         FROM dummy_markouts_tod""").fetchall()
    fill_depth = con.execute("SELECT count(*) FROM l2_depth_ahead WHERE event = 'fill'").fetchone()[0]
    dfill_depth = con.execute("SELECT count(*) FROM dummy_depth_ahead WHERE event = 'fill'").fetchone()[0]
    reposts = con.execute("SELECT count(*) FROM l2_depth_ahead WHERE event = 'repost'").fetchone()[0]
    dreposts = con.execute("SELECT count(*) FROM dummy_depth_ahead WHERE event = 'repost'").fetchone()[0]
    drisk = con.execute("SELECT max(held_wc_cents), max(conservative_wc_cents), bool_or(breach) FROM dummy_event_risk").fetchone()
    leak = con.execute("SELECT count(*) FROM l2_orders WHERE order_id IN (SELECT order_id FROM dummy_orders)").fetchone()[0]
    con.close()
    assert ORDERED[cj] in {t for _, t, *_ in cf} and ORDERED[dj] in {t for _, t, *_ in df}
    assert fill_depth == len(cf) and dfill_depth == len(df) and leak == 0
    assert reposts == len(orders) - len(cf) and dreposts == len(dorders) - len(df)  # pulled :52, re-posted :57
    assert drisk[0] <= 300 and drisk[1] <= 300 and drisk[2] is False
    for fills, rows, sid in ((cf, mo, "m3_compA"), (df, dmo, "dummy_midpoint")):
        assert len(rows) == 3 * len(fills)
        by = {(r[1], r[2]): r for r in rows}
        for oid, t, side, px, fts, *_ in fills:
            bid, ask = TOUCH[ORDERED.index(t)]
            mid = (D(str(bid)) + D(str(ask))) / 2
            for h in (60, 300, 1800):
                r = by[(oid, h)]
                assert r[0] == sid and r[3] == "06:00" and r[4] == 6
                assert r[10] == fts + dt.timedelta(seconds=h) and r[11] >= r[10]
                assert r[11] - r[10] <= tm.MAX_WAIT and r[5] in ("live", "l2_tops")
                assert r[6] == mid and r[8] == pytest.approx(float(side * (mid - px) * 100))
                micro = (bid * 9 + ask * 7) / 16  # FakeKalshi book: 7 at the bid, 9 at the ask
                assert r[7] == pytest.approx(micro) and r[9] == pytest.approx(side * (micro - float(px)) * 100)
    # the control's print was pulled by the round-robin sweep: learnt late, timed by the print, markouts on time
    late = [r for r in df if r[1] == ORDERED[dj]][0]
    assert late[4] == T(11, 10).replace(tzinfo=None) and late[5] >= T(11, 10, 20).replace(tzinfo=None)

    # restart: the control's orders, positions and pending markouts come back from the store
    d.close()
    d2, *_ = _mk(tmp_path, fake=fake, clock=clock)
    assert d2.dummy.positions.keys() == d.dummy.positions.keys()
    for ev in d.dummy.positions:
        assert d2.dummy.positions[ev].net_yes() == d.dummy.positions[ev].net_yes()
    assert set(d2.dummy.orders) == set(d.dummy.orders) and d2.dummy.ev_tickers == d.dummy.ev_tickers

    # settlement: the control's daily P&L uses the challenger's settlement rows only
    for at in (T(12, 5), T(12, 9)):
        _run(d2, clock, at)
    fake.results = {x: ("yes" if x == ORDERED[2] else "no") for x in ORDERED}
    d2.t_settle = None
    hb = _run(d2, clock, T(13, 0, day=21))
    assert hb["errors"] == 0
    con = duckdb.connect(d.db_path)
    daily = con.execute("SELECT fills, contracts, net_pnl, worst_event_loss, cap_breaches, detail FROM dummy_daily").fetchone()
    fills = con.execute("""SELECT o.side, o.cost, m.result FROM dummy_orders o JOIN l2_markets m USING (ticker)
                           WHERE o.status = 'filled'""").fetchall()
    con.close()
    want = sum(float((1 if (r == "yes") == (s == 1) else 0) - float(c)) for s, c, r in fills)
    assert daily[0] == len(fills) and daily[2] == pytest.approx(want) and daily[3] <= 3.0 and daily[4] == 0
    assert set(json.loads(daily[5])["markouts_c"]) == {"60", "300", "1800"}
    assert sorted(p.name for p in (root / cc.CHALLENGER_DIR).iterdir()) == ["shadow_l2.duckdb"]
    assert not (root / "shadow_l2").exists()
    d2.close()


class NoModel(StubStack):
    def predict(self, series, ev, cdate, as_of, markets):
        return Prediction(None, "model_unavailable: test")


def test_control_fills_learnt_from_the_sweep_are_timed_by_the_print(tmp_path):
    """A model outage blocks the challenger (no orders) but not the control, whose markets' prints then arrive only
    through the round-robin sweep: fill time = print time, markouts at the first snapshot at or after each due time."""
    d, fake, clock, root = _mk(tmp_path)
    d.predictor = NoModel({})
    _run(d, clock, clock[0])
    _run(d, clock, T(11, 0, 5))
    dm = {(o.ticker, o.side, int(o.post_yes_px * 100)) for o in d.dummy.orders.values()}
    assert dm and not d.orders
    for t, side, pc in dm:  # a strictly-through print on every control order, 25 s after posting
        fake.trades[t] = fake.trades[t] + [_trade(t, T(11, 0, 30), _through(side, pc), len(fake.trades[t]) + 100 * pc)]
    at = T(11, 0, 45)  # first cycle after the print (a fake never serves a print from the future)
    while at <= T(11, 32, 0):
        hb = _run(d, clock, at)
        assert hb["errors"] == 0 and hb["fills_total"] == 0
        at += dt.timedelta(seconds=20)
    con = duckdb.connect(d.db_path)
    fills = con.execute("SELECT order_id, ticker, fill_ts, fill_seen_ts FROM dummy_orders WHERE status = 'filled'").fetchall()
    mo = con.execute("""SELECT k.order_id, k.horizon_s, k.source, k.due_ts, k.measured_ts,
                               (SELECT min(t.ts) FROM l2_tops t WHERE t.ticker = k.ticker AND t.ts >= k.due_ts)
                        FROM dummy_markouts_tod k""").fetchall()
    con.close()
    assert len(fills) == len(dm) and {f[2] for f in fills} == {T(11, 0, 30).replace(tzinfo=None)}
    assert max(f[3] for f in fills) - T(11, 0, 30).replace(tzinfo=None) >= dt.timedelta(seconds=100)
    assert len(mo) == 3 * len(fills) and all(r[4] == r[5] for r in mo)  # the snapshot the live path would have used
    assert {r[2] for r in mo if r[1] == 60} == {"live", "l2_tops"} and {r[2] for r in mo if r[1] == 1800} == {"live"}
    d.close()


def test_late_horizon_falls_back_to_recorded_top_of_book(tmp_path):
    d, fake, clock, root = _mk(tmp_path)
    _run(d, clock, clock[0])
    t = ORDERED[2]
    with d.db():
        d.con.execute("INSERT INTO l2_tops VALUES (?, ?, 0.30, 10, 0.34, 30, 2, 1, TRUE, 'x')", [T(11, 1, 7).replace(tzinfo=None), t])
        f = tm.PendingFill("o1", t, EV, dt.date(2026, 12, 20), 6, -1, 1, D("0.35"), T(11, 0))
        d.tracker.add(f)
        d.tracker.sweep(d.con, T(11, 11))  # +1m and +5m are due; only +1m has a recorded snapshot
        rows = d.con.execute("SELECT horizon_s, source, mid_yes, markout_mid_cents, measured_ts FROM l2_markouts_tod").fetchall()
    assert rows == [(60, "l2_tops", D("0.32"), pytest.approx(3.0), T(11, 1, 7).replace(tzinfo=None)),
                    (300, "missed", None, None, None)]
    assert "o1" in d.tracker.pending and d.tracker.pending["o1"].done == {60, 300}
    d.close()


def test_a_failing_control_never_disturbs_the_challenger(tmp_path):
    d, fake, clock, root = _mk(tmp_path)
    _run(d, clock, clock[0])

    def boom(*a, **k):
        raise RuntimeError("control bug")

    d.dummy.decide = boom
    hb = _run(d, clock, T(11, 0, 5))
    con = duckdb.connect(d.db_path)
    n = con.execute("SELECT count(*) FROM l2_orders").fetchone()[0]
    errs = con.execute("SELECT where_ FROM l2_errors").fetchall()
    con.close()
    assert n == len(_expected(P, amm.Position(6))) and hb["errors"] == 1 and errs == [(f"dummy decision {EV}",)]
    d.close()


# --------------------------------------------------------------------------
# scorecard
# --------------------------------------------------------------------------
def _baseline_store(root):
    p = root / "shadow_l2" / "shadow_l2.duckdb"
    p.parent.mkdir(parents=True)
    con = duckdb.connect(str(p))
    l2.create_tables(con)
    t = ORDERED[2]
    con.execute("INSERT INTO l2_markets VALUES (?, ?, 'KXHIGHNY', '2026-12-20', 'between', 42, 43, NULL, NULL, NULL, "
                "'finalized', 'no', NULL)", [t, EV])
    con.execute("""INSERT INTO l2_decisions VALUES ('d1', 'r', '2026-12-20 15:00:05', 'KXHIGHNY', ?, ?, '2026-12-20', 14,
                   '2026-12-20 15:00:00', 'm', 'ready', 5, 0.2, 0.29, 7, 0.32, 9, 0.305, 'no_bid', 'x', NULL)""", [EV, t])
    con.execute("""INSERT INTO l2_orders VALUES ('b1', 'd1', ?, ?, '2026-12-20', 14, -1, 0.32, 0.68, 0.2, 0.305,
                   '2026-12-20 15:00:05', '2026-12-20 16:00:05', 9, 'filled', '2026-12-20 15:10:00', 'trade_print',
                   'x', '2026-12-20 15:10:20')""", [t, EV])
    for m, (b, a) in enumerate([(0.29, 0.32), (0.28, 0.31), (0.30, 0.33)]):
        ts = [dt.datetime(2026, 12, 20, 15, 11, 5), dt.datetime(2026, 12, 20, 15, 15, 5),
              dt.datetime(2026, 12, 20, 15, 40, 5)][m]
        con.execute("INSERT INTO l2_tops VALUES (?, ?, ?, 10, ?, 10, 2, 1, TRUE, 'h')", [ts, t, b, a])
    con.execute("INSERT INTO l2_heartbeat VALUES (now()::TIMESTAMP, 'r', 1, 60, 60, 1, 1, 0, 0, 0, 0, 1, 70, 2, 0, 9, 'ready', 'ok')")
    con.close()
    (root / "shadow_l2" / "heartbeat.json").write_text(json.dumps({"ts": dt.datetime.now(UTC).isoformat(), "pid": 5445,
                                                                   "cycle": 1, "status": "ok", "errors_total": 0}))
    return p


def test_scorecard_side_by_side_from_lock_free_snapshots(tmp_path, capsys):
    d, fake, clock, root = _mk(tmp_path)
    _play(d, fake, clock)
    d.close()
    base = _baseline_store(root)
    digests = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (base, root / cc.CHALLENGER_DIR / "shadow_l2.duckdb")}
    res = scd.collect(root, dt.date(2026, 12, 19), now=T(13, 0), quiet_s=0.0)
    s = res["strategies"]
    assert set(s) == {"baseline", "challenger", "dummy"}
    b = s["baseline"]
    assert b["fills"] == 1 and b["pnl_dollars"] == pytest.approx(0.32) and b["depth_ahead_post_median"] == 9
    assert b["spread_post_median_cents"] == pytest.approx(3.0)
    # NO bid at YES 0.32: -(mid - 0.32) at 15:11:05 (+1m), 15:15:05 (+5m), 15:40:05 (+30m)
    assert b["markouts"]["14:00|60"]["mid_c"] == pytest.approx(-(0.305 - 0.32) * 100)
    assert b["markouts"]["14:00|300"]["mid_c"] == pytest.approx(-(0.295 - 0.32) * 100)
    assert b["markouts"]["14:00|1800"]["mid_c"] == pytest.approx(-(0.315 - 0.32) * 100)
    for k in ("challenger", "dummy"):
        assert s[k]["fills"] >= 1 and s[k]["depth_rows_post"] == s[k]["orders"]
        assert {c.split("|")[0] for c in s[k]["markouts"]} == {"06:00", "all"}
        assert s[k]["markouts"]["all|1800"]["n"] == s[k]["contracts"]
    assert s["challenger"]["health"]["errors_24h"] == 0 and s["baseline"]["health"]["pid"] == 5445
    txt = scd.render(res)
    for word in ("Frozen baseline M3", "M3 + Component A", "Dummy midpoint ctrl", "depth_ahead @post", "14:00  +30m",
                 "06:00  +1m"):
        assert word in txt
    # the live stores were only copied, never opened or changed
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in digests} == digests
    assert scd.main(["--data-root", str(root), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["strategies"]["baseline"]["fills"] == 1


def test_snapshot_waits_for_a_still_store(tmp_path):
    src = tmp_path / "s.duckdb"
    src.write_bytes(b"a" * 100)
    out = tmp_path / "out"
    out.mkdir()
    n = [0]

    def busy(_):  # the writer appends during the first two quiet periods
        n[0] += 1
        if n[0] <= 2:
            with open(src, "ab") as f:
                f.write(b"b")

    p = scd.snapshot(src, out, quiet_s=0.0, sleep=busy)
    assert p.read_bytes() == src.read_bytes() and n[0] == 3 and not (out / "s.duckdb.wal").exists()
    with pytest.raises(scd.SnapshotBusy):
        scd.snapshot(src, out, attempts=3, sleep=lambda _: src.write_bytes(src.read_bytes() + b"c"))
    with pytest.raises(FileNotFoundError):
        scd.snapshot(tmp_path / "missing.duckdb", out)
