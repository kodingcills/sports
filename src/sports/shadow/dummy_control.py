"""Zero-weather dummy midpoint control: a second, isolated paper-execution engine inside the challenger shadow.

It sees exactly what M3 + Component A sees and nothing else: the same event, at the same instant (the challenger's
anchor decision), on the same ``compa_l2.event_view`` of the same polled L2 books, and later the same book
snapshots and trade prints. It uses no weather information at all:

* **Quotes** (``dummy_quotes``): for every quotable bracket, centre = the Kalshi book mid ``(bid + ask) / 2`` and a
  flat half-spread ``HALF_SPREAD`` ($0.02, Component A's ``min_edge``); a YES bid at ``floor(mid - 0.02)`` and a
  YES offer (NO bid) at ``ceil(mid + 0.02)``, each pushed through Component A's post-only band (never crossing, at
  most 1 tick inside and 3 ticks behind the touch) by the same ``amm`` code. No inventory skew, no model.
* **Admission**: Component A's greedy expected-edge order and ``compa_l2.select_orders_live`` / ``amm.fits_caps``
  with the same caps: $3.00 worst case per event over every subset of held + resting orders, 3 contracts per
  bracket side, $12.00 per climate date over the control's own events. One contract per order.
* **Execution**: the challenger's pre-registered rules: 60-minute rest, pulled :51-:56 and re-posted after, strict
  trade-through fills only (a print or a book strictly through our price outside the pull window), maker fee 0,
  held to settlement. Settlement results are the challenger's ``l2_markets`` rows (no extra request is made).
* **Isolation**: every row goes to ``dummy_*`` tables with ``strategy_id = 'dummy_midpoint'``; the engine holds its
  own orders, positions, risk, kill switch and markout tracker, so M3 + Component A accounting never sees it.

Trade prints for a market without a live challenger order are pulled by the round-robin sweep (about every
``trade_sweep_seconds``), so a control fill there can be learnt up to that late. Its fill time is the print's own
time, its markouts fall back to the recorded ``l2_tops`` snapshots, and its orders expire only after a grace that
covers one full sweep, so the late discovery changes no outcome.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import logging
import uuid
from decimal import Decimal

from sports.v2 import amm

from . import compa_l2 as ca
from . import compa_telemetry as tm
from . import maker_l2 as mk

log = logging.getLogger("sports.shadow.dummy")
STRATEGY_ID = "dummy_midpoint"
HALF_SPREAD = 0.02
BASE_EXPIRY_GRACE = dt.timedelta(seconds=90)

DDL = {
    "dummy_runs": "run_id VARCHAR, started_ts TIMESTAMP, strategy_id VARCHAR, params VARCHAR, params_sha256 VARCHAR",
    "dummy_decisions": ("decision_id VARCHAR PRIMARY KEY, run_id VARCHAR, ts TIMESTAMP, series VARCHAR, "
                        "event_ticker VARCHAR, ticker VARCHAR, climate_date DATE, local_hour INTEGER, anchor_ts TIMESTAMP, "
                        "bracket INTEGER, yes_bid DECIMAL(6,4), yes_bid_qty DECIMAL(16,2), yes_ask DECIMAL(6,4), "
                        "yes_ask_qty DECIMAL(16,2), mid DECIMAL(7,5), quotable BOOLEAN, action VARCHAR, reason VARCHAR, "
                        "n_orders INTEGER"),
    "dummy_orders": ("order_id VARCHAR PRIMARY KEY, decision_id VARCHAR, run_id VARCHAR, strategy_id VARCHAR, "
                     "ticker VARCHAR, event_ticker VARCHAR, climate_date DATE, local_hour INTEGER, side INTEGER, "
                     "post_yes_px DECIMAL(6,4), cost DECIMAL(6,4), mid0 DECIMAL(7,5), posted_ts TIMESTAMP, "
                     "expires_ts TIMESTAMP, status VARCHAR, fill_ts TIMESTAMP, fill_trigger VARCHAR, fill_ref VARCHAR, "
                     "fill_seen_ts TIMESTAMP, bracket INTEGER, n_brackets INTEGER, contracts INTEGER, "
                     "price_cents INTEGER, edge DOUBLE, queue_ticks INTEGER"),
    "dummy_order_events": "ts TIMESTAMP, order_id VARCHAR, event VARCHAR, detail VARCHAR",
    "dummy_event_state": ("event_ticker VARCHAR PRIMARY KEY, series VARCHAR, climate_date DATE, tickers VARCHAR, "
                          "first_decision_ts TIMESTAMP"),
    "dummy_event_risk": ("ts TIMESTAMP, run_id VARCHAR, event_ticker VARCHAR, climate_date DATE, trigger VARCHAR, "
                         "held_wc_cents INTEGER, conservative_wc_cents INTEGER, date_portfolio_wc_cents INTEGER, "
                         "n_resting INTEGER, net_yes VARCHAR, breach BOOLEAN"),
    "dummy_kill": "ts TIMESTAMP, run_id VARCHAR, climate_date DATE, reason VARCHAR",
    "dummy_daily": ("climate_date DATE PRIMARY KEY, computed_ts TIMESTAMP, orders INTEGER, fills INTEGER, "
                    "contracts INTEGER, fill_rate DOUBLE, net_pnl DOUBLE, net_per_fill DOUBLE, markout_60_c DOUBLE, "
                    "markout_300_c DOUBLE, markout_1800_c DOUBLE, worst_event_loss DOUBLE, cap_breaches INTEGER, "
                    "kill_switch BOOLEAN, detail VARCHAR"),
    "dummy_depth_ahead": tm.DEPTH_COLS,
    "dummy_markouts_tod": tm.MARKOUT_COLS,
}


def params(acfg, portfolio_cap: int) -> dict:
    return {"strategy_id": STRATEGY_ID, "centre": "Kalshi L2 mid (yes_bid + yes_ask) / 2", "half_spread": HALF_SPREAD,
            "improve_ticks": acfg.improve_ticks, "max_depth_ticks": acfg.max_depth_ticks, "min_edge": acfg.min_edge,
            "order_size": acfg.order_size, "max_bracket_contracts": acfg.max_bracket_contracts,
            "max_event_loss_cents": acfg.max_event_loss_cents, "portfolio_cap_cents": portfolio_cap,
            "weather_inputs": "none"}


def dummy_quotes(view: ca.EventView, acfg) -> list[amm.Quote]:
    """Candidate quotes, sorted like Component A's (expected edge = edge x queue fill prior, then bracket, side)."""
    out = []
    for j in range(len(view.tickers)):
        if not view.quotable[j]:
            continue
        c = (view.bid_c[j] + view.ask_c[j]) / 200.0
        for x in (amm._bid_quote(j, c, HALF_SPREAD, view.bid_c[j], view.ask_c[j], acfg),
                  amm._ask_quote(j, c, HALF_SPREAD, view.bid_c[j], view.ask_c[j], acfg)):
            if x is not None:
                out.append(dataclasses.replace(x, route="dummy_mid", fill_prob=amm.fill_prob(x.queue)))
    out.sort(key=lambda x: (-(x.edge * x.fill_prob), x.bracket, x.side))
    return out


class DummyMidpointEngine:
    def __init__(self, acfg, portfolio_cap: int, cancel_minutes: tuple[int, ...], fill_triggers: tuple[str, ...],
                 rest_minutes: int, expiry_grace: dt.timedelta, run_id: str, books, err):
        self.acfg, self.portfolio_cap = acfg, int(portfolio_cap)
        self.cm, self.triggers, self.rest = tuple(cancel_minutes), tuple(fill_triggers), int(rest_minutes)
        self.grace = max(BASE_EXPIRY_GRACE, expiry_grace)
        self.run_id = run_id
        self.books = books  # ticker -> (L2 | None, polled ts | None): the challenger's current snapshots
        self.err = err
        self.orders: dict[str, mk.Order] = {}
        self.meta: dict[str, tuple[str, int, int, int]] = {}  # order_id -> (event, bracket, contracts, cents)
        self.positions: dict[str, amm.Position] = {}
        self.ev_tickers: dict[str, tuple[str, ...]] = {}
        self.ev_date: dict[str, dt.date] = {}
        self.killed: set[dt.date] = set()
        self.tracker = tm.MarkoutTracker("dummy_markouts_tod", STRATEGY_ID)
        self.params = params(acfg, self.portfolio_cap)

    # ---------------------------------------------------------------- store
    @staticmethod
    def create_tables(con) -> None:
        for t, cols in DDL.items():
            con.execute(f"CREATE TABLE IF NOT EXISTS {t} ({cols})")

    def record_run(self, con, now: dt.datetime) -> None:
        p = json.dumps(self.params, sort_keys=True)
        con.execute("INSERT INTO dummy_runs VALUES (?, ?, ?, ?, ?)",
                    [self.run_id, tm.naive(now), STRATEGY_ID, p, hashlib.sha256(p.encode()).hexdigest()])

    def restore(self, con, now: dt.datetime) -> None:
        for ev, cd, tk in con.execute("SELECT event_ticker, climate_date, tickers FROM dummy_event_state").fetchall():
            self.ev_tickers[ev], self.ev_date[ev] = tuple(json.loads(tk)), cd
        self.killed = {cd for (cd,) in con.execute("SELECT DISTINCT climate_date FROM dummy_kill").fetchall()}
        fills: dict[str, list] = {}
        for oid, ev, j, n, pc, side, status in con.execute(
                "SELECT order_id, event_ticker, bracket, contracts, price_cents, side, status FROM dummy_orders").fetchall():
            self.meta[oid] = (ev, int(j), int(n), int(pc))
            if status == "filled":
                fills.setdefault(ev, []).append((int(j), int(side), int(n), int(pc)))
        for ev, fl in fills.items():
            if ev in self.ev_tickers:
                self.positions[ev] = ca.held_from_fills(len(self.ev_tickers[ev]), fl)
        rows = con.execute("""SELECT order_id, ticker, event_ticker, climate_date, local_hour, side, post_yes_px, cost,
                                     mid0, posted_ts, expires_ts, status
                              FROM dummy_orders WHERE status IN ('resting', 'pulled')""").fetchall()
        for r in rows:
            if r[3] in self.killed:
                continue
            o = mk.Order(r[0], r[1], r[2], r[3], int(r[4]), int(r[5]), Decimal(str(r[6])), Decimal(str(r[7])), 0.0,
                         Decimal(str(r[8])), tm.aware(r[9]), tm.aware(r[10]), r[11])
            self.orders[o.order_id] = o
        self.tracker.restore(con, con.execute(
            """SELECT order_id, ticker, event_ticker, climate_date, local_hour, side, contracts, post_yes_px, fill_ts
               FROM dummy_orders WHERE status = 'filled'""").fetchall(), now)

    # ---------------------------------------------------------------- risk
    def _resting_of(self, ev: str) -> list[tuple]:
        return [(self.meta[o.order_id][1], o.side, self.meta[o.order_id][2], self.meta[o.order_id][3])
                for o in self.orders.values() if o.event_ticker == ev and o.status in ("resting", "pulled")]

    def _event_wc(self, ev: str) -> tuple[int, int]:
        return ca.event_risk(self.positions.get(ev) or amm.Position(len(self.ev_tickers[ev])), self._resting_of(ev))

    def _date_events(self, cd: dt.date) -> list[str]:
        return [e for e, d in self.ev_date.items() if d == cd and e in self.ev_tickers]

    def _risk(self, con, ev: str, cd: dt.date, trigger: str, now: dt.datetime) -> tuple[int, int, int]:
        held_wc, cons = self._event_wc(ev)
        port = sum(self._event_wc(e)[1] for e in self._date_events(cd))
        cap = self.acfg.max_event_loss_cents
        breach = held_wc > cap or cons > cap or port > self.portfolio_cap
        pos = self.positions.get(ev)
        con.execute("INSERT INTO dummy_event_risk VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [tm.naive(now), self.run_id, ev, cd, trigger, held_wc, cons, port, len(self._resting_of(ev)),
                     json.dumps(pos.net_yes() if pos else []), breach])
        if breach:
            self._kill(con, cd, f"{ev} {trigger}: held {held_wc}c, conservative {cons}c, date portfolio {port}c", now)
        return held_wc, cons, port

    def _kill(self, con, cd: dt.date, reason: str, now: dt.datetime) -> None:
        self.killed.add(cd)
        con.execute("INSERT INTO dummy_kill VALUES (?, ?, ?, ?)", [tm.naive(now), self.run_id, cd, reason[:2000]])
        for o in [o for o in self.orders.values() if o.climate_date == cd and o.status in ("resting", "pulled")]:
            o.status = "withdrawn"
            con.execute("UPDATE dummy_orders SET status = 'withdrawn' WHERE order_id = ?", [o.order_id])
            con.execute("INSERT INTO dummy_order_events VALUES (?, ?, 'withdraw', 'kill switch')", [tm.naive(now), o.order_id])
            del self.orders[o.order_id]
        self.err("dummy risk kill switch", reason)

    # ---------------------------------------------------------------- the anchor decision
    def decide(self, con, ev: str, ser: str, cd: dt.date, h: int, anchor: dt.datetime, ms: list[dict],
               view: ca.EventView, now: dt.datetime, skip: str | None = None) -> int:
        tickers = tuple(m["ticker"] for m in ms)
        known = self.ev_tickers.get(ev)
        block = skip
        if block is None and known is not None and known != tickers:
            block = "bracket set changed since the event's first decision"
        if block is None and cd in self.killed:
            block = "kill switch active for the climate date"
        chosen: list = []
        if block is None:
            if known is None:
                self.ev_tickers[ev], self.ev_date[ev] = tickers, cd
                con.execute("INSERT INTO dummy_event_state VALUES (?, ?, ?, ?, ?) ON CONFLICT DO NOTHING",
                            [ev, ser, cd, json.dumps(list(tickers)), tm.naive(now)])
            held = self.positions.get(ev) or amm.Position(len(tickers))
            others = sum(self._event_wc(e)[1] for e in self._date_events(cd) if e != ev)
            chosen = ca.select_orders_live(dummy_quotes(view, self.acfg), held, self._resting_of(ev), self.acfg,
                                           others, self.portfolio_cap)
        by_j: dict[int, list] = {}
        for q, size in chosen:
            by_j.setdefault(q.bracket, []).append((q, size))
        n = 0
        for j, m in enumerate(ms):
            t = m["ticker"]
            book = self.books(t)[0]
            qs = by_j.get(j, [])
            action = ("both" if len(qs) == 2 else {1: "yes_bid", -1: "no_bid"}[qs[0][0].side]) if qs else "none"
            reason = (block if block is not None else f"not quotable: {view.why[j]}" if not view.quotable[j] else
                      "; ".join(f"{'YES bid' if q.side == 1 else 'NO bid (YES offer)'} @ {q.price_cents}c edge "
                                f"{q.edge:.4f} queue {q.queue:+d}" for q, _ in qs) if qs else
                      "no quote inside the post-only band or the caps")
            did = uuid.uuid4().hex[:16]
            con.execute("INSERT INTO dummy_decisions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        [did, self.run_id, tm.naive(now), ser, ev, t, cd, h, tm.naive(anchor), j,
                         book.yes_bid if book else None, book.yes_bid_qty if book else None,
                         book.yes_ask if book else None, book.yes_ask_qty if book else None, view.mid[j],
                         bool(view.quotable[j]), action, reason[:2000], len(qs)])
            for q, size in qs:
                self._post(con, q, size, j, len(tickers), did, t, ev, cd, h, view.mid[j], now)
                n += 1
        if block is None:
            held_wc, cons, port = self._risk(con, ev, cd, "post", now)
            log.info("dummy decision %s %02d:00 local: %d orders (held wc %dc, conservative %dc, date %dc)",
                     ev, h, n, held_wc, cons, port)
        return n

    def _post(self, con, q, size: int, j: int, n_br: int, did: str, t: str, ev: str, cd: dt.date, h: int,
              mid: Decimal | None, now: dt.datetime) -> None:
        px = Decimal(int(q.price_cents)) / 100
        o = mk.Order(uuid.uuid4().hex[:16], t, ev, cd, h, q.side, px, ca.order_cost(q.side, q.price_cents), 0.0,
                     mid if mid is not None else px, now, now + dt.timedelta(minutes=self.rest))
        o.status = "pulled" if mk.in_cancel_window(now, self.cm) else "resting"
        self.orders[o.order_id] = o
        self.meta[o.order_id] = (ev, j, int(size), int(q.price_cents))
        con.execute("INSERT INTO dummy_orders VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, "
                    "?, ?, ?, ?, ?, ?)",
                    [o.order_id, did, self.run_id, STRATEGY_ID, t, ev, cd, h, o.side, o.post_yes_px, o.cost, o.mid0,
                     tm.naive(o.posted_ts), tm.naive(o.expires_ts), o.status, j, n_br, int(size), int(q.price_cents),
                     float(q.edge), int(q.queue)])
        book, bts = self.books(t)
        d = tm.log_depth(con, "dummy_depth_ahead", self.run_id, STRATEGY_ID, o, "post", book, bts, now)
        con.execute("INSERT INTO dummy_order_events VALUES (?, ?, 'post', ?)",
                    [tm.naive(now), o.order_id, f"{'yes_bid' if o.side == 1 else 'no_bid'} @ {o.post_yes_px} x{size}"
                     f" depth_ahead {d.depth_ahead if d else None}" + (" (pulled)" if o.status == "pulled" else "")])

    # ---------------------------------------------------------------- fills (the challenger's strict rules)
    def _fill(self, con, o: mk.Order, ts: dt.datetime, trigger: str, ref: str, now: dt.datetime) -> None:
        o.status, o.fill_ts, o.fill_trigger, o.fill_ref = "filled", ts, trigger, ref
        con.execute("""UPDATE dummy_orders SET status = 'filled', fill_ts = ?, fill_trigger = ?, fill_ref = ?,
                       fill_seen_ts = ? WHERE order_id = ?""", [tm.naive(ts), trigger, ref, tm.naive(now), o.order_id])
        con.execute("INSERT INTO dummy_order_events VALUES (?, ?, 'fill', ?)", [tm.naive(ts), o.order_id, f"{trigger} {ref}"])
        book, bts = self.books(o.ticker)
        tm.log_depth(con, "dummy_depth_ahead", self.run_id, STRATEGY_ID, o, "fill", book, bts, now)
        ev, j, size, pc = self.meta[o.order_id]
        self.tracker.add(tm.PendingFill(o.order_id, o.ticker, ev, o.climate_date, o.local_hour, o.side, size,
                                        o.post_yes_px, ts))
        del self.orders[o.order_id]
        if ev in self.ev_tickers:
            self.positions[ev] = (self.positions.get(ev) or amm.Position(len(self.ev_tickers[ev]))).add(j, o.side, size, pc)
            self._risk(con, ev, o.climate_date, "fill", now)
        log.info("dummy fill %s %s %s @ %s (%s %s)", o.order_id, o.ticker, "YES" if o.side == 1 else "NO",
                 o.post_yes_px, trigger, ref)

    def on_trades(self, con, t: str, rows: list, now: dt.datetime) -> None:
        if "trade_print" not in self.triggers:
            return
        for o in [o for o in self.orders.values() if o.ticker == t and o.status in ("resting", "pulled")]:
            for tid, _, ts, yp, _, cnt, _ in rows:
                if mk.order_live_at(o, ts, self.cm) and mk.trade_fills(o, yp):
                    self._fill(con, o, ts, "trade_print", f"trade {tid} yes_price {yp} count {cnt}", now)
                    break

    def on_book(self, con, t: str, book, ts: dt.datetime) -> None:
        if "book_cross" in self.triggers:
            for o in [o for o in self.orders.values() if o.ticker == t and o.status in ("resting", "pulled")]:
                if mk.order_live_at(o, ts, self.cm) and mk.book_fills(o, book.yes_bid, book.yes_ask):
                    self._fill(con, o, ts, "book_cross", f"bid {book.yes_bid} ask {book.yes_ask}", ts)

    def on_markouts(self, con, t: str, book, ts: dt.datetime) -> None:
        self.tracker.on_book(con, t, book, ts)

    # ---------------------------------------------------------------- lifecycle
    def lifecycle(self, con, now: dt.datetime) -> None:
        for o in list(self.orders.values()):
            if o.status in ("resting", "pulled") and now > o.expires_ts + self.grace:
                o.status = "expired"
                con.execute("UPDATE dummy_orders SET status = 'expired' WHERE order_id = ?", [o.order_id])
                con.execute("INSERT INTO dummy_order_events VALUES (?, ?, 'expire', 'rest window ended unfilled')",
                            [tm.naive(o.expires_ts), o.order_id])
                del self.orders[o.order_id]
            elif o.status == "resting" and mk.in_cancel_window(now, self.cm) and now <= o.expires_ts:
                o.status = "pulled"
                con.execute("UPDATE dummy_orders SET status = 'pulled' WHERE order_id = ?", [o.order_id])
                con.execute("INSERT INTO dummy_order_events VALUES (?, ?, 'pull', 'ASOS :51-:56 cancel window')",
                            [tm.naive(now), o.order_id])
            elif o.status == "pulled" and not mk.in_cancel_window(now, self.cm) and now <= o.expires_ts:
                o.status = "resting"
                con.execute("UPDATE dummy_orders SET status = 'resting' WHERE order_id = ?", [o.order_id])
                book, bts = self.books(o.ticker)
                d = tm.log_depth(con, "dummy_depth_ahead", self.run_id, STRATEGY_ID, o, "repost", book, bts, now)
                con.execute("INSERT INTO dummy_order_events VALUES (?, ?, 'repost', ?)",
                            [tm.naive(now), o.order_id, f"re-posted at {o.post_yes_px} depth_ahead "
                                                        f"{d.depth_ahead if d else None}"])

    def forget(self, now: dt.datetime, keep_days: int = 3) -> None:
        cut = now.date() - dt.timedelta(days=keep_days)
        for ev in [e for e, d in self.ev_date.items() if d < cut]:
            for k in ("ev_tickers", "ev_date", "positions"):
                getattr(self, k).pop(ev, None)
        for oid in [k for k, v in self.meta.items() if v[0] not in self.ev_tickers and k not in self.orders]:
            del self.meta[oid]

    # ---------------------------------------------------------------- daily P&L (settled days only, no requests)
    def reconcile(self, con, now: dt.datetime) -> list[dict]:
        days = con.execute("""SELECT d.climate_date FROM dummy_decisions d JOIN l2_markets m USING (ticker)
                                     LEFT JOIN dummy_orders o ON o.decision_id = d.decision_id
                              WHERE d.climate_date NOT IN (SELECT climate_date FROM dummy_daily)
                              GROUP BY 1 HAVING bool_and(m.result IS NOT NULL)
                                     AND bool_and(o.status IS NULL OR o.status IN ('filled', 'expired', 'withdrawn'))
                           """).fetchall()
        out = []
        for (cd,) in days:
            try:
                out.append(self._reconcile_day(con, cd, now))
            except Exception as e:  # noqa: BLE001
                self.err(f"dummy reconcile {cd}", e)
        return out

    def _reconcile_day(self, con, cd: dt.date, now: dt.datetime) -> dict:
        rows = con.execute("""SELECT o.event_ticker, o.side, o.cost, o.status, m.result, o.contracts, o.bracket,
                                     o.price_cents, o.n_brackets
                              FROM dummy_orders o JOIN l2_markets m USING (ticker) WHERE o.climate_date = ?""",
                           [cd]).fetchall()
        fills = [r for r in rows if r[3] == "filled"]
        contracts = sum(int(r[5]) for r in fills)
        by_ev: dict = {}
        for ev, side, cost, _, res, n, j, pc, nb in fills:
            net = float(mk.settle_net(int(side), Decimal(str(cost)), res)) * int(n)
            e = by_ev.setdefault(ev, [int(nb), [], 0.0])
            e[1].append((int(j), int(side), int(n), int(pc)))
            e[2] += net
        net = sum(e[2] for e in by_ev.values())
        wc = [int(amm.worst_case_loss_cents(ca.held_from_fills(nb, fl))) for nb, fl, _ in by_ev.values()]
        mo = dict(con.execute("""SELECT k.horizon_s, avg(k.markout_mid_cents) FROM dummy_markouts_tod k
                                 WHERE k.climate_date = ? GROUP BY 1""", [cd]).fetchall())
        breaches = con.execute("SELECT count(*) FILTER (WHERE breach) FROM dummy_event_risk WHERE climate_date = ?",
                               [cd]).fetchone()[0]
        rec = {"climate_date": cd.isoformat(), "orders": len(rows), "fills": len(fills), "contracts": contracts,
               "fill_rate": (len(fills) / len(rows)) if rows else None, "net_pnl": net,
               "net_per_fill": (net / contracts) if contracts else None,
               "markouts_c": {int(k): (float(v) if v is not None else None) for k, v in mo.items()},
               "worst_event_loss": (max(wc) / 100.0) if wc else 0.0,
               "event_pnl": {e: v[2] for e, v in by_ev.items()}, "cap_breaches": int(breaches or 0),
               "kill_switch": cd in self.killed}
        con.execute("INSERT OR REPLACE INTO dummy_daily VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    [cd, tm.naive(now), rec["orders"], rec["fills"], contracts, rec["fill_rate"], net,
                     rec["net_per_fill"], mo.get(60), mo.get(300), mo.get(1800), rec["worst_event_loss"],
                     rec["cap_breaches"], rec["kill_switch"], json.dumps(rec, default=str)])
        log.info("dummy daily reconciliation %s", json.dumps(rec, default=str))
        return rec

    def stats(self) -> dict:
        return {"dummy_orders_resting": sum(1 for o in self.orders.values() if o.status == "resting"),
                "dummy_orders_pulled": sum(1 for o in self.orders.values() if o.status == "pulled"),
                "dummy_markouts_pending": len(self.tracker.pending)}
