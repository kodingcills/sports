"""Live shadow / paper-trading daemon (Milestone 3, SPEC 12.7). Hard read-only: it never places an order.

Each cycle (``ShadowDaemon.cycle``):

1. Discover the open markets of today's event (station-local climate date) for each series.
2. Record the L2 order book of every market (``shadow_orderbook``: every displayed level).
3. Record new IEM METAR / SPECI / HFMETAR rows with their *first-seen* time (``shadow_obs``), i.e. a
   live measurement of feed latency, and new LAMP / NBS runs (``shadow_nwp_arrivals``).
4. Predict every bracket (``shadow_predictions``) with the pluggable predictor; the default
   ``GuidancePredictor`` is a free-data model: Normal(NBS daytime max, NBS std dev floored at 1.5 F),
   HARD-conditioned on today's running max from the recorded 0.1 C T-groups (SPEC 5).
5. Simulate fills (``shadow_fills``): (a) conservative taker fills that walk the displayed depth with
   the exact whole-cent fee per level, at most ``depth_cap`` contracts per market and side per day and
   never beyond ``p - theta``; (b) a passive maker with the mandatory ``:51-:56`` ASOS / NWP-drop
   cancel switch (``book.MakerSimulator``; ``shadow_maker`` logs every place / cancel / fill).

Everything goes to a dedicated DuckDB file (default ``data/shadow.duckdb``, git-ignored).
"""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
import logging
import time
from dataclasses import dataclass, field
from decimal import Decimal
from zoneinfo import ZoneInfo

import duckdb

from sports.contracts.bracket_math import HARD, Bracket, bracket_probabilities, normal
from sports.contracts.metar import parse_metar_temps
from sports.contracts.schemas import PUBLISH_LAG_SECONDS, STATIONS

from .book import Book, MakerSimulator, in_adverse_window, walk_taker
from .client import PAPER_ONLY, IemLive, KalshiPublic, ReadOnlySession, select_feed

log = logging.getLogger("sports.shadow")
UTC = dt.timezone.utc
DEFAULT_SERIES = ("KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHDEN")
_ST = {s.series_ticker: s for s in STATIONS.values()}

DDL = {
    "shadow_cycles": "ts TIMESTAMP, feed VARCHAR, feed_reason VARCHAR, markets INTEGER, seconds DOUBLE, paper_only BOOLEAN",
    "shadow_orderbook": "ts TIMESTAMP, ticker VARCHAR, book_side VARCHAR, level INTEGER, price DECIMAL(6,4), qty BIGINT",
    # backfill = first seen in the first cycle of a run (backlog, not a latency sample)
    "shadow_obs": "station_id VARCHAR, obs_ts TIMESTAMP, report_kind VARCHAR, raw_text VARCHAR, tgroup_tenth_c INTEGER, "
                  "first_seen_ts TIMESTAMP, backfill BOOLEAN, PRIMARY KEY (station_id, obs_ts, report_kind)",
    "shadow_nwp_arrivals": "source VARCHAR, station_id VARCHAR, init_ts TIMESTAMP, first_seen_ts TIMESTAMP, "
                           "payload VARCHAR, PRIMARY KEY (source, station_id, init_ts)",
    "shadow_predictions": "ts TIMESTAMP, ticker VARCHAR, event_ticker VARCHAR, model VARCHAR, p_yes DOUBLE, "
                          "p_market DOUBLE, running_max_f DOUBLE, mu_f DOUBLE, sigma_f DOUBLE",
    "shadow_fills": "ts TIMESTAMP, ticker VARCHAR, mode VARCHAR, side VARCHAR, requested INTEGER, filled INTEGER, "
                    "vwap DECIMAL(8,6), cost DECIMAL(12,4), fees DECIMAL(12,4), levels VARCHAR, p_yes DOUBLE, reason VARCHAR",
    "shadow_maker": "ts TIMESTAMP, ticker VARCHAR, action VARCHAR, side VARCHAR, price DECIMAL(6,4), qty INTEGER, reason VARCHAR",
}


def create_shadow_tables(con: duckdb.DuckDBPyConnection) -> None:
    for t, cols in DDL.items():
        con.execute(f"CREATE TABLE IF NOT EXISTS {t} ({cols})")


def bracket_of(m: dict) -> Bracket:
    st, fl, cp = m.get("strike_type"), m.get("floor_strike"), m.get("cap_strike")
    if st == "between":
        return Bracket(int(fl), int(cp))
    if st == "greater":
        return Bracket(int(fl) + 1, None)
    if st == "less":
        return Bracket(None, int(cp) - 1)
    raise ValueError(f"unsupported strike_type {st!r}")


def today_event_prefix(series: str, now: dt.datetime) -> str:
    tz = ZoneInfo(_ST[series].iana_tz)
    d = now.astimezone(tz).date()
    return f"{series}-{d:%y}{d.strftime('%b').upper()}{d:%d}"


def lst_day_bounds(series: str, now: dt.datetime) -> tuple[dt.datetime, dt.datetime]:
    st = _ST[series]
    off = dt.timedelta(hours=st.lst_utc_offset_h)
    lst_now = now + off
    d0 = dt.datetime.combine(lst_now.date(), dt.time(0), tzinfo=UTC) - off
    return d0, d0 + dt.timedelta(days=1)


@dataclass
class GuidancePredictor:
    """Normal(NBS txn, max(xnd, 1.5)) HARD-conditioned on the running max (free data only)."""

    name: str = "nbs_censored_normal"
    sigma_floor: float = 1.5

    def predict(self, brackets: list[Bracket], nbs: tuple[float, float] | None, running_max_f: float | None):
        if nbs is None:
            return None, None, None
        mu, sd = nbs
        sigma = max(sd, self.sigma_floor)
        order = sorted(range(len(brackets)), key=lambda i: (brackets[i].lo is not None, brackets[i].lo or 0))
        grid = [brackets[i] for i in order]
        p = bracket_probabilities(normal(mu, sigma), grid, running_max_f, HARD)
        p = p / p.sum()
        out = [0.0] * len(brackets)
        for k, i in enumerate(order):
            out[i] = float(p[k])
        return out, mu, sigma


def parse_nbs_today(text: str, d1: dt.datetime) -> tuple[float, float] | None:
    """Latest NBS run's daytime max (txn) and std dev (xnd) in the 00Z column ending the LST day."""
    best = None
    for r in csv.DictReader(io.StringIO(text)):
        try:
            ft = dt.datetime.strptime(r["ftime"].strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC)
        except (KeyError, ValueError):
            continue
        if ft.hour != 0 or abs((ft - d1).total_seconds()) > 12 * 3600:
            continue
        try:
            tx, sd = float(r["txn"]), float(r["xnd"])
        except (KeyError, ValueError, TypeError):
            continue
        best = (r["runtime"], tx, sd) if best is None or r["runtime"] > best[0] else best
    return None if best is None else (best[1], best[2])


@dataclass
class ShadowDaemon:
    db: str
    series: tuple[str, ...] = DEFAULT_SERIES
    theta: float = 0.05
    depth_cap: int = 10
    session: ReadOnlySession | None = None
    clock: object = None
    predictor: GuidancePredictor = field(default_factory=GuidancePredictor)
    maker: MakerSimulator = field(default_factory=MakerSimulator)

    def __post_init__(self):
        assert PAPER_ONLY, "the shadow daemon is paper-only"
        self.session = self.session or ReadOnlySession()
        self.kalshi = KalshiPublic(self.session)
        self.iem = IemLive(self.session)
        self.feed = select_feed()
        self.taken: dict[tuple[str, str, str], int] = {}
        self.n_cycles = 0
        self.errors: list[str] = []
        self.con = duckdb.connect(self.db)
        create_shadow_tables(self.con)

    def now(self) -> dt.datetime:
        return self.clock() if self.clock else dt.datetime.now(UTC)

    # ------------------------------------------------------------------
    def _record_obs(self, station: str, now: dt.datetime) -> None:
        for kind, rt in (("METAR", 3), ("SPECI", 4), ("HFMETAR", 1)):
            if kind == "HFMETAR" and station == "KNYC":
                continue
            text = self.iem.recent_obs(station, report_types=(rt,))
            for r in csv.DictReader(io.StringIO(text)):
                raw = r.get("metar") or ""
                try:
                    ts = dt.datetime.strptime(r["valid"], "%Y-%m-%d %H:%M").replace(tzinfo=UTC)
                except (KeyError, ValueError):
                    continue
                tg = parse_metar_temps(raw).tgroup_tenth_c if raw else None
                self.con.execute("INSERT OR IGNORE INTO shadow_obs VALUES (?, ?, ?, ?, ?, ?, ?)",
                                 [station, ts.replace(tzinfo=None), kind, raw, tg, now.replace(tzinfo=None),
                                  self.n_cycles == 0])

    def _running_max(self, station: str, d0: dt.datetime, d1: dt.datetime) -> float | None:
        v = self.con.execute("""SELECT max(CASE WHEN report_kind = 'HFMETAR' THEN tgroup_tenth_c - 5 ELSE tgroup_tenth_c END)
                                FROM shadow_obs WHERE station_id = ? AND obs_ts >= ? AND obs_ts < ?""",
                             [station, d0.replace(tzinfo=None), d1.replace(tzinfo=None)]).fetchone()[0]
        return None if v is None else (9 * int(v) + 1600) / 50.0

    def _nbs(self, station: str, d1: dt.datetime, now: dt.datetime) -> tuple[float, float] | None:
        text = self.iem.latest_guidance(station, "NBS")
        runs = sorted({r["runtime"] for r in csv.DictReader(io.StringIO(text)) if r.get("runtime")})
        for rt in runs:
            init = dt.datetime.strptime(rt.strip(), "%Y-%m-%d %H:%M:%S").replace(tzinfo=UTC) if " " in rt else \
                dt.datetime.strptime(rt.strip(), "%Y-%m-%d").replace(tzinfo=UTC)
            self.con.execute("INSERT OR IGNORE INTO shadow_nwp_arrivals VALUES (?, ?, ?, ?, ?)",
                             ["NBS", station, init.replace(tzinfo=None), now.replace(tzinfo=None), None])
        return parse_nbs_today(text, d1)

    def nwp_drops(self, now: dt.datetime) -> list[dt.datetime]:
        """Scheduled HRRR / NBM / LAMP drop times (init + publish lag) around now, for the maker guard."""
        out = []
        base = now.replace(minute=0, second=0, microsecond=0)
        for h in range(-6, 2):
            init = base + dt.timedelta(hours=h)
            for src in ("HRRR", "NBM_CORE", "LAMP"):
                out.append(init + dt.timedelta(seconds=PUBLISH_LAG_SECONDS[src]))
        return out

    # ------------------------------------------------------------------
    def cycle(self) -> dict:
        t0 = time.time()
        now = self.now()
        nts = now.replace(tzinfo=None)
        drops = self.nwp_drops(now)
        n_markets = 0
        for ser in self.series:
            st = _ST[ser]
            prefix = today_event_prefix(ser, now)
            markets = [m for m in self.kalshi.open_markets(ser) if m.get("event_ticker") == prefix]
            if not markets:
                continue
            d0, d1 = lst_day_bounds(ser, now)
            try:  # a failed IEM read degrades this cycle (no new obs / no prediction); books are still recorded
                self._record_obs(st.station_id, now)
            except Exception as e:
                self.errors.append(f"{nts} obs {st.station_id}: {e}")
            rmax = self._running_max(st.station_id, d0, d1)
            try:
                nbs = self._nbs(st.station_id, d1, now)
            except Exception as e:
                self.errors.append(f"{nts} nbs {st.station_id}: {e}")
                nbs = None
            brackets = [bracket_of(m) for m in markets]
            books = []
            for m in markets:
                b = Book.from_api(m["ticker"], now, self.kalshi.orderbook(m["ticker"]))
                books.append(b)
                rows = [(nts, b.ticker, "yes_bid", i, lv.price, lv.qty) for i, lv in enumerate(b.yes_bids)]
                rows += [(nts, b.ticker, "no_bid", i, lv.price, lv.qty) for i, lv in enumerate(b.no_bids)]
                if rows:
                    self.con.executemany("INSERT INTO shadow_orderbook VALUES (?, ?, ?, ?, ?, ?)", rows)
            p, mu, sigma = self.predictor.predict(brackets, nbs, rmax)
            mids = []
            for b in books:
                bb, ba = b.best_yes_bid(), b.best_yes_ask()
                mids.append(float((bb + ba) / 2) if bb is not None and ba is not None else None)
            tot = sum(x for x in mids if x is not None)
            for i, (m, b) in enumerate(zip(markets, books)):
                pm = mids[i] / tot if mids[i] is not None and tot > 0 else None
                pi = None if p is None else p[i]
                self.con.execute("INSERT INTO shadow_predictions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                                 [nts, m["ticker"], prefix, self.predictor.name, pi, pm, rmax, mu, sigma])
                if pi is None:
                    continue
                self._taker(b, pi, nts, prefix)
                for ev in self.maker.step(b, pi, drops):
                    self.con.execute("INSERT INTO shadow_maker VALUES (?, ?, ?, ?, ?, ?, ?)",
                                     [nts, ev["ticker"], ev["action"], ev["side"], ev["price"], ev["qty"], ev["reason"]])
            n_markets += len(markets)
        secs = round(time.time() - t0, 2)
        self.n_cycles += 1
        self.con.execute("INSERT INTO shadow_cycles VALUES (?, ?, ?, ?, ?, ?)",
                         [nts, self.feed.kind, self.feed.reason, n_markets, secs, PAPER_ONLY])
        return {"ts": now.isoformat(), "markets": n_markets, "seconds": secs, "feed": self.feed.kind,
                "adverse_window": in_adverse_window(now, drops), "errors": self.errors[-5:]}

    def _taker(self, b: Book, p: float, nts: dt.datetime, event: str) -> None:
        for side, edge, limit in (("yes", p - float(b.best_yes_ask() or 1), Decimal(str(round(p - self.theta, 4)))),
                                  ("no", float(b.best_yes_bid() or 0) - p, Decimal(str(round(1 - p - self.theta, 4))))):
            if edge < self.theta or limit <= 0:
                continue
            key = (b.ticker, side, event)
            room = self.depth_cap - self.taken.get(key, 0)
            if room <= 0:
                continue
            f = walk_taker(b, side, room, limit=limit)
            if f.filled == 0:
                continue
            self.taken[key] = self.taken.get(key, 0) + f.filled
            self.con.execute("INSERT INTO shadow_fills VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                             [nts, b.ticker, "taker_l2_walk", side, room, f.filled, f.vwap, f.cost, f.fees,
                              json.dumps([[str(px), q] for px, q in f.levels]), p,
                              f"edge {edge:.3f} >= theta {self.theta}; limit {limit}; depth-capped {self.depth_cap}"])

    def close(self) -> None:
        self.con.close()


def run(db: str, *, once: bool, interval: float, max_cycles: int | None, series: tuple[str, ...]) -> int:
    d = ShadowDaemon(db, series=series)
    log.info("feed: %s (%s); paper only: %s", d.feed.kind, d.feed.reason, PAPER_ONLY)
    n = 0
    try:
        while True:
            try:
                log.info("cycle %s", d.cycle())
            except Exception as e:  # keep the recorder alive across transient network errors
                log.warning("cycle failed: %s", e)
            n += 1
            if once or (max_cycles is not None and n >= max_cycles):
                return 0
            time.sleep(interval)
    finally:
        d.close()

