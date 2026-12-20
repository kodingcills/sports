"""Side-by-side live L2 paper shadow scorecard: frozen baseline vs M3 + Component A vs the dummy midpoint control.

    SPORTS_DATA_DIR=<main checkout>/data python -m sports.shadow.scorecard [--since 2026-12-19] [--json]

Neither live store is ever opened. Each one (``shadow_l2/shadow_l2.duckdb``, the frozen baseline's, and
``shadow_l2_m3_compA/shadow_l2.duckdb``, the challenger's and the control's) is copied with its WAL into a
temporary directory once both files have been still for a moment and stayed still during the copy (``snapshot``),
and only the copy is opened, so no reader lock ever delays either daemon. The baseline's ``heartbeat.json`` is only
read.

Per strategy: orders, fills, fill rate, realised P&L on settled fills, ``depth_ahead`` median / p90 at posting and
at fill, the spread and top-of-book size at posting, the 1 / 5 / 30 minute post-fill markouts (cents per contract,
mid and microprice) by entry-anchor bucket (06:00 / 10:00 / 14:00 local), daily settled P&L and daemon health.

Sources: the challenger and the control log ``depth_ahead`` and markouts live (``l2_depth_ahead`` /
``l2_markouts_tod`` and ``dummy_depth_ahead`` / ``dummy_markouts_tod``). The frozen baseline logs neither, so its
``depth_ahead`` at posting is its recorded ``queue_ahead_qty`` (exact: it always joins the touch, so nothing rests
at a better price) and its markouts are read from its own recorded top of book (``l2_tops``, every poll) at the
first two-sided snapshot at or after fill + horizon, within 5 minutes. Its depth at fill is not recorded.
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import json
import shutil
import sys
import tempfile
import time
from decimal import Decimal
from pathlib import Path
from zoneinfo import ZoneInfo

import duckdb
import numpy as np
import pandas as pd

from . import maker_l2 as mk
from .compa_config import BASELINE_DIR, CHALLENGER_DIR, data_root
from .compa_telemetry import HORIZONS_S, MAX_WAIT, tod_bucket

STORE = "shadow_l2.duckdb"
FORWARD_START = dt.date(2026, 12, 19)
BUCKETS = ("06:00", "10:00", "14:00", "other")
NAMES = {"baseline": "Frozen baseline M3", "challenger": "M3 + Component A", "dummy": "Dummy midpoint ctrl"}
UTC = dt.timezone.utc


# ---------------------------------------------------------------- lock-free snapshots
class SnapshotBusy(RuntimeError):
    pass


def _stat(paths) -> tuple:
    out = []
    for p in paths:
        try:
            s = p.stat()
            out.append((s.st_size, s.st_mtime_ns))
        except FileNotFoundError:
            out.append(None)
    return tuple(out)


def snapshot(src: Path, dst_dir: Path, quiet_s: float = 0.4, attempts: int = 200, sleep=time.sleep) -> Path:
    """Copy ``src`` and ``src.wal`` into ``dst_dir`` without opening them: accept the copy only if neither file
    changed during ``quiet_s`` before it nor while it was taken (a committed, untorn state)."""
    src = Path(src)
    wal = Path(str(src) + ".wal")
    dst = Path(dst_dir) / src.name
    dwal = Path(str(dst) + ".wal")
    for _ in range(attempts):
        s0 = _stat((src, wal))
        if s0[0] is None:
            raise FileNotFoundError(src)
        sleep(quiet_s)
        if _stat((src, wal)) != s0:
            continue
        try:
            shutil.copyfile(src, dst)
            if s0[1] is not None:
                shutil.copyfile(wal, dwal)
            elif dwal.exists():
                dwal.unlink()
        except FileNotFoundError:
            continue
        if _stat((src, wal)) == s0:
            return dst
    raise SnapshotBusy(f"{src} never stayed still long enough to copy")


def _tables(con) -> set[str]:
    return {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}


# ---------------------------------------------------------------- per-strategy frames
def _orders(con, kind: str, since: dt.date) -> pd.DataFrame:
    tbl = "dummy_orders" if kind == "dummy" else "l2_orders"
    n = "1" if kind == "baseline" else "coalesce(o.contracts, 1)"
    if tbl not in _tables(con):
        return pd.DataFrame(columns=["order_id", "ticker", "climate_date", "local_hour", "side", "post_yes_px", "cost",
                                     "contracts", "status", "fill_ts", "result"])
    return con.execute(f"""SELECT o.order_id, o.ticker, o.climate_date, o.local_hour, o.side, o.post_yes_px, o.cost,
                                  {n} AS contracts, o.status, o.fill_ts, m.result
                           FROM {tbl} o LEFT JOIN l2_markets m USING (ticker)
                           WHERE o.climate_date >= ?""", [since]).df()


def _depth(con, kind: str, since: dt.date) -> pd.DataFrame:
    cols = ["event", "depth_ahead", "top_of_book_depth", "spread_cents"]
    if kind == "baseline":
        return con.execute("""SELECT 'post' AS event, o.queue_ahead_qty AS depth_ahead,
                                     CASE WHEN o.side = 1 THEN d.yes_bid_qty ELSE d.yes_ask_qty END AS top_of_book_depth,
                                     (d.yes_ask - d.yes_bid) * 100 AS spread_cents
                              FROM l2_orders o LEFT JOIN l2_decisions d USING (decision_id)
                              WHERE o.climate_date >= ?""", [since]).df()
    tbl = "dummy_depth_ahead" if kind == "dummy" else "l2_depth_ahead"
    if tbl not in _tables(con):
        return pd.DataFrame(columns=cols)
    # the first row per order and event (a re-post after the pull window is a separate event)
    return con.execute(f"""SELECT event, depth_ahead, top_of_book_depth, spread_cents FROM (
                               SELECT *, row_number() OVER (PARTITION BY order_id, event ORDER BY ts) AS k
                               FROM {tbl} WHERE climate_date >= ?) WHERE k = 1""", [since]).df()


def _markouts(con, kind: str, since: dt.date) -> pd.DataFrame:
    cols = ["tod_bucket", "horizon_s", "markout_mid_cents", "markout_micro_cents", "contracts", "source"]
    if kind != "baseline":
        tbl = "dummy_markouts_tod" if kind == "dummy" else "l2_markouts_tod"
        if tbl not in _tables(con):
            return pd.DataFrame(columns=cols)
        return con.execute(f"""SELECT tod_bucket, horizon_s, markout_mid_cents, markout_micro_cents, contracts, source
                               FROM {tbl} WHERE climate_date >= ?""", [since]).df()
    hz = ", ".join(str(int(h)) for h in HORIZONS_S)
    df = con.execute(f"""
        WITH f AS (SELECT o.order_id, o.ticker, o.local_hour, o.side, o.post_yes_px, h.horizon_s,
                          o.fill_ts + to_seconds(h.horizon_s) AS due
                   FROM l2_orders o CROSS JOIN (SELECT unnest([{hz}]) AS horizon_s) h
                   WHERE o.status = 'filled' AND o.fill_ts IS NOT NULL AND o.climate_date >= ?),
             t AS (SELECT ticker, ts, yes_bid, yes_bid_qty, yes_ask, yes_ask_qty FROM l2_tops
                   WHERE yes_bid IS NOT NULL AND yes_ask IS NOT NULL)
        SELECT f.local_hour, f.side, f.post_yes_px, f.horizon_s, f.due, t.ts, t.yes_bid, t.yes_bid_qty, t.yes_ask,
               t.yes_ask_qty
        FROM f ASOF LEFT JOIN t ON f.ticker = t.ticker AND t.ts >= f.due""", [since]).df()
    if df.empty:
        return pd.DataFrame(columns=cols)
    df = df[df["ts"].notna() & (df["ts"] <= df["due"] + MAX_WAIT)].copy()
    b, a = df["yes_bid"].astype(float), df["yes_ask"].astype(float)
    bq, aq = df["yes_bid_qty"].astype(float), df["yes_ask_qty"].astype(float)
    px, side = df["post_yes_px"].astype(float), df["side"].astype(float)
    micro = ((b * aq + a * bq) / (bq + aq)).where((bq > 0) & (aq > 0))
    return pd.DataFrame({"tod_bucket": [tod_bucket(int(h)) for h in df["local_hour"]], "horizon_s": df["horizon_s"],
                         "markout_mid_cents": side * ((b + a) / 2 - px) * 100,
                         "markout_micro_cents": side * (micro - px) * 100, "contracts": 1, "source": "l2_tops"})


def _health(con, hb_file: Path, now: dt.datetime) -> dict:
    out: dict = {}
    if hb_file.exists():
        with contextlib.suppress(Exception):
            hb = json.loads(hb_file.read_text())
            ts = dt.datetime.fromisoformat(hb["ts"])
            out.update({"pid": hb.get("pid"), "cycle": hb.get("cycle"), "status": hb.get("status"),
                        "heartbeat_age_s": round((now - ts).total_seconds()), "errors_total": hb.get("errors_total")})
    if con is not None and "l2_heartbeat" in _tables(con):
        r = con.execute("""SELECT count(*), coalesce(sum(errors), 0), coalesce(sum(rate_limited), 0)
                           FROM l2_heartbeat WHERE ts >= ?""", [(now - dt.timedelta(hours=24)).replace(tzinfo=None)]
                        ).fetchone()
        out.update({"cycles_24h": int(r[0]), "errors_24h": int(r[1]), "rate_limited_24h": int(r[2])})
    return out


# ---------------------------------------------------------------- summaries
def _q(x: pd.Series, q: float) -> float | None:
    x = pd.to_numeric(x, errors="coerce").dropna()
    return float(np.quantile(x.astype(float), q)) if len(x) else None


def summarise(o: pd.DataFrame, depth: pd.DataFrame, mo: pd.DataFrame) -> dict:
    filled = o[o["status"] == "filled"]
    done = o[o["status"].isin(["filled", "expired", "withdrawn"])]
    settled = filled[filled["result"].isin(["yes", "no"])]
    net = [float(mk.settle_net(int(s), Decimal(str(c)), r)) * int(n)
           for s, c, r, n in zip(settled["side"], settled["cost"], settled["result"], settled["contracts"])]
    settled = settled.assign(net=net)
    contracts = int(filled["contracts"].sum()) if len(filled) else 0
    s_contracts = int(settled["contracts"].sum()) if len(settled) else 0
    post = depth[depth["event"] == "post"] if len(depth) else depth
    fill = depth[depth["event"] == "fill"] if len(depth) else depth
    out = {"orders": int(len(o)), "open_orders": int(o["status"].isin(["resting", "pulled"]).sum()),
           "fills": int(len(filled)), "contracts": contracts,
           "fill_rate": (len(filled) / len(done)) if len(done) else None,
           "settled_contracts": s_contracts, "unsettled_contracts": contracts - s_contracts,
           "pnl_dollars": float(sum(net)), "pnl_per_contract_cents": (100 * sum(net) / s_contracts) if s_contracts else None,
           "depth_ahead_post_median": _q(post["depth_ahead"], 0.5) if len(post) else None,
           "depth_ahead_post_p90": _q(post["depth_ahead"], 0.9) if len(post) else None,
           "depth_ahead_fill_median": _q(fill["depth_ahead"], 0.5) if len(fill) else None,
           "depth_ahead_fill_p90": _q(fill["depth_ahead"], 0.9) if len(fill) else None,
           "top_of_book_post_median": _q(post["top_of_book_depth"], 0.5) if len(post) else None,
           "spread_post_median_cents": _q(post["spread_cents"], 0.5) if len(post) else None,
           "depth_rows_post": int(len(post)), "depth_rows_fill": int(len(fill))}
    cells: dict = {}
    mo = mo[pd.to_numeric(mo["markout_mid_cents"], errors="coerce").notna()] if len(mo) else mo
    for b in BUCKETS + ("all",):
        g = mo if b == "all" else (mo[mo["tod_bucket"] == b] if len(mo) else mo)
        for h in HORIZONS_S:
            x = g[g["horizon_s"] == h] if len(g) else g
            if not len(x):
                continue
            w = x["contracts"].astype(float)
            mid = float(np.average(x["markout_mid_cents"].astype(float), weights=w))
            mic = pd.to_numeric(x["markout_micro_cents"], errors="coerce")
            ok = mic.notna()
            cells[f"{b}|{h}"] = {"n": int(w.sum()), "mid_c": mid,
                                 "micro_c": float(np.average(mic[ok].astype(float), weights=w[ok])) if ok.any() else None}
    out["markouts"] = cells
    daily = settled.groupby("climate_date").agg(fills=("contracts", "sum"), pnl=("net", "sum")) if len(settled) else None
    out["daily"] = ({str(k): {"contracts": int(r["fills"]), "pnl_dollars": float(r["pnl"])} for k, r in daily.iterrows()}
                    if daily is not None else {})
    return out


def collect(root: Path, since: dt.date, now: dt.datetime | None = None, quiet_s: float = 0.4) -> dict:
    now = now or dt.datetime.now(UTC)
    res: dict = {"generated": now.isoformat(), "since": since.isoformat(), "data_root": str(root), "strategies": {}}
    with tempfile.TemporaryDirectory(prefix="shadow-scorecard-") as tmp:
        cons = {}
        for kind, d in (("baseline", BASELINE_DIR), ("challenger", CHALLENGER_DIR)):
            src = root / d / STORE
            sub = Path(tmp) / kind
            sub.mkdir()
            try:
                cons[kind] = duckdb.connect(str(snapshot(src, sub, quiet_s=quiet_s)))
            except FileNotFoundError:
                cons[kind] = None
                res.setdefault("warnings", []).append(f"no store at {src}")
        try:
            for kind in ("baseline", "challenger", "dummy"):
                con = cons["baseline" if kind == "baseline" else "challenger"]
                if con is None:
                    continue
                s = summarise(_orders(con, kind, since), _depth(con, kind, since), _markouts(con, kind, since))
                if kind != "dummy":
                    d = BASELINE_DIR if kind == "baseline" else CHALLENGER_DIR
                    s["health"] = _health(con, root / d / "heartbeat.json", now)
                res["strategies"][kind] = s
        finally:
            for c in cons.values():
                if c is not None:
                    c.close()
    return res


# ---------------------------------------------------------------- text report
def _f(x, fmt="{:.2f}", none="-"):
    return none if x is None or (isinstance(x, float) and not np.isfinite(x)) else fmt.format(x)


def render(res: dict) -> str:
    st = res["strategies"]
    kinds = [k for k in ("baseline", "challenger", "dummy") if k in st]
    w0, w = 30, 22
    lines = []
    head = lambda title: lines.append(f"{title:<{w0}}" + "".join(f"{NAMES[k]:>{w}}" for k in kinds))  # noqa: E731
    row = lambda label, cells: lines.append(f"{label:<{w0}}" + "".join(f"{c:>{w}}" for c in cells))  # noqa: E731
    gen = dt.datetime.fromisoformat(res["generated"])
    et = gen.astimezone(ZoneInfo("America/New_York"))
    lines.append(f"Live L2 paper shadow scorecard  {gen:%Y-%m-%d %H:%M} UTC ({et:%H:%M %Z})  climate dates >= {res['since']}")
    lines.append("")
    head("")
    s = {k: st[k] for k in kinds}
    row("orders (open)", [f"{s[k]['orders']} ({s[k]['open_orders']})" for k in kinds])
    row("fills (contracts)", [f"{s[k]['fills']} ({s[k]['contracts']})" for k in kinds])
    row("fill rate (resolved orders)", [_f(s[k]["fill_rate"], "{:.1%}") for k in kinds])
    row("settled contracts", [str(s[k]["settled_contracts"]) for k in kinds])
    row("unsettled contracts", [str(s[k]["unsettled_contracts"]) for k in kinds])
    row("realised P&L ($)", [_f(s[k]["pnl_dollars"], "{:+.2f}") for k in kinds])
    row("P&L per contract (c)", [_f(s[k]["pnl_per_contract_cents"], "{:+.2f}") for k in kinds])
    row("depth_ahead @post med / p90", [f"{_f(s[k]['depth_ahead_post_median'], '{:.0f}')} / "
                                        f"{_f(s[k]['depth_ahead_post_p90'], '{:.0f}')}" for k in kinds])
    row("depth_ahead @fill med / p90", [f"{_f(s[k]['depth_ahead_fill_median'], '{:.0f}')} / "
                                        f"{_f(s[k]['depth_ahead_fill_p90'], '{:.0f}')}"
                                        if k != "baseline" else "n/a" for k in kinds])
    row("top of book @post median", [_f(s[k]["top_of_book_post_median"], "{:.0f}") for k in kinds])
    row("spread @post median (c)", [_f(s[k]["spread_post_median_cents"], "{:.1f}") for k in kinds])
    lines.append("")
    lines.append("Post-fill markouts, cents per contract: mid / microprice (n); bucket = entry anchor, local time")
    head("")
    for b in BUCKETS + ("all",):
        if b == "other" and not any(f"other|{h}" in s[k]["markouts"] for k in kinds for h in HORIZONS_S):
            continue
        for h in HORIZONS_S:
            cells = []
            for k in kinds:
                c = s[k]["markouts"].get(f"{b}|{h}")
                cells.append("-" if c is None else f"{c['mid_c']:+.2f} / {_f(c['micro_c'], '{:+.2f}')} ({c['n']})")
            row(f"  {b:<6} +{h // 60}m", cells)
    days = sorted({d for k in kinds for d in s[k]["daily"]})
    lines.append("")
    lines.append("Daily realised P&L on settled contracts, $ (contracts)")
    head("")
    for d in days or ["(no settled fills yet)"]:
        row(f"  {d}", [(f"{s[k]['daily'][d]['pnl_dollars']:+.2f} ({s[k]['daily'][d]['contracts']})"
                        if d in s[k]["daily"] else "-") for k in kinds])
    lines.append("")
    lines.append("Daemon health")
    head("")
    for key, label in (("pid", "pid"), ("status", "last status"), ("heartbeat_age_s", "heartbeat age (s)"),
                       ("cycles_24h", "cycles (24 h)"), ("errors_24h", "errors (24 h)"),
                       ("rate_limited_24h", "HTTP 429s (24 h)")):
        row(label, [str(s[k].get("health", {}).get(key, "-")) if k != "dummy" else "(in challenger)" for k in kinds])
    lines.append("")
    lines.append("Baseline depth_ahead @post = its queue_ahead_qty (join-the-touch: exact); its markouts come from its "
                 "recorded l2_tops.")
    for wmsg in res.get("warnings", []):
        lines.append(f"warning: {wmsg}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sports.shadow.scorecard", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--since", type=dt.date.fromisoformat, default=FORWARD_START, help="first climate date")
    ap.add_argument("--data-root", type=Path, default=None, help="default: SPORTS_DATA_DIR or <repo>/data")
    ap.add_argument("--json", action="store_true", help="print the raw numbers as JSON")
    a = ap.parse_args(argv)
    res = collect((a.data_root or data_root()).resolve(), a.since)
    print(json.dumps(res, indent=1, default=str) if a.json else render(res))
    return 0


if __name__ == "__main__":
    sys.exit(main())
