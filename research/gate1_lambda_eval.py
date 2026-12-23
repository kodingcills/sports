#!/usr/bin/env python3
"""Offline Gate 1 analyzer: Huang-Stoll permanent impact lambda, signed taker markouts,
and FIFO passive-maker queue bounds, from the Kalshi WebSocket L2 tape.

Standalone research script. Reads ONLY <tape-root>/<date>/raw_events.jsonl[.gz].
Never touches src/, never talks to any daemon, single process, no network.

Rules (SPL-39 tape audit):
  * Pre-fill book for a trade with ts_ms = T on a ticker = reconstructed book state strictly
    BEFORE the first recorded event (orderbook_delta / snapshot / trade, either channel) on
    that ticker carrying ts_ms == T. (Kalshi sends deltas and trades on separate channels;
    the fill's delta usually lands ~2 ms before the trade frame, but shares its ts_ms.)
  * Trade sign q = +1 if taker_side == "yes" (buyer-initiated, lifts YES ask);
    q = -1 if taker_side == "no" (seller-initiated, hits YES bid). taker_book_side unused.

Usage (from repo root):
  .venv/bin/python research/gate1_lambda_eval.py --dates 2026-12-21
  .venv/bin/python research/gate1_lambda_eval.py --dates 2026-12-21 2026-12-22 2026-12-23
  .venv/bin/python research/gate1_lambda_eval.py --all-dates
  options: --tape-root data/ws_l2_tape   --out PATH   --boot 300   --label TEXT
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import math
import os
import sys
import time
from collections import defaultdict
from zoneinfo import ZoneInfo

import numpy as np

ET = ZoneInfo("America/New_York")
HORIZONS = {"10s": 10_000, "1m": 60_000, "5m": 300_000, "15m": 900_000}
FIFO_HORIZONS = {"1m": 60_000, "5m": 300_000, "15m": 900_000}
EPS = 1e-6


def p4_of(x) -> int:
    return int(round(float(x) * 10000))


class Book:
    __slots__ = ("yes", "no", "valid")

    def __init__(self):
        self.yes: dict = {}
        self.no: dict = {}
        self.valid = False

    def load_snapshot(self, msg):
        self.yes, self.no = {}, {}
        for key, side in (("yes", self.yes), ("no", self.no)):
            lv = msg.get(key + "_dollars_fp")
            if lv is None:
                lv = msg.get(key + "_dollars")
            if lv is None and msg.get(key):
                lv = [[float(p) / 100, q] for p, q in msg[key]]
            for p, q in lv or []:
                qf = float(q)
                if qf > 0:
                    side[p4_of(p)] = qf
        self.valid = True

    def apply_delta(self, msg):
        p = p4_of(msg["price_dollars"]) if "price_dollars" in msg else int(msg["price"]) * 100
        d = float(msg.get("delta_fp", msg.get("delta", 0)))
        side = self.yes if msg.get("side") == "yes" else self.no
        nq = side.get(p, 0.0) + d
        if nq <= 1e-9:
            side.pop(p, None)
        else:
            side[p] = nq

    def tob(self):
        """(best_yes_bid_p4, bid_qty, best_yes_ask_p4, ask_qty); None where side empty."""
        bb = max(self.yes) if self.yes else None
        bn = max(self.no) if self.no else None
        ba = None if bn is None else 10000 - bn
        return (bb, self.yes.get(bb) if bb is not None else None,
                ba, self.no.get(bn) if bn is not None else None)

    def invalidate(self):
        self.yes, self.no, self.valid = {}, {}, False


def mid_of(tob):
    if tob is None:
        return None
    bb, _, ba, _ = tob
    if bb is None or ba is None:
        return None
    return (bb + ba) / 200.0  # cents


def open_tape(day_dir):
    for name in ("raw_events.jsonl", "raw_events.jsonl.gz"):
        p = os.path.join(day_dir, name)
        if os.path.exists(p):
            return p
    return None


def iter_lines(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        for line in f:
            yield line


def et_parts(ts_ms):
    t = dt.datetime.fromtimestamp(ts_ms / 1000.0, ET)
    return t.minute, t.hour


def window_of(minute):
    if 50 <= minute <= 55:
        return "print_50_55"
    if 14 <= minute <= 19:
        return "print_14_19"
    return "quiet"


def tod_of(hour):
    if hour < 8:
        return "overnight_00_08"
    if hour < 16:
        return "daytime_08_16"
    return "evening_16_24"


def band_of(mid):
    return "core_20_80" if 20.0 <= mid <= 80.0 else "tails"


# --------------------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------------------

def load_day(path, diag):
    """Return {ticker: [(ts_ms, kind, payload, sid, seq), ...]} in recorded arrival order,
    plus connection ids marking reconnects."""
    per = defaultdict(list)
    loads = json.loads
    conn = 0
    for line in iter_lines(path):
        if '"subscribed"' in line and '"dir":"in"' in line:
            d = loads(line)
            sm = d.get("msg") or {}
            # one 'subscribed' per channel per connection; count only the book channel
            if sm.get("type") == "subscribed" and (sm.get("msg") or {}).get("channel") == "orderbook_delta":
                conn += 1
                diag["subscribed_msgs"] += 1
            continue
        if '"dir":"in"' not in line:
            continue
        if '"orderbook_delta"' in line:
            pass
        elif '"trade"' in line or '"orderbook_snapshot"' in line:
            pass
        else:
            continue
        d = loads(line)
        m = d.get("msg") or {}
        t = m.get("type")
        if t == "orderbook_delta":
            x = m["msg"]
            ts = x.get("ts_ms") or m.get("sending_ts_ms")
            slim = {"price_dollars": x.get("price_dollars"), "price": x.get("price"),
                    "delta_fp": x.get("delta_fp", x.get("delta", 0)), "side": x.get("side")}
            if "price_dollars" not in x:
                slim.pop("price_dollars")
            per[x["market_ticker"]].append((int(ts), "delta", slim, conn))
        elif t == "trade":
            x = m["msg"]
            slim = {k: x.get(k) for k in ("taker_side", "yes_price_dollars", "count_fp", "count", "is_block_trade")}
            per[x["market_ticker"]].append((int(x["ts_ms"]), "trade", slim, conn))
        elif t == "orderbook_snapshot":
            x = m["msg"]
            ts = m.get("sending_ts_ms") or d["recv_ts_ns"] // 1_000_000
            per[x["market_ticker"]].append((int(ts), "snap", x, conn))
    return per


# --------------------------------------------------------------------------------------
# Pre-fill books, trades, mid timeline
# --------------------------------------------------------------------------------------

def process_ticker(events, diag):
    """Replay one ticker. Returns (trade_records, timeline)."""
    n = len(events)
    first_idx = {}
    for i, e in enumerate(events):
        if e[0] not in first_idx:
            first_idx[e[0]] = i
    book = Book()
    pre = {}            # first index of a trade ts -> pre-fill tob
    raw_trades = []     # (ts, payload, pre_tob)
    timeline = []       # (ts_of_group, mid_after_group or None)
    cur_ts = None
    cur_conn = None
    max_ts = -1
    for i, (ts, kind, x, conn) in enumerate(events):
        if cur_conn is not None and conn != cur_conn:
            # reconnect: book is unknown until this ticker's fresh snapshot arrives
            book.invalidate()
            diag["ticker_reconnect_invalidations"] += 1
        cur_conn = conn
        if ts != cur_ts:
            if cur_ts is not None:
                timeline.append((cur_ts, mid_of(book.tob()) if book.valid else None))
            if ts < max_ts:
                diag["ts_backstep_events"] += 1
            cur_ts = ts
        fi = first_idx[ts]
        if kind == "trade" and fi == i:
            pre[fi] = book.tob() if book.valid else None
        if kind == "snap":
            book.load_snapshot(x)
        elif kind == "delta":
            if book.valid:
                book.apply_delta(x)
            else:
                diag["deltas_while_book_invalid"] += 1
        elif kind == "trade":
            if fi != i and fi not in pre:
                # first event of this ts is a snapshot? then pre is state before it; recompute lazily
                pass
            raw_trades.append((ts, x, fi, i))
        max_ts = max(max_ts, ts)
    if cur_ts is not None:
        timeline.append((cur_ts, mid_of(book.tob()) if book.valid else None))

    # trades whose group's first event is not the trade itself and wasn't captured (e.g. the
    # first event was a snapshot): recompute by replaying to fi. Rare; do a second pass only if needed.
    missing = [fi for (_, _, fi, i) in raw_trades if fi not in pre]
    if missing:
        need = set(missing)
        b2 = Book()
        cc = None
        got = {}
        for i, (ts, kind, x, conn) in enumerate(events):
            if cc is not None and conn != cc:
                b2.invalidate()
            cc = conn
            if i in need:
                got[i] = b2.tob() if b2.valid else None
            if kind == "snap":
                b2.load_snapshot(x)
            elif kind == "delta" and b2.valid:
                b2.apply_delta(x)
        pre.update(got)
        diag["trades_prefill_second_pass"] += len(missing)
    trades = [(ts, x, pre.get(fi)) for (ts, x, fi, i) in raw_trades]
    # ensure timeline sorted by ts (tiny backsteps possible)
    timeline.sort(key=lambda z: z[0])
    return trades, timeline


# --------------------------------------------------------------------------------------
# FIFO passive maker simulation (20-80c touch quotes)
# --------------------------------------------------------------------------------------

def run_fifo(events, out, diag):
    """Two independent hypothetical 1-lot passive quotes per side, posted at the touch.

    Posting: a quote is posted at the current best YES bid (side 'bid') / best YES ask
    (side 'ask') when no quote of that bound is active on that side and the mid is in 20-80c:
    when the touch moves to a new price, after our quote is filled, or after it ends.
    A quote posted at the end of ts group G is exposed to groups > G only.

    Level decreases are classified per ts group by matching against trade prints of the same
    group on the resting side (taker 'no' hits YES bids at the trade's YES price; taker 'yes'
    lifts YES asks == hits NO bids at 10000 - YES price). Matched decrease = execution,
    unmatched decrease = cancellation. (Verified: every trade has a same-size delta with the
    identical ts_ms.)

    optimistic (front of queue): queue_ahead = 0. Filled by the first execution at our price,
        or by a trade through our price. Cancels never matter at the front.
    pessimistic (back of queue): queue_ahead = displayed size at our price when posted.
        Executions at our price reduce queue_ahead; cancellations are assumed BEHIND us and
        never help. Filled only once cumulative executions exceed queue_ahead (a trade reaches
        us), or a trade prints through our price. If our level disappears with no trade through
        (pure cancellations), the episode ends unfilled.
    Episode ends unfilled if the touch on our side leaves our price without a trade through
    (improves away, level cancelled out, side empties, book invalid after reconnect).
    """
    book = Book()
    active = {("opt", "bid"): None, ("opt", "ask"): None, ("pess", "bid"): None, ("pess", "ask"): None}
    cur_ts = None
    cur_conn = None
    grp_changes = defaultdict(float)
    grp_trades = []

    def post(bound, side, ts, tob):
        bb, bq, ba, aq = tob
        price, size = (bb, bq) if side == "bid" else (ba, aq)
        return {"bound": bound, "side": side, "price": price, "post_ts": ts,
                "post_mid": mid_of(tob), "spread": (ba - bb) / 100.0,
                "queue_ahead": (size or 0.0) if bound == "pess" else 0.0,
                "exec_at_level": 0.0, "fill_ts": None, "end_ts": None, "end_reason": None}

    def resolve_group(ts):
        execs = defaultdict(float)
        for tside, yp4, cnt in grp_trades:
            if tside == "no":
                execs[("yes", yp4)] += cnt
            elif tside == "yes":
                execs[("no", 10000 - yp4)] += cnt
        for (bound, side), ep in active.items():
            if ep is None or ep["fill_ts"] is not None:
                continue
            key = ("yes", ep["price"]) if side == "bid" else ("no", 10000 - ep["price"])
            ex = execs.get(key, 0.0)
            through = False
            for tside, yp4, cnt in grp_trades:
                if side == "bid" and tside == "no" and yp4 < ep["price"]:
                    through = True
                if side == "ask" and tside == "yes" and yp4 > ep["price"]:
                    through = True
            if ex > 0:
                ep["exec_at_level"] += ex
                if bound == "opt" or ep["exec_at_level"] > ep["queue_ahead"] + EPS:
                    ep["fill_ts"] = ts
            if through and ep["fill_ts"] is None:
                ep["fill_ts"] = ts
                ep["through"] = True

    def refresh(ts):
        tob = book.tob() if book.valid else (None, None, None, None)
        m = mid_of(tob)
        for (bound, side), ep in list(active.items()):
            px = tob[0] if side == "bid" else tob[2]
            if ep is not None:
                if ep["fill_ts"] is not None:
                    ep["end_ts"], ep["end_reason"] = ts, "filled"
                    out.append(ep)
                    active[(bound, side)] = None
                elif px is None or px != ep["price"]:
                    ep["end_ts"] = ts
                    if not book.valid:
                        ep["end_reason"] = "book_invalid"
                    elif px is None:
                        ep["end_reason"] = "side_empty"
                    elif (side == "bid" and px > ep["price"]) or (side == "ask" and px < ep["price"]):
                        ep["end_reason"] = "touch_improved_away"
                    else:
                        ep["end_reason"] = "level_gone_no_through_trade"
                    out.append(ep)
                    active[(bound, side)] = None
            if active[(bound, side)] is None and px is not None and m is not None and 20.0 <= m <= 80.0:
                active[(bound, side)] = post(bound, side, ts, tob)

    for ts, kind, x, conn in events:
        if cur_conn is not None and conn != cur_conn:
            book.invalidate()
        cur_conn = conn
        if ts != cur_ts:
            if cur_ts is not None:
                resolve_group(cur_ts)
                refresh(cur_ts)
            cur_ts = ts
            grp_changes = defaultdict(float)
            grp_trades = []
        if kind == "snap":
            book.load_snapshot(x)
        elif kind == "delta":
            if book.valid:
                p = p4_of(x["price_dollars"]) if "price_dollars" in x else int(x["price"]) * 100
                grp_changes[(x.get("side"), p)] += float(x.get("delta_fp", x.get("delta", 0)))
                book.apply_delta(x)
        elif kind == "trade":
            yp = x.get("yes_price_dollars")
            if x.get("taker_side") in ("yes", "no") and yp is not None and not x.get("is_block_trade"):
                grp_trades.append((x["taker_side"], p4_of(yp), float(x.get("count_fp", x.get("count", 0)) or 0)))
    if cur_ts is not None:
        resolve_group(cur_ts)
        refresh(cur_ts)
    for ep in active.values():
        if ep is not None:
            ep["end_ts"], ep["end_reason"] = cur_ts, "tape_end"
            out.append(ep)


# --------------------------------------------------------------------------------------
# Stats helpers
# --------------------------------------------------------------------------------------

def cluster_se_mean(vals, clusters):
    vals = np.asarray(vals, float)
    n = len(vals)
    if n < 2:
        return None
    mu = vals.mean()
    sums = defaultdict(float)
    for v, c in zip(vals, clusters):
        sums[c] += v - mu
    g = len(sums)
    if g < 2:
        return None
    return math.sqrt(sum(s * s for s in sums.values()) * g / (g - 1)) / n


def ols_cluster(X, y, clusters):
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    n, k = X.shape
    if n <= k + 1:
        return None
    try:
        XtXi = np.linalg.inv(X.T @ X)
    except np.linalg.LinAlgError:
        return None
    beta = XtXi @ (X.T @ y)
    e = y - X @ beta
    idx = defaultdict(list)
    for i, c in enumerate(clusters):
        idx[c].append(i)
    g = len(idx)
    meat = np.zeros((k, k))
    for rows in idx.values():
        u = X[rows].T @ e[rows]
        meat += np.outer(u, u)
    corr = (g / (g - 1)) * ((n - 1) / (n - k)) if g > 1 else 1.0
    V = XtXi @ meat @ XtXi * corr
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    return beta, se, n, g


def r4(x):
    return None if x is None else round(float(x), 4)


def summarize_markouts(rows, boot, rng):
    res = {"n_trades": len(rows), "contracts": round(float(sum(r["count"] for r in rows)), 2)}
    for h in HORIZONS:
        sub = [r for r in rows if r["mk"].get(h) is not None]
        if not sub:
            res[h] = {"n": 0}
            continue
        v = np.array([r["mk"][h] for r in sub])
        w = np.array([r["count"] for r in sub])
        cl = [r["cluster"] for r in sub]
        d = {"n": len(sub), "mean": r4(v.mean()), "median": r4(np.median(v)),
             "vw_mean": r4((v * w).sum() / w.sum()) if w.sum() > 0 else None,
             "cluster_se": r4(cluster_se_mean(v, cl))}
        groups = defaultdict(list)
        for i, c in enumerate(cl):
            groups[c].append(i)
        if boot > 0 and len(groups) >= 2:
            gs = [np.array(g) for g in groups.values()]
            gsum = np.array([v[g].sum() for g in gs])
            gcnt = np.array([len(g) for g in gs])
            pick = rng.integers(0, len(gs), size=(boot, len(gs)))
            bm = gsum[pick].sum(1) / np.maximum(gcnt[pick].sum(1), 1)
            d["boot_ci95"] = [r4(np.percentile(bm, 2.5)), r4(np.percentile(bm, 97.5))]
        res[h] = d
    return res


def hs_regressions(rows):
    """dm_i = pre_mid(next trade, same ticker-day) - pre_mid(i). Rows exclude first trade of ticker-day."""
    rr = [r for r in rows if r.get("dm_next") is not None]
    if len(rr) < 10:
        return {"n_pairs": len(rr), "note": "too few consecutive-trade pairs"}
    y = np.array([r["dm_next"] for r in rr])
    q = np.array([r["q"] for r in rr], float)
    sq = np.array([r["q"] * r["count"] for r in rr], float)
    dq = np.array([r["q"] - r["q_prev"] for r in rr], float)
    dsq = np.array([r["q"] * r["count"] - r["qp_prev"] for r in rr], float)
    one = np.ones(len(rr))
    cl = [r["cluster"] for r in rr]

    def fit(cols, names):
        f = ols_cluster(np.column_stack([one] + cols), y, cl)
        if f is None:
            return None
        beta, se, n, g = f
        o = {nm: {"coef": round(float(b), 5), "cluster_se": round(float(s), 5)}
             for nm, b, s in zip(["const"] + names, beta, se)}
        o["n"] = n
        o["clusters"] = g
        return o

    out = {"n_pairs": len(rr),
           "A_dm_on_q": fit([q], ["lambda_q"]),
           "B_dm_on_q_dq": fit([q, dq], ["lambda_q", "coef_dq"]),
           "C_dm_on_signed_size": fit([sq], ["lambda_per_contract"]),
           "D_dm_on_signed_size_and_change": fit([sq, dsq], ["lambda_per_contract", "coef_d_signed_size"])}
    # In B, dm = a + lambda*q + c*dq with dq = q_i - q_{i-1}: c = -gamma (transitory component).
    ehs = [r["eff_half_spread"] for r in rr if r["eff_half_spread"] is not None]
    if ehs:
        out["mean_effective_half_spread_c"] = r4(np.mean(ehs))
        out["median_effective_half_spread_c"] = r4(np.median(ehs))
    return out


class TL:
    def __init__(self, timeline):
        self.ts = np.array([x[0] for x in timeline], dtype=np.int64)
        self.mid = [x[1] for x in timeline]

    def at(self, t, allow_after_end=False):
        """mid after the last ts-group with ts <= t (walk back over one-sided states)."""
        if len(self.ts) == 0:
            return None
        if t > self.ts[-1] and not allow_after_end:
            return None
        j = int(np.searchsorted(self.ts, t, side="right")) - 1
        while j >= 0 and self.mid[j] is None:
            j -= 1
        return None if j < 0 else self.mid[j]


def fifo_summary(eps, tls, hkey, rng, boot):
    H = FIFO_HORIZONS[hkey]
    res = {}
    for bound in ("opt", "pess"):
        eb = [e for e in eps if e["bound"] == bound]
        filled = [e for e in eb if e["fill_ts"] is not None]
        net, hs, asm, cl = [], [], [], []
        for e in filled:
            tl = tls[e["tkey"]]
            ft = e["fill_ts"]
            m_after = tl.at(ft, allow_after_end=True)
            m_fut = tl.at(ft + H)
            if m_fut is None or m_after is None:
                continue
            p = e["price"] / 100.0
            if e["side"] == "bid":
                net.append(m_fut - p)
                asm.append(m_after - m_fut)
            else:
                net.append(p - m_fut)
                asm.append(m_fut - m_after)
            hs.append(abs(e["post_mid"] - p))
            cl.append(e["tkey"])
        d = {"episodes": len(eb), "filled": len(filled),
             "fill_rate": round(len(filled) / len(eb), 4) if eb else None,
             "filled_with_markout": len(net)}
        if net:
            net = np.array(net)
            d.update({"mean_half_spread_at_post_c": r4(np.mean(hs)),
                      "mean_adverse_selection_c": r4(np.mean(asm)),
                      "mean_net_maker_markout_c": r4(net.mean()),
                      "median_net_maker_markout_c": r4(np.median(net)),
                      "cluster_se_net": r4(cluster_se_mean(net, cl))})
        res["optimistic_front" if bound == "opt" else "pessimistic_back"] = d
    return res


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dates", nargs="*", default=None)
    ap.add_argument("--all-dates", action="store_true")
    ap.add_argument("--tape-root", default="data/ws_l2_tape")
    ap.add_argument("--out", default=None)
    ap.add_argument("--boot", type=int, default=300)
    ap.add_argument("--label", default=None)
    a = ap.parse_args()

    if a.all_dates:
        dates = sorted(d for d in os.listdir(a.tape_root)
                       if os.path.isdir(os.path.join(a.tape_root, d)) and open_tape(os.path.join(a.tape_root, d)))
    else:
        dates = a.dates or []
    if not dates:
        ap.error("give --dates YYYY-MM-DD ... or --all-dates")
    label = a.label or ("DAY-1 DRY-RUN PREVIEW (final Gate 1 verdict requires 3-5 days of clean tape)"
                        if len(dates) < 3 else "Gate 1 multi-day run (%d dates) - check tape cleanliness before treating as final" % len(dates))
    out_path = a.out or os.path.join(a.tape_root, "gate1_preview_%s.json" % dates[-1])

    t0 = time.time()
    diag = defaultdict(int)
    all_trades, all_eps = [], []
    tls = {}
    per_day = {}
    for date in dates:
        path = open_tape(os.path.join(a.tape_root, date))
        if path is None:
            print("missing tape for", date, file=sys.stderr)
            continue
        per = load_day(path, diag)
        ntr = 0
        nraw = 0
        for tk, ev in per.items():
            tkey = (date, tk)
            trades, timeline = process_ticker(ev, diag)
            tl = TL(timeline)
            tls[tkey] = tl
            eps = []
            run_fifo(ev, eps, diag)
            for e in eps:
                e["tkey"] = tkey
                mnt, hr = et_parts(e["post_ts"])
                e["window"], e["tod"] = window_of(mnt), tod_of(hr)
            all_eps.extend(eps)
            recs = []
            for ts, p, pre in trades:
                nraw += 1
                tside = p.get("taker_side")
                if tside not in ("yes", "no"):
                    diag["trade_unknown_taker_side"] += 1
                    continue
                q = 1 if tside == "yes" else -1
                if p.get("is_block_trade"):
                    diag["block_trades_skipped"] += 1
                    continue
                if pre is None:
                    diag["trade_no_valid_pre_book"] += 1
                    continue
                pm = mid_of(pre)
                if pm is None:
                    diag["trade_one_sided_pre_book"] += 1
                    continue
                bb, _, ba, _ = pre
                yp = p.get("yes_price_dollars")
                tpx4 = p4_of(yp) if yp is not None else None
                tpx = tpx4 / 100.0 if tpx4 is not None else None
                cnt = float(p.get("count_fp", p.get("count", 0)) or 0)
                if tpx is not None:
                    if bb < tpx4 < ba:
                        diag["trade_inside_prefill_spread"] += 1
                    diag["yes_taker_trades" if q == 1 else "no_taker_trades"] += 1
                    if q == 1 and tpx4 >= ba:
                        diag["yes_taker_at_or_above_prefill_ask"] += 1
                    if q == -1 and tpx4 <= bb:
                        diag["no_taker_at_or_below_prefill_bid"] += 1
                    if (q == 1 and tpx4 <= bb) or (q == -1 and tpx4 >= ba):
                        diag["trade_on_wrong_side_of_prefill_touch"] += 1
                mk = {}
                last_ts = tl.ts[-1] if len(tl.ts) else -1
                for hname, H in HORIZONS.items():
                    target = ts + H
                    mk[hname] = None if target > last_ts else (lambda m: None if m is None else q * (m - pm))(tl.at(target))
                mnt, hr = et_parts(ts)
                recs.append({"date": date, "ticker": tk, "cluster": date + "|" + tk, "ts_ms": ts,
                             "q": q, "count": cnt, "pre_mid": pm, "tpx": tpx,
                             "eff_half_spread": None if tpx is None else q * (tpx - pm),
                             "quoted_half_spread": (ba - bb) / 200.0,
                             "mk": mk, "band": band_of(pm), "window": window_of(mnt), "tod": tod_of(hr)})
            recs.sort(key=lambda r: r["ts_ms"])
            for k, r in enumerate(recs):
                r["dm_next"] = recs[k + 1]["pre_mid"] - r["pre_mid"] if k + 1 < len(recs) else None
                if k == 0:
                    r["first_of_ticker"] = True
                    r["q_prev"], r["qp_prev"] = r["q"], r["q"] * r["count"]
                else:
                    r["q_prev"], r["qp_prev"] = recs[k - 1]["q"], recs[k - 1]["q"] * recs[k - 1]["count"]
            ntr += len(recs)
            all_trades.extend(recs)
        per_day[date] = {"tickers": len(per), "raw_trades": nraw, "trades_used": ntr, "file": path}
        del per

    rng = np.random.default_rng(20261221)
    WINS = {"print_combined": ("print_50_55", "print_14_19"), "print_50_55": ("print_50_55",),
            "print_14_19": ("print_14_19",), "quiet": ("quiet",)}
    TODS = ("overnight_00_08", "daytime_08_16", "evening_16_24")
    BANDS = ("core_20_80", "tails")

    def trade_slices(rows):
        out = {"all": rows}
        for b in BANDS:
            out["band=" + b] = [r for r in rows if r["band"] == b]
        for wn, ws in WINS.items():
            out["window=" + wn] = [r for r in rows if r["window"] in ws]
            for b in BANDS:
                out["band=%s|window=%s" % (b, wn)] = [r for r in rows if r["band"] == b and r["window"] in ws]
        for td in TODS:
            sub = [r for r in rows if r["tod"] == td]
            if not sub:
                continue
            out["tod=" + td] = sub
            for b in BANDS:
                out["band=%s|tod=%s" % (b, td)] = [r for r in sub if r["band"] == b]
            for wn, ws in WINS.items():
                out["tod=%s|window=%s" % (td, wn)] = [r for r in sub if r["window"] in ws]
                for b in BANDS:
                    out["band=%s|tod=%s|window=%s" % (b, td, wn)] = [r for r in sub if r["band"] == b and r["window"] in ws]
        return out

    markouts, hs, spreads = {}, {}, {}
    for name, sub in trade_slices(all_trades).items():
        if not sub:
            continue
        markouts[name] = summarize_markouts(sub, a.boot, rng)
        hs[name] = hs_regressions([r for r in sub if not r.get("first_of_ticker")])
        qs = [r["quoted_half_spread"] for r in sub]
        spreads[name] = {"mean_quoted_half_spread_c": r4(np.mean(qs)),
                         "median_quoted_half_spread_c": r4(np.median(qs)),
                         "mean_quoted_spread_c": r4(2 * np.mean(qs))}

    def eps_slices(eps):
        out = {"all": eps}
        for wn, ws in WINS.items():
            out["window=" + wn] = [e for e in eps if e["window"] in ws]
        for td in TODS:
            sub = [e for e in eps if e["tod"] == td]
            if not sub:
                continue
            out["tod=" + td] = sub
            for wn, ws in WINS.items():
                out["tod=%s|window=%s" % (td, wn)] = [e for e in sub if e["window"] in ws]
        for sd in ("bid", "ask"):
            out["side=" + sd] = [e for e in eps if e["side"] == sd]
        return out

    fifo = {}
    for name, sub in eps_slices(all_eps).items():
        if not sub:
            continue
        fifo[name] = {h: fifo_summary(sub, tls, h, rng, a.boot) for h in FIFO_HORIZONS}
        reasons = defaultdict(lambda: defaultdict(int))
        for e in sub:
            reasons[e["bound"]][e["end_reason"]] += 1
        fifo[name]["episode_end_reasons"] = {b: dict(v) for b, v in reasons.items()}

    ts_all = [r["ts_ms"] for r in all_trades]
    result = {
        "label": label,
        "generated_at_et": dt.datetime.now(ET).isoformat(timespec="seconds"),
        "dates": dates,
        "per_day": per_day,
        "trade_time_range_et": [dt.datetime.fromtimestamp(min(ts_all) / 1000, ET).isoformat(),
                                dt.datetime.fromtimestamp(max(ts_all) / 1000, ET).isoformat()] if ts_all else None,
        "rules": {
            "pre_fill_book": "book strictly before first event on the ticker sharing the trade's ts_ms (both channels); book invalidated across reconnects until fresh snapshot",
            "sign": "q=+1 taker_side=='yes' (buyer-initiated), q=-1 taker_side=='no' (seller-initiated); taker_book_side unused",
            "markout": "q * (mid(t+H) - mid_prefill), mid(t+H) = last two-sided mid of groups with ts <= t+H; cents; positive = taker informed / maker adversely selected",
            "huang_stoll": "dm_i = pre_mid(next trade, same ticker-day) - pre_mid(i). A: dm=a+lambda*q; B: dm=a+lambda*q+c*(q_i-q_{i-1}); C/D: signed size q*count. cluster SE by date|ticker",
            "windows": "print = ET minute 50-55 or 14-19; quiet = all other minutes",
            "band": "core if 20 <= pre-fill mid <= 80 cents, else tails",
            "tod": "overnight 00-08 ET, daytime 08-16 ET, evening 16-24 ET",
            "fifo": "passive 1-lot at touch in 20-80c; optimistic = front of queue; pessimistic = back of queue, cancels assumed behind. adverse_selection = signed mid move from just after fill to fill+H against the maker; net_maker_markout = maker P&L vs mid at fill+H = half-spread captured - adverse selection. No fees/rebates.",
            "bootstrap": "cluster bootstrap over date|ticker, %d reps" % a.boot,
        },
        "diagnostics": dict(diag),
        "quoted_spreads": spreads,
        "signed_taker_markouts": markouts,
        "huang_stoll": hs,
        "fifo_maker_bounds_core_20_80": fifo,
        "runtime_s": round(time.time() - t0, 1),
    }
    with open(out_path, "w") as f:
        json.dump(result, f, indent=1, default=str)
    print(label)
    print("wrote", out_path, "runtime_s", result["runtime_s"])


if __name__ == "__main__":
    main()
