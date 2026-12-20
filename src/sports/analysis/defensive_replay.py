"""Offline replay / ablation of the defensive METAR / SPECI quote-puller on development data (Component A).

Inputs (read-only, already on disk; no network):

* the frozen M3 development eval frame and 1-minute candles (``data/diagnosis/``), as ``sports.v2.backtest``;
* METAR / SPECI reports of the five development stations from ``data/sports.duckdb`` (``read_only=True``), through
  the development cutoff.

Every report is fed, in observation order, through the live ``MetarTriggerDetector`` with each development event
registered (its bracket thresholds). A report is assumed to reach us ``latency_min`` after its observation time (the
free-feed delivery latency); a signal pulls every quote of the station's events from that moment for
``cooldown_min``. In the simulator a pull means prints in the pulled minutes cannot fill the order (it is pulled and
re-posted at the same price, the M3 / v2 convention). A pulled candle must lie entirely after the moment the report
arrived: the puller is never credited for prints it could not have avoided.

Pull schedules compared (Component A execution, M3 probabilities, 06 / 10 / 14 local anchors, maker fee 0):

* ``none``: no pull at all;
* ``static_m3``: the M3 / live-shadow clock blackout (prints in candles ending :52-:56) = the M3 + A row ($458.60);
* ``static_v2``: the challenger-v2 clock + event schedule (METAR :51-:58, synoptic, SPECI 8 min, DSM / CLI +-5 min,
  using exact archived SPECI times, i.e. zero latency);
* ``defensive``: only the latency-delayed METAR / SPECI triggers;
* ``static_m3+defensive``: the M3 blackout plus the triggers (the deployable candidate);
* sensitivity: latency, cooldown, trigger subsets and the "until recompute" variant (pulled for the rest of the
  rest window).

    SPORTS_DATA_DIR=<main>/data PYTHONPATH=src python -m sports.analysis.defensive_replay --out reports/defensive_replay_dev.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from ..shadow import defensive_pull as dp
from ..v2 import backtest as bt
from ..v2 import guard, schedule
from ..v2.config import DEV_DATA_CUTOFF_UTC, DEV_START, DEV_STATIONS, ToxicityConfig, V2Config

NO_CLOCK = ToxicityConfig(metar_start_minute=99, metar_end_minute=99, receipt_lag_ext_min=0, use_synoptic=False)
PRIMARY = {"latency_min": 2.7, "cooldown_min": 10, "triggers": "all"}
TRIGGER_SETS = {
    "all": dict(),
    "speci_only": dict(new_max=False, near_f=0, jump_f=0),
    "max_only": dict(speci=False, near_f=0, jump_f=0),
    "max_approach": dict(speci=False, jump_f=0),
}


def load_reports(store: Path = bt.STORE) -> pd.DataFrame:
    con = guard.open_store_read_only(store)
    st = ", ".join(f"'{s}'" for s in DEV_STATIONS)
    lo = (pd.Timestamp(DEV_START) - pd.Timedelta(days=2)).to_pydatetime()
    r = con.execute(f"""SELECT station_id, obs_ts, report_kind, tgroup_tenth_c, body_whole_c, raw_text
                        FROM asos_observations
                        WHERE report_kind IN ('METAR', 'SPECI') AND station_id IN ({st})
                          AND obs_ts >= ? AND obs_ts <= ? ORDER BY obs_ts, station_id""",
                    [lo, DEV_DATA_CUTOFF_UTC]).df()
    con.close()
    guard.assert_frame_ts(r, "obs_ts", "METAR/SPECI")
    return r


def event_table(f: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for ev, g in f.groupby("event_ticker"):
        br = g.drop_duplicates("bracket_order")[["bracket_lo", "bracket_hi"]].itertuples(index=False)
        rows.append({"event_ticker": ev, "station_id": g["station_id"].iloc[0], "climate_date": g["climate_date"].iloc[0],
                     "thresholds": dp.thresholds_from_brackets([(a, b) for a, b in br])})
    return pd.DataFrame(rows)


def detect(reports: pd.DataFrame, events: pd.DataFrame, cfg: dp.TriggerConfig, latency_min: float) -> pd.DataFrame:
    """Replay the reports through the live detector; one row per pull signal."""
    det = dp.MetarTriggerDetector(cfg)
    for r in events.itertuples(index=False):
        det.set_event(r.station_id, r.event_ticker, r.climate_date, r.thresholds)
    lat = dt.timedelta(minutes=latency_min)
    out = []
    for r in reports.itertuples(index=False):
        ts = pd.Timestamp(r.obs_ts).to_pydatetime().replace(tzinfo=dt.timezone.utc)
        tc = r.tgroup_tenth_c if pd.notna(r.tgroup_tenth_c) else (r.body_whole_c * 10 if pd.notna(r.body_whole_c) else None)
        o = dp.Obs(r.station_id, ts, r.report_kind, None if tc is None else int(tc),
                   "TENTH_C" if pd.notna(r.tgroup_tenth_c) else "WHOLE_C", r.raw_text or "", "replay", ts + lat)
        for s in det.observe(o):
            out.append({"station_id": s.station, "obs_ts": s.obs_ts, "received_ts": s.detected_ts,
                        "until_ts": s.until_ts, "reasons": ",".join(s.reasons), "kind": s.kind,
                        "n_events": len(s.event_tickers)})
    return pd.DataFrame(out, columns=["station_id", "obs_ts", "received_ts", "until_ts", "reasons", "kind", "n_events"])


def signal_windows(sig: pd.DataFrame) -> pd.DataFrame:
    """Signals -> ``fill_extremes`` windows. A candle ``(T - 1 min, T]`` counts as pulled only if it starts at or
    after the arrival time and ends by the pull's end (``fill_extremes`` pulls ``w.start < T <= w.end + 1 min``)."""
    if not len(sig):
        return pd.DataFrame(columns=["station_id", "start", "end"])
    a = pd.to_datetime(sig["received_ts"]).dt.tz_convert(None)
    u = pd.to_datetime(sig["until_ts"]).dt.tz_convert(None)
    first_T = (a + pd.Timedelta(minutes=1)).dt.ceil("min")
    last_T = u.dt.floor("min")
    w = pd.DataFrame({"station_id": sig["station_id"].to_numpy(), "start": first_T - pd.Timedelta(seconds=1),
                      "end": last_T - pd.Timedelta(minutes=1)})
    return w[w["end"] + pd.Timedelta(minutes=1) >= w["start"]].reset_index(drop=True)


def slice_stats(o: pd.DataFrame, hour: int | None = None) -> dict:
    g = o[~o["gated"]]
    if hour is not None:
        g = g[g["local_hour"] == hour]
    fl = g[g["filled"]]
    n, nf = len(g), len(fl)
    return {"orders": int(n), "fills": int(nf), "fill_rate": float(nf / n) if n else None,
            "pnl": float((fl["net1"] * fl["contracts"]).sum()),
            "net_c_per_fill": float(100 * fl["net1"].mean()) if nf else None,
            "adverse_c_per_fill": float(100 * (g["net1"].mean() - fl["net1"].mean())) if nf else None,
            "mid_markout_filled_c": float(100 * np.nanmean(fl["mid_move_our_side"])) if nf else None}


def removed_fills(base: pd.DataFrame, var: pd.DataFrame) -> dict:
    """Fills of the baseline that the variant's extra pulls removed (same order: snapshot, side, price), and what
    they earned at settlement: negative net = the pull avoided toxic fills, positive = it gave up good ones."""
    key = ["snapshot_id", "side", "price_cents"]
    b = base[~base["gated"]].drop_duplicates(key)
    v = var[~var["gated"]].drop_duplicates(key)
    m = b.merge(v[key + ["filled"]], on=key, how="inner", suffixes=("", "_var"))
    gone = m[m["filled"] & ~m["filled_var"]]
    new = m[~m["filled"] & m["filled_var"]]
    def s_(g):
        return {"n": int(len(g)), "net_c_per_fill": float(100 * g["net1"].mean()) if len(g) else None,
                "pnl": float((g["net1"] * g["contracts"]).sum()),
                "mid_markout_c": float(100 * np.nanmean(g["mid_move_our_side"])) if len(g) else None}
    out = {"matched_orders": int(len(m)), "removed": s_(gone), "added": s_(new),
           "baseline_fills_matched": s_(m[m["filled"]])}
    out["removed_by_hour"] = {f"{h:02d}": s_(gone[gone["local_hour"] == h]) for h in (6, 10, 14)}
    return out


def daily_risk(arr: dict) -> dict:
    x = arr["pnl"]
    cum = np.cumsum(x)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    return {"worst_day": float(x.min()), "best_day": float(x.max()), "max_drawdown": float((peak - cum).max()),
            "days_negative": int((x < 0).sum()), "sharpe_daily": float(x.mean() / x.std(ddof=1)) if x.std(ddof=1) > 0 else 0.0}


def run(out_path: Path, B: int = 2000, log=print) -> dict:
    t0 = time.time()
    cfg = V2Config()
    f, c1 = bt.load_frames()
    speci, settle = bt.load_event_windows()
    reports = load_reports()
    events = event_table(f)
    log(f"frames {len(f)} rows, {len(c1)} candles, {len(reports)} METAR/SPECI, {len(events)} events ({time.time() - t0:.0f}s)")
    bb = bt.BlockBoot(sorted(set(f["climate_date"])), B=B)

    plans: dict[str, tuple] = {}
    win_v2 = schedule.event_windows(speci, settle, cfg.tox)
    plans["none"] = (NO_CLOCK, None, None)
    plans["static_m3"] = (None, None, None)
    plans["static_v2"] = (cfg.tox, win_v2, None)
    sig_cache: dict = {}

    def sigs(lat, cool, trig):
        k = (lat, cool, trig)
        if k not in sig_cache:
            tc = replace(dp.TriggerConfig(cooldown_s=cool * 60.0), **TRIGGER_SETS[trig])
            sig_cache[k] = detect(reports, events, tc, lat)
        return sig_cache[k]

    grid = [(PRIMARY["latency_min"], PRIMARY["cooldown_min"], "all")]
    grid += [(lat, PRIMARY["cooldown_min"], "all") for lat in (0.0, 1.5, 4.0, 6.0)]
    grid += [(PRIMARY["latency_min"], cool, "all") for cool in (5, 20, 60)]
    grid += [(PRIMARY["latency_min"], PRIMARY["cooldown_min"], t) for t in ("speci_only", "max_only", "max_approach")]
    for lat, cool, trig in grid:
        tag = f"lat{lat:g}_cd{cool}_{trig}"
        s = sigs(lat, cool, trig)
        w = signal_windows(s)
        if (lat, cool, trig) == grid[0]:
            plans["defensive"] = (NO_CLOCK, w, s)
            plans["static_m3+defensive"] = (None, w, s)
        else:
            plans[f"static_m3+defensive[{tag}]"] = (None, w, s)

    res: dict = {"plans": {}, "paired_vs_static_m3": {}, "signals": {}, "meta": {}}
    arrays, orders = {}, {}
    for name, (tox, w, s) in plans.items():
        ex = bt.fill_extremes(f, c1, tox, w, cfg.window_min)
        o = bt.simulate(f, ex, ex, {"A"}, cfg)
        orders[name] = o
        wc = bt.event_worst_case(o)
        arrays[name] = bt.strategy_arrays(o, bb, wc)
        m = bt.metrics(arrays[name], bb)
        m["h14"] = slice_stats(o, 14)
        m["h10"] = slice_stats(o, 10)
        m["h06"] = slice_stats(o, 6)
        m["daily"] = daily_risk(arrays[name])
        m["pulled_candles"] = int(ex.attrs["pulled_candles"])
        m["candles"] = int(ex.attrs["candles"])
        if s is not None:
            m["n_signals"] = int(len(s))
        res["plans"][name] = m
        log(f"{name:46s} pnl {m['pnl']['est']:8.2f} fills {m['fills']:6d}/{m['orders']:6d} fr {m['fill_rate']['est']:.3f} "
            f"14h net {m['h14']['net_c_per_fill'] or 0:.2f}c AS {m['h14']['adverse_c_per_fill'] or 0:.2f}c "
            f"DD {m['daily']['max_drawdown']:.2f} worst {m['daily']['worst_day']:.2f} ({time.time() - t0:.0f}s)")
    base = arrays["static_m3"]
    res["removed_fills_vs_static_m3"] = {}
    for k in arrays:
        if k != "static_m3":
            res["paired_vs_static_m3"][k] = bt.paired(arrays[k], base, bb)
            res["removed_fills_vs_static_m3"][k] = removed_fills(orders["static_m3"], orders[k])
            r = res["removed_fills_vs_static_m3"][k]["removed"]
            log(f"  removed vs static_m3 {k:44s} n {r['n']:5d} net {r['net_c_per_fill'] or 0:6.2f}c "
                f"markout {r['mid_markout_c'] or 0:6.2f}c")
    s0 = sig_cache[grid[0]]
    reason_counts = {}
    for r in s0["reasons"]:
        for x in r.split(","):
            reason_counts[x] = reason_counts.get(x, 0) + 1
    res["signals"] = {
        "primary": {"n": int(len(s0)), "by_reason": reason_counts,
                    "by_kind": s0["kind"].value_counts().to_dict(),
                    "per_station": s0["station_id"].value_counts().to_dict(),
                    "per_day_mean": float(len(s0) / max(1, s0["obs_ts"].map(lambda x: x.date()).nunique()))},
        "reports": int(len(reports)), "reports_speci": int((reports["report_kind"] == "SPECI").sum())}
    new_rows = [k for k in plans if k != "static_m3"]
    res["trials"] = {"before": 1370, "new_rows": len(new_rows), "after": 1370 + len(new_rows),
                     "note": "development screening rows; none is a confirmatory test"}
    res["meta"] = {"primary": PRIMARY, "grid": [list(g) for g in grid], "B": B, "seed": bt.SEED, "n_dates": bb.D,
                   "dates": [str(min(bb.u)), str(max(bb.u))], "seconds": round(time.time() - t0, 1),
                   "market_snapshots": int(len(f))}
    out_path.write_text(json.dumps(res, indent=1, default=str) + "\n")
    log(f"done in {time.time() - t0:.0f}s -> {out_path}")
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=Path("reports/defensive_replay_dev.json"))
    ap.add_argument("--B", type=int, default=2000)
    a = ap.parse_args()
    run(a.out, a.B)


if __name__ == "__main__":
    main()
