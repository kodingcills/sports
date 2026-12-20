"""Milestone-3 development-only diagnosis: why the Bar 1 log-loss edge did not become Bar 2 taker profit.

Every number this module computes comes from climate dates <= 2026-08-20 (``holdout.DEV_END``). The
burned holdout (2026-08-21 .. 2026-12-18) is never opened: ``regen`` builds the in-memory development
store with ``holdout.make_dev_store`` (every row available after 2026-08-21 04:00 UTC and every market,
candle, label and snapshot of a later climate date deleted), and every dataset that ``report`` touches
passes ``assert_dev_dates`` / ``assert_dev_timestamps`` first. Holdout artifacts
(``data/m3_holdout.json``, the ledger, holdout logs) are refused by ``assert_not_holdout_path``.

    # 1. regenerate the development out-of-fold predictions (fixed clock, HFMETAR 25 min; frozen
    #    configs/m3_frozen.json model settings, weekly walk-forward on development dates only)
    python -m sports.analysis.m3_dev_diagnosis regen --db data/sports.duckdb
    # 2. read-only Kalshi series discovery (spatial out-of-sample candidates; small, rate limited)
    python -m sports.analysis.m3_dev_diagnosis series
    # 3. every diagnostic table -> reports/m3-dev-diagnosis.md (+ data/diagnosis/m3_dev_diagnosis.json)
    python -m sports.analysis.m3_dev_diagnosis report

Artifacts live under ``data/diagnosis/`` (git-ignored).
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import subprocess
import sys
import time
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from sports.backtest import holdout

REPO = Path(__file__).resolve().parents[3]
OUT_DIR = REPO / "data" / "diagnosis"
EVAL_PARQUET = OUT_DIR / "m3_dev_fixed25m_eval.parquet"
CANDLES_PARQUET = OUT_DIR / "m3_dev_candles_1m.parquet"
REGEN_META = OUT_DIR / "m3_dev_fixed25m_meta.json"
SERIES_JSON = OUT_DIR / "kalshi_series_coverage.json"
RESULT_JSON = OUT_DIR / "m3_dev_diagnosis.json"
REPORT_MD = REPO / "reports" / "m3-dev-diagnosis.md"
FROZEN = REPO / "configs" / "m3_frozen.json"
DEV_JSON = REPO / "data" / "m3_dev.json"

DEV_END = holdout.DEV_END
DEV_DATA_CUTOFF = holdout.DEV_DATA_CUTOFF.replace(tzinfo=None)
FORBIDDEN_NAMES = ("m3_holdout.json", "m3_holdout.log", "holdout_ledger.json")
SEED = 20261219


# --------------------------------------------------------------------------
# holdout guard
# --------------------------------------------------------------------------
def assert_dev_dates(df: pd.DataFrame, col: str = "climate_date", name: str = "frame") -> tuple[dt.date, dt.date]:
    """Refuse any dataset holding a climate date after DEV_END; return its (min, max) date."""
    if df.empty:
        raise holdout.HoldoutViolation(f"{name}: empty dataset, cannot verify its dates")
    d = pd.to_datetime(df[col]).dt.date
    lo, hi = d.min(), d.max()
    if hi > DEV_END:
        raise holdout.HoldoutViolation(f"{name}: climate date {hi} > development end {DEV_END}")
    return lo, hi


def assert_dev_timestamps(df: pd.DataFrame, col: str, name: str = "frame") -> tuple[pd.Timestamp, pd.Timestamp]:
    """Refuse any row timestamped after the development data cutoff (2026-08-21 04:00 UTC)."""
    if df.empty:
        raise holdout.HoldoutViolation(f"{name}: empty dataset, cannot verify its timestamps")
    ts = pd.to_datetime(df[col])
    if ts.max() > pd.Timestamp(DEV_DATA_CUTOFF):
        raise holdout.HoldoutViolation(f"{name}: {col} {ts.max()} > development cutoff {DEV_DATA_CUTOFF}")
    return ts.min(), ts.max()


def assert_not_holdout_path(path: str | Path) -> Path:
    p = Path(path)
    if p.name in FORBIDDEN_NAMES or "holdout" in p.name.lower():
        raise holdout.HoldoutViolation(f"refusing to open holdout artifact {p}")
    return p


def _git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, check=True).stdout.strip()


# --------------------------------------------------------------------------
# 1. regenerate development out-of-fold predictions (fixed clock, 25 min)
# --------------------------------------------------------------------------
KEEP_COLS = ["snapshot_id", "market_ticker", "event_ticker", "station_id", "climate_date", "as_of_ts", "local_hour",
             "bracket_lo", "bracket_hi", "bracket_rank", "bracket_order", "n_brackets", "yes_bid", "yes_ask",
             "yes_bid_str", "yes_ask_str", "raw_mid", "p_market", "two_sided", "quote_fresh", "quote_age_min",
             "spread", "label_f", "y", "result", "volume", "open_interest"]


def regen(db: str, workers: int = 3, log=print) -> dict:
    import duckdb

    from sports.backtest import m3_run
    from sports.backtest.arena3 import Arena3Config

    t0 = time.time()
    frozen = json.loads(FROZEN.read_text())
    base = duckdb.connect(db, read_only=True)
    dev = holdout.make_dev_store(base)
    base.close()
    guard = holdout.assert_dev_store(dev)
    log(f"dev store {guard}")
    cfg = Arena3Config(folds=m3_run.folds(DEV_END), workers=workers)
    sha = m3_run.model_config_sha(cfg)
    if sha != frozen["model_config_sha256"]:
        raise RuntimeError(f"model configuration {sha} differs from the frozen one {frozen['model_config_sha256']}")
    info, f = m3_run.run_variant(dev, cfg, "fixed", "25m", cfg.folds.stack_start, DEV_END, log=log)
    holdout.assert_dev_frame(f)
    assert_dev_dates(f, name="dev eval frame")
    pcols = [c for c in f.columns if c.startswith("p_") and not c.startswith("p_market_lag")]
    keep = [c for c in KEEP_COLS if c in f.columns] + [c for c in pcols if c not in KEEP_COLS]
    out = f[keep].copy()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(EVAL_PARQUET, index=False)
    tickers = sorted(out["market_ticker"].unique().tolist())
    dev.register("_tk", pd.DataFrame({"t": tickers}))
    c1 = dev.execute("""
        SELECT c.market_ticker, c.end_period_ts, CAST(c.yes_bid_close AS DOUBLE) AS bid_close,
               CAST(c.yes_ask_close AS DOUBLE) AS ask_close, CAST(c.price_low AS DOUBLE) AS price_low,
               CAST(c.price_high AS DOUBLE) AS price_high, CAST(c.volume AS DOUBLE) AS volume, c.available_at_ts
        FROM kalshi_candles c JOIN _tk ON c.market_ticker = _tk.t
        WHERE c.period_interval_min = 1 ORDER BY 1, 2""").df()
    close = dev.execute("SELECT ticker AS market_ticker, close_time FROM kalshi_markets").df()
    c1 = c1.merge(close, on="market_ticker", how="left")
    assert_dev_timestamps(c1, "available_at_ts", "1-min candles")
    c1.to_parquet(CANDLES_PARQUET, index=False)
    dev.close()
    meta = {"git_sha": _git("rev-parse", "HEAD"), "model_config_sha256": sha, "dev_store_max": guard,
            "coverage": info["coverage"], "spine": info["spine"], "frame_rows": info["frame_rows"],
            "stack_weights": info["diag"]["stack"], "aci": info["diag"]["aci"][-3:],
            "eval_rows": int(len(out)), "candles_1m_rows": int(len(c1)),
            "eval_dates": [str(out["climate_date"].min()), str(out["climate_date"].max())],
            "seconds": round(time.time() - t0, 1)}
    REGEN_META.write_text(json.dumps(meta, indent=1, default=str) + "\n")
    log(f"regen done: {len(out)} rows, {len(c1)} 1-min candles, {meta['seconds']}s")
    return meta


# --------------------------------------------------------------------------
# 2. read-only Kalshi series discovery (spatial out-of-sample candidates)
# --------------------------------------------------------------------------
KALSHI_API = "https://api.elections.kalshi.com/trade-api/v2"
CORE_SERIES = ("KXHIGHNY", "KXHIGHCHI", "KXHIGHMIA", "KXHIGHAUS", "KXHIGHDEN")
_MONTHS = {m: i for i, m in enumerate(("JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "OCT", "NOV",
                                       "DEC"), start=1)}


def _event_date(event_ticker: str) -> dt.date | None:
    code = event_ticker.rsplit("-", 1)[-1]
    try:
        return dt.date(2000 + int(code[:2]), _MONTHS[code[2:5]], int(code[5:7]))
    except (KeyError, ValueError, IndexError):
        return None


def series_coverage(sleep_s: float = 0.4, log=print) -> dict:
    """Earliest / latest settled event and candle availability for every daily KXHIGH* / KXLOW* series.

    Public unauthenticated GETs only: /series, /historical/markets and /markets (paged, 1,000 markets per
    call) and one 60-minute candle request for the earliest settled market of each series."""
    import requests

    s = requests.Session()
    s.headers["User-Agent"] = "sports-benchmark/0.1 (research; anonymous)"
    calls = 0

    def get(path: str, params: dict) -> dict:
        nonlocal calls
        for attempt in range(5):
            time.sleep(sleep_s)
            r = s.get(KALSHI_API + path, params=params, timeout=30)
            calls += 1
            if r.status_code == 429:
                time.sleep(5 * (attempt + 1))
                continue
            if r.status_code == 404:
                return {}
            r.raise_for_status()
            return r.json()
        raise RuntimeError(f"rate limited on {path}")

    ser = get("/series", {"category": "Climate and Weather"}).get("series", [])
    pick = sorted({x["ticker"]: x for x in ser if x["ticker"].startswith(("KXHIGH", "KXLOW"))
                   and x.get("frequency") == "daily" and x["ticker"] not in CORE_SERIES}.items())
    rows = []
    for tk, meta in pick:
        mk: dict[str, dict] = {}
        for path in ("/historical/markets", "/markets"):
            cursor = ""
            while True:
                params = {"series_ticker": tk, "limit": 1000}
                if path == "/markets":
                    params["status"] = "settled"
                if cursor:
                    params["cursor"] = cursor
                d = get(path, params)
                for m in d.get("markets", []):
                    mk.setdefault(m["ticker"], m)
                cursor = d.get("cursor") or ""
                if not cursor:
                    break
        ev = sorted({(_event_date(m["event_ticker"]), m["event_ticker"]) for m in mk.values()
                     if _event_date(m["event_ticker"]) is not None})
        row = {"series": tk, "title": meta.get("title"), "settlement_sources": [x.get("name") for x in
                                                                               meta.get("settlement_sources") or []],
               "n_markets": len(mk), "n_events": len(ev)}
        if ev:
            first_d, first_e = ev[0]
            row.update({"first_event_date": first_d.isoformat(), "last_event_date": ev[-1][0].isoformat(),
                        "span_days": (ev[-1][0] - first_d).days + 1,
                        "events_on_or_before_dev_end": sum(1 for d, _ in ev if d <= DEV_END),
                        "events_after_burned_window": sum(1 for d, _ in ev if d > holdout.HOLDOUT_END)})
            m0 = sorted((m for m in mk.values() if m["event_ticker"] == first_e), key=lambda m: m["ticker"])[0]
            ot = dt.datetime.fromisoformat(m0["open_time"].replace("Z", "+00:00"))
            ct = dt.datetime.fromisoformat(m0["close_time"].replace("Z", "+00:00"))
            c = get(f"/historical/markets/{m0['ticker']}/candlesticks",
                    {"start_ts": int(ot.timestamp()) - 3600, "end_ts": int(ct.timestamp()) + 3600,
                     "period_interval": 60})
            if not c.get("candlesticks"):
                c = get(f"/series/{tk}/markets/{m0['ticker']}/candlesticks",
                        {"start_ts": int(ot.timestamp()) - 3600, "end_ts": int(ct.timestamp()) + 3600,
                         "period_interval": 60})
            cs = c.get("candlesticks") or []
            row.update({"earliest_market": m0["ticker"], "earliest_market_60m_candles": len(cs),
                        "earliest_candle_ts": (dt.datetime.fromtimestamp(cs[0]["end_period_ts"], dt.timezone.utc)
                                               .isoformat() if cs else None)})
        rows.append(row)
        log(f"{tk}: {row.get('n_events')} events {row.get('first_event_date')}..{row.get('last_event_date')} "
            f"candles {row.get('earliest_market_60m_candles')} ({calls} calls)")
    out = {"queried_at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "calls": calls,
           "series": rows}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SERIES_JSON.write_text(json.dumps(out, indent=1) + "\n")
    return out


# --------------------------------------------------------------------------
# 3. analysis (development frames only)
# --------------------------------------------------------------------------
def load_dev() -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    f = pd.read_parquet(assert_not_holdout_path(EVAL_PARQUET))
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    f["as_of_ts"] = pd.to_datetime(f["as_of_ts"])
    span = assert_dev_dates(f, name="dev eval frame")
    c1 = pd.read_parquet(assert_not_holdout_path(CANDLES_PARQUET))
    tspan = assert_dev_timestamps(c1, "available_at_ts", "1-min candles")
    espan = assert_dev_timestamps(c1, "end_period_ts", "1-min candles")
    # candle timestamps are UTC (the 17:00 anchors of 2026-08-20 run to 00:05 UTC on 08-21): also require that
    # every candle belongs to a market whose climate date is a development date
    cd = f.drop_duplicates("market_ticker").set_index("market_ticker")["climate_date"]
    unknown = set(c1["market_ticker"].unique()) - set(cd.index)
    if unknown:
        raise holdout.HoldoutViolation(f"{len(unknown)} candle markets are not development markets")
    assert_dev_dates(pd.DataFrame({"climate_date": cd.loc[c1["market_ticker"].unique()].to_numpy()}),
                     name="1-min candle markets")
    meta = json.loads(assert_not_holdout_path(REGEN_META).read_text())
    meta["guard"] = {"eval_climate_dates": [str(span[0]), str(span[1])],
                     "eval_as_of_ts": [str(f["as_of_ts"].min()), str(f["as_of_ts"].max())],
                     "candles_1m_end_period_ts": [str(espan[0]), str(espan[1])],
                     "candles_1m_available_at_ts": [str(tspan[0]), str(tspan[1])],
                     "dev_end": DEV_END.isoformat(), "dev_data_cutoff_utc": str(DEV_DATA_CUTOFF)}
    return f.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True), c1, meta


def _ci(d: dict) -> dict:
    return {k: v for k, v in d.items() if k != "daily"}


def analyze(B: int = 2000, log=print) -> dict:
    from sports.backtest import dsr, m3_score
    from sports.backtest.arena3 import ENSEMBLE_SPREAD_MODELS, M3_PCOL
    from sports.backtest.arena_score import U
    from sports.backtest.kelly import KellyConfig

    from . import dev_stats as S

    t0 = time.time()
    f, c1, meta = load_dev()
    frozen = json.loads(FROZEN.read_text())
    devj = json.loads(assert_not_holdout_path(DEV_JSON).read_text())
    if devj["dev_end"] != DEV_END.isoformat():
        raise holdout.HoldoutViolation("m3_dev.json is not a development-only result")
    devv = devj["variants"]["fixed_25m"]
    boot = S.DateBoot(f["climate_date"], B)
    res: dict = {"meta": meta, "B": B}
    models = S.TRADE_MODELS
    trials = {"strategy": [], "slices": 0}

    # ---------------- reconciliation with the stored M3 development results ----------------
    ev = S.event_table(f, ("emos_plus",) + models)
    assert_dev_dates(ev, name="event table")
    res["reconcile_bar1"] = {m: {"regen": float(ev[f"ll_{m}"].mean()),
                                 "m3_dev": devv["bar1"]["overall"][m]["log_loss"]} for m in ("market",) + models}
    res["n_event_snapshots"], res["n_market_snapshots"] = int(len(ev)), int(len(f))
    res["n_dates"] = int(f["climate_date"].nunique())

    # ---------------- Q1 ----------------
    res["q1"] = {m: S.q1_bar1(f, ev, boot, m) for m in models}
    for m in models:
        q = res["q1"][m]
        trials["slices"] += sum(len(q[k]) for k in ("city", "hour", "month", "season", "price_bucket", "zone",
                                                    "bracket_type", "side"))
    log(f"Q1 done {time.time() - t0:.0f}s")

    # ---------------- Q2 ----------------
    t, fee = S.trade_setup(f)
    theta = frozen["flat_theta"]["fixed_25m"]
    flat = {}
    for m in models:
        p = f[f"p_{m}"].to_numpy(dtype="float64")
        flat[m] = S.decorate(m3_score.flat_trades(t, p, theta[m], fee), f, p)
    res["reconcile_bar2_flat"] = {m: {"regen_net": float(flat[m]["net1"].sum()), "regen_trades": int(len(flat[m])),
                                      "m3_dev_net": float(devv["bar2"]["models"][m]["flat"][f"{theta[m]:.2f}"]["net_pnl"]),
                                      "m3_dev_trades": devv["bar2"]["models"][m]["flat"][f"{theta[m]:.2f}"]["n_trades"]}
                                  for m in models}
    res["q2_waterfall"] = {m: S.waterfall(flat[m], boot) for m in models}
    st = flat["hybrid_stack"]
    res["q2_reliability"] = {"hybrid_stack": S.reliability(f, "p_hybrid_stack", boot),
                             "market": S.reliability(f, "p_market", boot)}
    res["q2_calibration"] = S.calibration_fits(f, models, boot, B=min(B, 300))
    res["q2_pit"] = S.pit_table(f, models)
    tb: dict = {}
    for m in models:
        tr = flat[m]
        tb[m] = {"edge": S.bucket_rows(tr, S.edge_bucket(tr["edge_fill"].to_numpy()), S.EDGE_ORDER, boot),
                 "fill_price": S.bucket_rows(tr, S.price_bucket(tr["fill"].to_numpy()), S.PRICE_ORDER, boot),
                 "zone": S.bucket_rows(tr, S.zone(tr["p_market_row"].to_numpy()), S.ZONE_ORDER, boot),
                 "side": S.bucket_rows(tr, np.where(tr["side"] == 1, "YES", "NO"), ["YES", "NO"], boot)}
    tb["hybrid_stack"]["hour"] = S.bucket_rows(st, st["local_hour"].astype(str).to_numpy(), ["6", "10", "14", "17"], boot)
    tb["hybrid_stack"]["city"] = S.bucket_rows(st, st["station_id"].to_numpy(), sorted(st["station_id"].unique()), boot)
    mon = pd.to_datetime(st["climate_date"]).dt.strftime("%Y-%m").to_numpy()
    tb["hybrid_stack"]["month"] = S.bucket_rows(st, mon, sorted(set(mon)), boot)
    trials["slices"] += sum(len(v) for m in tb for v in tb[m].values())
    res["q2_trade_buckets"] = tb
    log(f"Q2 done {time.time() - t0:.0f}s")

    # ---------------- Q3 ----------------
    spread = [M3_PCOL[m] for m in ENSEMBLE_SPREAD_MODELS]
    kcfg = KellyConfig(**frozen["kelly"])
    codes = pd.factorize((f["event_ticker"].astype(str) + "@" + f["as_of_ts"].astype(str)).to_numpy())[0]
    var = f[spread].to_numpy(dtype="float64").var(axis=1, ddof=0)
    pm = f["p_market"].to_numpy(dtype="float64")
    bid, ask = f["yes_bid"].to_numpy(dtype="float64"), f["yes_ask"].to_numpy(dtype="float64")
    fresh = t["fresh"].to_numpy()
    q3: dict = {}
    for m in models:
        p = f[f"p_{m}"].to_numpy(dtype="float64")
        e2 = np.bincount(codes, weights=(p - pm) ** 2)
        V = np.bincount(codes, weights=np.nan_to_num(var))
        s = e2 / np.maximum(e2 + V, 1e-18)
        best_edge = np.where(fresh, np.maximum(np.where(ask < 1, p - ask, -1), np.where(bid > 0, bid - p, -1)), np.nan)
        ktr, kd = m3_score.kelly_trades(f, t, f"p_{m}", spread, kcfg, fee)
        k = S.decorate(ktr, f, p)
        k0tr, _ = m3_score.kelly_trades(f, t, f"p_{m}", [], kcfg, fee)
        k0 = S.decorate(k0tr, f, p)
        trials["strategy"].append(f"{m} Kelly without Baker-McHale shrink")
        C = k["contracts"].to_numpy(dtype="float64")
        per_ev = pd.Series(C).groupby(codes[k["row"].to_numpy()]).sum().sort_values(ascending=False)
        top = int(np.ceil(0.1 * len(per_ev)))
        kz = S.zone(k["p_market_row"].to_numpy())
        q3[m] = {
            "mean_abs_dev": float(np.nanmean(np.abs(p - pm))),
            "rms_logit_dev": float(np.sqrt(np.nanmean((S.logit(p) - S.logit(pm)) ** 2))),
            "rms_logit_dev_middle": float(np.sqrt(np.nanmean(((S.logit(p) - S.logit(pm)) ** 2)[(pm >= .2) & (pm <= .8)]))),
            "share_edge_ge_002": float(np.nanmean(best_edge >= 0.02)), "share_edge_ge_005": float(np.nanmean(best_edge >= 0.05)),
            "share_edge_ge_010": float(np.nanmean(best_edge >= 0.10)),
            "shrink_median": float(np.median(s)), "shrink_mean": float(np.mean(s)),
            "shrink_q25": float(np.percentile(s, 25)), "shrink_q75": float(np.percentile(s, 75)),
            "flat": _ci(S.strat_summary(flat[m], boot)),
            "kelly": _ci(S.strat_summary(k, boot)), "kelly_diag": kd,
            "kelly_m3_dev_net": float(devv["bar2"]["models"][m]["kelly"]["net_pnl"]),
            "kelly_no_shrink": _ci(S.strat_summary(k0, boot)),
            "kelly_no_share_contracts": float(C[k["side"].to_numpy() == -1].sum() / C.sum()),
            "kelly_top10pct_event_share": float(per_ev.iloc[:top].sum() / C.sum()),
            "kelly_contracts_per_sized_event": float(per_ev.mean()),
            "kelly_by_zone": {z: {"contracts": float(C[kz == z].sum()), "net": float((k["net1"] * C)[kz == z].sum())}
                              for z in S.ZONE_ORDER},
            "flat_by_zone": {r["slice"]: {"n": r["n_trades"], "net": r.get("net")} for r in tb[m]["zone"]},
        }
    res["q3"] = q3
    res["q3_stack_weights"] = meta.get("stack_weights", [])[-1:] if meta.get("stack_weights") else []
    log(f"Q3 done {time.time() - t0:.0f}s")

    # ---------------- Q4 ----------------
    rules = []
    for m in ("hybrid_stack", "hurdle_bqn", "mlx_dist_net"):
        p = f[f"p_{m}"].to_numpy(dtype="float64")
        for thr in (0.0, 0.01, 0.02, 0.03):
            tr = S.decorate(S.fee_aware_trades(t, p, thr, fee), f, p)
            rules.append({"model": m, "rule": f"EV_net > {thr:.2f}", **S.strat_summary(tr, boot)})
            trials["strategy"].append(f"{m} EV_net > {thr:.2f}")
    p = f["p_hybrid_stack"].to_numpy(dtype="float64")
    tr = S.decorate(S.fee_aware_trades(t, p, 0.01, fee, price_band=(0.10, 0.90)), f, p)
    rules.append({"model": "hybrid_stack", "rule": "EV_net > 0.01, fill 10-90c", **S.strat_summary(tr, boot)})
    trials["strategy"].append("hybrid_stack EV_net > 0.01 with fill in [0.10, 0.90]")
    for m in models:  # reference rows (already counted in Milestone 3)
        rules.append({"model": m, "rule": f"M3 flat edge >= {theta[m]:.2f} (reference)",
                      **S.strat_summary(flat[m], boot)})
    # maker
    c1["end_period_ts"] = pd.to_datetime(c1["end_period_ts"])
    cov_month = (c1.assign(m=c1["end_period_ts"].dt.strftime("%Y-%m")).groupby("m")["market_ticker"].nunique())
    maker = []
    for m, th in (("hybrid_stack", 0.02), ("hybrid_stack", 0.05), ("hurdle_bqn", 0.02)):
        p = f[f"p_{m}"].to_numpy(dtype="float64")
        o = S.maker_orders(f, p, th)
        mf = S.maker_fills(o, c1)
        filled = mf[mf["filled"]].copy()
        filled["net1"] = filled["payoff"] - filled["fill"]
        allf = mf.copy()
        maker.append({
            "model": m, "theta": th, "orders": int(len(mf)), "fills": int(len(filled)),
            "fill_rate": float(len(filled) / max(len(mf), 1)), "touch_rate": float(mf["touched"].mean()),
            "fills_without_cancel_window": int(mf["filled_no_cancel"].sum()),
            "orders_with_candles": float((mf["n_candles"] > 0).mean()),
            "orders_with_trade_prints": float((mf["n_trade_minutes"] > 0).mean()),
            "filled": _ci(S.strat_summary(filled, boot)),
            "always_filled": _ci(S.strat_summary(allf, boot)),
            "realized_edge_filled": float((filled["payoff"] - filled["fill"]).mean()) if len(filled) else None,
            "realized_edge_all_posted": float((mf["payoff"] - mf["fill"]).mean()),
            "predicted_edge_filled": float((filled["q"] - filled["fill"]).mean()) if len(filled) else None,
            "predicted_edge_all_posted": float((mf["q"] - mf["fill"]).mean()),
            "mid_move_our_side_filled": float(np.nanmean(mf.loc[mf["filled"], "mid_move_our_side"])) if len(filled) else None,
            "mid_move_our_side_unfilled": float(np.nanmean(mf.loc[~mf["filled"], "mid_move_our_side"])),
            "filled_by_side": {s: int((filled["side"] == v).sum()) for s, v in (("YES", 1), ("NO", -1))},
        })
        trials["strategy"] += [f"maker {m} theta {th:.2f} strict trade-through",
                               f"maker {m} theta {th:.2f} always-filled bound"]
    res["q4_rules"] = rules
    res["q4_maker"] = maker
    res["q4_candle_coverage_markets_by_month"] = {k: int(v) for k, v in cov_month.items()}
    # deflated Sharpe on development (in-sample to this diagnosis: a screening number, not validation)
    n_prior = 1265
    n_new = len(trials["strategy"])
    T = res["n_dates"]
    dsr_rows = []
    for r in rules:
        if r.get("daily") is None:
            continue
        d1 = dsr.deflated_sharpe(r["daily"], n_prior + n_new, float(frozen["dev_sharpe_var"]))
        d0 = dsr.deflated_sharpe(r["daily"], n_prior + n_new, 1.0 / (T - 1))
        r["psr0"], r["dsr_cross_var"], r["dsr_null_var"] = d1["psr_vs_0"], d1["dsr"], d0["dsr"]
        r["sr0_cross_var"], r["sr0_null_var"] = d1["sr0_expected_max"], d0["sr0_expected_max"]
        dsr_rows.append(r)
    for r in rules:
        r.pop("daily", None)
    res["trials"] = {"new_strategy_rules": n_new, "strategy_list": trials["strategy"],
                     "descriptive_slices": trials["slices"], "prior_trials": n_prior,
                     "cumulative_strategy_trials": n_prior + n_new}
    log(f"Q4 done {time.time() - t0:.0f}s")

    # ---------------- Q6 inputs: deflated-Sharpe benchmark and power (development numbers only) ----------
    from scipy.stats import norm

    srs = np.array([x["sharpe_daily"] for x in devj["trials"]])
    srs_ex = np.array([x["sharpe_daily"] for x in devj["trials"] if x["model"] != "emos_plus"])
    v_all, v_ex = float(np.var(srs, ddof=1)), float(np.var(srs_ex, ddof=1))
    best = max([r["sharpe_daily"] for r in rules] + [x["filled"]["sharpe_daily"] for x in maker]
               + [q3[m]["kelly_no_shrink"]["sharpe_daily"] for m in models])
    power = []
    cand = [("hybrid_stack taker flat theta 0.02 (M3 primary)", q3["hybrid_stack"]["flat"]["sharpe_daily"]),
            ("hybrid_stack maker theta 0.02 strict fills", maker[0]["filled"]["sharpe_daily"]),
            ("hurdle_bqn maker theta 0.02 strict fills", maker[2]["filled"]["sharpe_daily"])]
    for name, sr in cand:
        for scale in (1.0, 0.5):
            s_ = sr * scale
            power.append({"strategy": name, "edge_scale": scale, "daily_sharpe": s_,
                          "days_for_psr0_95": float(1 + (1.645 / s_) ** 2) if s_ > 0 else None,
                          "p_ci_above_0_in_120_days": float(norm.cdf(s_ * math.sqrt(120) - 1.96)),
                          "days_for_dsr_null_var_95_N1289": None})
        # days so that SR exceeds the null-variance SR0 (which itself shrinks with T) by 1.645 / sqrt(T - 1)
        for T in range(30, 5001):
            sr0 = dsr.expected_max_sharpe(n_prior + n_new, 1.0 / (T - 1))
            if (sr - sr0) * math.sqrt(T - 1) >= 1.645:
                power[-2]["days_for_dsr_null_var_95_N1289"] = T
                break
    res["q6"] = {"dev_trials": int(len(srs)), "trial_sharpe_var_all": v_all, "trial_sharpe_var_excl_emos": v_ex,
                 "sr0_N1265_var_all": dsr.expected_max_sharpe(n_prior, v_all),
                 "sr0_N1265_var_excl_emos": dsr.expected_max_sharpe(n_prior, v_ex),
                 "max_m3_dev_trial_sharpe": float(srs.max()), "max_sharpe_this_diagnosis": float(best),
                 "power": power}

    # ---------------- Q5 ----------------
    if SERIES_JSON.exists():
        res["q5"] = json.loads(SERIES_JSON.read_text())
    res["seconds"] = round(time.time() - t0, 1)
    RESULT_JSON.write_text(json.dumps(res, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
                           + "\n")
    return res


def report(B: int = 2000, out: Path = REPORT_MD, log=print) -> dict:
    from .dev_report import render

    res = analyze(B=B, log=log)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(res))
    g = res["meta"]["guard"]
    log(f"report -> {out}; climate dates {g['eval_climate_dates'][0]}..{g['eval_climate_dates'][1]} "
        f"(asserted <= {DEV_END}); 1-min candles up to {g['candles_1m_end_period_ts'][1]} "
        f"(asserted <= {DEV_DATA_CUTOFF})")
    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m sports.analysis.m3_dev_diagnosis", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("regen", help="regenerate development out-of-fold predictions (fixed clock, 25 min)")
    g.add_argument("--db", default="data/sports.duckdb")
    g.add_argument("--workers", type=int, default=3)
    sub.add_parser("series", help="read-only Kalshi series coverage (KXHIGH* / KXLOW*)")
    r = sub.add_parser("report", help="every diagnostic table -> reports/m3-dev-diagnosis.md")
    r.add_argument("--bootstrap", type=int, default=2000)
    r.add_argument("--out", default=str(REPORT_MD))
    a = p.parse_args(argv)
    log = lambda *x: print(*x, flush=True)  # noqa: E731
    if a.cmd == "regen":
        assert_not_holdout_path(a.db)
        regen(a.db, workers=a.workers, log=log)
    elif a.cmd == "series":
        series_coverage(log=log)
    else:
        report(B=a.bootstrap, out=Path(a.out), log=log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
