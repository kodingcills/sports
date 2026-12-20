"""Score the one-shot 17-city spatial OOS test exactly once and append the ledger entry.

    python -m sports.spatial17.score --out reports/spatial-oos-17-cities.json

Pre-registration: ``research/specs/oos_17_cities_spec.md`` / ``configs/spatial_oos_17_cities_frozen.json``.

Verdict: PASS iff B1 (pooled event delta log-loss vs the market microprice, CI upper < 0), B2 (flat 1-contract
taker net P&L CI lower > 0 and ROI > 0), B3 (d1 + Component A maker net P&L CI lower > 0 and worst event loss <=
$3.00) and the leakage gate L all pass. B4 (regimes), B5 (zero-weather mid + Component A ablation) and B6 (time of
day) are pre-registered decompositions whose hypotheses are reported CONFIRMED / NOT CONFIRMED; they never change
the verdict. Every interval comes from one circular moving-block bootstrap over the ordered scored climate dates
(block 7, B = 2,000, seed 20261220).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

from sports.analysis import dev_stats as S
from sports.backtest import dsr
from sports.candidate.frames import sha256
from sports.candidate.run import event_table
from sports.spatial import unlock
from sports.v11 import score as v11score
from sports.v2 import backtest as bt
from sports.v2.config import V2Config

from . import config as C
from .run import G1_CUTOFFS, assert_unscored, ledger_record

PRIMARY = "d1_A"
ANCHORS = (6, 10, 14)
CAP = 3.00
TRIALS_BEFORE = 1370
MAKER_ROWS = (  # name, components, books, role
    ("d1_A", "A", "city", "PRIMARY maker (B3): d1 + Component A, one book per city"),
    ("mid_A", "A", "city", "B5 dummy: zero-weather mid + Component A, one book per city"),
    ("d1_maker", "", "city", "secondary: d1 simple maker (M3 join-the-touch rule)"),
    ("d1_A_shared12", "A", "shared", "secondary: d1 + Component A, all 17 cities in one book, literal $12.00 date cap"),
)


class CircDateBoot(S.DateBoot):
    """``dev_stats.DateBoot`` interface over the v2 circular moving-block index matrix (same draws as ``bb``)."""

    def __init__(self, bb: bt.BlockBoot):
        self.u = np.array([str(d) for d in bb.u])
        self.pos = {d: i for i, d in enumerate(self.u)}
        self.W = np.stack([np.bincount(r, minlength=bb.D) for r in bb.IDX]).astype("float64")
        self.B = bb.B


# ---------------------------------------------------------------- inputs
def load_inputs(spec: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    pred = json.loads((C.OOS_LOGS / "predict.json").read_text())
    if sha256(C.OOS_EVAL) != pred["eval_sha256"]:
        raise RuntimeError("evaluation frame changed since predict")
    f = pd.read_parquet(C.OOS_EVAL)
    f["climate_date"] = pd.to_datetime(f["climate_date"]).dt.date
    f["as_of_ts"] = pd.to_datetime(f["as_of_ts"])
    f = f.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
    if f["climate_date"].min() < C.SCORE_START or f["climate_date"].max() > C.SCORE_END:
        raise RuntimeError("evaluation frame outside the scored window")
    if set(f["station_id"]) - set(C.STATIONS):
        raise RuntimeError("evaluation frame holds a non-OOS station")
    f["city"] = series_of(f["event_ticker"])
    f["regime"] = f["station_id"].map(lambda s: C.regime_of(s, spec))
    c1 = pd.read_parquet(C.OOS_CANDLES)
    c1 = c1[c1["market_ticker"].isin(set(f["market_ticker"]))].copy()
    c1["end_period_ts"] = pd.to_datetime(c1["end_period_ts"])
    info = {"eval_sha256": pred["eval_sha256"], "pred_sha256": pred["pred_sha256"], "candles": int(len(c1)),
            "candles_sha256": sha256(C.OOS_CANDLES), "coverage": pred["coverage"],
            "two_fits_bit_identical": pred["two_fits_bit_identical"], "artifact": pred["artifact"]}
    return f, c1, info


def series_of(ev) -> np.ndarray:
    return np.array([str(t).split("-", 1)[0] for t in ev])


def dummy_frame(f: pd.DataFrame) -> pd.DataFrame:
    """Zero-weather probabilities: the bracket mid where the book is two-sided and fresh, else the market
    microprice (the simulator normalises the vector, exactly as it does the model's)."""
    g = f.copy()
    q = g["two_sided"].fillna(False).to_numpy(dtype=bool) & g["quote_fresh"].fillna(False).to_numpy(dtype=bool)
    mid = (g["yes_bid"].to_numpy(dtype="float64") + g["yes_ask"].to_numpy(dtype="float64")) / 2.0
    g["p_hybrid_stack"] = np.where(q & np.isfinite(mid), mid, g["p_market"].to_numpy(dtype="float64"))
    return g


# ---------------------------------------------------------------- statistics
def ratio_ci(num: np.ndarray, den: np.ndarray, bb: bt.BlockBoot, scale: float = 1.0) -> dict:
    with np.errstate(invalid="ignore", divide="ignore"):
        est = scale * num.sum() / den.sum() if den.sum() else None
        return bt._ci(est, scale * bb.reps_sum(num) / bb.reps_sum(den))


def ll_ci(d: np.ndarray, dates, bb: bt.BlockBoot) -> dict:
    """Mean of per-event values with the circular block bootstrap (ratio of per-date sums)."""
    if len(d) == 0:
        return {"est": None, "lo": None, "hi": None, "n": 0}
    num, cnt = bb.per_date(d, dates), bb.per_date(np.ones(len(d)), dates)
    out = ratio_ci(num, cnt, bb)
    with np.errstate(invalid="ignore", divide="ignore"):
        reps = bb.reps_sum(num) / bb.reps_sum(cnt)
    out["n"] = int(len(d))
    out["p_ge_0"] = float(np.mean(reps[np.isfinite(reps)] >= 0))
    return out


def ll_diff_ci(d: np.ndarray, dates, a: np.ndarray, b: np.ndarray, bb: bt.BlockBoot) -> dict:
    """Mean over subset ``a`` minus mean over subset ``b`` (same date draws)."""
    na, ca = bb.per_date(d[a], dates[a]), bb.per_date(np.ones(a.sum()), dates[a])
    nb, cb = bb.per_date(d[b], dates[b]), bb.per_date(np.ones(b.sum()), dates[b])
    with np.errstate(invalid="ignore", divide="ignore"):
        est = na.sum() / ca.sum() - nb.sum() / cb.sum()
        reps = bb.reps_sum(na) / bb.reps_sum(ca) - bb.reps_sum(nb) / bb.reps_sum(cb)
    out = bt._ci(est, reps)
    out["p_le_0"] = float(np.mean(reps[np.isfinite(reps)] <= 0))
    return out


def maker_arrays(o: pd.DataFrame, bb: bt.BlockBoot) -> dict:
    arr = bt.strategy_arrays(o, bb, bt.event_worst_case(o) if len(o) else pd.Series(dtype=float))
    oo = o[~o["gated"]]
    fl = oo[oo["filled"]]
    arr["stake"] = bb.per_date(fl["cost"].to_numpy(dtype="float64") * fl["contracts"].to_numpy(dtype="float64"),
                               fl["climate_date"])
    return arr


def maker_metrics(arr: dict, bb: bt.BlockBoot) -> dict:
    m = bt.metrics({k: v for k, v in arr.items() if k != "stake"}, bb)
    m["stake"] = float(arr["stake"].sum())
    m["roi"] = ratio_ci(arr["pnl"], arr["stake"], bb)
    m["peak_stake_per_date"] = float(arr["stake"].max()) if len(arr["stake"]) else 0.0
    m["active_dates"] = int((arr["stake"] > 0).sum())
    return m


def taker_trades(f: pd.DataFrame, cb: CircDateBoot, hours) -> pd.DataFrame:
    """Per-trade frame of the flat taker. ``v11score.taker`` filters ``f`` to ``hours`` and re-indexes it before it
    builds the trades, so ``tr["row"]`` indexes that filtered frame, never ``f`` itself (the scored run at dee34b8
    indexed ``f`` and misattributed the 06 / 10 / 14 trades' dates / cities / anchors; see the erratum)."""
    _, tr = v11score.taker(f, "p_hybrid_stack", cb, hours)
    sub = f if hours is None else f[f["local_hour"].astype(int).isin(hours)].reset_index(drop=True)
    row = tr["row"].to_numpy()
    if not np.array_equal(sub["snapshot_id"].to_numpy()[row], tr["snapshot_id"].to_numpy()):
        raise RuntimeError("taker trades are not aligned with their frame")
    out = pd.DataFrame({
        "climate_date": sub["climate_date"].to_numpy()[row], "city": sub["city"].to_numpy()[row],
        "regime": sub["regime"].to_numpy()[row], "local_hour": sub["local_hour"].to_numpy()[row],
        "side": tr["side"].to_numpy(), "contracts": tr["contracts"].to_numpy(dtype="float64"),
        "fill": tr["fill"].to_numpy(dtype="float64"), "fee": tr["fee"].to_numpy(dtype="float64"),
        "payoff": tr["payoff"].to_numpy(dtype="float64"), "net1": tr["net1"].to_numpy(dtype="float64"),
        "mid_side": tr["mid_side"].to_numpy(dtype="float64"), "zone": S.zone(tr["p_market_row"].to_numpy())})
    return out


def taker_metrics(t: pd.DataFrame, bb: bt.BlockBoot, mask=None) -> dict:
    g = t if mask is None else t[mask]
    C_ = g["contracts"].to_numpy()
    pnl = bb.per_date(g["net1"].to_numpy() * C_, g["climate_date"])
    stake = bb.per_date((g["fill"].to_numpy() + g["fee"].to_numpy()) * C_, g["climate_date"])
    fees = bb.per_date(g["fee"].to_numpy() * C_, g["climate_date"])
    half = bb.per_date((g["fill"].to_numpy() - g["mid_side"].to_numpy()) * C_, g["climate_date"])
    gross_mid = bb.per_date((g["payoff"].to_numpy() - g["mid_side"].to_numpy()) * C_, g["climate_date"])
    n = bb.per_date(C_, g["climate_date"])
    X = pnl[bb.IDX]
    return {"trades": int(len(g)), "contracts": int(C_.sum()), "pnl": bt._ci(float(pnl.sum()), bb.reps_sum(pnl)),
            "stake": float(stake.sum()), "fees": float(fees.sum()), "half_spread_paid": float(half.sum()),
            "gross_vs_mid": bt._ci(float(gross_mid.sum()), bb.reps_sum(gross_mid)),
            "roi": ratio_ci(pnl, stake, bb), "net_c_per_contract": ratio_ci(pnl, n, bb, 100.0),
            "win_rate": float(g["payoff"].mean()) if len(g) else None,
            "sharpe_daily": bt._ci(bt._sharpe_rows(pnl[None, :])[0], bt._sharpe_rows(X)),
            "max_drawdown": bt._ci(bt._maxdd_rows(pnl[None, :])[0], bt._maxdd_rows(X)),
            "peak_stake_per_date": float(stake.max()) if len(stake) else 0.0}


# ---------------------------------------------------------------- driver
def simulate_books(f: pd.DataFrame, ex: pd.DataFrame, comps: str, books: str, cfg: V2Config) -> pd.DataFrame:
    if books == "shared":
        o = bt.simulate(f, ex, ex, comps, cfg, {})
    else:  # one book per city: the date cap sees only that city's (single) event
        o = pd.concat([bt.simulate(f[f["city"] == c], ex, ex, comps, cfg, {}) for c in sorted(set(f["city"]))],
                      ignore_index=True)
    o["city"] = series_of(o["event_ticker"])
    spec = C.frozen()
    reg = {c: C.regime_of(s, spec) for c, s in C.SERIES_STATION.items()}
    o["regime"] = o["city"].map(reg)
    return o


def verdict(b1: dict, taker: dict, maker: dict, gate: dict) -> dict:
    wc = maker.get("worst_event_loss") or {"est": 0.0}
    roi = taker["roi"]["est"]
    crit = [
        {"id": "B1_log_loss", "rule": "pooled event delta log-loss (d1 hybrid stack - market microprice) 95% CI upper < 0",
         "value": b1, "pass": b1["hi"] is not None and b1["hi"] < 0},
        {"id": "B2_taker", "rule": "flat 1-contract taker (06/10/14, half-spread + whole-cent fees paid) net P&L 95% CI "
                                   "lower > 0 and ROI > 0",
         "value": {"pnl": taker["pnl"], "roi": taker["roi"]},
         "pass": taker["pnl"]["lo"] is not None and taker["pnl"]["lo"] > 0 and roi is not None and roi > 0},
        {"id": "B3_maker", "rule": "d1 + Component A (per-city books, 06/10/14) net P&L 95% CI lower > 0 and worst-case "
                                   "event loss <= $3.00",
         "value": {"pnl": maker["pnl"], "worst_event_loss": wc},
         "pass": maker["pnl"]["lo"] is not None and maker["pnl"]["lo"] > 0 and (wc["est"] or 0.0) <= CAP + 1e-9},
        {"id": "L_leakage", "rule": "artifact provenance, OOS-only store, two-fit determinism, G1 at both cutoffs with "
                                    "both planted leaks caught", "value": gate, "pass": bool(gate["passed"])},
    ]
    return {"criteria": crit, "all_pass": all(c["pass"] for c in crit)}


def leakage_gate(info: dict) -> dict:
    runs = {}
    for c in G1_CUTOFFS:
        p = C.OOS_LOGS / f"g1_{pd.Timestamp(c):%Y%m%dT%H%M}.json"
        runs[c] = json.loads(p.read_text()) if p.exists() else {}
    art = info["artifact"]
    checks = {
        "artifact_sha256_frozen": art["sha256"] == C.frozen()["candidate"]["probabilities"]["artifact_sha256"],
        "artifact_train_stations_dev_only": sorted(art["train_stations"]) == sorted(C.DEV_STATIONS),
        "artifact_train_end_le_2026_08_19": art["train_max_climate_date"] <= str(C.TRAIN_END_MAX),
        "two_fits_bit_identical": bool(info["two_fits_bit_identical"]),
        "g1_main_both_cutoffs": all(bool(r.get("trials")) and r.get("passed") is not None for r in runs.values()),
        "g1_planted_leaks_caught": all(r.get("planted_leak_controls") and
                                       all(v["caught"] for v in r["planted_leak_controls"].values())
                                       for r in runs.values()),
    }
    return {"passed": all(checks.values()), "checks": checks,
            "g1": {c: {k: r.get(k) for k in ("cutoff", "digest", "trials", "rows", "event_snapshots", "stations",
                                             "anchors_at_cutoff", "future_rows", "planted_leak_controls", "seconds")}
                   for c, r in runs.items()}}


def run(out_path: Path, B: int = 2000, log=print) -> dict:
    assert_unscored()
    spec = C.frozen()
    t0 = time.time()
    f, c1, info = load_inputs(spec)
    gate = leakage_gate(info)
    dates = sorted(set(f["climate_date"]))
    bb = bt.BlockBoot(dates, B=B, block=7, seed=bt.SEED)
    cb = CircDateBoot(bb)
    cfg = V2Config()
    amm = dataclasses.asdict(cfg.amm)
    frozen_amm = spec["candidate"]["execution"]["amm"]
    a_cfg = dataclasses.asdict(bt.amm_config(frozenset("A"), cfg.amm, {}))
    for k, v in frozen_amm.items():
        if k == "portfolio_cap_cents":
            assert a_cfg["max_event_loss_cents"] * 4 == v  # amm.fits_caps: portfolio cap None -> 4 x event cap
        elif a_cfg[k] != v:
            raise RuntimeError(f"Component A {k} = {a_cfg[k]} != frozen {v}")
    ex = bt.fill_extremes(f, c1, None, None, cfg.window_min)
    cities = sorted(set(f["city"]))
    regimes = {"Coastal": spec["regimes"]["Coastal"], "Inland": spec["regimes"]["Inland"],
               "Mountain": spec["regimes"]["Mountain"], "Pacific_coastal": spec["regimes"]["Pacific_coastal_subgroup"],
               "Atlantic_Gulf_coastal": spec["regimes"]["Atlantic_Gulf_coastal_subgroup"]}
    city_of_station = {v: k for k, v in C.SERIES_STATION.items()}
    reg_cities = {r: [city_of_station[s] for s in st] for r, st in regimes.items()}
    log(f"eval frame {len(f)} rows, {f.drop_duplicates(['event_ticker', 'as_of_ts']).shape[0]} event snapshots, "
        f"{len(dates)} dates {dates[0]}..{dates[-1]}, {len(cities)} cities; candles {len(c1)} "
        f"(M3 pull set {ex.attrs['pulled_candles']}); gate {gate['checks']}")
    res: dict = {"spec_sha256": {"json": unlock.config_sha256(C.CONFIG_PATH), "md": unlock.config_sha256(C.SPEC_PATH)},
                 "makers": {}, "maker_per_city": {}, "maker_per_regime": {}, "maker_per_anchor": {}, "zones": {},
                 "paired": {}, "paired_per_regime": {}, "paired_per_anchor": {}}

    # ---- makers
    orders, arrays = {}, {}
    fd = dummy_frame(f)
    for name, comps, books, role in MAKER_ROWS:
        src = fd if name == "mid_A" else f
        o = simulate_books(src, ex, comps, books, cfg)
        orders[name] = o
        arrays[name] = maker_arrays(o, bb)
        m = maker_metrics(arrays[name], bb)
        m.update({"components": comps or "none", "books": books, "role": role})
        res["makers"][name] = m
        res["zones"][name] = bt.zone_breakdown(o)
        res["maker_per_city"][name] = {c: maker_metrics(maker_arrays(o[o["city"] == c], bb), bb) for c in cities}
        res["maker_per_regime"][name] = {r: maker_metrics(maker_arrays(o[o["city"].isin(cs)], bb), bb)
                                         for r, cs in reg_cities.items()}
        res["maker_per_anchor"][name] = {f"{h:02d}:00": maker_metrics(maker_arrays(o[o["local_hour"] == h], bb), bb)
                                         for h in ANCHORS}
        log(f"{name:14s} pnl {m['pnl']['est']:+8.2f} [{m['pnl']['lo']:+.2f}, {m['pnl']['hi']:+.2f}] fills "
            f"{m['fills']}/{m['orders']} net {m['net_c_per_fill']['est']:+.2f}c AS {m['adverse_c_per_fill']['est']:+.2f}c "
            f"stake ${m['stake']:.2f} roi {m['roi']['est']} wc {m.get('worst_event_loss', {}).get('est')}")
    for a, b in (("d1_A", "mid_A"), ("d1_A", "d1_maker"), ("d1_A", "d1_A_shared12")):
        res["paired"][f"{a} - {b}"] = bt.paired(arrays[a], arrays[b], bb)
    res["paired_per_regime"]["d1_A - mid_A"] = {
        r: bt.paired(maker_arrays(orders["d1_A"][orders["d1_A"]["city"].isin(cs)], bb),
                     maker_arrays(orders["mid_A"][orders["mid_A"]["city"].isin(cs)], bb), bb)
        for r, cs in reg_cities.items()}
    res["paired_per_city"] = {"d1_A - mid_A": {
        c: bt.paired(maker_arrays(orders["d1_A"][orders["d1_A"]["city"] == c], bb),
                     maker_arrays(orders["mid_A"][orders["mid_A"]["city"] == c], bb), bb) for c in cities}}
    per_h = {h: maker_arrays(orders["d1_A"][orders["d1_A"]["local_hour"] == h], bb) for h in ANCHORS}
    res["paired_per_anchor"] = {"14:00 - 06:00": bt.paired(per_h[14], per_h[6], bb),
                                "14:00 - 10:00": bt.paired(per_h[14], per_h[10], bb),
                                "10:00 - 06:00": bt.paired(per_h[10], per_h[6], bb)}
    res["paired_per_anchor_d1A_minus_midA"] = {
        f"{h:02d}:00": bt.paired(per_h[h], maker_arrays(orders["mid_A"][orders["mid_A"]["local_hour"] == h], bb), bb)
        for h in ANCHORS}

    # ---- taker
    tk = taker_trades(f, cb, bt.EX17)
    tk_all = taker_trades(f, cb, None)
    res["taker"] = {"ex17": taker_metrics(tk, bb), "all_anchors": taker_metrics(tk_all, bb),
                    "per_city": {c: taker_metrics(tk, bb, (tk["city"] == c).to_numpy()) for c in cities},
                    "per_regime": {r: taker_metrics(tk, bb, tk["city"].isin(cs).to_numpy()) for r, cs in reg_cities.items()},
                    "per_anchor": {f"{h:02d}:00": taker_metrics(tk, bb, (tk["local_hour"] == h).to_numpy()) for h in ANCHORS},
                    "middle_zone": taker_metrics(tk, bb, (tk["zone"] == v11score.MIDDLE))}
    t = res["taker"]["ex17"]
    log(f"taker ex17 pnl {t['pnl']['est']:+.2f} [{t['pnl']['lo']:+.2f}, {t['pnl']['hi']:+.2f}] trades {t['trades']} "
        f"stake ${t['stake']:.2f} roi {t['roi']['est']}")

    # ---- Bar 1
    ev = event_table(f)
    ev["station"] = ev["city"].map(C.SERIES_STATION)
    d = (ev["ll"] - ev["ll_mkt"]).to_numpy()
    dts = ev["climate_date"].to_numpy()
    b1 = ll_ci(d, dts, bb)
    p1: dict = {"event_dll_vs_market": b1, "model_ll": float(ev["ll"].mean()), "market_ll": float(ev["ll_mkt"].mean()),
                "per_city": {c: ll_ci(d[(ev["city"] == c).to_numpy()], dts[(ev["city"] == c).to_numpy()], bb)
                             for c in cities},
                "per_regime": {r: ll_ci(d[ev["city"].isin(cs).to_numpy()], dts[ev["city"].isin(cs).to_numpy()], bb)
                               for r, cs in reg_cities.items()},
                "per_anchor": {f"{h:02d}:00": ll_ci(d[(ev["local_hour"] == h).to_numpy()],
                                                    dts[(ev["local_hour"] == h).to_numpy()], bb) for h in (6, 10, 14, 17)},
                "per_city_dates": ev.groupby("city")["climate_date"].nunique().to_dict(),
                "per_city_event_snapshots": ev.groupby("city").size().to_dict()}
    co = ev["city"].isin(reg_cities["Coastal"]).to_numpy()
    inl = ev["city"].isin(reg_cities["Inland"]).to_numpy()
    pac = ev["city"].isin(reg_cities["Pacific_coastal"]).to_numpy()
    p1["coastal_minus_inland"] = ll_diff_ci(d, dts, co, inl, bb)
    p1["pacific_minus_other_coastal"] = ll_diff_ci(d, dts, pac, co & ~pac, bb)
    y = f["y"].to_numpy(dtype="float64")
    pm = f["p_market"].to_numpy(dtype="float64")
    dbm = S.bin_ll(f["p_hybrid_stack"].to_numpy(dtype="float64"), y) - S.bin_ll(pm, y)
    mid = S.zone(pm) == v11score.MIDDLE
    p1["middle_zone_per_market_dll"] = ll_ci(dbm[mid], f["climate_date"].to_numpy()[mid], bb)
    cal = v11score.bar1(f, "p_hybrid_stack", cb, 300)
    calm = v11score.bar1(f, "p_market", cb, 300)
    p1["calibration"] = {"d1": {k: cal[k] for k in cal if k.startswith("slope|")},
                         "market": {k: calm[k] for k in calm if k.startswith("slope|")}}
    p1["base_model_event_ll"] = {m: float(v11score.event_ll(f, f"p_{m}").mean())
                                 for m in ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net",
                                           "hurdle_bqn", "hybrid_stack", "market")}
    res["bar1"] = p1
    log(f"B1 event dLL {b1['est']:+.4f} [{b1['lo']:+.4f}, {b1['hi']:+.4f}]")

    # ---- verdict and pre-registered hypotheses
    prim = res["makers"][PRIMARY]
    res["verdict"] = verdict(b1, res["taker"]["ex17"], prim, gate)
    ca = res["paired_per_anchor"]
    res["hypotheses"] = {
        "H4_coastal_weakness_systematic": {
            "rule": "Coastal - Inland event delta LL 95% CI lower > 0", "value": p1["coastal_minus_inland"],
            "confirmed": (p1["coastal_minus_inland"]["lo"] or -1) > 0},
        "H4b_pacific_marine_layer_weakness": {
            "rule": "Pacific coastal subgroup event delta LL 95% CI upper >= 0",
            "value": p1["per_regime"]["Pacific_coastal"],
            "confirmed": p1["per_regime"]["Pacific_coastal"]["hi"] is not None
            and p1["per_regime"]["Pacific_coastal"]["hi"] >= 0},
        "H5_forecasting_alpha_beyond_spread_capture": {
            "rule": "paired (d1 + A) - (mid + A) net P&L 95% CI lower > 0", "value": res["paired"]["d1_A - mid_A"]["pnl"],
            "confirmed": (res["paired"]["d1_A - mid_A"]["pnl"]["lo"] or -1) > 0},
        "H6_14h_toxicity_cliff": {
            "rule": "d1 + A adverse selection per fill: 14:00 - 06:00 and 14:00 - 10:00 both 95% CI lower > 0",
            "value": {k: ca[k]["adverse_c_per_fill"] for k in ("14:00 - 06:00", "14:00 - 10:00")},
            "confirmed": all((ca[k]["adverse_c_per_fill"]["lo"] or -1) > 0 for k in ("14:00 - 06:00", "14:00 - 10:00"))},
    }
    res["verdict_per_city"] = {c: verdict(p1["per_city"][c], res["taker"]["per_city"][c],
                                          res["maker_per_city"][PRIMARY][c], gate) for c in cities}
    res["verdict_per_regime"] = {r: verdict(p1["per_regime"][r], res["taker"]["per_regime"][r],
                                            res["maker_per_regime"][PRIMARY][r], gate) for r in reg_cities}
    n_trials = TRIALS_BEFORE + 1
    res["dsr_diagnostic"] = {k: {"cross_trial": dsr.deflated_sharpe(arrays[k]["pnl"], n_trials, bt.M3_VAR_SR),
                                 "null": dsr.deflated_sharpe(arrays[k]["pnl"], n_trials, 1.0 / (bb.D - 1))}
                             for k in ("d1_A", "mid_A")}
    res["trials"] = {"before": TRIALS_BEFORE, "this_test": 1, "after": n_trials}
    res["inputs"] = info
    res["leakage_gate"] = gate
    res["meta"] = {"git_head": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                              cwd=C.REPO).stdout.strip(),
                   "spec": [str(C.CONFIG_PATH.relative_to(C.REPO)), str(C.SPEC_PATH.relative_to(C.REPO))],
                   "amm_config": amm, "amm_component_A": a_cfg, "dates": [str(dates[0]), str(dates[-1])],
                   "n_dates": bb.D, "B": B, "block": bb.block, "seed": bt.SEED, "market_snapshots": int(len(f)),
                   "event_snapshots": int(len(ev)), "cities": cities, "regime_cities": reg_cities,
                   "pulled_candles_m3": ex.attrs["pulled_candles"], "candles": ex.attrs["candles"],
                   "seconds": round(time.time() - t0, 1)}
    out_path.write_text(json.dumps(res, indent=1, default=str) + "\n")
    entry = {"test": C.TEST_NAME, "status": "scored", "scored_at": C.stamp(), "spec_sha256": res["spec_sha256"],
             "git_head": res["meta"]["git_head"], "result_file": str(out_path), "result_sha256": sha256(out_path),
             "all_bars_pass": res["verdict"]["all_pass"],
             "bars": {c["id"]: c["pass"] for c in res["verdict"]["criteria"]},
             "hypotheses": {k: v["confirmed"] for k, v in res["hypotheses"].items()}}
    ledger_record(entry)
    log(f"verdict {json.dumps(entry['bars'])} all_pass={entry['all_bars_pass']} hypotheses {entry['hypotheses']} "
        f"-> {out_path} ({time.time() - t0:.0f}s)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(C.REPO / "reports" / "spatial-oos-17-cities.json"))
    a = ap.parse_args()
    with unlock.scope17():
        run(Path(a.out))


if __name__ == "__main__":
    main()
