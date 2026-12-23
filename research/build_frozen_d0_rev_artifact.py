#!/usr/bin/env python3
"""Serialize the frozen pre-holdout champion d0_00z_rev (h5_stack) as an inference artifact.

Recipe = research/train_wn3_d0_00z.py Arm D, reproduced with the same library calls:
  * feature set step2b_arm2_wn3_rev (step2b_arm2_wn3 + wn3_rev_mean, wn3_rev_spread, wn3_rev_prob)
  * heads: EMOS+ (city_intercepts=False), LightGBM residual, CatBoost residual, MLX dist net,
    hurdle BQN (raw) + online ACI temperature
  * meta-stacker: per-hour HybridStack on [p_market + 5 heads]
Frozen cutoff (research/HOLDOUT_PREREG.md s3): every head is fit on climate_date <= 2026-12-16
(= block-22 start 2026-12-19 minus the 3-day embargo).
  * ACI tau: the 21 rolling blocks are replayed for the hurdle head only (raw OOF), the causal ACI
    trajectory is replayed exactly as rolling_5heads, then continued to the block-22 cutoff: days
    <= 2026-12-16 update tau. The replayed tempered hurdle OOF is checked against the saved
    d0_rev_p_hurdle_bqn.
  * HybridStack: fit on the saved strictly-causal OOF head predictions with climate_date <= 2026-12-16.
Rows after 2026-12-18 are never read (source parquet metadata is checked first and the loader filters).

Writes data/frozen_d0_00z_rev_model/ and data/frozen_d0_00z_rev_model_build.json.
$0 BigQuery, $0 live capital, read-only against src/.

Usage: OMP_NUM_THREADS=2 nice -n 10 .venv/bin/python research/build_frozen_d0_rev_artifact.py
"""
from __future__ import annotations

import datetime as dt
import hashlib
import inspect
import json
import os
import platform
import sys
import time
from pathlib import Path
from zoneinfo import ZoneInfo

THREADS = 2
os.environ["OMP_NUM_THREADS"] = str(THREADS)
os.environ["OPENBLAS_NUM_THREADS"] = str(THREADS)
os.environ["MKL_NUM_THREADS"] = str(THREADS)

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import train_wn3_d0_00z as T  # noqa: E402
import step2b_full_year_econ as E  # noqa: E402
import gate2a_dev_ablation as G  # noqa: E402

from sports.models.common import event_codes  # noqa: E402
from sports.models.emos_plus import EmosPlusConfig, fit_emos_plus, predict_markets  # noqa: E402
from sports.models.gbm import CatBoostResidual, GbmConfig, LgbmResidual, residual_features  # noqa: E402
from sports.models.hurdle_bqn import AciConfig, AciTemperature, HurdleBqn, HurdleConfig, temper  # noqa: E402
from sports.models.mlx_net import MlxConfig, MlxDistNet  # noqa: E402
from sports.models.stack import HybridStack, StackConfig  # noqa: E402

import infer_frozen_d0_rev as INF  # noqa: E402

FS = "step2b_arm2_wn3_rev"
TRAIN_END = dt.date(2026, 12, 16)
DEV_END = dt.date(2026, 12, 18)
BLOCK22_START = dt.date(2026, 12, 19)
KEY = G.KEY
ART = REPO / "data" / "frozen_d0_00z_rev_model"
BUILD_JSON = REPO / "data" / "frozen_d0_00z_rev_model_build.json"
PREDS = REPO / "data" / "train_wn3_d0_00z_preds.parquet"
log = G.log

SAVED_HEADS = {
    "emos_plus": "d0_00z_p_emos_plus",
    "lgbm_residual": "d0_rev_p_lgbm_residual",
    "catboost_residual": "d0_rev_p_catboost_residual",
    "mlx_dist_net": "d0_rev_p_mlx_dist_net",
    "hurdle_bqn": "d0_rev_p_hurdle_bqn",
}


def sha256_file(p) -> str:
    return INF.sha256_file(Path(p))


def parquet_max_date(p: Path) -> str:
    f = pq.ParquetFile(p)
    i = f.schema_arrow.names.index("climate_date")
    return max(str(f.metadata.row_group(r).column(i).statistics.max) for r in range(f.metadata.num_row_groups))


def diff_stats(a: np.ndarray, b: np.ndarray) -> dict:
    a = np.asarray(a, dtype="float64")
    b = np.asarray(b, dtype="float64")
    both = np.isfinite(a) & np.isfinite(b)
    return {
        "n": int(len(a)),
        "n_both_finite": int(both.sum()),
        "nan_pattern_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum()),
        "max_abs_diff": float(np.max(np.abs(a[both] - b[both]))) if both.any() else None,
        "mean_abs_diff": float(np.mean(np.abs(a[both] - b[both]))) if both.any() else None,
    }


def aci_replay(oof: pd.DataFrame, blocks_ext: list[tuple[dt.date, dt.date]]) -> tuple[pd.Series, dict, list]:
    """Exact copy of the causal ACI loop in step2b_full_year_econ.rolling_5heads, extended with block 22."""
    aci = AciTemperature(AciConfig())
    p_cal = pd.Series(np.nan, index=oof.index)
    done: set = set()
    tau_at_block = {}
    for idx, (W, W_end) in enumerate(blocks_ext, 1):
        cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
        pending = sorted(d for d in oof.loc[p_cal.notna(), "climate_date"].unique() if d <= cutoff and d not in done)
        for d in pending:
            day = oof[(oof["climate_date"] == d) & p_cal.notna()]
            if not day.empty:
                aci.update_day(str(d), p_cal.loc[day.index].to_numpy(), event_codes(day), day["y"].to_numpy())
            done.add(d)
        tau_at_block[idx] = {"block_start": W.isoformat(), "cutoff": cutoff.isoformat(), "tau": aci.tau,
                             "n_days_updated_total": len(aci.history),
                             "last_updated_day": aci.history[-1][0] if aci.history else None}
        if W > DEV_END:
            break  # block 22: tau is frozen here; nothing is predicted
        blk = oof[(oof["climate_date"] >= W) & (oof["climate_date"] <= W_end) & oof["p_hurdle_bqn_raw"].notna()]
        if not blk.empty:
            ok = blk.groupby(KEY)["p_hurdle_bqn_raw"].transform(lambda s: s.notna().all()).to_numpy(dtype=bool)
            b = blk[ok]
            if not b.empty:
                p_cal.loc[b.index] = temper(b["p_hurdle_bqn_raw"].to_numpy(), event_codes(b), aci.tau)
    return p_cal, tau_at_block, aci.history


def main() -> None:
    t_start = time.time()
    ART.mkdir(parents=True, exist_ok=True)
    assert BLOCK22_START - dt.timedelta(days=G.EMBARGO_DAYS) == TRAIN_END

    # ---- holdout guard by parquet metadata only (no row read)
    S2B = T.S2B
    srcs = [S2B.PT_ROOT / "data/placetime/dev5/frame.parquet", S2B.PT_ROOT / "data/placetime/dev5/eval.parquet",
            S2B.PT_ROOT / "data/placetime/phllax/frame.parquet", S2B.PT_ROOT / "data/placetime/phllax/eval.parquet",
            S2B.OOS17_DIR / "frame_oos17.parquet", S2B.OOS17_DIR / "eval_oos17.parquet",
            T.WN3_00Z_PATH, T.WN3_D1_PATH, PREDS]
    src_max = {str(p): parquet_max_date(p) for p in srcs}
    for p, m in src_max.items():
        assert m[:10] <= DEV_END.isoformat(), f"HOLDOUT GUARD: {p} has climate_date max {m}"
    log(f"Holdout guard (metadata): all sources end <= {DEV_END}")

    G.register_feature_sets()
    S2B.register_feature_sets()
    T.register_rev_feature_set()
    df, audit = T.load_unified_with_d0_00z_and_rev()
    df["climate_date"] = pd.to_datetime(df["climate_date"]).dt.date
    assert df["climate_date"].max() <= DEV_END, "HOLDOUT GUARD: frame has rows after 2026-12-18"
    log(f"Loaded frame: {len(df):,} rows, {df['climate_date'].min()}..{df['climate_date'].max()}")

    pre_blocks = G.make_blocks(G.OOF_START, dt.date(2026, 8, 20), G.BLOCK_DAYS)
    eval_blocks = G.make_blocks(G.EVAL_START, G.EVAL_END, G.BLOCK_DAYS)
    all_blocks = pre_blocks + eval_blocks
    assert len(all_blocks) == 21

    saved = pd.read_parquet(PREDS, columns=["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts",
                                            "local_hour", "p_market", "y"] + list(SAVED_HEADS.values())
                            + ["d0_rev_h5_stack"])
    saved["climate_date"] = pd.to_datetime(saved["climate_date"]).dt.date
    assert saved["climate_date"].max() <= DEV_END

    # ---- 1. replay hurdle raw OOF over the 21 blocks (for the ACI trajectory)
    hurdle_cfg = HurdleConfig(feature_set=FS)
    raw_parts, raw_rounds = [], {}
    for idx, (W, W_end) in enumerate(all_blocks, 1):
        t0 = time.time()
        cutoff = W - dt.timedelta(days=G.EMBARGO_DAYS)
        tr = df[df["climate_date"] <= cutoff]
        te = df[(df["climate_date"] >= W) & (df["climate_date"] <= W_end)]
        trm = tr[tr["p_market"].notna()]
        tem = te["p_market"].notna().to_numpy()
        mdl = HurdleBqn(hurdle_cfg).fit(trm)
        p = np.full(len(te), np.nan)
        if tem.any():
            p[tem] = mdl.predict(te[tem])
        raw_parts.append(pd.DataFrame({"snapshot_id": te["snapshot_id"].to_numpy(), "p_hurdle_bqn_raw": p}))
        raw_rounds[idx] = int(mdl.n_rounds)
        log(f"[hurdle replay] block {idx:2d}/21 {W}..{W_end} rounds={mdl.n_rounds} {time.time()-t0:.1f}s")
    raw = pd.concat(raw_parts, ignore_index=True)
    meta = ["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "p_market", "y"]
    oof = df[meta].merge(raw, on="snapshot_id", how="inner").reset_index(drop=True)
    blocks_ext = all_blocks + [(BLOCK22_START, BLOCK22_START + dt.timedelta(days=G.BLOCK_DAYS - 1))]
    p_cal, tau_at_block, aci_hist = aci_replay(oof, blocks_ext)
    oof["p_hurdle_bqn"] = p_cal.to_numpy()
    chk = oof[["snapshot_id", "p_hurdle_bqn"]].merge(saved[["snapshot_id", "d0_rev_p_hurdle_bqn"]], on="snapshot_id")
    aci_check = diff_stats(chk["p_hurdle_bqn"].to_numpy(), chk["d0_rev_p_hurdle_bqn"].to_numpy())
    tau_frozen = float(tau_at_block[22]["tau"])
    log(f"ACI replay check vs saved d0_rev_p_hurdle_bqn: {aci_check}; tau frozen (block 22) = {tau_frozen:.6f}")

    # ---- 2. final heads on climate_date <= 2026-12-16
    tr = df[df["climate_date"] <= TRAIN_END].copy()
    assert tr["climate_date"].max() <= TRAIN_END
    n_train_rows = int(len(tr))
    heads_meta: dict = {}
    t0 = time.time()
    ev_tr = tr.drop_duplicates(KEY)
    emos_cfg = EmosPlusConfig(city_intercepts=False)
    em = fit_emos_plus(ev_tr, ev_tr["label_f"].to_numpy(dtype="float64"), emos_cfg)
    heads_meta["emos_plus"] = {"n_train_events": int(em.n_train), "converged": bool(em.converged),
                               "nit": int(em.nit), "nll": float(em.nll), "n_cities": len(em.cities),
                               "fit_s": round(time.time() - t0, 1)}
    (ART / "emos_plus.json").write_text(json.dumps({
        "cities": list(em.cities), "center": em.center, "scale": em.scale, "theta": [float(x) for x in em.theta],
        "n_train": int(em.n_train), "nll": float(em.nll), "converged": bool(em.converged),
        "message": em.message, "nit": int(em.nit)}, indent=2))
    log(f"EMOS+ fit: {heads_meta['emos_plus']}")

    gbm_cfg = GbmConfig(feature_set=FS, threads=THREADS)
    mlx_cfg = MlxConfig(feature_set=FS)
    trm = tr[tr["p_market"].notna()]
    fitted = {"emos_plus": em}
    for name, cls, cfg in (("lgbm_residual", LgbmResidual, gbm_cfg),
                           ("catboost_residual", CatBoostResidual, gbm_cfg),
                           ("mlx_dist_net", MlxDistNet, mlx_cfg),
                           ("hurdle_bqn_raw", HurdleBqn, hurdle_cfg)):
        t0 = time.time()
        mdl = cls(cfg).fit(trm)
        fitted[name] = mdl
        heads_meta[name] = {"n_rounds": int(mdl.n_rounds), "fit_s": round(time.time() - t0, 1)}
        if hasattr(mdl, "val_curve"):
            heads_meta[name]["val_curve"] = [round(float(x), 6) for x in mdl.val_curve]
        log(f"{name} fit: rounds={mdl.n_rounds} ({heads_meta[name]['fit_s']}s)")

    fitted["lgbm_residual"].booster.save_model(str(ART / "lgbm_residual.txt"))
    fitted["catboost_residual"].model.save_model(str(ART / "catboost_residual.cbm"))
    import mlx.core as mx
    from mlx.utils import tree_flatten
    for name, fill_attr in (("mlx_dist_net", "nwp_fill"), ("hurdle_bqn_raw", "cons_fill")):
        m = fitted[name]
        params = {k: v for k, v in tree_flatten(m.net.parameters())}
        mx.save_safetensors(str(ART / f"{name}.safetensors"), params)
        np.savez(ART / f"{name}_std.npz", ev_mu=m.ev_mu, ev_sd=m.ev_sd, br_mu=m.br_mu, br_sd=m.br_sd,
                 fill=np.array([getattr(m, fill_attr)], dtype="float64"))
        heads_meta[name]["input_dims"] = {"n_ev": int(len(m.ev_mu)), "n_br": int(len(m.br_mu))}
        heads_meta[name]["n_train_events"] = int(m.n_train_events)
    heads_meta["lgbm_residual"]["n_trees"] = int(fitted["lgbm_residual"].booster.num_trees())
    heads_meta["catboost_residual"]["n_trees"] = int(fitted["catboost_residual"].model.tree_count_)

    # in-memory predictions of the final heads on the dev tail (Dec 17-18), for the reload check
    tail = df[(df["climate_date"] > TRAIN_END) & (df["climate_date"] <= DEV_END)].copy()
    assert tail["climate_date"].min() > TRAIN_END and tail["climate_date"].max() <= DEV_END
    mem = pd.DataFrame({"snapshot_id": tail["snapshot_id"].to_numpy()})
    mem["p_emos_plus"] = predict_markets(em, tail.drop_duplicates(KEY), tail).to_numpy()
    tem = tail["p_market"].notna().to_numpy()
    for name in ("lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn_raw"):
        p = np.full(len(tail), np.nan)
        if tem.any():
            p[tem] = fitted[name].predict(tail[tem])
        mem[f"p_{name}"] = p

    # ---- 3. HybridStack on saved causal OOF predictions, climate_date <= 2026-12-16
    o = saved[saved["climate_date"] <= TRAIN_END].copy()
    assert o["climate_date"].max() <= TRAIN_END
    ren = {v: ("p_emos_plus" if k == "emos_plus" else f"p_{k}") for k, v in SAVED_HEADS.items()}
    o = o.rename(columns=ren)
    cols5 = ["p_market"] + [f"p_{h}" for h in E.HEADS5]
    st5 = HybridStack(cols5, StackConfig()).fit(o)
    stack_oof_info = {
        "source": "data/train_wn3_d0_00z_preds.parquet (strictly causal rolling OOF, Arm D)",
        "oof_date_min": str(o["climate_date"].min()), "oof_date_max": str(o["climate_date"].max()),
        "oof_rows": int(len(o)), "stack_fit_events": int(st5.n_events), "fitted": bool(st5.fitted),
        "train_nll": float(getattr(st5, "train_nll", float("nan"))),
    }
    # sanity: refit stack on OOF <= block-21 cutoff (Dec 8) and compare to saved d0_rev_h5_stack on Dec 11-18
    o21 = o[o["climate_date"] <= dt.date(2026, 12, 8)]
    st21 = HybridStack(cols5, StackConfig()).fit(o21)
    s21 = saved[(saved["climate_date"] >= dt.date(2026, 12, 11))].rename(columns=ren).copy()
    stack_repro = diff_stats(st21.predict(s21), s21["d0_rev_h5_stack"].to_numpy())
    log(f"Stack repro (fit OOF<=Dec 8, predict Dec 11-18 vs saved d0_rev_h5_stack): {stack_repro}")
    log(f"Frozen stack: {stack_oof_info}; weights={json.dumps(st5.weights())}")

    # in-memory stack on tail for reload check
    memtail = tail[["snapshot_id", "event_ticker", "as_of_ts", "local_hour", "p_market"]].copy()
    for h in E.HEADS5:
        memtail[f"p_{h}"] = mem[f"p_{h}" if h != "hurdle_bqn" else "p_hurdle_bqn_raw"].to_numpy()
    # temper raw hurdle in memory
    p_cal_t = np.full(len(tail), np.nan)
    rawv = mem["p_hurdle_bqn_raw"].to_numpy()
    rok = np.isfinite(rawv)
    if rok.any():
        blk = tail[rok]
        rs = pd.Series(rawv[rok], index=blk.index)
        ok = rs.groupby([blk["event_ticker"], blk["as_of_ts"]]).transform(lambda s: s.notna().all()).to_numpy(dtype=bool)
        bb = blk[ok]
        p_cal_t[tail.index.get_indexer(bb.index)] = temper(rs.loc[bb.index].to_numpy(), event_codes(bb), tau_frozen)
    mem["p_hurdle_bqn"] = p_cal_t
    memtail["p_hurdle_bqn"] = p_cal_t
    mem["p_h5_stack"] = st5.predict(memtail)
    mem.to_parquet(REPO / "data" / "frozen_d0_00z_rev_build_inmemory_tail_preds.parquet", index=False)

    # ---- 4. manifest
    fs_def = T.FEATURE_SETS[FS] if hasattr(T, "FEATURE_SETS") else None
    from sports.features.store import FEATURE_SETS
    fsd = FEATURE_SETS[FS]
    code_mods = [EmosPlusModelModule := inspect.getmodule(fit_emos_plus), inspect.getmodule(LgbmResidual),
                 inspect.getmodule(MlxDistNet), inspect.getmodule(HurdleBqn), inspect.getmodule(HybridStack),
                 inspect.getmodule(event_codes)]
    from sports.features import store as _store
    code_mods.append(_store)
    code_sha = {str(Path(m.__file__).resolve()): sha256_file(m.__file__) for m in code_mods}
    import lightgbm, catboost, mlx.core
    manifest = {
        "model": "d0_00z_rev (h5_stack), frozen pre-holdout champion",
        "feature_set": FS,
        "feature_names": {"event": list(fsd["event"]), "bracket": list(fsd["bracket"]),
                          "bracket_extra": list(fsd.get("bracket_extra", [])),
                          "lgbm_catboost_residual_features": list(residual_features(FS))},
        "feature_sha256": INF.feature_sha256(FS),
        "train_end": TRAIN_END.isoformat(),
        "train_start": str(tr["climate_date"].min()),
        "n_train_rows": n_train_rows,
        "n_train_rows_with_p_market": int(len(trm)),
        "n_train_dates": int(tr["climate_date"].nunique()),
        "heads_order": list(E.HEADS5),
        "heads": heads_meta,
        "aci": {"tau_frozen": tau_frozen, "config": AciConfig().to_dict(),
                 "block22_cutoff": tau_at_block[22]["cutoff"],
                 "last_updated_day": tau_at_block[22]["last_updated_day"],
                 "n_days_updated": tau_at_block[22]["n_days_updated_total"],
                 "tau_by_block": {str(k): v for k, v in tau_at_block.items()},
                 "replay_check_vs_saved_oof": aci_check,
                 "hurdle_replay_rounds_by_block": {str(k): v for k, v in raw_rounds.items()}},
        "meta_stack": {"type": "HybridStack per-hour log-linear pool", "base_cols": cols5,
                       "hours": [int(h) for h in st5.hours_], "weights": st5.weights(),
                       "fitted": bool(st5.fitted), **stack_oof_info,
                       "repro_block21_stack_vs_saved": stack_repro},
        "configs": {"emos_plus": emos_cfg.to_dict(), "gbm": gbm_cfg.to_dict(), "mlx_dist_net": mlx_cfg.to_dict(),
                    "hurdle_bqn_raw": hurdle_cfg.to_dict(), "stack": StackConfig().to_dict()},
        "script": "research/build_frozen_d0_rev_artifact.py",
        "script_sha256": sha256_file(__file__),
        "infer_script": "research/infer_frozen_d0_rev.py",
        "infer_script_sha256": sha256_file(REPO / "research" / "infer_frozen_d0_rev.py"),
        "recipe_script_sha256": {p: sha256_file(REPO / "research" / p) for p in
                                 ("train_wn3_d0_00z.py", "step2b_full_year_econ.py", "gate2a_dev_ablation.py",
                                  "step2b_wn3_ablation.py")},
        "model_code_sha256": code_sha,
        "versions": {"python": platform.python_version(), "lightgbm": lightgbm.__version__,
                     "catboost": catboost.__version__, "mlx": getattr(mlx.core, "__version__", "unknown"),
                     "numpy": np.__version__, "pandas": pd.__version__},
        "source_max_climate_date": src_max,
        "created_at_et": dt.datetime.now(ZoneInfo("America/New_York")).isoformat(timespec="seconds"),
        "wall_s": round(time.time() - t_start, 1),
    }
    (ART / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    files = {p.name: p.stat().st_size for p in sorted(ART.iterdir())}
    BUILD_JSON.write_text(json.dumps({"manifest": manifest, "files": files,
                                      "total_bytes": int(sum(files.values()))}, indent=2, default=str))
    log(f"DONE in {time.time()-t_start:.1f}s; artifact files: {files}; total={sum(files.values())/1e6:.2f} MB")


if __name__ == "__main__":
    main()
