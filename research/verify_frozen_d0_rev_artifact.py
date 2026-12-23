#!/usr/bin/env python3
"""Fresh-process verification of data/frozen_d0_00z_rev_model/ on the dev tail 2026-12-17..2026-12-18.

Reloads the artifact from disk, predicts the dev tail (strictly <= 2026-12-18), checks the reload against
the in-memory predictions saved at build time, and compares with the saved rolling OOF d0_rev_h5_stack
(Block 20 for Dec 17 is not applicable: Dec 17-18 are Block 21, trained through Dec 8).
Writes data/frozen_d0_00z_rev_model_verify.json. $0 BigQuery, $0 capital, read-only against src/.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import train_wn3_d0_00z as T  # noqa: E402
import infer_frozen_d0_rev as INF  # noqa: E402

ART = INF.DEFAULT_ARTIFACT_DIR
OUT = REPO / "data" / "frozen_d0_00z_rev_model_verify.json"
TAIL_START, DEV_END = dt.date(2026, 12, 17), dt.date(2026, 12, 18)


def ll(p, y):
    p = np.clip(np.asarray(p, float), 1e-4, 1 - 1e-4)
    y = np.asarray(y, float)
    return float(np.mean(-(y * np.log(p) + (1 - y) * np.log(1 - p))))


def calib(p, y, bins=10):
    p = np.asarray(p, float); y = np.asarray(y, float)
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    ece = 0.0
    tab = []
    for b in range(bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
            tab.append({"bin": b, "n": int(m.sum()), "mean_p": round(float(p[m].mean()), 4),
                        "freq": round(float(y[m].mean()), 4)})
    return float(ece), tab


def dist(p):
    p = np.asarray(p, float); f = p[np.isfinite(p)]
    q = np.quantile(f, [0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99])
    return {"n": int(len(p)), "n_nan": int((~np.isfinite(p)).sum()), "min": float(f.min()), "max": float(f.max()),
            "mean": float(f.mean()), "sd": float(f.std()),
            "q": {k: round(float(v), 5) for k, v in zip(["p01", "p05", "p25", "p50", "p75", "p95", "p99"], q)},
            "n_outside_open_01": int(((f <= 0) | (f >= 1)).sum())}


def main():
    T.G.register_feature_sets(); T.S2B.register_feature_sets(); T.register_rev_feature_set()
    df, _ = T.load_unified_with_d0_00z_and_rev()
    df["climate_date"] = pd.to_datetime(df["climate_date"]).dt.date
    assert df["climate_date"].max() <= DEV_END
    tail = df[(df["climate_date"] >= TAIL_START) & (df["climate_date"] <= DEV_END)].copy()
    assert tail["climate_date"].max() <= DEV_END and tail["climate_date"].min() >= TAIL_START

    bundle = INF.load_frozen_d0_rev(ART)
    pred = INF.predict_frozen_d0_rev(tail, bundle=bundle)
    pred.insert(0, "snapshot_id", tail["snapshot_id"].to_numpy())

    res = {"tail_dates": [str(tail["climate_date"].min()), str(tail["climate_date"].max())],
           "n_tail_rows": int(len(tail)), "n_tail_dates": int(tail["climate_date"].nunique()),
           "manifest_train_end": bundle["manifest"]["train_end"],
           "manifest_n_train_rows": bundle["manifest"]["n_train_rows"]}

    # reload vs in-memory build predictions
    mem = pd.read_parquet(REPO / "data" / "frozen_d0_00z_rev_build_inmemory_tail_preds.parquet")
    mm = pred.merge(mem, on="snapshot_id", suffixes=("", "_mem"))
    rel = {}
    for c in ["p_emos_plus", "p_lgbm_residual", "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn_raw",
              "p_hurdle_bqn", "p_h5_stack"]:
        a, b = mm[c].to_numpy(float), mm[c + "_mem"].to_numpy(float)
        both = np.isfinite(a) & np.isfinite(b)
        rel[c] = {"n": int(len(mm)), "nan_pattern_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum()),
                  "max_abs_diff": float(np.max(np.abs(a[both] - b[both]))) if both.any() else None}
    res["reload_vs_inmemory"] = rel

    cols = ["snapshot_id", "climate_date", "station_id", "event_ticker", "as_of_ts", "local_hour", "p_market", "y",
            "yes_bid", "yes_ask", "two_sided", "d0_rev_h5_stack", "d0_rev_p_lgbm_residual",
            "d0_rev_p_catboost_residual", "d0_00z_p_emos_plus", "d0_rev_p_mlx_dist_net", "d0_rev_p_hurdle_bqn"]
    saved = pd.read_parquet(REPO / "data" / "train_wn3_d0_00z_preds.parquet", columns=cols,
                            filters=[("climate_date", "<=", pd.Timestamp(DEV_END))])
    saved["climate_date"] = pd.to_datetime(saved["climate_date"]).dt.date
    assert saved["climate_date"].max() <= DEV_END
    M = saved.merge(pred, on="snapshot_id", how="inner")
    res["n_joined_saved_rows"] = int(len(M))
    res["n_saved_tail_rows"] = int(((saved.climate_date >= TAIL_START)).sum())
    Mt = M[M["climate_date"] >= TAIL_START].copy()

    def block(g):
        lab = g["y"].notna() & g["p_market"].notna()
        gg = g[lab]
        b2080 = gg[(gg.p_market >= 0.2) & (gg.p_market <= 0.8)]
        out = {"n_rows": int(len(g)), "n_labelled": int(len(gg))}
        for nm, c in (("frozen", "p_h5_stack"), ("rolling_oof_block21", "d0_rev_h5_stack"), ("market", "p_market")):
            ece, _ = calib(gg[c], gg["y"])
            out[nm] = {"logloss_all": round(ll(gg[c], gg["y"]), 5),
                       "logloss_20_80": round(ll(b2080[c], b2080["y"]), 5),
                       "brier_all": round(float(np.mean((gg[c] - gg["y"]) ** 2)), 5), "ece10": round(ece, 5)}
        out["corr_frozen_vs_rolling"] = {
            "pearson": round(float(np.corrcoef(g["p_h5_stack"], g["d0_rev_h5_stack"])[0, 1]), 5),
            "spearman": round(float(pd.Series(g["p_h5_stack"]).corr(pd.Series(g["d0_rev_h5_stack"]), method="spearman")), 5),
            "mean_abs_diff": round(float(np.mean(np.abs(g["p_h5_stack"] - g["d0_rev_h5_stack"]))), 5),
            "corr_edge_frozen_vs_rolling": round(float(np.corrcoef(g["p_h5_stack"] - g["p_market"],
                                                                   g["d0_rev_h5_stack"] - g["p_market"])[0, 1]), 5),
        }
        out["mean_abs_p_minus_mkt"] = {"frozen": round(float(np.mean(np.abs(g["p_h5_stack"] - g["p_market"]))), 5),
                                      "rolling": round(float(np.mean(np.abs(g["d0_rev_h5_stack"] - g["p_market"]))), 5)}
        out["share_abs_edge_ge_8c"] = {"frozen": round(float(np.mean(np.abs(g["p_h5_stack"] - g["p_market"]) >= 0.08)), 4),
                                      "rolling": round(float(np.mean(np.abs(g["d0_rev_h5_stack"] - g["p_market"]) >= 0.08)), 4)}
        return out

    res["tail_dec17_18"] = block(Mt)
    res["tail_dec17_18_06h_10h"] = block(Mt[Mt.local_hour.isin([6, 10])])
    res["by_date"] = {str(d): block(g) for d, g in Mt.groupby("climate_date")}
    res["distributions"] = {c: dist(Mt[c]) for c in ["p_h5_stack", "d0_rev_h5_stack", "p_emos_plus", "p_lgbm_residual",
                                                    "p_catboost_residual", "p_mlx_dist_net", "p_hurdle_bqn_raw",
                                                    "p_hurdle_bqn"]}
    # head-level agreement with block-21 OOF heads
    res["head_corr_vs_block21_oof"] = {
        "emos_plus": round(float(Mt["p_emos_plus"].corr(Mt["d0_00z_p_emos_plus"])), 5),
        "lgbm_residual": round(float(Mt["p_lgbm_residual"].corr(Mt["d0_rev_p_lgbm_residual"])), 5),
        "catboost_residual": round(float(Mt["p_catboost_residual"].corr(Mt["d0_rev_p_catboost_residual"])), 5),
        "mlx_dist_net": round(float(Mt["p_mlx_dist_net"].corr(Mt["d0_rev_p_mlx_dist_net"])), 5),
        "hurdle_bqn": round(float(Mt["p_hurdle_bqn"].corr(Mt["d0_rev_p_hurdle_bqn"])), 5),
    }
    # event coherence: frozen stack sums to 1 within event
    codes = Mt.groupby(["event_ticker", "as_of_ts"])["p_h5_stack"].sum()
    res["event_sum_to_1_max_abs_dev"] = float(np.max(np.abs(codes.to_numpy() - 1.0)))
    pred.to_parquet(REPO / "data" / "frozen_d0_00z_rev_tail_preds.parquet", index=False)
    OUT.write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))


if __name__ == "__main__":
    main()
