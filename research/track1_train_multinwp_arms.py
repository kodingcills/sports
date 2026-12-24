#!/usr/bin/env python3
"""Track 1: rolling 21-block 5-head training of multi-NWP arms on the <= 2026-12-18 KXHIGH dev frame.

Identical procedure to research/train_wn3_d0_00z.py (same blocks, 3-day embargo, causal ACI, HybridStack).
Arms:
  repro_champ   : step2b_arm2_wn3_rev                         (reproduction check of frozen d0_00z_rev)
  phys_disk     : step2b_arm2 (no WN3)                        (in-house physical multi-NWP only)
  phys_multi    : step2b_arm2 + causal Open-Meteo d2 multi-NWP features
  champ_multi   : step2b_arm2_wn3_rev + causal d2 multi-NWP + WN3-vs-multi disagreement
  champ_multi_d1: champ_multi + previous_day1 features         (POSSIBLY LEAKY at 06h: upper bound only)
Usage: STEP2B_THREADS=1 OMP_NUM_THREADS=1 nice -n 10 .venv/bin/python research/track1_train_multinwp_arms.py ARM
"""
from __future__ import annotations
import datetime as dt
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("STEP2B_THREADS", "1")
os.environ["OMP_NUM_THREADS"] = os.environ["STEP2B_THREADS"]

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
sys.path.insert(0, str(REPO / "research"))
import gate2a_dev_ablation as G  # noqa: E402
import step2b_wn3_ablation as S2B  # noqa: E402
import step2b_full_year_econ as E  # noqa: E402
import train_wn3_d0_00z as T  # noqa: E402
from sports.features.store import FEATURE_SETS  # noqa: E402

OUT = REPO / "data/track1_multinwp"
FEATS = OUT / "multinwp_features.parquet"
DEV_END = dt.date(2026, 12, 18)
HEADS5 = E.HEADS5

D2_EVENT = ([f"om_{m}_d2_bc" for m in ["ifs", "aifs", "gfs", "icon", "gem", "nbm"]]
            + ["mn2_mean", "mn2_median", "mn2_std", "mn2_range", "mn2_iqr", "mn2_mean_minus_mkt",
               "mn2_median_minus_mkt", "mn2_mean_minus_nbm", "mn2_ifs_minus_gfs", "mn2_aifs_minus_ifs",
               "mn2_icon_minus_ifs", "mn2_nbmom_minus_nbm", "mn2_std_ratio_nbmsd"])
D2_DIS_EVENT = ["wn3_minus_mn2", "wn3_minus_mn2_abs", "mn2w_std", "mn2w_range", "mn2w_sign_agree_mkt"]
D2_BRACKET = ["b_rel_mn2", "b_p_mn2", "b_p_mn2_minus_mkt"]
D1_EVENT = ([f"om_{m}_d1_bc" for m in ["ifs", "aifs", "gfs", "icon", "gem", "nbm", "hrrr"]]
            + [f"om_{m}_rev21" for m in ["ifs", "aifs", "gfs", "icon", "gem", "nbm"]]
            + ["mn_rev21_mean", "mn_rev21_std", "mn_rev21_agree", "mn1_mean", "mn1_median", "mn1_std",
               "mn1_range", "mn1_iqr", "mn1_mean_minus_mkt", "wn3_minus_mn1"])
D1_BRACKET = ["b_rel_mn1", "b_p_mn1", "b_p_mn1_minus_mkt"]


def ext(base: str, name: str, ev: list[str], br: list[str]) -> None:
    b = FEATURE_SETS[base]
    FEATURE_SETS[name] = {**{k: v for k, v in b.items() if k not in ("event", "bracket")},
                          "event": list(b["event"]) + ev, "bracket": list(b["bracket"]) + br}


def main():
    arm = sys.argv[1]
    t0 = time.time()
    G.register_feature_sets()
    S2B.register_feature_sets()
    T.register_rev_feature_set()
    ext("step2b_arm2", "t1_phys_multi", D2_EVENT, D2_BRACKET)
    ext("step2b_arm2_wn3_rev", "t1_champ_multi", D2_EVENT + D2_DIS_EVENT, D2_BRACKET)
    ext("step2b_arm2_wn3_rev", "t1_champ_multi_d1", D2_EVENT + D2_DIS_EVENT + D1_EVENT, D2_BRACKET + D1_BRACKET)
    fs = {"repro_champ": "step2b_arm2_wn3_rev", "phys_disk": "step2b_arm2", "phys_multi": "t1_phys_multi",
          "champ_multi": "t1_champ_multi", "champ_multi_d1": "t1_champ_multi_d1"}[arm]

    df, audit = T.load_unified_with_d0_00z_and_rev()
    df = df[df["climate_date"] <= DEV_END].copy()
    F = pd.read_parquet(FEATS).drop(columns=["station_id", "climate_date", "local_hour"])
    df = df.merge(F, on="snapshot_id", how="left")
    for c in FEATURE_SETS[fs]["event"] + FEATURE_SETS[fs]["bracket"]:
        if c not in df.columns:
            raise KeyError(c)
    print(f"[{arm}] feature_set={fs} event={len(FEATURE_SETS[fs]['event'])} bracket={len(FEATURE_SETS[fs]['bracket'])} rows={len(df)}", flush=True)

    pre_blocks = G.make_blocks(G.OOF_START, dt.date(2026, 8, 20), G.BLOCK_DAYS)
    eval_blocks = G.make_blocks(G.EVAL_START, G.EVAL_END, G.BLOCK_DAYS)
    all_blocks = pre_blocks + eval_blocks
    assert len(all_blocks) == 21

    oof, timing = E.rolling_5heads(df, all_blocks, fs, arm)
    comb = E.build_combinations(oof, all_blocks, arm)
    P = oof.merge(comb, on="snapshot_id", how="inner")
    P.to_parquet(OUT / f"preds_{arm}.parquet", index=False)
    (OUT / f"timing_{arm}.json").write_text(json.dumps({"arm": arm, "fs": fs, "wall_s": round(time.time() - t0, 1),
                                                        "timing": timing}, indent=1, default=str))
    print(f"[{arm}] DONE {time.time() - t0:.0f}s rows={len(P)}", flush=True)


if __name__ == "__main__":
    main()
