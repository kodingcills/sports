#!/usr/bin/env python3
"""Load the serialized frozen d0_00z_rev (h5_stack) artifact and run inference.

The artifact (data/frozen_d0_00z_rev_model/) is built by research/build_frozen_d0_rev_artifact.py with every
head, the ACI temperature and the HybridStack fit ONLY on climate_date <= 2026-12-16 (HOLDOUT_PREREG.md s3).

Import note: research/gate2a_dev_ablation.py puts the diag-place-vs-time worktree src first on sys.path, and
that is the model code the dev recipe actually ran (city-agnostic EMOS+ / CatBoost). Importing
train_wn3_d0_00z here reproduces that resolution; the resolved module paths are checked against the manifest.

Input df: bracket-level rows with the step2b_arm2_wn3_rev features already computed (as produced by
train_wn3_d0_00z.load_unified_with_d0_00z_and_rev), plus event_ticker, as_of_ts, station_id, local_hour,
p_market, running_max_f, bracket_lo/hi, bracket_rank.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import fields
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")

import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
if str(REPO / "research") not in sys.path:
    sys.path.insert(0, str(REPO / "research"))
import train_wn3_d0_00z as T  # noqa: E402,F401  (resolves the dev model code + registers feature sets)

from sports.features.store import FEATURE_SETS  # noqa: E402
from sports.models.common import event_codes  # noqa: E402
from sports.models.emos_plus import EmosPlusConfig, EmosPlusModel, predict_markets  # noqa: E402
from sports.models.gbm import CatBoostResidual, GbmConfig, LgbmResidual  # noqa: E402
from sports.models.hurdle_bqn import HurdleBqn, HurdleConfig, temper  # noqa: E402
from sports.models.mlx_net import MlxConfig, MlxDistNet  # noqa: E402
from sports.models.stack import HybridStack, StackConfig  # noqa: E402

DEFAULT_ARTIFACT_DIR = REPO / "data" / "frozen_d0_00z_rev_model"
HEADS5 = ("emos_plus", "lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn")
KEY = ["event_ticker", "as_of_ts"]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def feature_sha256(fs_name: str) -> str:
    fs = FEATURE_SETS[fs_name]
    payload = json.dumps({"event": list(fs["event"]), "bracket": list(fs["bracket"]),
                          "bracket_extra": list(fs.get("bracket_extra", [])),
                          "agnostic": bool(fs.get("agnostic", False))}, sort_keys=False)
    return hashlib.sha256(payload.encode()).hexdigest()


def _cfg(cls, d: dict):
    names = {f.name for f in fields(cls)}
    kw = {k: (tuple(tuple(x) if isinstance(x, list) else x for x in v) if isinstance(v, list) else v)
          for k, v in d.items() if k in names}
    return cls(**kw)


def _load_mlx_weights(net, path: Path) -> None:
    import mlx.core as mx

    w = mx.load(str(path))
    net.load_weights(list(w.items()))
    net.eval()
    mx.eval(net.parameters())


def load_frozen_d0_rev(artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR) -> dict:
    ad = Path(artifact_dir)
    man = json.loads((ad / "manifest.json").read_text())
    T.G.register_feature_sets()
    T.S2B.register_feature_sets()
    T.register_rev_feature_set()
    fs = man["feature_set"]
    if feature_sha256(fs) != man["feature_sha256"]:
        raise RuntimeError("feature set hash mismatch vs manifest")
    for mod, want in man["model_code_sha256"].items():
        got = sha256_file(Path(mod))
        if got != want:
            raise RuntimeError(f"model code changed since build: {mod}")

    import lightgbm as lgb
    from catboost import CatBoostClassifier
    import mlx.core as mx

    mx.set_default_device(mx.gpu)
    b = {"manifest": man, "dir": ad}

    e = json.loads((ad / "emos_plus.json").read_text())
    b["emos_plus"] = EmosPlusModel(
        cities=list(e["cities"]), center=dict(e["center"]), scale=dict(e["scale"]),
        theta=np.asarray(e["theta"], dtype="float64"), n_train=int(e["n_train"]), nll=float(e["nll"]),
        converged=bool(e["converged"]), message=e.get("message", ""), nit=int(e.get("nit", 0)))
    b["emos_cfg"] = _cfg(EmosPlusConfig, man["configs"]["emos_plus"])

    lg = LgbmResidual(_cfg(GbmConfig, man["configs"]["gbm"]))
    lg.booster = lgb.Booster(model_file=str(ad / "lgbm_residual.txt"))
    lg.n_rounds = int(man["heads"]["lgbm_residual"]["n_rounds"])
    b["lgbm_residual"] = lg

    cb = CatBoostResidual(_cfg(GbmConfig, man["configs"]["gbm"]))
    cb.model = CatBoostClassifier()
    cb.model.load_model(str(ad / "catboost_residual.cbm"))
    cb.n_rounds = int(man["heads"]["catboost_residual"]["n_rounds"])
    b["catboost_residual"] = cb

    for name, cls, cfgcls, dims_key in (("mlx_dist_net", MlxDistNet, MlxConfig, "mlx_dist_net"),
                                        ("hurdle_bqn_raw", HurdleBqn, HurdleConfig, "hurdle_bqn_raw")):
        m = cls(_cfg(cfgcls, man["configs"][dims_key]))
        z = np.load(ad / f"{name}_std.npz")
        m.ev_mu, m.ev_sd, m.br_mu, m.br_sd = z["ev_mu"], z["ev_sd"], z["br_mu"], z["br_sd"]
        if name == "mlx_dist_net":
            m.nwp_fill = float(z["fill"][0])
        else:
            m.cons_fill = float(z["fill"][0])
        dims = man["heads"][name]["input_dims"]
        m.net = m._build(int(dims["n_ev"]), int(dims["n_br"]))
        _load_mlx_weights(m.net, ad / f"{name}.safetensors")
        m.n_rounds = int(man["heads"][name]["n_rounds"])
        b[name] = m

    st = man["meta_stack"]
    hs = HybridStack(list(st["base_cols"]), _cfg(StackConfig, man["configs"]["stack"]))
    hs.hours_ = np.asarray(st["hours"], dtype=int)
    hs.W = np.asarray([list(st["weights"][str(int(h))].values()) for h in st["hours"]], dtype="float64")
    # column order check
    for i, h in enumerate(st["hours"]):
        hs.W[i] = [st["weights"][str(int(h))][c] for c in st["base_cols"]]
    hs.fitted = bool(st["fitted"])
    b["stack"] = hs
    b["aci_tau"] = float(man["aci"]["tau_frozen"])
    return b


def predict_frozen_d0_rev(df: pd.DataFrame, artifact_dir: Path | str = DEFAULT_ARTIFACT_DIR,
                         bundle: dict | None = None) -> pd.DataFrame:
    """Return df's index-aligned frame with p_emos_plus, p_lgbm_residual, p_catboost_residual, p_mlx_dist_net,
    p_hurdle_bqn_raw, p_hurdle_bqn (ACI-tempered with the frozen tau) and p_h5_stack."""
    b = bundle if bundle is not None else load_frozen_d0_rev(artifact_dir)
    te = df
    out = pd.DataFrame(index=te.index)
    out["p_emos_plus"] = predict_markets(b["emos_plus"], te.drop_duplicates(KEY), te).to_numpy()
    tem = te["p_market"].notna().to_numpy()
    for name in ("lgbm_residual", "catboost_residual", "mlx_dist_net", "hurdle_bqn_raw"):
        p = np.full(len(te), np.nan)
        if tem.any():
            p[tem] = b[name].predict(te[tem])
        out[f"p_{name}"] = p

    # ACI tempering exactly as rolling_5heads: only events whose raw hurdle probs are all present
    p_cal = np.full(len(te), np.nan)
    raw_ok = np.isfinite(out["p_hurdle_bqn_raw"].to_numpy())
    if raw_ok.any():
        blk = te[raw_ok]
        ok = blk.groupby(KEY)["p_market"].transform(lambda s: s.notna().all()).to_numpy(dtype=bool)
        # an event is tempered iff every bracket row of the event has a raw prediction
        rawser = pd.Series(out["p_hurdle_bqn_raw"].to_numpy()[raw_ok], index=blk.index)
        ok = rawser.groupby([blk["event_ticker"], blk["as_of_ts"]]).transform(lambda s: s.notna().all()).to_numpy(dtype=bool)
        bb = blk[ok]
        if not bb.empty:
            vals = temper(rawser.loc[bb.index].to_numpy(), event_codes(bb), b["aci_tau"])
            pos = te.index.get_indexer(bb.index)
            p_cal[pos] = vals
    out["p_hurdle_bqn"] = p_cal

    sdf = te[["event_ticker", "as_of_ts", "local_hour", "p_market"]].copy()
    for h in HEADS5:
        sdf[f"p_{h}"] = out[f"p_{h}"].to_numpy()
    out["p_h5_stack"] = b["stack"].predict(sdf)
    return out
