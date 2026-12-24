#!/usr/bin/env python3
"""Track 1: aggregate Open-Meteo Previous-Runs hourly temps to station x LST-climate-day daily maxima,
and build causal multi-NWP fusion / spread / disagreement features for the <= 2026-12-18 KXHIGH dev frame.

Lead semantics (Open-Meteo docs): t_dayK(valid=T) = value predicted 24*K hours before T, i.e. from a run
initialized at or before T - 24K h.  Output: data/track1_multinwp/multinwp_features.parquet
"""
from __future__ import annotations
import datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd

REPO = Path("/Users/tofuinparis/Projects/sports")
OUT = REPO / "data/track1_multinwp"
DEV_END = dt.date(2026, 12, 18)
LST_OFF = {
    "KNYC": -5, "KMDW": -6, "KMIA": -5, "KAUS": -6, "KLAX": -8, "KDEN": -7, "KPHL": -5, "KATL": -5,
    "KBOS": -5, "KDCA": -5, "KDFW": -6, "KHOU": -6, "KSEA": -8, "KSFO": -8, "KPHX": -7, "KLAS": -8,
    "KMSP": -6, "KSAT": -6, "KOKC": -6, "KMSY": -6, "KSAN": -8, "KEWR": -5, "KTTN": -5, "KSDF": -5,
}
SHORT = {"ecmwf_ifs025": "ifs", "ecmwf_aifs025_single": "aifs", "gfs_global": "gfs", "gfs_hrrr": "hrrr",
         "ncep_nbm_conus": "nbm", "icon_global": "icon", "gem_global": "gem"}


def daily_max() -> pd.DataFrame:
    H = pd.read_parquet(OUT / "openmeteo_prevruns_hourly.parquet")
    H["off"] = H.station_id.map(LST_OFF)
    lst = H.time_utc + pd.to_timedelta(H.off, unit="h")
    H["climate_date"] = lst.dt.date
    H["model"] = H.model.map(SHORT)
    H = H[(H.climate_date >= dt.date(2025, 5, 16)) & (H.climate_date <= DEV_END)]
    g = H.groupby(["station_id", "climate_date", "model"])
    D = g.agg(n_hours=("time_utc", "size"), n0=("t_day0", "count"), n1=("t_day1", "count"), n2=("t_day2", "count"),
              d0=("t_day0", "max"), d1=("t_day1", "max"), d2=("t_day2", "max")).reset_index()
    for k, n in (("d0", "n0"), ("d1", "n1"), ("d2", "n2")):
        D.loc[D[n] < 20, k] = np.nan
    W = D.pivot_table(index=["station_id", "climate_date"], columns="model", values=["d0", "d1", "d2"])
    W.columns = [f"om_{m}_{k}" for k, m in W.columns]
    return W.reset_index()


def main():
    W = daily_max()
    W.to_parquet(OUT / "openmeteo_daily_max.parquet", index=False)
    print("daily max rows", len(W), "cols", len(W.columns))
    cov = W.drop(columns=["station_id", "climate_date"]).notna().mean().round(3)
    print(cov.to_string())


# ----------------------------------------------------------------------------- features
BC_LAG_DAYS = 2      # station bias uses settled labels up to climate_date - 2 (strictly causal)
BC_MIN_N = 20
BC_WINDOW = 60
OM_D2 = ["ifs", "aifs", "gfs", "icon", "gem", "nbm"]
OM_D1 = ["ifs", "aifs", "gfs", "icon", "gem", "nbm", "hrrr"]
DISK_PHYS = ["nbm_tmax_f", "nbs_tmax_f", "nbe_tmax_f", "hrrr_day_max_f", "gefs_mean_f", "lamp_max_f", "gfsmos_tmax_f"]


def causal_bias_correct(E: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Per station x model: subtract rolling median error over the previous BC_WINDOW station-days whose
    climate_date <= this climate_date - BC_LAG_DAYS."""
    E = E.sort_values(["station_id", "climate_date"]).reset_index(drop=True)
    out = {}
    for c in cols:
        res = np.full(len(E), np.nan)
        for st, idx in E.groupby("station_id").groups.items():
            idx = np.asarray(idx)
            dts = pd.to_datetime(E.loc[idx, "climate_date"]).to_numpy()
            err = (E.loc[idx, c] - E.loc[idx, "label_f"]).to_numpy(dtype="float64")
            for j in range(len(idx)):
                cut = dts[j] - np.timedelta64(BC_LAG_DAYS, "D")
                ok = (dts <= cut) & np.isfinite(err)
                past = err[ok][-BC_WINDOW:]
                b = np.median(past) if len(past) >= BC_MIN_N else 0.0
                res[idx[j]] = E.loc[idx[j], c] - b
        out[c + "_bc"] = res
    for k, v in out.items():
        E[k] = v
    return E


def build_features() -> pd.DataFrame:
    import sys
    sys.path.insert(0, str(REPO / "research"))
    import train_wn3_d0_00z as T
    df, _ = T.load_unified_with_d0_00z_and_rev()
    df = df[df.climate_date <= DEV_END].copy()
    df["climate_date"] = pd.to_datetime(df.climate_date).dt.date
    W = pd.read_parquet(OUT / "openmeteo_daily_max.parquet")
    W["climate_date"] = pd.to_datetime(W.climate_date).dt.date
    # station-day label for bias correction
    sd = df.drop_duplicates(["station_id", "climate_date"])[["station_id", "climate_date", "label_f"]].copy()
    sd = sd.merge(W, on=["station_id", "climate_date"], how="left")
    raw = [f"om_{m}_d2" for m in OM_D2] + [f"om_{m}_d1" for m in OM_D1]
    sd = causal_bias_correct(sd, raw)
    keep = ["station_id", "climate_date"] + raw + [c + "_bc" for c in raw]
    X = df.merge(sd[keep], on=["station_id", "climate_date"], how="left")
    assert len(X) == len(df)

    def stats(prefix, cols):
        A = X[cols].to_numpy(dtype="float64")
        X[f"{prefix}_n"] = np.isfinite(A).sum(axis=1)
        with np.errstate(all="ignore"):
            X[f"{prefix}_mean"] = np.nanmean(A, axis=1)
            X[f"{prefix}_median"] = np.nanmedian(A, axis=1)
            X[f"{prefix}_std"] = np.nanstd(A, axis=1)
            X[f"{prefix}_range"] = np.nanmax(A, axis=1) - np.nanmin(A, axis=1)
            X[f"{prefix}_iqr"] = np.nanpercentile(A, 75, axis=1) - np.nanpercentile(A, 25, axis=1)

    # Causal multi-NWP set: bias-corrected d2 (Open-Meteo) + in-house causal physical guidance on disk
    d2bc = [f"om_{m}_d2_bc" for m in OM_D2]
    stats("mn2", d2bc + DISK_PHYS)
    X["mn2_mean_minus_mkt"] = X["mn2_mean"] - X["mkt_mean"]
    X["mn2_median_minus_mkt"] = X["mn2_median"] - X["mkt_mean"]
    X["mn2_mean_minus_nbm"] = X["mn2_mean"] - X["nbm_tmax_f"]
    X["mn2_ifs_minus_gfs"] = X["om_ifs_d2_bc"] - X["om_gfs_d2_bc"]
    X["mn2_aifs_minus_ifs"] = X["om_aifs_d2_bc"] - X["om_ifs_d2_bc"]
    X["mn2_icon_minus_ifs"] = X["om_icon_d2_bc"] - X["om_ifs_d2_bc"]
    X["mn2_nbmom_minus_nbm"] = X["om_nbm_d2_bc"] - X["nbm_tmax_f"]
    X["mn2_std_ratio_nbmsd"] = X["mn2_std"] / X["nbm_sd_f"].clip(lower=0.5)
    # WN3 disagreement
    X["wn3_minus_mn2"] = X["wn3_tmax_mean_f"] - X["mn2_mean"]
    X["wn3_minus_mn2_abs"] = X["wn3_minus_mn2"].abs()
    allc = d2bc + DISK_PHYS + ["wn3_tmax_mean_f"]
    stats("mn2w", allc)
    sgn = np.sign(X[allc].sub(X["mkt_mean"], axis=0).to_numpy(dtype="float64"))
    X["mn2w_sign_agree_mkt"] = np.abs(np.nanmean(sgn, axis=1))
    # regime shift: multi-model day2 -> day1 revision (day1 possibly leaky at 06h -> upper bound arm only)
    for m in OM_D2:
        X[f"om_{m}_rev21"] = X[f"om_{m}_d1_bc"] - X[f"om_{m}_d2_bc"]
    rv = [f"om_{m}_rev21" for m in OM_D2]
    X["mn_rev21_mean"] = X[rv].mean(axis=1)
    X["mn_rev21_std"] = X[rv].std(axis=1)
    X["mn_rev21_agree"] = np.abs(np.sign(X[rv].to_numpy(dtype="float64")).mean(axis=1))
    d1bc = [f"om_{m}_d1_bc" for m in OM_D1]
    stats("mn1", d1bc + DISK_PHYS)
    X["mn1_mean_minus_mkt"] = X["mn1_mean"] - X["mkt_mean"]
    X["wn3_minus_mn1"] = X["wn3_tmax_mean_f"] - X["mn1_mean"]

    # bracket-level: multi-model Gaussian bracket prob (sd from inter-model spread, floored)
    lo = X["floor_strike"].to_numpy(dtype="float64")
    hi = X["cap_strike"].to_numpy(dtype="float64")
    stype = X["strike_type"].astype(str).to_numpy()
    import train_wn3_d0_00z as T2
    for tag in ("mn2", "mn1"):
        sd_ = np.clip(np.maximum(X[f"{tag}_std"].to_numpy(dtype="float64"), 1.5), 1.5, 15.0)
        mu = X[f"{tag}_mean"].to_numpy(dtype="float64")
        b_rel, p = T2.gaussian_bracket_prob(mu, sd_ * 2.563103, lo, hi, stype)
        X[f"b_rel_{tag}"] = b_rel
        X[f"b_p_{tag}"] = np.where(np.isfinite(mu), p, np.nan)
        X[f"b_p_{tag}_minus_mkt"] = X[f"b_p_{tag}"] - X["p_market"]

    feat_cols = [c for c in X.columns if c.startswith(("om_", "mn2", "mn1", "mn_rev", "wn3_minus_mn", "b_rel_mn", "b_p_mn"))]
    out = X[["snapshot_id", "station_id", "climate_date", "local_hour"] + feat_cols].copy()
    out.to_parquet(OUT / "multinwp_features.parquet", index=False)
    print("features", out.shape)
    return out


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "features":
        build_features()
    else:
        main()
