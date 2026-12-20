"""Challenger v1.1 feature groups and composite feature-set names (no heavy imports).

A composite name is a base set followed by ``+group`` tokens, e.g. ``m3+intra+afd+ens+agn``:

* ``intra`` -- intraday physics and censoring from the 5-min HFMETAR / hourly METAR stream and solar geometry
* ``afd``   -- deterministic lexicon flags of the newest NWS Area Forecast Discussion
* ``ens``   -- NBM quantile-mapped TMAX percentiles, multi-source skew / disagreement, bracket-edge proximity
* ``stn``   -- station descriptors: static physical (latitude, elevation, water proximity) and walk-forward
               dynamic (rolling forecast bias / error spread, recent climate, diurnal range, peak hour)
* ``agn``   -- city-agnostic mode: implies ``stn``, drops the city id (``city_code``), the station-keyed
               onshore sector features and the CatBoost station categorical; EMOS+ drops city intercepts

``FEATURE_SETS`` in ``features.store`` resolves such names on first use (``compose``), so every model
that takes a ``feature_set`` name accepts them unchanged; ``m2`` and ``m3`` are untouched.
"""

from __future__ import annotations

from .v12_names import GROUPS as _V12_GROUPS

INTRA_EVENT = [
    "tslope_30m", "tslope_1h", "tslope_2h", "tslope_3h", "tcurv_1h3h", "t_drop_15m", "min_since_tmax",
    "max_1h_minus_daymax", "peaked", "n_obs_1h", "dew_trend_3h", "wind_shift_3h", "wind_speed_trend_3h",
    "alt_trend_3h", "sky_trend_3h", "ceiling_kft", "vis_sm", "wx_precip", "wx_ts", "wx_fog",
    "sun_elev_deg", "sun_noon_elev_deg", "h_since_solar_noon", "h_to_sunset", "insol_rem_frac", "day_len_h",
]
AFD_EVENT = [
    "has_afd", "afd_age_h", "afd_lowconf", "afd_highconf", "afd_disagree", "afd_seabreeze", "afd_front_timing",
    "afd_front", "afd_fog_stratus", "afd_convective", "afd_bust", "afd_guid_warm", "afd_guid_cool",
    "afd_downslope", "afd_heat", "afd_caa", "afd_waa", "afd_clouds", "afd_update", "afd_n_flags",
]
ENS_EVENT = [
    "has_qmd", "qmd_q50_f", "qmd_iqr_f", "qmd_w80_f", "qmd_skew", "qmd_q50_minus_nbm", "qmd_up_q50",
    "qmd_up_q90", "qmd_p_below_mt", "qmd_age_h", "cons_skew", "cons_mad_f", "mos_minus_dyn",
    "cons_edge_dist_f", "qmd_edge_dist_z",
]
ENS_BRACKET = ["b_p_qmd", "b_lp_qmd_minus_mkt", "b_z_qmd", "b_edge_dist_q50"]
STN_STATIC = ["stn_lat", "stn_elev_m", "stn_water_logkm", "stn_water_w"]
STN_DYNAMIC = [
    "stn_nbm_bias_30d", "stn_nbm_err_sd_30d", "stn_tmax_mean_30d", "stn_tmax_sd_30d", "stn_dtr_30d",
    "stn_peak_hour_30d", "stn_anom_cons", "hours_to_stn_peak", "onshore_comp_generic",
]
AGN_DROP = ["city_code", "onshore", "onshore_component_kt"]
GROUPS = {
    "intra": {"event": INTRA_EVENT, "bracket": []},
    "afd": {"event": AFD_EVENT, "bracket": []},
    "ens": {"event": ENS_EVENT, "bracket": ENS_BRACKET},
    "stn": {"event": STN_STATIC + STN_DYNAMIC, "bracket": []},
}
# Challenger v1.2 groups (hourly LAMP, ECMWF IFS), appended after the v1.1 groups
GROUPS.update(_V12_GROUPS)
GROUP_ORDER = ("intra", "afd", "ens", "stn", "lamp", "ifs")
V11_EVENT_COLUMNS = INTRA_EVENT + AFD_EVENT + ENS_EVENT + STN_STATIC + STN_DYNAMIC
V11_BRACKET_COLUMNS = ENS_BRACKET


def compose(name: str, base_sets: dict) -> dict:
    """Resolve ``base+group+...`` into {"event", "bracket", "bracket_extra", "agnostic", "groups"}."""
    toks = name.split("+")
    base, groups = toks[0], toks[1:]
    if base not in base_sets or not groups:
        raise KeyError(f"unknown feature set {name!r}")
    unknown = [g for g in groups if g not in GROUPS and g != "agn"]
    if unknown or len(set(groups)) != len(groups):
        raise KeyError(f"feature set {name!r}: unknown or repeated groups {unknown or groups}")
    agn = "agn" in groups
    use = [g for g in GROUP_ORDER if g in groups or (g == "stn" and agn)]
    ev = list(base_sets[base]["event"])
    br = list(base_sets[base]["bracket"])
    extra: list[str] = []
    for g in use:
        ev += [c for c in GROUPS[g]["event"] if c not in ev]
        br += [c for c in GROUPS[g]["bracket"] if c not in br]
        extra += [c for c in GROUPS[g]["bracket"] if c not in extra]
    if agn:
        ev = [c for c in ev if c not in AGN_DROP]
    return {"event": ev, "bracket": br, "bracket_extra": extra, "agnostic": agn, "groups": use + (["agn"] if agn else [])}
