"""Challenger v1.2 feature groups (no heavy imports); registered in ``features.v11_names.GROUPS``.

* ``lamp`` -- hourly GFS LAMP (newest HH:30Z bulletin available at the decision, plus the one before it):
              implied LST-day max, hourly TMP path / slope, time to the forecast peak, dew-point depression
              at the peak, sky cover / ceiling over the next 6 h, revision vs the previous bulletin, departure
              from the multi-source consensus, and now-cast error against the latest observation.
* ``ifs``  -- ECMWF IFS 0.25 deg deterministic 00Z / 12Z open data at the nearest grid point: daytime max of
              ``mx2t3`` (15Z..24Z of the climate date), upside over the running max, IFS minus NBM and minus
              the consensus (disagreement), 21Z dew-point depression, 12-h cycle-to-cycle revision.

All columns are station-specific physics and carry no station identity, so they are usable unchanged in
the city-agnostic mode (``+agn``).
"""

from __future__ import annotations

LAMP_EVENT = [
    "has_lamph", "lamph_age_h", "lamph_now_f", "lamph_rem_max_f", "lamph_imp_max_f", "lamph_up_f",
    "lamph_slope3_f", "lamph_h_to_peak", "lamph_dpd_peak_f", "lamph_cld_6h", "lamph_cig_6h", "lamph_rev_f",
    "lamph_minus_cons_f", "lamph_now_err_f",
]
LAMP_BRACKET = ["b_lamph_dist_f"]
IFS_EVENT = [
    "has_ifs", "ifs_age_h", "ifs_max_f", "ifs_up_f", "ifs_minus_nbm_f", "ifs_minus_cons_f", "ifs_dpd_f", "ifs_rev_f",
]
IFS_BRACKET = ["b_ifs_dist_f"]
GROUPS = {
    "lamp": {"event": LAMP_EVENT, "bracket": LAMP_BRACKET},
    "ifs": {"event": IFS_EVENT, "bracket": IFS_BRACKET},
}
V12_EVENT_COLUMNS = LAMP_EVENT + IFS_EVENT
V12_BRACKET_COLUMNS = LAMP_BRACKET + IFS_BRACKET
AVAIL_COLUMNS = ["lamph_avail", "lamph_prev_avail", "ifs_avail", "ifs_prev_avail"]
