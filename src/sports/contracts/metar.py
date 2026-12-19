"""0.1 C temperature groups from raw METAR / HFMETAR text.

Probe 2 (research/spikes/probe-2-weather-archive) found:
  * IEM ``tmpf`` follows the 0.1 C T-group when present, but the whole-C body
    temperature rounds to a different integer F than the T-group on ~40% of
    hourly rows, so the body must never feed the running max.
  * 5-min HFMETAR rows have ``tmpf = M`` on 100% of rows; the T-group must be
    parsed from the raw text. KNYC has no HFMETAR at all.
  * The 6-hour max group ``1snnn`` (0.1 C, in the RMK section) is not
    returned as a column by asos.py and must be parsed from the text.

Values are returned as integer tenths of C, the storage unit for every
running-max column; convert with ``bracket_math.tenth_c_to_f``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

__all__ = ["MetarTemps", "MetarWeather", "parse_metar_temps", "parse_metar_weather", "HFMETAR_ABSENT_STATIONS"]

# Probe 2: "No HFMETAR rows for KNYC."
HFMETAR_ABSENT_STATIONS = frozenset({"KNYC"})

# Same patterns as probe_iem.py; the dew-point half of the T-group is optional.
_T_RE = re.compile(r"\bT([01])(\d{3})(?:([01])(\d{3}))?\b")
_SIX_HR_MAX_RE = re.compile(r"\b1([01])(\d{3})\b")
_BODY_RE = re.compile(r"\s(M?\d\d)/(M?\d\d|//)?(?=\s|$)")


@dataclass(frozen=True)
class MetarTemps:
    tgroup_tenth_c: int | None
    dewpoint_tenth_c: int | None
    body_whole_c: int | None
    six_hr_max_tenth_c: int | None
    is_hfmetar: bool


def _signed(sign: str, digits: str) -> int:
    return (-1 if sign == "1" else 1) * int(digits)


def parse_metar_temps(raw: str) -> MetarTemps:
    """Parse T-group (Tsnnnsnnn), body TT/DD and RMK 6-hr max (1snnn).

    ``T00831017`` -> tgroup 83 (8.3 C), dew point -17; ``10089`` -> 89.
    """
    body_part, _, rmk = raw.partition(" RMK")
    t = _T_RE.search(rmk) if rmk else None
    tg = _signed(t.group(1), t.group(2)) if t else None
    dp = _signed(t.group(3), t.group(4)) if t and t.group(3) else None
    b = _BODY_RE.findall(body_part)
    body = None
    if b:
        tok = b[-1][0]
        body = (-1 if tok.startswith("M") else 1) * int(tok.lstrip("M"))
    s = _SIX_HR_MAX_RE.search(rmk) if rmk else None
    six = _signed(s.group(1), s.group(2)) if s else None
    return MetarTemps(tg, dp, body, six, "MADISHF" in raw)


# --------------------------------------------------------------------------
# Weather groups for intraday physics features (Milestone 2). Parsed from the
# row's own raw text at feature time, so a perturbed or deleted future row can
# never contribute (no derived table outside the point-in-time store).
# --------------------------------------------------------------------------
_WIND_RE = re.compile(r"\s(\d{3}|VRB)(\d{2,3})(?:G(\d{2,3}))?KT\b")
_SKY_RE = re.compile(r"\b(CLR|SKC|NSC|NCD|FEW|SCT|BKN|OVC|VV)(\d{3}|///)?")
# Okta-midpoint cover fractions: FEW 1-2/8, SCT 3-4/8, BKN 5-7/8, OVC/VV 8/8.
SKY_COVER_FRACTION = {"CLR": 0.0, "SKC": 0.0, "NSC": 0.0, "NCD": 0.0, "FEW": 0.1875, "SCT": 0.4375,
                      "BKN": 0.75, "OVC": 1.0, "VV": 1.0}


@dataclass(frozen=True)
class MetarWeather:
    wind_dir_deg: float | None  # None when variable (VRB) or calm/missing
    wind_speed_kt: float | None
    wind_gust_kt: float | None
    sky_cover: float | None  # max layer cover fraction, None when no sky group
    dewpoint_tenth_c: int | None  # T-group dew point, else body dew point x 10


def parse_metar_weather(raw: str) -> MetarWeather:
    """Wind (``dddffGggKT``), sky layers and dew point from one METAR/HFMETAR string."""
    body, _, rmk = raw.partition(" RMK")
    w = _WIND_RE.search(" " + body)
    wd = ws = wg = None
    if w:
        ws = float(int(w.group(2)))
        wg = float(int(w.group(3))) if w.group(3) else None
        wd = None if w.group(1) == "VRB" or ws == 0 else float(int(w.group(1)))
    layers = [SKY_COVER_FRACTION[m.group(1)] for m in _SKY_RE.finditer(body)]
    sky = max(layers) if layers else None
    t = parse_metar_temps(raw)
    dp = t.dewpoint_tenth_c
    if dp is None:
        b = _BODY_RE.findall(body)
        if b and b[-1][1] and b[-1][1] != "//":
            tok = b[-1][1]
            dp = (-1 if tok.startswith("M") else 1) * int(tok.lstrip("M")) * 10
    return MetarWeather(wd, ws, wg, sky, dp)
