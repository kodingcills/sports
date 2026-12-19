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

__all__ = ["MetarTemps", "parse_metar_temps", "HFMETAR_ABSENT_STATIONS"]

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
