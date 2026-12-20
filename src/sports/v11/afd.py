"""Deterministic lexicon flags for NWS Area Forecast Discussions (no model, no paid API).

Only the sections about the current forecast day are read: SYNOPSIS, UPDATE, NEAR TERM, KEY MESSAGES,
DISCUSSION and SHORT TERM (SHORT TERM is skipped when a NEAR TERM section exists, as at OKX, where it
covers the following days). LONG TERM, AVIATION, MARINE, HYDROLOGY, TIDES, FIRE WEATHER, CLIMATE,
PRELIMINARY POINT TEMPS and the WATCHES/WARNINGS block are dropped. Each flag is 1 when any of its
case-insensitive patterns matches the kept text.
"""

from __future__ import annotations

import re

_HEADER = re.compile(r"^\.([A-Z][A-Z0-9 /\-&]*?)(?:\.\.\.|/|\s*$)", re.M)
KEEP = ("SYNOPSIS", "UPDATE", "NEAR TERM", "KEY MESSAGES", "DISCUSSION", "SHORT TERM")

FLAGS: dict[str, tuple[str, ...]] = {
    "afd_lowconf": (r"\blow(?:er)?[- ]confidence\b", r"\bconfidence (?:is|remains|was) (?:rather |quite |very )?(?:low|limited)\b",
                    r"\bnot (?:very |overly |too )?confident\b", r"\buncertain(?:ty)?\b", r"\btricky\b",
                    r"\bchalleng(?:e|ing)\b", r"\bdifficult\b", r"\btough (?:forecast|call)\b", r"\bhard to\b",
                    r"\bquestionable\b", r"\bless confident\b"),
    "afd_highconf": (r"\bhigh[- ]confidence\b", r"\bconfidence (?:is|remains) (?:fairly |quite |very )?high\b",
                     r"\bgood (?:model )?agreement\b", r"\bin (?:good|excellent|strong) agreement\b",
                     r"\bconfident\b(?! in)"),
    "afd_disagree": (r"\bdisagree(?:ment)?\b", r"\bdiscrepanc(?:y|ies)\b", r"\bmodels? (?:differ|diverge|vary)\b",
                     r"\bspread (?:in|among|between) (?:the )?(?:guidance|models|ensembles?|members)\b",
                     r"\bensemble spread\b", r"\boutliers?\b", r"\bdivergen(?:ce|t)\b", r"\bwide (?:range|spread)\b",
                     r"\bsolutions? (?:differ|vary)\b", r"\binconsisten(?:t|cy|cies)\b", r"\brun[- ]to[- ]run\b",
                     r"\bdifferences? (?:in|between|among) (?:the )?(?:guidance|models|solutions)\b"),
    "afd_seabreeze": (r"\bsea[- ]breeze\b", r"\blake[- ]breeze\b", r"\bmarine (?:layer|influence|air)\b",
                      r"\bonshore (?:flow|winds?)\b", r"\blake (?:cooling|shadow|influence)\b",
                      r"\bbackdoor\b", r"\boff the (?:lake|ocean|water)\b", r"\bgulf breeze\b", r"\bbay breeze\b"),
    "afd_front_timing": (r"\btiming (?:of|with) (?:the |a )?(?:cold |warm |back ?door |occluded )?front",
                         r"\bfront(?:al)? (?:timing|passage)\b", r"\bwind shift\b", r"\bfropa\b",
                         r"\bfront (?:arrives?|moves? through|pushes? through|slows?|stalls?)\b"),
    "afd_front": (r"\b(?:cold|warm|stationary|occluded|back ?door) front\b", r"\bfrontal (?:boundary|zone)\b"),
    "afd_fog_stratus": (r"\bfog\b", r"\bstratus\b", r"\blow (?:clouds|ceilings|stratus)\b", r"\bdrizzle\b"),
    "afd_convective": (r"\bthunderstorms?\b", r"\bconvecti(?:on|ve)\b", r"\bt-?storms?\b", r"\bmcs\b",
                       r"\boutflow\b", r"\bdebris clouds?\b", r"\bsevere\b"),
    "afd_bust": (r"\bbust(?:ed|s)?\b", r"\boverachiev", r"\bunderachiev", r"\bover-?perform", r"\bunder-?perform",
                 r"\bhighs? (?:may|could|might) (?:end up|be|struggle|fall short|top out)",
                 r"\btemp(?:erature)?s? (?:may|could|might) (?:end up|struggle|fall short|overachieve)"),
    "afd_guid_warm": (r"\b(?:nbm|guidance|blend|mos)\b[^.]{0,80}\btoo (?:warm|high|hot)\b",
                      r"\b(?:below|cooler than|under(?:cut)?) (?:the )?(?:nbm|guidance|blend|mos)\b",
                      r"\b(?:lowered|trimmed|shaved|knocked down|nudged down|cut) (?:the )?(?:highs?|high temp|temperatures?|temps?|maxes|max temps?)\b"),
    "afd_guid_cool": (r"\b(?:nbm|guidance|blend|mos)\b[^.]{0,80}\btoo (?:cool|cold|low)\b",
                      r"\b(?:above|warmer than) (?:the )?(?:nbm|guidance|blend|mos)\b",
                      r"\b(?:raised|bumped up|nudged up|increased) (?:the )?(?:highs?|high temp|temperatures?|temps?|maxes|max temps?)\b"),
    "afd_downslope": (r"\bdownslop", r"\bchinook\b", r"\bupslope\b", r"\bmountain wave\b"),
    "afd_heat": (r"\bheat (?:advisory|warning|index|wave)\b", r"\bexcessive heat\b", r"\brecord (?:high|warmth|heat)s?\b",
                 r"\bextreme heat\b"),
    "afd_caa": (r"\bcold (?:air )?advection\b", r"\bcaa\b", r"\bcooler air\b", r"\bcold(?:er)? air mass\b"),
    "afd_waa": (r"\bwarm (?:air )?advection\b", r"\bwaa\b", r"\bwarmer air\b", r"\bwarm(?:er)? air mass\b"),
    "afd_clouds": (r"\bovercast\b", r"\bcloud cover\b", r"\bcloudy\b", r"\bcloud (?:deck|shield)\b", r"\bthick clouds\b"),
}
_COMPILED = {k: [re.compile(p, re.I) for p in v] for k, v in FLAGS.items()}
FLAG_NAMES = list(FLAGS)


def sections(text: str) -> list[tuple[str, str]]:
    """(header, body) for every ``.HEADER...`` section; text before the first header is ``PREAMBLE``."""
    out = []
    ms = list(_HEADER.finditer(text))
    if not ms:
        return [("PREAMBLE", text)]
    out.append(("PREAMBLE", text[:ms[0].start()]))
    for i, m in enumerate(ms):
        end = ms[i + 1].start() if i + 1 < len(ms) else len(text)
        out.append((m.group(1).strip().upper(), text[m.end():end]))
    return out


def relevant_text(text: str) -> str:
    secs = sections(text)
    names = [h for h, _ in secs]
    has_near = any(h.startswith("NEAR TERM") for h in names)
    keep = []
    for h, body in secs:
        if not any(h.startswith(k) for k in KEEP):
            continue
        if h.startswith("SHORT TERM") and has_near:
            continue
        keep.append(body)
    return "\n".join(keep) if keep else text


def flags(text: str) -> dict[str, float]:
    rel = relevant_text(text)
    out = {k: float(any(p.search(rel) for p in pats)) for k, pats in _COMPILED.items()}
    out["afd_update"] = float(any(h.startswith("UPDATE") for h, _ in sections(text)))
    out["afd_n_flags"] = float(sum(out[k] for k in FLAG_NAMES))
    return out
