"""Render the tables of the place-versus-time report from the scored JSON (no number is typed by hand).

    python -m sports.placetime.report --json research/reports/place_vs_time_diag_results.json --out <tables.md>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from sports.spatial17.report import CITY_NAME as CITY17, ci_num, ci_usd, num, pct, usd

CITY_NAME = {**CITY17, "KXHIGHNY": "New York (KNYC)", "KXHIGHCHI": "Chicago (KMDW)", "KXHIGHMIA": "Miami (KMIA)",
             "KXHIGHAUS": "Austin (KAUS)", "KXHIGHDEN": "Denver (KDEN)", "KXHIGHPHIL": "Philadelphia (KPHL)",
             "KXHIGHLAX": "Los Angeles (KLAX)"}
CELL_ORDER = ("T7", "T5", "T2", "P13", "L13", "L17", "E5", "E5p", "E5s", "M5")
CELL_LABEL = {
    "T7": "**T7 = Arm T**: 5 dev + PHL/LAX, 2026-08-21..12-18", "T5": "T5: 5 dev, late", "T2": "T2: PHL + LAX, late",
    "P13": "**P13 = Arm P**: 13 older unseen, 2026-01..08-20", "L13": "L13: same 13, late (consumed 17-city)",
    "L17": "L17: all 17, late (published)", "E5": "E5: 5 dev, 2025-05-16..2026-08-20", "E5p": "E5p: E5 on P13's dates",
    "E5s": "E5s: E5 on 2025-08-21..12-18", "M5": "M5: 5 dev, frozen OOF M3 frame (M3 + A)",
}
IN_SAMPLE = {"E5", "E5p", "E5s"}


def cents(c, d=2) -> str:
    return ci_num(c, d, True, 1.0, "c")


def contrast_row(name: str, c: dict) -> str:
    return (f"| {name} | {c['a_cell']} {c['a_maker']} − {c['b_cell']} {c['b_maker']} | {c['pairing']} | "
            f"{num(c['a'], 2)}c / {num(c['b'], 2)}c | {cents(c)} | {c['p_le_0']:.3f} |")


def tables(r: dict) -> str:
    L: list[str] = []
    v = r["verdict"]
    L += ["### Decision rule (pre-registered)", "", f"**Verdict: {v['call']}**", "",
          "| Outcome | Condition | Holds |", "|---|---|---|"]
    for k, chk in v["checks"].items():
        for cond, ok in chk.items():
            L.append(f"| {k} | {cond} | {'✓' if ok else '✗'} |")
    L += ["", "### Rule contrasts (dummy = model-free mid + Component A; AS = adverse selection per fill)", "",
          "| Id | Cells | Pairing | Cell a / cell b | Difference [95% CI] | P(Δ ≤ 0) |", "|---|---|---|---|---|---|"]
    lab = {"tau": "τ (AS)", "tau_usd": "τ$ (net per city-day)", "pi": "π (AS)", "pi_prime": "π′ (AS)", "tau13": "τ13 (AS)"}
    for k, c in r["contrasts"].items():
        L.append(contrast_row(lab[k], c))
    L += ["", "### Reported contrasts (not in the rule)", "",
          "| Contrast | Cells | Pairing | Cell a / cell b | Difference [95% CI] | P(Δ ≤ 0) |", "|---|---|---|---|---|---|"]
    for k, c in r["reported_contrasts"].items():
        unit = "c/city-day" if c["stat"] == "pcd" else "c/fill"
        L.append(contrast_row(f"{k} [{unit}]", c))
    L += ["", "### Cells: Component A makers (anchors 06 / 10 / 14, one book per city, unit size, held to settlement)", "",
          "| Cell | Dates / city-days | d1 status | d1 + A P&L [95% CI] | Stake | ROI [95% CI] | Fills | AS/fill [95% CI] | "
          "$ per city-day | Dummy P&L [95% CI] | Dummy AS/fill [95% CI] | Dummy ROI | d1 + A − dummy [95% CI] |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for k in CELL_ORDER:
        if k not in r["cells"]:
            continue
        c = r["cells"][k]
        a, d = c["makers"]["d1_A"], c["makers"]["mid_A"]
        flag = " ⚠ in-sample" if k in IN_SAMPLE else ""
        L.append(f"| {CELL_LABEL[k]} | {c['n_dates']} / {c['city_days']:,} | {c['d1_status']}{flag} | {ci_usd(a['pnl'])} | "
                 f"${a['stake']:,.2f} | {pct(a['roi'])} | {a['fills']:,} | {cents(a['adverse_c_per_fill'])} | "
                 f"{cents(a['pnl_per_city_day_c'])} | {ci_usd(d['pnl'])} | {cents(d['adverse_c_per_fill'])} | "
                 f"{pct(d['roi'])} | {ci_usd(c['paired_d1A_minus_midA']['pnl'])} |")
    L += ["", "### Cells: forecast edge and flat taker", "",
          "| Cell | Event snapshots | Event Δ LL vs market [95% CI] | Taker trades | Taker P&L [95% CI] | Taker stake | "
          "Taker ROI [95% CI] | Fees | Half-spread paid |", "|---|---|---|---|---|---|---|---|---|"]
    for k in CELL_ORDER:
        if k not in r["cells"]:
            continue
        c = r["cells"][k]
        t = c["taker"]
        flag = " ⚠" if k in IN_SAMPLE else ""
        L.append(f"| {CELL_LABEL[k]}{flag} | {c['event_snapshots']:,} | {ci_num(c['event_dll'])} | {t['trades']:,} | "
                 f"{ci_usd(t['pnl'])} | ${t['stake']:,.2f} | {pct(t['roi'])} | ${t['fees']:,.2f} | "
                 f"${t['half_spread_paid']:,.2f} |")
    L += ["", "### Time of day (Component A makers)", "",
          "| Cell | Anchor | d1 + A P&L [95% CI] | d1 + A AS/fill [95% CI] | Fills | Fill rate | Dummy P&L [95% CI] | "
          "Dummy AS/fill [95% CI] | Taker P&L [95% CI] | Event Δ LL |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k in ("T7", "P13", "L13", "E5", "M5"):
        c = r["cells"][k]
        for h in ("06:00", "10:00", "14:00"):
            a, d = c["per_anchor"]["d1_A"][h], c["per_anchor"]["mid_A"][h]
            L.append(f"| {k} | {h} | {ci_usd(a['pnl'])} | {cents(a['adverse_c_per_fill'])} | {a['fills']:,} | "
                     f"{ci_num(a['fill_rate'], 1, False, 100.0, '%')} | {ci_usd(d['pnl'])} | "
                     f"{cents(d['adverse_c_per_fill'])} | {ci_usd(c['taker_per_anchor'][h]['pnl'])} | "
                     f"{ci_num(c['event_dll_per_anchor'][h])} |")
    for k in ("T7", "P13"):
        c = r["cells"][k]
        L += ["", f"### Per city: {CELL_LABEL[k]}", "",
              "| City | Event Δ LL [95% CI] | Taker P&L [95% CI] | d1 + A P&L [95% CI] | d1 + A ROI | d1 + A AS/fill | "
              "Fills | Dummy P&L [95% CI] | Dummy AS/fill |", "|---|---|---|---|---|---|---|---|---|"]
        for city in sorted(c["per_city"]["d1_A"], key=lambda x: CITY_NAME.get(x, x)):
            a, d = c["per_city"]["d1_A"][city], c["per_city"]["mid_A"][city]
            L.append(f"| {CITY_NAME.get(city, city)} | {ci_num(c['event_dll_per_city'][city])} | "
                     f"{ci_usd(c['taker_per_city'][city]['pnl'])} | {ci_usd(a['pnl'])} | {pct(a['roi'])} | "
                     f"{cents(a['adverse_c_per_fill'])} | {a['fills']:,} | {ci_usd(d['pnl'])} | "
                     f"{cents(d['adverse_c_per_fill'])} |")
    L += ["", "### Per city, dummy adverse selection across cells (c/fill, point estimates)", "",
          "| City | E5 | M5 | T7 | P13 | L13 |", "|---|---|---|---|---|---|"]
    cities = sorted({x for k in ("E5", "M5", "T7", "P13", "L13") for x in r["cells"][k]["per_city"]["mid_A"]},
                    key=lambda x: CITY_NAME.get(x, x))
    for city in cities:
        row = []
        for k in ("E5", "M5", "T7", "P13", "L13"):
            pc = r["cells"][k]["per_city"]["mid_A"].get(city)
            row.append(num(pc["adverse_c_per_fill"]["est"], 2) if pc else "")
        L.append(f"| {CITY_NAME.get(city, city)} | " + " | ".join(row) + " |")
    L += ["", "### Capital and ROI (Component A rows; stakes are not additive across cells)", "",
          "| Cell | Row | Filled contracts | Total stake | Peak stake on one date | Net P&L | ROI [95% CI] | Max drawdown | Worst event |",
          "|---|---|---|---|---|---|---|---|---|"]
    for k in ("T7", "P13", "L13", "E5", "M5"):
        c = r["cells"][k]
        for mk, nm in (("d1_A", "M3 + A (OOF)" if k == "M5" else "d1 + A"), ("mid_A", "dummy mid + A")):
            a = c["makers"][mk]
            L.append(f"| {k} | {nm} | {a['contracts']:,} | ${a['stake']:,.2f} | ${a['peak_stake_per_date']:.2f} | "
                     f"{usd(a['pnl']['est'])} | {pct(a['roi'])} | ${a['max_drawdown']['est']:.2f} | "
                     f"${(a['wc_event'] or 0):.2f} |")
        t = c["taker"]
        L.append(f"| {k} | flat taker | {t['contracts']:,} | ${t['stake']:,.2f} | ${t['peak_stake_per_date']:.2f} | "
                 f"{usd(t['pnl']['est'])} | {pct(t['roi'])} | ${t['max_drawdown']['est']:.2f} | — |")
    g = r["leakage_gate"]
    L += ["", "### Leakage gate", "", f"Passed: **{g['passed']}**", "", "| Check | Result |", "|---|---|"]
    for k, ok in g["checks"].items():
        L.append(f"| {k} | {'✓' if ok else '✗'} |")
    for st, runs in g["g1"].items():
        for cut, x in runs.items():
            pl = x.get("planted_leak_controls") or {}
            L.append(f"| G1 {st} @ {cut}: {x.get('event_snapshots')} event snapshots, {len(x.get('stations') or [])} "
                     f"stations, {x.get('trials')} trials | digest `{(x.get('digest') or '')[:16]}…`; "
                     + "; ".join(f"{k}: {'caught' if v['caught'] else 'NOT caught'}" for k, v in pl.items()) + " |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).write_text(tables(json.loads(Path(a.json).read_text())))


if __name__ == "__main__":
    main()
