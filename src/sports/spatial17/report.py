"""Render the tables of the 17-city spatial OOS report from the scored JSON (no number is typed by hand).

    python -m sports.spatial17.report --json reports/spatial-oos-17-cities.json --out <tables.md>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

CITY_NAME = {
    "KXHIGHTLV": "Las Vegas (KLAS)", "KXHIGHTSAN": "San Diego (KSAN)", "KXHIGHTATL": "Atlanta (KATL)",
    "KXHIGHTHOU": "Houston Hobby (KHOU)", "KXHIGHTPHX": "Phoenix (KPHX)", "KXHIGHTNOLA": "New Orleans (KMSY)",
    "KXHIGHTSDF": "Louisville (KSDF)", "KXHIGHTSEA": "Seattle (KSEA)", "KXHIGHTBOS": "Boston (KBOS)",
    "KXHIGHTOKC": "Oklahoma City (KOKC)", "KXHIGHTDAL": "Dallas-Fort Worth (KDFW)", "KXHIGHTDC": "Washington (KDCA)",
    "KXHIGHTSATX": "San Antonio (KSAT)", "KXHIGHTTTN": "Trenton (KTTN)", "KXHIGHTMIN": "Minneapolis (KMSP)",
    "KXHIGHTSFO": "San Francisco (KSFO)", "KXHIGHTEWR": "Newark (KEWR)",
}
REGIMES = ("Coastal", "Inland", "Mountain", "Pacific_coastal", "Atlantic_Gulf_coastal")


def usd(x) -> str:
    if x is None:
        return "—"
    return f"{'−' if x < 0 else '+'}${abs(x):,.2f}"


def ci_usd(c) -> str:
    if not c or c.get("est") is None:
        return "—"
    return f"{usd(c['est'])} [{usd(c['lo'])}, {usd(c['hi'])}]"


def num(x, d=4, sign=True) -> str:
    if x is None:
        return "—"
    return f"{x:+.{d}f}" if sign else f"{x:.{d}f}"


def ci_num(c, d=4, sign=True, scale=1.0, suffix="") -> str:
    if not c or c.get("est") is None:
        return "—"
    f = lambda v: (num(None if v is None else v * scale, d, sign) + suffix)  # noqa: E731
    return f"{f(c['est'])} [{f(c['lo'])}, {f(c['hi'])}]"


def pct(c) -> str:
    return ci_num(c, 1, True, 100.0, "%")


def maker_row(name: str, m: dict) -> str:
    wc = m.get("worst_event_loss") or {}
    return (f"| {name} | {m['orders']:,} / {m['fills']:,} | {ci_usd(m['pnl'])} | ${m['stake']:,.2f} | {pct(m['roi'])} | "
            f"{ci_num(m['net_c_per_fill'], 2, suffix='c')} | {ci_num(m['adverse_c_per_fill'], 2, suffix='c')} | "
            f"{ci_num(m['fill_rate'], 1, False, 100.0, '%')} | {num(m['sharpe_daily']['est'], 3)} | "
            f"${m['max_drawdown']['est']:.2f} | ${wc.get('est', 0) or 0:.2f} | ${m['peak_stake_per_date']:.2f} |")


def taker_row(name: str, t: dict) -> str:
    return (f"| {name} | {t['trades']:,} | {ci_usd(t['pnl'])} | ${t['stake']:,.2f} | {pct(t['roi'])} | "
            f"${t['fees']:.2f} | ${t['half_spread_paid']:.2f} | {ci_num(t['net_c_per_contract'], 2, suffix='c')} | "
            f"{num(t['sharpe_daily']['est'], 3)} | ${t['max_drawdown']['est']:.2f} | ${t['peak_stake_per_date']:.2f} |")


def merge_erratum(r: dict, e: dict) -> dict:
    """The scored result with the erratum's corrected flat-taker blocks (and the B2 cells that read them)."""
    import copy

    m = copy.deepcopy(r)
    m["taker"] = e["taker_corrected"]
    m["verdict"] = e["verdict_corrected_detail"]
    m["verdict_per_city"] = e["verdict_per_city_corrected"]
    m["verdict_per_regime"] = e["verdict_per_regime_corrected"]
    m["_erratum"] = {"scored": e["bars_as_scored"], "corrected": e["bars_corrected"]}
    return m


def render(r: dict, erratum: dict | None = None) -> str:
    out: list[str] = []
    w = out.append
    if erratum is not None:
        r = merge_erratum(r, erratum)
        w("*Flat-taker cells (B2, taker columns and rows) are the erratum's corrected values "
          "(`oos_17_cities_taker_erratum.json`); every other cell is the scored result as ledgered. Bars as scored "
          f"{r['_erratum']['scored']}, corrected {r['_erratum']['corrected']}.*\n")
    v = r["verdict"]
    w("### Pass / fail (pooled over the 17 cities; gating)\n")
    w("| Bar | Rule | Value | Result |")
    w("|---|---|---|---|")
    for c in v["criteria"]:
        val = c["value"]
        if c["id"] == "B1_log_loss":
            s = ci_num(val)
        elif c["id"] == "B2_taker":
            s = f"P&L {ci_usd(val['pnl'])}, ROI {pct(val['roi'])}"
        elif c["id"] == "B3_maker":
            s = f"P&L {ci_usd(val['pnl'])}, worst event ${val['worst_event_loss'].get('est', 0):.2f}"
        else:
            s = ", ".join(f"{k} {'✓' if x else '✗'}" for k, x in val["checks"].items())
        w(f"| {c['id']} | {c['rule']} | {s} | **{'PASS' if c['pass'] else 'FAIL'}** |")
    w(f"| **verdict** | B1, B2, B3 and L must all hold | | **{'PASS' if v['all_pass'] else 'FAIL'}** |\n")

    w("### Pre-registered decompositions (B4–B6; do not change the verdict)\n")
    w("| Hypothesis | Rule | Value | Result |")
    w("|---|---|---|---|")
    for k, h in r["hypotheses"].items():
        val = h["value"]
        if k.startswith("H4"):
            s = ci_num(val)
        elif k.startswith("H5"):
            s = ci_usd(val)
        else:
            s = "; ".join(f"{a}: {ci_num(b, 2, suffix='c')}" for a, b in val.items())
        w(f"| {k} | {h['rule']} | {s} | **{'CONFIRMED' if h['confirmed'] else 'NOT CONFIRMED'}** |")
    w("")

    w("### Execution, pooled (anchors 06 / 10 / 14; unit size; held to settlement)\n")
    w("| Row | Orders / fills | Net P&L [95% CI] | Stake | ROI [95% CI] | Net c/fill | Adverse sel./fill | Fill rate | "
      "Daily Sharpe | Max DD | Worst event | Peak stake / date |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    names = {"d1_A": "**d1 + Component A (B3)**", "mid_A": "mid + Component A (B5 dummy)",
             "d1_maker": "d1 simple maker", "d1_A_shared12": "d1 + A, one shared $12 book"}
    for k, m in r["makers"].items():
        w(maker_row(names.get(k, k), m))
    w("")
    w("| Taker | Trades | Net P&L [95% CI] | Stake (cost + fees) | ROI [95% CI] | Fees | Half-spread paid | "
      "Net c/contract | Daily Sharpe | Max DD | Peak stake / date |")
    w("|---|---|---|---|---|---|---|---|---|---|---|")
    w(taker_row("**d1 flat taker, 06/10/14 (B2)**", r["taker"]["ex17"]))
    w(taker_row("d1 flat taker, all four anchors", r["taker"]["all_anchors"]))
    w(taker_row("d1 flat taker, middle 20–80c only", r["taker"]["middle_zone"]))
    w("")
    w("Paired (same block draws):\n")
    w("| Pair | Δ net P&L [95% CI] | P(Δ ≤ 0) | Δ c/fill | Δ adverse sel. | Δ fill rate |")
    w("|---|---|---|---|---|---|")
    for k, p in r["paired"].items():
        w(f"| {k} | {ci_usd(p['pnl'])} | {p['p_pnl_le_0']:.3f} | {ci_num(p['net_c_per_fill'], 2, suffix='c')} | "
          f"{ci_num(p['adverse_c_per_fill'], 2, suffix='c')} | {ci_num(p['fill_rate'], 1, True, 100.0, 'pp')} |")
    w("")

    b1 = r["bar1"]
    w("### Bar 4: regimes\n")
    w("| Regime | Cities | Event Δ LL [95% CI] | Taker P&L [95% CI] | Taker ROI | Maker (d1 + A) P&L [95% CI] | "
      "Maker ROI | Adverse sel./fill | Fills | Worst event | Dummy (mid + A) P&L [95% CI] | d1 + A − dummy [95% CI] |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    rc = r["meta"]["regime_cities"]
    for g in REGIMES:
        m = r["maker_per_regime"]["d1_A"][g]
        d = r["maker_per_regime"]["mid_A"][g]
        t = r["taker"]["per_regime"][g]
        wc = (m.get("worst_event_loss") or {}).get("est") or 0
        w(f"| {g.replace('_', ' ')} | {len(rc[g])} | {ci_num(b1['per_regime'][g])} | {ci_usd(t['pnl'])} | "
          f"{pct(t['roi'])} | {ci_usd(m['pnl'])} | {pct(m['roi'])} | {ci_num(m['adverse_c_per_fill'], 2, suffix='c')} | "
          f"{m['fills']:,} | ${wc:.2f} | {ci_usd(d['pnl'])} | {ci_usd(r['paired_per_regime']['d1_A - mid_A'][g]['pnl'])} |")
    w(f"\nCoastal − Inland event Δ LL: {ci_num(b1['coastal_minus_inland'])}; Pacific coastal − other coastal: "
      f"{ci_num(b1['pacific_minus_other_coastal'])}.\n")

    w("### Bar 4: per city\n")
    w("| City | Regime | Dates | Event snapshots | Event Δ LL [95% CI] | Taker P&L [95% CI] | Taker ROI | "
      "Maker P&L [95% CI] | Maker ROI | Adverse sel./fill | Fills | Worst event | Dummy P&L | d1 + A − dummy | B1 / B2 / B3 |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    reg_of = {c: g for g in ("Coastal", "Inland", "Mountain") for c in rc[g]}
    for c in r["meta"]["cities"]:
        m = r["maker_per_city"]["d1_A"][c]
        d = r["maker_per_city"]["mid_A"][c]
        t = r["taker"]["per_city"][c]
        wc = (m.get("worst_event_loss") or {}).get("est") or 0
        vc = {x["id"]: x["pass"] for x in r["verdict_per_city"][c]["criteria"]}
        flags = " / ".join("✓" if vc[k] else "✗" for k in ("B1_log_loss", "B2_taker", "B3_maker"))
        w(f"| {CITY_NAME.get(c, c)} | {reg_of.get(c, '?')} | {b1['per_city_dates'].get(c, 0)} | "
          f"{b1['per_city_event_snapshots'].get(c, 0):,} | {ci_num(b1['per_city'][c])} | {ci_usd(t['pnl'])} | "
          f"{pct(t['roi'])} | {ci_usd(m['pnl'])} | {pct(m['roi'])} | {ci_num(m['adverse_c_per_fill'], 2, suffix='c')} | "
          f"{m['fills']:,} | ${wc:.2f} | {usd(d['pnl']['est'])} | {ci_usd(r['paired_per_city']['d1_A - mid_A'][c]['pnl'])} | "
          f"{flags} |")
    w("")

    w("### Bar 6: time of day (local anchor)\n")
    w("| Anchor | Event Δ LL [95% CI] | d1 + A orders / fills | d1 + A P&L [95% CI] | Fill rate | Net c/fill | "
      "Adverse sel./fill [95% CI] | Dummy P&L [95% CI] | d1 + A − dummy | Taker P&L [95% CI] |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for h in ("06:00", "10:00", "14:00"):
        m = r["maker_per_anchor"]["d1_A"][h]
        d = r["maker_per_anchor"]["mid_A"][h]
        t = r["taker"]["per_anchor"][h]
        w(f"| {h} | {ci_num(b1['per_anchor'][h])} | {m['orders']:,} / {m['fills']:,} | {ci_usd(m['pnl'])} | "
          f"{ci_num(m['fill_rate'], 1, False, 100.0, '%')} | {ci_num(m['net_c_per_fill'], 2, suffix='c')} | "
          f"{ci_num(m['adverse_c_per_fill'], 2, suffix='c')} | {ci_usd(d['pnl'])} | "
          f"{ci_usd(r['paired_per_anchor_d1A_minus_midA'][h]['pnl'])} | {ci_usd(t['pnl'])} |")
    w(f"| 17:00 (Bar 1 only) | {ci_num(b1['per_anchor']['17:00'])} | not traded | | | | | | | |")
    w("")
    w("| Paired anchor difference (d1 + A) | Δ adverse sel./fill [95% CI] | Δ net c/fill [95% CI] | Δ P&L [95% CI] |")
    w("|---|---|---|---|")
    for k, p in r["paired_per_anchor"].items():
        w(f"| {k} | {ci_num(p['adverse_c_per_fill'], 2, suffix='c')} | {ci_num(p['net_c_per_fill'], 2, suffix='c')} | "
          f"{ci_usd(p['pnl'])} |")
    w("")

    w("### Bar 1 detail\n")
    w(f"Event log-loss: model {b1['model_ll']:.4f}, market {b1['market_ll']:.4f}. "
      f"Middle 20–80c per-market Δ LL {ci_num(b1['middle_zone_per_market_dll'])}.\n")
    cal = b1["calibration"]
    w("| Probabilities | recalibration slope, all [95% CI] | slope, middle 20–80c [95% CI] |")
    w("|---|---|---|")
    for k in ("market", "d1"):
        c = cal[k]
        cells = []
        for zn in ("slope|all", "slope|middle 20-80c"):
            x = c.get(zn) or {}
            cells.append(f"{x['est'][1]:.3f} [{x['lo'][1]:.3f}, {x['hi'][1]:.3f}]" if x.get("est") else "—")
        w(f"| {'market microprice' if k == 'market' else 'd1 hybrid stack'} | {' | '.join(cells)} |")
    w("\nBase models (mean event log-loss): " + ", ".join(f"{k} {x:.4f}" for k, x in b1["base_model_event_ll"].items()) + ".\n")

    w("### Zones (d1 + A; point estimates)\n")
    w("| Slice | Orders | Fills | Fill rate | P&L | Net c/fill | Adverse c/fill | Mid move after fill |")
    w("|---|---|---|---|---|---|---|---|")
    for z in r["zones"]["d1_A"]:
        if not z.get("orders"):
            continue
        w(f"| {z['slice']} | {z['orders']:,} | {z['fills']:,} | {100 * z['fill_rate']:.1f}% | {usd(z['pnl'])} | "
          f"{num(z['net_c_per_fill'], 2)}c | {num(z['adverse_c_per_fill'], 2)}c | {num(z['mid_move_filled_c'], 2)}c |")
    w("")

    g = r["leakage_gate"]
    w("### Leakage gate L and integrity\n")
    w("| Check | Result |")
    w("|---|---|")
    for k, x in g["checks"].items():
        w(f"| {k} | {'✓' if x else '✗'} |")
    for c, x in g["g1"].items():
        ctl = "; ".join(f"{k}: {'caught' if y['caught'] else 'NOT caught'}" for k, y in (x.get("planted_leak_controls") or {}).items())
        w(f"| G1 @ {c}Z: {x.get('event_snapshots')} event snapshots, {len(x.get('stations') or [])} stations, "
          f"{x.get('trials')} trials, future rows {x.get('future_rows')} | digest `{(x.get('digest') or '')[:16]}…`; {ctl} |")
    w("")
    cov = r["inputs"]["coverage"]
    w("Coverage: " + ", ".join(f"{k} {v}" for k, v in cov.items()) + ".\n")
    w("DSR diagnostic (N = 1,371): " + "; ".join(
        f"{k}: cross-trial {x['cross_trial'].get('dsr', x['cross_trial']) if isinstance(x['cross_trial'], dict) else x['cross_trial']}, "
        f"null {x['null'].get('dsr', x['null']) if isinstance(x['null'], dict) else x['null']}" for k, x in r["dsr_diagnostic"].items()) + ".\n")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default="reports/spatial-oos-17-cities.json")
    ap.add_argument("--erratum", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    md = render(json.loads(Path(a.json).read_text()),
                json.loads(Path(a.erratum).read_text()) if a.erratum else None)
    if a.out:
        Path(a.out).write_text(md + "\n")
    else:
        print(md)


if __name__ == "__main__":
    main()
