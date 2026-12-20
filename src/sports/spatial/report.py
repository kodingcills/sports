"""Tables of ``reports/spatial-oos-phl-lax.md`` rendered from the scored result JSON (no number is typed by hand).

    python -m sports.spatial.report --json reports/spatial-oos-phl-lax.json --out <tables.md>
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config as C

CITY = {"KXHIGHPHIL": "PHL", "KXHIGHLAX": "LAX"}
ROW_LABEL = {"s4_A": "**`s4` + Component A (primary)**", "s4_maker": "`s4` simple maker",
             "d1_maker": "city-agnostic M3 (`d1`) simple maker", "d1_A": "city-agnostic M3 (`d1`) + Component A"}


def usd(x, sign=True):
    if x is None:
        return "—"
    s = f"{abs(x):,.2f}"
    return (("+" if x >= 0 else "−") if sign else ("" if x >= 0 else "−")) + "$" + s


def ci_usd(d, sign=True):
    return f"{usd(d['est'], sign)} [{usd(d['lo'], sign)}, {usd(d['hi'], sign)}]"


def num(x, k=4, sign=True):
    if x is None:
        return "—"
    return f"{x:+.{k}f}" if sign else f"{x:.{k}f}"


def ci(d, k=4, sign=True, scale=1.0, unit=""):
    if d is None or d.get("est") is None:
        return "—"
    f = lambda v: "—" if v is None else (f"{scale * v:+.{k}f}" if sign else f"{scale * v:.{k}f}")  # noqa: E731
    return f"{f(d['est'])}{unit} [{f(d['lo'])}, {f(d['hi'])}]"


def bars_table(v: dict) -> list[str]:
    L = ["| Bar | Rule | Value | Pass |", "|---|---|---|---|"]
    for c in v["criteria"]:
        val = c["value"]
        if c["id"] == "B1_log_loss":
            s = ci(val, 4)
        elif c["id"] == "B2_pnl":
            s = ci_usd(val)
        elif c["id"] == "B3_psr":
            s = ci(val, 4, sign=False)
        elif c["id"] == "B4_edge_per_fill":
            s = ci(val, 2, unit="c")
        elif c["id"] == "B5_worst_event":
            s = ci_usd(val, sign=False)
        else:
            s = (f"main proofs passed = {val['main_proofs_passed']}; planted leaks caught on KPHL / KLAX rows = "
                 + ", ".join(f"{k}: {v}" for k, v in val["controls"].items()))
        L.append(f"| {c['id']} | {c['rule']} | {s} | {'PASS' if c['pass'] else '**FAIL**'} |")
    L.append(f"| **all** | every bar must hold | | {'**PASS**' if v['all_pass'] else '**FAIL**'} |")
    return L


def metrics_row(label: str, m: dict) -> str:
    wc = m.get("worst_event_loss")
    return (f"| {label} | {m['orders']:,} / {m['fills']:,} / {m['contracts']:,} | {ci_usd(m['pnl'])} | "
            f"{ci(m['net_c_per_fill'], 2, unit='c')} | {ci(m['adverse_c_per_fill'], 2, unit='c')} | "
            f"{ci(m['fill_rate'], 1, sign=False, scale=100, unit='%')} | {ci(m['sharpe_daily'], 3)} | "
            f"{num(m['psr0']['est'], 4, False)} | {usd(m['max_drawdown']['est'], False)} | "
            f"{usd(wc['est'], False) if wc else '—'} |")


METRIC_HDR = ["| Row | Orders / fills / contracts | Net P&L [95% CI] | Net c/fill | Adverse sel./fill | Fill rate | "
              "Daily Sharpe | PSR(0) | Max DD | Worst event |", "|---|---|---|---|---|---|---|---|---|---|"]


def paired_row(label: str, p: dict) -> str:
    return (f"| {label} | {ci_usd(p['pnl'])} | {p['p_pnl_le_0']:.3f} | {ci(p['net_c_per_fill'], 2, unit='c')} | "
            f"{ci(p['adverse_c_per_fill'], 2, unit='c')} | {ci(p['fill_rate'], 1, scale=100, unit='pp')} | "
            f"{ci(p['sharpe_daily'], 3)} | {ci(p.get('worst_event_loss'), 2)} |")


def render(r: dict) -> str:
    L: list[str] = []
    w = L.append
    b1 = r["bar1"]
    s4, d1 = C.S4_NAME, C.D1_NAME
    w("### Pass / fail (pooled KXHIGHPHIL + KXHIGHLAX; gating)")
    w("")
    L += bars_table(r["verdict"])
    w("")
    w("### Per city (reported, not gating; B6 is pooled)")
    w("")
    w("| City | B1 event Δ LL [95% CI] | B2 net P&L [95% CI] | B3 PSR(0) | B4 c/fill | B5 worst event | all |")
    w("|---|---|---|---|---|---|---|")
    for c, v in r["verdict_per_city"].items():
        cr = {x["id"]: x for x in v["criteria"]}
        mark = lambda k: "" if cr[k]["pass"] else " ✗"  # noqa: E731
        w(f"| {CITY[c]} | {ci(cr['B1_log_loss']['value'], 4)}{mark('B1_log_loss')} | "
          f"{ci_usd(cr['B2_pnl']['value'])}{mark('B2_pnl')} | {num(cr['B3_psr']['value']['est'], 4, False)}"
          f"{mark('B3_psr')} | {ci(cr['B4_edge_per_fill']['value'], 2, unit='c')}{mark('B4_edge_per_fill')} | "
          f"{usd(cr['B5_worst_event']['value']['est'], False)}{mark('B5_worst_event')} | "
          f"{'PASS' if v['all_pass'] else 'FAIL'} |")
    w("")
    w("### Bar 1: probability quality vs the market microprice")
    w("")
    w("| Probabilities | Event Δ LL vs market [95% CI] | P(Δ ≥ 0) | 20-80c middle per-market Δ LL [95% CI] | "
      "Event LL (model) | Event LL (market) |")
    w("|---|---|---|---|---|---|")
    for s, lab in ((s4, "`s4_agn` hybrid stack (primary)"), (d1, "`d1_m3_agn` (city-agnostic M3) hybrid stack")):
        e = b1["event_dll_vs_market"][s]
        w(f"| {lab} | {ci(e, 4)} | {e['p_ge_0']:.3f} | {ci(b1['middle_dll_vs_market'][s], 4)} | "
          f"{b1[f'model_ll|{s}']:.4f} | {b1['market_ll']:.4f} |")
    p = b1["paired_event_s4_minus_d1"]
    w(f"| paired `s4` − `d1` (event LL) | {ci(p, 4)} | {p['p_ge_0']:.3f} | | | |")
    w("")
    w("Per city / per anchor (event Δ LL vs market [95% CI]; anchors are local time, 17:00 is scored for Bar 1 but "
      "never traded):")
    w("")
    w("| Slice | n events | `s4` | `d1` | `s4` − `d1` |")
    w("|---|---|---|---|---|")
    for c in CITY:
        a, b_ = b1["per_city"][s4][c], b1["per_city"][d1][c]
        w(f"| {CITY[c]} | {a['n']:,} | {ci(a, 4)} | {ci(b_, 4)} | {ci(b1['paired_event_s4_minus_d1_per_city'][c], 4)} |")
    for h in ("06:00", "10:00", "14:00", "17:00"):
        a, b_ = b1["per_anchor"][s4][h], b1["per_anchor"][d1][h]
        w(f"| anchor {h} | {a['n']:,} | {ci(a, 4)} | {ci(b_, 4)} | |")
    w("")
    w("Middle 20-80c per-market Δ LL by city: " + "; ".join(
        f"{CITY[c]} `s4` {ci(b1['per_city_middle'][s4][c], 4)}, `d1` {ci(b1['per_city_middle'][d1][c], 4)}"
        for c in CITY) + ".")
    w("")
    w("Calibration (logistic recalibration of the model's logit on the outcome; slope 1 = calibrated; same block "
      "draws, first 300):")
    w("")
    w("| Probabilities | slope, all [95% CI] | slope, middle 20-80c [95% CI] |")
    w("|---|---|---|")
    for s, lab in (("market", "market microprice"), (s4, "`s4_agn`"), (d1, "`d1_m3_agn`")):
        cal = b1["calibration"][s]
        f = lambda k: f"{cal[k]['est'][1]:.3f} [{cal[k]['lo'][1]:.3f}, {cal[k]['hi'][1]:.3f}]"  # noqa: E731
        w(f"| {lab} | {f('slope|all')} | {f('slope|middle 20-80c')} |")
    w("")
    w("Base models (mean event log-loss, OOS common set): " + "; ".join(
        f"`{s}`: " + ", ".join(f"{m} {v:.4f}" for m, v in b1["base_model_event_ll"][s].items()) for s in (s4, d1)) + ".")
    w("")
    w("### Bar 2: execution (maker fee 0, 17:00 excluded, unit size)")
    w("")
    L += METRIC_HDR
    for k in ("s4_A", "s4_maker", "d1_maker", "d1_A"):
        L.append(metrics_row(ROW_LABEL[k], r["rows"][k]))
    w("")
    w("Paired (row − baseline, same block draws):")
    w("")
    w("| Pair | Δ net P&L [95% CI] | P(Δ ≤ 0) | Δ c/fill | Δ adverse sel. | Δ fill rate | Δ Sharpe | Δ worst event |")
    w("|---|---|---|---|---|---|---|---|")
    for k, p in r["paired"].items():
        L.append(paired_row(k.replace("s4_A", "`s4_A`").replace("s4_maker", "`s4_maker`").replace("d1_maker", "`d1_maker`")
                            .replace("d1_A", "`d1_A`"), p))
    w("")
    w("Per city:")
    w("")
    L += METRIC_HDR
    for k in ("s4_A", "s4_maker", "d1_maker"):
        for c in CITY:
            L.append(metrics_row(f"{ROW_LABEL[k]} — {CITY[c]}", r["per_city"][k][c]))
    w("")
    w("Paired per city (Δ net P&L [95% CI], P(Δ ≤ 0)):")
    w("")
    w("| Pair | PHL | LAX |")
    w("|---|---|---|")
    for k, v in r["paired_per_city"].items():
        w(f"| {k} | " + " | ".join(f"{ci_usd(v[c]['pnl'])} ({v[c]['p_pnl_le_0']:.2f})" for c in CITY) + " |")
    w("")
    w("Per anchor (`s4` + A):")
    w("")
    L += METRIC_HDR
    for h, m in r["per_anchor"]["s4_A"].items():
        L.append(metrics_row(f"`s4` + A — {h}", m))
    w("")
    w("Price zones (`s4` + A; point estimates, all orders incl. 17:00 = none):")
    w("")
    w("| Slice | Orders | Fills | Fill rate | P&L | Net c/fill | Adverse c/fill | Mid move after fill |")
    w("|---|---|---|---|---|---|---|---|")
    for z in r["zones"]["s4_A"]:
        if not z.get("orders"):
            continue
        w(f"| {z['slice']} | {z['orders']:,} | {z['fills']:,} | {100 * z['fill_rate']:.1f}% | {usd(z['pnl'])} | "
          f"{num(z['net_c_per_fill'], 2)}c | {num(z['adverse_c_per_fill'], 2)}c | "
          f"{num(z['mid_move_filled_c'], 2)}c |")
    w("")
    w("### Flat taker (secondary; taker fees paid, M3 threshold 2c) and middle-zone gross edge")
    w("")
    w("| Probabilities | Anchors | Trades / contracts | Net P&L [95% CI] | Gross edge / contract, all [95% CI] | "
      "Middle 20-80c gross edge / contract [95% CI] | Middle net P&L |")
    w("|---|---|---|---|---|---|---|")
    for s in (s4, d1):
        for k, lab in (("ex17", "06/10/14"), ("all_anchors", "06/10/14/17")):
            t = r["taker"][s][k]
            a, m = t["all"], t["middle"]
            ge = lambda x: ci(x.get("gross_edge_ci"), 2, scale=100, unit="c") if x.get("gross_edge_ci") else "—"  # noqa: E731
            w(f"| `{s}` | {lab} | {a['n_trades']:,} / {a['contracts']:,} | "
              f"{usd(a['net'])} [{usd(a['lo'])}, {usd(a['hi'])}] | {ge(a)} | {ge(m)} | {usd(m['net'])} |")
    w("")
    w("Per city, `s4` taker ex-17:00: " + "; ".join(
        f"{CITY[c]} net {usd(r['taker'][s4]['ex17']['per_city'][c]['all']['net'])} "
        f"[{usd(r['taker'][s4]['ex17']['per_city'][c]['all']['lo'])}, "
        f"{usd(r['taker'][s4]['ex17']['per_city'][c]['all']['hi'])}], middle gross edge "
        f"{100 * (r['taker'][s4]['ex17']['per_city'][c]['middle'].get('gross_edge_per_contract') or 0):+.2f}c"
        for c in CITY) + ".")
    w("")
    w("### LAMP / IFS missingness")
    w("")
    w("| Source | Event snapshots without it | Dates | `s4` Δ LL vs market when missing | when present | "
      "`d1` Δ LL when missing | `s4` + A P&L when missing (fills) |")
    w("|---|---|---|---|---|---|---|")
    for flag, lab in (("has_lamph", "hourly LAMP"), ("has_ifs", "ECMWF IFS")):
        m = r["missingness"].get(flag)
        if not m:
            continue
        ds = m["dates"]
        dtxt = (", ".join(ds) if len(ds) <= 6 else f"{len(ds)} dates ({ds[0]} .. {ds[-1]})") if ds else "none"
        w(f"| {lab} | {m['event_snapshots_missing']} (PHL {m['per_city']['KXHIGHPHIL']}, LAX "
          f"{m['per_city']['KXHIGHLAX']}) | {dtxt} | {ci(m['event_dll_s4_missing'], 4)} | "
          f"{ci(m['event_dll_s4_present'], 4)} | {ci(m['event_dll_d1_missing'], 4)} | "
          f"{usd(m['s4_A_pnl_missing'])} ({m['s4_A_fills_missing']}) |")
    w("")
    w("### Integrity of the predictions")
    w("")
    w("| Step | Model config sha256 (frozen) | Dev reproduction (stored, sha-registered) | Fitted on | Stack fitted on | "
      "ACI cross-check | OOS rows predicted | OOS coverage |")
    w("|---|---|---|---|---|---|---|---|")
    for s, v in r["predictions"].items():
        rep = v["dev_reproduction"]
        mx = max(x["max_abs_dp"] for x in rep["columns"].values())
        cov = v["coverage"]
        w(f"| `{s}` | `{v['model_config_sha256'][:12]}…` | {rep['stored_rows']:,} rows, bit-identical = "
          f"{rep['bit_identical']} (max |Δp| {mx:.1e}) | {', '.join(v['train_stations'])} | "
          f"{', '.join(v['stack_train_stations'])} | identical = {v['aci_cross_check']['identical']} | "
          f"{v['oos_rows_predicted']:,} | {cov['common_evaluation_set']:,} of {cov['event_snapshots_in_window']:,} "
          f"event snapshots ({cov['climate_dates']} dates) |")
    for gname, g in (r.get("g1") or {}).get("runs", {}).items():
        if not g:
            continue
        w("")
        w(f"G1 (B6, `{gname}`): cutoff {g['cutoff']}, {g['trials']} perturbation trials, digest `{g['digest'][:16]}…` over "
          f"{g['rows']:,} rows × {g['n_columns']} columns ({g['oos_rows']:,} KPHL / KLAX rows, "
          f"{len(g['oos_predictions_compared'])} prediction columns), future rows perturbed "
          + ", ".join(f"{k} {v:,}" for k, v in g["future_rows"].items()) + f"; passed = {g['passed']}. Planted leaks "
          "(digest over KPHL / KLAX rows only): " + "; ".join(
              f"{k} reader `{v['reader']}` caught = {v['caught']}" for k, v in g["planted_leak_controls"].items())
          + f". {g['seconds']:.0f} s.")
    dd = r["dsr_diagnostic"]
    w("")
    w(f"Trials: {r['trials']['before']:,} before + {r['trials']['oos_rows']} OOS row = {r['trials']['after']:,}. "
      f"DSR diagnostic for `s4_A` at N = {r['trials']['after']:,}: {dd['s4_A']['cross_trial']['dsr']:.3f} (M3 "
      f"cross-trial variance, SR0 {dd['s4_A']['cross_trial']['sr0_expected_max']:.3f}) / "
      f"{dd['s4_A']['null']['dsr']:.3f} (null variance, SR0 {dd['s4_A']['null']['sr0_expected_max']:.3f}); "
      f"daily Sharpe {dd['s4_A']['null']['sharpe_daily']:.3f} over T = {dd['s4_A']['null']['T_days']} days.")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=str(C.REPO / "reports" / "spatial-oos-phl-lax.json"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).write_text(render(json.loads(Path(a.json).read_text())))


if __name__ == "__main__":
    main()
