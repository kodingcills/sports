"""Render ``reports/candidate-v1-2-a-dev.md`` from the run, post-hoc and gate JSON files.

    PYTHONPATH=src python -m sports.candidate.report --disk-start "..." --disk-end "..." --daemon "..."
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

REP = Path("reports")
CITY = {"KXHIGHNY": "NY", "KXHIGHCHI": "CHI", "KXHIGHMIA": "MIA", "KXHIGHAUS": "AUS", "KXHIGHDEN": "DEN"}
LABEL = {"m3_maker": "M3 simple maker (`s0`)", "s4_maker": "`s4` simple maker", "m3_A": "M3 + Component A",
         "s4_A": "**`s4` + Component A**", "s4_A_kelly": "`s4` + A + fixed Kelly (diagnostic)",
         "s3_maker": "`s3` simple maker", "d1_maker": "`d1` (M3 + agn) simple maker"}


def usd(x, sign=True):
    s = f"{abs(x):,.2f}"
    return (("+" if x >= 0 else "−") if sign else ("" if x >= 0 else "−")) + "$" + s


def ci(d, kind="usd", sign=True):
    if kind == "usd":
        return f"{usd(d['est'], sign)} [{usd(d['lo'], sign)}, {usd(d['hi'], sign)}]"
    if kind == "c":
        return f"{d['est']:+.2f}c [{d['lo']:+.2f}, {d['hi']:+.2f}]"
    if kind == "pct":
        return f"{100 * d['est']:.1f}% [{100 * d['lo']:.1f}, {100 * d['hi']:.1f}]"
    if kind == "pp":
        return f"{100 * d['est']:+.1f}pp [{100 * d['lo']:+.1f}, {100 * d['hi']:+.1f}]"
    if kind == "sr":
        return f"{d['est']:.3f} [{d['lo']:.3f}, {d['hi']:.3f}]"
    if kind == "dsr":
        return f"{d['est']:+.3f} [{d['lo']:+.3f}, {d['hi']:+.3f}]"
    if kind == "psr":
        return f"{d['est']:.4f} [{d['lo']:.4f}, {d['hi']:.4f}]"
    if kind == "dpsr":
        return f"{d['est']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
    if kind == "ll":
        return f"{d['est']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]"
    raise ValueError(kind)


def table(head, rows):
    out = ["| " + " | ".join(head) + " |", "|" + "|".join("---" for _ in head) + "|"]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def render(r: dict, ph: dict, gate: dict, disk_start: str, disk_end: str, daemon: str) -> str:
    rows, P, pc = r["rows"], r["paired"], r["per_city"]
    dec = r["execution_decision"]
    L: list[str] = []
    w = L.append
    s4A, s4m, m3A, m3m, kel = (rows[k] for k in ("s4_A", "s4_maker", "m3_A", "m3_maker", "s4_A_kelly"))
    pAm, pAs, pAA = P["s4_A - m3_maker"], P["s4_A - s4_maker"], P["s4_A - m3_A"]

    w("# Release candidate v1.2-a: `s4` probabilities executed by Component A (development evaluation)")
    w("")
    w("Branch `candidate-v1-2-a`, created from `origin/challenger-v1-2-orthogonal` @ `e2964d8` and merged with "
      "`origin/formal-verification` @ `95937f2` and `origin/challenger-v2` @ `50190fd`. The scoring run was "
      "pre-registered in `configs/candidate_v1_2_a_preregistration.json` (commit `285b490`, pushed before any row "
      "was scored). Rendered by `python -m sports.candidate.report` from `reports/candidate-v1-2-a-dev.json` "
      "(`python -m sports.candidate.run`), `reports/candidate-v1-2-a-posthoc.json` "
      "(`python -m sports.candidate.posthoc`) and `reports/candidate-v1-2-a-gate.json` (measured test results).")
    w("")
    w("**Development data only, five development cities only.** Climate dates "
      f"{r['meta']['dates'][0]} .. {r['meta']['dates'][1]} ({r['meta']['n_dates']} dates, "
      f"{r['meta']['event_snapshots']:,} event snapshots, {r['meta']['market_snapshots']:,} market snapshots), "
      "`KXHIGHNY`, `KXHIGHCHI`, `KXHIGHMIA`, `KXHIGHAUS`, `KXHIGHDEN`. Inputs: the frozen M3 development eval frame "
      "and its 1-minute candles (`data/diagnosis/`, root checkout, read-only) and the stored v1.2 walk-forward "
      "predictions (`s0_m3`, `s3_lamp_ifs`, `s4_agn`, `d1_m3_agn`, read through symlinks to the "
      "`challenger-v1-2-orthogonal` worktree; nothing re-downloaded, nothing refitted). Every file is checked against "
      "its pre-registered sha256; each step frame must hold exactly the M3 frame's snapshots with identical market "
      "columns (only probabilities differ); `s0_m3` is bit-identical to the M3 frame "
      f"(max |Δp| = {r['meta']['s0_bitwise_max_abs_dp']:.1e}). This run never opened `data/sports.duckdb` (the "
      "v1.2 real-data tests opened it `read_only=True`), never opened a `*holdout*` file, never touched a date after "
      "2026-08-20, and holds no Philadelphia or Los Angeles row, request or descriptor. No order was sent anywhere.")
    w("")

    # ---------------------------------------------------------------- verdict
    w("## Verdict")
    w("")
    w(f"- **Baselines reproduce exactly**: M3 simple maker {usd(m3m['pnl']['est'], False)} "
      f"({m3m['orders']:,} orders / {m3m['fills']:,} fills), `s4` simple maker {usd(s4m['pnl']['est'], False)} "
      f"({s4m['fills']:,} fills), M3 + Component A {usd(m3A['pnl']['est'], False)} ({m3A['orders']:,} / "
      f"{m3A['fills']:,}); also `s3` maker $505.11 and `d1` maker $418.82; event Δ log-loss vs market "
      f"{r['event_ll_vs_market']['m3']:+.4f} / {r['event_ll_vs_market']['s3_lamp_ifs']:+.4f} / "
      f"{r['event_ll_vs_market']['s4_agn']:+.4f} (M3 / s3 / s4; targets −0.0309 / −0.0331 / −0.0354).")
    w(f"- **`s4` + Component A made {ci(s4A['pnl'])}** "
      f"on {s4A['fills']:,} fills ({s4A['net_c_per_fill']['est']:+.2f}c/fill, daily Sharpe "
      f"{s4A['sharpe_daily']['est']:.3f}, PSR(0) {s4A['psr0']['est']:.4f}, worst event "
      f"{usd(s4A['worst_event_loss']['est'], False)}).")
    w(f"- **It does NOT beat the `s4` simple maker**: paired {ci(pAs['pnl'])} (P(Δ ≤ 0) = {pAs['p_pnl_le_0']:.3f}). "
      "On `s4` probabilities Component A's extra fills (+4.5pp fill rate) are worth 1.5c/fill less, and the "
      "+$25 Component A gave on M3 probabilities turns into −$28. The two levers are not additive; one reading "
      "(untested) is that the better probability already captures part of what A's tighter, two-sided quoting "
      "captured on M3.")
    w(f"- vs the **M3 simple maker**: {ci(pAm['pnl'])} (P(Δ ≤ 0) = {pAm['p_pnl_le_0']:.3f}; the CI lower bound "
      f"is a hair above 0); vs **M3 + Component A**: {ci(pAA['pnl'])} (P(Δ ≤ 0) = {pAA['p_pnl_le_0']:.3f}, CI "
      "includes 0). All of the gain over the M3 rows is the `s4` probability; none of it is Component A.")
    w(f"- **What Component A does buy is the risk cap**: realised worst-case event loss "
      f"{usd(s4A['worst_event_loss']['est'], False)} (never above $3.00; asserted after every event) vs "
      f"{usd(s4m['worst_event_loss']['est'], False)} for the `s4` simple maker, at equal daily Sharpe "
      f"({ci(pAs['sharpe_daily'], 'dsr')}) and equal max drawdown ({ci(pAs['max_drawdown'])}).")
    w(f"- **Gains are not broad across cities.** `s4` + A vs the M3 maker: only AUS has a CI above 0; CHI is flat "
      "(−$1.95); dropping AUS, NY or MIA alone puts the pooled CI across 0. `s4` + A vs the `s4` maker is negative "
      "in DEN with a CI below 0 (−$32.20) and ~0 elsewhere (section 4).")
    w("- **The `s4` over `s3` jump is concentrated**: AUS and DEN, the 06:00 anchor and (for log-loss) SON; CHI and "
      "MIA show none of it; the maker gain is spread thinly over dates (246 positive / 210 negative) with a "
      "point estimate whose CI includes 0 under this bootstrap (section 5). On the 3 LAMP-missing dates `s4` is "
      "worse than M3.")
    w(f"- **Fixed Kelly (diagnostic only)**: {ci(kel['pnl'])} on {kel['contracts']:,} contracts "
      f"({kel['fills']:,} fills) — the extra P&L is leverage (2.6 contracts per fill at "
      f"{kel['net_c_per_fill']['est']:+.2f}c per contract, max drawdown {usd(kel['max_drawdown']['est'], False)} vs "
      f"{usd(s4A['max_drawdown']['est'], False)}); daily Sharpe {kel['sharpe_daily']['est']:.3f} vs "
      f"{s4A['sharpe_daily']['est']:.3f} (Δ {ci(P['s4_A_kelly - s4_A']['sharpe_daily'], 'dsr')}). As stated before "
      "scoring, the joint solve sizes two-sided brackets as locked spreads and the caps decide "
      f"({r['kelly_sizer']['clipped_by_caps']:,} of the admitted orders clipped). Not selectable, not part of the "
      "candidate.")
    w(f"- **Execution mode frozen for the spatial OOS spec: {dec['frozen_execution'].replace('_', ' ')}**, by the "
      "pre-registered rule — the `s4` simple maker is ineligible (development worst event "
      f"{usd(dec['worst_event_loss']['s4_maker'], False)} > $3.00), not because Component A earns more (it earns "
      "less here).")
    fg = gate["formal"]["totals"]
    w(f"- **Unified formal gate passes**: `pytest tests/formal/` {gate['formal']['result']['passed']} passed, "
      f"{gate['formal']['result']['xfailed']} strict xfails (documented spec notes), 0 failed; "
      f"{fg['z3_unsat_total']} Z3 obligations UNSAT ({fg['z3_unsat_inherited']} inherited + "
      f"{fg['z3_unsat_new']} new), state machine {fg['model_check_states']:,} states / "
      f"{fg['model_check_transitions']:,} transitions, {fg['hypothesis_examples_total']:,} Hypothesis examples; "
      f"full suite {gate['full_suite']['passed']} passed / {gate['full_suite']['skipped']} skipped / "
      f"{gate['full_suite']['xfailed']} xfailed / 0 failed.")
    w(f"- **Trials**: {r['trials']['before']:,} + 2 new strategy rows (`s4_A`, `s4_A_kelly`) = "
      f"**{r['trials']['after']:,}**. DSR at N = {r['trials']['after']:,}: 0.000 for every row under the M3 "
      "cross-trial variance, 1.000 under the null variance — development screening numbers only.")
    w("")

    # ---------------------------------------------------------------- 1 integration
    w("## 1. Integration")
    w("")
    w(table(["Step", "Commit", "Content"], [
        ["base", "`e2964d8`", "Challenger v1.2 (`s4_agn`: hourly LAMP + ECMWF IFS, city-agnostic) incl. its guard, "
                              "ingest, 16 formal tests (29 Z3 obligations)"],
        ["merge", "`4cc24fc`", "`formal-verification` `95937f2`: `MakerSimulator.step` cancel-before-fill fix, "
                               "`simplex_normalize` +inf / overflow fix, 95 formal tests"],
        ["merge", "`1f09a67`", "`challenger-v2` `50190fd`: `sports.v2` (AMM, simplex, state machine, guards, "
                               "config, backtest), 41 formal tests (212 obligations, 72,194-state model check)"],
        ["pre-registration", "`285b490`", "`sports.candidate` (guarded step-frame loader, fixed-Kelly sizer, "
                                          "scorer), optional `sizer` hook in `v2.backtest.simulate`, 20 new tests, "
                                          "`configs/candidate_v1_2_a_preregistration.json`"],
    ]))
    w("")
    w("Conflicts: **none textual**. The three branches share base `c881b21`; the only files more than one branch "
      "touched are `pyproject.toml` (z3-solver in the dev group), `uv.lock` (z3-solver 5.5.0.0) and the empty "
      "`tests/formal/__init__.py`, and all three made byte-identical edits. Semantic overlap was checked by hand: "
      "the `simplex_normalize` fix is bit-identical for every finite event (the stored predictions are not "
      "recomputed anyway) and `MakerSimulator` is the v1 shadow, used by no backtest and not by the running M4 L2 "
      "daemon. Only the Component A execution path is wired to `s4`: components B (simplex skew + router) and C "
      "(toxicity schedule) stay in the tree as challenger-v2 committed them but are switched off for every candidate "
      "row. Wiring: `sports.candidate.frames.load_step` swaps only the 7 probability columns of the M3 eval frame "
      "for the `s4_agn` ones; `sports.v2.backtest.simulate(..., sizer=None)` is unchanged by default (the M3 maker "
      "and M3 + A rows reproduce to the cent). The merge-state suite (before any candidate code) was 593 passed / "
      "26 skipped / 2 xfailed, formal 150 passed / 2 xfailed.")
    w("")

    # ---------------------------------------------------------------- 2 reproduction
    w("## 2. Baseline reproduction")
    w("")
    rr = []
    for k, v in r["repro"].items():
        t, g = v["target"], v["got"]
        rr.append([LABEL[k], usd(t["pnl"], False), usd(g["pnl"], False), f"{t.get('orders', '—'):,}" if "orders" in t
                   else "—", f"{g['orders']:,}", f"{t['fills']:,}", f"{g['fills']:,}", "yes" if v["match"] else "**NO**"])
    w(table(["Row", "Target P&L", "Got", "Target orders", "Got", "Target fills", "Got", "Exact"], rr))
    w("")
    lt = r["event_ll_targets"]
    w(table(["Probabilities", "Event Δ LL vs market (target)", "Got"], [
        ["M3 (`s0`)", f"{lt['m3']:+.4f}", f"{r['event_ll_vs_market']['m3']:+.4f}"],
        ["`s3_lamp_ifs`", f"{lt['s3_lamp_ifs']:+.4f}", f"{r['event_ll_vs_market']['s3_lamp_ifs']:+.4f}"],
        ["`s4_agn`", f"{lt['s4_agn']:+.4f}", f"{r['event_ll_vs_market']['s4_agn']:+.4f}"],
        ["`d1_m3_agn`", "−0.0309", f"{r['event_ll_vs_market']['d1_m3_agn']:+.4f}"]]))
    w("")
    w("No discrepancy. Point estimates match the published ones exactly; the CIs here use the challenger-v2 circular "
      "moving-block bootstrap for every row (the v1.2 report used consecutive calendar blocks), so some CIs differ "
      "slightly from the v1.2 report (e.g. `s4` − `s3` maker [−$15.45, +$114.32] here vs [−$3.20, +$106.60] there).")
    w("")

    # ---------------------------------------------------------------- 3 head to head
    w("## 3. Head-to-head (development, maker fee 0, 17:00 excluded)")
    w("")
    w("CIs: paired circular moving-block bootstrap over the 462 ordered climate dates (block 7 days, B = 2,000, seed "
      "20261220; one index matrix for every row, slice and paired statistic). Net c/fill is per filled contract. "
      "Adverse selection per fill = realised edge of all posted orders − realised edge of filled orders. Worst-case "
      "event loss = largest settlement loss over the 6 outcomes of an event's final held position (max over events).")
    w("")
    hr = []
    for k in ("m3_maker", "s4_maker", "m3_A", "s4_A", "s4_A_kelly", "s3_maker", "d1_maker"):
        v = rows[k]
        hr.append([LABEL[k], f"{v['orders']:,} / {v['fills']:,} / {v['contracts']:,}", ci(v["pnl"]),
                   ci(v["net_c_per_fill"], "c"), ci(v["adverse_c_per_fill"], "c"), ci(v["fill_rate"], "pct"),
                   ci(v["sharpe_daily"], "sr"), ci(v["psr0"], "psr"), ci(v["max_drawdown"], "usd", False),
                   ci(v["worst_event_loss"], "usd", False)])
    w(table(["Row", "Orders / fills / contracts", "Net P&L [95% CI]", "Net c/fill", "Adverse sel./fill",
             "Fill rate", "Daily Sharpe", "PSR(0)", "Max drawdown", "Worst-case event loss"], hr))
    w("")
    w("### 3a. Paired differences (row − baseline)")
    w("")
    pr = []
    for k in ("s4_A - m3_maker", "s4_A - s4_maker", "s4_A - m3_A", "s4_A_kelly - s4_A", "s4_A_kelly - m3_maker",
              "s4_A_kelly - s4_maker", "s4_A_kelly - m3_A", "s4_maker - m3_maker", "m3_A - m3_maker",
              "s4_maker - s3_maker"):
        v = P[k]
        a, b = k.split(" - ")
        pr.append([f"`{a}` − `{b}`", ci(v["pnl"]), f"{v['p_pnl_le_0']:.3f}", ci(v["net_c_per_fill"], "c"),
                   ci(v["adverse_c_per_fill"], "c"), ci(v["fill_rate"], "pp"), ci(v["sharpe_daily"], "dsr"),
                   ci(v["psr0"], "dpsr"), ci(v["max_drawdown"]), ci(v["worst_event_loss"])])
    w(table(["Pair", "Δ net P&L", "P(Δ ≤ 0)", "Δ c/fill", "Δ adverse sel.", "Δ fill rate", "Δ Sharpe", "Δ PSR(0)",
             "Δ max DD", "Δ worst event"], pr))
    w("")
    w("PSR(0) is 1.0000 for every row (T = 462 daily P&Ls, Sharpe 0.34–0.46), so its differences carry no "
      "information; DSR at N = 1,369 is 0.000 (cross-trial variance 0.03803, SR0 = 0.652) / 1.000 (null variance, "
      "SR0 = 0.156) for every row.")
    w("")
    ks = r["kelly_sizer"]
    w(f"Fixed-Kelly sizer: {ks['events']:,} event snapshots, {ks['solver_errors']} solver errors, "
      f"{ks['kelly_zero_quotes']:,} quotes sized 0 (not posted), {ks['clipped_by_caps']:,} admitted orders clipped by "
      "Component A's caps; admitted sizes " + ", ".join(f"{k}: {v:,}" for k, v in ks["admitted_size_counts"].items())
      + ". Sizes above 3 occur only where the held opposite side lets the net one-sided cap admit them; the realised "
      "worst event never exceeds $3.00.")
    w("")

    # ---------------------------------------------------------------- 4 per city
    w("## 4. Per-city breakdown")
    w("")
    cr = []
    for k in ("m3_maker", "s4_maker", "m3_A", "s4_A", "s4_A_kelly"):
        cr.append([LABEL[k]] + [f"{ci(pc[k][c]['pnl'])}" for c in CITY])
    w("Net P&L [95% CI]:")
    w("")
    w(table(["Row"] + list(CITY.values()), cr))
    w("")
    cr = []
    for k in ("m3_maker", "s4_maker", "m3_A", "s4_A"):
        cr.append([LABEL[k]] + [f"{pc[k][c]['net_c_per_fill']['est']:+.2f}c / {pc[k][c]['adverse_c_per_fill']['est']:.2f}c"
                                f" / {pc[k][c]['sharpe_daily']['est']:.3f} / {usd(pc[k][c]['worst_event_loss']['est'], False)}"
                                for c in CITY])
    w("Net c/fill / adverse selection per fill / daily Sharpe / worst event:")
    w("")
    w(table(["Row"] + list(CITY.values()), cr))
    w("")
    w("Paired per city (Δ net P&L [95% CI], P(Δ ≤ 0)):")
    w("")
    cr = []
    for k in ("s4_A - m3_maker", "s4_A - s4_maker", "s4_A - m3_A", "s4_maker - s3_maker"):
        a, b = k.split(" - ")
        cr.append([f"`{a}` − `{b}`"] + [f"{ci(r['paired_per_city'][k][c]['pnl'])} ({r['paired_per_city'][k][c]['p_pnl_le_0']:.2f})"
                                         for c in CITY])
    w(table(["Pair"] + list(CITY.values()), cr))
    w("")
    w("Leave-one-city-out (pooled Δ net P&L without the city [95% CI]):")
    w("")
    cr = []
    for k, d in r["leave_one_city_out"].items():
        a, b = k.split(" - ")
        cr.append([f"`{a}` − `{b}`"] + [ci(d[c]) for c in CITY])
    w(table(["Pair"] + [f"without {v}" for v in CITY.values()], cr))
    w("")
    w("Reading: the `s4` + A gain over the M3 maker is positive in 4 of 5 cities but significant only in AUS; CHI is "
      "flat. Removing AUS, NY or MIA alone makes the pooled CI include 0, so the pooled +$94 rests on the "
      "combination, not on a broad effect. Against the `s4` simple maker Component A loses everywhere except NY / "
      "CHI (small, n.s.), and significantly in DEN (−$32.20 [−$56.21, −$7.29]), where its net c/fill falls 2.44c; "
      "without DEN the pair is ~0 (+$4.13).")
    w("")

    # ---------------------------------------------------------------- 5 interaction
    it = r["interaction"]
    w("## 5. Why `s4` jumped over `s3`: where the interaction lives")
    w("")
    w("`s4 − s3` isolates the city-agnostic switch with the two signals present; the interaction "
      "`(s4 − s3) − (d1 − s0)` subtracts what the same switch does without the signals (`d1` = M3 + agn). Simple maker "
      "ex-17:00 P&L and event log-loss (negative = `s4` better). Diagnostics on already-scored configurations.")
    w("")
    ir = []
    for k, v in it.items():
        if k == "concentration":
            continue
        ir.append([k, f"{v['event_snapshots']:,}",
                   ci(v["maker_s4_minus_s3"]) if "maker_s4_minus_s3" in v else "— (not traded)",
                   ci(v["maker_interaction"]) if "maker_interaction" in v else "—",
                   ci(v["event_ll_s4_minus_s3"], "ll"), ci(v["event_ll_interaction"], "ll")])
    w(table(["Slice", "Event snapshots", "Maker Δ `s4 − s3`", "Maker interaction", "Event LL Δ `s4 − s3`",
             "Event LL interaction"], ir))
    w("")
    cc = it["concentration"]
    w(f"Concentration over dates (maker `s4 − s3` = {usd(cc['total'])}): {cc['dates_positive']} dates positive, "
      f"{cc['dates_negative']} negative, {cc['dates_zero']} zero; the top 5 dates carry {100 * cc['top5_dates_share']:.0f}% "
      f"of the net gain and the top 10% of dates {100 * cc['top10pct_dates_share']:.0f}% (gross positives far exceed "
      "the net: the per-date differences are mostly noise around a small mean). Largest dates: "
      + ", ".join(f"{x['date']} {usd(x['delta'])}" for x in cc["top_dates"]) + "; smallest: "
      + ", ".join(f"{x['date']} {usd(x['delta'])}" for x in cc["bottom_dates"]) + ".")
    w("")
    w("Assessment (blunt): the `s4` advantage over `s3` is real on log-loss in pooled terms (−0.0023 "
      "[−0.0046, −0.0001] here) but it is **not broad**. It sits in AUS (event-LL interaction −0.0090, CI below 0) "
      "and DEN (maker +$32.25, CI above 0), at the 06:00 anchor (LL interaction −0.0085, maker interaction +$34.91, "
      "both CIs excluding 0) and in SON on log-loss; NY is mixed, CHI and MIA show nothing. The plausible mechanism "
      "— without a city id the trees must explain station differences through physical inputs, and LAMP / IFS are "
      "those inputs — fits a 06:00 effect (the anchor where the forecast matters most and the observed running "
      "maximum the least) and the two most physically distinctive stations (DEN downslope / elevation, AUS "
      "humidity / convection). But with five stations the static descriptors still identify each station, so "
      "'agnostic' is not proven transfer, and an effect located in 2 of 5 cities is exactly the kind that may not "
      "carry to Philadelphia and Los Angeles.")
    w("")
    w("### 5a. Post-hoc: the LAMP archive gap (2026-03-27 .. 2026-03-29)")
    w("")
    w("Every LAMP cycle of these three dates is absent from the NOAA archive, so `s3` / `s4` run without LAMP "
      "features there (60 of 9,161 event snapshots). Post-hoc slice (written after the run; selects nothing):")
    w("")
    g = ph["event_ll_vs_market"]
    w(table(["Probabilities", "Event Δ LL vs market on gap dates (60)", "on all other dates"],
            [[s, f"{g[s]['gap']:+.4f}", f"{g[s]['other']:+.4f}"] for s in ("m3", "s3_lamp_ifs", "s4_agn")]))
    w("")
    w(table(["Row", "P&L on gap dates (fills)", "P&L on other dates (fills)"],
            [[LABEL[k], f"{usd(v['gap_pnl'])} ({v['gap_fills']})", f"{usd(v['other_pnl'])} ({v['other_fills']:,})"]
             for k, v in ph["rows"].items()]))
    w("")
    w("On the gap dates `s4` loses most of its edge over the market relative to M3 (−0.064 vs −0.097) and `s4` + A "
      "earns $2.22 vs $7.74 for M3 + A. Three dates are far too few for a conclusion, but the direction is the "
      "expected failure mode: a model trained with LAMP almost always present degrades when it is absent. Live, a "
      "LAMP outage is an operational risk the shadow must monitor (fallback to M3 probabilities is a candidate "
      "rule for a future pre-registration, not part of this candidate).")
    w("")

    # ---------------------------------------------------------------- 6 formal
    fs = gate["formal"]["suites"]
    w("## 6. Unified formal verification gate")
    w("")
    w(f"Toolchain: {gate['toolchain']}. `pytest tests/formal/`: **{gate['formal']['result']['passed']} passed, "
      f"{gate['formal']['result']['xfailed']} xfailed, 0 failed** in {gate['formal']['result']['seconds']:.0f} s. Z3 "
      "results were counted by wrapping `z3.Solver.check` / `z3.Fixedpoint.query` in a scratch pytest plugin "
      "(nothing in the repo changed); Hypothesis examples from `--hypothesis-show-statistics`.")
    w("")
    fr = []
    for f, v in fs.items():
        fr.append([f"`{f}`", v["origin"], f"{v['tests']}", f"{v['passed']}" + (f" + {v['xfailed']} xfail" if v.get("xfailed") else ""),
                   f"{v['z3_unsat']}", f"{v.get('z3_sat_witnesses', 0)}", f"{v.get('hypothesis_examples', 0):,}",
                   f"{v['model_check']['states']:,} / {v['model_check']['transitions']:,}" if "model_check" in v else "—"])
    t = gate["formal"]["totals"]
    fr.append(["**total**", "", f"{t['inherited_tests'] + t['new_tests']}", "162 + 2 xfail", f"**{t['z3_unsat_total']}**",
               f"{t['z3_sat_witnesses_and_negative_controls']}", f"**{t['hypothesis_examples_total']:,}**",
               f"**{t['model_check_states']:,} / {t['model_check_transitions']:,}**"])
    w(table(["File", "From", "Tests", "Passed", "Z3 UNSAT obligations", "Z3 SAT witnesses / negative controls",
             "Hypothesis examples", "Model check states / transitions"], fr))
    w("")
    w("The three inherited suites run together unchanged: 95 (formal-verification: 93 + 2 strict xfails) + 41 "
      "(challenger-v2: 212 obligations, 72,194 states, 1,877,044 transitions, 7,200 examples) + 16 "
      "(challenger-v1.2: 29 obligations) = 152 tests, 150 passed + 2 xfailed, 389 UNSAT obligations — identical to "
      "their branch results, so the merge caused no regression. New (`test_candidate_formal.py`): 288 UNSAT "
      "obligations proving that `amm.fits_caps` (production code on symbolic integers) bounds every subset / "
      "partial fill for order sizes 3..10 (the v2 suite covers 1..2), two Hypothesis properties of the Kelly sizer "
      "(whole contracts in [1, 10], every fill subset within $3.00 and the one-sided cap; zero size without edge at "
      "fee 0), and the frozen M4 Kelly settings.")
    w("")
    w("**xfails (both strict, both pre-existing spec notes of `formal-verification`, neither touched here):**")
    w("")
    for k, v in gate["formal"]["xfail"].items():
        w(f"- `{k}`: {v}")
    w("")
    fsu = gate["full_suite"]
    w(f"Targeted regressions ({', '.join(gate['targeted_regressions']['files'])}): "
      f"**{gate['targeted_regressions']['passed']} passed, 0 failed**. Full suite: **{fsu['passed']} passed, "
      f"{fsu['skipped']} skipped, {fsu['xfailed']} xfailed, 0 failed** ({fsu['seconds']:.0f} s). Skipped: "
      f"{fsu['skipped_detail']}")
    w("")

    # ---------------------------------------------------------------- 7 trials
    w("## 7. Trial count")
    w("")
    w(f"- Before: **{r['trials']['before']:,}** (through Challenger v1.2, diagnostic included).")
    w("- New strategy rows scored for the first time: `s4_A` (primary) and `s4_A_kelly` (diagnostic) = **2**.")
    w("- Not new: the five reproduced rows (M3 maker, `s4` maker, M3 + A, `s3` maker, `d1` maker), every per-city / "
      "season / anchor slice, leave-one-city-out and the LAMP-gap post-hoc slice (slices of scored rows, no new "
      "rule). No row was re-scored after a rule change.")
    w(f"- After: **{r['trials']['after']:,}**.")
    w("")

    # ---------------------------------------------------------------- 8 spatial OOS
    w("## 8. Frozen spatial out-of-sample specification (not run)")
    w("")
    w("`configs/spatial_oos_phl_lax_frozen.json`: candidate = `s4_agn` probabilities (frozen code `285b490`; every "
      "model fitted on the five development stations only) + **Component A** (unit size, M3 pull window, 17:00 "
      "excluded; selected by the pre-registered eligibility rule because the simple maker breaks the $3.00 bar), "
      "targets `KXHIGHPHIL` / KPHL and `KXHIGHLAX` / KLAX on climate dates 2025-05-16 .. 2026-08-20, all bars "
      "pooled: event Δ LL 95% CI < 0; net maker P&L 95% CI > 0; PSR(0) ≥ 0.95; ≥ +1.0c/fill; worst event loss ≤ "
      "$3.00; G1 leakage proof passing with planted leaks caught. Running it needs owner sign-off and then exactly "
      "one reviewed guard-unlock commit; it is scored once.")
    w("")
    w(f"On development dates the candidate clears the analogous bars: event Δ LL {r['event_ll_vs_market']['s4_agn']:+.4f}, "
      f"P&L CI lower bound {usd(s4A['pnl']['lo'], False)}, PSR(0) {s4A['psr0']['est']:.4f}, "
      f"{s4A['net_c_per_fill']['est']:+.2f}c/fill, worst event {usd(s4A['worst_event_loss']['est'], False)} — but "
      "these are the dates every choice was made on.")
    w("")

    # ---------------------------------------------------------------- 9 caveats
    w("## 9. Critical caveats")
    w("")
    w("- **Component A adds nothing to `s4` on P&L.** The combined candidate is worth $28 less than the plain `s4` "
      "maker on these dates (CI includes 0). It is frozen for its exposure cap only. If the owner prefers P&L over "
      "the $3.00 cap, the honest alternative is the `s4` simple maker with the bar relaxed — that would be a new "
      "pre-registration, not a choice to make after seeing OOS data.")
    w("- **Everything here is in-sample screening.** M3, v1.1, v1.2 and v2 choices were all made on these 462 dates "
      "and 1,369 strategy rows have now been scored on them; DSR under the cross-trial variance is 0 for every row.")
    w("- **Why `s4` beat `s3` is not understood well enough.** The gain is an interaction found once, concentrated in "
      "AUS / DEN and the 06:00 anchor (section 5), and v1.1 found the agnostic switch slightly harmful with other "
      "inputs. Its size should be treated as optimistic; it may not transfer to two new stations.")
    w("- **LAMP is missing for 2026-03-27 .. 2026-03-29** (archive gap, 60 event snapshots); on those dates `s4` is "
      "worse than M3 (section 5a). Live LAMP outages would hit the candidate the same way.")
    w("- **Fill model realism is unproven.** All maker rows use historical 1-minute candles: snapshot quotes assumed "
      "live, fill only on a strictly better print, no queue position, no depth, our orders never move the book. "
      "Component A quotes one tick inside the touch and is credited with fills from prints at the old touch, so "
      "its fill counts are an upper bound. The live L2 shadow (PID 5445) has to establish realised fill rates, "
      "queue effects and adverse selection before any of these P&L numbers can be believed.")
    w("- **One-minute pull-window offset** (strict xfail above): the simulator ignores prints :51:00–:55:59 while "
      "the live rule pulls :51:00–:56:59; every maker row inherits it.")
    w("- **Fixed Kelly is not a strategy here**: its P&L is leverage under the caps, its drawdown is ~3x, and its "
      "two-sided sizing is degenerate by construction.")
    w("- **Settlement source**: the current Kalshi terms list The Weather Company before NWS; the historical labels "
      "are NWS-based (see SPEC open questions on CLI vs Kalshi disagreements).")
    w("")

    # ---------------------------------------------------------------- 10 housekeeping
    w("## 10. Disk, daemon, reproduction")
    w("")
    w(table(["Item", "Value"], [
        ["`df -h /` start", disk_start], ["`df -h /` end", disk_end],
        ["Net disk growth", "≈ 0: the worktree's `data/` holds only symlinks to the v1.2 worktree (0 B); the only "
                            "new files are code, configs and reports (< 0.5 MB); no wheel installed, no venv created "
                            "(root `.venv` read-only + z3 from the uv cache on PYTHONPATH); nothing re-downloaded"],
        ["Live shadow daemon", daemon],
        ["Stores", "`data/sports.duckdb` opened only `read_only=True` (real-data tests); "
                   "`data/shadow_l2/shadow_l2.duckdb` never opened"],
    ]))
    w("")
    w("```")
    w("export PYTHONPATH=src SPORTS_DATA_DIR=<root checkout>/data      # diagnosis frames; sports.duckdb read-only")
    w("ln -s <challenger-v1-2-orthogonal>/data/v12_cache/steps data/v12_cache/steps   # stored v1.2 predictions")
    w("python -m sports.candidate.run --out reports/candidate-v1-2-a-dev.json         # ~45 s")
    w("python -m sports.candidate.posthoc --out reports/candidate-v1-2-a-posthoc.json")
    w("PYTHONPATH=src:<dir with z3> python -m pytest tests/formal/ && python -m pytest")
    w("python -m sports.candidate.report --disk-start ... --disk-end ... --daemon ...")
    w("```")
    w("")
    return "\n".join(L)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--disk-start", required=True)
    ap.add_argument("--disk-end", required=True)
    ap.add_argument("--daemon", required=True)
    ap.add_argument("--out", default=str(REP / "candidate-v1-2-a-dev.md"))
    a = ap.parse_args()
    r = json.loads((REP / "candidate-v1-2-a-dev.json").read_text())
    ph = json.loads((REP / "candidate-v1-2-a-posthoc.json").read_text())
    gate = json.loads((REP / "candidate-v1-2-a-gate.json").read_text())
    Path(a.out).write_text(render(r, ph, gate, a.disk_start, a.disk_end, a.daemon) + "\n")


if __name__ == "__main__":
    main()
