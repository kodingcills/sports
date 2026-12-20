"""Erratum to the one-shot 17-city score: the flat-taker blocks recomputed with the attribution fix.

    python -m sports.spatial17.erratum --scored research/reports/oos_17_cities_results.json \
        --out research/reports/oos_17_cities_taker_erratum.json

What was wrong (scorer at dee34b8, found after the score): ``score.taker_trades`` read each 06 / 10 / 14 taker
trade's climate date, city, regime and anchor from the unfiltered evaluation frame, but ``v11score.taker`` numbers
its trades in the hours-filtered, re-indexed frame. Every per-trade amount (P&L, cost, fee, half-spread) was right,
so the pooled point estimates were right; the date allocation (hence the pooled bootstrap CIs) and the per-city /
per-regime / per-anchor taker tables were wrong. The all-anchor taker (no filter) was unaffected; nothing else in
the score reads ``taker_trades``.

This module recomputes exactly those blocks with the fixed function, on the same sha256-checked evaluation frame and
the same bootstrap draws (block 7, B = 2,000, seed 20261220), re-evaluates B2 and the verdict, and appends an
``erratum`` entry (not a second ``scored`` entry) to both ledgers. Nothing else is recomputed or changed.
"""

from __future__ import annotations

import argparse
import copy
import json
import subprocess
from pathlib import Path

from sports.candidate.frames import sha256
from sports.spatial import unlock
from sports.v2 import backtest as bt

from . import config as C
from . import score as SC
from .run import ledger_entries, ledger_record


def corrected_taker(f, bb, cb, reg_cities: dict) -> dict:
    tk = SC.taker_trades(f, cb, bt.EX17)
    tk_all = SC.taker_trades(f, cb, None)
    cities = sorted(f["city"].unique())
    return {"ex17": SC.taker_metrics(tk, bb), "all_anchors": SC.taker_metrics(tk_all, bb),
            "per_city": {c: SC.taker_metrics(tk, bb, (tk["city"] == c).to_numpy()) for c in cities},
            "per_regime": {r: SC.taker_metrics(tk, bb, tk["city"].isin(cs).to_numpy()) for r, cs in reg_cities.items()},
            "per_anchor": {f"{h:02d}:00": SC.taker_metrics(tk, bb, (tk["local_hour"] == h).to_numpy())
                           for h in SC.ANCHORS},
            "middle_zone": SC.taker_metrics(tk, bb, (tk["zone"] == SC.v11score.MIDDLE))}


def run(scored_path: Path, out_path: Path, log=print) -> dict:
    spec = C.frozen()
    entries = [e for e in ledger_entries() if e.get("test") == C.TEST_NAME and e.get("status") == "scored"]
    if not entries:
        raise RuntimeError("no scored entry: the erratum applies to a scored run only")
    got = sha256(scored_path)
    if got not in {e["result_sha256"] for e in entries}:
        raise RuntimeError(f"{scored_path} sha256 {got} is not the ledgered result")
    scored = json.loads(scored_path.read_text())
    f, _, info = SC.load_inputs(spec)
    if info["eval_sha256"] != scored["inputs"]["eval_sha256"]:
        raise RuntimeError("evaluation frame differs from the scored one")
    dates = sorted(f["climate_date"].unique())
    bb = bt.BlockBoot(dates, B=scored["meta"]["B"], block=scored["meta"]["block"], seed=scored["meta"]["seed"])
    cb = SC.CircDateBoot(bb)
    reg_cities = scored["meta"]["regime_cities"]
    new = corrected_taker(f, bb, cb, reg_cities)
    old = scored["taker"]
    for k in ("trades", "contracts", "stake", "fees", "half_spread_paid"):  # amounts must be unchanged
        if abs(new["ex17"][k] - old["ex17"][k]) > 1e-6 or abs(new["all_anchors"][k] - old["all_anchors"][k]) > 1e-6:
            raise RuntimeError(f"pooled taker {k} changed: the fix must only move attributions")
    if abs(new["ex17"]["pnl"]["est"] - old["ex17"]["pnl"]["est"]) > 1e-9:
        raise RuntimeError("pooled taker P&L point estimate changed")
    if new["all_anchors"] != old["all_anchors"]:
        raise RuntimeError("the unfiltered taker block changed; it was not affected by the bug")
    gate = scored["leakage_gate"]
    maker = scored["makers"][SC.PRIMARY]
    b1 = scored["bar1"]["event_dll_vs_market"]
    v_new = SC.verdict(b1, new["ex17"], maker, gate)
    per_city = {c: SC.verdict(scored["bar1"]["per_city"][c], new["per_city"][c],
                              scored["maker_per_city"][SC.PRIMARY][c], gate) for c in new["per_city"]}
    per_regime = {r: SC.verdict(scored["bar1"]["per_regime"][r], new["per_regime"][r],
                                scored["maker_per_regime"][SC.PRIMARY][r], gate) for r in reg_cities}
    bars_old = {c["id"]: c["pass"] for c in scored["verdict"]["criteria"]}
    bars_new = {c["id"]: c["pass"] for c in v_new["criteria"]}
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=C.REPO).stdout.strip()
    out = {"scored_result_sha256": got, "fix_commit_parent": head,
           "what": "flat-taker date / city / regime / anchor attribution (06 / 10 / 14 block) recomputed with the fixed "
                   "score.taker_trades; pooled amounts and point estimates unchanged (asserted)",
           "bars_as_scored": bars_old, "bars_corrected": bars_new, "verdict_as_scored": scored["verdict"]["all_pass"],
           "verdict_corrected": v_new["all_pass"], "taker_as_scored": old, "taker_corrected": new,
           "verdict_corrected_detail": v_new, "verdict_per_city_corrected": per_city,
           "verdict_per_regime_corrected": per_regime}
    out_path.write_text(json.dumps(out, indent=1, default=str) + "\n")
    ledger_record({"test": C.TEST_NAME, "status": "erratum", "recorded_at": C.stamp(), "git_head": head,
                   "scored_result_sha256": got, "erratum_file": str(out_path), "erratum_sha256": sha256(out_path),
                   "affects": "taker attribution only", "bars_corrected": bars_new,
                   "verdict_unchanged": bars_old == bars_new})
    log(f"B2 as scored {old['ex17']['pnl']} -> corrected {new['ex17']['pnl']}; bars {bars_old} -> {bars_new}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scored", default=str(C.REPO / "research" / "reports" / "oos_17_cities_results.json"))
    ap.add_argument("--out", default=str(C.REPO / "research" / "reports" / "oos_17_cities_taker_erratum.json"))
    a = ap.parse_args()
    with unlock.scope17():
        run(Path(a.scored), Path(a.out))


if __name__ == "__main__":
    main()
