"""Post-hoc slices of the candidate rows (written after the pre-registered run; select nothing, add no trial).

* LAMP gap: 2026-03-27 .. 2026-03-29 are absent from the NOAA LAMP archive (every cycle), so s4 / s3 run there
  without LAMP features. Slice every row's P&L and the event log-loss on those dates vs all other dates.

    SPORTS_DATA_DIR=<root checkout>/data PYTHONPATH=src python -m sports.candidate.posthoc --out reports/candidate-v1-2-a-posthoc.json
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np

from sports.v2 import backtest as bt
from sports.v2.config import V2Config

from . import config as C
from . import frames
from .run import event_table

LAMP_GAP = (dt.date(2026, 3, 27), dt.date(2026, 3, 28), dt.date(2026, 3, 29))


def run(out: Path) -> dict:
    cfg = V2Config()
    base, c1 = frames.load_base()
    ex = bt.fill_extremes(base, c1, None, None, cfg.window_min)
    steps = {s: frames.load_step(s, base) for s in ("m3", "s3_lamp_ifs", "s4_agn")}
    res: dict = {"lamp_gap_dates": [str(d) for d in LAMP_GAP], "rows": {}, "event_ll_vs_market": {}}
    for name, step, comps, sizer, _ in C.ROWS:
        if sizer is not None or step not in steps:
            continue
        o = bt.simulate(steps[step], ex, ex, comps, cfg, {})
        fl = o[o["filled"]]
        gap = fl["climate_date"].isin(LAMP_GAP)
        res["rows"][name] = {"gap_pnl": float(fl.loc[gap, "net1"].sum()), "gap_fills": int(gap.sum()),
                             "other_pnl": float(fl.loc[~gap, "net1"].sum()), "other_fills": int((~gap).sum())}
    for s, f in steps.items():
        t = event_table(f)
        gap = t["climate_date"].isin(LAMP_GAP).to_numpy()
        d = (t["ll"] - t["ll_mkt"]).to_numpy()
        res["event_ll_vs_market"][s] = {"gap": float(d[gap].mean()), "gap_event_snapshots": int(gap.sum()),
                                        "other": float(d[~gap].mean())}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="reports/candidate-v1-2-a-posthoc.json")
    print(json.dumps(run(Path(ap.parse_args().out)), indent=1))


if __name__ == "__main__":
    main()
