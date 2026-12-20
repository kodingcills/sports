"""Frozen configuration of release candidate v1.2-a (development scoring only).

Probability source: Challenger v1.2 ``s4_agn`` (``m3+lamp+ifs+agn``, Hurdle-BQN on ``m3+lamp+agn``, city-agnostic,
frozen M3 hyperparameters), read from its stored walk-forward predictions. Nothing is refitted here.

Execution: Challenger v2 Component A exactly as frozen in ``sports.v2.config.AMMConfig`` (logit AMM, Jacobian
inventory skew, variance-scaled half-spread, two-sided quotes <= 1 tick inside / <= 3 behind the touch, $3.00
event / 3-contract bracket / $12.00 portfolio caps over every fill subset), M3 pull window (candles ending
:52-:56), 17:00 anchor excluded, one contract per order. Components B and C are off.

Secondary diagnostic sizer ("fixed Kelly"): the M4 frozen Kelly diagnostic (``configs/m4_maker_shadow_frozen.json``
``kelly``: no Baker-McHale shrink, stack probability used directly, maker prices, fee 0, bankroll $50, depth cap
10) solved jointly over Component A's candidate quotes of the event snapshot, floored to whole contracts, then
admitted greedily in Component A's order and clipped down to the largest size Component A's caps accept.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
NAME = "candidate-v1-2-a"

SOURCE_COMMITS = {
    "challenger-v1-2-orthogonal": "e2964d8b9d00cfc258489d07309b2ea323768a94",
    "formal-verification": "95937f2739bf873b859d50fd3e72563f60c3fbe1",
    "challenger-v2": "50190fde8a6462050c5b0ed111e92d4b6ae73931",
    "main": "c881b2176acb284a0b57ac8f8419a1db23380813",
}

# stored walk-forward predictions of the Challenger v1.2 steps (git-ignored; same frame layout as the M3 eval frame)
STEP_DIR = Path(os.environ.get("CANDIDATE_STEP_DIR", REPO / "data" / "v12_cache" / "steps"))
S4_STEP = "s4_agn"
S4_SPEC = "m3+lamp+ifs+agn:agn:hurdle=m3+lamp+agn"
# sha256 of the frozen inputs (checked before any row is scored)
INPUT_SHA256 = {
    "s0_m3.parquet": "9a8e79b6b1a0b95bb8a557c0f571d50f73b4037e34c793b48f00826388ede0b3",
    "s3_lamp_ifs.parquet": "220e70f72a723bcbd96898b87cb3260455048db458dc16324b7d9bc03f10c0a8",
    "s4_agn.parquet": "3010a5f71f8413df00694073520e733c1d09b49922d75190a6630c60959c9ba0",
    "d1_m3_agn.parquet": "659f011a5b5f7aaaae268f58d89751305b92c082f4b4fa491f57ebe78175d703",
    "m3_dev_fixed25m_eval.parquet": "e1b099caac187a773d2daa4d4ad554be705ae57d4e6b4d6e09ab74f2a2b4806c",
    "m3_dev_candles_1m.parquet": "2a6f766c8156ff5eb5304ab987a0ea016adc6b29ee1b767706e70ac5c252f4aa",
}

M4_CONFIG = REPO / "configs" / "m4_maker_shadow_frozen.json"


@dataclass(frozen=True)
class FixedKelly:
    bankroll: float = 50.0
    depth_cap: int = 10
    fee_rate: float = 0.0
    shrink: str = "none"

    @classmethod
    def from_m4(cls, path: Path = M4_CONFIG) -> "FixedKelly":
        k = json.loads(path.read_text())["kelly"]
        if k["shrink"] != "none" or k["fee_rate"] != 0.0:
            raise ValueError("the frozen M4 Kelly diagnostic is no-shrink, fee 0")
        return cls(bankroll=float(k["bankroll"]), depth_cap=int(k["depth_cap"]), fee_rate=float(k["fee_rate"]),
                   shrink=k["shrink"])


# Scored rows: (name, probability step, v2 components, sizer, role). Only the two "new" rows are new trials.
ROWS = (
    ("m3_maker", "m3", "", None, "baseline: M3 simple trade-through maker ex-17:00 (reproduce $433.50)"),
    ("s4_maker", "s4_agn", "", None, "baseline: s4 simple maker ex-17:00 (reproduce $555.77)"),
    ("m3_A", "m3", "A", None, "baseline: M3 + Component A (reproduce $458.60)"),
    ("s4_A", "s4_agn", "A", None, "NEW (primary): s4 + Component A"),
    ("s4_A_kelly", "s4_agn", "A", "fixed_kelly", "NEW (secondary diagnostic): s4 + Component A + fixed Kelly size"),
    # interaction diagnostics on already-scored v1.2 configurations (simple maker; reproductions, not new trials)
    ("s3_maker", "s3_lamp_ifs", "", None, "reproduction: s3 simple maker ex-17:00 ($505.11)"),
    ("d1_maker", "d1_m3_agn", "", None, "reproduction: d1 (M3 + agn, no signals) simple maker ex-17:00 ($418.82)"),
)
NEW_ROWS = ("s4_A", "s4_A_kelly")
PRIMARY = "s4_A"
BASELINES = ("m3_maker", "s4_maker", "m3_A")

REPRO_TARGETS = {
    "m3_maker": {"pnl": 433.50, "orders": 20987, "fills": 11056},
    "s4_maker": {"pnl": 555.77, "fills": 11430},
    "m3_A": {"pnl": 458.60, "orders": 27388, "fills": 15577},
    "s3_maker": {"pnl": 505.11, "fills": 11250},
    "d1_maker": {"pnl": 418.82, "fills": 11199},
}
LL_TARGETS = {"m3": -0.0309, "s3_lamp_ifs": -0.0331, "s4_agn": -0.0354}  # event delta log-loss vs market

TRIALS_BEFORE = 1367
EVENT_CAP_DOLLARS = 3.00
SEASONS = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA",
           9: "SON", 10: "SON", 11: "SON"}

# execution-mode decision for the frozen spatial OOS spec (registered before scoring)
EXECUTION_DECISION_RULE = (
    "Eligible execution modes are those whose development worst-case event loss is <= $3.00 (the locked OOS bar); "
    "among eligible modes of {s4_maker, s4_A} the higher development net P&L point estimate is frozen. If both are "
    "eligible and the paired s4_A - s4_maker difference has a 95% CI containing 0, the higher point estimate still "
    "decides (no re-tuning, no tie-break by any other metric). The fixed-Kelly row is a diagnostic and is never "
    "selected.")
