"""Settlement-oracle gate (probe 1, verdict.md "Settlement oracle").

Label source: the first non-preliminary NWS CLI report for the PIL named in
rules_primary (a report is preliminary iff issued before 00:00 LST ending the
climate day), cross-checked against Kalshi's settled value. Not IEM
json/cli.py: it stores later revisions on at least 7 event-days.

Probe 1 result over 9,569 settled event-days (23 series, 2025-01-01 to
2026-12-18):

    MATCH_FIRST_FINAL_CLI                          9,073
    BRACKET_ONLY_MATCH_FIRST_FINAL_CLI               462
    NO_CLI_FINAL_IN_IEM_ARCHIVE                       19   (not comparable)
    SCALAR_SETTLEMENT                                  5   (not comparable)
    MATCH_CLI_REVISION_ISSUED_BEFORE_SETTLEMENT        4
    BRACKET_ONLY_MATCH_LATER_CLI_REVISION              1
    MISMATCH_KALSHI_EQUALS_PRELIMINARY_CLI             2
    MISMATCH_UNEXPLAINED                               3

First-final match rate = 9,535 / 9,545 = 0.998952..., which probe 1 printed
as "99.90%" but which is BELOW 0.999. Matching any CLI version issued before
settlement = 9,540 / 9,545 = 0.999476...

DECIDED (SPEC.md, Gate G2): the gate is the pre-settlement CLI match. An
event-day passes when Kalshi's settled value equals any official
non-preliminary NWS CLI version issued before Kalshi settlement; the gate
requires that rate >= 0.999 over comparable event-days, and every revision,
mismatch, missing-CLI and scalar case must be routed to
``settlement_exceptions``. The first-final rate is always reported next to
it. The contract terms allow this (the Exchange may use a revision if it
judges the first report materially erroneous).
"""

from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from typing import Mapping

from .schemas import AUTO_PASS_STATUSES

__all__ = ["ORACLE_GATE_RULE", "ORACLE_GATE_THRESHOLD", "PROBE1_ORACLE_COUNTS", "OracleGateResult", "evaluate_oracle_gate"]

ORACLE_GATE_RULE = "pre_settlement_cli_match"  # decided; see module docstring
ORACLE_GATE_THRESHOLD = Fraction(999, 1000)

PROBE1_ORACLE_COUNTS: dict[str, int] = {
    "MATCH_FIRST_FINAL_CLI": 9073,
    "BRACKET_ONLY_MATCH_FIRST_FINAL_CLI": 462,
    "NO_CLI_FINAL_IN_IEM_ARCHIVE": 19,
    "SCALAR_SETTLEMENT": 5,
    "MATCH_CLI_REVISION_ISSUED_BEFORE_SETTLEMENT": 4,
    "BRACKET_ONLY_MATCH_LATER_CLI_REVISION": 1,
    "MISMATCH_KALSHI_EQUALS_PRELIMINARY_CLI": 2,
    "MISMATCH_UNEXPLAINED": 3,
}

NOT_COMPARABLE = frozenset({"NO_CLI_FINAL_IN_IEM_ARCHIVE", "SCALAR_SETTLEMENT"})
PRE_SETTLEMENT_VERSION_MATCH = AUTO_PASS_STATUSES | {
    "MATCH_CLI_REVISION_ISSUED_BEFORE_SETTLEMENT",
    "BRACKET_ONLY_MATCH_LATER_CLI_REVISION",
}


@dataclass(frozen=True)
class OracleGateResult:
    total: int
    comparable: int
    first_final_matches: int
    pre_settlement_matches: int
    first_final_rate: Fraction
    pre_settlement_rate: Fraction
    exceptions_expected: int
    exceptions_recorded: int
    passed: bool
    reasons: tuple[str, ...]


def evaluate_oracle_gate(counts: Mapping[str, int], exceptions_recorded: int) -> OracleGateResult:
    """Gate G2. ``counts`` maps oracle status -> event-days; exact rational rates."""
    unknown = set(counts) - set(PROBE1_ORACLE_COUNTS)
    if unknown:
        raise ValueError(f"unknown oracle statuses {sorted(unknown)}")
    total = sum(counts.values())
    comparable = total - sum(counts.get(s, 0) for s in NOT_COMPARABLE)
    if comparable <= 0:
        raise ValueError("no comparable event-days")
    ff = sum(counts.get(s, 0) for s in AUTO_PASS_STATUSES)
    pre = sum(counts.get(s, 0) for s in PRE_SETTLEMENT_VERSION_MATCH)
    expected = total - ff
    ff_rate, pre_rate = Fraction(ff, comparable), Fraction(pre, comparable)
    reasons = []
    if pre_rate < ORACLE_GATE_THRESHOLD:
        reasons.append(f"pre-settlement CLI match rate {float(pre_rate):.6f} < 0.999")
    if exceptions_recorded != expected:
        reasons.append(f"exceptions table has {exceptions_recorded} rows, expected {expected}")
    return OracleGateResult(
        total, comparable, ff, pre, ff_rate, pre_rate, expected, exceptions_recorded, not reasons, tuple(reasons)
    )
