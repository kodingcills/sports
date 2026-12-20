"""Strict Pydantic v2 row models and DuckDB DDL for the v1 benchmark store.

Conventions
    * Every ``*_ts`` value is UTC. Pydantic models require timezone-aware
      datetimes with a zero UTC offset; DuckDB stores them as naive
      ``TIMESTAMP`` in UTC (``to_row`` strips the tzinfo).
    * Point-in-time source tables carry ``available_at_ts``: the earliest
      instant the row could have been known. Feature joins must filter
      ``available_at_ts <= as_of_ts`` (see ``leakage.py``).
    * Temperatures that feed the running max are stored as integer tenths of
      C (probe 3: never whole C); F is derived with ``tenth_c_to_f``.
    * Money is ``Decimal`` / ``DECIMAL``; probabilities are DOUBLE in [0, 1].

Sources for every constant are cited inline and in SPEC.md.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
from decimal import Decimal
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from .fees import parse_kalshi_ticker
from .metar import HFMETAR_ABSENT_STATIONS

__all__ = [
    "ASOS_MINUTE_MIN_DELAY",
    "OBS_AVAILABILITY_LAG",
    "OBS_LAG_MIN",
    "M1_OBS_AVAILABILITY_LAG",
    "M2_OBS_AVAILABILITY_LAG",
    "M3_GUIDANCE_SOURCES",
    "M3_NWP_SOURCES",
    "PUBLISH_LAG_SAFETY_MIN",
    "PUBLISH_LAG_OBSERVED_P99_MIN",
    "PUBLISH_LAG_SECONDS",
    "STATIONS",
    "TABLES",
    "V1_NWP_SOURCES",
    "AsosObservation",
    "CliReport",
    "DsmReport",
    "SettlementLabel",
    "DecisionSnapshot",
    "KalshiCandle",
    "KalshiMarket",
    "ModelPrediction",
    "NwpPointForecast",
    "ScorecardRun",
    "SettlementException",
    "Station",
    "create_tables",
    "insert_rows",
    "lst_day_bounds_utc",
    "nwp_available_at",
]

# --------------------------------------------------------------------------
# Publish lag (probe 2, evidence/02_lastmodified_lag_summary.csv, recent window
# 2026-12-12..19). available_at_ts = init_ts + (p99 + 10 min). Never S3
# LastModified: HRRR <= 2020-06 and AIGEFS objects were re-copied.
# --------------------------------------------------------------------------
PUBLISH_LAG_SAFETY_MIN = 10.0
PUBLISH_LAG_OBSERVED_P99_MIN: dict[str, float] = {
    "HRRR": 97.8,  # HRRR_sfc
    "GEFS": 253.0,  # GEFS_0p25_members (last member)
    "NBM_CORE": 229.2,  # NBM_core_co (p99 inflated by outliers, max 230.5)
    "NBM_QMD": 514.1,  # NBM_qmd_co
    "RRFS": 159.7,  # RRFS_3km_conus
    "AIGFS": 1373.3,  # AIGFS_sfc
    "AIGEFS": 5042.3,  # AIGEFS_sfc_members (24/80 recent cycle-fxx > 24 h)
    # Milestone 3 station guidance (probe 4, research/spikes/probe-4-m3-guidance/evidence/summary.json,
    # measured 2026-12-19): lag from the IEM ``runtime`` label to the product's write time.
    "LAMP": 38.0,  # LAV: NOMADS listing of lmp.tHH30z.lavtxt.ascii, 24 cycles (p50 36.0, max 38.0)
    "NBS": 86.4,  # S3 LastModified of blend_nbstx, 166 cycles (p50 44.6, max 97.5)
    "NBE": 106.2,  # S3 LastModified of blend_nbetx, 166 cycles (p50 48.7, max 107.8)
    "GFS_MOS": float("nan"),  # UNMEASURED (NaN): no publish timestamp was readable; bound below
}
PUBLISH_LAG_SECONDS: dict[str, int] = {
    "HRRR": 6468,  # 107.8 min
    "GEFS": 15780,  # 263.0 min
    "NBM_CORE": 14352,  # 239.2 min
    "NBM_QMD": 31446,  # 524.1 min
    "RRFS": 10182,  # 169.7 min
    "AIGFS": 82998,  # 1383.3 min
    "AIGEFS": 303138,  # 5052.3 min
    # Milestone 3: p99 + 10 min, raised to the observed maximum when that is larger (NBS), rounded up
    # to the whole minute. GFS MOS (MAV) is a conservative bound, not a measurement: every cycle is
    # treated as unavailable until the next synoptic cycle time (init + 6 h), well after the GFS
    # itself finishes (probe 4: NOMADS com/gfs_mos returned empty listings and IEM AFOS 'entered'
    # equals the WMO header time).
    "LAMP": 2880,  # 48 min
    "NBS": 5880,  # 98 min (observed max 97.5 > p99 + 10 = 96.4)
    "NBE": 7020,  # 117 min
    "GFS_MOS": 21600,  # 360 min (bound)
}
# Probe 2 DECISION names HRRR, GEFS 0.25, NBM core + qmd; RRFS is live in
# parallel since 2026-08-12. AIGFS/AIGEFS have lag tables but are not v1
# inputs (AIGEFS objects were re-copied; >24 h lags).
V1_NWP_SOURCES = ("HRRR", "GEFS", "NBM_CORE", "NBM_QMD", "RRFS")
NwpSource = Literal["HRRR", "GEFS", "NBM_CORE", "NBM_QMD", "RRFS", "AIGFS", "AIGEFS", "LAMP", "NBS", "NBE", "GFS_MOS"]
# Milestone 3 inputs added to the store (station guidance from the IEM MOS archive; AIGFS from NODD S3).
M3_GUIDANCE_SOURCES = ("LAMP", "GFS_MOS", "NBS", "NBE")
M3_NWP_SOURCES = ("HRRR", "GEFS", "NBM_CORE", "AIGFS") + M3_GUIDANCE_SOURCES

# Probe 2: 1-min / 5-min ASOS (asos1min.py) lags ~5.5-5.6 days and is whole F;
# contract: its available_at >= obs day + 6 days; never used live.
ASOS_MINUTE_MIN_DELAY = dt.timedelta(days=6)

# --------------------------------------------------------------------------
# Observation availability. IEM exposes no per-row ingest time, so
# available_at_ts = obs_ts + a fixed per-kind lag; the ingester enforces
# available_at_ts - obs_ts == OBS_AVAILABILITY_LAG[report_kind] exactly.
#
# Milestone 3 (SPEC 4.6, current): HFMETAR 25 min (1500 s), METAR/SPECI 25 min (1500 s).
# HFMETAR is raised from the Milestone-2 900 s so that it sits ABOVE the largest first-seen IEM latency
# observed by the Milestone-1 live sampler (23.8 min): no optimistic feed-speed assumption remains.
# Evidence (Milestone 1 / probe 2): newest hourly METAR 24.4-26.4 min old at query time; 11 HFMETAR
# first-seen arrivals at IEM with latency <= 23.8 min. The Milestone-2 near-live values are kept as
# M2_OBS_AVAILABILITY_LAG for the 25 min vs 15 min HFMETAR lag-sensitivity run.
# --------------------------------------------------------------------------
OBS_LAG_MIN: dict[str, int] = {"METAR": 25, "SPECI": 25, "HFMETAR": 25}
OBS_AVAILABILITY_LAG: dict[str, dt.timedelta] = {k: dt.timedelta(minutes=v) for k, v in OBS_LAG_MIN.items()}
M2_OBS_AVAILABILITY_LAG: dict[str, dt.timedelta] = {
    "METAR": dt.timedelta(minutes=25), "SPECI": dt.timedelta(minutes=25), "HFMETAR": dt.timedelta(minutes=15)}
# Milestone-1 values, kept for the record and for lag-sensitivity reruns.
M1_OBS_AVAILABILITY_LAG: dict[str, dt.timedelta] = {
    "METAR": dt.timedelta(minutes=90), "SPECI": dt.timedelta(minutes=90), "HFMETAR": dt.timedelta(minutes=120)}


# --------------------------------------------------------------------------
# Stations (probe 1: probe.py SERIES table and evidence/station_to_ticker_map.json)
# --------------------------------------------------------------------------
class Station(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")
    series_ticker: str
    cli_pil: str
    station_id: str
    iana_tz: str
    lst_utc_offset_h: int


def _st(series: str, pil: str, icao: str, tz: str, off: int) -> Station:
    return Station(series_ticker=series, cli_pil=pil, station_id=icao, iana_tz=tz, lst_utc_offset_h=off)


STATIONS: dict[str, Station] = {
    s.series_ticker: s
    for s in (
        _st("KXHIGHNY", "CLINYC", "KNYC", "America/New_York", -5),
        _st("KXHIGHCHI", "CLIMDW", "KMDW", "America/Chicago", -6),
        _st("KXHIGHMIA", "CLIMIA", "KMIA", "America/New_York", -5),
        _st("KXHIGHAUS", "CLIAUS", "KAUS", "America/Chicago", -6),
        _st("KXHIGHLAX", "CLILAX", "KLAX", "America/Los_Angeles", -8),
        _st("KXHIGHDEN", "CLIDEN", "KDEN", "America/Denver", -7),
        _st("KXHIGHPHIL", "CLIPHL", "KPHL", "America/New_York", -5),
        _st("KXHIGHTATL", "CLIATL", "KATL", "America/New_York", -5),
        _st("KXHIGHTBOS", "CLIBOS", "KBOS", "America/New_York", -5),
        _st("KXHIGHTDC", "CLIDCA", "KDCA", "America/New_York", -5),
        _st("KXHIGHTDAL", "CLIDFW", "KDFW", "America/Chicago", -6),
        _st("KXHIGHTHOU", "CLIHOU", "KHOU", "America/Chicago", -6),
        _st("KXHIGHTSEA", "CLISEA", "KSEA", "America/Los_Angeles", -8),
        _st("KXHIGHTSFO", "CLISFO", "KSFO", "America/Los_Angeles", -8),
        _st("KXHIGHTPHX", "CLIPHX", "KPHX", "America/Phoenix", -7),
        _st("KXHIGHTLV", "CLILAS", "KLAS", "America/Los_Angeles", -8),
        _st("KXHIGHTMIN", "CLIMSP", "KMSP", "America/Chicago", -6),
        _st("KXHIGHTSATX", "CLISAT", "KSAT", "America/Chicago", -6),
        _st("KXHIGHTOKC", "CLIOKC", "KOKC", "America/Chicago", -6),
        _st("KXHIGHTNOLA", "CLIMSY", "KMSY", "America/Chicago", -6),
        _st("KXHIGHTSAN", "CLISAN", "KSAN", "America/Los_Angeles", -8),
        _st("KXHIGHTEWR", "CLIEWR", "KEWR", "America/New_York", -5),
        _st("KXHIGHTTTN", "CLITTN", "KTTN", "America/New_York", -5),
        # listed 2026-08-28; added for the 17-city spatial OOS test (NWS station metadata, rules text CLISDF)
        _st("KXHIGHTSDF", "CLISDF", "KSDF", "America/Kentucky/Louisville", -5),
    )
}
_PIL_OFFSET = {s.cli_pil: s.lst_utc_offset_h for s in STATIONS.values()}


def lst_day_bounds_utc(climate_date: dt.date, lst_utc_offset_h: int) -> tuple[dt.datetime, dt.datetime]:
    """[start, end) of the NWS climate day in UTC: 00:00-24:00 LST, no DST.

    During DST this is 01:00-00:59 local clock time (probe 1).
    """
    tz = dt.timezone(dt.timedelta(hours=lst_utc_offset_h))
    start = dt.datetime.combine(climate_date, dt.time(0, 0), tzinfo=tz).astimezone(dt.timezone.utc)
    return start, start + dt.timedelta(days=1)


def nwp_available_at(source: str, init_ts: dt.datetime) -> dt.datetime:
    return init_ts + dt.timedelta(seconds=PUBLISH_LAG_SECONDS[source])


# --------------------------------------------------------------------------
# Field types
# --------------------------------------------------------------------------
def _utc(v: dt.datetime) -> dt.datetime:
    if v.tzinfo is None or v.utcoffset() != dt.timedelta(0):
        raise ValueError("timestamps must be timezone-aware UTC")
    return v


def _finite(v: float) -> float:
    if not math.isfinite(v):
        raise ValueError("must be finite")
    return v


UtcTs = Annotated[dt.datetime, AfterValidator(_utc)]
Finite = Annotated[float, AfterValidator(_finite)]
Prob = Annotated[float, Field(ge=0.0, le=1.0), AfterValidator(_finite)]
Dollars = Annotated[Decimal, Field(ge=Decimal(0), le=Decimal(1), max_digits=6, decimal_places=4)]
Sha256 = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
StationId = Annotated[str, Field(pattern=r"^[A-Z0-9]{3,4}$")]


class _Row(BaseModel):
    model_config = ConfigDict(strict=True, frozen=True, extra="forbid")

    def to_row(self) -> tuple:
        out = []
        for name in type(self).model_fields:
            v = getattr(self, name)
            if isinstance(v, dt.datetime):
                v = v.astimezone(dt.timezone.utc).replace(tzinfo=None)
            out.append(v)
        return tuple(out)


# --------------------------------------------------------------------------
# Point-in-time sources
# --------------------------------------------------------------------------
class NwpPointForecast(_Row):
    source: NwpSource
    member: str = Field(min_length=1)  # e.g. "det", "gep01"
    station_id: StationId
    init_ts: UtcTs
    fxx: int = Field(ge=0)
    valid_ts: UtcTs
    var: str = Field(min_length=1)
    level: str = Field(min_length=1)
    quantile: float | None = Field(default=None, gt=0.0, lt=1.0)  # NBM qmd percentiles
    value: Finite
    s3_key: str
    s3_last_modified_ts: UtcTs | None = None  # audit only; never drives availability
    publish_lag_s: int
    available_at_ts: UtcTs

    @model_validator(mode="after")
    def _check(self) -> "NwpPointForecast":
        if self.valid_ts != self.init_ts + dt.timedelta(hours=self.fxx):
            raise ValueError("valid_ts must equal init_ts + fxx hours")
        if self.publish_lag_s != PUBLISH_LAG_SECONDS[self.source]:
            raise ValueError("publish_lag_s must be the probe-2 p99 + 10 min constant for the source")
        if self.available_at_ts != nwp_available_at(self.source, self.init_ts):
            raise ValueError("available_at_ts must equal init_ts + publish lag (never S3 LastModified)")
        return self


ReportKind = Literal["METAR", "SPECI", "HFMETAR", "ASOS1MIN", "ASOS5MIN"]
Precision = Literal["TENTH_C", "WHOLE_C", "WHOLE_F"]


class AsosObservation(_Row):
    station_id: StationId
    obs_ts: UtcTs
    report_kind: ReportKind
    raw_text: str | None = None
    tgroup_tenth_c: int | None = None
    body_whole_c: int | None = None
    six_hr_max_tenth_c: int | None = None
    iem_tmpf: float | None = None  # audit only (IEM column); "M" -> None
    whole_f: int | None = None  # 1-min / 5-min ASOS value (whole F)
    precision: Precision
    available_at_ts: UtcTs

    @model_validator(mode="after")
    def _check(self) -> "AsosObservation":
        if self.available_at_ts < self.obs_ts:
            raise ValueError("available_at_ts must be >= obs_ts")
        if self.report_kind in ("ASOS1MIN", "ASOS5MIN"):
            if self.precision != "WHOLE_F" or self.whole_f is None:
                raise ValueError("1-min/5-min ASOS rows are whole F")
            if self.tgroup_tenth_c is not None or self.six_hr_max_tenth_c is not None:
                raise ValueError("1-min/5-min ASOS rows carry no 0.1 C groups")
            day0 = dt.datetime.combine(self.obs_ts.date(), dt.time(0), tzinfo=dt.timezone.utc)
            if self.available_at_ts < day0 + ASOS_MINUTE_MIN_DELAY:
                raise ValueError("1-min/5-min ASOS available_at_ts must be >= obs day + 6 days (offline only)")
            return self
        if self.whole_f is not None:
            raise ValueError("whole_f is only for 1-min/5-min ASOS rows")
        if self.raw_text is None:
            raise ValueError("METAR/SPECI/HFMETAR rows keep raw_text")
        want = "TENTH_C" if self.tgroup_tenth_c is not None else "WHOLE_C"
        if self.precision != want:
            raise ValueError(f"precision must be {want} (TENTH_C iff a T-group was parsed)")
        if self.report_kind == "HFMETAR":
            if self.station_id in HFMETAR_ABSENT_STATIONS:
                raise ValueError(f"{self.station_id} has no HFMETAR (probe 2)")
            if self.iem_tmpf is not None:
                raise ValueError("HFMETAR temperature comes from the raw T-group; IEM tmpf is M")
        return self


class CliReport(_Row):
    pil: str = Field(pattern=r"^CLI[A-Z]{3}$")
    station_id: StationId
    summary_date: dt.date
    lst_utc_offset_h: int = Field(ge=-12, le=14)
    issued_at_ts: UtcTs  # WMO header DDHHMM anchored to the IEM filename timestamp
    wmo_header: str | None = None
    is_preliminary: bool
    is_corrected: bool
    maximum_f: int | None  # "MM" -> None; record flag "92R" -> 92
    version_rank: int = Field(ge=1)  # 1 = earliest issuance for (pil, summary_date)
    raw_text: str
    raw_text_sha256: Sha256
    available_at_ts: UtcTs

    @model_validator(mode="after")
    def _check(self) -> "CliReport":
        if hashlib.sha256(self.raw_text.encode()).hexdigest() != self.raw_text_sha256:
            raise ValueError("raw_text_sha256 does not match raw_text")
        if self.available_at_ts != self.issued_at_ts:
            raise ValueError("available_at_ts must equal issued_at_ts")
        known = _PIL_OFFSET.get(self.pil)
        if known is not None and known != self.lst_utc_offset_h:
            raise ValueError(f"{self.pil} is LST UTC{known:+d}")
        _, day_end = lst_day_bounds_utc(self.summary_date, self.lst_utc_offset_h)
        if self.is_preliminary != (self.issued_at_ts < day_end):
            raise ValueError("is_preliminary must equal issued_at_ts < end of the LST climate day")
        return self


class DsmReport(_Row):
    """One ASOS Daily Summary Message record (whole F), every issuance kept.

    Issuance time comes from the IEM AFOS zip filename / WMO header (probe 2:
    fmt=text strips the headers). Intermediate issuances (e.g. "KMDW DS 1500
    10/12") carry the local-standard-time stamp in ``as_of_lst_hhmm``.
    """

    pil: str = Field(pattern=r"^DSM[A-Z]{3}$")
    station_id: StationId
    summary_date: dt.date
    issued_at_ts: UtcTs
    is_intermediate: bool
    as_of_lst_hhmm: str | None = Field(default=None, pattern=r"^\d{4}$")
    max_f: int | None
    max_time_lst_hhmm: str | None = Field(default=None, pattern=r"^\d{4}$")
    raw_text: str
    raw_text_sha256: Sha256
    available_at_ts: UtcTs

    @model_validator(mode="after")
    def _check(self) -> "DsmReport":
        if hashlib.sha256(self.raw_text.encode()).hexdigest() != self.raw_text_sha256:
            raise ValueError("raw_text_sha256 does not match raw_text")
        if self.available_at_ts < self.issued_at_ts:
            raise ValueError("available_at_ts must be >= issued_at_ts")
        if self.is_intermediate != (self.as_of_lst_hhmm is not None):
            raise ValueError("intermediate DSMs carry as_of_lst_hhmm, finals do not")
        return self


# --------------------------------------------------------------------------
# Kalshi
# --------------------------------------------------------------------------
class KalshiMarket(_Row):
    ticker: str
    event_ticker: str
    series_ticker: str
    climate_date: dt.date
    strike_type: Literal["between", "greater", "less"] | None
    floor_strike: float | None
    cap_strike: float | None
    yes_sub_title: str | None = None
    result: Literal["yes", "no", "scalar"] | None = None
    settlement_value_dollars: Dollars | None = None
    expiration_value: str | None = None  # numeric, empty, or a bracket label
    settlement_ts: UtcTs | None = None
    close_time: UtcTs
    rules_primary: str
    status: str
    source_tier: Literal["live", "historical"]

    @model_validator(mode="after")
    def _check(self) -> "KalshiMarket":
        ev = parse_kalshi_ticker(self.event_ticker)
        mk = parse_kalshi_ticker(self.ticker)
        if ev.strike_code is not None or mk.strike_code is None:
            raise ValueError("event_ticker must be an event, ticker must be a market")
        if mk.event_ticker != ev.event_ticker:
            raise ValueError("market ticker does not belong to event_ticker")
        if self.climate_date != ev.climate_date:
            raise ValueError("climate_date must come from the event ticker (not close_time)")
        if self.series_ticker != ev.series_ticker:
            raise ValueError(f"series_ticker must be {ev.series_ticker}")
        st, lo, hi = self.strike_type, self.floor_strike, self.cap_strike
        if st == "between" and (lo is None or hi is None or lo > hi):
            raise ValueError("between needs floor_strike <= cap_strike")
        if st == "greater" and (lo is None or hi is not None):
            raise ValueError("greater needs floor_strike only")
        if st == "less" and (hi is None or lo is not None):
            raise ValueError("less needs cap_strike only")
        return self

    def reported_bracket(self) -> tuple[int | None, int | None]:
        """Inclusive integer bracket of the reported high that pays YES.

        Observed in probe 1 settled events: between 67/68 -> "67 to 68";
        greater 70 -> "71 or above"; less 63 -> "62 or below".
        """
        def as_int(x: float | None) -> int:
            if x is None or x != int(x):
                raise ValueError("strike is not an integer")
            return int(x)

        if self.strike_type == "between":
            return as_int(self.floor_strike), as_int(self.cap_strike)
        if self.strike_type == "greater":
            return as_int(self.floor_strike) + 1, None
        if self.strike_type == "less":
            return None, as_int(self.cap_strike) - 1
        raise ValueError("strike_type is null (legacy market): parse yes_sub_title")


class KalshiCandle(_Row):
    market_ticker: str
    period_interval_min: Literal[1, 60, 1440]
    end_period_ts: UtcTs
    source_tier: Literal["historical", "live"]
    yes_bid_open: Dollars | None
    yes_bid_high: Dollars | None
    yes_bid_low: Dollars | None
    yes_bid_close: Dollars | None
    yes_ask_open: Dollars | None
    yes_ask_high: Dollars | None
    yes_ask_low: Dollars | None
    yes_ask_close: Dollars | None
    price_open: Dollars | None
    price_high: Dollars | None
    price_low: Dollars | None
    price_close: Dollars | None
    price_mean: Dollars | None
    price_previous: Dollars | None
    volume: Decimal | None
    open_interest: Decimal | None
    available_at_ts: UtcTs  # = end_period_ts: a candle is known when its period ends

    @model_validator(mode="after")
    def _check(self) -> "KalshiCandle":
        if self.available_at_ts != self.end_period_ts:
            raise ValueError("available_at_ts must equal end_period_ts")
        if (
            self.yes_bid_close is not None
            and self.yes_ask_close is not None
            and self.yes_bid_close > self.yes_ask_close
        ):
            raise ValueError("yes_bid_close must be <= yes_ask_close")
        return self

    @classmethod
    def from_normalized(cls, c: Any) -> "KalshiCandle":
        d = {k: getattr(c, k) for k in c.__dataclass_fields__}
        return cls(**d, available_at_ts=c.end_period_ts)


OracleStatus = Literal[
    "MATCH_FIRST_FINAL_CLI",
    "BRACKET_ONLY_MATCH_FIRST_FINAL_CLI",
    "NO_CLI_FINAL_IN_IEM_ARCHIVE",
    "SCALAR_SETTLEMENT",
    "MATCH_CLI_REVISION_ISSUED_BEFORE_SETTLEMENT",
    "BRACKET_ONLY_MATCH_LATER_CLI_REVISION",
    "MISMATCH_KALSHI_EQUALS_PRELIMINARY_CLI",
    "MISMATCH_UNEXPLAINED",
]
AUTO_PASS_STATUSES = frozenset({"MATCH_FIRST_FINAL_CLI", "BRACKET_ONLY_MATCH_FIRST_FINAL_CLI"})


class SettlementException(_Row):
    event_ticker: str
    series_ticker: str
    climate_date: dt.date
    oracle_status: OracleStatus
    kalshi_settled_high: int | None
    cli_first_final_high: int | None
    winning_bracket_lo: int | None
    winning_bracket_hi: int | None
    settlement_ts: UtcTs | None
    note: str = ""
    reviewed: bool = False

    @model_validator(mode="after")
    def _check(self) -> "SettlementException":
        if self.oracle_status in AUTO_PASS_STATUSES:
            raise ValueError("auto-pass statuses do not belong in the exceptions table")
        p = parse_kalshi_ticker(self.event_ticker)
        if p.climate_date != self.climate_date or p.series_ticker != self.series_ticker:
            raise ValueError("climate_date/series_ticker must match the event ticker")
        return self


class SettlementLabel(_Row):
    """Oracle result for every settled event-day (auto-pass rows included).

    ``label_f`` is the section 4.7 label: MAXIMUM of the first non-preliminary
    CLI with a numeric value. Not a point-in-time source: it is read only to
    score predictions, never as a feature.
    """

    event_ticker: str
    series_ticker: str
    station_id: StationId
    climate_date: dt.date
    oracle_status: OracleStatus
    n_markets: int = Field(ge=0)
    kalshi_settled_high: int | None
    winning_bracket_lo: int | None
    winning_bracket_hi: int | None
    winning_market: str | None
    cli_first_final_high: int | None
    cli_first_final_issued_ts: UtcTs | None
    label_f: int | None
    settlement_ts: UtcTs | None
    note: str = ""

    @model_validator(mode="after")
    def _check(self) -> "SettlementLabel":
        p = parse_kalshi_ticker(self.event_ticker)
        if p.climate_date != self.climate_date or p.series_ticker != self.series_ticker:
            raise ValueError("climate_date/series_ticker must match the event ticker")
        if self.label_f != self.cli_first_final_high:
            raise ValueError("label_f is the first non-preliminary CLI MAXIMUM")
        return self


# --------------------------------------------------------------------------
# Benchmark core (domain-agnostic)
# --------------------------------------------------------------------------
class DecisionSnapshot(_Row):
    snapshot_id: str = Field(min_length=1)
    market_ticker: str
    event_ticker: str
    station_id: StationId
    climate_date: dt.date
    as_of_ts: UtcTs
    yes_bid_close: Dollars | None
    yes_ask_close: Dollars | None
    market_mid: Dollars | None  # microprice proxy: candles carry no sizes
    running_max_tenth_c: int | None
    running_max_source: Literal["hf_asos", "dsm", "hourly_metar"] | None
    features_sha256: Sha256

    @model_validator(mode="after")
    def _check(self) -> "DecisionSnapshot":
        b, a = self.yes_bid_close, self.yes_ask_close
        two_sided = b is not None and a is not None and b > 0 and a < 1
        if two_sided and b > a:
            raise ValueError("crossed quote")
        want = (b + a) / 2 if two_sided else None
        if self.market_mid != want:
            raise ValueError("market_mid must be (bid+ask)/2 when both sides are quoted, else null")
        if (self.running_max_tenth_c is None) != (self.running_max_source is None):
            raise ValueError("running_max_tenth_c and running_max_source are null together")
        return self


class ModelPrediction(_Row):
    run_id: Sha256
    snapshot_id: str
    market_ticker: str
    model_name: str
    baseline_rung: Literal[1, 2, 3, 4, 5]  # 1 market, 2 EMOS, 3 GBDT, 4 MLX, 5 hybrid stack
    p_yes: Prob
    family: Literal["normal", "skewnormal"] | None = None
    loc_f: Finite | None = None
    scale_f: float | None = Field(default=None, gt=0.0)
    skew: float | None = Field(default=None, ge=-100.0, le=100.0)
    censor_mode: Literal["hard", "soft"] | None = None
    censor_delta_f: float | None = Field(default=None, ge=0.0)
    censor_gap: Literal["exponential", "uniform", "point"] | None = None
    p_already_set: Prob | None = None


class ScorecardRun(_Row):
    run_id: Sha256  # = provenance hash
    git_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    dataset_sha256: Sha256
    fold_spec_sha256: Sha256
    config_sha256: Sha256
    created_at: UtcTs
    model_name: str
    baseline_rung: Literal[1, 2, 3, 4, 5]
    n_events: int = Field(ge=0)
    n_markets: int = Field(ge=0)
    brier: Finite
    log_loss: Finite
    crps: Finite
    ece_debiased: Finite  # can be slightly negative (bias-corrected)
    market_brier: Finite
    market_log_loss: Finite
    market_crps: Finite
    market_ece_debiased: Finite
    n_trades: int = Field(ge=0)
    fees_dollars: Decimal = Field(ge=Decimal(0))
    net_pnl_dollars: Decimal
    fold_spec_json: str  # canonical JSON hashed into fold_spec_sha256
    config_json: str  # canonical JSON hashed into config_sha256
    details_json: str  # full scorecard (breakdowns, CIs, Bar 2 grid)

    @model_validator(mode="after")
    def _check(self) -> "ScorecardRun":
        if hashlib.sha256(self.fold_spec_json.encode()).hexdigest() != self.fold_spec_sha256:
            raise ValueError("fold_spec_sha256 must hash fold_spec_json")
        if hashlib.sha256(self.config_json.encode()).hexdigest() != self.config_sha256:
            raise ValueError("config_sha256 must hash config_json")
        return self


# --------------------------------------------------------------------------
# DuckDB DDL (column order == model field order; checked by tests)
# --------------------------------------------------------------------------
_PX = "DECIMAL(6,4)"
_QTY = "DECIMAL(18,4)"
_DDL: dict[str, str] = {
    "nwp_publish_lags": """
        source VARCHAR PRIMARY KEY,
        observed_p99_min DOUBLE NOT NULL,
        safety_min DOUBLE NOT NULL,
        publish_lag_s INTEGER NOT NULL,
        v1_input BOOLEAN NOT NULL""",
    "nwp_point_forecasts": """
        source VARCHAR NOT NULL,
        member VARCHAR NOT NULL,
        station_id VARCHAR NOT NULL,
        init_ts TIMESTAMP NOT NULL,
        fxx INTEGER NOT NULL CHECK (fxx >= 0),
        valid_ts TIMESTAMP NOT NULL,
        var VARCHAR NOT NULL,
        level VARCHAR NOT NULL,
        quantile DOUBLE CHECK (quantile > 0 AND quantile < 1),
        value DOUBLE NOT NULL,
        s3_key VARCHAR NOT NULL,
        s3_last_modified_ts TIMESTAMP,
        publish_lag_s INTEGER NOT NULL,
        available_at_ts TIMESTAMP NOT NULL,
        CHECK (valid_ts = init_ts + to_hours(fxx)),
        CHECK (available_at_ts = init_ts + to_seconds(publish_lag_s)),
        UNIQUE (source, member, station_id, init_ts, fxx, var, level, quantile)""",
    "asos_observations": """
        station_id VARCHAR NOT NULL,
        obs_ts TIMESTAMP NOT NULL,
        report_kind VARCHAR NOT NULL CHECK (report_kind IN ('METAR','SPECI','HFMETAR','ASOS1MIN','ASOS5MIN')),
        raw_text VARCHAR,
        tgroup_tenth_c INTEGER,
        body_whole_c INTEGER,
        six_hr_max_tenth_c INTEGER,
        iem_tmpf DOUBLE,
        whole_f INTEGER,
        precision VARCHAR NOT NULL CHECK (precision IN ('TENTH_C','WHOLE_C','WHOLE_F')),
        available_at_ts TIMESTAMP NOT NULL,
        CHECK (available_at_ts >= obs_ts),
        CHECK (report_kind <> 'HFMETAR' OR iem_tmpf IS NULL),
        CHECK (report_kind NOT IN ('ASOS1MIN','ASOS5MIN')
               OR available_at_ts >= CAST(CAST(obs_ts AS DATE) AS TIMESTAMP) + INTERVAL 6 DAY),
        PRIMARY KEY (station_id, obs_ts, report_kind)""",
    "cli_reports": """
        pil VARCHAR NOT NULL,
        station_id VARCHAR NOT NULL,
        summary_date DATE NOT NULL,
        lst_utc_offset_h INTEGER NOT NULL,
        issued_at_ts TIMESTAMP NOT NULL,
        wmo_header VARCHAR,
        is_preliminary BOOLEAN NOT NULL,
        is_corrected BOOLEAN NOT NULL,
        maximum_f INTEGER,
        version_rank INTEGER NOT NULL CHECK (version_rank >= 1),
        raw_text VARCHAR NOT NULL,
        raw_text_sha256 VARCHAR NOT NULL,
        available_at_ts TIMESTAMP NOT NULL,
        CHECK (available_at_ts = issued_at_ts),
        CHECK (is_preliminary = (issued_at_ts <
               CAST(summary_date AS TIMESTAMP) + INTERVAL 1 DAY - to_hours(lst_utc_offset_h))),
        PRIMARY KEY (pil, summary_date, issued_at_ts, raw_text_sha256)""",
    "kalshi_markets": f"""
        ticker VARCHAR PRIMARY KEY,
        event_ticker VARCHAR NOT NULL,
        series_ticker VARCHAR NOT NULL,
        climate_date DATE NOT NULL,
        strike_type VARCHAR CHECK (strike_type IN ('between','greater','less')),
        floor_strike DOUBLE,
        cap_strike DOUBLE,
        yes_sub_title VARCHAR,
        result VARCHAR CHECK (result IN ('yes','no','scalar')),
        settlement_value_dollars {_PX},
        expiration_value VARCHAR,
        settlement_ts TIMESTAMP,
        close_time TIMESTAMP NOT NULL,
        rules_primary VARCHAR NOT NULL,
        status VARCHAR NOT NULL,
        source_tier VARCHAR NOT NULL CHECK (source_tier IN ('live','historical'))""",
    "kalshi_candles": f"""
        market_ticker VARCHAR NOT NULL,
        period_interval_min INTEGER NOT NULL CHECK (period_interval_min IN (1, 60, 1440)),
        end_period_ts TIMESTAMP NOT NULL,
        source_tier VARCHAR NOT NULL CHECK (source_tier IN ('live','historical')),
        yes_bid_open {_PX}, yes_bid_high {_PX}, yes_bid_low {_PX}, yes_bid_close {_PX},
        yes_ask_open {_PX}, yes_ask_high {_PX}, yes_ask_low {_PX}, yes_ask_close {_PX},
        price_open {_PX}, price_high {_PX}, price_low {_PX}, price_close {_PX},
        price_mean {_PX}, price_previous {_PX},
        volume {_QTY},
        open_interest {_QTY},
        available_at_ts TIMESTAMP NOT NULL,
        CHECK (available_at_ts = end_period_ts),
        CHECK (yes_bid_close IS NULL OR yes_ask_close IS NULL OR yes_bid_close <= yes_ask_close),
        PRIMARY KEY (market_ticker, period_interval_min, end_period_ts)""",
    "dsm_reports": """
        pil VARCHAR NOT NULL,
        station_id VARCHAR NOT NULL,
        summary_date DATE NOT NULL,
        issued_at_ts TIMESTAMP NOT NULL,
        is_intermediate BOOLEAN NOT NULL,
        as_of_lst_hhmm VARCHAR,
        max_f INTEGER,
        max_time_lst_hhmm VARCHAR,
        raw_text VARCHAR NOT NULL,
        raw_text_sha256 VARCHAR NOT NULL,
        available_at_ts TIMESTAMP NOT NULL,
        CHECK (available_at_ts >= issued_at_ts),
        PRIMARY KEY (pil, summary_date, issued_at_ts, raw_text_sha256)""",
    "settlement_exceptions": """
        event_ticker VARCHAR PRIMARY KEY,
        series_ticker VARCHAR NOT NULL,
        climate_date DATE NOT NULL,
        oracle_status VARCHAR NOT NULL CHECK (oracle_status IN (
            'NO_CLI_FINAL_IN_IEM_ARCHIVE','SCALAR_SETTLEMENT',
            'MATCH_CLI_REVISION_ISSUED_BEFORE_SETTLEMENT','BRACKET_ONLY_MATCH_LATER_CLI_REVISION',
            'MISMATCH_KALSHI_EQUALS_PRELIMINARY_CLI','MISMATCH_UNEXPLAINED')),
        kalshi_settled_high INTEGER,
        cli_first_final_high INTEGER,
        winning_bracket_lo INTEGER,
        winning_bracket_hi INTEGER,
        settlement_ts TIMESTAMP,
        note VARCHAR NOT NULL,
        reviewed BOOLEAN NOT NULL""",
    "settlement_labels": """
        event_ticker VARCHAR PRIMARY KEY,
        series_ticker VARCHAR NOT NULL,
        station_id VARCHAR NOT NULL,
        climate_date DATE NOT NULL,
        oracle_status VARCHAR NOT NULL,
        n_markets INTEGER NOT NULL,
        kalshi_settled_high INTEGER,
        winning_bracket_lo INTEGER,
        winning_bracket_hi INTEGER,
        winning_market VARCHAR,
        cli_first_final_high INTEGER,
        cli_first_final_issued_ts TIMESTAMP,
        label_f INTEGER,
        settlement_ts TIMESTAMP,
        note VARCHAR NOT NULL""",
    "decision_snapshots": f"""
        snapshot_id VARCHAR PRIMARY KEY,
        market_ticker VARCHAR NOT NULL,
        event_ticker VARCHAR NOT NULL,
        station_id VARCHAR NOT NULL,
        climate_date DATE NOT NULL,
        as_of_ts TIMESTAMP NOT NULL,
        yes_bid_close {_PX},
        yes_ask_close {_PX},
        market_mid {_PX},
        running_max_tenth_c INTEGER,
        running_max_source VARCHAR CHECK (running_max_source IN ('hf_asos','dsm','hourly_metar')),
        features_sha256 VARCHAR NOT NULL""",
    "model_predictions": """
        run_id VARCHAR NOT NULL,
        snapshot_id VARCHAR NOT NULL,
        market_ticker VARCHAR NOT NULL,
        model_name VARCHAR NOT NULL,
        baseline_rung INTEGER NOT NULL CHECK (baseline_rung BETWEEN 1 AND 5),
        p_yes DOUBLE NOT NULL CHECK (p_yes >= 0 AND p_yes <= 1),
        family VARCHAR CHECK (family IN ('normal','skewnormal')),
        loc_f DOUBLE,
        scale_f DOUBLE CHECK (scale_f > 0),
        skew DOUBLE CHECK (skew BETWEEN -100 AND 100),
        censor_mode VARCHAR CHECK (censor_mode IN ('hard','soft')),
        censor_delta_f DOUBLE CHECK (censor_delta_f >= 0),
        censor_gap VARCHAR CHECK (censor_gap IN ('exponential','uniform','point')),
        p_already_set DOUBLE CHECK (p_already_set >= 0 AND p_already_set <= 1),
        PRIMARY KEY (run_id, snapshot_id, market_ticker)""",
    "scorecard_runs": """
        run_id VARCHAR PRIMARY KEY,
        git_sha VARCHAR NOT NULL,
        dataset_sha256 VARCHAR NOT NULL,
        fold_spec_sha256 VARCHAR NOT NULL,
        config_sha256 VARCHAR NOT NULL,
        created_at TIMESTAMP NOT NULL,
        model_name VARCHAR NOT NULL,
        baseline_rung INTEGER NOT NULL,
        n_events INTEGER NOT NULL,
        n_markets INTEGER NOT NULL,
        brier DOUBLE NOT NULL,
        log_loss DOUBLE NOT NULL,
        crps DOUBLE NOT NULL,
        ece_debiased DOUBLE NOT NULL,
        market_brier DOUBLE NOT NULL,
        market_log_loss DOUBLE NOT NULL,
        market_crps DOUBLE NOT NULL,
        market_ece_debiased DOUBLE NOT NULL,
        n_trades INTEGER NOT NULL,
        fees_dollars DECIMAL(18,4) NOT NULL,
        net_pnl_dollars DECIMAL(18,4) NOT NULL,
        fold_spec_json VARCHAR NOT NULL,
        config_json VARCHAR NOT NULL,
        details_json VARCHAR NOT NULL""",
    "ingest_meta": """
        key VARCHAR PRIMARY KEY,
        value VARCHAR NOT NULL""",
}

TABLES: dict[str, type[_Row] | None] = {
    "nwp_publish_lags": None,
    "nwp_point_forecasts": NwpPointForecast,
    "asos_observations": AsosObservation,
    "cli_reports": CliReport,
    "kalshi_markets": KalshiMarket,
    "kalshi_candles": KalshiCandle,
    "dsm_reports": DsmReport,
    "settlement_exceptions": SettlementException,
    "settlement_labels": SettlementLabel,
    "decision_snapshots": DecisionSnapshot,
    "model_predictions": ModelPrediction,
    "scorecard_runs": ScorecardRun,
    "ingest_meta": None,
}
POINT_IN_TIME_TABLES = ("nwp_point_forecasts", "asos_observations", "cli_reports", "dsm_reports", "kalshi_candles")


def create_tables(con) -> None:
    """Create every v1 table (idempotent) and load the publish-lag constants."""
    for name, cols in _DDL.items():
        con.execute(f"CREATE TABLE IF NOT EXISTS {name} ({cols})")
    con.execute("DELETE FROM nwp_publish_lags")
    con.executemany(
        "INSERT INTO nwp_publish_lags VALUES (?, ?, ?, ?, ?)",
        [
            (s, PUBLISH_LAG_OBSERVED_P99_MIN[s], PUBLISH_LAG_SAFETY_MIN, PUBLISH_LAG_SECONDS[s], s in V1_NWP_SOURCES)
            for s in PUBLISH_LAG_SECONDS
        ],
    )


def insert_rows(con, table: str, rows: list[_Row]) -> int:
    """Insert validated models; every row must be an instance of the table's model."""
    model = TABLES[table]
    if model is None:
        raise ValueError(f"{table} is not a model-backed table")
    if not all(type(r) is model for r in rows):
        raise TypeError(f"{table} takes {model.__name__} rows only")
    if not rows:
        return 0
    marks = ", ".join("?" * len(model.model_fields))
    con.executemany(f"INSERT INTO {table} VALUES ({marks})", [r.to_row() for r in rows])
    return len(rows)
