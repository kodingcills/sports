"""Spatial out-of-sample isolation: the PHL / LAX run trains, calibrates and stacks on development stations only.

Synthetic data and recording stub models (the real models are exercised by the run itself, which must reproduce
the stored development predictions bit for bit). Checked here:

* every base-model fit, the EMOS+ fit, the ACI updates and every stack fit see development rows only;
* a label table holding an out-of-sample station is refused before any fit;
* development predictions do not depend on the out-of-sample frame (perturbed, or absent);
* out-of-sample predictions do not depend on any out-of-sample label (they cannot reach a fit) but do depend on
  development labels (the models are really fitted);
* the frozen ``apply_aci`` on development + out-of-sample rows with development labels equals the split ACI;
* the ledger refuses a second scoring; the frozen feature sets never use the AFD / NBM-qmd columns that the
  out-of-sample ingest does not fetch.
"""

from __future__ import annotations

import datetime as dt
import json

import duckdb
import numpy as np
import pandas as pd
import pytest

from sports.backtest.arena import ArenaFolds
from sports.backtest.arena3 import Arena3Config
from sports.features.store import FEATURE_SETS
from sports.features.v11_names import AFD_EVENT, ENS_BRACKET, ENS_EVENT
from sports.spatial import config as C
from sports.spatial import run as R
from sports.spatial import walk as Wk

DEV = ("KNYC", "KMDW", "KMIA")
OOS = ("KPHL", "KLAX")
D0 = dt.date(2025, 1, 1)
NDAYS = 63
LO = [np.nan, 70.0, 72.0, 74.0, 76.0, 78.0]
HI = [69.0, 71.0, 73.0, 75.0, 77.0, np.nan]
FIT_LOG: list[tuple[str, frozenset]] = []


def _frame(stations, seed: int, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for s in stations:
        for k in range(NDAYS):
            d = D0 + dt.timedelta(days=k)
            for h in (6, 10, 14, 17):
                ts = pd.Timestamp(dt.datetime.combine(d, dt.time(h + 5)))
                ev = f"KXHIGH{s}-{d:%y%b%d}".upper()
                p = rng.dirichlet(np.ones(6) * 2.0)
                xs = rng.normal(size=6) + shift
                for j in range(6):
                    rows.append({"snapshot_id": f"{ev}@{ts:%Y%m%dT%H%MZ}/{j}", "market_ticker": f"{ev}-B{j}",
                                 "climate_date": d, "station_id": s, "event_ticker": ev, "as_of_ts": ts,
                                 "local_hour": h, "bracket_lo": LO[j], "bracket_hi": HI[j], "p_market": p[j],
                                 "x": xs[j]})
    return pd.DataFrame(rows)


def _labels(stations, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    out = []
    for s in stations:
        for k in range(NDAYS):
            d = D0 + dt.timedelta(days=k)
            out.append({"station_id": s, "summary_date": d, "maximum_f": float(68 + rng.integers(0, 12)),
                        "available_at_ts": dt.datetime.combine(d + dt.timedelta(days=1), dt.time(6)),
                        "issued_at_ts": dt.datetime.combine(d + dt.timedelta(days=1), dt.time(6)),
                        "is_preliminary": False, "raw_text_sha256": f"{s}{k}"})
    return pd.DataFrame(out)


def _con(lab: pd.DataFrame) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    con.register("_l", lab)
    con.execute("CREATE TABLE cli_reports AS SELECT * FROM _l")
    con.unregister("_l")
    return con


class _Stub:
    name = "stub"

    def __init__(self, cfg=None):
        self.k = 0.0

    def fit(self, trm: pd.DataFrame):
        FIT_LOG.append((type(self).__name__, frozenset(trm["station_id"])))
        # depends on development labels and features: mean outcome of high-x rows
        hi = trm[trm["x"] > 0]
        self.k = float(hi["y"].mean() - trm["y"].mean()) if len(hi) else 0.0
        return self

    def predict(self, te: pd.DataFrame) -> np.ndarray:
        p = te["p_market"].to_numpy(dtype="float64") * np.exp(self.k * np.tanh(te["x"].to_numpy(dtype="float64")))
        s = pd.Series(p).groupby(te["event_ticker"].astype(str).to_numpy() + te["as_of_ts"].astype(str).to_numpy()
                                 ).transform("sum").to_numpy()
        return p / s


class _Lgbm(_Stub):
    pass


class _Cat(_Stub):
    pass


class _Mlx(_Stub):
    pass


class _Hurdle(_Stub):
    pass


class _Emos:
    converged, message, nit = True, "stub", 0

    def __init__(self, a):
        self.a = a


def _fit_emos(ev, y, cfg):
    FIT_LOG.append(("emos", frozenset(ev["station_id"])))
    return _Emos(float(np.mean(y)))


def _predict_emos(m, ev, test):
    return test["p_market"] * 0 + 1.0 / 6.0


@pytest.fixture
def stubs(monkeypatch):
    FIT_LOG.clear()
    monkeypatch.setattr(Wk, "LgbmResidual", _Lgbm)
    monkeypatch.setattr(Wk, "CatBoostResidual", _Cat)
    monkeypatch.setattr(Wk, "MlxDistNet", _Mlx)
    monkeypatch.setattr(Wk, "HurdleBqn", _Hurdle)
    monkeypatch.setattr(Wk, "fit_emos_plus", _fit_emos)
    monkeypatch.setattr(Wk, "predict_markets", _predict_emos)
    yield


def _cfg() -> Arena3Config:
    folds = ArenaFolds(D0, D0 + dt.timedelta(days=NDAYS - 1), warmup_days=21, meta_warmup_days=14)
    return Arena3Config(folds=folds, workers=1)


def _run(fd, fo, lab):
    return Wk.walk_forward3_spatial(_con(lab), fd, fo, _cfg(), train_stations=C.DEV_STATIONS, log=lambda *_: None)


def test_fits_see_development_stations_only(stubs):
    fd, fo = _frame(DEV, 1), _frame(OOS, 2)
    pdv, po, diag = _run(fd, fo, _labels(DEV, 3))
    assert FIT_LOG and all(st and st <= set(DEV) for _, st in FIT_LOG)
    assert {n for n, _ in FIT_LOG} == {"emos", "_Lgbm", "_Cat", "_Mlx", "_Hurdle"}
    assert all(set(d["train_stations"]) <= set(DEV) for d in diag["blocks"])
    assert diag["stack"] and all(set(d["train_stations"]) <= set(DEV) for d in diag["stack"])
    assert diag["aci_cross_check"]["identical"]
    assert set(po["snapshot_id"]) <= set(fo["snapshot_id"]) and po["p_hybrid_stack"].notna().any()
    assert set(pdv["snapshot_id"]) <= set(fd["snapshot_id"])


def test_out_of_sample_labels_are_refused(stubs):
    lab = pd.concat([_labels(DEV, 3), _labels(("KPHL",), 4)], ignore_index=True)
    with pytest.raises(Wk.SpatialLeak):
        _run(_frame(DEV, 1), _frame(OOS, 2), lab)


def test_out_of_sample_rows_in_the_training_frame_are_refused(stubs):
    with pytest.raises(Wk.SpatialLeak):
        _run(pd.concat([_frame(DEV, 1), _frame(("KPHL",), 2)], ignore_index=True), _frame(("KLAX",), 5),
             _labels(DEV, 3))


def test_development_predictions_ignore_the_out_of_sample_frame(stubs):
    fd, lab = _frame(DEV, 1), _labels(DEV, 3)
    a, _, _ = _run(fd, _frame(OOS, 2), lab)
    b, _, _ = _run(fd, _frame(OOS, 7, shift=3.0), lab)
    c, empty, _ = _run(fd, _frame(OOS, 2).iloc[:0], lab)
    assert empty.empty
    for x in (b, c):
        pd.testing.assert_frame_equal(a, x)


def test_out_of_sample_predictions_depend_on_dev_labels_only(stubs):
    fd, fo = _frame(DEV, 1), _frame(OOS, 2)
    _, a, _ = _run(fd, fo, _labels(DEV, 3))
    _, b, _ = _run(fd, fo, _labels(DEV, 3))
    pd.testing.assert_frame_equal(a, b)
    _, c, _ = _run(fd, fo, _labels(DEV, 99))  # different development labels -> different fitted models
    assert not np.allclose(a["p_lgbm_residual"].to_numpy(), c["p_lgbm_residual"].to_numpy(), equal_nan=True)


def test_ledger_refuses_a_second_scoring(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "LEDGER", tmp_path / "a.json")
    monkeypatch.setattr(C, "ROOT_LEDGER", tmp_path / "b.json")
    R.assert_unscored()
    R.ledger_record({"test": "spatial_oos_phl_lax", "status": "scored", "scored_at": "x"})
    assert json.loads((tmp_path / "b.json").read_text())["entries"][0]["status"] == "scored"
    with pytest.raises(R.LedgerRefused):
        R.assert_unscored()
    (tmp_path / "a.json").unlink()  # deleting one copy does not re-arm the run
    with pytest.raises(R.LedgerRefused):
        R.assert_unscored()


@pytest.mark.parametrize("fs", ["m3+lamp+ifs+agn", "m3+lamp+agn", "m3+agn"])
def test_frozen_feature_sets_never_read_afd_or_qmd(fs):
    spec = FEATURE_SETS[fs]
    cols = set(spec["event"]) | set(spec["bracket"]) | set(spec.get("bracket_extra", []))
    assert not cols & (set(AFD_EVENT) | set(ENS_EVENT) | set(ENS_BRACKET))
    assert spec["agnostic"] and "city_code" not in cols


def test_spatial_descriptors_only_inside_the_scope():
    from sports.spatial import unlock
    from sports.v11 import guard as g11
    from sports.v11.stations import descriptors

    s = pd.Series(["KPHL", "KLAX"])
    with pytest.raises(g11.DevGuardViolation):
        descriptors(s)
    with unlock.scope():
        d = descriptors(s)
    assert d["stn_elev_m"].tolist() == [2.0, 32.0]
    dev = descriptors(pd.Series(["KNYC", "KDEN"]))
    assert dev["stn_elev_m"].tolist() == [27.0, 1656.0]


def test_lamp_parser_reads_spatial_stations_only_inside_the_scope():
    from sports.spatial import unlock
    from sports.v11 import guard as g11
    from sports.v12 import ingest as I

    hdr = " KPHL   GFS LAMP GUIDANCE   7/01/2025  1230 UTC\n"
    utc = " UTC" + "".join(f"{(13 + i) % 24:3d}" for i in range(25)) + "\n"
    tmp = " TMP" + "".join(f"{80:3d}" for _ in range(25)) + "\n"
    text = (hdr + utc + tmp).encode()
    assert I.parse_lamp(text) == []  # default: the five development stations only, KPHL never parsed
    with pytest.raises(g11.DevGuardViolation):
        I.parse_lamp(text, ("KLAX", "KPHL"))
    with unlock.scope():
        rows = I.parse_lamp(text, ("KLAX", "KPHL"))
    assert rows and {r["station_id"] for r in rows} == {"KPHL"} and rows[0]["tmp_f"] == 80.0


def test_crossed_archived_candles_are_dropped_and_counted_not_fatal():
    from sports.contracts import fees
    from sports.ingest.kalshi import normalize_or_drop

    ok = {"end_period_ts": 1778677200, "open_interest": "1", "volume": "1",
          "price": {"close": "0.10", "high": "0.10", "low": "0.10", "mean": "0.10", "open": "0.10", "previous": None},
          "yes_bid": {"close": "0.09", "high": "0.09", "low": "0.09", "open": "0.09"},
          "yes_ask": {"close": "0.10", "high": "0.10", "low": "0.10", "open": "0.10"}}
    crossed = {**ok, "yes_bid": {"close": "0.11", "high": "0.11", "low": "0.11", "open": "0.11"}}
    dropped: dict = {}
    assert normalize_or_drop(ok, "KXHIGHNY-26MAY13-B78.5", 60, dropped) is not None and dropped == {}
    assert normalize_or_drop(crossed, "KXHIGHNY-26MAY13-B78.5", 60, dropped) is None
    assert dropped == {"KXHIGHNY-26MAY13-B78.5": 1}
    with pytest.raises(ValueError):  # the contract check itself is unchanged
        fees.normalize_candle(crossed, "KXHIGHNY-26MAY13-B78.5", 60)
    with pytest.raises(ValueError):  # any other defect still aborts
        normalize_or_drop({**ok, "volume_fp": "1"}, "KXHIGHNY-26MAY13-B78.5", 60, dropped)


def test_g1_drop_mode_removes_out_of_sample_labels_before_any_fit(stubs):
    fd, fo = _frame(DEV, 1), _frame(OOS, 2)
    a, ao, _ = _run(fd, fo, _labels(DEV, 3))
    lab = pd.concat([_labels(DEV, 3), _labels(OOS, 4)], ignore_index=True)
    FIT_LOG.clear()
    b, bo, _ = Wk.walk_forward3_spatial(_con(lab), fd, fo, _cfg(), log=lambda *_: None, oos_labels="drop")
    assert FIT_LOG and all(st and st <= set(DEV) for _, st in FIT_LOG)
    pd.testing.assert_frame_equal(a, b)
    pd.testing.assert_frame_equal(ao, bo)
    with pytest.raises(Wk.SpatialLeak):  # a station that is neither development nor spatial OOS is still refused
        Wk.walk_forward3_spatial(_con(pd.concat([lab, _labels(("KSFO",), 5)])), fd, fo, _cfg(), log=lambda *_: None,
                                 oos_labels="drop")
