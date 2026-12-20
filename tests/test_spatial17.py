"""The 17-city spatial OOS machinery: frozen spec, unlock scope, registry, descriptors, isolation, ledger, dummy."""

from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
import shutil

import duckdb
import numpy as np
import pandas as pd
import pytest

from sports.spatial import unlock
from sports.spatial17 import config as C
from sports.spatial17 import run as R
from sports.spatial17 import score as SC
from sports.v2 import backtest as bt
from sports.v2 import config as v2c
from sports.v2 import guard as g2
from sports.v2.config import V2Config
from sports.v11 import guard as g11
from sports.v11 import stations
from sports.v12 import guard as g12

SPEC = json.loads(C.CONFIG_PATH.read_text())


def _frame(station: str, series: str, day: str = "2025-07-01") -> pd.DataFrame:
    d = pd.Timestamp(day)
    return pd.DataFrame({"station_id": [station], "climate_date": [d.date()],
                         "market_ticker": [f"{series}-{d:%y%b%d}-B80.5".upper()],
                         "event_ticker": [f"{series}-{d:%y%b%d}".upper()]})


# ---------------------------------------------------------------- frozen spec
def test_frozen_files_match_the_unlocked_hashes():
    assert unlock.config_sha256(C.CONFIG_PATH) == unlock.CONFIG17_SHA256
    assert unlock.config_sha256(C.SPEC_PATH) == unlock.SPEC17_SHA256
    C.frozen()


def test_spec_universe_is_the_unlocked_one():
    assert SPEC["targets"]["series_station"] == unlock.SERIES_STATION17
    assert len(unlock.SERIES17) == 17 and len(set(unlock.STATIONS17)) == 17
    excluded = set(SPEC["targets"]["excluded_series"]["development"]) | set(
        SPEC["targets"]["excluded_series"]["consumed_spatial_oos"])
    assert not excluded & set(unlock.SERIES17)
    assert not set(C.DEV_STATIONS) & set(unlock.STATIONS17)
    assert not {"KPHL", "KLAX"} & set(unlock.STATIONS17)


def test_descriptors_are_the_frozen_ones():
    want = SPEC["station_descriptors"]["stations"]
    got = stations.STATION_DESCRIPTORS_SPATIAL_OOS17
    assert set(got) == set(want) == set(unlock.STATIONS17)
    for s, w in want.items():
        for k in ("lat", "lon", "elev_m", "water_dist_km"):
            assert got[s][k] == float(w[k])
        b = got[s]["water_bearing_deg"]
        assert (math.isnan(b) and w["water_bearing_deg"] is None) or b == float(w["water_bearing_deg"])
        # NaN bearing exactly beyond 250 km (the frozen rule)
        assert math.isnan(b) == (w["water_dist_km"] > 250)


def _gc(a, b):
    R_ = 6371.0
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    d = 2 * R_ * math.asin(math.sqrt(math.sin((la2 - la1) / 2) ** 2
                                     + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2))
    y = math.sin(lo2 - lo1) * math.cos(la2)
    x = math.cos(la1) * math.sin(la2) - math.sin(la1) * math.cos(la2) * math.cos(lo2 - lo1)
    return d, (math.degrees(math.atan2(y, x)) + 360) % 360


# Known deviation, kept as frozen: KHOU's shore point gives 26.45 km, i.e. 26 km under the rounding rule; the frozen
# value is 27 km (read off a one-decimal printout, 26.5, at freeze time). log10 distance 1.431 vs 1.415.
FROZEN_ROUNDING_SLIPS = {"KHOU": (27.0, 26.0)}


def test_descriptor_rule_reproduces_the_named_shore_points():
    import re

    mismatches = {}
    for s, w in SPEC["station_descriptors"]["stations"].items():
        lat, lon = map(float, re.search(r"\((-?[\d.]+), (-?[\d.]+)\)", w["water"]).groups())
        d, b = _gc((w["lat"], w["lon"]), (lat, lon))
        step = 1.0 if d < 100 else 10.0
        if w["water_dist_km"] != round(d / step) * step:
            mismatches[s] = (w["water_dist_km"], round(d / step) * step)
        if w["water_bearing_deg"] is not None:
            assert w["water_bearing_deg"] == (round(b / 5) * 5) % 360, s
    assert mismatches == FROZEN_ROUNDING_SLIPS
    # the same rule gives the stored development / PHL values
    assert round(_gc((40.7789, -73.9692), (40.617, -73.969))[0]) == 18
    assert round(_gc((39.8683, -75.2311), (39.45, -75.48))[0]) == 51


def test_regimes_partition_the_17_by_the_frozen_rule():
    r = SPEC["regimes"]
    allr = r["Coastal"] + r["Mountain"] + r["Inland"]
    assert sorted(allr) == sorted(unlock.STATIONS17) and len(allr) == 17
    for s, w in SPEC["station_descriptors"]["stations"].items():
        coastal = w["water_dist_km"] <= 30
        want = "Coastal" if coastal else ("Mountain" if w["lon"] < -105 else "Inland")
        assert C.regime_of(s, SPEC) == want, s
    assert set(r["Pacific_coastal_subgroup"]) | set(r["Atlantic_Gulf_coastal_subgroup"]) == set(r["Coastal"])


def test_component_A_is_the_frozen_configuration():
    a = dataclasses.asdict(bt.amm_config(frozenset("A"), V2Config().amm, {}))
    for k, v in SPEC["candidate"]["execution"]["amm"].items():
        if k == "portfolio_cap_cents":
            assert a["max_event_loss_cents"] * 4 == v
        else:
            assert a[k] == v, k
    live = json.loads((C.REPO / "configs" / "m3_agn_compA_shadow.json").read_text())["strategy"]["amm"]
    assert live == SPEC["candidate"]["execution"]["amm"]


# ---------------------------------------------------------------- unlock scope
@pytest.mark.parametrize("ser", sorted(unlock.SERIES17))
def test_17_refused_outside_and_admitted_inside_scope17(ser):
    st = unlock.SERIES_STATION17[ser]
    assert not unlock.active()
    for fn in (g11.assert_station, g12.assert_station):
        with pytest.raises(g11.DevGuardViolation):
            fn(st)
    with pytest.raises(g2.DevGuardViolation):
        g2.assert_frame_cities(_frame(st, ser))
    with unlock.scope17():
        assert g11.assert_station(st) == st and g12.assert_station(st) == st
        assert g11.assert_series(ser) == ser
        g2.assert_frame_cities(_frame(st, ser))
        assert v2c.SERIES_STATION[ser] == st
        assert not g12.station_allowed(st) and not g2.station_allowed(st)  # pure predicates unchanged
    assert ser not in v2c.SERIES_STATION and not unlock.active()


@pytest.mark.parametrize("name", ["KPHL", "KLAX", "KNYC_X", "KMCO", "KMEM", "LAS", "SFO"])
def test_other_names_stay_refused_inside_scope17(name):
    with unlock.scope17():
        for fn in (g11.assert_station, g12.assert_station):
            with pytest.raises(g11.DevGuardViolation):
                fn(name)


def test_scope17_does_not_admit_phl_lax_and_vice_versa():
    with unlock.scope17():
        with pytest.raises(g11.DevGuardViolation):
            g11.assert_series("KXHIGHPHIL")
        with pytest.raises(g11.DevGuardViolation):
            g11.assert_series("KXHIGHTORL")
    with unlock.scope():
        with pytest.raises(g11.DevGuardViolation):
            g11.assert_station("KSFO")


def test_scope17_never_unlocks_dates():
    with unlock.scope17():
        with pytest.raises(g11.DevGuardViolation):
            g11.assert_dev_date(dt.date(2026, 9, 1))
        with pytest.raises(g11.DevGuardViolation):
            g12.assert_frame(_frame("KSFO", "KXHIGHTSFO", "2026-09-01"))


def test_a_changed_spec_keeps_the_17_refused(tmp_path):
    for which in ("config", "spec"):
        p = tmp_path / f"{which}.bin"
        src = C.CONFIG_PATH if which == "config" else C.SPEC_PATH
        p.write_bytes(src.read_bytes() + b"\n")
        kw = {which: p}
        with pytest.raises(unlock.UnlockRefused):
            with unlock.scope17(**kw):
                pass
        assert not unlock.active()
        with pytest.raises(g11.DevGuardViolation):
            g12.assert_station("KSFO")


def test_paper_gateway_still_refuses_the_17():
    with unlock.scope17():
        gw = g2.PaperGateway()
        with pytest.raises(g2.DevGuardViolation):
            gw.submit(g2.OrderIntent("x1", "KXHIGHTSFO-26SEP01-B70.5", 1, 40, 1))


def test_17_cities_resolve_only_inside_scope17():
    from sports.ingest.cities import resolve_cities

    with pytest.raises(ValueError):
        resolve_cities(["KXHIGHTSFO"])
    with unlock.scope():
        with pytest.raises(ValueError):
            resolve_cities(["KXHIGHTSFO"])
    with unlock.scope17():
        got = resolve_cities(list(unlock.SERIES17))
        with pytest.raises(ValueError):
            resolve_cities(["KXHIGHPHIL"])
    assert {c.series_ticker: c.station_id for c in got} == unlock.SERIES_STATION17
    for c in got:  # registry point = frozen descriptor point
        d = SPEC["station_descriptors"]["stations"][c.station_id]
        assert (c.lat, c.lon) == (d["lat"], d["lon"])
        assert c.cli_pil == "CLI" + c.station_id[1:]


# ---------------------------------------------------------------- isolation
def _store(stations_=("KSFO",), series=("KXHIGHTSFO",), dates=(dt.date(2026, 9, 1),)) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(":memory:")
    for t in ("asos_observations", "nwp_point_forecasts", "cli_reports", "dsm_reports", "decision_snapshots"):
        con.execute(f"CREATE TABLE {t} (station_id VARCHAR)")
        con.executemany(f"INSERT INTO {t} VALUES (?)", [[s] for s in stations_])
    con.execute("CREATE TABLE kalshi_markets (series_ticker VARCHAR, climate_date DATE)")
    con.executemany("INSERT INTO kalshi_markets VALUES (?, ?)", [[s, d] for s in series for d in dates])
    con.execute("CREATE TABLE kalshi_candles (market_ticker VARCHAR)")
    con.executemany("INSERT INTO kalshi_candles VALUES (?)", [[f"{s}-26SEP01-B70.5"] for s in series])
    return con


def test_oos_store_check_accepts_only_the_17_in_the_window():
    R.assert_oos_store(_store())
    with pytest.raises(R.Spatial17Leak):
        R.assert_oos_store(_store(stations_=("KSFO", "KNYC")))
    with pytest.raises(R.Spatial17Leak):
        R.assert_oos_store(_store(series=("KXHIGHTSFO", "KXHIGHNY")))
    with pytest.raises(R.Spatial17Leak):
        R.assert_oos_store(_store(dates=(dt.date(2026, 8, 20),)))
    with pytest.raises(R.Spatial17Leak):
        R.assert_oos_store(_store(dates=(dt.date(2026, 12, 19),)))


@pytest.mark.skipif(not (C.ARTIFACT_DIR / "train.parquet").exists(), reason="artifact not copied in this checkout")
def test_artifact_is_verified_and_a_tampered_copy_is_refused(tmp_path):
    out = R.verify_artifact(log=lambda *a: None)
    assert out["train_stations"] == sorted(C.DEV_STATIONS) and out["train_max_climate_date"] <= "2026-08-19"
    d = tmp_path / "shadow_l2_m3_compA" / "model"
    shutil.copytree(C.ARTIFACT_DIR, d)
    (d / "stack.pkl").write_bytes((d / "stack.pkl").read_bytes() + b"\0")
    with pytest.raises(R.Spatial17Leak):
        R.verify_artifact(d, log=lambda *a: None)


def test_ledger_refuses_a_second_scoring_and_survives_one_deleted_copy(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "LEDGER", tmp_path / "a.json")
    monkeypatch.setattr(C, "ROOT_LEDGER", tmp_path / "b.json")
    R.assert_unscored()
    R.ledger_record({"test": C.TEST_NAME, "status": "scored", "scored_at": "now"})
    with pytest.raises(R.LedgerRefused):
        R.assert_unscored()
    (tmp_path / "a.json").unlink()
    with pytest.raises(R.LedgerRefused):
        R.assert_unscored()


def test_phl_lax_ledger_entry_does_not_block_the_17_city_test(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "LEDGER", tmp_path / "a.json")
    monkeypatch.setattr(C, "ROOT_LEDGER", tmp_path / "b.json")
    R.ledger_record({"test": "spatial_oos_phl_lax", "status": "scored", "scored_at": "then"})
    R.assert_unscored()


# ---------------------------------------------------------------- dummy, statistics
def test_dummy_is_the_mid_where_quotable_else_the_microprice():
    f = pd.DataFrame({"yes_bid": [0.40, 0.10, 0.20], "yes_ask": [0.44, 0.30, np.nan],
                      "two_sided": [True, True, False], "quote_fresh": [True, False, True],
                      "p_market": [0.41, 0.22, 0.25], "p_hybrid_stack": [0.9, 0.05, 0.05]})
    g = SC.dummy_frame(f)
    assert np.allclose(g["p_hybrid_stack"], [0.42, 0.22, 0.25])
    assert np.allclose(f["p_hybrid_stack"], [0.9, 0.05, 0.05])  # the model frame is untouched


def test_ll_diff_sign_and_bootstrap_on_synthetic_data():
    dates = [dt.date(2026, 9, 1) + dt.timedelta(days=i) for i in range(60)]
    bb = bt.BlockBoot(dates, B=300, block=7, seed=1)
    rng = np.random.default_rng(0)
    d = np.concatenate([rng.normal(0.05, 0.01, 60), rng.normal(-0.05, 0.01, 60)])
    dts = np.array(dates + dates)
    a = np.r_[np.ones(60, bool), np.zeros(60, bool)]
    r = SC.ll_diff_ci(d, dts, a, ~a, bb)
    assert r["lo"] > 0.08 and r["hi"] < 0.12
    one = SC.ll_ci(d[~a], dts[~a], bb)
    assert one["hi"] < 0 and one["n"] == 60


def test_maker_roi_is_pnl_over_stake():
    dates = [dt.date(2026, 9, 1), dt.date(2026, 9, 2)]
    bb = bt.BlockBoot(dates, B=50, block=1, seed=1)
    o = pd.DataFrame({"climate_date": dates, "event_ticker": ["KXHIGHTSFO-26SEP01", "KXHIGHTSFO-26SEP02"],
                      "bracket": [0, 0], "side": [1, -1], "price_cents": [40, 70], "cost": [0.40, 0.30],
                      "payoff": [1.0, 0.0], "filled": [True, True], "gated": [False, False], "contracts": [1, 1],
                      "net1": [0.60, -0.30]})
    m = SC.maker_metrics(SC.maker_arrays(o, bb), bb)
    assert m["stake"] == pytest.approx(0.70) and m["roi"]["est"] == pytest.approx(0.30 / 0.70)
    assert m["pnl"]["est"] == pytest.approx(0.30) and m["peak_stake_per_date"] == pytest.approx(0.40)


# ---------------------------------------------------------------- end-to-end smoke test of score + report (synthetic)
def _synthetic_tape(n_dates: int = 14, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A synthetic evaluation frame / 1-minute tape over the 17 tickers (structure only; no real data)."""
    from zoneinfo import ZoneInfo

    from sports.contracts.schemas import STATIONS as REG

    rng = np.random.default_rng(seed)
    rows, candles = [], []
    for ser, stn in sorted(unlock.SERIES_STATION17.items()):
        tz = ZoneInfo(REG[ser].iana_tz)
        for k in range(n_dates):
            day = dt.date(2026, 9, 1) + dt.timedelta(days=k)
            ev = f"{ser}-{day:%y%b%d}".upper()
            centre = 70 + rng.normal(0, 3)
            truth = centre + rng.normal(0, 2)
            edges = [-np.inf, 66.5, 68.5, 70.5, 72.5, 74.5, np.inf]
            win = int(np.searchsorted(edges, truth) - 1)
            for h in (6, 10, 14, 17):
                a = dt.datetime.combine(day, dt.time(h), tzinfo=tz).astimezone(dt.timezone.utc).replace(tzinfo=None)
                pm = np.diff([0, *[float(1 / (1 + np.exp(-(e - centre) / 1.5))) for e in edges[1:-1]], 1])
                pm = np.clip(pm, 0.02, None)
                pm = pm / pm.sum()
                pmod = np.clip(pm + rng.normal(0, 0.02, 6), 0.01, None)
                pmod = pmod / pmod.sum()
                for j in range(6):
                    mt = f"{ev}-B{65.5 + 2 * j}"
                    bid = max(0.01, round(pm[j] - 0.02, 2))
                    ask = min(0.99, round(pm[j] + 0.02, 2))
                    sid = f"{mt}@{a:%Y%m%dT%H%M}"
                    rows.append({"snapshot_id": sid, "market_ticker": mt, "event_ticker": ev, "station_id": stn,
                                 "climate_date": day, "as_of_ts": a, "local_hour": h, "bracket_lo": edges[j],
                                 "bracket_hi": edges[j + 1], "bracket_rank": j, "bracket_order": j, "n_brackets": 6,
                                 "yes_bid": bid, "yes_ask": ask, "yes_bid_str": f"{bid:.2f}", "yes_ask_str": f"{ask:.2f}",
                                 "raw_mid": (bid + ask) / 2, "p_market": pm[j], "two_sided": True, "quote_fresh": True,
                                 "quote_age_min": 1.0, "spread": ask - bid, "label_f": truth, "y": int(j == win),
                                 "result": "yes" if j == win else "no", "volume": 100.0, "open_interest": 50.0,
                                 "p_hybrid_stack": pmod[j], "p_emos_plus": pmod[j], "p_lgbm_residual": pmod[j],
                                 "p_catboost_residual": pmod[j], "p_mlx_dist_net": pmod[j], "p_hurdle_bqn": pmod[j]})
                    for m_ in range(1, 61):
                        px = float(np.clip(pm[j] + rng.normal(0, 0.03), 0.01, 0.99))
                        candles.append({"market_ticker": mt, "end_period_ts": a + dt.timedelta(minutes=m_),
                                        "bid_close": bid, "ask_close": ask, "price_low": px - 0.01,
                                        "price_high": px + 0.01, "volume": 1.0, "available_at_ts": a})
    return pd.DataFrame(rows), pd.DataFrame(candles)


def test_score_and_report_run_end_to_end_on_a_synthetic_tape(tmp_path, monkeypatch):
    from sports.candidate.frames import sha256
    from sports.spatial17 import report as RP

    f, c1 = _synthetic_tape()
    logs = tmp_path / "logs"
    logs.mkdir()
    monkeypatch.setattr(C, "OOS_EVAL", tmp_path / "eval.parquet")
    monkeypatch.setattr(C, "OOS_CANDLES", tmp_path / "c1.parquet")
    monkeypatch.setattr(C, "OOS_LOGS", logs)
    monkeypatch.setattr(C, "LEDGER", tmp_path / "ledger_a.json")
    monkeypatch.setattr(C, "ROOT_LEDGER", tmp_path / "ledger_b.json")
    f.to_parquet(C.OOS_EVAL, index=False)
    c1.to_parquet(C.OOS_CANDLES, index=False)
    art = {"sha256": SPEC["candidate"]["probabilities"]["artifact_sha256"], "train_stations": sorted(C.DEV_STATIONS),
           "train_max_climate_date": "2026-08-19"}
    (logs / "predict.json").write_text(json.dumps({"eval_sha256": sha256(C.OOS_EVAL), "pred_sha256": "x",
                                                   "coverage": {"synthetic": True}, "two_fits_bit_identical": True,
                                                   "artifact": art}))
    for c in R.G1_CUTOFFS:
        (logs / f"g1_{pd.Timestamp(c):%Y%m%dT%H%M}.json").write_text(json.dumps(
            {"cutoff": c, "trials": 3, "passed": True, "digest": "d", "planted_leak_controls": {
                "asos_observations-1h": {"caught": True}, "nwp_point_forecasts-6h": {"caught": True}}}))
    out = tmp_path / "res.json"
    with unlock.scope17():
        res = SC.run(out, B=60, log=lambda *a: None)
    assert set(res["makers"]) == {"d1_A", "mid_A", "d1_maker", "d1_A_shared12"}
    assert len(res["maker_per_city"]["d1_A"]) == 17 and len(res["bar1"]["per_city"]) == 17
    assert res["makers"]["d1_A"]["worst_event_loss"]["est"] <= 3.0 + 1e-9
    assert res["makers"]["mid_A"]["orders"] > 0  # the dummy quotes around the mid
    assert [c["id"] for c in res["verdict"]["criteria"]] == ["B1_log_loss", "B2_taker", "B3_maker", "L_leakage"]
    assert set(res["hypotheses"]) == {"H4_coastal_weakness_systematic", "H4b_pacific_marine_layer_weakness",
                                      "H5_forecasting_alpha_beyond_spread_capture", "H6_14h_toxicity_cliff"}
    # per-city books: the shared $12 book can only ever hold fewer fills than the 17 independent books
    assert res["makers"]["d1_A_shared12"]["fills"] <= res["makers"]["d1_A"]["fills"]
    with pytest.raises(R.LedgerRefused):  # scored once: the ledger now refuses
        with unlock.scope17():
            SC.run(out, B=60, log=lambda *a: None)
    md = RP.render(json.loads(out.read_text()))
    assert "Bar 4: per city" in md and "Bar 6: time of day" in md and md.count("| ") > 100


def test_taker_trades_are_attributed_to_their_own_snapshot():
    """Regression (found after the one-shot score at dee34b8): v11score.taker re-indexes the hours-filtered frame,
    so every trade's date / city / anchor must come from that frame, not from the unfiltered one."""
    from sports.v11 import score as v11score

    f, _ = _synthetic_tape(n_dates=6, seed=3)
    f["city"] = SC.series_of(f["event_ticker"])
    f["regime"] = f["station_id"].map(lambda s: C.regime_of(s, SPEC))
    f = f.sort_values("snapshot_id", kind="mergesort").reset_index(drop=True)
    bb = bt.BlockBoot(sorted(f["climate_date"].unique()), B=40, block=2, seed=1)
    cb = SC.CircDateBoot(bb)
    for hours in (bt.EX17, None):
        tk = SC.taker_trades(f, cb, hours)
        _, tr = v11score.taker(f, "p_hybrid_stack", cb, hours)
        own = f.set_index("snapshot_id").loc[tr["snapshot_id"].to_numpy()]
        assert (tk["city"].to_numpy() == own["city"].to_numpy()).all()
        assert (tk["climate_date"].to_numpy() == own["climate_date"].to_numpy()).all()
        assert (tk["local_hour"].to_numpy() == own["local_hour"].to_numpy()).all()
        if hours is not None:
            assert tk["local_hour"].isin(hours).all()
        whole = SC.taker_metrics(tk, bb)["pnl"]["est"]
        parts = sum(SC.taker_metrics(tk, bb, (tk["city"] == c).to_numpy())["pnl"]["est"] for c in tk["city"].unique())
        assert parts == pytest.approx(whole)
