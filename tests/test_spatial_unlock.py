"""The spatial guard unlock admits KPHL / KLAX only inside its scope, only with the frozen spec unchanged."""

from __future__ import annotations

import pandas as pd
import pytest

from sports.spatial import unlock
from sports.v2 import config as v2c
from sports.v2 import guard as g2
from sports.v11 import guard as g11
from sports.v12 import guard as g12

SPATIAL_STATIONS = ("KPHL", "KLAX")
SPATIAL_SERIES = ("KXHIGHPHIL", "KXHIGHLAX")


def _frame(station: str, series: str) -> pd.DataFrame:
    return pd.DataFrame({"station_id": [station], "climate_date": [pd.Timestamp("2025-07-01").date()],
                         "market_ticker": [f"{series}-25JUL01-B80.5"], "event_ticker": [f"{series}-25JUL01"]})


def test_frozen_spec_hash_is_the_unlocked_one():
    assert unlock.config_sha256() == unlock.CONFIG_SHA256


@pytest.mark.parametrize("st,ser", list(zip(SPATIAL_STATIONS, SPATIAL_SERIES)))
def test_refused_outside_the_scope(st, ser):
    assert not unlock.active()
    for fn in (g11.assert_station, g12.assert_station):
        with pytest.raises(g11.DevGuardViolation):
            fn(st)
    with pytest.raises(g11.DevGuardViolation):
        g11.assert_series(ser)
    with pytest.raises(g11.DevGuardViolation):
        g11.assert_frame_stations(_frame(st, ser))
    with pytest.raises(g11.DevGuardViolation):
        g12.assert_frame(_frame(st, ser))
    with pytest.raises(g2.DevGuardViolation):
        g2.assert_frame_cities(_frame(st, ser))
    assert ser not in v2c.SERIES_STATION


@pytest.mark.parametrize("st,ser", list(zip(SPATIAL_STATIONS, SPATIAL_SERIES)))
def test_admitted_inside_the_scope_and_refused_again_after(st, ser):
    with unlock.scope():
        assert g11.assert_station(st) == st and g12.assert_station(st) == st
        assert g11.assert_series(ser) == ser
        g11.assert_frame_stations(_frame(st, ser))
        g12.assert_frame(_frame(st, ser))
        g2.assert_frame_cities(_frame(st, ser))
        assert v2c.SERIES_STATION[ser] == st
        # the pure (Z3-verified) predicates never change
        assert not g12.station_allowed(st) and not g2.station_allowed(st) and not g2.series_allowed(ser)
    with pytest.raises(g11.DevGuardViolation):
        g12.assert_station(st)
    assert ser not in v2c.SERIES_STATION and not unlock.active()


@pytest.mark.parametrize("name", ["PHL", "LAX", "KSFO", "KDCA"])
def test_other_names_stay_refused_inside_the_scope(name):
    with unlock.scope():
        for fn in (g11.assert_station, g12.assert_station):
            with pytest.raises(g11.DevGuardViolation):
                fn(name)


@pytest.mark.parametrize("series", ["KXLOWTPHIL", "KXLOWTLAX", "KXHIGHTSFO"])
def test_other_series_stay_refused_inside_the_scope(series):
    with unlock.scope():
        with pytest.raises(g11.DevGuardViolation):
            g11.assert_series(series)
        with pytest.raises(g2.DevGuardViolation):
            g2.assert_frame_cities(_frame("KNYC", series))


def test_dates_are_not_unlocked():
    with unlock.scope():
        with pytest.raises(g11.DevGuardViolation):
            g11.assert_dev_date(pd.Timestamp("2026-08-21").date())
        bad = _frame("KPHL", "KXHIGHPHIL").assign(climate_date=[pd.Timestamp("2026-09-01").date()])
        with pytest.raises(g11.DevGuardViolation):
            g12.assert_frame(bad)


def test_a_changed_spec_keeps_everything_refused(tmp_path):
    p = tmp_path / "spatial_oos_phl_lax_frozen.json"
    p.write_bytes(unlock.CONFIG_PATH.read_bytes() + b" ")
    with pytest.raises(unlock.UnlockRefused):
        with unlock.scope(p):
            pass
    assert not unlock.active()
    with pytest.raises(g11.DevGuardViolation):
        g12.assert_station("KPHL")


def test_paper_gateway_still_refuses_spatial_tickers():
    with unlock.scope():
        gw = g2.PaperGateway()
        with pytest.raises(g2.DevGuardViolation):
            gw.submit(g2.OrderIntent("x1", "KXHIGHPHIL-25JUL01-B80.5", 1, 40, 1))


def test_spatial_cities_resolve_only_inside_the_scope():
    from sports.ingest.cities import resolve_cities

    with pytest.raises(ValueError):
        resolve_cities(["KXHIGHPHIL"])
    with unlock.scope():
        got = resolve_cities(["KXHIGHPHIL", "KLAX"])
    assert [(c.station_id, c.lat, c.lon) for c in got] == [("KPHL", 39.8683, -75.2311), ("KLAX", 33.9382, -118.3866)]
