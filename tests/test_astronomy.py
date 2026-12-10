"""Deterministic astronomy tests; synthetic targets are not real planets."""

from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

pytest.importorskip("astropy")
import astropy.units as u
from astropy.coordinates import AltAz, SkyCoord
from astropy.time import Time, TimeDelta
from astropy.utils import iers

from exowindow.config import CatalogueConfig, Config, Observatory, Search
from exowindow.ephemeris import bjd_to_utc, predict, utc_to_bjd
from exowindow.models import Planet
from exowindow.output import iso, record
from exowindow.planner import plan
from exowindow.visibility import (azimuth_mask, classify, earth_location,
                                  sample_times)


@pytest.fixture(autouse=True)
def offline_iers():
    with iers.conf.set_temp("auto_download", False):
        yield


def test_wraparound() -> None:
    az = np.array([0., 10., 20., 180., 350., 359.])
    assert azimuth_mask(az, 350, 20).tolist() == [True, True, True, False, True, True]
    assert azimuth_mask(az, 0, 360).all()
    assert azimuth_mask(az, 350, 360).tolist() == [True, False, False, False, True, True]


def test_samples_endpoints_and_contacts() -> None:
    start = Time("2025-01-01T00:00:00", scale="utc")
    end = start + TimeDelta(121, format="sec")
    times = sample_times(start, end, 60, (start + TimeDelta(17, format="sec"),))
    np.testing.assert_allclose((times - start).to_value(u.s),
                               [0, 17, 60, 120, 121], atol=1e-8)
    assert max(np.diff((times - start).to_value(u.s))) <= 60.000001


def test_classes() -> None:
    mask = np.array([False, True, True, False])
    assert classify(np.array([True, True, True, True]), mask) == "complete"
    assert classify(np.array([False, True, True, False]), mask) == "transit-only"
    assert classify(np.array([True, True, False, True]), mask) == "partial"
    assert classify(np.array([True, False, False, True]), mask) == "invisible"


def test_dst() -> None:
    zone = ZoneInfo("Europe/Madrid")
    before = Time("2025-03-30T00:59:00", scale="utc")
    after = Time("2025-03-30T01:01:00", scale="utc")
    assert iso(before, zone).endswith("01:59:00+01:00")
    assert iso(after, zone).endswith("03:01:00+02:00")


def test_bjd_round_trip() -> None:
    site = earth_location(Observatory(51.5, 0, "UTC", 0, 360, 0, 90))
    target = SkyCoord(120*u.deg, 20*u.deg)
    utc = Time(["2025-01-01T00:00:00", "2025-06-01T00:00:00"], scale="utc")
    bjd = utc_to_bjd(utc, target, site)
    corrected = bjd_to_utc(bjd, target, site)
    np.testing.assert_allclose((corrected - utc).to_value(u.s), 0, atol=1e-4)
    assert np.max(np.abs((corrected - bjd.utc).to_value(u.s))) > 10


def test_synthetic_end_to_end() -> None:
    obs = Observatory(51.5, 0, "UTC", 0, 360, 0, 90)
    cfg = Config(obs, Search(max_sun_alt_deg=90), CatalogueConfig(Path("unused")))
    site = earth_location(obs)
    mid = Time("2025-01-01T00:00:00", scale="utc")
    target = SkyCoord(az=180*u.deg, alt=50*u.deg,
                      frame=AltAz(obstime=mid, location=site, pressure=0*u.hPa)).icrs
    # Remove distance if the inverse transformation happened to supply one.
    target = SkyCoord(target.ra, target.dec, frame="icrs")
    epoch = utc_to_bjd(mid, target, site).jd
    planet = Planet("Synthetic b", "Synthetic", target.ra.deg, target.dec.deg,
                    2.0, epoch, 1.0, 1.5, 10.0)
    start = mid - TimeDelta(7200, format="sec")
    end = mid + TimeDelta(7200, format="sec")
    events = predict(planet, start, end, site)
    assert len(events) == 1
    assert abs((events[0].mid - mid).to_value(u.s)) < 0.001
    candidates, _ = plan([planet], start, end, cfg)
    assert len(candidates) == 1
    result = record(candidates[0], cfg)
    assert result["status"] == "complete"
    assert result["min_alt_deg"] > 30
    # A window excluding the midpoint must reject the otherwise valid event.
    bad = Config(Observatory(51.5, 0, "UTC", 0, 10, 0, 90), cfg.search,
                 cfg.catalogue)
    assert not plan([planet], start, end, bad)[0]
    # The midpoint passes a narrow southern window, but the full path does not.
    narrow = Config(Observatory(51.5, 0, "UTC", 179, 181, 0, 90), cfg.search,
                    cfg.catalogue)
    assert not plan([planet], start, end, narrow)[0]
    partial, _ = plan([planet], start, end, narrow, include_partial=True)
    assert len(partial) == 1
    assert partial[0].visibility.status == "partial"


def test_timing_guard_integration():
    from dataclasses import replace

    obs = Observatory(51.5, 0, "UTC", 0, 360, 0, 90)
    cfg = Config(obs, Search(max_sun_alt_deg=90), CatalogueConfig(Path("unused")))
    site = earth_location(obs)
    mid = Time("2025-01-01T00:00:00", scale="utc")
    target = SkyCoord(az=180*u.deg, alt=50*u.deg,
                      frame=AltAz(obstime=mid, location=site, pressure=0*u.hPa)).icrs
    target = SkyCoord(target.ra, target.dec, frame="icrs")
    epoch = utc_to_bjd(mid, target, site).jd
    # Synthetic geometry labelled WASP-12 solely to exercise the guard.
    planet = Planet("WASP-12 b", "Synthetic", target.ra.deg, target.dec.deg,
                    2.0, epoch, 1.0, 1.5, 10.0, ttv=False)
    start = mid - TimeDelta(7200, format="sec")
    end = mid + TimeDelta(7200, format="sec")
    events, rejected = plan([planet], start, end, cfg)
    assert not events
    assert rejected["event: timing risk"] == 1
    override = replace(cfg, timing=replace(cfg.timing, allow_risk=True))
    events, _ = plan([planet], start, end, override)
    assert len(events) == 1
    assert record(events[0], override)["timing_status"] == "risk"
    # A narrow window around ingress, excluding the midpoint, remains partial.
    ingress = predict(planet, start, end, site)[0].ingress
    pos = target.transform_to(AltAz(obstime=ingress, location=site,
                                    pressure=0*u.hPa))
    az = float(pos.az.deg)
    narrow = replace(override, observatory=replace(obs, az_min_deg=az-1,
                                                    az_max_deg=az+1))
    assert not plan([planet], start, end, narrow)[0]
    partial, _ = plan([planet], start, end, narrow, include_partial=True)
    assert len(partial) == 1
    assert partial[0].visibility.status == "partial"
