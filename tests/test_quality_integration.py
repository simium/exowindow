"""Offline Astropy integration and export regression tests."""

import csv
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("astropy")
import astropy.units as u
from astropy.coordinates import AltAz, SkyCoord, get_body
from astropy.time import Time, TimeDelta
from astropy.utils import iers

from exowindow.config import CatalogueConfig, Config, Observatory, Search
from exowindow.ephemeris import utc_to_bjd
from exowindow.models import Planet
from exowindow.output import export, export_samples, record
from exowindow.planner import plan
from exowindow.visibility import earth_location


def test_quality_and_exports(tmp_path):
    with iers.conf.set_temp("auto_download", False):
        obs = Observatory(51.5, 0, "UTC", 0, 360, 0, 90)
        cfg = Config(obs, Search(max_sun_alt_deg=90), CatalogueConfig(Path("unused")))
        site = earth_location(obs)
        mid = Time("2025-01-01T00:00:00", scale="utc")
        target = SkyCoord(az=180*u.deg, alt=50*u.deg,
                          frame=AltAz(obstime=mid, location=site, pressure=0*u.hPa)).icrs
        target = SkyCoord(target.ra, target.dec, frame="icrs")
        epoch = utc_to_bjd(mid, target, site).jd
        planet = Planet("Synthetic b", "Synthetic", target.ra.deg, target.dec.deg,
                        2., epoch, 1., 1.5, 10.)
        brighter = replace(planet, name="Brighter b", vmag=8.)
        ranked = replace(cfg, scoring=replace(cfg.scoring, sort_by="score"))
        start, end = mid - TimeDelta(7200, format="sec"), mid + TimeDelta(7200, format="sec")
        candidates, _ = plan([planet, brighter], start, end, ranked)
        assert len(candidates) == 2
        assert candidates[0].transit.planet.name == "Brighter b"
        q = candidates[0].quality
        vis = candidates[0].visibility
        assert len(q.airmass) == len(vis.times)
        assert q.coverage == pytest.approx(1.)
        assert np.all((q.moon_illumination >= 0) & (q.moon_illumination <= 1))
        assert np.all((q.moon_separation >= 0) & (q.moon_separation <= 180))
        frame = AltAz(obstime=mid, location=site, pressure=0*u.hPa)
        moon = get_body("moon", mid, location=site, ephemeris="builtin").transform_to(frame)
        index = int(np.argmin(np.abs((vis.times - mid).to_value(u.s))))
        assert q.moon_altitude[index] == pytest.approx(moon.alt.deg, abs=1e-5)
        assert q.moon_separation[index] == pytest.approx(
            target.transform_to(frame).separation(moon).deg, abs=1e-5)
        rows = [record(c, ranked) for c in candidates]
        export(rows, tmp_path / "events.csv", "csv")
        export(rows, tmp_path / "events.json", "json")
        export_samples(candidates, tmp_path / "samples.csv", ranked)
        assert json.loads((tmp_path / "events.json").read_text())[0]["score"] == q.score
        with (tmp_path / "events.csv").open() as stream:
            assert len(list(csv.DictReader(stream))) == 2
        with (tmp_path / "samples.csv").open() as stream:
            samples = list(csv.DictReader(stream))
        assert len(samples) == sum(len(c.visibility.times) for c in candidates)
        assert "moon_illumination_fraction" in samples[0]
