"""Practice planning tests with synthetic stars and no network."""
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import astropy.units as u
from astropy.coordinates import AltAz, SkyCoord
from astropy.time import Time
from astropy.utils import iers

from exowindow.config import Config, Observatory, Search, CatalogueConfig
from exowindow.models import Planet
from exowindow.practice import best_window, plan_practice, session_grid, unique_hosts
from exowindow.visibility import earth_location
from exowindow.cli import parser


@pytest.fixture(autouse=True)
def offline_iers():
    with iers.conf.set_temp("auto_download", False):
        yield


def test_grid_exact_duration():
    start = Time("2025-01-01T00:00:00")
    times, size = session_grid(start, 1.1, 21.3, 60)
    assert (times[size-1]-times[0]).to_value(u.s) == pytest.approx(21.3*60)
    assert np.max(np.diff(times.jd))*86400 <= 60.001
    assert (times[-1]-start).to_value(u.s) <= 1.1*3600+1e-6
    with pytest.raises(ValueError):
        session_grid(start, 1, 61, 60)


def test_full_session_and_tie_break():
    valid = np.array([True, True, False, True, True, True, True])
    x = np.ones(7)
    moon = np.zeros(7)
    assert best_window(valid,x,moon,3,1) == (3,100.)
    assert best_window(valid,x,moon,5,1) is None
    moon[3] = 1
    assert best_window(valid,x,moon,3,1) == (4,100.)


def synthetic():
    cfg = Config(Observatory(41, 2, "Europe/Madrid", 0, 360, 20, 85),
                 Search(max_sun_alt_deg=90), CatalogueConfig(Path("unused")))
    start = Time("2025-01-01T00:00:00")
    coord = SkyCoord(az=180*u.deg, alt=50*u.deg,
                     frame=AltAz(obstime=start,location=earth_location(cfg.observatory),
                                 pressure=0*u.hPa)).icrs
    p = Planet("Synthetic b","Synthetic",coord.ra.deg,coord.dec.deg,
               3.,2459000.,2.,.01,10.,ttv=True,default_solution=True)
    return cfg,start,p


def test_practice_ignores_transit_filters_and_deduplicates():
    cfg,start,p = synthetic()
    others = [replace(p,name="Synthetic c",default_solution=False),p]
    assert unique_hosts(others) == [p]
    rows = plan_practice(others,start,cfg,hours=1,minutes=30)
    assert len(rows) == 1
    r = rows[0]
    assert r["mode"] == "practice" and r["planet"] == p.name
    assert 20 <= r["min_alt_deg"] <= r["max_alt_deg"] <= 85
    assert r["duration_minutes"] == 30
    assert 0 <= r["score"] <= 100
    assert "ingress_utc" not in r and "cycle" not in r
    blocked = replace(cfg,observatory=replace(cfg.observatory,az_min_deg=0,az_max_deg=10))
    assert plan_practice([p],start,blocked,1,30) == []
    dark = replace(cfg,search=replace(cfg.search,max_sun_alt_deg=-90))
    assert plan_practice([p],start,dark,1,30) == []
    faint = replace(p,vmag=13.)
    assert plan_practice([faint],start,cfg,1,30) == []


def test_cli_practice_arguments():
    args = parser().parse_args(["practice","--offline","--minutes","20","--target","HAT-P-32"])
    assert args.command == "practice" and args.offline and args.minutes == 20
