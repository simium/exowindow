"""Linear BJD_TDB ephemerides and topocentric reception times."""

from dataclasses import dataclass
from math import ceil, floor

import astropy.units as u
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time, TimeDelta
import numpy as np

from .models import Planet


@dataclass(frozen=True)
class Transit:
    planet: Planet
    cycle: int
    mid_bjd: Time
    ingress: Time
    mid: Time
    egress: Time
    timing_sigma_minutes: float | None
    contact_sigma_minutes: float | None


def utc_to_bjd(time: Time, target: SkyCoord,
               site: EarthLocation) -> Time:
    """Return barycentric TDB JD, not topocentric UTC JD."""
    time = Time(time, location=site)
    return time.tdb + time.light_travel_time(target, kind="barycentric",
                                            ephemeris="builtin")


def bjd_to_utc(bjd: Time, target: SkyCoord, site: EarthLocation) -> Time:
    """Invert BJD_TDB = reception TDB + barycentric light travel time."""
    bjd = bjd.tdb
    # Interpret numerical BJD as a provisional topocentric TDB instant.
    base = Time(bjd.jd1, bjd.jd2, format="jd", scale="tdb", location=site)
    guess = base
    for _ in range(8):
        correction = guess.light_travel_time(target, kind="barycentric",
                                             ephemeris="builtin")
        updated = base - correction
        if np.all(np.abs((updated - guess).to_value(u.s)) < 1e-5):
            return updated.utc
        guess = updated
    raise RuntimeError("BJD inversion did not converge")


def target_coord(planet: Planet) -> SkyCoord:
    return SkyCoord(ra=planet.ra_deg * u.deg, dec=planet.dec_deg * u.deg,
                    frame="icrs")


def predict(planet: Planet, start: Time, end: Time,
            site: EarthLocation) -> list[Transit]:
    """All events whose midpoint lies in [start, end), in UTC reception time."""
    target = target_coord(planet)
    epoch = Time(planet.epoch_bjd_tdb, format="jd", scale="tdb")
    a = (utc_to_bjd(start, target, site) - epoch).to_value(u.day)
    b = (utc_to_bjd(end, target, site) - epoch).to_value(u.day)
    # Extra cycle on each side protects against floating-point edge effects.
    cycles = np.arange(floor(a / planet.period_days),
                       ceil(b / planet.period_days) + 1, dtype=np.int64)
    mid_bjd = epoch + TimeDelta(cycles * planet.period_days, format="jd")
    mid = bjd_to_utc(mid_bjd, target, site)
    keep = (mid >= start) & (mid < end)
    if not np.any(keep):
        return []
    cycles, mid_bjd, mid = cycles[keep], mid_bjd[keep], mid[keep]
    half = TimeDelta(planet.duration_hours * 1800, format="sec")
    ingress = bjd_to_utc(mid_bjd - half, target, site)
    egress = bjd_to_utc(mid_bjd + half, target, site)
    return [Transit(planet, int(n), bj, i, m, e,
                    planet.timing_sigma_minutes(int(n)),
                    planet.contact_sigma_minutes(int(n)))
            for n, bj, i, m, e in zip(cycles, mid_bjd, ingress, mid, egress,
                                      strict=True)]
