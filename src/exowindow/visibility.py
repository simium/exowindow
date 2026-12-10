"""Sample the full required observation in geometric horizontal coordinates."""

from dataclasses import dataclass

import astropy.units as u
from astropy.coordinates import AltAz, EarthLocation, get_sun
from astropy.time import Time, TimeDelta
import numpy as np
from numpy.typing import NDArray

from .config import Config, Observatory
from .ephemeris import Transit, target_coord


@dataclass(frozen=True)
class Visibility:
    start: Time
    end: Time
    times: Time
    altitude: NDArray[np.float64]
    azimuth: NDArray[np.float64]
    sun_altitude: NDArray[np.float64]
    valid: NDArray[np.bool_]
    transit_mask: NDArray[np.bool_]
    status: str
    padding_minutes: float


def earth_location(observatory: Observatory) -> EarthLocation:
    return EarthLocation.from_geodetic(observatory.longitude_deg * u.deg,
                                       observatory.latitude_deg * u.deg,
                                       observatory.height_m * u.m)


def azimuth_mask(azimuth: NDArray[np.float64], lower: float,
                 upper: float) -> NDArray[np.bool_]:
    """Inclusive clockwise window, including windows crossing true north."""
    az = np.mod(azimuth, 360.0)
    if lower == 0 and upper == 360:
        return np.ones_like(az, dtype=bool)
    upper %= 360.0
    if lower <= upper:
        return (az >= lower) & (az <= upper)
    return (az >= lower) | (az <= upper)


def sample_times(start: Time, end: Time, step_seconds: float,
                 contacts: tuple[Time, ...] = ()) -> Time:
    """Use a grid with maximum step size, plus exact endpoints and contacts."""
    duration = (end - start).to_value(u.s)
    if duration < 0 or step_seconds <= 0:
        raise ValueError("Invalid sampling interval")
    extra = [(t - start).to_value(u.s) for t in contacts]
    offsets = np.unique(np.concatenate((np.arange(0, duration, step_seconds),
                                       [0.0, duration], extra)))
    if np.any((offsets < 0) | (offsets > duration)):
        raise ValueError("Contact outside sampling range")
    return start + TimeDelta(offsets, format="sec")


def classify(valid: NDArray[np.bool_],
             transit_mask: NDArray[np.bool_]) -> str:
    if np.all(valid):
        return "complete"
    inside = valid[transit_mask]
    if inside.size and np.all(inside):
        return "transit-only"
    if inside.size and np.any(inside):
        return "partial"
    return "invisible"


def observation_bounds(event: Transit, config: Config) -> tuple[Time, Time, float]:
    search = config.search
    sigma = event.contact_sigma_minutes
    # When duration error is unknown, pad only by known midpoint uncertainty.
    if sigma is None:
        sigma = event.timing_sigma_minutes
    padding = search.uncertainty_sigma * (sigma or 0.0)
    start = event.ingress - TimeDelta((search.pre_minutes + padding) * 60,
                                      format="sec")
    end = event.egress + TimeDelta((search.post_minutes + padding) * 60,
                                   format="sec")
    return start, end, padding


def evaluate(event: Transit, config: Config, site: EarthLocation) -> Visibility:
    obs, search = config.observatory, config.search
    start, end, padding = observation_bounds(event, config)
    times = sample_times(start, end, search.sample_seconds,
                         (event.ingress, event.mid, event.egress))
    frame = AltAz(obstime=times, location=site, pressure=0 * u.hPa)
    horizontal = target_coord(event.planet).transform_to(frame)
    alt, az = horizontal.alt.deg, horizontal.az.deg
    sun = get_sun(times).transform_to(frame).alt.deg
    minimum = max(obs.alt_min_deg, search.preferred_min_alt_deg
                  if search.require_preferred_alt else obs.alt_min_deg)
    valid = ((alt >= minimum) & (alt <= obs.alt_max_deg)
             & azimuth_mask(az, obs.az_min_deg, obs.az_max_deg)
             & (sun <= search.max_sun_alt_deg))
    # Tolerance protects the exact inserted endpoints against roundoff.
    mask = ((times - event.ingress).to_value(u.s) >= -1e-6) & (
        (times - event.egress).to_value(u.s) <= 1e-6)
    return Visibility(start, end, times, alt, az, sun, valid, mask,
                      classify(valid, mask), padding)
