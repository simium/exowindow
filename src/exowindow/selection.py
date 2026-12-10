"""Select coherent published solutions without mixing catalogue rows."""

from collections import defaultdict
from math import ceil, floor, inf, isfinite

from .models import Planet


def window_sigma_minutes(planet: Planet, start_tdb_jd: float,
                         end_tdb_jd: float) -> float | None:
    """Conservative cycle bound for a terrestrial TDB search interval.

    Expand both boundaries by 0.01 day (864 s) to cover the terrestrial
    barycentric light-time correction, then bracket the cycle numbers.
    This is a ranking estimate, not the exact uncertainty of an event.
    """
    a = floor((start_tdb_jd - 0.01 - planet.epoch_bjd_tdb)
              / planet.period_days)
    b = ceil((end_tdb_jd + 0.01 - planet.epoch_bjd_tdb)
             / planet.period_days)
    return planet.timing_sigma_minutes(max(abs(a), abs(b)))


def select_ephemerides(planets: list[Planet], start_tdb_jd: float,
                       end_tdb_jd: float) -> list[Planet]:
    """Choose one row per planet, independent of visibility or transit depth.

    Prefer known, lower timing uncertainty; break ties by NASA default,
    proximity of the reference epoch, and deterministic source parameters.
    Unknown uncertainty is never interpreted as zero.
    """
    if (not isfinite(start_tdb_jd) or not isfinite(end_tdb_jd)
            or end_tdb_jd <= start_tdb_jd):
        raise ValueError("Invalid ephemeris selection interval")
    groups: dict[str, list[Planet]] = defaultdict(list)
    for planet in planets:
        groups[planet.name].append(planet)
    midpoint = (start_tdb_jd + end_tdb_jd) / 2

    def key(p: Planet) -> tuple:
        sigma = window_sigma_minutes(p, start_tdb_jd, end_tdb_jd)
        return (sigma if sigma is not None else inf,
                p.default_solution is not True,
                abs(p.epoch_bjd_tdb - midpoint), p.reference,
                p.period_days, p.epoch_bjd_tdb, p.duration_hours,
                p.depth_percent, p.vmag, p.ra_deg, p.dec_deg,
                repr(p))

    return [min(groups[name], key=key) for name in sorted(groups)]
