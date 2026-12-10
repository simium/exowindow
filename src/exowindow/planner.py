"""Coordinate catalogue filtering, predictions and observation constraints."""

from collections import Counter
from dataclasses import dataclass
import logging

import astropy.units as u
from astropy.coordinates import AltAz, get_sun
from astropy.time import Time
import numpy as np

from .config import Config
from .ephemeris import Transit, predict, target_coord
from .models import Planet
from .quality import Quality, evaluate_quality
from .exoclock import Snapshot
from .timing import TimingAssessment, assess, name_key
from .visibility import (Visibility, azimuth_mask, earth_location, evaluate,
                         observation_bounds)

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Candidate:
    transit: Transit
    visibility: Visibility
    timing: TimingAssessment
    quality: Quality


def plan(planets: list[Planet], start: Time, end: Time, config: Config,
         *, include_partial: bool = False,
         external: Snapshot | None = None) -> tuple[list[Candidate], Counter[str]]:
    search, obs = config.search, config.observatory
    site = earth_location(obs)
    results = []
    rejected: Counter[str] = Counter()
    stale = external.stale(config.timing.max_cache_age_hours) if external else False
    stamp = external.downloaded_at.isoformat() if external else None
    for planet in planets:
        if planet.depth_percent < search.min_depth_percent:
            rejected["planet: depth"] += 1
            continue
        if planet.vmag > search.max_vmag:
            rejected["planet: magnitude"] += 1
            continue
        if search.reject_ttv and planet.ttv is True:
            rejected["planet: TTV"] += 1
            continue
        events = predict(planet, start, end, site)
        if not events:
            continue
        # Midpoint rejection is logically safe only for complete observations.
        if not include_partial:
            mids = Time([event.mid for event in events])
            frame = AltAz(obstime=mids, location=site, pressure=0 * u.hPa)
            pos = target_coord(planet).transform_to(frame)
            min_alt = max(obs.alt_min_deg, search.preferred_min_alt_deg
                          if search.require_preferred_alt else obs.alt_min_deg)
            ok = ((pos.alt.deg >= min_alt) & (pos.alt.deg <= obs.alt_max_deg)
                  & azimuth_mask(pos.az.deg, obs.az_min_deg, obs.az_max_deg)
                  & (get_sun(mids).transform_to(frame).alt.deg
                     <= search.max_sun_alt_deg))
            rejected["event: midpoint visibility"] += int(np.sum(~ok))
            events = [event for event, keep in zip(events, ok, strict=True) if keep]
        for event in events:
            sigma = event.timing_sigma_minutes
            if sigma is None and (search.require_uncertainty or
                                  search.max_timing_uncertainty_minutes is not None
                                  or search.uncertainty_sigma > 0):
                rejected["event: unknown uncertainty"] += 1
                continue
            if (sigma is not None and search.max_timing_uncertainty_minutes
                    is not None and sigma > search.max_timing_uncertainty_minutes):
                rejected["event: timing uncertainty"] += 1
                continue
            obs_start, obs_end, _ = observation_bounds(event, config)
            if obs_start < start:
                rejected["event: observation already started"] += 1
                continue
            if (search.max_observation_hours is not None and
                    (obs_end - obs_start).to_value(u.hour) > search.max_observation_hours):
                rejected["event: duration"] += 1
                continue
            vis = evaluate(event, config, site)
            if vis.status == "complete" or (include_partial and vis.status in
                                            ("partial", "transit-only")):
                match = external.entries.get(name_key(planet.name)) if external else None
                timing = assess(planet, float(event.mid_bjd.jd), config.timing,
                                match, stale=stale, snapshot_utc=stamp)
                if timing.status == "risk":
                    LOG.warning("Timing risk: %s %s: %s", planet.name,
                                event.mid.utc.isot, timing.reason)
                    if not config.timing.allow_risk:
                        rejected["event: timing risk"] += 1
                        continue
                quality = evaluate_quality(event, vis, timing, site, config.scoring)
                if config.scoring.require_moon_separation and not quality.moon_separation_ok:
                    rejected["event: Moon separation"] += 1
                    continue
                results.append(Candidate(event, vis, timing, quality))
            else:
                rejected[f"event: {vis.status}"] += 1
    if config.scoring.sort_by == "score":
        results.sort(key=lambda c: (-c.quality.score, c.transit.mid.tai.jd,
                                    c.transit.planet.name))
    else:
        results.sort(key=lambda c: c.transit.mid.tai.jd)
    LOG.info("Found %d candidates", len(results))
    return results, rejected
