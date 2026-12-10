"""Transparent relative photometry suitability metrics.

No score is a calibrated detection probability or sky brightness prediction.
"""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from .models import Planet
from .timing import TimingAssessment


COMPONENTS = ("depth", "brightness", "airmass", "moon", "timing", "practicality")


@dataclass(frozen=True)
class ScoringPolicy:
    depth_weight: float = 25.0
    brightness_weight: float = 20.0
    airmass_weight: float = 20.0
    moon_weight: float = 15.0
    timing_weight: float = 10.0
    practicality_weight: float = 10.0
    preferred_moon_separation_deg: float = 30.0
    require_moon_separation: bool = False
    sort_by: str = "time"
    depth_reference_percent: float = 3.0
    bright_vmag: float = 8.0
    faint_vmag: float = 14.0
    reference_observation_hours: float = 4.0
    reference_timing_minutes: float = 5.0

    @property
    def weights(self) -> tuple[float, ...]:
        return tuple(getattr(self, name + "_weight") for name in COMPONENTS)

    def __post_init__(self) -> None:
        if (any(not isfinite(w) or w < 0 for w in self.weights)
                or not isfinite(sum(self.weights)) or sum(self.weights) <= 0):
            raise ValueError("Scoring weights must be nonnegative and not all zero")
        if not 0 < self.preferred_moon_separation_deg <= 180:
            raise ValueError("Preferred Moon separation must be in (0, 180]")
        if not isinstance(self.require_moon_separation, bool):
            raise ValueError("require_moon_separation must be boolean")
        if self.sort_by not in ("time", "score"):
            raise ValueError("sort_by must be time or score")
        if (not isfinite(self.bright_vmag) or not isfinite(self.faint_vmag)
                or self.bright_vmag >= self.faint_vmag):
            raise ValueError("Brightness anchors must be finite and increasing")
        for value in (self.depth_reference_percent, self.reference_observation_hours,
                      self.reference_timing_minutes):
            if not isfinite(value) or value <= 0:
                raise ValueError("Scoring references must be positive and finite")


def airmass(altitude_deg: NDArray[np.float64]) -> NDArray[np.float64]:
    """Kasten–Young 1989, with geometric altitude as an approximation.

    Below the geometric horizon airmass is undefined (NaN internally).
    Clamp the tiny formula deviation at the zenith to unity.
    """
    alt = np.asarray(altitude_deg, dtype=float)
    z = 90.0 - np.clip(alt, 0.0, 90.0)
    x = 1.0 / (np.cos(np.deg2rad(z)) + 0.50572 * (96.07995 - z)**-1.6364)
    return np.where((alt > 0) & (alt <= 90), np.maximum(1.0, x), np.nan)


def illuminated_fraction(elongation_rad: NDArray[np.float64],
                         sun_distance: NDArray[np.float64],
                         moon_distance: NDArray[np.float64]) -> NDArray[np.float64]:
    """Illuminated lunar fraction from elongation and consistent distances."""
    phase = np.arctan2(sun_distance * np.sin(elongation_rad),
                       moon_distance - sun_distance * np.cos(elongation_rad))
    return np.clip((1.0 + np.cos(phase)) / 2.0, 0.0, 1.0)


def moon_penalty(alt: NDArray[np.float64], separation: NDArray[np.float64],
                 illumination: NDArray[np.float64],
                 preferred: float) -> NDArray[np.float64]:
    """Dimensionless heuristic, not a physical sky-background model."""
    horizon = np.sqrt(np.clip(np.sin(np.deg2rad(alt)), 0.0, 1.0))
    proximity = np.minimum(1.0, preferred / np.maximum(separation, 1e-9))
    return np.clip(illumination * horizon * proximity, 0.0, 1.0)


@dataclass(frozen=True)
class Quality:
    airmass: NDArray[np.float64]
    moon_altitude: NDArray[np.float64]
    moon_separation: NDArray[np.float64]
    moon_illumination: NDArray[np.float64]
    moon_interference: NDArray[np.float64]
    coverage: float
    components: tuple[float, ...]
    score: float
    moon_separation_ok: bool


def score_components(planet: Planet, timing: TimingAssessment,
                     sigma_minutes: float | None, airmass_max: float,
                     airmass_change: float, worst_moon: float,
                     observation_hours: float, coverage: float,
                     policy: ScoringPolicy) -> tuple[tuple[float, ...], float]:
    """Return six [0,1] components and weighted [0,100] score.

    Coverage multiplies the final score, so partial observations cannot get
    full credit for a short visible segment. Timing risk still requires an
    explicit planner override; scoring never changes ephemerides.
    """
    clip = lambda x: float(np.clip(x, 0.0, 1.0))
    depth = clip(planet.depth_percent / policy.depth_reference_percent)
    brightness = clip((policy.faint_vmag - planet.vmag)
                      / (policy.faint_vmag - policy.bright_vmag))
    atmosphere = clip(0.7 / max(1.0, airmass_max)
                      + 0.3 / (1.0 + max(0.0, airmass_change)))
    lunar = clip(1.0 - worst_moon)
    if timing.status == "risk":
        confidence = 0.0
    elif sigma_minutes is None:
        confidence = 0.25
    else:
        error = max(sigma_minutes, abs(timing.delta_minutes or 0.0))
        confidence = 1.0 / (1.0 + error / policy.reference_timing_minutes)
    if timing.status == "unchecked":
        confidence = min(confidence, 0.5)
    practicality = clip(policy.reference_observation_hours / observation_hours)
    components = (depth, brightness, atmosphere, lunar, confidence, practicality)
    score = 100.0 * clip(coverage) * sum(
        w * c for w, c in zip(policy.weights, components, strict=True)
    ) / sum(policy.weights)
    return components, float(np.clip(score, 0.0, 100.0))


def evaluate_quality(event, vis, timing: TimingAssessment,
                     site, policy: ScoringPolicy) -> Quality:
    """Evaluate every existing sample; rank only geometrically usable samples."""
    import astropy.units as u
    from astropy.coordinates import AltAz, get_body
    from .ephemeris import target_coord

    frame = AltAz(obstime=vis.times, location=site, pressure=0 * u.hPa)
    moon = get_body("moon", vis.times, location=site, ephemeris="builtin")
    sun = get_body("sun", vis.times, location=site, ephemeris="builtin")
    moon_horizontal = moon.transform_to(frame)
    target = target_coord(event.planet).transform_to(frame)
    moon_alt = moon_horizontal.alt.deg
    separation = target.separation(moon_horizontal).deg
    illumination = illuminated_fraction(
        sun.separation(moon).rad, sun.distance.to_value(u.au),
        moon.distance.to_value(u.au),
    )
    x = airmass(vis.altitude)
    penalty = moon_penalty(moon_alt, separation, illumination,
                           policy.preferred_moon_separation_deg)
    usable = vis.valid
    visible_x = x[usable & np.isfinite(x)]
    offsets = (vis.times - vis.start).to_value(u.s)
    duration = float(offsets[-1])
    # Count only intervals with both endpoints valid, a conservative sampled
    # estimate independent of extra contact samples.
    coverage = float(np.sum(np.diff(offsets)[usable[:-1] & usable[1:]]) / duration)
    moon_ok = not bool(np.any(usable & (moon_alt > 0)
                               & (separation < policy.preferred_moon_separation_deg)))
    components, score = score_components(
        event.planet, timing, event.timing_sigma_minutes,
        float(np.max(visible_x)) if visible_x.size else float("inf"),
        float(np.ptp(visible_x)) if visible_x.size else float("inf"),
        float(np.max(penalty[usable])) if np.any(usable) else 1.0,
        duration / 3600.0, coverage, policy,
    )
    return Quality(x, moon_alt, separation, illumination, penalty,
                   coverage, components, score, moon_ok)
