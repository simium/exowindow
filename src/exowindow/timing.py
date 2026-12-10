"""Conservative timing screening; no automatic changes to ephemerides."""

from dataclasses import dataclass
from math import isfinite

from .models import Planet


def name_key(name: str) -> str:
    """Match compact ExoClock names without dropping component letters."""
    return "".join(name.casefold().split())


# Deliberately small, documented list; not a comprehensive TTV catalogue.
KNOWN_NONLINEAR = {
    "wasp-12b": "Orbital decay: Yee et al. 2020, doi:10.3847/2041-8213/ab5c16",
}


@dataclass(frozen=True)
class TimingPolicy:
    max_disagreement_minutes: float = 5.0
    max_oc_minutes: float = 5.0
    max_cache_age_hours: float = 168.0
    allow_risk: bool = False

    def __post_init__(self) -> None:
        for value in (self.max_disagreement_minutes, self.max_oc_minutes,
                      self.max_cache_age_hours):
            if not isfinite(value) or value <= 0:
                raise ValueError("Timing thresholds must be finite and positive")
        if not isinstance(self.allow_risk, bool):
            raise ValueError("allow_risk must be boolean")


@dataclass(frozen=True)
class ExternalEphemeris:
    name: str
    epoch: float
    period: float
    priority: str
    oc_minutes: float | None = None


@dataclass(frozen=True)
class TimingAssessment:
    status: str = "unchecked"
    reason: str = "No external ephemeris comparison"
    delta_minutes: float | None = None
    oc_minutes: float | None = None
    external_epoch: float | None = None
    external_period: float | None = None
    external_priority: str | None = None
    snapshot_utc: str | None = None


def assess(planet: Planet, mid_bjd: float, policy: TimingPolicy,
           external: ExternalEphemeris | None = None, *,
           stale: bool = False, snapshot_utc: str | None = None
           ) -> TimingAssessment:
    """Compare nearest cycles in the same time basis; never apply O-C offsets."""
    risks = []
    if name_key(planet.name) in KNOWN_NONLINEAR:
        risks.append(KNOWN_NONLINEAR[name_key(planet.name)])
    if planet.ttv is True:
        risks.append("NASA TTV flag")
    delta = None
    if external is not None:
        cycle = round((mid_bjd - external.epoch) / external.period)
        delta = ((external.epoch - mid_bjd) + cycle * external.period) * 1440
        # Guard against harmonics or a different planet accidentally matching.
        if abs(external.period / planet.period_days - 1) > 0.001:
            risks.append("Orbital periods differ by more than 0.1%")
        if abs(delta) > policy.max_disagreement_minutes:
            risks.append(f"ExoClock midpoint differs by {delta:+.2f} min")
        if external.priority.casefold() == "alert":
            risks.append("ExoClock ALERT priority")
        if (external.oc_minutes is not None and
                abs(external.oc_minutes) > policy.max_oc_minutes):
            risks.append(f"ExoClock observed O-C {external.oc_minutes:+.2f} min")
    if risks:
        status, reason = "risk", "; ".join(risks)
    elif external is None:
        status, reason = "unchecked", "No matching ExoClock ephemeris"
    elif stale:
        status, reason = "unchecked", "ExoClock snapshot is stale"
    elif external.oc_minutes is None:
        status, reason = "unchecked", "O-C unavailable; linear models compared only"
    elif planet.ttv is None:
        status, reason = "unchecked", "NASA TTV flag unknown"
    else:
        status, reason = "compared", "Linear models and available O-C pass thresholds"
    return TimingAssessment(
        status, reason, delta,
        external.oc_minutes if external else None,
        external.epoch if external else None,
        external.period if external else None,
        external.priority if external else None, snapshot_utc,
    )
