"""Load and validate local TOML configuration."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path
import tomllib
from zoneinfo import ZoneInfo

from .timing import TimingPolicy
from .quality import ScoringPolicy
from .instrument import Instrument


@dataclass(frozen=True)
class Observatory:
    latitude_deg: float
    longitude_deg: float
    timezone: str
    az_min_deg: float
    az_max_deg: float
    alt_min_deg: float
    alt_max_deg: float
    height_m: float = 0.0
    telescope: str = ""

    def __post_init__(self) -> None:
        if not -90 <= self.latitude_deg <= 90:
            raise ValueError("Invalid latitude")
        if not -180 <= self.longitude_deg <= 180:
            raise ValueError("Invalid longitude")
        if not (0 <= self.az_min_deg < 360 and
                0 <= self.az_max_deg <= 360):
            raise ValueError("Invalid azimuth bounds")
        if self.az_min_deg == self.az_max_deg:
            raise ValueError("Equal azimuth bounds are ambiguous; use 0 to 360")
        if not 0 <= self.alt_min_deg < self.alt_max_deg <= 90:
            raise ValueError("Invalid altitude bounds")
        if not isfinite(self.height_m):
            raise ValueError("Invalid height")
        ZoneInfo(self.timezone)


@dataclass(frozen=True)
class Search:
    days: float = 30.0
    min_depth_percent: float = 1.0
    max_vmag: float = 12.0
    pre_minutes: float = 30.0
    post_minutes: float = 30.0
    sample_seconds: float = 60.0
    max_sun_alt_deg: float = -12.0
    preferred_min_alt_deg: float = 30.0
    require_preferred_alt: bool = False
    uncertainty_sigma: float = 0.0
    max_observation_hours: float | None = None
    max_timing_uncertainty_minutes: float | None = None
    reject_ttv: bool = True
    require_uncertainty: bool = False

    def __post_init__(self) -> None:
        positive = (self.days, self.sample_seconds)
        nonnegative = (self.pre_minutes, self.post_minutes,
                       self.uncertainty_sigma, self.min_depth_percent)
        if any(not isfinite(x) or x <= 0 for x in positive):
            raise ValueError("Days and sample interval must be positive")
        if any(not isfinite(x) or x < 0 for x in nonnegative):
            raise ValueError("Baselines, uncertainty and depth must be nonnegative")
        if not 0 <= self.min_depth_percent <= 100:
            raise ValueError("Invalid depth threshold")
        if not isfinite(self.max_vmag):
            raise ValueError("Invalid magnitude")
        if not -90 <= self.max_sun_alt_deg <= 90:
            raise ValueError("Invalid Sun altitude")
        if not 0 <= self.preferred_min_alt_deg <= 90:
            raise ValueError("Invalid preferred altitude")
        for value in (self.max_observation_hours,
                      self.max_timing_uncertainty_minutes):
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError("Optional limits must be positive")


@dataclass(frozen=True)
class CatalogueConfig:
    cache_path: Path
    max_age_hours: float = 24.0
    all_ephemerides: bool = False

    @property
    def active_cache_path(self) -> Path:
        if not self.all_ephemerides:
            return self.cache_path
        path = self.cache_path
        return path.with_name(f"{path.stem}.all{path.suffix}")

    def __post_init__(self) -> None:
        if not isfinite(self.max_age_hours) or self.max_age_hours < 0:
            raise ValueError("Invalid cache age")


@dataclass(frozen=True)
class Config:
    observatory: Observatory
    search: Search
    catalogue: CatalogueConfig
    timing: TimingPolicy = TimingPolicy()
    scoring: ScoringPolicy = ScoringPolicy()
    instrument: Instrument | None = None

    def __post_init__(self) -> None:
        if self.search.require_preferred_alt and (
            self.search.preferred_min_alt_deg > self.observatory.alt_max_deg
        ):
            raise ValueError("Preferred altitude exceeds physical maximum")


def load_config(path: Path) -> Config:
    with path.open("rb") as stream:
        raw = tomllib.load(stream)
    unknown = raw.keys() - {"observatory", "search", "catalogue", "timing", "scoring", "instrument"}
    if unknown:
        raise ValueError(f"Unknown configuration sections: {unknown}")
    cat = dict(raw.get("catalogue", {}))
    cache = Path(cat.pop("cache_path", ".cache/catalogue.csv")).expanduser()
    return Config(
        Observatory(**raw["observatory"]),
        Search(**raw.get("search", {})),
        CatalogueConfig(path.resolve().parent / cache, **cat),
        TimingPolicy(**raw.get("timing", {})),
        ScoringPolicy(**raw.get("scoring", {})),
        Instrument(**raw["instrument"]) if "instrument" in raw else None,
    )
