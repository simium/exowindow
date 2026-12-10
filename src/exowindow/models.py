"""Catalogue records and uncertainty calculations (no astronomy dependency)."""

from dataclasses import dataclass
from math import hypot, isfinite
import re


@dataclass(frozen=True)
class Errors:
    plus: float | None = None
    minus: float | None = None

    @property
    def conservative(self) -> float | None:
        if self.plus is None or self.minus is None:
            return None
        return max(abs(self.plus), abs(self.minus))


@dataclass(frozen=True)
class Planet:
    name: str
    hostname: str
    ra_deg: float
    dec_deg: float
    period_days: float
    epoch_bjd_tdb: float
    duration_hours: float
    depth_percent: float
    vmag: float
    period_error: Errors = Errors()
    epoch_error: Errors = Errors()
    duration_error: Errors = Errors()
    ttv: bool | None = None
    reference: str = ""
    default_solution: bool | None = None

    def timing_sigma_minutes(self, cycle: int) -> float | None:
        epoch = self.epoch_error.conservative
        period = self.period_error.conservative
        if epoch is None or period is None:
            return None
        return 1440.0 * hypot(epoch, cycle * period)

    def contact_sigma_minutes(self, cycle: int) -> float | None:
        timing = self.timing_sigma_minutes(cycle)
        duration = self.duration_error.conservative
        if timing is None or duration is None:
            return None
        return hypot(timing, 30.0 * duration)


def normalized_time_system(value: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", value.upper())


def number(row: dict[str, str], key: str) -> float | None:
    value = row.get(key)
    try:
        result = float(value)  # type: ignore[arg-type]
    except (ValueError, TypeError):
        return None
    return result if isfinite(result) else None


def parse_planet(row: dict[str, str]) -> Planet:
    if normalized_time_system(row.get("pl_tsystemref") or "") != "BJDTDB":
        raise ValueError("unsupported or ambiguous time system")
    values = {}
    for key in ("ra", "dec", "pl_orbper", "pl_tranmid", "pl_trandur",
                "pl_trandep", "sy_vmag"):
        value = number(row, key)
        if value is None:
            raise ValueError(f"missing {key}")
        values[key] = value
    for key in ("pl_orbper", "pl_tranmid", "pl_trandur", "pl_trandep"):
        if number(row, key + "lim") != 0:
            raise ValueError(f"{key} is a limit or has unknown limit status")
    p, d, t = (values[k] for k in ("pl_orbper", "pl_trandur", "pl_tranmid"))
    if not (p > 0 and 0 < d < 24 * p and 2_000_000 < t < 3_000_000):
        raise ValueError("invalid period, duration or full Julian date")
    if not (0 <= values["ra"] < 360 and -90 <= values["dec"] <= 90
            and 0 < values["pl_trandep"] <= 100):
        raise ValueError("invalid coordinates or depth")

    def errors(key: str) -> Errors:
        return Errors(number(row, key + "err1"), number(row, key + "err2"))

    name = (row.get("pl_name") or "").strip()
    if not name:
        raise ValueError("missing name")
    flag = number(row, "ttv_flag")
    return Planet(name, row.get("hostname") or "", values["ra"],
                  values["dec"], p, t, d, values["pl_trandep"],
                  values["sy_vmag"], errors("pl_orbper"),
                  errors("pl_tranmid"), errors("pl_trandur"),
                  None if flag not in (0, 1) else flag == 1,
                  row.get("pl_refname") or "",
                  None if number(row, "default_flag") not in (0, 1)
                  else number(row, "default_flag") == 1)
