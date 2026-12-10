"""Machine-readable exports and compact terminal output."""

import csv
from datetime import timezone
import json
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from astropy.time import Time
import astropy.units as u
import numpy as np

from .config import Config
from .ephemeris import target_coord
from .planner import Candidate
from .quality import COMPONENTS


def iso(time: Time, zone: ZoneInfo | timezone) -> str:
    return time.utc.to_datetime(timezone=zone).isoformat(timespec="seconds")


def record(candidate: Candidate, config: Config) -> dict[str, Any]:
    event, vis = candidate.transit, candidate.visibility
    p = event.planet
    zone = ZoneInfo(config.observatory.timezone)
    coord = target_coord(p)
    result: dict[str, Any] = {
        "planet": p.name, "host": p.hostname, "status": vis.status,
        "ra_deg": p.ra_deg, "dec_deg": p.dec_deg,
        "ra_hms": coord.ra.to_string(unit=u.hourangle, sep=":", precision=2,
                                     pad=True),
        "dec_dms": coord.dec.to_string(unit=u.deg, sep=":", precision=1,
                                       alwayssign=True, pad=True),
        "vmag": p.vmag, "depth_percent": p.depth_percent,
        "duration_hours": p.duration_hours, "cycle": event.cycle,
        "mid_bjd_tdb": round(float(event.mid_bjd.jd), 9),
        "epoch_bjd_tdb": p.epoch_bjd_tdb, "period_days": p.period_days,
        "epoch_offset_days": round(float(event.mid_bjd.jd - p.epoch_bjd_tdb), 3),
        "timing_sigma_minutes": event.timing_sigma_minutes,
        "contact_sigma_minutes": event.contact_sigma_minutes,
        "padding_minutes": vis.padding_minutes,
        "min_alt_deg": round(float(np.min(vis.altitude)), 3),
        "max_alt_deg": round(float(np.max(vis.altitude)), 3),
        "max_sun_alt_deg": round(float(np.max(vis.sun_altitude)), 3),
        "preferred_alt_all_samples": bool(np.all(
            vis.altitude >= config.search.preferred_min_alt_deg)),
        "valid_sample_fraction": float(np.mean(vis.valid)),
        "ttv": p.ttv, "reference": p.reference,
        "default_solution": p.default_solution,
    }
    quality = candidate.quality
    finite_airmass = quality.airmass[np.isfinite(quality.airmass)]
    moon_up = quality.moon_altitude > 0
    result.update({
        "airmass_min": float(np.min(finite_airmass)) if finite_airmass.size else None,
        "airmass_max": float(np.max(finite_airmass)) if finite_airmass.size else None,
        "airmass_change": float(np.ptp(finite_airmass)) if finite_airmass.size else None,
        "moon_alt_min_deg": float(np.min(quality.moon_altitude)),
        "moon_alt_max_deg": float(np.max(quality.moon_altitude)),
        "moon_separation_min_deg": float(np.min(quality.moon_separation)),
        "moon_up_separation_min_deg": (
            float(np.min(quality.moon_separation[moon_up])) if np.any(moon_up) else None),
        "moon_illumination_max_fraction": float(np.max(quality.moon_illumination)),
        "moon_interference_max": float(np.max(quality.moon_interference)),
        "moon_separation_ok": quality.moon_separation_ok,
        "usable_time_fraction": quality.coverage,
        "score": quality.score,
    })
    for name, value in zip(COMPONENTS, quality.components, strict=True):
        result["score_" + name] = value
    timing = candidate.timing
    result.update({
        "timing_status": timing.status, "timing_reason": timing.reason,
        "exoclock_delta_minutes": timing.delta_minutes,
        "exoclock_oc_minutes": timing.oc_minutes,
        "exoclock_epoch_bjd_tdb": timing.external_epoch,
        "exoclock_period_days": timing.external_period,
        "exoclock_priority": timing.external_priority,
        "exoclock_snapshot_utc": timing.snapshot_utc,
        "epoch_sigma_days": p.epoch_error.conservative,
        "period_sigma_days": p.period_error.conservative,
        "duration_sigma_hours": p.duration_error.conservative,
    })
    for label, time in (("start", vis.start), ("ingress", event.ingress),
                        ("mid", event.mid), ("egress", event.egress),
                        ("end", vis.end)):
        result[label + "_utc"] = iso(time, timezone.utc)
        result[label + "_local"] = iso(time, zone)
    return result


def print_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        print("No events match the current constraints.")
        return
    print(f"{'Planet':22} {'Status':13} {'Start local (offset)':25} {'End local (offset)':25} "
          f"{'V':>5} {'Depth%':>7} {'Alt min':>7} {'σ min':>7} {'Timing':>10} {'X max':>6} {'Moon°':>6} {'Score':>6}")
    for row in rows:
        uncertainty = row["timing_sigma_minutes"]
        sigma = "?" if uncertainty is None else f"{uncertainty:.1f}"
        x = row["airmass_max"]
        moon = row["moon_up_separation_min_deg"]
        x_text = "?" if x is None else f"{x:.2f}"
        moon_text = "down" if moon is None else f"{moon:.1f}"
        print(f"{row['planet']:22} {row['status']:13} "
              f"{row['start_local']:25} {row['end_local']:25} "
              f"{row['vmag']:5.1f} {row['depth_percent']:7.2f} "
              f"{row['min_alt_deg']:7.1f} {sigma:>7} {row['timing_status']:>10} "
              f"{x_text:>6} {moon_text:>6} {row['score']:6.1f}")


RECORD_COLUMNS = [
    "planet", "host", "status", "ra_deg", "dec_deg", "ra_hms", "dec_dms",
    "vmag", "depth_percent", "duration_hours", "cycle", "mid_bjd_tdb",
    "epoch_bjd_tdb", "period_days", "epoch_offset_days", "timing_sigma_minutes",
    "contact_sigma_minutes", "padding_minutes", "min_alt_deg", "max_alt_deg",
    "max_sun_alt_deg", "preferred_alt_all_samples", "valid_sample_fraction",
    "ttv", "reference", "default_solution", "start_utc", "start_local", "ingress_utc",
    "ingress_local", "mid_utc", "mid_local", "egress_utc", "egress_local",
    "end_utc", "end_local",
    "timing_status", "timing_reason", "exoclock_delta_minutes",
    "exoclock_oc_minutes", "exoclock_epoch_bjd_tdb", "exoclock_period_days",
    "exoclock_priority", "exoclock_snapshot_utc", "epoch_sigma_days",
    "period_sigma_days", "duration_sigma_hours",
    "airmass_min", "airmass_max", "airmass_change",
    "moon_alt_min_deg", "moon_alt_max_deg", "moon_separation_min_deg",
    "moon_up_separation_min_deg", "moon_illumination_max_fraction",
    "moon_interference_max", "moon_separation_ok", "usable_time_fraction",
    "score", *("score_" + name for name in COMPONENTS),
]


def export(rows: list[dict[str, Any]], path: Path, kind: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as out:
        if kind == "json":
            json.dump(rows, out, indent=2, allow_nan=False)
            out.write("\n")
        elif kind == "csv":
            if rows:
                writer = csv.DictWriter(out, fieldnames=RECORD_COLUMNS)
                writer.writeheader()
                writer.writerows(rows)
            else:
                writer = csv.DictWriter(out, fieldnames=RECORD_COLUMNS)
                writer.writeheader()
        else:
            raise ValueError(f"Unsupported export kind: {kind}")


def export_samples(candidates: list[Candidate], path: Path,
                   config: Config) -> None:
    """Export every evaluated sample for inspection and future plotting."""
    path.parent.mkdir(parents=True, exist_ok=True)
    zone = ZoneInfo(config.observatory.timezone)
    fields = ["planet", "cycle", "utc", "local", "alt_deg", "az_deg",
              "sun_alt_deg", "valid", "in_transit", "airmass",
              "moon_alt_deg", "moon_separation_deg", "moon_illumination_fraction",
              "moon_interference"]
    with path.open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(fields)
        for candidate in candidates:
            event, vis = candidate.transit, candidate.visibility
            q = candidate.quality
            for time, alt, az, sun, valid, inside, x, ma, ms, mi, mp in zip(
                    vis.times, vis.altitude, vis.azimuth, vis.sun_altitude,
                    vis.valid, vis.transit_mask, q.airmass, q.moon_altitude,
                    q.moon_separation, q.moon_illumination, q.moon_interference,
                    strict=True):
                writer.writerow([event.planet.name, event.cycle,
                                 iso(time, timezone.utc), iso(time, zone),
                                 f"{alt:.5f}", f"{az:.5f}", f"{sun:.5f}",
                                 int(valid), int(inside),
                                 f"{x:.5f}" if np.isfinite(x) else "",
                                 f"{ma:.5f}", f"{ms:.5f}", f"{mi:.6f}", f"{mp:.6f}"])
