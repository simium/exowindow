"""Conservative comparison candidates and observation preparation.

Gaia positions use a linear proper-motion approximation from J2016.0.
No photometric stability, detector orientation, or hardware control is assumed.
"""

from dataclasses import asdict
from hashlib import sha256
from html import escape
from math import atan, degrees, hypot, pi, tan
from pathlib import Path
from typing import Any
import json
import logging
import re

import numpy as np
import requests

from .gaia import Field, Star, load_field
from .instrument import Instrument

LOG = logging.getLogger(__name__)

CHECKLIST = (
    "Cross-check nominal contacts and timing risk with Swarthmore.",
    "Verify target identity and field against a plate-solved test FITS.",
    "Check actual sensor crop, orientation, gain, exposure, filters and raw FITS saving.",
    "Check target and comparison apertures for saturation, blends and adequate counts.",
    "Confirm stable comparisons from measured light curves; Gaia is only a shortlist.",
    "Synchronize the acquisition clock and verify FITS UTC timestamps and exposure metadata.",
    "Ensure tracking, power, storage and weather permit uninterrupted baselines.",
    "Retain individual unprocessed FITS, including calibration data where available.",
    "Check field rotation, drift and usable common footprint across the whole session.",
)


def offsets(stars: tuple[Star, ...], ra: float, dec: float,
            year: float) -> tuple[np.ndarray, np.ndarray]:
    """Gnomonic east/north tangent coordinates, in arcminutes (plane units).

    Linear proper motion in the native tangent basis is used when both
    components exist; missing motion means no propagation, not zero motion.
    """
    r = np.deg2rad([s.ra for s in stars])
    d = np.deg2rad([s.dec for s in stars])
    v = np.stack((np.cos(d)*np.cos(r), np.cos(d)*np.sin(r), np.sin(d)), axis=1)
    east = np.stack((-np.sin(r), np.cos(r), np.zeros_like(r)), axis=1)
    north = np.stack((-np.sin(d)*np.cos(r), -np.sin(d)*np.sin(r), np.cos(d)), axis=1)
    scale = np.deg2rad((year - 2016.) / 3600000.)
    pm = np.array([(s.pmra, s.pmdec) if s.pmra is not None and s.pmdec is not None
                   else (0., 0.) for s in stars], dtype=float).reshape(-1, 2)
    v += scale * (east * pm[:, :1] + north * pm[:, 1:])
    a, b = np.deg2rad([ra, dec])
    center = np.array([np.cos(b)*np.cos(a), np.cos(b)*np.sin(a), np.sin(b)])
    ex = np.array([-np.sin(a), np.cos(a), 0.])
    ny = np.array([-np.sin(b)*np.cos(a), -np.sin(b)*np.sin(a), np.cos(b)])
    denom = v @ center
    with np.errstate(divide="ignore", invalid="ignore"):
        return (np.where(denom > 0, np.rad2deg(v @ ex / denom)*60, np.nan),
                np.where(denom > 0, np.rad2deg(v @ ny / denom)*60, np.nan))


def rotation_span(altitude, azimuth, latitude: float) -> float | None:
    """Unwrapped parallactic-angle span, not measured camera rotation."""
    alt, az, lat = np.deg2rad(altitude), np.deg2rad(azimuth), np.deg2rad(latitude)
    if np.any(np.rad2deg(alt) >= 89.5):
        return None  # near zenith the angle is ill-conditioned
    q = np.arctan2(-np.cos(lat)*np.sin(az),
                   np.sin(lat)*np.cos(alt)-np.cos(lat)*np.sin(alt)*np.cos(az))
    return float(np.rad2deg(np.ptp(np.unwrap(q))))


def _star_info(star: Star, x: float, y: float) -> dict:
    return {**asdict(star), "east_arcmin": float(x), "north_arcmin": float(y)}


def assess_field(field: Field, ra: float, dec: float, year: float,
                 profile: Instrument, target_id: str | None = None) -> dict:
    stars = field.stars
    x, y = offsets(stars, ra, dec, year)
    rad = np.hypot(x, y)
    separation = np.rad2deg(np.arctan(np.deg2rad(rad/60))) * 3600
    safe_plane = degrees(tan(np.deg2rad(profile.safe_radius_arcmin/60)))*60
    result: dict[str, Any] = {
        "gaia_status": "available", "gaia_snapshot": field.downloaded_at,
        "gaia_provider": field.provider,
        "gaia_sources": len(stars), "position_epoch_jyear": year,
        "target_match": None, "target_neighbors": [], "target_neighbor_g_flux_ratio": None,
        "comparisons": [], "chart_stars": [],
        "warnings": [],
    }
    warnings = result["warnings"]
    if profile.gaia_field == "comparison":
        warnings.append("Comparison-field catalogue only: detector corners outside the queried cone are not surveyed.")
    if field.provider.startswith("Manual"):
        warnings.append("Manually imported field: retrieval completeness and query origin are user-attested, not independently verified.")
    # Show the brightest 2000 chart sources (not a complete image).
    visible = np.flatnonzero(np.isfinite(rad) & (rad <= degrees(
        tan(np.deg2rad(profile.query_radius_deg)))*60))
    indices = sorted(visible, key=lambda i: (stars[i].g, stars[i].source_id))[:2000]
    result["chart_stars"] = [_star_info(stars[i], x[i], y[i]) for i in indices]
    if len(visible) > len(indices):
        warnings.append("Finding chart displays only the brightest 2000 catalogue sources.")
    if target_id is not None:
        matches = [i for i, s in enumerate(stars)
                   if s.source_id == target_id and separation[i] <= profile.match_radius_arcsec]
    else:
        matches = list(np.flatnonzero(separation <= profile.match_radius_arcsec))
    matches.sort(key=lambda i: separation[i])
    # Require explicit disambiguation when more than one object is comparably near.
    ambiguous = (len(matches) > 1 and
                 separation[matches[1]] <= max(2*separation[matches[0]],
                                                separation[matches[0]] + 1))
    if not matches or ambiguous:
        warnings.append("No unambiguous Gaia target match; verify identity or specify --gaia-target-id.")
        return result
    ti = matches[0]
    target = stars[ti]
    result["target_match"] = {**_star_info(target, x[ti], y[ti]),
                              "offset_arcsec": float(separation[ti])}
    if target.pmra is None or target.pmdec is None:
        warnings.append("Target proper motion unavailable; Gaia position was not propagated.")
    if target.color is None:
        warnings.append("Target Gaia BP-RP unavailable; colour similarity cannot be assessed.")
    mags = np.asarray([s.g for s in stars])
    crowd_radius = profile.crowding_arcsec / 60
    def crowded(i):
        distances = np.hypot(x - x[i], y - y[i])
        return bool(np.any((distances < crowd_radius)
                           & (np.arange(len(stars)) != i)
                           & (mags <= stars[i].g + profile.blend_delta_g)))
    # Report every catalogued neighbour within the diagnostic radius, even
    # if too faint to trip the comparison-star rejection threshold.
    target_dist = np.hypot(x - x[ti], y - y[ti])
    nearby = np.flatnonzero((target_dist < crowd_radius)
                            & (np.arange(len(stars)) != ti))
    for i in sorted(nearby, key=lambda j: target_dist[j]):
        flux_ratio = 10.0 ** (-0.4 * (stars[i].g - target.g))
        result["target_neighbors"].append({
            **_star_info(stars[i], x[i], y[i]),
            "separation_arcsec": float(target_dist[i] * 60),
            "delta_g": stars[i].g - target.g,
            "g_flux_ratio": flux_ratio,
            "separation_nominal_pixels": float(target_dist[i] * 60 / profile.plate_scale_arcsec),
        })
    result["target_neighbor_g_flux_ratio"] = sum(
        item["g_flux_ratio"] for item in result["target_neighbors"])
    if len(nearby):
        warnings.append("Gaia resolves nearby target neighbours: inspect target aperture and dilution. "
                        "G-band flux ratios are illustrative, not a Seestar passband correction.")
    if crowded(ti):
        warnings.append("At least one target neighbour meets the configured bright-blend threshold.")
    if target.g + profile.blend_delta_g > profile.catalogue_faint_g:
        warnings.append("Target crowding check is limited by the Gaia magnitude cutoff.")
    if target_id is not None:
        warnings.append("Target Gaia ID was manually selected; verify identity on an image.")
    ranks = []
    for i, star in enumerate(stars):
        if i == ti or not np.isfinite(rad[i]) or rad[i] > safe_plane:
            continue
        if separation[i] < profile.crowding_arcsec:
            continue
        dg = abs(star.g - target.g)
        if dg > profile.max_delta_g or star.g + profile.blend_delta_g > profile.catalogue_faint_g:
            continue
        if (star.ruwe is None or not 0 < star.ruwe <= profile.max_ruwe
                or star.variability != "NOT_AVAILABLE" or star.duplicated is not False
                or star.pmra is None or star.pmdec is None or star.color is None):
            continue
        dc = None if target.color is None else abs(star.color - target.color)
        if dc is not None and dc > profile.max_delta_color:
            continue
        if crowded(i):
            continue
        # Similar brightness and colour, then distance from the center/edge.
        brightness = 1 - dg/profile.max_delta_g
        color = 0.5 if dc is None else 1 - dc/profile.max_delta_color
        center = 1 - rad[i]/safe_plane
        score = 100*(0.50*brightness + 0.35*color + 0.15*center)
        ranks.append({**_star_info(star, x[i], y[i]), "score": float(score),
                      "delta_g": dg, "delta_color": dc})
    ranks.sort(key=lambda r: (-r["score"], r["source_id"]))
    for i, item in enumerate(ranks[:profile.max_comparisons], 1):
        result["comparisons"].append({"label": f"C{i}", **item})
    if len(result["comparisons"]) < 3:
        warnings.append("Fewer than three comparison candidates passed the conservative filters.")
    warnings.append("Gaia NOT_AVAILABLE is not proof of constant brightness; inspect individual FITS.")
    warnings.append("Crowding only considers Gaia sources above the configured magnitude cutoff.")
    return result


def prepare(candidates, config, *, refresh: bool = False,
            target_id: str | None = None) -> list[dict]:
    import astropy.units as u
    profile = config.instrument
    if profile is None:
        raise ValueError("Observation preparation requires [instrument] or --instrument seestar-s30-pro")
    directory = config.catalogue.cache_path.parent / "gaia"
    results = []
    fields = {}
    for c in candidates:
        event, vis = c.transit, c.visibility
        p = event.planet
        key = (p.ra_deg, p.dec_deg)
        if key not in fields:
            try:
                fields[key] = load_field(directory, *key, profile, refresh=refresh)
            except (OSError, ValueError, RuntimeError, TypeError, KeyError,
                    requests.RequestException) as exc:
                LOG.warning("Gaia field unavailable for %s: %s", p.name, exc)
                fields[key] = None
        field = fields[key]
        year = float(event.mid.tt.jyear)
        if field is None:
            data = {"gaia_status": "unavailable", "gaia_snapshot": None, "gaia_provider": None,
                    "gaia_sources": 0, "position_epoch_jyear": year,
                    "target_match": None, "target_neighbors": [], "target_neighbor_g_flux_ratio": None,
                    "comparisons": [], "chart_stars": [],
                    "warnings": ["No usable Gaia field cache. Use --gaia-refresh online or --gaia-query and --gaia-import offline."]}
        else:
            data = assess_field(field, *key, year, profile, target_id)
        span = rotation_span(vis.altitude, vis.azimuth, config.observatory.latitude_deg)
        data.update({
            "planet": p.name, "cycle": event.cycle, "mid_utc": event.mid.utc.isot + "Z",
            "instrument": asdict(profile), "fov_width_deg": profile.fov_width_deg,
            "fov_height_deg": profile.fov_height_deg, "plate_scale_arcsec": profile.plate_scale_arcsec,
            "safe_radius_arcmin": profile.safe_radius_arcmin,
            "gaia_field": profile.gaia_field, "gaia_query_radius_deg": profile.query_radius_deg,
            "parallactic_angle_span_deg": span,
            "acquisition": profile.acquisition(float((vis.end - vis.start).to_value(u.s))),
            "checklist": list(CHECKLIST),
        })
        data["warnings"].append("Nominal full-frame geometry and acquisition estimates; verify real FITS headers.")
        if span is None:
            data["warnings"].append("Near zenith: parallactic rotation is ill-conditioned.")
        if vis.status != "complete" or c.timing.status != "compared":
            data["warnings"].append("Observation coverage or timing needs additional manual review.")
        results.append(data)
    return results


def finding_svg(data: dict) -> str:
    """North-up, east-left catalogue chart; detector PA is illustrative."""
    profile = Instrument(**data["instrument"])
    # Use tangent-plane coordinates for the drawn rectangle and circle.
    half_w = degrees(profile.half_width)*60
    half_h = degrees(profile.half_height)*60
    safe = degrees(tan(np.deg2rad(profile.safe_radius_arcmin/60)))*60
    surveyed = degrees(tan(np.deg2rad(profile.query_radius_deg)))*60
    extent = max(half_w, half_h) * 1.12
    scale = 275/extent
    cx, cy = 320, 320
    def position(s):
        return cx-s["east_arcmin"]*scale, cy-s["north_arcmin"]*scale
    marks = []
    coverage = (f'<circle cx="{cx}" cy="{cy}" r="{surveyed*scale:.2f}" fill="none" '
                'stroke="#64748b" stroke-dasharray="3 4" stroke-width="1.5"/>'
                if profile.gaia_field == "comparison" else "")
    for s in data["chart_stars"]:
        x, y = position(s)
        if 35 <= x <= 605 and 35 <= y <= 605:
            radius = float(np.clip(0.55+(profile.catalogue_faint_g-s["g"])*0.23, 0.55, 3.0))
            marks.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius:.2f}" fill="#8694a4" opacity="0.62"/>')
    # Reserve the target and comparison markers, then place labels without
    # overlap where practical. White text halos separate labels from stars.
    points = [position(s) for s in data["comparisons"]]
    occupied = [(x-9, y-9, x+9, y+9) for x, y in points + [(cx, cy)]]
    def intersects(a, b):
        return a[0] < b[2] and a[2] > b[0] and a[1] < b[3] and a[3] > b[1]
    for s, (x, y) in zip(data["comparisons"], points, strict=True):
        label = escape(s["label"])
        width = 8 * len(label) + 4
        options = [(x+10,y-9), (x+10,y+17), (x-width-10,y-9),
                   (x-width-10,y+17), (x+17,y+4), (x-width-17,y+4),
                   (x+18,y-25), (x-width-18,y+28)]
        for lx, ly in options:
            rect = (lx-2, ly-13, lx+width, ly+3)
            if (rect[0] >= 22 and rect[2] <= 618 and rect[1] >= 40
                    and rect[3] <= 600 and not any(intersects(rect, o) for o in occupied)):
                break
        occupied.append((lx-2, ly-13, lx+width, ly+3))
        marks.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="white" fill-opacity="0.7" stroke="#146b53" stroke-width="2"/>'
                     f'<path d="M{x:.2f} {y:.2f} L{lx+width/2:.2f} {ly-5:.2f}" stroke="#146b53" stroke-width="0.65" opacity="0.7"/>'
                     f'<rect x="{lx-2:.2f}" y="{ly-13:.2f}" width="{width+2:.2f}" height="16" '
                     'rx="2" fill="white" fill-opacity="0.94"/>'
                     f'<text x="{lx:.2f}" y="{ly:.2f}" fill="#146b53" '
                     f'font-weight="bold" font-size="12">{label}</text>')
    target = data["target_match"]
    if target:
        x, y = position(target)
        marks.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="9" fill="none" stroke="#c04b27" stroke-width="2"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 680" role="img" '
            f'aria-label="Gaia finding chart, north up and east left">'
            '<rect width="640" height="680" fill="white"/>'
            '<g font-family="sans-serif" fill="#17243a">'
            f'<rect x="{cx-half_w*scale:.2f}" y="{cy-half_h*scale:.2f}" '
            f'width="{2*half_w*scale:.2f}" height="{2*half_h*scale:.2f}" '
            'fill="#eaf1f7" stroke="#23669d" stroke-width="2"/>'
            f'<circle cx="{cx}" cy="{cy}" r="{safe*scale:.2f}" fill="none" '
            'stroke="#146b53" stroke-dasharray="6 4" stroke-width="2"/>'
            + coverage + "".join(marks) +
            '<path d="M310 320h20 M320 310v20" stroke="#c04b27" stroke-width="2"/>'
            '<text x="320" y="24" text-anchor="middle" font-size="14">N</text>'
            '<text x="16" y="325" font-size="14">E</text>'
            '<text x="610" y="325" font-size="14">W</text>'
            '<text x="320" y="625" text-anchor="middle" font-size="14">S</text>'
            '<text x="320" y="648" text-anchor="middle" font-size="12">Blue: detector PA=0° · green: safe circle · grey: catalogue boundary</text>'
            '<text x="320" y="666" text-anchor="middle" font-size="12">Red: pointing center / target · green: candidate comparisons</text>'
            '</g></svg>')


def export_preparation(data: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def export_finding_charts(data: list[dict], directory: Path) -> int:
    count = 0
    for item in data:
        if item["gaia_status"] != "available":
            continue
        slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", item["planet"]).strip("-_")[:64] or "target"
        key = sha256((item["planet"] + item["mid_utc"]).encode()).hexdigest()[:12]
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f"{slug}-{key}.svg").write_text(finding_svg(item), encoding="utf-8")
        count += 1
    return count
