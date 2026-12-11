"""Short observing sessions independent of predicted transit contacts.

Only cached usable NASA host records are considered. No transit is asserted
(or excluded) during a practice session.
"""

from dataclasses import asdict
from datetime import datetime, timezone
import json
from math import ceil, floor, isfinite
from zoneinfo import ZoneInfo
import logging

import astropy.units as u
from astropy.coordinates import AltAz, get_body, get_sun
from astropy.time import Time, TimeDelta
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
import requests

from .config import Config
from .ephemeris import target_coord
from .models import Planet
from .quality import airmass, illuminated_fraction, moon_penalty
from .visibility import azimuth_mask, earth_location

LOG = logging.getLogger(__name__)


def practice_iso(time: Time, zone) -> str:
    return time.utc.to_datetime(timezone=zone).isoformat()


def session_grid(start: Time, hours: float, minutes: float, step: float):
    """Grid windows have exact requested duration and maximum sample spacing."""
    if not (isfinite(hours) and isfinite(minutes) and isfinite(step)
            and 0 < hours <= 24 and 1 <= minutes <= hours*60
            and 5 <= step):
        raise ValueError("Practice requires 0 < hours <= 24, 1 <= minutes <= hours*60 and sample_seconds >= 5")
    duration = minutes * 60
    intervals = ceil(duration / min(step, 60.))
    spacing = duration / intervals
    count = floor(hours * 3600 / spacing + 1e-10)
    times = start + TimeDelta(np.arange(count+1) * spacing, format="sec")
    return times, intervals + 1


def unique_hosts(planets: list[Planet]) -> list[Planet]:
    """Prefer a default catalogue solution; retain one representative per host."""
    hosts = {}
    for p in sorted(planets, key=lambda p: (
            p.default_solution is not True, p.name, p.vmag,
            p.ra_deg, p.dec_deg, p.reference)):
        hosts.setdefault((p.hostname or p.name).casefold(), p)
    return list(hosts.values())


def best_window(valid, x, moon, size: int, brightness: float):
    """Rank complete windows only; earliest grid start wins ties."""
    ok = sliding_window_view(valid & np.isfinite(x), size).all(axis=1)
    if not ok.any():
        return None
    indices = np.flatnonzero(ok)
    a = sliding_window_view(x, size)[indices]
    m = sliding_window_view(moon, size)[indices]
    atmosphere = .7 / a.max(axis=1) + .3 / (1 + np.ptp(a, axis=1))
    lunar = 1 - m.max(axis=1)
    scores = 100 * (.45 * brightness + .35 * atmosphere + .20 * lunar)
    j = int(np.argmax(scores))
    return int(indices[j]), float(scores[j])


def plan_practice(planets: list[Planet], start: Time, config: Config,
                  hours: float = 12., minutes: float = 30.,
                  limit: int = 10) -> list[dict]:
    """Return one best complete sampled session per host, ranked by quality."""
    if not 1 <= limit <= 100:
        raise ValueError("Practice limit must be between 1 and 100")
    times, size = session_grid(start, hours, minutes, config.search.sample_seconds)
    obs, search, policy = config.observatory, config.search, config.scoring
    site = earth_location(obs)
    zone = ZoneInfo(obs.timezone)
    frame = AltAz(obstime=times, location=site, pressure=0*u.hPa)
    sun_alt = get_sun(times).transform_to(frame).alt.deg
    dark = sun_alt <= search.max_sun_alt_deg
    if not sliding_window_view(dark, size).all(axis=1).any():
        return []
    moon = get_body("moon", times, location=site, ephemeris="builtin")
    sun = get_body("sun", times, location=site, ephemeris="builtin")
    moon_horizontal = moon.transform_to(frame)
    moon_alt = moon_horizontal.alt.deg
    illum = illuminated_fraction(sun.separation(moon).rad,
                                  sun.distance.to_value(u.au),
                                  moon.distance.to_value(u.au))
    minimum = max(obs.alt_min_deg, search.preferred_min_alt_deg
                  if search.require_preferred_alt else obs.alt_min_deg)
    rows = []
    eligible = [p for p in planets if p.vmag <= search.max_vmag]
    for p in unique_hosts(eligible):
        coord = target_coord(p)
        target = coord.transform_to(frame)
        alt, az = target.alt.deg, target.az.deg
        valid = (dark & (alt > 0) & (alt >= minimum) & (alt <= obs.alt_max_deg)
                 & azimuth_mask(az, obs.az_min_deg, obs.az_max_deg))
        if not sliding_window_view(valid, size).all(axis=1).any():
            continue
        sep = target.separation(moon_horizontal).deg
        if policy.require_moon_separation:
            valid &= (moon_alt <= 0) | (sep >= policy.preferred_moon_separation_deg)
        x = airmass(alt)
        penalty = moon_penalty(moon_alt, sep, illum, policy.preferred_moon_separation_deg)
        brightness = float(np.clip((policy.faint_vmag-p.vmag) /
                           (policy.faint_vmag-policy.bright_vmag), 0, 1))
        best = best_window(valid, x, penalty, size, brightness)
        if best is None:
            continue
        i, score = best
        sl = slice(i, i+size)
        a, b = times[i], times[i+size-1]
        mid = a + (b-a)/2
        up = moon_alt[sl] > 0
        row = {
            "mode": "practice", "host": p.hostname or p.name, "planet": p.name,
            "ra_deg": p.ra_deg, "dec_deg": p.dec_deg,
            "ra_hms": coord.ra.to_string(unit=u.hourangle, sep=":", precision=2, pad=True),
            "dec_dms": coord.dec.to_string(unit=u.deg, sep=":", precision=1,
                                           alwayssign=True, pad=True),
            "vmag": p.vmag, "start_utc": practice_iso(a, timezone.utc),
            "end_utc": practice_iso(b, timezone.utc), "mid_utc": practice_iso(mid, timezone.utc),
            "start_local": practice_iso(a, zone), "end_local": practice_iso(b, zone),
            "duration_minutes": minutes, "min_alt_deg": float(alt[sl].min()),
            "max_alt_deg": float(alt[sl].max()), "max_sun_alt_deg": float(sun_alt[sl].max()),
            "airmass_max": float(x[sl].max()), "airmass_change": float(np.ptp(x[sl])),
            "moon_up_separation_min_deg": float(sep[sl][up].min()) if up.any() else None,
            "moon_interference_max": float(penalty[sl].max()),
            "score_brightness": brightness,
            "score_airmass": float(.7/x[sl].max()+.3/(1+np.ptp(x[sl]))),
            "score_moon": float(1-penalty[sl].max()), "score": score,
            "sample_seconds": float((times[1]-times[0]).to_value(u.s)),
        }
        rows.append(row)
    rows.sort(key=lambda r: (-r["score"], r["start_utc"], r["host"]))
    return rows[:limit]


def prepare_practice(rows: list[dict], config: Config) -> list[dict]:
    """Inspect only shortlisted cached Gaia fields; never download implicitly."""
    from .gaia import load_field
    from .preparation import assess_field, CHECKLIST, rotation_span

    profile = config.instrument
    if profile is None:
        raise ValueError("Practice preparation requires an instrument profile")
    directory = config.catalogue.cache_path.parent / "gaia"
    results = []
    for row in rows:
        midpoint = Time(datetime.fromisoformat(row["mid_utc"]), scale="utc")
        year = float(midpoint.tt.jyear)
        try:
            field = load_field(directory, row["ra_deg"], row["dec_deg"], profile)
            data = assess_field(field, row["ra_deg"], row["dec_deg"], year, profile)
        except (OSError, ValueError, RuntimeError, TypeError, KeyError,
                requests.RequestException) as exc:
            LOG.warning("Practice Gaia field unavailable for %s: %s", row["host"], exc)
            data = {"gaia_status": "unavailable", "gaia_sources": 0,
                    "gaia_snapshot": None, "gaia_provider": None,
                    "position_epoch_jyear": year, "target_match": None,
                    "target_neighbors": [], "target_neighbor_g_flux_ratio": None,
                    "comparisons": [], "chart_stars": [],
                    "warnings": ["No usable Gaia field cache; export ADQL and import explicitly."]}
        # Reconstruct the session grid using the exact sample count.
        a = Time(datetime.fromisoformat(row["start_utc"]), scale="utc")
        n = round(row["duration_minutes"]*60 / row["sample_seconds"])
        times = a + TimeDelta(np.linspace(0, row["duration_minutes"]*60, n+1), format="sec")
        from astropy.coordinates import SkyCoord
        target = SkyCoord(row["ra_deg"]*u.deg, row["dec_deg"]*u.deg)
        horizontal = target.transform_to(AltAz(obstime=times,
            location=earth_location(config.observatory), pressure=0*u.hPa))
        data.update({
            "mode": "practice", "planet": row["planet"], "host": row["host"],
            "mid_utc": row["mid_utc"], "start_utc": row["start_utc"], "end_utc": row["end_utc"],
            "instrument": asdict(profile), "fov_width_deg": profile.fov_width_deg,
            "fov_height_deg": profile.fov_height_deg, "plate_scale_arcsec": profile.plate_scale_arcsec,
            "safe_radius_arcmin": profile.safe_radius_arcmin,
            "gaia_field": profile.gaia_field, "gaia_query_radius_deg": profile.query_radius_deg,
            "parallactic_angle_span_deg": rotation_span(horizontal.alt.deg,
                horizontal.az.deg, config.observatory.latitude_deg),
            "acquisition": profile.acquisition(row["duration_minutes"]*60),
            "checklist": list(CHECKLIST[1:]),
        })
        data["warnings"].append("Practice session, not a transit prediction. Nominal instrument estimates; verify real FITS.")
        results.append(data)
    return results


def run(args, planets, config: Config, start: Time) -> int:
    from .gaia import query, import_field
    from .instrument import Instrument
    from .preparation import export_preparation, export_finding_charts
    from dataclasses import replace

    if args.target:
        term = args.target.casefold()
        planets = [p for p in planets if term in p.name.casefold() or term in p.hostname.casefold()]
    requested = args.prepare or args.prep_json or args.finding_charts or args.gaia_query or args.gaia_import
    if bool(args.gaia_import) != bool(args.gaia_import_query):
        raise ValueError("--gaia-import and --gaia-import-query must be used together")
    if args.instrument:
        config = replace(config, instrument=Instrument())
    if requested and config.instrument is None:
        raise ValueError("Select --instrument seestar-s30-pro or configure [instrument]")
    rows = plan_practice(planets, start, config, args.hours, args.minutes, args.limit)
    print("Practice sessions only; no transit prediction.")
    print(f"{'Host':24} {'Start local':25} {'End local':25} {'V':>5} {'Alt min':>7} {'Score':>7}")
    for r in rows:
        print(f"{r['host']:24} {r['start_local']:25} {r['end_local']:25} "
              f"{r['vmag']:5.1f} {r['min_alt_deg']:7.1f} {r['score']:7.1f}")
    LOG.info("Found %d ranked practice sessions (limit %d)", len(rows), args.limit)
    if args.gaia_query or args.gaia_import:
        if not args.target or len(rows) != 1:
            raise ValueError("Practice Gaia query/import requires --target and exactly one selected session")
        r = rows[0]
        if args.gaia_query:
            args.gaia_query.parent.mkdir(parents=True, exist_ok=True)
            args.gaia_query.write_text(query(r["ra_deg"], r["dec_deg"], config.instrument)+"\n", encoding="utf-8")
        else:
            import_field(config.catalogue.cache_path.parent/"gaia", r["ra_deg"],
                         r["dec_deg"], config.instrument, args.gaia_import, args.gaia_import_query)
    if requested:
        prep = prepare_practice(rows, config)
        for r, data in zip(rows, prep, strict=True):
            LOG.info("Practice %s: Gaia %s, %d comparisons, %d frames, %.2f GiB reserved",
                     r["host"], data["gaia_status"], len(data["comparisons"]),
                     data["acquisition"]["nominal_frames"],
                     data["acquisition"]["reserved_bytes"]/2**30)
        if args.prep_json:
            export_preparation(prep, args.prep_json)
        if args.finding_charts:
            LOG.info("Wrote %d practice finding charts", export_finding_charts(prep, args.finding_charts))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    return 0
