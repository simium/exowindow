"""Read-only FITS sequence characterization."""
import csv
import json
from collections import Counter
from pathlib import Path
import math
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.time import Time, TimeDelta
from importlib.metadata import version

def statistics(data):
    median = float(np.median(data))
    # Deterministic subsample for robust global background, not local stellar sky.
    sample = data[::5, ::5] if data.ndim == 2 else data
    _, sky, scatter = sigma_clipped_stats(sample, sigma=3, maxiters=5)
    return dict(background_adu=float(sky), background_std_adu=float(scatter),
                minimum=int(data.min()), maximum=int(data.max()),
                median=median, mad=float(np.median(np.abs(data.astype(np.float32)-median))),
                mean=float(data.mean()), std=float(data.std()),
                clipped=int(np.count_nonzero(data == 65535)),
                pixels=int(data.size))

def bayer_planes(data, pattern):
    pattern = pattern.strip().upper()
    if pattern not in ("GRBG", "RGGB", "BGGR", "GBRG"):
        raise ValueError(f"Unsupported Bayer pattern: {pattern}")
    result = {}
    for i, color in enumerate(pattern):
        key = color if color != "G" else ("G2" if "G1" in result else "G1")
        result[key] = data[i//2::2, i%2::2]
    return result

def inventory(root, assume_utc=False):
    rows = []
    for path in sorted((root / "lights").glob("*.fit")):
        h = fits.getheader(path)
        exposure = float(h["EXPTIME"])
        if not math.isfinite(exposure) or exposure <= 0:
            raise ValueError(f"Invalid exposure: {path}")
        flags = ["assumed_date_obs_is_exposure_start"]
        scale = h.get("TIMESYS", "").strip().lower()
        if not scale:
            flags.append("missing_timesys")
            if assume_utc:
                scale = "utc"
                flags.append("assumed_utc")
        if scale and scale not in ("utc", "tai", "tt", "tdb"):
            raise ValueError(f"Unsupported TIMESYS: {scale}")
        mid = None
        if scale:
            start = Time(h["DATE-OBS"], scale=scale)
            mid = (start + TimeDelta(exposure/2, format="sec")).utc.isot
        rows.append(dict(file=path.name, exposure_s=exposure,
                         date_obs=h["DATE-OBS"], date_exp=h.get("DATE-EXP"),
                         midpoint_utc=mid, timing_flags=";".join(flags),
                         gain=h.get("GAIN"), temperature=h.get("CCD-TEMP"),
                         bayer=h.get("BAYERPAT", "").strip(),
                         width=h["NAXIS1"], height=h["NAXIS2"]))
    if not rows:
        raise ValueError("No individual FITS exposures found")
    return rows

def write_csv(path, rows, fields=None):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run(args):
    if args.action == "differential":
        from .differential import run as run_differential
        return run_differential(args)
    if args.action == "aperture":
        from .aperture import run as run_aperture
        return run_aperture(args)
    if args.action == "identify":
        from .absolute_wcs import run as run_identification
        return run_identification(args)
    if args.action == "register":
        from .registration import run as run_registration
        return run_registration(args)
    if args.action == "quality":
        from .star_quality import run as run_quality
        return run_quality(args)
    root = args.observation
    rows = inventory(root, args.assume_utc)
    stacks = []
    for path in sorted((root / "stacked").glob("*.fit")):
        h = fits.getheader(path)
        stacks.append(dict(file=path.name, count=h.get("STACKCNT"),
                           total_exposure_s=h.get("TOTALEXP")))
    summary = dict(version=version("exowindow"), observation=str(root),
                   exposure_counts=dict(Counter(r["exposure_s"] for r in rows)),
                   stacks=stacks, frames=len(rows), assume_utc=args.assume_utc)
    if args.action == "inspect":
        print(json.dumps(summary, indent=2))
        return 0
    selected = [r for r in rows if args.exposure is None or r["exposure_s"] == args.exposure]
    if not selected:
        raise ValueError("No matching exposures")
    out = args.output.resolve()
    if out == root.resolve() or root.resolve() in out.parents:
        raise ValueError("Output must be outside observation directory")
    if args.plots:
        from matplotlib import pyplot  # Fail before reading the dataset if unavailable.
    planes = []
    for row in selected:
        data = fits.getdata(root / "lights" / row["file"])
        if data.ndim != 2 or data.dtype != np.uint16:
            raise ValueError(f"Expected 2D uint16 mosaic: {row['file']}")
        row.update(statistics(data))
        for name, plane in bayer_planes(data, row["bayer"]).items():
            planes.append(dict(file=row["file"], plane=name, **statistics(plane)))
    cadence = []
    timed = sorted((r for r in selected if r["midpoint_utc"]), key=lambda r:r["midpoint_utc"])
    for a,b in zip(timed,timed[1:]):
        dt = float((Time(b["midpoint_utc"],scale="utc")-Time(a["midpoint_utc"],scale="utc")).sec)
        cadence.append(dict(file=b["file"], interval_s=dt,
                            gap_s=dt-(a["exposure_s"]+b["exposure_s"])/2))
    summary.update(selected_frames=len(selected), selected_exposure_s=sum(r["exposure_s"] for r in selected),
                   median_cadence_s=float(np.median([r["interval_s"] for r in cadence])) if cadence else None)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "frames.csv", selected)
    write_csv(out / "bayer_statistics.csv", planes)
    write_csv(out / "cadence.csv", cadence, fields=["file", "interval_s", "gap_s"])
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    from .photometry_reports import report
    report(out, summary, selected, planes, cadence, plots=args.plots)
    print(json.dumps(summary, indent=2))
    return 0

def add_parser(commands):
    p = commands.add_parser("photometry", help="Characterize individual FITS exposures")
    actions = p.add_subparsers(dest="action", required=True)
    for action in ("inspect", "characterize", "quality"):
        sub = actions.add_parser(action)
        sub.add_argument("observation", type=Path)
        sub.add_argument("--assume-utc", action="store_true")
        if action == "characterize":
            sub.add_argument("--exposure", type=float)
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--plots", action="store_true", help="Generate PNG charts (requires .[plots])")
        if action == "quality":
            sub.add_argument("--exposure", type=float)
            sub.add_argument("--output", type=Path, required=True)
            sub.add_argument("--stride", type=int, default=1)
            sub.add_argument("--fwhm", type=float, default=2., help="Detection FWHM in green superpixels")
            sub.add_argument("--threshold", type=float, default=5.)
            sub.add_argument("--max-stars", type=int, default=300)

    register = actions.add_parser("register", help="Register existing stellar quality catalogues")
    register.add_argument("catalogue", type=Path, help="Directory containing stars.csv and frame_quality.csv")
    register.add_argument("--output", type=Path, required=True)
    register.add_argument("--reference", help="Reference frame filename (default: first usable frame)")
    register.add_argument("--tolerance", type=float, default=2., help="Matching tolerance in native pixels")
    register.add_argument("--min-matches", type=int, default=12)

    identify = actions.add_parser("identify", help="Identify registered stars using stack WCS and offline Gaia DR3")
    identify.add_argument("registration", type=Path)
    identify.add_argument("--stack", type=Path, required=True)
    identify.add_argument("--gaia", type=Path, help="Gaia cache JSON or original TAP VOTable; default: search configured cache")
    identify.add_argument("--output", type=Path, required=True)
    identify.add_argument("--target-gaia-id", help="Optional explicitly confirmed Gaia source ID")
    identify.add_argument("--radius", type=float, default=2.5, help="Gaia match radius in native pixels")
    identify.add_argument("--fwhm", type=float, default=3., help="Stack detection FWHM in pixels")
    identify.add_argument("--threshold", type=float, default=5.)
    identify.add_argument("--max-stars", type=int, default=600)

    aperture = actions.add_parser("aperture", help="Forced native green-pixel aperture photometry")
    aperture.add_argument("observation", type=Path)
    aperture.add_argument("--registration", type=Path, required=True)
    aperture.add_argument("--astrometry", type=Path, required=True)
    aperture.add_argument("--stack", type=Path, required=True)
    aperture.add_argument("--target-gaia-id", required=True)
    aperture.add_argument("--gaia", type=Path, help="Override path to the exact previously validated Gaia file")
    aperture.add_argument("--output", type=Path, required=True)
    aperture.add_argument("--exposure", type=float)
    aperture.add_argument("--assume-utc", action="store_true")
    aperture.add_argument("--radii", type=float, nargs="+", default=[3.,4.,5.,6.,8.])
    aperture.add_argument("--sky-inner", type=float, default=12.)
    aperture.add_argument("--sky-outer", type=float, default=20.)
    aperture.add_argument("--comparisons", type=int, default=30)
    aperture.add_argument("--peak-warning", type=int, default=50000)

    differential = actions.add_parser("differential", help="Construct fixed-ensemble differential light curves")
    differential.add_argument("apertures", type=Path)
    differential.add_argument("--output", type=Path, required=True)
    differential.add_argument("--radius", type=float)
    differential.add_argument("--comparisons", type=int, default=15)
    differential.add_argument("--bins", type=float, nargs="+", default=[60.,120.,300.,600.])
