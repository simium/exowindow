"""Read-only FITS sequence characterization."""
import csv
import json
from collections import Counter
from pathlib import Path
import math
import numpy as np
from astropy.io import fits
from astropy.time import Time, TimeDelta
from importlib.metadata import version

def statistics(data):
    median = float(np.median(data))
    return dict(minimum=int(data.min()), maximum=int(data.max()),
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

def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def run(args):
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
    if cadence:
        write_csv(out / "cadence.csv", cadence)
    (out / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0

def add_parser(commands):
    p = commands.add_parser("photometry", help="Characterize individual FITS exposures")
    actions = p.add_subparsers(dest="action", required=True)
    for action in ("inspect", "characterize"):
        sub = actions.add_parser(action)
        sub.add_argument("observation", type=Path)
        sub.add_argument("--assume-utc", action="store_true")
        if action == "characterize":
            sub.add_argument("--exposure", type=float)
            sub.add_argument("--output", type=Path, required=True)
