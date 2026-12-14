"""Provisional stellar quality metrics, not calibrated aperture photometry."""
import logging
import math
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from photutils.detection import DAOStarFinder
from .photometry import bayer_planes, inventory, write_csv

LOG = logging.getLogger(__name__)

def detect(data, pattern, fwhm=2., threshold=5., max_stars=300):
    """Detect on green superpixels; measure on native green samples.

    Coordinates are zero-based raw-image pixel centers. G1 and G2
    are independently background-subtracted to avoid CFA offsets.
    """
    if data.ndim != 2 or data.dtype != np.uint16 or any(n % 2 for n in data.shape):
        raise ValueError("Expected even-sized 2D uint16 Bayer image")
    planes = bayer_planes(data, pattern)
    g1, g2 = planes["G1"], planes["G2"]
    green = (g1.astype(np.float32) + g2.astype(np.float32)) / 2
    _, median, std = sigma_clipped_stats(green[::3, ::3], sigma=3)
    if not np.isfinite(std) or std <= 0:
        return []
    finder = DAOStarFinder(fwhm=fwhm, threshold=threshold*std, brightest=max_stars)
    sources = finder(green - median)
    if sources is None:
        return []
    pattern = pattern.strip().upper()
    offsets = [(i//2, i%2) for i,c in enumerate(pattern) if c=="G"]
    radius = max(4., 2*fwhm)  # radius in raw pixels; provisional moments
    stars = []
    for src in sources:
        x = float(src["xcentroid"])*2 + .5
        y = float(src["ycentroid"])*2 + .5
        outer = 3*radius
        if not (outer <= x < data.shape[1]-outer and outer <= y < data.shape[0]-outer):
            continue
        xs, ys, weights, peaks, backgrounds, noises = [], [], [], [], [], []
        clipped = 0
        flux = 0.
        area = 0
        for plane, (oy, ox) in zip((g1,g2), offsets):
            x0 = max(0, math.floor((x-outer-ox)/2))
            x1 = min(plane.shape[1], math.ceil((x+outer-ox)/2)+1)
            y0 = max(0, math.floor((y-outer-oy)/2))
            y1 = min(plane.shape[0], math.ceil((y+outer-oy)/2)+1)
            yy, xx = np.mgrid[y0:y1, x0:x1]
            xx, yy = 2*xx+ox, 2*yy+oy
            r2 = (xx-x)**2 + (yy-y)**2
            pixels = plane[y0:y1, x0:x1]
            sky = pixels[(r2 >= (2*radius)**2) & (r2 <= outer**2)]
            mask = r2 <= radius**2
            if len(sky)<10 or not np.any(mask):
                break
            _, bg, noise = sigma_clipped_stats(sky, sigma=3)
            val = pixels[mask].astype(float)-bg
            flux += float(val.sum())
            area += len(val)
            clipped += int(np.count_nonzero(pixels[mask]==65535))
            xs.extend(xx[mask]); ys.extend(yy[mask])
            weights.extend(np.maximum(val,0))
            peaks.append(int(pixels[mask].max()))
            backgrounds.append(float(bg)); noises.append(float(noise))
        if len(peaks)!=2 or sum(weights)<=0:
            continue
        w, xx, yy = map(np.asarray, (weights,xs,ys))
        cx, cy = np.average(xx,weights=w), np.average(yy,weights=w)
        dx, dy = xx-cx, yy-cy
        covariance = np.array([[np.average(dx*dx,weights=w), np.average(dx*dy,weights=w)],
                               [np.average(dx*dy,weights=w), np.average(dy*dy,weights=w)]])
        minor, major = np.maximum(np.linalg.eigvalsh(covariance),0)
        fwhm_major = 2.35482*math.sqrt(major)
        fwhm_minor = 2.35482*math.sqrt(minor)
        stars.append(dict(x=float(cx), y=float(cy), peak_green_adu=max(peaks),
                          clipped_green_pixels=clipped, flux_green_adu=flux,
                          aperture_green_pixels=area, background_green_adu=float(np.mean(backgrounds)),
                          background_std_adu=float(np.mean(noises)),
                          fwhm_major_px=fwhm_major, fwhm_minor_px=fwhm_minor,
                          eccentricity=math.sqrt(max(0,1-minor/major)) if major>0 else None))
    return stars

FIELDS = ["file","x","y","peak_green_adu","clipped_green_pixels","flux_green_adu",
          "aperture_green_pixels","background_green_adu","background_std_adu",
          "fwhm_major_px","fwhm_minor_px","eccentricity"]

def run(args):
    if not (math.isfinite(args.fwhm) and args.fwhm>0 and
            math.isfinite(args.threshold) and args.threshold>0 and args.max_stars>0 and args.stride>0):
        raise ValueError("Detection parameters must be positive and finite")
    root = args.observation
    out = args.output.resolve()
    if out == root.resolve() or root.resolve() in out.parents:
        raise ValueError("Output must be outside observation directory")
    rows = [r for r in inventory(root,args.assume_utc)
            if args.exposure is None or r["exposure_s"] == args.exposure][::args.stride]
    if not rows:
        raise ValueError("No matching exposures")
    stars, frames = [], []
    for i,row in enumerate(rows):
        data = fits.getdata(root / "lights" / row["file"])
        detected = detect(data,row["bayer"],args.fwhm,args.threshold,args.max_stars)
        stars.extend(dict(file=row["file"],**s) for s in detected)
        usable = [s for s in detected if not s["clipped_green_pixels"] and s["flux_green_adu"]>0]
        def med(key):
            values = [s[key] for s in usable if s[key] is not None]
            return float(np.median(values)) if values else None
        frames.append(dict(file=row["file"], midpoint_utc=row["midpoint_utc"],
                           timing_flags=row["timing_flags"], detected=len(detected),
                           usable=len(usable), median_fwhm_major_px=med("fwhm_major_px"),
                           median_fwhm_minor_px=med("fwhm_minor_px"),
                           median_eccentricity=med("eccentricity")))
        if (i+1)%10==0 or i+1==len(rows):
            LOG.info("Processed %d/%d frames",i+1,len(rows))
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"stars.csv",stars,fields=FIELDS)
    write_csv(out/"frame_quality.csv",frames)
    import json
    summary = dict(frames=len(frames), detections=len(stars), stride=args.stride,
                   exposure_s=args.exposure, detection_fwhm_superpixels=args.fwhm,
                   threshold_sigma=args.threshold,max_stars=args.max_stars,
                   coordinate_system="zero-based native raw pixel centers",
                   method="green superpixel detection; native green positive moments",
                   caveat="Provisional morphology, not PSF-fitted FWHM or calibrated photometry")
    (out/"quality_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))
    return 0
