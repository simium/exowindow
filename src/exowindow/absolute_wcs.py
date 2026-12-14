"""Offline absolute astrometry using a supplied Seestar stack and Gaia DR3."""
import csv
import gzip
import json
import logging
from hashlib import sha256
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.time import Time
from astropy.wcs import WCS
from photutils.detection import DAOStarFinder
from scipy.spatial import cKDTree

from .gaia import Star, SCHEMA, TABLE, LIMIT, parse_response
from .registration import register
from .photometry import write_csv

LOG = logging.getLogger(__name__)


def load_gaia(path):
    raw = path.read_bytes()
    if path.suffix == ".json":
        obj = json.loads(raw)
        if obj["schema"] != SCHEMA or obj["table"] != TABLE:
            raise ValueError("Not a supported Gaia DR3 field cache")
        stars = tuple(Star(**s) for s in obj["stars"])
    else:
        if raw.startswith(b"\x1f\x8b"):
            import io
            with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
                raw = stream.read(64*1024*1024+1)
        if len(raw)>64*1024*1024:
            raise ValueError("Gaia VOTable exceeds size limit")
        stars = parse_response(raw)
    if not stars or len(stars)>=LIMIT or len({s.source_id for s in stars})!=len(stars):
        raise ValueError("Empty, oversized or duplicate-ID Gaia field")
    return stars


def project(stars, wcs, year):
    """Propagate DR3 J2016 positions using linear tangent-vector motion."""
    r, d = np.deg2rad([[s.ra for s in stars],[s.dec for s in stars]])
    v = np.stack((np.cos(d)*np.cos(r),np.cos(d)*np.sin(r),np.sin(d)),axis=1)
    east = np.stack((-np.sin(r),np.cos(r),np.zeros_like(r)),axis=1)
    north = np.stack((-np.sin(d)*np.cos(r),-np.sin(d)*np.sin(r),np.cos(d)),axis=1)
    pm = np.array([(s.pmra,s.pmdec) if s.pmra is not None and s.pmdec is not None
                   else (0.,0.) for s in stars])
    v += np.deg2rad((year-2016.)/3600000.)*(east*pm[:,:1]+north*pm[:,1:])
    ra = np.rad2deg(np.arctan2(v[:,1],v[:,0]))%360
    dec = np.rad2deg(np.arctan2(v[:,2],np.hypot(v[:,0],v[:,1])))
    xy = np.asarray(wcs.all_world2pix(np.column_stack((ra,dec)),0,quiet=True))
    return xy


def unique_matches(observed, catalogue, radius):
    """Conservative reciprocal nearest neighbors; reject crowded candidates."""
    if len(catalogue)<2 or not len(observed):
        return []
    distances, indices = cKDTree(catalogue).query(observed,k=2)
    _, back = cKDTree(observed).query(catalogue)
    result = []
    for i, (d1,d2) in enumerate(distances):
        j = int(indices[i,0])
        if d1<=radius and d2>max(radius,2*d1) and back[j]==i:
            result.append((i,j,float(d1)))
    return result


def stack_sources(data, fwhm, threshold, max_stars):
    # RGB plane order is not assumed. Achromatic average is for centroiding only.
    if data.ndim==3 and data.shape[0]==3:
        image = np.mean(data,axis=0,dtype=np.float32)
    elif data.ndim==2:
        image = data.astype(np.float32)
    else:
        raise ValueError("Expected 2D stack or three planar color channels")
    _, bg, std = sigma_clipped_stats(image[::5,::5],sigma=3)
    if not np.isfinite(std) or std<=0:
        raise ValueError("Stack has no usable background dispersion")
    table = DAOStarFinder(fwhm=fwhm,threshold=threshold*std,brightest=max_stars)(image-bg)
    if table is None:
        raise ValueError("No stars detected in stacked image")
    xy = np.column_stack((table["xcentroid"],table["ycentroid"])).astype(float)
    return xy[np.isfinite(xy).all(axis=1)]


def run(args):
    if not all(np.isfinite(v) and v>0 for v in (args.radius,args.fwhm,args.threshold)) or args.max_stars<20:
        raise ValueError("Invalid detection/matching parameters")
    root = args.registration
    out = args.output.resolve()
    if out==root.resolve() or root.resolve() in out.parents:
        raise ValueError("Use a separate output directory")
    if out==args.stack.resolve().parent or args.stack.resolve().parent in out.parents:
        raise ValueError("Do not write inside the stack directory")
    with (root/"reference_stars.csv").open(newline="",encoding="utf-8") as f:
        refs = list(csv.DictReader(f))
    ref = np.array([[float(r["x"]),float(r["y"])] for r in refs])
    with fits.open(args.stack) as hdul:
        h = hdul[0].header
        wcs = WCS(h,naxis=2)
        if not wcs.has_celestial:
            raise ValueError("Stack lacks celestial WCS")
        width,height = h["NAXIS1"],h["NAXIS2"]
        # Date is only used for approximate proper motion, not transit timing.
        year = float(Time(h["DATE-OBS"],scale="utc").jyear)
        detected = stack_sources(hdul[0].data,args.fwhm,args.threshold,args.max_stars)
    alignment = register(ref,detected,tolerance=3.,min_matches=12)
    if alignment is None:
        raise ValueError("Stack-to-reference alignment failed; no absolute IDs assigned")
    matrix,offset,pairs,res = alignment
    if np.median(res)>1. or np.percentile(res,90)>2.:
        raise ValueError("Stack alignment residuals exceed quality thresholds")
    if args.gaia:
        paths = [args.gaia]
    else:
        from .config import load_config
        paths = sorted((load_config(args.config).catalogue.cache_path.parent/"gaia").glob("dr3-*.json"))
    if not paths:
        raise ValueError("No cached Gaia fields; supply --gaia with the original VOTable or cache JSON")
    best = None
    for path in paths:
        try:
            stars = load_gaia(path)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if args.gaia:
                raise
            LOG.warning("Skipping unusable Gaia cache %s: %s", path, exc)
            continue
        # Exclude sources far from the detector before TAN-SIP inversion.
        center = wcs.pixel_to_world(width/2,height/2)
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        coords = SkyCoord([s.ra for s in stars]*u.deg,[s.dec for s in stars]*u.deg)
        stars = tuple(s for s,keep in zip(stars,center.separation(coords).deg<5) if keep)
        if len(stars)<2:
            continue
        xy = project(stars,wcs,year)
        keep = np.isfinite(xy).all(axis=1)&(xy[:,0]>=0)&(xy[:,0]<width)&(xy[:,1]>=0)&(xy[:,1]<height)
        stars = tuple(s for s,k in zip(stars,keep) if k)
        xy = xy[keep]
        matches = unique_matches(detected,xy,args.radius)
        score = (len(matches),-float(np.median([r[2] for r in matches])) if matches else -np.inf)
        if best is None or score>best[0]:
            best = (score,path,stars,xy,matches)
    if best is None or best[0][0]<12:
        raise ValueError("Insufficient unambiguous Gaia matches to validate stack WCS")
    _,path,stars,xy,matched = best
    by_detection = {i:(j,d) for i,j,d in matched}
    by_ref = {int(i):(int(j),float(e)) for (i,j),e in zip(pairs,res)}
    output = []
    for i,r in enumerate(refs):
        predicted = matrix@ref[i]+offset
        row = dict(star_id=r["star_id"],reference_x=ref[i,0],reference_y=ref[i,1],
                   stack_x=float(predicted[0]),stack_y=float(predicted[1]),
                   status="no_stack_match",gaia_source_id=None,gaia_g=None,bp_rp=None,
                   ruwe=None,variability=None,duplicated=None,pm_propagated=None,
                   gaia_ra_deg=None,gaia_dec_deg=None,wcs_residual_px=None,
                   stack_alignment_residual_px=None)
        if i in by_ref:
            j,e = by_ref[i]
            row.update(stack_x=float(detected[j,0]),stack_y=float(detected[j,1]),
                       stack_alignment_residual_px=e,status="no_unambiguous_gaia_match")
            if j in by_detection:
                k,d = by_detection[j]
                s = stars[k]
                row.update(status="matched",gaia_source_id=s.source_id,gaia_g=s.g,
                           bp_rp=s.color,ruwe=s.ruwe,variability=s.variability,
                           duplicated=s.duplicated,pm_propagated=s.pmra is not None and s.pmdec is not None,
                           gaia_ra_deg=s.ra,gaia_dec_deg=s.dec,wcs_residual_px=d)
        output.append(row)
    identified = [r for r in output if r["status"]=="matched"]
    required = max(12, int(np.ceil(.25*len(pairs))))
    if len(identified)<required:
        raise ValueError(f"Only {len(identified)}/{len(pairs)} aligned reference stars identified in Gaia; need {required}. Check WCS and catalogue coverage.")
    if np.median([r["wcs_residual_px"] for r in identified])>1.5:
        raise ValueError("Gaia residual median exceeds 1.5 pixels; inspect stack WCS")
    target = next((r["star_id"] for r in identified if r["gaia_source_id"]==args.target_gaia_id),None)
    summary = dict(stack=args.stack.name,gaia_file=str(path),gaia_sha256=sha256(path.read_bytes()).hexdigest(),
                   gaia_epoch_jyear=2016.,position_epoch_jyear=year,
                   stack_detections=len(detected),stack_reference_matches=len(pairs),
                   stack_alignment_median_px=float(np.median(res)),
                   stack_alignment_p90_px=float(np.percentile(res,90)),
                   gaia_stack_matches=len(matched),reference_stars=len(refs),
                   identified_reference_stars=len(identified),
                   gaia_residual_median_px=float(np.median([r[2] for r in matched])),
                   gaia_residual_p90_px=float(np.percentile([r[2] for r in matched],90)),
                   matching_radius_px=args.radius,stack_transform_matrix=matrix.tolist(),
                   stack_transform_offset=offset.tolist(),target_gaia_id=args.target_gaia_id,
                   target_reference_id=target,
                   caveat="WCS positional consistency check, not independent plate solution. "
                          "Gaia coverage and stellar variability not established by matching; "
                          "linear proper motion only. Stack RGB average used for detection only.")
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"identified_stars.csv",output)
    (out/"astrometry_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
    if args.target_gaia_id and not target:
        LOG.warning("Requested Gaia target was not unambiguously matched")
    return 0
