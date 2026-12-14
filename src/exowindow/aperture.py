"""Forced Bayer-aware aperture measurements; no image interpolation."""
import csv
import json
import logging
import math
from hashlib import sha256
from pathlib import Path
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.wcs import WCS
from scipy.spatial import cKDTree
from .absolute_wcs import load_gaia, project
from .photometry import inventory, write_csv, bayer_planes

LOG = logging.getLogger(__name__)


def weights(dx, dy, radius):
    """Fractional native pixel overlap by fixed 4x4 subpixel quadrature."""
    w = np.zeros(dx.shape, dtype=float)
    for ox in (-.375,-.125,.125,.375):
        for oy in (-.375,-.125,.125,.375):
            w += (dx+ox)**2+(dy+oy)**2 <= radius**2
    return w/16


def measure(data, pattern, x, y, radii, sky_inner, sky_outer, peak_warning=50000):
    """Independent G1/G2 sky subtraction; summed green flux in ADU."""
    pattern = pattern.strip().upper()
    if data.ndim!=2 or data.dtype!=np.uint16:
        raise ValueError("Expected 2D uint16 mosaic")
    if not (sky_outer<=x<data.shape[1]-sky_outer and sky_outer<=y<data.shape[0]-sky_outer):
        return [dict(radius_px=r,status="edge",flux_green_adu=None,
                     flux_g1_adu=None,flux_g2_adu=None,sky_g1_adu=None,sky_g2_adu=None,
                     area_green_px=None,peak_green_adu=None,clipped_green_pixels=None,
                     high_peak=None,background_noise_proxy_adu=None) for r in radii]
    planes = bayer_planes(data,pattern)
    offsets = [(i//2,i%2) for i,c in enumerate(pattern) if c=="G"]
    patches = []
    for key,(oy,ox) in zip(("G1","G2"),offsets):
        plane = planes[key]
        x0=max(0,math.floor((x-sky_outer-ox)/2))
        x1=min(plane.shape[1],math.ceil((x+sky_outer-ox)/2)+1)
        y0=max(0,math.floor((y-sky_outer-oy)/2))
        y1=min(plane.shape[0],math.ceil((y+sky_outer-oy)/2)+1)
        yy,xx=np.mgrid[y0:y1,x0:x1]
        dx,dy=2*xx+ox-x,2*yy+oy-y
        pixels=plane[y0:y1,x0:x1]
        d2=dx*dx+dy*dy
        sky=pixels[(d2>=sky_inner**2)&(d2<=sky_outer**2)&(pixels!=65535)]
        if len(sky)<20:
            raise ValueError("Insufficient sky samples; enlarge annulus")
        _,bg,std=sigma_clipped_stats(sky,sigma=3,maxiters=5)
        patches.append((pixels,dx,dy,float(bg),float(std)))
    result=[]
    for radius in radii:
        fluxes,areas,peaks,noise=[],[],[],[]
        clipped=0
        for pixels,dx,dy,bg,std in patches:
            w=weights(dx,dy,radius)
            mask=w>0
            fluxes.append(float(np.sum(w*(pixels.astype(float)-bg))))
            areas.append(float(w.sum()))
            peaks.append(int(pixels[mask].max()))
            clipped+=int(np.count_nonzero(pixels[mask]==65535))
            noise.append(float(std**2*np.sum(w*w)))
        flux=sum(fluxes)
        result.append(dict(radius_px=radius,status="clipped" if clipped else "nonpositive" if flux<=0 else "ok",
                           flux_green_adu=flux,flux_g1_adu=fluxes[0],flux_g2_adu=fluxes[1],
                           sky_g1_adu=patches[0][3],sky_g2_adu=patches[1][3],
                           area_green_px=sum(areas),peak_green_adu=max(peaks),clipped_green_pixels=clipped,
                           high_peak=max(peaks)>=peak_warning,
                           background_noise_proxy_adu=math.sqrt(sum(noise))))
    return result


def read_rows(path):
    with path.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def select_stars(stars, xy, target_id, count, radius, width, height, margin):
    """Rank prospective comparisons, not measured stable stars."""
    target=next((i for i,s in enumerate(stars) if s.source_id==target_id),None)
    if target is None:
        raise ValueError("Target Gaia ID not in selected field")
    inside=np.isfinite(xy).all(axis=1)&(xy[:,0]>=margin)&(xy[:,0]<width-margin)&(xy[:,1]>=margin)&(xy[:,1]<height-margin)
    if not inside[target]:
        raise ValueError("Target outside usable stacked field")
    valid=np.flatnonzero(np.isfinite(xy).all(axis=1))
    tree=cKDTree(xy[valid])
    def neighbors(i):
        return [int(valid[j]) for j in tree.query_ball_point(xy[i],2*radius)
                if valid[j]!=i and stars[int(valid[j])].g <= stars[i].g+5]
    t=stars[target]
    ranked=[]
    for i in np.flatnonzero(inside):
        s=stars[i]
        if i==target or abs(s.g-t.g)>1.5 or s.color is None or t.color is None:
            continue
        if abs(s.color-t.color)>0.8 or s.ruwe is None or not 0<s.ruwe<=1.4:
            continue
        if s.variability!="NOT_AVAILABLE" or s.duplicated is not False or neighbors(i):
            continue
        if np.linalg.norm(xy[i]-xy[target])<=2*radius:
            continue
        score=abs(s.g-t.g)+abs(s.color-t.color)
        ranked.append((score,s.source_id,int(i)))
    ranked.sort()
    indices=[target]+[i for _,_,i in ranked[:count]]
    if len(indices)<4:
        LOG.warning("Only %d candidate comparisons",len(indices)-1)
    return [(i,neighbors(i)) for i in indices]


def run(args):
    radii=sorted(set(args.radii))
    if (not radii or not all(math.isfinite(r) and r>=2 for r in radii)
            or not math.isfinite(args.sky_inner) or not math.isfinite(args.sky_outer)
            or not max(radii)<args.sky_inner<args.sky_outer
            or args.comparisons<1 or not 0<args.peak_warning<=65535):
        raise ValueError("Invalid aperture configuration")
    obs=args.observation.resolve()
    out=args.output.resolve()
    for root in (obs,args.registration.resolve(),args.astrometry.resolve()):
        if out==root or root in out.parents:
            raise ValueError("Output must be outside input directories")
    summary=json.loads((args.astrometry/"astrometry_summary.json").read_text())
    gaia=args.gaia or Path(summary["gaia_file"])
    if sha256(gaia.read_bytes()).hexdigest()!=summary["gaia_sha256"]:
        raise ValueError("Gaia file does not match validated astrometry")
    if args.stack.name!=summary["stack"]:
        raise ValueError("Stack filename differs from validated astrometry")
    refs=read_rows(args.registration/"reference_stars.csv")
    identified=read_rows(args.astrometry/"identified_stars.csv")
    if len(refs)!=len(identified) or any(
        a["star_id"]!=b["star_id"] or abs(float(a["x"])-float(b["reference_x"]))>1e-6
        or abs(float(a["y"])-float(b["reference_y"]))>1e-6 for a,b in zip(refs,identified)):
        raise ValueError("Reference catalogue does not match astrometry")
    stars=load_gaia(gaia)
    with fits.open(args.stack) as hdul:
        h=hdul[0].header
        wcs=WCS(h,naxis=2)
        if not wcs.has_celestial:
            raise ValueError("Stack lacks celestial WCS")
        width,height=h["NAXIS1"],h["NAXIS2"]
        # Limit the TAN-SIP inversion to stars in the local sky field.
        from astropy.coordinates import SkyCoord
        import astropy.units as u
        center=wcs.pixel_to_world(width/2,height/2)
        coords=SkyCoord([s.ra for s in stars]*u.deg,[s.dec for s in stars]*u.deg)
        stars=tuple(s for s,k in zip(stars,center.separation(coords).deg<5) if k)
        xy=project(stars,wcs,summary["position_epoch_jyear"])
    selections=select_stars(stars,xy,args.target_gaia_id,args.comparisons,max(radii),width,height,args.sky_outer)
    matrix=np.asarray(summary["stack_transform_matrix"])
    offset=np.asarray(summary["stack_transform_offset"])
    catalog=[]
    for rank,(i,neighbors) in enumerate(selections):
        s=stars[i]
        ref=np.linalg.solve(matrix,xy[i]-offset)
        catalog.append(dict(star_id=s.source_id,role="target" if rank==0 else "comparison",
                            gaia_g=s.g,bp_rp=s.color,ruwe=s.ruwe,ra_deg=s.ra,dec_deg=s.dec,
                            stack_x=float(xy[i,0]),stack_y=float(xy[i,1]),
                            reference_x=float(ref[0]),reference_y=float(ref[1]),
                            nearby_gaia_ids=";".join(stars[j].source_id for j in neighbors),
                            pm_propagated=s.pmra is not None and s.pmdec is not None))
    frames={r["file"]:r for r in inventory(obs,args.assume_utc)}
    transforms=read_rows(args.registration/"transforms.csv")
    rows=[]
    skipped=[]
    for tr in transforms:
        name=tr["file"]
        if name not in frames:
            raise ValueError("Registration frame missing from observation: "+name)
        frame=frames[name]
        if tr["status"]!="registered":
            skipped.append(name)
            continue
        if args.exposure is not None and frame["exposure_s"]!=args.exposure:
            continue
        data=fits.getdata(obs/"lights"/name)
        if data.shape!=(height,width):
            raise ValueError("Frame/stack shape mismatch")
        m=np.array([[float(tr["m00"]),float(tr["m01"])],[float(tr["m10"]),float(tr["m11"])]])
        t=np.array([float(tr["tx"]),float(tr["ty"])])
        for star in catalog:
            x,y=m@np.array([star["reference_x"],star["reference_y"]])+t
            for result in measure(data,frame["bayer"],x,y,radii,args.sky_inner,args.sky_outer,args.peak_warning):
                rows.append(dict(file=name,midpoint_utc=frame["midpoint_utc"],timing_flags=frame["timing_flags"],
                                 exposure_s=frame["exposure_s"],star_id=star["star_id"],role=star["role"],
                                 x=float(x),y=float(y),**result))
        LOG.info("Measured %s (%d stars)",name,len(catalog))
    if not rows:
        raise ValueError("No registered frames selected")
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"aperture_stars.csv",catalog)
    write_csv(out/"apertures.csv",rows)
    target_rows=[r for r in rows if r["role"]=="target"]
    result=dict(target_gaia_id=args.target_gaia_id,comparison_candidates=len(catalog)-1,
                measured_frames=len({r["file"] for r in rows}),skipped_registration=skipped,
                radii_px=radii,sky_inner_px=args.sky_inner,sky_outer_px=args.sky_outer,
                target_ok_rows=sum(r["status"]=="ok" for r in target_rows),
                target_rows=len(target_rows),peak_warning_adu=args.peak_warning,
                method="forced projected Gaia coordinates, native green samples, fractional circular aperture",
                caveat="No flat/dark calibration, recentering, dilution correction or calibrated uncertainty. "
                       "Background noise proxy excludes source noise and sky-estimation error; comparison candidates not verified stable.")
    (out/"aperture_summary.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))
    return 0
