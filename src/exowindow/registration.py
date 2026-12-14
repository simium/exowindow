"""Relative astrometry from source catalogues; no image resampling."""
from collections import defaultdict
from itertools import combinations
import csv
import json
import logging
import math
import numpy as np
from scipy.spatial import cKDTree
from .photometry import write_csv

LOG = logging.getLogger(__name__)

def affine(source, target):
    """Fit target = source @ matrix.T + offset."""
    center = source.mean(axis=0)
    design = np.column_stack((source-center, np.ones(len(source))))
    coeff, _, rank, _ = np.linalg.lstsq(design, target, rcond=None)
    if rank != 3:
        raise ValueError("Degenerate affine fit")
    matrix = coeff[:2].T
    return matrix, coeff[2]-matrix@center

def plausible(matrix):
    singular = np.linalg.svd(matrix, compute_uv=False)
    return (np.linalg.det(matrix)>0 and singular.min()>=.8
            and singular.max()<=1.2 and singular.max()/singular.min()<1.1)

def triangles(points):
    """Local triangles keyed by ratios of sorted side lengths.

    Vertices are ordered by opposite-side length. Nearly isosceles
    and skinny triangles are omitted to avoid unstable correspondence.
    """
    if len(points)<3:
        return np.empty((0,2)), np.empty((0,3),dtype=int)
    _, neighbors = cKDTree(points).query(points,k=min(7,len(points)))
    seen = set()
    signatures, vertices = [], []
    for i, nn in enumerate(neighbors):
        for j,k in combinations([int(v) for v in nn if v!=i],2):
            key = tuple(sorted((i,j,k)))
            if key in seen:
                continue
            seen.add(key)
            a,b,c = points[list(key)]
            sides = np.array([np.linalg.norm(b-c),np.linalg.norm(a-c),np.linalg.norm(a-b)])
            order = np.argsort(sides)
            s = sides[order]
            if s[0]<10 or s[0]+s[1]<1.08*s[2] or min(np.diff(s))<.025*s[2]:
                continue
            signatures.append(s[:2]/s[2])
            vertices.append(np.asarray(key)[order])
    return np.asarray(signatures).reshape(-1,2),np.asarray(vertices,dtype=int).reshape(-1,3)

def pairs(ref, tree, matrix, offset, radius):
    predicted = ref@matrix.T+offset
    dist, idx = tree.query(predicted,distance_upper_bound=radius)
    # Unique target assignment: retain closest candidate first.
    used = set()
    matches = []
    for i in np.argsort(dist):
        j = int(idx[i])
        if not np.isfinite(dist[i]) or j in used:
            continue
        used.add(j)
        matches.append((int(i),j))
    return np.asarray(matches,dtype=int).reshape(-1,2)

def register(ref, target, tolerance=2., min_matches=12, reference_triangles=None):
    """Return affine coefficients and inlier pairs, or None if unregistered."""
    if len(ref)<min_matches or len(target)<min_matches:
        return None
    tree = cKDTree(target)
    sig1, tri1 = reference_triangles if reference_triangles is not None else triangles(ref)
    sig2, tri2 = triangles(target)
    best = None
    required = max(min_matches, math.ceil(.2*min(len(ref),len(target))))
    def consider(matrix, offset):
        nonlocal best
        if not plausible(matrix):
            return
        matched = pairs(ref,tree,matrix,offset,max(4.,2*tolerance))
        if len(matched)<required:
            return
        for radius in (max(4.,2*tolerance), tolerance, tolerance):
            try:
                matrix,offset = affine(ref[matched[:,0]],target[matched[:,1]])
            except ValueError:
                return
            if not plausible(matrix):
                return
            matched = pairs(ref,tree,matrix,offset,radius)
            if len(matched)<required:
                return
        residual = np.linalg.norm(ref[matched[:,0]]@matrix.T+offset-target[matched[:,1]],axis=1)
        # Reject solutions supported only by a small localized cluster.
        span = np.ptp(ref[matched[:,0]],axis=0)
        if np.any(span < .25*np.ptp(ref,axis=0)):
            return
        score = (len(matched), -float(np.median(residual)))
        if best is None or score>best[0]:
            best = (score,matrix,offset,matched,residual)

    consider(np.eye(2),np.zeros(2))
    if best is None or best[0][0]<.85*min(len(ref),len(target)):
        if len(sig1) and len(sig2):
            distances, indices = cKDTree(sig2).query(sig1,k=min(3,len(sig2)))
            distances = np.asarray(distances).reshape(len(sig1),-1)
            indices = np.asarray(indices).reshape(len(sig1),-1)
            for flat in np.argsort(distances,axis=None)[:500]:
                i,k = np.unravel_index(flat,distances.shape)
                if distances[i,k]>.012:
                    break
                j = indices[i,k]
                try:
                    matrix,offset = affine(ref[tri1[i]],target[tri2[j]])
                except ValueError:
                    continue
                consider(matrix,offset)
                if best is not None and best[0][0]>=.85*min(len(ref),len(target)):
                    break
    return None if best is None else best[1:]

def run(args):
    if not math.isfinite(args.tolerance) or args.tolerance<=0 or args.min_matches<6:
        raise ValueError("Positive tolerance and at least six matches required")
    root = args.catalogue
    out = args.output.resolve()
    if out==root.resolve() or root.resolve() in out.parents:
        raise ValueError("Registration output must be separate from input catalogue")
    with (root/"frame_quality.csv").open(newline="",encoding="utf-8") as f:
        frames = list(csv.DictReader(f))
    if not frames:
        raise ValueError("Empty frame-quality catalogue")
    sources = defaultdict(list)
    with (root/"stars.csv").open(newline="",encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["clipped_green_pixels"]) or float(r["flux_green_adu"])<=0:
                continue
            if not all(math.isfinite(float(r[k])) for k in ("x","y","flux_green_adu")):
                continue
            sources[r["file"]].append(r)
    reference = args.reference or next((r["file"] for r in frames
                        if len(sources[r["file"]])>=args.min_matches),None)
    if reference is None or len(sources[reference])<args.min_matches:
        raise ValueError("Reference has insufficient usable sources")
    reference_rows = sorted(sources[reference],key=lambda r:(float(r["x"]),float(r["y"])))
    ref = np.array([[float(r["x"]),float(r["y"])] for r in reference_rows])
    ref_tri = triangles(ref)
    ids = [f"REF{i+1:05d}" for i in range(len(ref))]
    catalog = [dict(star_id=sid,x=float(r["x"]),y=float(r["y"]),
                    flux_green_adu=float(r["flux_green_adu"]))
               for sid,r in zip(ids,reference_rows)]
    transforms,matches = [],[]
    for frame in frames:
        name = frame["file"]
        rows = reference_rows if name==reference else sources[name]
        target = np.array([[float(r["x"]),float(r["y"])] for r in rows]).reshape(-1,2)
        record = dict(file=name,midpoint_utc=frame.get("midpoint_utc"),
                      timing_flags=frame.get("timing_flags"),status="failed",matches=0,
                      m00=None,m01=None,m10=None,m11=None,tx=None,ty=None,
                      rotation_deg=None,median_residual_px=None,p90_residual_px=None)
        if name==reference:
            result = (np.eye(2),np.zeros(2),np.column_stack((np.arange(len(ref)),np.arange(len(ref)))),np.zeros(len(ref)))
        else:
            result = register(ref,target,args.tolerance,args.min_matches,ref_tri)
        if result is not None:
            m,t,p,res = result
            record.update(status="registered",matches=len(p),m00=m[0,0],m01=m[0,1],
                          m10=m[1,0],m11=m[1,1],tx=t[0],ty=t[1],
                          rotation_deg=math.degrees(math.atan2(m[1,0]-m[0,1],m[0,0]+m[1,1])),
                          median_residual_px=float(np.median(res)),p90_residual_px=float(np.percentile(res,90)))
            for (i,j),err in zip(p,res):
                matches.append(dict(file=name,star_id=ids[i],x=target[j,0],y=target[j,1],
                                    residual_px=float(err),flux_green_adu=rows[j]["flux_green_adu"]))
        transforms.append(record)
        LOG.info("%s: %s (%d matches)",name,record["status"],record["matches"])
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"reference_stars.csv",catalog)
    write_csv(out/"transforms.csv",transforms)
    write_csv(out/"matches.csv",matches,fields=["file","star_id","x","y","residual_px","flux_green_adu"])
    summary = dict(reference=reference,reference_stars=len(ref),frames=len(frames),
                   registered_frames=sum(r["status"]=="registered" for r in transforms),
                   tolerance_px=args.tolerance,min_matches=args.min_matches,
                   transform="frame_xy = matrix @ reference_xy + offset",
                   coordinates="zero-based native pixels",star_ids="local to this reference catalogue",
                   caveat="Relative inlier residuals; not independent absolute astrometry")
    (out/"registration_summary.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
    return 0
