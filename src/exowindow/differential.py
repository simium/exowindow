"""Exploratory differential photometry using a fixed comparison ensemble."""
import csv
import json
import math
from collections import defaultdict
import numpy as np
from astropy.time import Time
from .photometry import write_csv


def scatter(values):
    values = np.asarray(values, dtype=float)
    return float(np.std(values, ddof=1)) if len(values)>1 else None


def robust_scatter(values):
    values = np.asarray(values, dtype=float)
    return float(1.4826*np.median(np.abs(values-np.median(values))))


def normalize(values):
    values = np.asarray(values, dtype=float)
    return values/np.median(values)


def select_ensemble(comparisons, count):
    """Rank by leave-one-out scatter, never using target flux."""
    if len(comparisons)<3:
        raise ValueError("At least three complete comparison stars required")
    normalized = {k:normalize(v) for k,v in comparisons.items()}
    ranked = []
    for key, values in normalized.items():
        others = [v for k,v in normalized.items() if k!=key]
        residual = normalize(values/np.median(others,axis=0))
        ranked.append((robust_scatter(residual),key))
    ranked.sort()
    selected = [k for _,k in ranked[:count]]
    ensemble = np.median([normalized[k] for k in selected],axis=0)
    return ensemble, selected, ranked


def time_bins(elapsed, flux, width):
    """Nonoverlapping elapsed-time bins, retain actual occupancy and gaps."""
    groups = defaultdict(list)
    for i, t in enumerate(elapsed):
        groups[int(math.floor(t/width))].append(i)
    return [dict(bin_index=k,elapsed_s=float(np.mean(elapsed[idx])),
                 count=len(idx),relative_flux=float(np.mean(flux[idx])))
            for k,idx in sorted(groups.items())]


def run(args):
    if args.comparisons<3 or any(not math.isfinite(b) or b<=0 for b in args.bins):
        raise ValueError("At least three comparisons and positive bin widths required")
    root=args.apertures.resolve()
    out=args.output.resolve()
    if out==root or root in out.parents:
        raise ValueError("Output must be outside aperture input directory")
    with (root/"apertures.csv").open(newline="",encoding="utf-8") as f:
        rows=list(csv.DictReader(f))
    target_ids={r["star_id"] for r in rows if r["role"]=="target"}
    if len(target_ids)!=1:
        raise ValueError("Exactly one target Gaia ID required")
    target=next(iter(target_ids))
    by_radius=defaultdict(list)
    for r in rows:
        by_radius[float(r["radius_px"])].append(r)
    if args.radius is not None:
        if args.radius not in by_radius:
            raise ValueError("Requested aperture radius absent")
        by_radius={args.radius:by_radius[args.radius]}
    curves, rankings, binned, summaries = [],[],[],[]
    for radius, group in sorted(by_radius.items()):
        valid={}
        seen=set()
        for r in group:
            key=(r["file"],r["star_id"])
            if key in seen:
                raise ValueError("Duplicate aperture measurement")
            seen.add(key)
            if r["status"]!="ok" or r.get("high_peak","").lower()=="true":
                continue
            value=float(r["flux_green_adu"])
            if math.isfinite(value) and value>0:
                valid[key]=r
        frames=sorted([f for f,k in valid if k==target],
                      key=lambda f:valid[f,target]["midpoint_utc"])
        if len(frames)<3 or any(not valid[f,target]["midpoint_utc"] for f in frames):
            raise ValueError("At least three valid target frames with UTC midpoints required")
        stamps=Time([valid[f,target]["midpoint_utc"] for f in frames],scale="utc")
        elapsed=np.asarray((stamps-stamps[0]).sec)
        if np.any(np.diff(elapsed)<=0):
            raise ValueError("Duplicate or unordered frame times")
        exposure={float(valid[f,target]["exposure_s"]) for f in frames}
        if len(exposure)!=1:
            raise ValueError("Mixed exposure durations; run aperture with --exposure")
        candidates=sorted({k for _,k in valid if k!=target})
        comparisons={k:np.array([float(valid[f,k]["flux_green_adu"]) for f in frames])
                     for k in candidates if all((f,k) in valid for f in frames)}
        ensemble,selected,ranked=select_ensemble(comparisons,args.comparisons)
        raw=normalize([float(valid[f,target]["flux_green_adu"]) for f in frames])
        differential=normalize(raw/ensemble)
        for i,f in enumerate(frames):
            curves.append(dict(radius_px=radius,file=f,midpoint_utc=valid[f,target]["midpoint_utc"],
                               timing_flags=valid[f,target]["timing_flags"],elapsed_s=float(elapsed[i]),
                               target_normalized=float(raw[i]),ensemble=float(ensemble[i]),
                               relative_flux=float(differential[i]),comparison_count=len(selected)))
        for score,k in ranked:
            rankings.append(dict(radius_px=radius,star_id=k,selected=k in selected,
                                 leave_one_out_robust_scatter=score))
        bins=[]
        for width in sorted(set(args.bins)):
            values=time_bins(elapsed,differential,width)
            binned.extend(dict(radius_px=radius,bin_width_s=width,**v) for v in values)
            # Singletons are retained in CSV, but excluded from binned scatter.
            multi=[v["relative_flux"] for v in values if v["count"]>=2]
            bins.append(dict(width_s=width,occupied_bins=len(values),multi_sample_bins=len(multi),
                             scatter=scatter(multi)))
        summaries.append(dict(radius_px=radius,frames=len(frames),complete_comparisons=len(comparisons),
                              selected_comparisons=len(selected),selected_ids=selected,
                              comparison_scatter_median=float(np.median([s for s,k in ranked if k in selected])),
                              raw_scatter=scatter(raw),differential_scatter=scatter(differential),
                              differential_robust_scatter=robust_scatter(differential),bins=bins))
    if not summaries:
        raise ValueError("No aperture measurements")
    # Comparison-based aperture recommendation, not target scatter minimization.
    recommended=min(summaries,key=lambda s:s["comparison_scatter_median"])["radius_px"]
    summary=dict(target_gaia_id=target,recommended_radius_px=recommended,radii=summaries,
                 caveat="Exploratory in-sample scatter, not validated transit sensitivity. "
                        "Comparison selection uses the same session; no detrending, "
                        "outlier removal, dilution correction or calibrated uncertainties. "
                        "Target median normalization does not establish an out-of-transit baseline.")
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/"light_curves.csv",curves)
    write_csv(out/"comparison_stability.csv",rankings)
    write_csv(out/"binned_light_curves.csv",binned,fields=["radius_px","bin_width_s","bin_index","elapsed_s","count","relative_flux"])
    (out/"differential_summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(summary,indent=2))
    return 0
