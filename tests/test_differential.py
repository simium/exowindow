import csv
import json
import numpy as np
import pytest
from exowindow.differential import normalize, select_ensemble, time_bins


def test_transit_preserved():
    transparency = np.array([.8,.9,1.,1.1,.95,1.05,1.,.9])
    comparisons = {str(i):transparency*(100+i) for i in range(5)}
    ensemble, selected, ranked = select_ensemble(comparisons,3)
    transit = np.ones(8)
    transit[3:5] = .98
    target = 200*transparency*transit
    np.testing.assert_allclose(normalize(normalize(target)/ensemble),transit)
    assert len(selected)==3
    assert len(ranked)==5


def test_variable_comparison_rank():
    common = np.linspace(.8,1.2,20)
    comparisons = {str(i):common*(100+i) for i in range(5)}
    comparisons["variable"] = common*(1+.2*np.sin(np.arange(20)))
    _,selected,_=select_ensemble(comparisons,3)
    assert "variable" not in selected


def test_irregular_bins():
    rows=time_bins(np.array([0.,20.,130.,150.,310.]),np.array([1.,.98,1.,1.02,1.]),60.)
    assert [r["bin_index"] for r in rows]==[0,2,5]
    assert [r["count"] for r in rows]==[2,2,1]
    assert rows[0]["relative_flux"]==pytest.approx(.99)


def test_differential_cli(tmp_path):
    from exowindow.cli import main
    root=tmp_path/"aperture"
    root.mkdir()
    with (root/"apertures.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["file","star_id","role","radius_px","status","high_peak",
                         "flux_green_adu","midpoint_utc","timing_flags","exposure_s"])
        for i in range(6):
            for j in range(5):
                writer.writerow([f"{i}.fit",str(j),"target" if j==0 else "comparison",
                                 4,"ok",False,(100+j)*(1+i/10),
                                 f"2026-12-13T23:{i:02d}:00","assumed_utc",20])
    out=tmp_path/"diff"
    assert main(["photometry","differential",str(root),"--output",str(out)])==0
    summary=json.loads((out/"differential_summary.json").read_text())
    assert summary["recommended_radius_px"]==4
    assert summary["radii"][0]["differential_scatter"]<1e-12
    assert summary["radii"][0]["selected_comparisons"]==4
    assert (out/"binned_light_curves.csv").exists()
