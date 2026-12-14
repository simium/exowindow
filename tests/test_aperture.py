import numpy as np
import pytest

pytest.importorskip("photutils")
pytest.importorskip("scipy")
from exowindow.aperture import measure, select_stars, weights
from exowindow.gaia import Star


def test_green_aperture():
    data = np.full((100, 100), 2000, dtype=np.uint16)
    data[50, 50] += 1000  # G1
    data[51, 51] += 2000  # G2
    data[50, 51] += 5000  # R ignored
    data[51, 50] += 5000  # B ignored
    row = measure(data, "GRBG", 50.5, 50.5, [3.], 12., 20.)[0]
    assert row["status"] == "ok"
    assert row["flux_green_adu"] == 3000
    assert row["flux_g1_adu"] == 1000
    assert row["flux_g2_adu"] == 2000
    assert row["sky_g1_adu"] == row["sky_g2_adu"] == 2000


def test_clipping_and_edge():
    data = np.full((100, 100), 2000, dtype=np.uint16)
    data[50, 50] = 65535
    row = measure(data, "GRBG", 50., 50., [4.], 12., 20.)[0]
    assert row["status"] == "clipped"
    assert row["clipped_green_pixels"] == 1
    assert row["high_peak"]
    assert measure(data, "GRBG", 5., 5., [4.], 12., 20.)[0]["status"] == "edge"


def test_fractional_weights():
    dx = np.array([0., 3., 20.])
    w = weights(dx, np.zeros(3), 3.)
    assert w[0] == 1
    assert 0 < w[1] < 1
    assert w[2] == 0


def test_comparison_selection():
    def star(i, g, color, variable="NOT_AVAILABLE"):
        return Star(str(i), 31., 46., g, color, 1., variable, False)
    stars = [star(1,11.,.7), star(2,11.2,.8), star(3,11.1,.7,"VARIABLE"),
             star(4,11.1,.7), star(5,13.,.7)]
    xy = np.array([[100,100],[200,200],[300,300],[400,400],[404,400]],dtype=float)
    selected = select_stars(stars,xy,"1",10,8,500,500,20)
    assert [i for i,_ in selected] == [0,1]
    with pytest.raises(ValueError):
        select_stars(stars,xy,"999",10,8,500,500,20)
