import numpy as np
from astropy.io import fits
from exowindow.photometry import bayer_planes, inventory, statistics

def test_bayer():
    data = np.array([[1, 2], [3, 4]], dtype=np.uint16)
    planes = bayer_planes(data, "GRBG")
    assert {k: int(v.item()) for k,v in planes.items()} == {"G1":1,"R":2,"B":3,"G2":4}

def test_statistics():
    result = statistics(np.array([0, 65535], dtype=np.uint16))
    assert result["clipped"] == 1
    assert result["median"] == 32767.5

def test_inventory(tmp_path):
    lights = tmp_path / "lights"
    lights.mkdir()
    hdu = fits.PrimaryHDU(np.zeros((4,4), dtype=np.uint16))
    hdu.header["EXPTIME"] = 20.
    hdu.header["DATE-OBS"] = "2026-12-13T22:53:54.880323"
    hdu.writeto(lights / "light.fit")
    assert inventory(tmp_path)[0]["midpoint_utc"] is None
    row = inventory(tmp_path, True)[0]
    assert row["midpoint_utc"] == "2026-12-13T22:54:04.880"
    assert "assumed_utc" in row["timing_flags"]
