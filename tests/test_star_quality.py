import numpy as np
import pytest

pytest.importorskip("photutils")
from exowindow.star_quality import detect

def test_green_star():
    rng = np.random.default_rng(42)
    yy, xx = np.mgrid[:128,:128]
    image = 2200 + rng.normal(0, 8, xx.shape)
    image += 10000*np.exp(-((xx-60.3)**2+(yy-70.1)**2)/(2*1.7**2))
    stars = detect(image.astype(np.uint16),"GRBG",fwhm=2.,threshold=8.)
    assert stars
    star = min(stars,key=lambda s: (s["x"]-60.3)**2+(s["y"]-70.1)**2)
    assert abs(star["x"]-60.3)<1
    assert abs(star["y"]-70.1)<1
    assert star["flux_green_adu"]>0
    assert star["clipped_green_pixels"]==0
    assert 2<star["fwhm_major_px"]<6
    assert 0<=star["eccentricity"]<1

def test_constant_frame():
    assert detect(np.full((64,64),2200,dtype=np.uint16),"GRBG")==[]

def test_invalid_shape():
    with pytest.raises(ValueError):
        detect(np.zeros((63,64),dtype=np.uint16),"GRBG")
