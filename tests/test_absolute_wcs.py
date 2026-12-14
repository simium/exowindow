import numpy as np
import pytest

pytest.importorskip("photutils")
pytest.importorskip("scipy")
from astropy.wcs import WCS
from exowindow.absolute_wcs import project, unique_matches, load_gaia
from exowindow.gaia import Star


def test_projection():
    w = WCS(naxis=2)
    w.wcs.crpix = [100., 200.]
    w.wcs.crval = [31., 46.]
    w.wcs.cdelt = [-.001, .001]
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    stars = [Star("1", 31., 46., 11., pmra=0., pmdec=0.),
             Star("2", 31., 46., 12., pmra=360., pmdec=0.)]
    xy = project(stars, w, 2026.)
    np.testing.assert_allclose(xy[0], [99., 199.], atol=1e-7)
    np.testing.assert_allclose(xy[1], [98., 199.], atol=1e-5)


def test_matching_ambiguity():
    obs = np.array([[10., 10.], [30., 30.], [50., 50.]])
    cat = np.array([[10.1, 10.], [30.2, 30.], [30.4, 30.], [100., 100.]])
    result = unique_matches(obs, cat, 2.)
    assert len(result)==1
    assert result[0][:2]==(0,0)


def test_gaia_cache(tmp_path):
    import json
    from dataclasses import asdict
    from exowindow.gaia import SCHEMA, TABLE
    path = tmp_path/"field.json"
    stars = [Star("1234567890123456789",31.,46.,11.)]
    path.write_text(json.dumps(dict(schema=SCHEMA,table=TABLE,stars=[asdict(s) for s in stars])))
    assert load_gaia(path)==tuple(stars)
