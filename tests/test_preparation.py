"""Synthetic field and acquisition checks; no Gaia network required."""

from dataclasses import replace
from io import BytesIO
from pathlib import Path
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from exowindow.cli import parser
from exowindow.config import load_config
from exowindow.gaia import Field, Star, cache_path, load_field, query
from exowindow.instrument import Instrument
from exowindow.preparation import (assess_field, finding_svg, offsets,
                                   rotation_span, export_preparation)

STAMP = "2026-12-10T00:00:00+00:00"


def star(id, ra, dec=0., g=11., **kwargs):
    props = dict(color=0.8, ruwe=1.0, variability="NOT_AVAILABLE",
                 duplicated=False, pmra=0., pmdec=0.)
    props.update(kwargs)
    return Star(str(id), ra, dec, g, **props)


def test_nominal_geometry_storage():
    p = Instrument()
    assert p.fov_width_deg == pytest.approx(3.986, abs=0.01)
    assert p.fov_height_deg == pytest.approx(2.243, abs=0.01)
    assert p.plate_scale_arcsec == pytest.approx(3.7385, abs=0.001)
    assert p.safe_radius_arcmin == pytest.approx(62.29, abs=0.1)
    a = p.acquisition(120)
    assert a["nominal_frames"] == 10
    assert a["integration_seconds"] == 100
    assert a["frame_bytes"] % 2880 == 0
    assert a["reserved_bytes"] >= a["estimated_bytes"]
    assert p.acquisition(9)["nominal_frames"] == 0
    assert p.acquisition(10)["nominal_frames"] == 1


@pytest.mark.parametrize("kwargs", [
    {"width_px": 0}, {"focal_length_mm": 0}, {"edge_margin_arcmin": 1000},
    {"overhead_seconds": -1}, {"exposure_seconds": float("nan")},
])
def test_bad_instrument(kwargs):
    with pytest.raises(ValueError):
        Instrument(**kwargs)


def test_wraparound_motion():
    x,y = offsets((star(1,359.9), star(2,0.1), star(3,0.,pmra=3600.)),
                  0.,0.,2026.)
    assert x[0] == pytest.approx(-6.,abs=.001)
    assert x[1] == pytest.approx(6.,abs=.001)
    assert x[2] == pytest.approx(.6,abs=.001)
    assert np.allclose(y,0)


def test_comparison_filters_and_target_match():
    field = Field((star(1,0.), star(2,.2), star(3,.4,g=12.),
                   star(4,.6,variability="VARIABLE"), star(5,1.5),
                   star(6,.8), star(7,.8001,g=14.),
                   star(8,.9,ruwe=2.), star(9,.95,pmra=None)), STAMP)
    result = assess_field(field,0,0,2026.,Instrument())
    assert result["target_match"]["source_id"] == "1"
    assert [s["source_id"] for s in result["comparisons"]] == ["2","3"]
    assert result["comparisons"][0]["score"] > result["comparisons"][1]["score"]
    ambiguous = Field((star(1,0.),star(2,.0001)),STAMP)
    assert assess_field(ambiguous,0,0,2026.,Instrument())["target_match"] is None
    assert assess_field(ambiguous,0,0,2026.,Instrument(),"1")["target_match"]["source_id"] == "1"


def test_empty_field():
    data = assess_field(Field((),STAMP),0,0,2026.,Instrument())
    assert data["target_match"] is None
    assert data["comparisons"] == []


def test_rotation():
    assert rotation_span([45,45],[180,180],41) == pytest.approx(0)
    assert rotation_span([89.9],[180],41) is None
    assert rotation_span([45,45],[179,181],41) < 10


def test_cache_no_implicit_network(tmp_path, monkeypatch):
    p = Instrument()
    adql = query(0.,0.,p)
    assert "gaiadr3.gaia_source" in adql
    def fail(*a, **k):
        raise AssertionError("Unexpected network request")
    monkeypatch.setattr("exowindow.gaia._download",fail)
    with pytest.raises(FileNotFoundError):
        load_field(tmp_path,0.,0.,p)
    path = cache_path(tmp_path,adql)
    path.write_text(json.dumps({"schema":1,"query":adql,"table":"gaiadr3.gaia_source",
                                "downloaded_at":STAMP,"stars":[]}))
    assert load_field(tmp_path,0.,0.,p).stars == ()


def test_tap_overflow_rejected():
    pytest.importorskip("astropy")
    from exowindow.gaia import parse_response
    with pytest.raises(ValueError,match="incomplete"):
        parse_response(b'<VOTABLE><RESOURCE><INFO name="QUERY_STATUS" value="OVERFLOW"/></RESOURCE></VOTABLE>')


def test_finding_svg(tmp_path):
    p = Instrument()
    from dataclasses import asdict
    data = assess_field(Field((star(1,0.),star(2,.2)),STAMP),0,0,2026.,p)
    data["instrument"] = asdict(p)
    assert ET.fromstring(finding_svg(data)).tag.endswith("svg")
    assert "C1" in finding_svg(data)
    export_preparation([data],tmp_path/"prep.json")
    assert json.loads((tmp_path/"prep.json").read_text())[0]["target_match"]["source_id"] == "1"


def test_cli_and_config():
    args = parser().parse_args(["plan","--prepare","--instrument","seestar-s30-pro",
                                "--gaia-refresh","--prep-json","p.json"])
    assert args.prepare and args.gaia_refresh
    assert load_config(Path(__file__).parents[1]/"config.example.toml").instrument is None


def test_valid_tap_votable_and_atomic_cache(tmp_path, monkeypatch):
    pytest.importorskip("astropy")
    from exowindow.gaia import parse_response

    xml = b"""<?xml version="1.0"?>
<VOTABLE version="1.3" xmlns="http://www.ivoa.net/xml/VOTable/v1.3">
<RESOURCE type="results"><INFO name="QUERY_STATUS" value="OK"/>
<TABLE>
<FIELD name="source_id" datatype="long"/>
<FIELD name="ra" datatype="double" unit="deg"/>
<FIELD name="dec" datatype="double" unit="deg"/>
<FIELD name="phot_g_mean_mag" datatype="float"/>
<FIELD name="bp_rp" datatype="float"/>
<FIELD name="ruwe" datatype="float"/>
<FIELD name="phot_variable_flag" datatype="char" arraysize="*"/>
<FIELD name="duplicated_source" datatype="boolean"/>
<FIELD name="pmra" datatype="double"/>
<FIELD name="pmdec" datatype="double"/>
<DATA><TABLEDATA><TR><TD>1234567890123456789</TD><TD>0</TD><TD>0</TD>
<TD>11</TD><TD>0.8</TD><TD>1</TD><TD>NOT_AVAILABLE</TD><TD>F</TD>
<TD>0</TD><TD>0</TD></TR></TABLEDATA></DATA>
</TABLE></RESOURCE></VOTABLE>"""
    stars = parse_response(xml)
    assert stars[0].source_id == "1234567890123456789"
    assert stars[0].duplicated is False
    assert stars[0].variability == "NOT_AVAILABLE"
    class Response:
        content = xml
        def raise_for_status(self):
            pass
    response = Response()
    monkeypatch.setattr("exowindow.gaia._download",lambda *a, **k: (response.content, "test"))
    p = Instrument()
    assert load_field(tmp_path,0.,0.,p,refresh=True).stars == stars
    cache = cache_path(tmp_path,query(0.,0.,p))
    previous = cache.read_bytes()
    response.content = b"<html>temporary server failure"
    with pytest.raises(ValueError,match="Invalid Gaia VOTable"):
        load_field(tmp_path,0.,0.,p,refresh=True)
    assert cache.read_bytes() == previous
    assert load_field(tmp_path,0.,0.,p).stars == stars


def test_esa_timeout_falls_back_to_ari(monkeypatch):
    import requests
    from exowindow import gaia

    response = requests.Response()
    response.status_code = 408
    response.url = gaia.ENDPOINT
    def esa(*a, **k):
        response.raise_for_status()
    monkeypatch.setattr(gaia, "_async_download", esa)
    seen = []
    def mirror(params):
        seen.append(params)
        return b"mock-votable"
    monkeypatch.setattr(gaia, "_mirror_download", mirror)
    assert gaia._download("SELECT test") == (b"mock-votable", "ARI TAP async")
    assert seen[0]["QUERY"] == "SELECT test"
    assert seen[0]["MAXREC"] == gaia.LIMIT
    response.status_code = 400
    with pytest.raises(requests.HTTPError):
        gaia._download("invalid query")
    assert len(seen) == 1


def test_ari_job_polling(monkeypatch):
    from exowindow import gaia

    job = gaia.MIRROR_ASYNC + "/123"
    calls = []
    class Response:
        def __init__(self, status=200, text="", content=b"", headers=None):
            self.status_code, self.text, self.content = status, text, content
            self.headers = headers or {}
        def raise_for_status(self):
            pass
    class Session:
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def post(self, url, **kw):
            calls.append(url)
            assert kw["data"]["PHASE"] == "RUN"
            assert kw["allow_redirects"] is False
            return Response(303, headers={"Location": job})
        def get(self, url, **kw):
            calls.append(url)
            if url.endswith("/phase"):
                return Response(text="QUEUED" if calls.count(url) == 1 else "COMPLETED")
            return Response(content=b"result")
        def delete(self, url, **kw):
            calls.append("delete:" + url)
    monkeypatch.setattr(gaia.requests, "Session", Session)
    monkeypatch.setattr(gaia, "sleep", lambda _: None)
    assert gaia._mirror_download({"QUERY": "SELECT test"}) == b"result"
    assert calls == [gaia.MIRROR_ASYNC, job+"/phase", job+"/phase",
                     job+"/results/result", "delete:"+job]


def test_esa_async_success(monkeypatch):
    from exowindow import gaia
    def async_download(endpoint, params, provider, fmt):
        assert endpoint == gaia.ENDPOINT
        assert provider == "ESA"
        assert fmt == "votable"
        assert params["MAXREC"] == 50000
        return b"mock-votable"
    monkeypatch.setattr(gaia, "_async_download", async_download)
    assert gaia._download("SELECT test") == (b"mock-votable", "ESA TAP async")


def test_http_diagnostic():
    import requests
    from exowindow.gaia import _check_http, _transient
    response = requests.Response()
    response.status_code = 500
    response.url = "https://example.invalid/tap/async"
    response._content = b"Server busy\nTry again"
    with pytest.raises(requests.HTTPError, match="Server busy Try again") as error:
        _check_http(response, "submit")
    assert _transient(error.value)



def test_manual_field_import_and_rejections(tmp_path, monkeypatch):
    from exowindow import gaia

    profile = Instrument()
    adql = gaia.query(0., 0., profile)
    q = tmp_path / "field.adql"
    q.write_text(adql + "\n")
    v = tmp_path / "field.vot"
    v.write_bytes(b"<VOTABLE/>")
    directory = tmp_path / "cache"
    stars = (star(1, 359.9), star(2, 0.1))
    monkeypatch.setattr(gaia, "parse_response", lambda _: stars)
    def no_network(*args, **kwargs):
        raise AssertionError("manual import must not contact TAP")
    monkeypatch.setattr(gaia, "_download", no_network)
    result = gaia.import_field(directory, 0., 0., profile, v, q)
    assert result.stars == stars
    assert "user-attested" in result.provider
    assert gaia.load_field(directory, 0., 0., profile) == result
    cache = gaia.cache_path(directory, adql)
    previous = cache.read_bytes()
    assert len(json.loads(previous)["import_sha256"]) == 64
    q.write_text("SELECT TOP 2 * FROM gaiadr3.gaia_source")
    with pytest.raises(ValueError, match="does not match"):
        gaia.import_field(directory, 0., 0., profile, v, q)
    q.write_text(adql)
    monkeypatch.setattr(gaia, "parse_response", lambda _: (star(3, 10.),))
    with pytest.raises(ValueError, match="outside"):
        gaia.import_field(directory, 0., 0., profile, v, q)
    monkeypatch.setattr(gaia, "parse_response", lambda _: (star(4, 0., g=19.),))
    with pytest.raises(ValueError, match="magnitude"):
        gaia.import_field(directory, 0., 0., profile, v, q)
    monkeypatch.setattr(gaia, "parse_response", lambda _: ())
    with pytest.raises(ValueError, match="empty"):
        gaia.import_field(directory, 0., 0., profile, v, q)
    assert cache.read_bytes() == previous


def test_manual_cli_options():
    args = parser().parse_args(["plan", "--offline", "--prepare",
                                "--gaia-import", "field.vot",
                                "--gaia-import-query", "field.adql"])
    assert args.gaia_import == Path("field.vot")
    assert args.gaia_import_query == Path("field.adql")
    with pytest.raises(SystemExit):
        parser().parse_args(["plan", "--gaia-import", "field.vot",
                             "--gaia-refresh"])


def test_optimized_query_geometry():
    from exowindow.gaia import bounding_box, query
    p = Instrument()
    assert p.query_radius_deg == pytest.approx(1.15)
    assert replace(p, gaia_field="full").query_radius_deg == pytest.approx(2.3864737318)
    lo, hi, intervals = bounding_box(31.0427614,46.6878512,1.15)
    assert lo <= 45.5378512 and hi >= 47.8378512
    assert len(intervals) == 1
    assert intervals[0][0] >= 29.30 and intervals[0][1] <= 32.80
    assert len(bounding_box(359.9,0,1.15)[2]) == 2
    assert len(bounding_box(0.1,0,1.15)[2]) == 2
    assert bounding_box(42,89.5,1.15)[2] == ()
    assert " OR " in query(359.9,0,p)
    assert "ra BETWEEN" not in query(42,89.5,p)


def test_manually_optimized_query_equivalence():
    from exowindow.gaia import query, _equivalent_import_query, COLUMNS
    ra, dec = 31.0427614,46.6878512
    p = Instrument()
    canonical = query(ra,dec,p)
    source = ("SELECT TOP 50001 " + ", ".join(COLUMNS) +
              " FROM gaiadr3.gaia_source WHERE ra BETWEEN 29.30 AND 32.80 "
              "AND dec BETWEEN 45.53 AND 47.85 AND phot_g_mean_mag <= 18.000 "
              "AND 1 = CONTAINS(POINT('ICRS', ra, dec), "
              "CIRCLE('ICRS', 31.0427614, 46.6878512, 1.15))")
    assert _equivalent_import_query(source,canonical,ra,dec,p)
    for altered in (source.replace("29.30","30.00"),
                    source.replace("1.15))","1.14))"),
                    source.replace("18.000","17.000"),
                    source.replace("TOP 50001","TOP 100"),
                    source + " AND ruwe < 1.4"):
        assert not _equivalent_import_query(altered,canonical,ra,dec,p)



def test_gzip_import_and_embedded_query(tmp_path, monkeypatch):
    import gzip
    from hashlib import sha256
    from xml.sax.saxutils import quoteattr
    from exowindow import gaia
    profile = Instrument()
    adql = gaia.query(0.,0.,profile)
    q = tmp_path / "field.adql"
    q.write_text(adql)
    v = tmp_path / "field.vot.gz"
    content = ("<VOTABLE><INFO name='QUERY' value=" + quoteattr(adql) +
               "/></VOTABLE>").encode()
    original = gzip.compress(content)
    v.write_bytes(original)
    monkeypatch.setattr(gaia, "parse_response", lambda b: (star(1,0.),)
                        if b.startswith(b"<VOTABLE>") else ())
    directory = tmp_path / "cache"
    gaia.import_field(directory,0.,0.,profile,v,q)
    cache = gaia.cache_path(directory,adql)
    previous = cache.read_bytes()
    meta = json.loads(previous)
    assert meta["import_sha256"] == sha256(content).hexdigest()
    assert meta["import_original_sha256"] == sha256(original).hexdigest()
    v.write_bytes(gzip.compress(content.replace(b"50001",b"10")))
    with pytest.raises(ValueError,match="Embedded TAP query"):
        gaia.import_field(directory,0.,0.,profile,v,q)
    v.write_bytes(b"\x1f\x8b")
    with pytest.raises(ValueError,match="Invalid gzip"):
        gaia.import_field(directory,0.,0.,profile,v,q)
    assert cache.read_bytes() == previous


def test_faint_target_neighbor_is_reported():
    from exowindow.preparation import assess_field
    field = Field((star(1,0.), star(2,3/3600,g=17.),
                   star(3,.2)),STAMP)
    data = assess_field(field,0,0,2027.,Instrument())
    assert len(data["target_neighbors"]) == 1
    n = data["target_neighbors"][0]
    assert n["source_id"] == "2"
    assert n["separation_arcsec"] == pytest.approx(3,abs=.001)
    assert n["g_flux_ratio"] == pytest.approx(10**(-.4*6))
    assert n["separation_nominal_pixels"] < 1
    assert [s["source_id"] for s in data["comparisons"]] == ["3"]


def test_finding_labels_use_portable_svg_background():
    from dataclasses import asdict
    p = Instrument()
    data = assess_field(Field((star(1,0.),star(2,.2)),STAMP),0,0,2026.,p)
    data["instrument"] = asdict(p)
    root = ET.fromstring(finding_svg(data))
    ns = {"s": "http://www.w3.org/2000/svg"}
    label = next(t for t in root.findall(".//s:text",ns) if t.text == "C1")
    assert label.get("fill") == "#146b53"
    assert label.get("stroke") is None
    assert label.get("paint-order") is None
    assert any(r.get("fill") == "white" and r.get("rx") == "2"
               for r in root.findall(".//s:rect",ns))
