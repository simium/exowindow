"""Headless plotting, numerical illustration and DST regressions."""

from dataclasses import replace
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pytest

pytest.importorskip("astropy")
pytest.importorskip("matplotlib")
from astropy.time import Time, TimeDelta
from matplotlib.backends.backend_agg import FigureCanvasAgg

from exowindow.cli import parser
from exowindow.config import CatalogueConfig, Config, Observatory, Search
from exowindow.ephemeris import Transit
from exowindow.models import Planet
from exowindow.planner import Candidate
from exowindow.plots import (altitude_plot, azimuth_sector, event_folder,
                              export_plots, illustrative_flux, sky_plot,
                              time_labels)
from exowindow.quality import Quality
from exowindow.timing import TimingAssessment
from exowindow.visibility import Visibility


@pytest.fixture
def sample():
    start = Time("2025-10-26T00:00:00", scale="utc")
    times = start + TimeDelta(np.arange(5) * 1800, format="sec")
    p = Planet("Synthetic / b", "Synthetic", 120., 20., 2.,
               2459000., 1., 2., 10.)
    event = Transit(p, 42, times[2].tdb, times[1], times[2], times[3], 1., 2.)
    alt = np.array([20., 30., 40., 35., -2.])
    vis = Visibility(times[0], times[-1], times, alt,
                     np.array([355., 359., 1., 10., 25.]),
                     np.full(5, -25.), np.array([True, True, True, True, False]),
                     np.array([False, True, True, True, False]), "transit-only", 0.)
    quality = Quality(np.array([2.9, 2., 1.6, 1.7, np.nan]),
                      np.linspace(-20., 10., 5), np.full(5, 90.),
                      np.full(5, 0.5), np.linspace(0., 0.1, 5),
                      0.75, (0.5,) * 6, 37.5, True)
    cfg = Config(Observatory(51.5, 0., "Europe/Madrid", 350., 20., 10., 80.),
                 Search(), CatalogueConfig(Path("unused")))
    return Candidate(event, vis, TimingAssessment(), quality), cfg


def test_trapezoid():
    x = np.array([-1., 0., 0.5, 1., 5., 9., 9.5, 10., 11.])
    flux = illustrative_flux(x, 0., 10., 2.)
    np.testing.assert_allclose(flux, [1., 1., .99, .98, .98, .98, .99, 1., 1.])


def test_invalid_trapezoid():
    with pytest.raises(ValueError):
        illustrative_flux(np.array([0.]), 1., 0., 2.)


def test_sector_wraparound():
    wrap = np.rad2deg(azimuth_sector(350., 20.))
    assert wrap[0] == pytest.approx(350)
    assert wrap[-1] == pytest.approx(380)
    full = np.rad2deg(azimuth_sector(0., 360.))
    assert full[-1] - full[0] == pytest.approx(360)


def test_local_ticks_disambiguate_dst():
    start = Time("2025-10-26T00:30:00", scale="utc")
    labels = time_labels(start, np.array([0., 60.]), ZoneInfo("Europe/Madrid"))
    assert labels[0].endswith("02:30 +0200")
    assert labels[1].endswith("02:30 +0100")


def test_safe_unique_folder(sample):
    candidate, _ = sample
    folder = event_folder(candidate)
    assert "/" not in folder and "Synthetic-b" in folder
    other = replace(candidate, transit=replace(candidate.transit, cycle=43))
    assert event_folder(other) != folder
    similar = replace(candidate, transit=replace(
        candidate.transit, planet=replace(candidate.transit.planet, name="Synthetic b")))
    assert event_folder(similar) != folder


def test_figures(sample):
    candidate, config = sample
    fig = altitude_plot(candidate, config)
    assert isinstance(fig.canvas, FigureCanvasAgg)
    assert fig.axes[0].get_ylabel() == "Geometric altitude (°)"
    fig.canvas.draw()
    fig.clear()
    sky = sky_plot(candidate, config)
    assert sky.axes[0].get_theta_direction() == -1
    assert sky.axes[0].get_theta_offset() == pytest.approx(np.pi / 2)
    sky.canvas.draw()
    sky.clear()


@pytest.mark.parametrize("fmt,count", [("both", 8), ("png", 4), ("svg", 4)])
def test_export(sample, tmp_path, fmt, count):
    candidate, config = sample
    paths = export_plots([candidate], config, tmp_path, fmt)
    assert len(paths) == len(set(paths)) == count
    assert {p.stem for p in paths} == {"altitude", "sky", "lightcurve", "conditions"}
    for path in paths:
        data = path.read_bytes()
        assert len(data) > 1000
        if path.suffix == ".png":
            assert data.startswith(b"\x89PNG\r\n\x1a\n")
        else:
            assert b"<svg" in data
    # Plotting must not mutate planner inputs.
    assert candidate.visibility.altitude[-1] == -2
    assert candidate.quality.score == 37.5


def test_empty_and_invalid_format(sample, tmp_path):
    _, config = sample
    assert export_plots([], config, tmp_path) == []
    with pytest.raises(ValueError):
        export_plots([], config, tmp_path, "jpeg")


def test_cli_plot_options():
    args = parser().parse_args(["plan", "--plots", "output/plots", "--plot-format", "svg"])
    assert args.plots == Path("output/plots")
    assert args.plot_format == "svg"


def test_html_embedded_charts(sample, tmp_path):
    import base64
    import re
    from exowindow.output import record
    from exowindow.reports import export_html

    candidate, config = sample
    row = record(candidate, config)
    path = tmp_path / "report.html"
    assert export_html([row], [candidate], config, path)
    images = re.findall(r'src="data:image/png;base64,([^"]+)"', path.read_text())
    assert len(images) == 4
    assert all(base64.b64decode(image).startswith(b"\x89PNG\r\n\x1a\n")
               for image in images)


@pytest.mark.parametrize("name", ["HAT-P-32 b", "W" * 75 + " b"])
def test_sky_title_fits_canvas(sample, name):
    candidate, config = sample
    candidate = replace(candidate, transit=replace(
        candidate.transit, planet=replace(candidate.transit.planet, name=name)))
    fig = sky_plot(candidate, config)
    try:
        fig.canvas.draw()
        title = next(text for text in fig.texts if "Sky trajectory" in text.get_text())
        bounds = title.get_window_extent(fig.canvas.get_renderer())
        assert bounds.x0 >= 0
        assert bounds.x1 <= fig.bbox.width
        assert bounds.y0 >= 0
        assert bounds.y1 <= fig.bbox.height
    finally:
        fig.clear()
