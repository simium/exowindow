"""Numerical quality model and policy tests."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from exowindow.config import load_config
from exowindow.models import Planet
from exowindow.quality import (ScoringPolicy, airmass, illuminated_fraction,
                               moon_penalty, score_components)
from exowindow.timing import TimingAssessment


def test_airmass():
    x = airmass(np.array([90., 60., 30., 10., 0., -5.]))
    assert x[0] == 1
    assert x[2] == pytest.approx(1.9943, abs=0.001)
    assert x[3] == pytest.approx(5.586, abs=0.002)
    assert np.all(np.diff(x[:4]) > 0)
    assert np.isnan(x[4:]).all()


def test_illumination_limits():
    f = illuminated_fraction(np.array([0., np.pi / 2, np.pi]),
                             np.full(3, 1.), np.full(3, 0.00257))
    assert f[0] == pytest.approx(0)
    assert f[1] == pytest.approx(0.501285, abs=1e-6)
    assert f[2] == pytest.approx(1)


def test_moon_penalty():
    p = moon_penalty(np.array([-10., 60., 60., 60.]),
                     np.array([5., 5., 90., 5.]),
                     np.array([1., 1., 1., 0.]), 30.)
    assert p[0] == p[3] == 0
    assert 0 < p[2] < p[1] <= 1


@pytest.mark.parametrize("kwargs", [
    {"depth_weight": -1},
    {"moon_weight": float("nan")},
    {name + "_weight": 0 for name in
     ("depth", "brightness", "airmass", "moon", "timing", "practicality")},
    {"preferred_moon_separation_deg": 181},
    {"sort_by": "invalid"},
    {"bright_vmag": 15},
])
def test_bad_policy(kwargs):
    with pytest.raises(ValueError):
        ScoringPolicy(**kwargs)


def test_score_behavior():
    planet = Planet("Synthetic b", "Synthetic", 120., 20., 2.,
                    2459000., 2., 2., 10.)
    policy = ScoringPolicy()
    timing = TimingAssessment(status="compared")
    def score(p=planet, t=timing, sigma=1., x=1.5, change=0.2,
              moon=0.1, hours=3., coverage=1., cfg=policy):
        return score_components(p, t, sigma, x, change, moon, hours,
                                coverage, cfg)[1]
    normal = score()
    assert 0 < normal < 100
    assert score(p=replace(planet, depth_percent=3)) > normal
    assert score(p=replace(planet, vmag=12)) < normal
    assert score(x=3.) < normal
    assert score(moon=0.9) < normal
    assert score(t=TimingAssessment(status="risk")) < normal
    assert score(t=TimingAssessment(status="unchecked")) < normal
    assert score(sigma=None) < normal
    assert score(hours=8) < normal
    assert score(coverage=0.5) == pytest.approx(normal / 2)
    doubled = replace(policy, **{k: 2 * getattr(policy, k)
                      for k in ("depth_weight", "brightness_weight",
                                "airmass_weight", "moon_weight", "timing_weight",
                                "practicality_weight")})
    assert score(cfg=doubled) == pytest.approx(normal)


def test_example_scoring():
    cfg = load_config(Path(__file__).parents[1] / "config.example.toml")
    assert cfg.scoring == ScoringPolicy()
