import csv
import json
import numpy as np
import pytest

pytest.importorskip("scipy")
from exowindow.registration import affine, register


def test_affine():
    ref = np.array([[10., 20.], [50., 70.], [80., 10.], [40., 25.]])
    m = np.array([[1.01, -.02], [.03, .99]])
    t = np.array([18., -35.])
    actual_m, actual_t = affine(ref, ref @ m.T + t)
    np.testing.assert_allclose(actual_m, m, atol=1e-10)
    np.testing.assert_allclose(actual_t, t, atol=1e-10)


def test_registration_with_missing_and_extra_stars():
    rng = np.random.default_rng(42)
    ref = rng.uniform([0, 0], [2160, 3840], (180, 2))
    angle = np.deg2rad(1.7)
    m = np.array([[np.cos(angle), -np.sin(angle)],
                  [np.sin(angle), np.cos(angle)]])
    t = np.array([110., -90.])
    indices = rng.choice(len(ref), 150, replace=False)
    target = ref[indices] @ m.T + t + rng.normal(0, .08, (150, 2))
    target = np.concatenate([target, rng.uniform([0, 0], [2160, 3840], (30, 2))])
    rng.shuffle(target)
    result = register(ref, target)
    assert result is not None
    actual_m, actual_t, pairs, residual = result
    assert len(pairs) >= 145
    assert len(set(pairs[:, 1])) == len(pairs)
    assert np.median(residual) < .2
    np.testing.assert_allclose(actual_m, m, atol=.0002)
    np.testing.assert_allclose(actual_t, t, atol=.3)


def test_insufficient_matches():
    assert register(np.zeros((5, 2)), np.zeros((5, 2))) is None


def test_registration_cli(tmp_path):
    from exowindow.cli import main
    rng = np.random.default_rng(33)
    points = rng.uniform(100, 2000, (40, 2))
    root = tmp_path / "quality"
    root.mkdir()
    with (root / "frame_quality.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "midpoint_utc", "timing_flags"])
        writer.writerows([["first.fit", "", ""], ["next.fit", "", ""], ["empty.fit", "", ""]])
    with (root / "stars.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "x", "y", "clipped_green_pixels", "flux_green_adu"])
        for name, shift in [("first.fit", 0), ("next.fit", 30)]:
            for x, y in points + shift:
                writer.writerow([name, x, y, 0, 5000])
    out = tmp_path / "registration"
    assert main(["photometry", "register", str(root), "--output", str(out)]) == 0
    summary = json.loads((out / "registration_summary.json").read_text())
    assert summary["registered_frames"] == 2
    assert summary["frames"] == 3
    with (out / "matches.csv").open() as f:
        matches = list(csv.DictReader(f))
    assert len(matches) == 80
    assert len({r["star_id"] for r in matches}) == 40
