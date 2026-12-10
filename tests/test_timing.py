"""Timing risk regressions, with no network or astronomy dependency."""

from dataclasses import replace
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path

import pytest
import requests

from exowindow import exoclock
from exowindow.config import load_config
from exowindow.models import Planet
from exowindow.timing import (ExternalEphemeris, TimingPolicy, assess,
                              name_key)


PLANET = Planet("WASP-12 b", "WASP-12", 97.636645, 29.6722662,
                1.0914203, 2456176.668258, 2.99592, 1.389, 11.569,
                ttv=False)
# Published ExoClock values, not a live API fixture or a quadratic solution.
# https://www.exoclock.space/database/planets/WASP-12b/
WASP = ExternalEphemeris("WASP-12b", 2457368.4973, 1.091418859,
                         "low", -5.62)


def test_wasp12_offline_guard():
    result = assess(PLANET, 2461393.657292, TimingPolicy())
    assert result.status == "risk"
    assert "Orbital decay" in result.reason


@pytest.mark.parametrize("mid", [2461393.657292, 2461405.6629153])
def test_wasp12_disagreement(mid):
    result = assess(PLANET, mid, TimingPolicy(), WASP)
    assert result.status == "risk"
    assert result.delta_minutes == pytest.approx(-10.44, abs=0.1)
    assert result.oc_minutes == -5.62


def test_compared_and_unchecked():
    planet = replace(PLANET, name="Example b")
    mid = planet.epoch_bjd_tdb + 100 * planet.period_days
    ext = ExternalEphemeris("Exampleb", planet.epoch_bjd_tdb,
                            planet.period_days, "low", 0.3)
    assert assess(planet, mid, TimingPolicy(), ext).status == "compared"
    assert assess(planet, mid, TimingPolicy(), ext, stale=True).status == "unchecked"
    assert assess(planet, mid, TimingPolicy()).status == "unchecked"
    assert assess(planet, mid, TimingPolicy(), replace(ext, oc_minutes=None)).status == "unchecked"
    assert assess(replace(planet, ttv=None), mid, TimingPolicy(), ext).status == "unchecked"


def test_risk_reasons():
    planet = replace(PLANET, name="Example b")
    mid = planet.epoch_bjd_tdb + 100 * planet.period_days
    ext = ExternalEphemeris("Exampleb", planet.epoch_bjd_tdb,
                            planet.period_days, "low", 0.0)
    for variant, reason in [(replace(ext, priority="alert"), "ALERT"),
                            (replace(ext, oc_minutes=-6), "O-C"),
                            (replace(ext, epoch=ext.epoch + 0.01), "midpoint"),
                            (replace(ext, period=ext.period * 2), "periods")]:
        result = assess(planet, mid, TimingPolicy(), variant, stale=True)
        assert result.status == "risk"
        assert reason in result.reason
    assert assess(replace(planet, ttv=True), mid, TimingPolicy(), ext).status == "risk"


def test_names_preserve_binary_components():
    assert name_key("TOI-3540 A b") == name_key("TOI-3540Ab")
    assert name_key("TOI-3540 A b") != name_key("TOI-3540 b")


def raw():
    return {"WASP-12b": {"name": WASP.name, "t0_bjd_tdb": WASP.epoch,
                         "period_days": WASP.period, "priority": "low",
                         "current_oc_min": "-5.62"}}


def test_parse_documented_fields():
    assert exoclock.parse_entries(raw())["wasp-12b"] == WASP
    with pytest.raises(ValueError):
        exoclock.parse_entries({"error": "blocked"})
    data = raw()
    data["bad"] = {**data["WASP-12b"], "name": "Other b", "period_days": "nan"}
    assert len(exoclock.parse_entries(data)) == 1
    data["duplicate"] = dict(data["WASP-12b"])
    with pytest.raises(ValueError):
        exoclock.parse_entries(data)


def test_cache_update_and_failure_preserves_previous(tmp_path, monkeypatch):
    path = tmp_path / "exoclock.json"

    class Response:
        def raise_for_status(self):
            pass

        def json(self):
            return raw()

    monkeypatch.setattr(exoclock.requests, "get", lambda *a, **k: Response())
    assert exoclock.update(path).entries == exoclock.load(path).entries
    before = path.read_bytes()

    def fail(*args, **kwargs):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(exoclock.requests, "get", fail)
    with pytest.raises(RuntimeError):
        exoclock.update(path)
    assert path.read_bytes() == before
    monkeypatch.setattr(Response, "json", lambda self: {})
    monkeypatch.setattr(exoclock.requests, "get", lambda *a, **k: Response())
    with pytest.raises(ValueError):
        exoclock.update(path)
    assert path.read_bytes() == before


def test_stale_cache(tmp_path):
    path = tmp_path / "exoclock.json"
    old = datetime.now(timezone.utc) - timedelta(days=8)
    path.write_text(json.dumps({"downloaded_at": old.isoformat(), "data": raw()}))
    assert exoclock.load(path).stale(168)


def test_config_defaults_and_validation():
    cfg = load_config(Path("config.example.toml"))
    assert not cfg.timing.allow_risk
    with pytest.raises(ValueError):
        TimingPolicy(max_oc_minutes=0)
