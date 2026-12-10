import csv
import io
from pathlib import Path

import pytest
import requests

from exowindow.catalogue import COLUMNS, decode_csv, load_catalogue
from exowindow.config import CatalogueConfig
from exowindow.models import Errors, parse_planet


def row() -> dict[str, str]:
    data = dict.fromkeys(COLUMNS, "")
    data.update(pl_name="Synthetic b", hostname="Synthetic", ra="120",
                dec="20", sy_vmag="10", pl_tsystemref="BJD-TDB",
                ttv_flag="0", pl_orbper="2.5", pl_tranmid="2461000.5",
                pl_trandur="2", pl_trandep="1.5", pl_orbperlim="0",
                pl_tranmidlim="0", pl_trandurlim="0", pl_trandeplim="0",
                pl_orbpererr1="0.00001", pl_orbpererr2="-0.00002",
                pl_tranmiderr1="0.0001", pl_tranmiderr2="-0.0002",
                pl_trandurerr1="0.1", pl_trandurerr2="-0.1")
    return data


def csv_text(*rows: dict[str, str]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def test_parse_and_units() -> None:
    p = parse_planet(row())
    assert p.duration_hours == 2
    assert p.depth_percent == 1.5
    assert p.period_days == 2.5
    assert p.timing_sigma_minutes(100) == pytest.approx(2.8943641789)
    assert p.timing_sigma_minutes(-100) == p.timing_sigma_minutes(100)
    assert p.contact_sigma_minutes(100) > p.timing_sigma_minutes(100)


@pytest.mark.parametrize("label", ["BJD", "BJD-UTC", "HJD", "", "JD"])
def test_ambiguous_time_system(label: str) -> None:
    with pytest.raises(ValueError, match="time system"):
        parse_planet(row() | {"pl_tsystemref": label})


def test_unknown_error_not_zero() -> None:
    p = parse_planet(row() | {"pl_orbpererr2": ""})
    assert p.timing_sigma_minutes(100) is None
    assert Errors(0, 0).conservative == 0


@pytest.mark.parametrize("patch", [{"pl_trandur": ""}, {"ra": "NaN"},
                                  {"pl_trandurlim": "1"},
                                  {"pl_tranmid": "61000"}])
def test_invalid_data(patch: dict[str, str]) -> None:
    with pytest.raises(ValueError):
        parse_planet(row() | patch)


def test_skip_reasons() -> None:
    planets, reasons, count = decode_csv(csv_text(
        row(), row() | {"pl_name": "other", "pl_tsystemref": "BJD"}))
    assert len(planets) == 1 and count == 2
    assert sum(reasons.values()) == 1


def test_cache_offline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = CatalogueConfig(tmp_path / "cache.csv")
    monkeypatch.setattr("exowindow.catalogue.download", lambda: csv_text(row()))
    load_catalogue(cfg, refresh=True)

    def no_network() -> str:
        pytest.fail("Offline cache unexpectedly contacted NASA")

    monkeypatch.setattr("exowindow.catalogue.download", no_network)
    assert len(load_catalogue(cfg, offline=True).planets) == 1


def test_invalid_refresh_preserves_cache(tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "cache.csv"
    path.write_text(csv_text(row()))
    before = path.read_bytes()
    monkeypatch.setattr("exowindow.catalogue.download", lambda: "<html>bad</html>")
    with pytest.raises(RuntimeError):
        load_catalogue(CatalogueConfig(path), refresh=True)
    assert path.read_bytes() == before


def test_network_failure_falls_back(tmp_path: Path,
                                    monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "cache.csv"
    path.write_text(csv_text(row()))

    def fail() -> str:
        raise requests.ConnectionError("synthetic failure")

    monkeypatch.setattr("exowindow.catalogue.download", fail)
    assert load_catalogue(CatalogueConfig(path, 0)).raw_count == 1
