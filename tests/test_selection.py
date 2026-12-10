"""Alternative published ephemerides, without an Astropy dependency."""

import csv
from dataclasses import replace
import io
from pathlib import Path

import pytest

from exowindow.catalogue import ALL_COLUMNS, decode_csv, load_catalogue
from exowindow.config import CatalogueConfig
from exowindow.models import Errors, parse_planet
from exowindow.selection import select_ephemerides, window_sigma_minutes
from test_catalogue import row, csv_text


def solution(**values: str) -> dict[str, str]:
    return row() | {"default_flag": "0"} | values


def all_csv(*rows: dict[str, str]) -> str:
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=ALL_COLUMNS)
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def test_multiple_rows_and_known_precision() -> None:
    a = solution(default_flag="1", pl_orbpererr1="0.01",
                 pl_orbpererr2="-0.01", pl_refname="default")
    b = solution(pl_refname="better", pl_trandep="2.3")
    planets, reasons, count = decode_csv(all_csv(a, b), all_ephemerides=True)
    assert count == len(planets) == 2 and not reasons
    result = select_ephemerides(planets, 2461100.0, 2461130.0)
    assert len(result) == 1 and result[0].reference == "better"
    assert result[0].depth_percent == 2.3
    assert result[0].default_solution is False


def test_unknown_not_preferred_and_ties_deterministic() -> None:
    known = parse_planet(solution(pl_refname="known"))
    unknown = replace(known, reference="unknown", default_solution=True,
                      period_error=Errors())
    default = replace(known, default_solution=True, reference="default")
    assert select_ephemerides([unknown, known], 2461100, 2461130) == [known]
    assert select_ephemerides([known, default], 2461100, 2461130) == [default]
    assert select_ephemerides([default, known], 2461100, 2461130) == [default]
    assert select_ephemerides([unknown], 2461100, 2461130) == [unknown]


def test_selection_changes_with_search_date() -> None:
    base = parse_planet(solution())
    old = replace(base, epoch_bjd_tdb=2460000, period_error=Errors(0.001, -0.001),
                  epoch_error=Errors(0, 0), reference="old")
    new = replace(base, epoch_bjd_tdb=2461000, period_error=Errors(0.001, -0.001),
                  epoch_error=Errors(0, 0), reference="new")
    assert select_ephemerides([old, new], 2460010, 2460040) == [old]
    assert select_ephemerides([old, new], 2461010, 2461040) == [new]
    assert window_sigma_minutes(old, 2461010, 2461040) > 0


def test_ttv_in_invalid_alternative_propagates() -> None:
    planets, reasons, count = decode_csv(all_csv(
        solution(default_flag="1"), solution(ttv_flag="1", pl_trandur="")),
        all_ephemerides=True)
    assert count == 2 and reasons["missing pl_trandur"] == 1
    assert planets[0].ttv is True


def test_alternative_mode_requires_new_schema() -> None:
    with pytest.raises(ValueError, match="header"):
        decode_csv(csv_text(row()), all_ephemerides=True)
    with pytest.raises(ValueError, match="Duplicate"):
        decode_csv(csv_text(row(), row()))


def test_separate_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    base = CatalogueConfig(tmp_path / "catalogue.csv")
    base.cache_path.write_text(csv_text(row()))
    original = base.cache_path.read_bytes()
    alt = replace(base, all_ephemerides=True)
    assert alt.active_cache_path == tmp_path / "catalogue.all.csv"
    monkeypatch.setattr("exowindow.catalogue.download",
                        lambda **kw: all_csv(solution(), solution(default_flag="1")))
    assert len(load_catalogue(alt, refresh=True).planets) == 2
    assert len(load_catalogue(alt, offline=True).planets) == 2
    assert base.cache_path.read_bytes() == original
    assert len(load_catalogue(base, offline=True).planets) == 1


def test_invalid_interval() -> None:
    with pytest.raises(ValueError, match="interval"):
        select_ephemerides([], 2461100, 2461100)
