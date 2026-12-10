from pathlib import Path

import pytest

from exowindow.cli import parse_start
from exowindow.config import Observatory, Search, load_config


def test_example() -> None:
    config = load_config(Path(__file__).parents[1] / "config.example.toml")
    assert config.search.days == 30
    assert config.catalogue.cache_path.is_absolute()


def test_bad_window() -> None:
    with pytest.raises(ValueError):
        Observatory(0, 0, "UTC", 0, 360, 80, 10)


def test_bad_sample() -> None:
    with pytest.raises(ValueError):
        Search(sample_seconds=0)


def test_explicit_offset() -> None:
    assert parse_start("2026-12-10T20:30:00+01:00").hour == 19
    with pytest.raises(ValueError):
        parse_start("2026-12-10T20:30:00")
