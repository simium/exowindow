"""Opt-in integration test of the actual NASA TAP response."""

import os
from pathlib import Path

import pytest

from exowindow.catalogue import load_catalogue
from exowindow.config import CatalogueConfig


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("EXOWINDOW_LIVE") != "1",
                    reason="Set EXOWINDOW_LIVE=1 to contact NASA TAP")
def test_live_catalogue(tmp_path: Path) -> None:
    snapshot = load_catalogue(CatalogueConfig(tmp_path / "nasa.csv"), refresh=True)
    assert snapshot.raw_count > 100
    assert len(snapshot.planets) > 0
    assert all(p.period_days > 0 for p in snapshot.planets)
