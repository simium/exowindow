"""Download, validate and atomically cache NASA PS catalogue snapshots."""

from collections import Counter
import csv
from dataclasses import dataclass, replace
from datetime import datetime, timezone
import io
import logging
import os
from pathlib import Path
import tempfile
import time

import requests

from .config import CatalogueConfig
from .models import Planet, number, parse_planet

LOG = logging.getLogger(__name__)
TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
COLUMNS = (
    "pl_name", "hostname", "ra", "dec", "sy_vmag", "pl_tsystemref",
    "ttv_flag", "pl_refname", "pl_orbper", "pl_tranmid", "pl_trandur",
    "pl_trandep", "pl_orbpererr1", "pl_orbpererr2", "pl_tranmiderr1",
    "pl_tranmiderr2", "pl_trandurerr1", "pl_trandurerr2", "pl_orbperlim",
    "pl_tranmidlim", "pl_trandurlim", "pl_trandeplim",
)
ALL_COLUMNS = (*COLUMNS, "default_flag")
ALL_QUERY = (f"SELECT {','.join(ALL_COLUMNS)} FROM ps "
             "WHERE tran_flag=1 AND pl_tsystemref='BJD-TDB'")
QUERY = (f"SELECT {','.join(COLUMNS)} FROM ps "
         "WHERE default_flag=1 AND tran_flag=1 ORDER BY pl_name")


@dataclass(frozen=True)
class Snapshot:
    planets: list[Planet]
    skipped: Counter[str]
    downloaded_at: datetime
    raw_count: int


def decode_csv(text: str, *, all_ephemerides: bool = False
               ) -> tuple[list[Planet], Counter[str], int]:
    reader = csv.DictReader(io.StringIO(text.lstrip("\ufeff")))
    required = ALL_COLUMNS if all_ephemerides else COLUMNS
    if not reader.fieldnames or not set(required) <= set(reader.fieldnames):
        raise ValueError("NASA response has an unexpected CSV header")
    planets = []
    skipped: Counter[str] = Counter()
    seen = set()
    count = 0
    ttv_names: set[str] = set()
    for row in reader:
        count += 1
        if None in row or any(row.get(key) is None for key in required):
            raise ValueError("Malformed catalogue CSV row")
        if all_ephemerides and number(row, "ttv_flag") == 1:
            ttv_names.add((row.get("pl_name") or "").strip())
        try:
            planet = parse_planet(row)
            if all_ephemerides and planet.default_solution is None:
                raise ValueError("missing or invalid default_flag")
            if not all_ephemerides:
                planet = replace(planet, default_solution=True)
        except ValueError as exc:
            skipped[str(exc)] += 1
            continue
        if not all_ephemerides and planet.name in seen:
            raise ValueError(f"Duplicate default solution: {planet.name}")
        seen.add(planet.name)
        planets.append(planet)
    if not count or not planets:
        raise ValueError("Catalogue has no usable BJD_TDB solutions")
    if all_ephemerides:
        planets = [replace(p, ttv=True) if p.name in ttv_names else p
                   for p in planets]
    return planets, skipped, count


def download(*, all_ephemerides: bool = False) -> str:
    query = ALL_QUERY if all_ephemerides else QUERY
    response = requests.get(TAP_URL, params={"query": query, "format": "csv"},
                            timeout=(10, 120),
                            headers={"User-Agent": "ExoWindow/0.2.0"})
    response.raise_for_status()
    return response.text


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8",
                                         dir=path.parent, delete=False) as out:
            temp = Path(out.name)
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load_catalogue(config: CatalogueConfig, *, offline: bool = False,
                   refresh: bool = False) -> Snapshot:
    if offline and refresh:
        raise ValueError("Offline and refresh are mutually exclusive")
    path = config.active_cache_path
    exists = path.is_file()
    age = (time.time() - path.stat().st_mtime) / 3600 if exists else float("inf")
    if not offline and (refresh or age > config.max_age_hours):
        try:
            text = (download(all_ephemerides=True) if config.all_ephemerides
                    else download())
            # Never replace a good cache with invalid data.
            decode_csv(text, all_ephemerides=config.all_ephemerides)
            atomic_write(path, text)
            LOG.info("Catalogue refreshed")
        except (requests.RequestException, OSError, ValueError) as exc:
            if refresh or not exists:
                raise RuntimeError(f"Catalogue download failed: {exc}") from exc
            LOG.warning("Download failed; using cached catalogue: %s", exc)
    if not path.is_file():
        raise FileNotFoundError("No cached catalogue; run catalogue update online")
    timestamp = datetime.fromtimestamp(path.stat().st_mtime, timezone.utc)
    if (datetime.now(timezone.utc) - timestamp).total_seconds() > (
            config.max_age_hours * 3600):
        LOG.warning("Catalogue snapshot is stale: %s", timestamp.isoformat())
    planets, skipped, count = decode_csv(
        path.read_text(encoding="utf-8"),
        all_ephemerides=config.all_ephemerides)
    return Snapshot(planets, skipped, timestamp, count)
