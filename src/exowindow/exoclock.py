"""Explicitly refreshed, locally cached ExoClock comparison catalogue."""

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import requests

from .timing import ExternalEphemeris, name_key

URL = "https://www.exoclock.space/database/planets_json"


@dataclass(frozen=True)
class Snapshot:
    entries: dict[str, ExternalEphemeris]
    downloaded_at: datetime

    def stale(self, max_age_hours: float) -> bool:
        age = (datetime.now(timezone.utc) - self.downloaded_at).total_seconds()
        return age < 0 or age > max_age_hours * 3600


def finite(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (ValueError, TypeError, OverflowError):
        return None
    return number if isfinite(number) else None


def parse_entries(raw: Any) -> dict[str, ExternalEphemeris]:
    if not isinstance(raw, dict):
        raise ValueError("Expected ExoClock JSON dictionary")
    entries: dict[str, ExternalEphemeris] = {}
    ambiguous: set[str] = set()
    for value in raw.values():
        if not isinstance(value, dict):
            continue
        name = value.get("name")
        epoch = finite(value.get("t0_bjd_tdb"))
        period = finite(value.get("period_days"))
        priority = value.get("priority")
        if (not isinstance(name, str) or not name_key(name) or epoch is None
                or not 2_000_000 < epoch < 3_000_000 or period is None
                or period <= 0 or not isinstance(priority, str)
                or priority.casefold() not in {"alert", "high", "medium", "low"}):
            continue
        key = name_key(name)
        if key in entries:
            ambiguous.add(key)
        entries[key] = ExternalEphemeris(
            name, epoch, period, priority, finite(value.get("current_oc_min")))
    for key in ambiguous:
        del entries[key]
    if not entries:
        raise ValueError("No valid ExoClock ephemerides in response")
    return entries


def load(path: Path) -> Snapshot:
    raw = json.loads(path.read_text(encoding="utf-8"))
    stamp = datetime.fromisoformat(raw["downloaded_at"])
    if stamp.tzinfo is None or stamp.utcoffset() is None:
        raise ValueError("ExoClock cache timestamp has no timezone")
    return Snapshot(parse_entries(raw["data"]), stamp)


def update(path: Path) -> Snapshot:
    try:
        response = requests.get(URL, timeout=(10, 90))
        response.raise_for_status()
        raw = response.json()
    except requests.RequestException as exc:
        raise RuntimeError(f"ExoClock download failed: {exc}") from exc
    entries = parse_entries(raw)
    stamp = datetime.now(timezone.utc)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", delete=False,
                                dir=path.parent) as stream:
            temporary = Path(stream.name)
            json.dump({"downloaded_at": stamp.isoformat(), "data": raw}, stream,
                      allow_nan=False)
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return Snapshot(entries, stamp)
