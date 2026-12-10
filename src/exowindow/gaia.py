"""Explicit, bounded Gaia DR3 field downloads and versioned local cache."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from xml.etree import ElementTree

import numpy as np
import requests

from .instrument import Instrument

ENDPOINT = "https://gea.esac.esa.int/tap-server/tap/sync"
TABLE = "gaiadr3.gaia_source"
LIMIT = 50000
SCHEMA = 1
COLUMNS = ("source_id", "ra", "dec", "phot_g_mean_mag", "bp_rp", "ruwe",
           "phot_variable_flag", "duplicated_source", "pmra", "pmdec")


@dataclass(frozen=True)
class Star:
    source_id: str
    ra: float
    dec: float
    g: float
    color: float | None = None
    ruwe: float | None = None
    variability: str = ""
    duplicated: bool | None = None
    pmra: float | None = None
    pmdec: float | None = None

    def __post_init__(self):
        if not isinstance(self.source_id, str) or not self.source_id.isascii() or not self.source_id.isdigit():
            raise ValueError("Invalid Gaia source ID")
        if not (0 <= self.ra < 360 and -90 <= self.dec <= 90 and isfinite(self.g)):
            raise ValueError("Invalid Gaia position or magnitude")
        for value in (self.color, self.ruwe, self.pmra, self.pmdec):
            if value is not None and not isfinite(value):
                raise ValueError("Invalid optional Gaia value")
        if self.duplicated is not None and type(self.duplicated) is not bool:
            raise ValueError("Invalid duplication flag")


@dataclass(frozen=True)
class Field:
    stars: tuple[Star, ...]
    downloaded_at: str


def query(ra: float, dec: float, instrument: Instrument) -> str:
    if not (0 <= ra < 360 and -90 <= dec <= 90):
        raise ValueError("Invalid field center")
    return (f"SELECT TOP {LIMIT + 1} {', '.join(COLUMNS)} FROM {TABLE} "
            f"WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
            f"CIRCLE('ICRS', {ra:.10f}, {dec:.10f}, {instrument.query_radius_deg:.10f})) "
            f"AND phot_g_mean_mag <= {instrument.catalogue_faint_g:.3f}")


def cache_path(directory: Path, adql: str) -> Path:
    return directory / ("dr3-" + sha256(adql.encode()).hexdigest()[:24] + ".json")


def _number(value):
    if np.ma.is_masked(value):
        return None
    try:
        n = float(value)
        return n if isfinite(n) else None
    except (ValueError, TypeError):
        return None


def _text(value) -> str:
    if np.ma.is_masked(value):
        return ""
    return value.decode("ascii") if isinstance(value, bytes) else str(value)


def parse_response(content: bytes) -> tuple[Star, ...]:
    """Require successful TAP status and reject truncated/oversized fields."""
    from astropy.io.votable import parse_single_table

    try:
        root = ElementTree.fromstring(content)
    except ElementTree.ParseError as exc:
        raise ValueError("Invalid Gaia VOTable XML") from exc
    statuses = [e.get("value", "").upper() for e in root.iter()
                if e.tag.rsplit("}", 1)[-1] == "INFO"
                and e.get("name", "").upper() == "QUERY_STATUS"]
    if not statuses or any(s != "OK" for s in statuses):
        raise ValueError("Gaia TAP response incomplete or unsuccessful: " + repr(statuses))
    try:
        table = parse_single_table(BytesIO(content)).to_table(use_names_over_ids=True)
    except (ValueError, TypeError, OSError, IndexError, KeyError) as exc:
        raise ValueError("Invalid Gaia VOTable data") from exc
    if len(table) > LIMIT:
        raise ValueError("Gaia field exceeds row limit; lower catalogue_faint_g")
    if not set(COLUMNS).issubset(table.colnames):
        raise ValueError("Gaia response missing required columns")
    stars = []
    for row in table:
        flag = _text(row["duplicated_source"]).lower()
        stars.append(Star(
            _text(row["source_id"]), float(row["ra"]), float(row["dec"]),
            float(row["phot_g_mean_mag"]), _number(row["bp_rp"]),
            _number(row["ruwe"]), _text(row["phot_variable_flag"]).upper(),
            True if flag in ("true", "1") else False if flag in ("false", "0") else None,
            _number(row["pmra"]), _number(row["pmdec"]),
        ))
    if len({s.source_id for s in stars}) != len(stars):
        raise ValueError("Duplicate Gaia source IDs in response")
    return tuple(stars)


def load_field(directory: Path, ra: float, dec: float, instrument: Instrument,
               *, refresh: bool = False) -> Field:
    adql = query(ra, dec, instrument)
    path = cache_path(directory, adql)
    if not refresh:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw["schema"] != SCHEMA or raw["query"] != adql or raw["table"] != TABLE:
            raise ValueError("Gaia cache metadata mismatch; refresh explicitly")
        stars = tuple(Star(**s) for s in raw["stars"])
        if len(stars) > LIMIT or len({s.source_id for s in stars}) != len(stars):
            raise ValueError("Invalid Gaia cache size or duplicate IDs")
        stamp = datetime.fromisoformat(raw["downloaded_at"])
        if stamp.tzinfo is None:
            raise ValueError("Gaia cache timestamp lacks timezone")
        return Field(stars, raw["downloaded_at"])
    response = requests.post(ENDPOINT, data={
        "REQUEST": "doQuery", "LANG": "ADQL", "FORMAT": "votable",
        "MAXREC": LIMIT + 1, "QUERY": adql,
    }, timeout=(10, 180))
    response.raise_for_status()
    stars = parse_response(response.content)
    stamp = datetime.now(timezone.utc).isoformat()
    raw = {"schema": SCHEMA, "query": adql, "table": TABLE,
           "downloaded_at": stamp, "stars": [asdict(s) for s in stars]}
    directory.mkdir(parents=True, exist_ok=True)
    temp = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                                delete=False) as out:
            temp = Path(out.name)
            json.dump(raw, out, allow_nan=False)
        temp.replace(path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)
    return Field(stars, stamp)
