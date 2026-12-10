"""Explicit, bounded Gaia DR3 field downloads and versioned local cache."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
import logging
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic, sleep
from urllib.parse import urljoin, urlsplit
from xml.etree import ElementTree

import numpy as np
import requests

from .instrument import Instrument

ENDPOINT = "https://gea.esac.esa.int/tap-server/tap/async"
MIRROR_ASYNC = "https://gaia.ari.uni-heidelberg.de/tap/async"
TRANSIENT_HTTP = frozenset({408, 429, 500, 502, 503, 504})
LOG = logging.getLogger(__name__)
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
    provider: str = "unknown"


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
    if len(table) >= LIMIT:
        raise ValueError("Gaia field reached row limit; lower catalogue_faint_g explicitly")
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


def _transient(exc: requests.RequestException) -> bool:
    if isinstance(exc, (requests.Timeout, requests.ConnectionError)):
        return True
    return (isinstance(exc, requests.HTTPError) and exc.response is not None
            and exc.response.status_code in TRANSIENT_HTTP)


def _error_detail(response) -> str:
    """Bounded single-line server diagnostic, including VOTable INFO errors."""
    return " ".join(response.text[:1000].split())[:600]


def _check_http(response, stage: str) -> None:
    try:
        response.raise_for_status()
    except requests.HTTPError as exc:
        detail = _error_detail(response)
        raise requests.HTTPError(f"{stage}: {exc}; response: {detail or '(empty)'}",
                                 response=response, request=exc.request) from exc


def _async_download(endpoint: str, parameters: dict, provider: str,
                    output_format: str) -> bytes:
    """Foreground TAP/UWS job; submit, start if needed, poll and clean up."""
    deadline = monotonic() + 300
    with requests.Session() as session:
        created = session.post(endpoint, data={**parameters, "PHASE": "RUN",
                                               "FORMAT": output_format},
                               timeout=(10, 30), allow_redirects=False)
        _check_http(created, provider + " submit")
        if created.status_code != 303 or "Location" not in created.headers:
            raise ValueError(f"{provider} TAP did not return a job redirect: "
                             + _error_detail(created))
        job = urljoin(endpoint + "/", created.headers["Location"]).rstrip("/")
        parsed, expected = urlsplit(job), urlsplit(endpoint)
        suffix = parsed.path[len(expected.path)+1:]
        if (parsed.scheme != "https" or parsed.netloc != expected.netloc
                or not parsed.path.startswith(expected.path + "/")
                or "/" in suffix or suffix in ("", ".", "..")
                or parsed.query or parsed.fragment):
            raise ValueError(f"Unexpected {provider} TAP job URL")
        LOG.info("Gaia %s asynchronous job: %s", provider, job)
        started = False
        previous = None
        try:
            while monotonic() < deadline:
                phase = session.get(job + "/phase", timeout=(10, 30))
                _check_http(phase, provider + " phase")
                state = phase.text.strip().upper()
                if state != previous:
                    LOG.info("Gaia %s phase: %s", provider, state[:80])
                    previous = state
                if state == "COMPLETED":
                    result = session.get(job + "/results/result", timeout=(10, 90))
                    _check_http(result, provider + " result")
                    return result.content
                if state == "ERROR":
                    error = session.get(job + "/error", timeout=(10, 30))
                    raise RuntimeError(f"{provider} Gaia TAP job ERROR: "
                                       + _error_detail(error))
                if state in ("ABORTED", "UNKNOWN", "HELD", "SUSPENDED"):
                    raise RuntimeError(f"{provider} Gaia TAP job ended in phase {state}")
                if state not in ("PENDING", "QUEUED", "EXECUTING"):
                    raise ValueError("Unexpected Gaia TAP phase " + state[:80])
                if state == "PENDING" and not started:
                    run = session.post(job + "/phase", data={"PHASE": "RUN"},
                                       timeout=(10, 30), allow_redirects=False)
                    _check_http(run, provider + " start")
                    started = True
                sleep(3)
            raise TimeoutError(f"{provider} Gaia TAP job exceeded 300-second polling limit")
        finally:
            try:
                session.delete(job, timeout=(5, 10), allow_redirects=False)
            except requests.RequestException:
                LOG.debug("Could not remove Gaia %s job %s", provider, job)


def _mirror_download(parameters: dict) -> bytes:
    return _async_download(MIRROR_ASYNC, parameters, "ARI", "votable/td")


def _download(adql: str) -> tuple[bytes, str]:
    # The request cap is deliberately not above 50,000; TOP LIMIT+1 and
    # rejecting both OVERFLOW and exactly LIMIT prevent ambiguous truncation.
    parameters = {"REQUEST": "doQuery", "LANG": "ADQL",
                  "MAXREC": LIMIT, "QUERY": adql}
    try:
        return _async_download(ENDPOINT, parameters, "ESA", "votable"), "ESA TAP async"
    except requests.RequestException as exc:
        if not _transient(exc):
            raise
        LOG.warning("ESA Gaia query temporarily failed (%s); trying ARI Gaia DR3 async", exc)
    except (TimeoutError, RuntimeError) as exc:
        LOG.warning("ESA Gaia asynchronous job failed (%s); trying ARI Gaia DR3 async", exc)
    return _mirror_download(parameters), "ARI TAP async"


def load_field(directory: Path, ra: float, dec: float, instrument: Instrument,
               *, refresh: bool = False) -> Field:
    adql = query(ra, dec, instrument)
    path = cache_path(directory, adql)
    if not refresh:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if raw["schema"] != SCHEMA or raw["query"] != adql or raw["table"] != TABLE:
            raise ValueError("Gaia cache metadata mismatch; refresh explicitly")
        stars = tuple(Star(**s) for s in raw["stars"])
        if len(stars) >= LIMIT or len({s.source_id for s in stars}) != len(stars):
            raise ValueError("Invalid Gaia cache size or duplicate IDs")
        stamp = datetime.fromisoformat(raw["downloaded_at"])
        if stamp.tzinfo is None:
            raise ValueError("Gaia cache timestamp lacks timezone")
        return Field(stars, raw["downloaded_at"], raw.get("provider", "unknown"))
    content, provider = _download(adql)
    stars = parse_response(content)
    return _save_field(directory, adql, stars, provider)


def _save_field(directory: Path, adql: str, stars: tuple[Star, ...],
                provider: str, *, import_sha256: str | None = None) -> Field:
    path = cache_path(directory, adql)
    stamp = datetime.now(timezone.utc).isoformat()
    raw = {"schema": SCHEMA, "query": adql, "table": TABLE,
           "downloaded_at": stamp, "provider": provider,
           "stars": [asdict(s) for s in stars]}
    if import_sha256 is not None:
        raw["import_sha256"] = import_sha256
        raw["coverage_attestation"] = "User supplied result of exported query"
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
    LOG.info("Gaia field cached: %d sources via %s", len(stars), provider)
    return Field(stars, stamp, provider)



def import_field(directory: Path, ra: float, dec: float, instrument: Instrument,
                 votable: Path, query_file: Path) -> Field:
    """Import an original TAP response for the exact exported field query.

    The user attests that the file is the complete, unmodified result of the
    supplied query. Membership can be checked, completeness cannot be proven
    from the rows alone. Require TAP QUERY_STATUS=OK; reject overflow, missing
    status, empty fields and rows outside the expected spatial/magnitude cuts.
    """
    adql = query(ra, dec, instrument)
    if query_file.read_text(encoding="utf-8").strip() != adql:
        raise ValueError("Imported query does not match the selected field/profile; export --gaia-query again")
    content = votable.read_bytes()
    stars = parse_response(content)
    if not stars:
        raise ValueError("Cannot import an empty Gaia field for a known target")
    r = np.deg2rad([s.ra for s in stars])
    d = np.deg2rad([s.dec for s in stars])
    r0, d0 = np.deg2rad([ra, dec])
    hav = np.sin((d-d0)/2)**2 + np.cos(d)*np.cos(d0)*np.sin((r-r0)/2)**2
    distance_deg = np.rad2deg(2*np.arcsin(np.sqrt(np.clip(hav, 0, 1))))
    if np.any(distance_deg > instrument.query_radius_deg + 1e-6):
        raise ValueError("Imported Gaia rows outside the requested cone")
    faint_limit = float(f"{instrument.catalogue_faint_g:.3f}")
    if any(s.g > faint_limit + 1e-5 for s in stars):
        raise ValueError("Imported Gaia rows exceed the requested magnitude cutoff")
    return _save_field(directory, adql, stars,
                       "Manual DR3 TAP import (coverage user-attested)",
                       import_sha256=sha256(content).hexdigest())
