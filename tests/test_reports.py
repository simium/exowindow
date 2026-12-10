"""Calendar encoding, safety policy and standalone report tests."""

from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
import re

import pytest

from exowindow.cli import parser
from exowindow.config import CatalogueConfig, Config, Observatory, Search
from exowindow.reports import (calendar_bytes, event_uid, export_calendar,
                               export_html, fold_line, reference_text)

STAMP = datetime(2026, 12, 10, tzinfo=timezone.utc)


def sample_row(**updates):
    row = {
        "planet": 'Synthetic <script>alert("x")</script> b, ñ;\\\nATTENDEE:bad',
        "status": "complete", "timing_status": "compared",
        "timing_reason": "Compared", "ra_hms": "02:00:00", "dec_dms": "+20:00:00",
        "depth_percent": 2.2, "vmag": 11.4, "score": 71.9,
        "min_alt_deg": 34., "max_alt_deg": 75., "airmass_max": 1.78,
        "airmass_change": 0.5, "moon_up_separation_min_deg": None,
        "usable_time_fraction": 1., "mid_bjd_tdb": 2461414.4,
        "epoch_bjd_tdb": 2455867.4, "period_days": 2.15, "cycle": 2580,
        "timing_sigma_minutes": 0.5, "contact_sigma_minutes": None,
        "padding_minutes": 1.2, "exoclock_delta_minutes": -0.5,
        "exoclock_oc_minutes": None, "exoclock_snapshot_utc": None,
        "reference": '<a href="https://invalid.example/">Wang &amp; co.</a>',
        "max_sun_alt_deg": -37., "moon_alt_max_deg": -10.,
        "moon_illumination_max_fraction": 0.05, "preferred_alt_all_samples": True,
    }
    for key, stamp in (("start","20:00"),("ingress","20:30"),("mid","22:00"),
                       ("egress","23:30"),("end","23:59")):
        row[key+"_utc"] = f"2027-01-08T{stamp}:00+00:00"
        row[key+"_local"] = datetime.fromisoformat(row[key+"_utc"]).astimezone(
            timezone.utc).isoformat()
    for name in ("depth","brightness","airmass","moon","timing","practicality"):
        row["score_"+name] = 0.5
    row.update(updates)
    return row


def test_calendar_unicode_and_injection():
    row = sample_row()
    data = calendar_bytes([row], generated_at=STAMP)
    assert data.startswith(b"BEGIN:VCALENDAR\r\n")
    assert data.endswith(b"END:VCALENDAR\r\n")
    assert all(len(line) <= 75 for line in data.split(b"\r\n"))
    unfolded = data.replace(b"\r\n ", b"").decode("utf-8")
    assert "DTSTART:20270108T200000Z\r\n" in unfolded
    assert "DTEND:20270108T235900Z\r\n" in unfolded
    assert "DTSTAMP:20261210T000000Z\r\n" in unfolded
    assert "STATUS:TENTATIVE" in unfolded
    assert "\r\nATTENDEE:" not in unfolded
    assert r"\nATTENDEE:bad" in unfolded
    assert r"\," in unfolded and r"\;" in unfolded
    assert "Wang & co." in unfolded
    assert "\n" not in unfolded.replace("\r\n", "")


def test_folding_multibyte():
    line = "DESCRIPTION:" + "é🌙" * 50
    folded = fold_line(line)
    assert folded.replace("\r\n ", "") == line
    assert all(len(part.encode()) <= 75 for part in folded.split("\r\n"))


def test_calendar_policy_and_dedup(tmp_path):
    a = sample_row(planet="A")
    b = sample_row(planet="B", status="partial")
    c = sample_row(planet="C", timing_status="risk")
    d = sample_row(planet="D", timing_status="unchecked")
    path = tmp_path / "calendar.ics"
    assert export_calendar([a,a,b,c,d], path, generated_at=STAMP) == 2
    assert path.read_bytes().count(b"BEGIN:VEVENT") == 2
    assert export_calendar([a,b,c,d], path, include_all=True, generated_at=STAMP) == 4
    assert path.read_bytes().count(b"BEGIN:VEVENT") == 4
    assert event_uid(a) == event_uid(dict(a))
    assert event_uid(a) != event_uid(b)
    assert event_uid(a) != event_uid(sample_row(planet="A", mid_utc="2027-01-09T22:00:00+00:00"))


def test_calendar_timezone_conversion():
    row = sample_row(start_utc="2025-10-26T02:30:00+02:00",
                     end_utc="2025-10-26T02:30:00+01:00")
    text = calendar_bytes([row], generated_at=STAMP).decode()
    assert "DTSTART:20251026T003000Z" in text
    assert "DTEND:20251026T013000Z" in text


def test_calendar_invalid_time():
    with pytest.raises(ValueError):
        calendar_bytes([sample_row(start_utc="2027-01-08T20:00:00")])
    with pytest.raises(ValueError):
        calendar_bytes([sample_row(end_utc="2027-01-08T19:00:00+00:00")])


def test_html_escaped_and_self_contained(tmp_path):
    cfg = Config(Observatory(51.5, 0, "UTC", 0, 360, 10, 80),
                 Search(), CatalogueConfig(Path("unused")))
    a = sample_row()
    b = sample_row(planet="Partial", status="partial")
    path = tmp_path / "report.html"
    assert not export_html([a,b], [None,None], cfg, path, charts=False,
                           generated_at=STAMP)
    html = path.read_text()
    assert "<script>alert" not in html
    assert "&lt;script&gt;" in html
    assert "https://invalid.example" not in html
    assert "Wang &amp; co." in html
    assert html.count('href="data:text/calendar;base64,') == 1
    assert "Calendar omitted by safety policy" in html
    assert 'id="event-0"' in html and 'data-id="event-1"' in html
    assert not re.search(r'(?:src|href)="https?://', html)
    assert "No external resources" in html
    assert "Charts omitted by request" in html


def test_empty_exports(tmp_path):
    cfg = Config(Observatory(0,0,"UTC",0,360,0,90),
                 Search(), CatalogueConfig(Path("unused")))
    path = tmp_path / "empty.html"
    export_html([], [], cfg, path, charts=False)
    assert "No events match" in path.read_text()
    assert b"BEGIN:VEVENT" not in calendar_bytes([])
    assert reference_text("") == "Not supplied"


def test_cli_options():
    args = parser().parse_args(["plan", "--html", "report.html", "--ics", "events.ics",
                                "--html-no-charts", "--ics-include-all"])
    assert args.html == Path("report.html") and args.ics == Path("events.ics")
    assert args.html_no_charts and args.ics_include_all
