"""Offline HTML and RFC 5545 calendar exports from existing planner records."""

from base64 import b64encode
from datetime import datetime, timezone
from hashlib import sha256
from html import escape
from html.parser import HTMLParser
from io import BytesIO
from pathlib import Path
from typing import Any, TYPE_CHECKING
import unicodedata

from . import __version__

if TYPE_CHECKING:
    from .config import Config
    from .planner import Candidate

Row = dict[str, Any]


def _utc_stamp(value: str | datetime) -> str:
    dt = datetime.fromisoformat(value) if isinstance(value, str) else value
    if dt.tzinfo is None or dt.utcoffset() is None:
        raise ValueError("Calendar timestamps must be timezone aware")
    return dt.astimezone(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _ical_text(value: Any) -> str:
    text = str(value).replace("\r\n", "\n").replace("\r", "\n")
    text = "".join(c for c in text if c == "\n" or unicodedata.category(c) != "Cc")
    return (text.replace("\\", "\\\\").replace("\n", "\\n")
            .replace(";", "\\;").replace(",", "\\,"))


def fold_line(line: str) -> str:
    """Fold at 75 UTF-8 octets without splitting a Unicode code point."""
    if "\r" in line or "\n" in line:
        raise ValueError("Unescaped newline in calendar property")
    parts = []
    current = ""
    size = 0
    for char in line:
        width = len(char.encode("utf-8"))
        if size + width > 75:
            parts.append(current)
            current, size = " ", 1
        current += char
        size += width
    parts.append(current)
    return "\r\n".join(parts)


def calendar_eligible(row: Row, include_all: bool = False) -> bool:
    return include_all or (row["status"] == "complete" and row["timing_status"] != "risk")


def event_uid(row: Row) -> str:
    key = str(row["planet"]) + "\x00" + _utc_stamp(row["mid_utc"])
    return sha256(key.encode("utf-8")).hexdigest() + "@exowindow"


def _number(value: Any, digits: int = 2, suffix: str = "") -> str:
    return "Unknown" if value is None else f"{value:.{digits}f}{suffix}"


class _ReferenceText(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def reference_text(value: Any) -> str:
    """NASA may provide an HTML anchor; render its text only, never its markup."""
    parser = _ReferenceText()
    parser.feed(str(value or ""))
    parser.close()
    return "".join(parser.parts).strip() or "Not supplied"


def _calendar_lines(row: Row, stamp: str) -> list[str]:
    start, end = _utc_stamp(row["start_utc"]), _utc_stamp(row["end_utc"])
    if start >= end:
        raise ValueError("Calendar event end must follow start")
    title = f"ExoWindow: {row['planet']} [{row['status']}; {row['timing_status']}]"
    description = "\n".join([
        "Provisional observing plan. Cross-check with Swarthmore before observing.",
        "Requested interval includes baselines and timing padding; partial events "
        "do not guarantee coverage.",
        f"Visibility: {row['status']}; timing: {row['timing_status']}",
        f"Timing assessment: {row['timing_reason']}",
        f"First contact UTC: {row['ingress_utc']}",
        f"Mid-transit UTC: {row['mid_utc']}",
        f"Fourth contact UTC: {row['egress_utc']}",
        f"Local observation start: {row['start_local']}",
        f"Local observation end: {row['end_local']}",
        f"ICRS: RA {row['ra_hms']}, Dec {row['dec_dms']}",
        f"Depth: {_number(row['depth_percent'], 3, '%')}; "
        f"V: {_number(row['vmag'])}; score: {_number(row['score'], 1)}/100",
        f"Formal midpoint sigma: {_number(row['timing_sigma_minutes'], 2, ' min')}",
        f"Reference: {reference_text(row.get('reference'))}",
    ])
    return [
        "BEGIN:VEVENT", "UID:" + event_uid(row), "DTSTAMP:" + stamp,
        "DTSTART:" + start, "DTEND:" + end,
        "SUMMARY:" + _ical_text(title),
        "DESCRIPTION:" + _ical_text(description),
        "STATUS:TENTATIVE", "TRANSP:OPAQUE", "END:VEVENT",
    ]


def calendar_bytes(rows: list[Row], *, include_all: bool = False,
                   generated_at: datetime | None = None) -> bytes:
    stamp = _utc_stamp(generated_at or datetime.now(timezone.utc))
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0",
             "PRODID:-//ExoWindow//Transit Planner//EN", "CALSCALE:GREGORIAN"]
    seen = set()
    for row in rows:
        if calendar_eligible(row, include_all):
            uid = event_uid(row)
            if uid not in seen:
                lines.extend(_calendar_lines(row, stamp))
                seen.add(uid)
    lines.append("END:VCALENDAR")
    return ("\r\n".join(fold_line(line) for line in lines) + "\r\n").encode("utf-8")


def export_calendar(rows: list[Row], path: Path, *, include_all: bool = False,
                    generated_at: datetime | None = None) -> int:
    data = calendar_bytes(rows, include_all=include_all, generated_at=generated_at)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return len({event_uid(row) for row in rows if calendar_eligible(row, include_all)})


CSS = """
:root{color-scheme:light dark;--bg:#f4f6fa;--panel:#fff;--ink:#17243a;--muted:#51647a;
--line:#d8e0e9;--accent:#17577f;--warning:#8c4318;--soft:#fff2df}
@media(prefers-color-scheme:dark){:root{--bg:#111926;--panel:#192437;--ink:#edf2f8;
--muted:#b3c2d4;--line:#38485d;--accent:#8cccf6;--warning:#ffcd93;--soft:#392b20}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:15px/1.5 system-ui,sans-serif}main{max-width:1220px;margin:auto;padding:28px 20px}
h1{font-size:clamp(24px,4vw,36px);margin:0}h2{font-size:20px;margin-top:30px}
h3{margin:0;font-size:19px}p{margin:8px 0}a{color:var(--accent)}
.eyebrow{letter-spacing:.14em;text-transform:uppercase;font-size:12px;color:var(--muted)}
.muted{color:var(--muted)}.warning{padding:12px 16px;border:1px solid var(--warning);
background:var(--soft);border-radius:8px;color:var(--warning);margin:16px 0}
.stats,.metrics{display:grid;grid-template-columns:repeat(auto-fit,minmax(145px,1fr));gap:10px}
.stat,.metric,article,.controls,.table-wrap{border:1px solid var(--line);border-radius:10px;
background:var(--panel)}.stat,.metric{padding:12px}.stat strong,.metric strong{display:block;
font-size:20px;font-variant-numeric:tabular-nums}.stat span,.metric span{color:var(--muted);
font-size:13px}.controls{display:flex;flex-wrap:wrap;gap:14px;align-items:end;padding:14px;margin:12px 0}
label{display:flex;flex-direction:column;gap:4px;font-size:13px}input,select,button{font:inherit;
color:var(--ink);background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:7px}
button{cursor:pointer}button:focus-visible,a:focus-visible,input:focus-visible,select:focus-visible{
outline:2px solid var(--accent);outline-offset:2px}.table-wrap{overflow:auto}
table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:9px 12px;border-bottom:1px solid var(--line);vertical-align:top}
th{font-size:13px;white-space:nowrap}th button{border:0;padding:2px;color:var(--accent);
font-weight:600}tbody tr:last-child td{border-bottom:0}td.time{white-space:nowrap}
article{margin:14px 0;padding:20px;scroll-margin-top:12px}article header{display:flex;
align-items:start;justify-content:space-between;gap:12px;flex-wrap:wrap}
.tag{border:1px solid var(--line);border-radius:5px;font-size:12px;padding:2px 6px}
.risk{color:var(--warning)}.score{font-size:24px;font-weight:650}details{margin-top:14px;
border-top:1px solid var(--line);padding-top:12px}summary{cursor:pointer;font-weight:600}
dl{display:grid;grid-template-columns:minmax(120px,1fr) 2fr;gap:5px 15px}
dt{color:var(--muted)}dd{margin:0;overflow-wrap:anywhere}.chart-grid{display:grid;
grid-template-columns:repeat(auto-fit,minmax(min(100%,440px),1fr));gap:12px}
figure{margin:0}figure img{display:block;width:100%;height:auto;background:white;border-radius:6px}
figcaption{color:var(--muted);font-size:13px}.bar{height:8px;border-radius:5px;background:var(--line);
overflow:hidden}.bar span{display:block;background:var(--accent);height:100%}.component{
display:grid;grid-template-columns:110px 1fr 54px;gap:10px;align-items:center;margin:6px 0}
[hidden]{display:none!important}footer{margin-top:24px;color:var(--muted);font-size:13px}
@media print{body{background:white;color:black}.controls,button,.download{display:none!important}
article{break-inside:avoid}.chart-grid{display:block}figure{break-inside:avoid}}
"""

JS = """
(() => {
  const body = document.querySelector('#candidates tbody');
  const cards = document.querySelector('#events');
  const rows = [...body.querySelectorAll('tr[data-id]')];
  const query = document.querySelector('#query');
  const visibility = document.querySelector('#visibility');
  const timing = document.querySelector('#timing');
  const count = document.querySelector('#count');
  const headers = [...document.querySelectorAll('th[data-key]')];
  let key = '', descending = false;
  function refresh() {
    const needle = query.value.trim().toLowerCase();
    let shown = 0;
    for (const row of rows) {
      const match = (!needle || row.dataset.name.toLowerCase().includes(needle))
        && (!visibility.value || row.dataset.status === visibility.value)
        && (!timing.value || row.dataset.timing === timing.value);
      row.hidden = !match;
      const card = document.getElementById(row.dataset.id);
      card.hidden = !match;
      body.append(row);
      cards.append(card);
      if (match) shown++;
    }
    count.textContent = shown + ' of ' + rows.length + ' candidates';
  }
  for (const th of headers) {
    th.querySelector('button').addEventListener('click', () => {
      const next = th.dataset.key;
      descending = next === key ? !descending : ['score','depth','altitude'].includes(next);
      key = next;
      for (const header of headers) header.setAttribute('aria-sort','none');
      th.setAttribute('aria-sort', descending ? 'descending' : 'ascending');
      rows.sort((a,b) => {
        const av = a.dataset[key], bv = b.dataset[key];
        if (av === '') return bv === '' ? 0 : 1;
        if (bv === '') return -1;
        const numeric = ['score','depth','altitude','airmass','vmag'].includes(key);
        const delta = numeric ? Number(av)-Number(bv) : av.localeCompare(bv);
        return descending ? -delta : delta;
      });
      refresh();
    });
  }
  query.addEventListener('input',refresh);
  visibility.addEventListener('change',refresh);
  timing.addEventListener('change',refresh);
  document.querySelector('#reset').addEventListener('click',() => {
    query.value = visibility.value = timing.value = '';
    rows.sort((a,b) => Number(a.dataset.index)-Number(b.dataset.index));
    key = ''; descending = false;
    headers.forEach(h=>h.setAttribute('aria-sort','none'));
    refresh();
  });
  refresh();
})();
"""


def _h(value: Any) -> str:
    return escape(str(value), quote=True)


def _metric(label: str, value: str) -> str:
    return f'<div class="metric"><span>{_h(label)}</span><strong>{_h(value)}</strong></div>'


def _pairs(pairs: list[tuple[str, Any]]) -> str:
    return "<dl>" + "".join(f"<dt>{_h(k)}</dt><dd>{_h(v)}</dd>" for k, v in pairs) + "</dl>"


def _table_row(row: Row, index: int) -> str:
    values = {"id": f"event-{index}", "index": index, "name": row["planet"],
              "start": row["start_utc"], "status": row["status"],
              "timing": row["timing_status"], "score": row["score"],
              "depth": row["depth_percent"], "vmag": row["vmag"],
              "altitude": row["min_alt_deg"], "airmass": row["airmass_max"]}
    attrs = " ".join(f'data-{k}="{_h("" if v is None else v)}"' for k, v in values.items())
    cells = [
        f'<a href="#event-{index}">{_h(row["planet"])}</a>',
        _h(row["start_local"]), _h(row["status"]), _h(row["timing_status"]),
        _number(row["score"], 1), _number(row["depth_percent"], 2, "%"),
        _number(row["vmag"], 1), _number(row["min_alt_deg"], 1, "°"),
        _number(row["airmass_max"]),
    ]
    return f"<tr {attrs}>" + "".join(
        f'<td class="{"time" if i == 1 else ""}">{cell}</td>'
        for i, cell in enumerate(cells)) + "</tr>"


def _event_card(row: Row, index: int, charts: str, include_all: bool,
                generated_at: datetime, preparation: str = "") -> str:
    moon = row["moon_up_separation_min_deg"]
    summary = "".join(_metric(k, v) for k, v in [
        ("Transit depth", _number(row["depth_percent"], 2, "%")),
        ("Johnson V", _number(row["vmag"], 2)),
        ("Minimum altitude", _number(row["min_alt_deg"], 1, "°")),
        ("Maximum airmass", _number(row["airmass_max"])),
        ("Moon separation (up)", "Moon down" if moon is None else _number(moon, 1, "°")),
        ("Usable time", _number(row["usable_time_fraction"] * 100, 1, "%")),
    ])
    times = "".join(
        "<tr>" + "".join(f"<td>{_h(v)}</td>" for v in
                         (label, row[key+"_local"], row[key+"_utc"])) + "</tr>"
        for key, label in [("start","Observation start"),("ingress","First contact"),
                           ("mid","Mid-transit"),("egress","Fourth contact"),
                           ("end","Observation end")])
    timing = _pairs([
        ("ICRS RA / Dec", f'{row["ra_hms"]} / {row["dec_dms"]}'),
        ("Midpoint BJD_TDB", row["mid_bjd_tdb"]),
        ("Epoch BJD_TDB", row["epoch_bjd_tdb"]),
        ("Period (days)", row["period_days"]),
        ("Cycle", row["cycle"]),
        ("Reference", reference_text(row.get("reference"))),
        ("Midpoint σ", _number(row["timing_sigma_minutes"], 2, " min")),
        ("Contact σ", _number(row["contact_sigma_minutes"], 2, " min")),
        ("Padding per side", _number(row["padding_minutes"], 2, " min")),
        ("ExoClock Δ", _number(row["exoclock_delta_minutes"], 2, " min")),
        ("ExoClock O−C", _number(row["exoclock_oc_minutes"], 2, " min")),
        ("ExoClock snapshot", row.get("exoclock_snapshot_utc") or "Unavailable"),
        ("Assessment", row["timing_reason"]),
    ])
    conditions = _pairs([
        ("Altitude range", f'{row["min_alt_deg"]:.1f}–{row["max_alt_deg"]:.1f}°'),
        ("Maximum Sun altitude", _number(row["max_sun_alt_deg"], 1, "°")),
        ("Maximum Moon altitude", _number(row["moon_alt_max_deg"], 1, "°")),
        ("Maximum lunar illumination", _number(row["moon_illumination_max_fraction"]*100, 1, "%")),
        ("Airmass change", _number(row["airmass_change"])),
        ("Preferred altitude throughout", row["preferred_alt_all_samples"]),
    ])
    components = ""
    for key in ("depth","brightness","airmass","moon","timing","practicality"):
        val = max(0., min(1., float(row["score_"+key])))
        components += (f'<div class="component"><span>{_h(key.title())}</span>'
                       f'<div class="bar"><span style="width:{val*100:.2f}%"></span></div>'
                       f'<span>{val*100:.1f}%</span></div>')
    download = '<p class="muted">Calendar omitted by safety policy.</p>'
    if calendar_eligible(row, include_all):
        encoded = b64encode(calendar_bytes([row], include_all=include_all,
                                           generated_at=generated_at)).decode("ascii")
        download = (f'<p><a class="download" download="exowindow-{index}.ics" '
                    f'href="data:text/calendar;base64,{encoded}">Download tentative calendar event</a></p>')
    warning = ""
    if row["status"] != "complete" or row["timing_status"] != "compared":
        warning = ('<p class="warning">Review required: requested bounds may not guarantee '
                   'full coverage, or the ephemeris is unchecked/flagged. '
                   + _h(row["timing_reason"]) + '</p>')
    return f"""<article id="event-{index}">
<header><div><h3>{_h(row['planet'])}</h3>
<p class="muted">{_h(row['start_local'])} → {_h(row['end_local'])}</p>
<span class="tag">{_h(row['status'])}</span> <span class="tag">{_h(row['timing_status'])}</span>
</div><div class="score">{row['score']:.1f}<small>/100</small></div></header>
{warning}<div class="metrics">{summary}</div>{download}
<details open><summary>Observation timeline</summary><div class="table-wrap">
<table><thead><tr><th>Event</th><th>Local time</th><th>UTC</th></tr></thead>
<tbody>{times}</tbody></table></div></details>
<details><summary>Coordinates and timing provenance</summary>{timing}</details>
<details><summary>Observing conditions and score breakdown</summary>{conditions}{components}
<p class="muted">Components shown before weighting and usable-time penalty.</p></details>
{charts}{preparation}</article>"""


def _chart_html(candidate: "Candidate", config: "Config", builders: tuple) -> str:
    figures = []
    for label, builder in builders:
        fig = builder(candidate, config)
        try:
            buffer = BytesIO()
            fig.savefig(buffer, format="png", dpi=110)
            encoded = b64encode(buffer.getvalue()).decode("ascii")
        finally:
            fig.clear()
        figures.append(f'<figure><img loading="lazy" alt="{_h(label)}" '
                       f'src="data:image/png;base64,{encoded}"><figcaption>{_h(label)}</figcaption></figure>')
    return '<details><summary>Observation charts (4)</summary><div class="chart-grid">' + "".join(figures) + "</div></details>"


def export_html(rows: list[Row], candidates: list["Candidate"], config: "Config",
                path: Path, *, charts: bool = True, include_all: bool = False,
                generated_at: datetime | None = None, search_start: str = "",
                search_end: str = "", catalogue_snapshot: str = "",
                external_snapshot: str | None = None,
                preparation: list[dict] | None = None) -> bool:
    """Single-file report. Return whether chart rendering was enabled."""
    if len(rows) != len(candidates):
        raise ValueError("HTML records and candidates must be aligned")
    if preparation is not None and len(preparation) != len(rows):
        raise ValueError("Preparation records and candidates must be aligned")
    generated = generated_at or datetime.now(timezone.utc)
    builders = ()
    if charts:
        try:
            from .plots import altitude_plot, sky_plot, lightcurve_plot, conditions_plot
        except ImportError:
            pass
        else:
            builders = (("Altitude", altitude_plot), ("Sky trajectory", sky_plot),
                        ("Illustrative light curve (not measured)", lightcurve_plot),
                        ("Observing conditions", conditions_plot))
    obs, search = config.observatory, config.search
    stats = "".join(_metric(label, value) for label, value in [
        ("Candidates", str(len(rows))),
        ("Complete", str(sum(r["status"] == "complete" for r in rows))),
        ("Timing compared", str(sum(r["timing_status"] == "compared" for r in rows))),
        ("Best score", _number(max((r["score"] for r in rows), default=None), 1)),
    ])
    headers = "".join(
        f'<th data-key="{key}" aria-sort="none"><button type="button">{label} ↕</button></th>'
        for key,label in [("name","Planet"),("start","Local start"),("status","Coverage"),
                          ("timing","Timing"),("score","Score"),("depth","Depth"),
                          ("vmag","V"),("altitude","Min alt"),("airmass","Max X")])
    details = _pairs([
        ("Generated UTC", _utc_stamp(generated)),
        ("Midpoint search interval UTC", f"{search_start} → {search_end}"),
        ("NASA snapshot", catalogue_snapshot or "Unavailable"),
        ("ExoClock snapshot", external_snapshot or "Unavailable"),
        ("Catalogue mode", "All BJD-TDB" if config.catalogue.all_ephemerides else "Default"),
        ("Time zone", obs.timezone),
        ("Telescope", obs.telescope or "Not specified"),
        ("Sky window", f"Az {obs.az_min_deg:g}–{obs.az_max_deg:g}°; alt {obs.alt_min_deg:g}–{obs.alt_max_deg:g}°"),
        ("Preferred altitude", f"{search.preferred_min_alt_deg:g}°"),
        ("Sun altitude limit", f"{search.max_sun_alt_deg:g}°"),
        ("Baseline before / after", f"{search.pre_minutes:g} / {search.post_minutes:g} min"),
        ("Uncertainty padding multiplier", search.uncertainty_sigma),
        ("Sample interval", f"{search.sample_seconds:g} s"),
        ("Timing risk override", config.timing.allow_risk),
        ("Moon separation preference", f"{config.scoring.preferred_moon_separation_deg:g}°"),
    ])
    table = "".join(_table_row(row, i) for i, row in enumerate(rows))
    cards = []
    for i, (row, candidate) in enumerate(zip(rows, candidates, strict=True)):
        chart_html = _chart_html(candidate, config, builders) if builders else ""
        prep = _preparation_html(preparation[i]) if preparation is not None else ""
        cards.append(_event_card(row, i, chart_html, include_all, generated, prep))
    chart_note = ("Charts embedded; expand each observation's chart section." if builders else
                  "Charts omitted by request." if not charts else
                  "Charts unavailable: install the optional Matplotlib plotting extra.")
    empty = '<p class="warning">No events match the current constraints.</p>' if not rows else ""
    document = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>ExoWindow | Observation dashboard</title><style>{CSS}</style></head>
<body><main><header><p class="eyebrow">ExoWindow / v{_h(__version__)}</p>
<h1>Exoplanet observation dashboard</h1><p class="muted">{_h(obs.timezone)} · Offline planning snapshot</p></header>
<p class="warning">Provisional predictions. Cross-check with Swarthmore before observing.
Scores are planning heuristics, not detection probabilities. Calendar events are tentative.</p>
<div class="stats">{stats}</div><details><summary>Search configuration and catalogue provenance</summary>{details}</details>
<h2>Observation candidates</h2><p class="muted">{_h(chart_note)} Click column headings to sort.</p>
<div class="controls"><label>Search target<input id="query" type="search" placeholder="Planet name"></label>
<label>Coverage<select id="visibility"><option value="">All</option><option>complete</option>
<option>transit-only</option><option>partial</option></select></label>
<label>Timing<select id="timing"><option value="">All</option><option>compared</option>
<option>unchecked</option><option>risk</option></select></label>
<button id="reset" type="button">Reset</button><span id="count" aria-live="polite">{len(rows)} candidates</span></div>
{empty}<div class="table-wrap"><table id="candidates"><thead><tr>{headers}</tr></thead>
<tbody>{table}</tbody></table></div><h2>Observation details</h2><div id="events">{''.join(cards)}</div>
<footer>Generated locally by ExoWindow. No external resources. Observing windows and times may
be private. Re-run before observing. Illustrative light curves are not measurements.</footer>
</main><script>{JS}</script></body></html>"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return bool(builders)


def _preparation_html(data: dict) -> str:
    from .preparation import finding_svg

    a = data["acquisition"]
    target = data["target_match"]
    target_label = ("Unverified" if target is None else
                    f'{target["source_id"]} · G={target["g"]:.2f} · offset {target["offset_arcsec"]:.2f}″')
    meta = _pairs([
        ("Instrument", data["instrument"]["name"]),
        ("Nominal field", f'{data["fov_width_deg"]:.2f}° × {data["fov_height_deg"]:.2f}°'),
        ("Pixel scale", _number(data["plate_scale_arcsec"], 2, "″/px")),
        ("Rotation-safe radius", _number(data["safe_radius_arcmin"], 1, "′")),
        ("Parallactic-angle span", _number(data["parallactic_angle_span_deg"], 1, "°")),
        ("Gaia DR3 field", data["gaia_status"]),
        ("Gaia coverage", f'{data.get("gaia_field", "unknown")} · {_number(data.get("gaia_query_radius_deg"), 2, "° radius")}'),
        ("Gaia snapshot", data["gaia_snapshot"] or "Unavailable"),
        ("Gaia provider", data.get("gaia_provider") or "Unavailable"),
        ("Target Gaia match", target_label),
        ("Exposure / nominal cadence", f'{a["exposure_seconds"]:g} / {a["cadence_seconds"]:g} s'),
        ("Nominal frames", a["nominal_frames"]),
        ("Estimated FITS storage", _number(a["estimated_bytes"]/2**30, 2, " GiB")),
        ("With reserve", _number(a["reserved_bytes"]/2**30, 2, " GiB")),
    ])
    warning = "".join(f"<li>{_h(w)}</li>" for w in data["warnings"])
    neighbors = data.get("target_neighbors", [])
    neighbor_rows = "".join("<tr>" + "".join(f"<td>{_h(v)}</td>" for v in
        (s["source_id"], _number(s["g"], 3), _number(s["separation_arcsec"], 2),
         _number(s["separation_nominal_pixels"], 2),
         _number(s["g_flux_ratio"]*100, 3, "%"))) + "</tr>" for s in neighbors)
    neighbor_html = ""
    if neighbors:
        neighbor_html = ('<h3>Target neighbours</h3><div class="table-wrap"><table>'
                         '<thead><tr><th>Gaia DR3 ID</th><th>G</th><th>Separation (″)</th>'
                         '<th>Nominal pixels</th><th>G flux / target</th></tr></thead>'
                         f'<tbody>{neighbor_rows}</tbody></table></div>'
                         '<p class="muted">Catalogue G-band estimate only; not an applied dilution correction.</p>')
    table = "".join("<tr>" + "".join(f"<td>{_h(v)}</td>" for v in
        (s["label"], s["source_id"], _number(s["g"]), _number(s["color"]),
         _number(s["east_arcmin"], 2), _number(s["north_arcmin"], 2),
         _number(s["score"], 1))) + "</tr>" for s in data["comparisons"])
    chart = ""
    if data["gaia_status"] == "available":
        encoded = b64encode(finding_svg(data).encode("utf-8")).decode("ascii")
        chart = (f'<figure><img alt="Gaia finding chart" src="data:image/svg+xml;base64,{encoded}" '
                 'loading="lazy"><figcaption>Catalogue positions, not an actual sky image; '
                 'nominal detector position angle only.</figcaption></figure>')
    checklist = "".join(f"<li>{_h(item)}</li>" for item in data["checklist"])
    return f"""<details><summary>Observation preparation</summary>{meta}
<ul>{warning}</ul>{neighbor_html}<h3>Comparison shortlist (unverified)</h3>
<div class="table-wrap"><table><thead><tr><th>Label</th><th>Gaia DR3 ID</th>
<th>G</th><th>BP-RP</th><th>East (′)</th><th>North (′)</th><th>Score</th></tr></thead>
<tbody>{table}</tbody></table></div>{chart}<h3>Acquisition checklist</h3>
<ul>{checklist}</ul></details>"""
