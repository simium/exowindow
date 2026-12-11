# ExoWindow — Exoplanet Transit Planner

**Version 0.6.0 — observation preparation; provisional, not scientifically validated.**

CLI-first transit planning for ground-based observers with restricted azimuth and
altitude windows. Designed for small telescopes, including smart telescopes, but
not an instrument-control or photometry pipeline.

## Installation (Ubuntu 24.04)

```sh
sudo apt install python3 python3-venv git unzip
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
cp config.example.toml config.local.toml
# Edit config.local.toml with your site, or use your separately supplied file.
```

Python 3.12 or newer is required. Astropy handles astronomical frames and time
scales, NumPy vectorizes time samples, Requests retrieves CSV, and pytest is used
for development. Matplotlib is optional for runtime plotting (included in the
`dev` extra). No web server or database dependencies.

The local config contains precise coordinates and is ignored by Git. Do not
commit it, even with `git add -f`. Cache and output directories are ignored too.
A user-supplied cache or report located elsewhere must be protected separately.

## Commands

```sh
exowindow --help
exowindow catalogue update
exowindow catalogue status
exowindow plan
exowindow plan --offline --days 7
exowindow plan --offline --target WASP --include-partial
exowindow plan --offline --start 2026-12-10T20:30:00+01:00 --days 30 \
  --csv output/events.csv --json output/events.json \
  --samples output/trajectories.csv
exowindow --config /path/to/config.local.toml --verbose plan --days 3
```

`python -m exowindow` is equivalent to `exowindow`. Global options go before the
subcommand. `--start` is optional (defaults to current UTC time); when given,
it must include a numeric timezone offset or `Z`. The search interval is defined
by midpoints in `[start, start + days)` with days measured as 86400 SI seconds.
Events with requested observation start before the search start are excluded.
Observations may end after the midpoint search interval. For partial observations,
the displayed start/end are the **requested** bounds, not a guarantee of usable
coverage; consult `--samples` to inspect valid portions.

## What the planner does

- Downloads default solutions for confirmed transiting planets from NASA `ps`.
  Opt-in mode downloads all explicitly BJD-TDB rows, including non-default ones.
- Keeps the raw CSV snapshot in a local cache; reports its file modification time
  and rejection counts. A failed automatic refresh may fall back to a cache;
  explicit refresh fails instead. A bad response cannot overwrite a valid cache.
- Accepts only explicitly labelled full BJD_TDB epochs. Ambiguous or unsupported
  time systems, missing required values, and limit/unknown-limit values are
  excluded and counted rather than guessed. Alternative rows are validated independently.
- Computes linear transit midpoints and nominal first/fourth contacts in BJD_TDB.
  Inverts the barycentric correction to obtain topocentric UTC reception times.
- Propagates approximate epoch and period errors in quadrature, using the larger
  absolute asymmetric error and assuming zero covariance. Duration uncertainty
  is included in contact uncertainty when known. Unknown is never reported as 0.
- Samples the entire interval, including endpoints and exact contacts, at a maximum
  configurable spacing (default 60 seconds). Uses pressure=0 geometric altitude
  and clockwise azimuth from true north; supports wraparound and 0–360 degrees.
- Applies Sun-altitude, physical sky-window, depth and Johnson V limits. Optional
  duration and timing-uncertainty limits are in TOML. Preferred altitude is reported
  as a quality flag by default and can be made a hard constraint.
- By default lists only complete events, sorted chronologically. Optional partial
  listing also shows full nominal transits without full baselines (`transit-only`).
- Outputs local timestamps with offsets, UTC timestamps, ICRS target coordinates,
  timings, source reference, uncertainty, sample visibility and basic diagnostics
  via terminal, CSV, JSON and optional detailed sample CSV.

## Configuration and offline mode

See `config.example.toml` for the supported fields. The catalogue path is relative
 to the config file, not the current directory. `--offline` prevents both NASA and
Astropy IERS network access; it requires an existing NASA cache. For historical
or future dates, bundled Earth-orientation tables may be less precise or outside
 their validity interval. Astropy warnings/errors are not suppressed; update
Astropy and its IERS data before critical observations. Astropy uses its built-in
solar-system ephemeris for barycentric correction, with no JPL kernel download.

For tighter photometric selection:

```toml
[search]
require_preferred_alt = true
max_timing_uncertainty_minutes = 15.0
max_observation_hours = 5.0
uncertainty_sigma = 1.0
require_uncertainty = true
```

Merge these keys into your existing `[search]` table (do not duplicate the table).
Default padding is zero; if positive padding is requested, unknown midpoint
uncertainty causes rejection. If duration uncertainty is missing, padding uses
only the known midpoint uncertainty and contact uncertainty remains unknown.

## Tests

```sh
python -m pytest -ra
EXOWINDOW_LIVE=1 python -m pytest -m live -v
```

Unit and synthetic end-to-end tests cover catalogue parsing, caching, uncertainty,
config validation, time conversion, sampling, visibility classification, wraparound
and DST. The live test checks the actual NASA response. Synthetic tests are not
an independent scientific validation. See [docs/validation.md](docs/validation.md).

Build environment result: 19 passed, 2 skipped (Astropy absent, live test opt-in).
The build sandbox lacked package installation and live network access. The
astronomy tests, actual TAP retrieval and Swarthmore comparison must be run on a
networked machine before relying on predictions.

## Limitations and roadmap

M1 is intentionally conservative about data selection. Catalogue freshness is not
an indicator of ephemeris accuracy. Old linear solutions may be wrong; known TTV
systems are rejected by default, unknown TTV status is not a guarantee. A 60-second
sample grid is not proof of continuous visibility between samples. Targets near
obstruction boundaries should have an additional angular safety margin. Catalogue
ICRS coordinates are treated as fixed; proper motion and field-of-view footprint
are not modeled. Site height defaults to 0 m unless specified. No weather,
refraction, detector response, saturation, comparison-star checks, field rotation,
physical sky-background or instrument-specific noise model. Brightness and transit depth alone cannot establish
Seestar photometric feasibility.

Next: independent Swarthmore validation; reference selection and additional time
systems; lunar separation/illumination, airmass and transparent ranking; then HTML,
ICS, plots and eventually a web interface. No GUI until validation is complete.

## Official references

- NASA TAP: https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html
- NASA PS schema: https://exoplanetarchive.ipac.caltech.edu/docs/API_PS_columns.html
- NASA transit caveats: https://exoplanet.ipac.caltech.edu/docs/transit/transit_tips_troubleshoot.html
- Astropy time: https://docs.astropy.org/en/stable/time/
- Swarthmore Transit Finder: https://astro.swarthmore.edu/transits/transits.cgi

MIT license. NASA catalogue data remain subject to the source archive's own
attribution and data-use terms; no live catalogue is distributed in this package.

## Experimental multiple-ephemeris mode (0.2.0)

```sh
exowindow --all-ephemerides catalogue update
exowindow --all-ephemerides catalogue status
exowindow --all-ephemerides plan --offline --days 30 --json output/all.json
```

The global flag precedes the subcommand. Alternatively set `all_ephemerides = true`
under `[catalogue]` in the local TOML. The alternative cache is formed by inserting
`.all` before the configured cache extension (default `.cache/catalogue.all.csv`).
The original default cache and the existing local configuration are untouched.
The experimental diagnostic CSV from earlier is not a full-schema cache.

The all-mode query uses `ps`, `tran_flag=1`, and the literal `BJD-TDB` time-system
label. All other data checks run locally. Duplicate planet names are expected.
One complete source row is selected per planet before photometric or geometric
filtering. Selection minimizes a conservative bound on propagated timing
uncertainty over the requested date range, assuming zero epoch-period covariance.
The approximate selection range uses terrestrial TDB JD endpoints expanded by
0.01 day on each side to cover barycentric light time, and floor/ceil cycle bounds.
Actual predictions and per-event uncertainties still use the original exact engine.
Known uncertainties rank above unknown ones; ties prefer the NASA default then
reference epoch nearest the search midpoint, not necessarily publication date.
If any downloaded row for a planet has a positive TTV flag, all its usable rows
are marked TTV. Flags in rows outside this query are not inspected.

Exports include `default_solution` and source reference. There is no mixing of
periods, epochs, durations or other data from different rows. In this conservative
release, a row lacking depth, magnitude, duration or coordinates is excluded even
if its period and epoch are valid. A different row might pass photometric filters
when the selected row does not; the selector does not optimize for visibility or
depth. No ephemeris disagreement, covariance or nonlinear TTV model is implemented.

Compare both modes with a fixed `--start` and identical search configuration.
Swarthmore validation is still required, especially for newly selected ephemerides.

## v0.2.1: conservative timing screening

The planner remains a linear BJD_TDB model. It now screens visible events
against a small, literature-backed list of known nonlinear systems and a
locally cached ExoClock catalogue. WASP-12 b is blocked by default even if the
NASA row has `ttv_flag=0`: see Yee et al. (2020),
https://doi.org/10.3847/2041-8213/ab5c16. No quadratic ephemeris is fitted or
applied in this release.

Refresh the complementary catalogue explicitly (no change to NASA caches):

```bash
exowindow exoclock update
exowindow exoclock status
exowindow --all-ephemerides plan --offline --days 30 --json output/screened.json
```

The ExoClock snapshot is stored next to the NASA cache as `exoclock.json`.
Plans never download it automatically. If missing, malformed or older than
seven days, the planner can continue offline; comparisons with stale data
cannot receive the `compared` status. Refresh shortly before observing.
The cache is refreshed atomically only after successful parsing. Documentation
and field definitions: https://www.exoclock.space/database/planets .
The API is intended for Ariel targets and does not cover every NASA planet.
Name matching ignores whitespace and case but preserves punctuation and
component identifiers; unmatched names are not guessed.

Timing states in the terminal and exports:

- `compared`: a fresh matched external linear prediction and available O-C
  pass the configured thresholds, and NASA TTV is explicitly false. This is
  not a guarantee of accuracy or an independent UTC conversion validation.
- `unchecked`: no match, stale data, missing usable O-C, or unknown NASA TTV.
  These events remain visible to the user and require manual review.
- `risk`: known nonlinear target, NASA TTV, incompatible periods (over 0.1%),
  large difference between predicted midpoints, ExoClock ALERT priority, or
  large absolute reported O-C. Risky events are logged and excluded by default.

Thresholds (minutes) are configurable in an optional `[timing]` section.
The defaults are 5 minutes for absolute midpoint disagreement, 5 minutes for
absolute O-C and 168 hours for snapshot age. Stale known risks still block.
`--allow-timing-risk` on `plan` deliberately restores flagged events with risk
labels for inspection; it does not override the separate NASA `reject_ttv`
setting. No O-C is treated as an automatic correction; no API special science
flag is assumed because it is not listed in the documented JSON fields.
The known nonlinear list is intentionally incomplete.

For amateur planning, consider `[search]` `uncertainty_sigma = 2.0`,
`max_timing_uncertainty_minutes = 15.0`, and `require_uncertainty = true`,
with 30–60 minute out-of-transit baselines. This pads before visibility checks;
it is not a bound on model error. Your current settings remain unchanged.

The CSV/JSON now include timing state, reasons, external epoch/period/O-C,
snapshot time and conservative input parameter uncertainties. External
linear midpoints are compared in BJD_TDB, not rounded UTC. The original NASA
solution is never silently replaced. See `docs/validation.md` for the
remaining independent Swarthmore comparison.

## v0.3.0: photometric suitability

```sh
exowindow --all-ephemerides plan --offline --days 30 --sort score \
  --csv output/ranked.csv --json output/ranked.json \
  --samples output/ranked-trajectories.csv
```

No extra dependencies or catalogue refresh are required. The optional
`[scoring]` table in config.example.toml documents all defaults. Existing
configurations still work; chronological ordering remains the default.
Set `sort_by = "score"` or use `--sort score` for decreasing suitability.

Airmass uses the Kasten–Young (1989) relative optical approximation,
with geometric altitude as an approximation to apparent altitude:
https://doi.org/10.1364/AO.28.004735 . It is undefined below or at the
geometric horizon; sample CSV cells are blank there. Event min/max/change
refer to above-horizon samples over the entire requested window.
Change means max minus min, not the signed start-to-end difference.

Astropy's built-in solar-system ephemeris supplies topocentric Moon and Sun
positions: https://docs.astropy.org/en/stable/api/astropy.coordinates.get_body.html .
Lunar illumination is the apparent illuminated fraction (0–1) calculated
from Sun–Moon elongation and distances. Target–Moon separation uses both
directions in the same geometric AltAz frame. Moon altitude and separation
are sampled at the existing cadence; no refraction or lunar limb correction.
The terminal Moon column is minimum separation while the Moon's center is
above the geometric horizon, or "down" if it is below throughout. The
optional hard Moon constraint rejects events with any geometrically usable
sample below the preferred separation while the Moon is above the horizon.
It defaults off and does not change the geometric transit classification.

The relative score is a weighted mean of six components in [0,1], multiplied
by 100 and by the fraction of observation time with adjacent valid sample
endpoints. The components use only usable samples for atmosphere and Moon:

- Depth: min(1, depth / depth_reference_percent).
- Brightness: linear from 1 at bright_vmag to 0 at faint_vmag, clipped.
- Airmass: 0.7/max(1, maximum airmass) + 0.3/(1 + airmass range).
- Moon: 1 minus the maximum of illumination × sqrt(max(0, sin(Moon altitude)))
  × min(1, preferred separation / actual separation).
- Timing: 1/(1 + max(midpoint sigma, absolute external disagreement) /
  reference_timing_minutes); unknown sigma scores 0.25, unchecked is capped
  at 0.5, and explicitly allowed timing risk scores 0.
- Practicality: min(1, reference_observation_hours / required hours).

Exports add all component values and unrounded score; the terminal rounds the
score for display. A partial event loses credit for missing usable time, but
a score is not a detection probability or a substitute for complete baselines.
The lunar penalty is a heuristic, not a physical sky-brightness model.
Comparison stars, weather, local sky brightness, saturation, field rotation,
and the actual telescope noise still require manual assessment. Timing risk
screening remains unchanged. Independent Swarthmore timing validation is
still outstanding; cross-check predictions before observing.

## v0.4.0: scientific visualization

Install the plotting extra if you have not installed the development extra:

```sh
python -m pip install -e '.[plots]'
exowindow --all-ephemerides plan --offline --sort score \
  --plots output/plots
```

By default each event gets four plots in both PNG (160 dpi) and SVG. Use
`--plot-format png` or `--plot-format svg` for one format. The event folder
contains the target name, UTC midpoint, orbital cycle and a short target-name
hash, so repeat transits do not overwrite each other. Re-running the same event
overwrites its existing plots. No plot folder is generated unless requested.
The renderer is headless (FigureCanvasAgg); no display or GUI is required.

- `altitude`: sampled target altitude, physical altitude limits, preferred
  altitude, nominal contacts, observation baseline and invalid sample intervals.
- `sky`: north-up clockwise azimuth polar trajectory, physical accessible
  annular sector, preferred altitude ring, start/first contact/mid/fourth
  contact/end markers and valid versus invalid above-horizon samples.
- `lightcurve`: illustrative normalized flux, using the published depth and
  first/fourth contact interval. The assumed ingress/egress slopes each occupy
  10% of the nominal duration; they are not derived from measured contact
  geometry. No limb darkening, finite-exposure integration or noise is modeled.
- `conditions`: airmass, target–Moon separation, lunar illumination, Moon and
  solar altitude with their configured thresholds.

Time charts share a linear elapsed-time coordinate and explicit UTC and local
tick labels (including local UTC offsets to disambiguate DST). Transit contacts
are nominal; dashed lines indicate the midpoint and dotted lines the nominal
first/fourth contacts. Grey/orange shading shows nominal transit and intervals
where either endpoint fails the existing visibility mask. Shaded uncertainty
bands use the exported formal 1-sigma values only when available, not an
independent model-error bound. Actual requested observation bounds include the
configured baselines and any timing padding. The Moon-separation filter is an
event-level filter, not part of the geometric validity mask.

Plots reuse the exact planner samples and never recalculate or modify
ephemerides, scoring or filtering. They are planning illustrations, not
measurements, and do not replace independent Swarthmore verification. Below-
horizon sky positions are omitted from the polar diagram (the time plot still
shows them). Invalid intervals are visualized conservatively from their sampled
endpoints, not a proof of continuous visibility. Generated plots reveal the
observing window and observation times; keep them local if those are private.

## v0.5.0: offline HTML dashboard and calendar

```sh
exowindow --all-ephemerides plan --offline --sort score \
  --html output/report.html --ics output/observations.ics
xdg-open output/report.html
```

The report is a single HTML file with inline CSS/JavaScript, a sortable and
filterable candidate table, detailed local and UTC contact times, coordinates,
timing provenance, score components, observing conditions and individual
calendar downloads. No web server, external assets or internet are needed.
When the existing optional Matplotlib extra is installed, all four plots
are embedded as PNG data URLs; otherwise the report explicitly notes the
absence of charts. Use `--html-no-charts` to skip rendering. Separate
`--plots` exports are independent and optional. No new dependencies.

Calendar export follows RFC 5545 (https://www.rfc-editor.org/rfc/rfc5545):
UTC DTSTART/DTEND, CRLF endings, escaped text, folded UTF-8 content lines and
stable UIDs for identical planet/midpoint predictions. A changed predicted
midpoint may produce a different UID; remove superseded calendar entries
manually. Events are TENTATIVE and include requested baselines and padding.
Complete candidates with no timing-risk flag are exported by default;
unchecked timing is explicitly labelled. Partial/transit-only or timing-risk
candidates are excluded unless `--ics-include-all` is requested; that option
also enables their individual download links in HTML. These calendar options
do not restore candidates excluded by planning: use the existing diagnostic
flags to include them in the plan first. No calendar account is modified;
import the ICS file yourself. There are no automatic reminders.

HTML and calendar files may reveal observing times, target positions, telescope
or sky-window information. Keep these local if private. Precise site latitude,
longitude and height are not included as explicit fields. The dashboard is
a snapshot, not a live forecast; re-run before observing and cross-check
with Swarthmore. Scores and illustrative plots are not measured photometry.

## v0.6.0: observation preparation

First, explicitly download Gaia fields for the planned target (network required):

```sh
exowindow --all-ephemerides plan --target "HAT-P-32 b" --sort score \
  --instrument seestar-s30-pro --prepare --gaia-refresh \
  --prep-json output/preparation.json --finding-charts output/finding \
  --html output/report.html
```

Later, repeat with `--offline` instead of `--gaia-refresh`. Gaia is never
downloaded implicitly; normal planning is unchanged. The cache uses
`.cache/gaia/` beside the NASA cache, keyed by exact cone query.
Missing or failed fields yield an explicit unavailable status; the acquisition
estimates still work. A failed refresh never overwrites an existing field.
The query is pinned to Gaia DR3 for reproducibility, not a claim that DR3
is the latest release. It requests all sources with G <= the configurable
faint limit, not only preselected comparisons, and rejects TAP overflow or
more than 50,000 rows. Lowering the faint cutoff can make crowding incomplete.
The cache has no automatic expiry: it records its retrieval time and release.

The optional `[instrument]` table in config.example.toml supports custom
geometry and acquisition assumptions; the CLI profile overrides that table.
The nominal S30 Pro telephoto geometry uses 160 mm focal length, 3840 × 2160
pixels, 2.9 µm pitch, giving about 3.99° × 2.24° and 3.74 arcsec/pixel.
Sources: https://us.seestar.com/products/seestar-s30-pro and
https://www.sony-semicon.com/en/news/2021/2021062901.html .
The actual saved FITS dimensions, optical calibration, image orientation,
exposure controls and cadence must be checked on the instrument.

Field positions are gnomonic offsets from the NASA coordinates, using Gaia
DR3 J2016 positions and first-order proper motion to the event epoch where
both components are available. No parallax/perspective acceleration.
Target matching is positional only, requiring a nearby clearly closest
source; use `--gaia-target-id SOURCE_ID` for one planned planet to resolve
ambiguity manually. Verify the match against a plate-solved frame.
Gaia G is not Johnson V. Comparison candidates use the matched Gaia target's G
and BP-RP, not its NASA V magnitude. Missing target colour is explicitly flagged.
Candidate cuts include magnitude/colour similarity, RUWE, duplication,
known-variable flag, known proper motion and catalogue-neighbour crowding.
The conservative circle is the short half-field minus a configurable margin,
independent of detector rotation for a centered pointing. The shortlist
score weights brightness (50%), colour (35%) and centrality (15%).
Gaia NOT_AVAILABLE is not evidence of non-variability; crowding is incomplete
below the catalogue cutoff or Gaia resolution. Inspect real FITS and
differential light curves before choosing final comparison stars.

The catalogue finding chart (SVG, also embedded in HTML) is north-up/east-left
with a nominal zero-position-angle rectangle and the rotation-safe circle;
it is not a real image or a prediction of the camera's absolute orientation.
At most 2000 bright sources are displayed, but the complete cached field is used
for screening. Parallactic-angle span is an approximate geometric rotation
indicator for an alt-az mount, not measured detector rotation; near zenith
it is reported as unknown. No drift, mosaics, recentering or EQ-mode tracking
simulation is provided. Check the actual common footprint across the sequence.

Exposure (10 s) and overhead (2 s) are editable planning assumptions, not
device commands or proven SNR-optimal settings. Storage estimates assume
one FITS image plane by default, 16-bit pixels, a 2880-byte header, padded
data blocks, and 20% reserve. Actual header size, extra planes, compression,
dropped frames and calibration files can change storage requirements.
Use `--prep-json` for machine-readable details, `--finding-charts` for
standalone SVG files and `--html` for the integrated preparation panel.
Each event includes an acquisition checklist. No hardware commands are sent.
Independent Swarthmore timing validation remains required.

Gaia DR3 source schema:
https://gea.esac.esa.int/archive/documentation/GDR3/Gaia_archive/chap_datamodel/sec_dm_main_source_catalogue/ssec_dm_gaia_source.html
Gaia programmatic access:
https://www.cosmos.esa.int/web/gaia-users/archive/programmatic-access

Gaia transport: ESA asynchronous TAP is attempted first. On HTTP 408, 429,
500, 502, 503, 504, connection/timeout errors or failed server jobs, the same
DR3 ADQL query is submitted to ARI Heidelberg asynchronously. Server response
snippets and phase transitions are logged for diagnosis. Requests cap at 50,000
rows; a result reaching the cap or reporting overflow is rejected.
Polling is bounded to 300 seconds (individual HTTP requests have separate
timeouts); errors and overflow remain explicit. No magnitude/radius cuts are
silently changed. The successful provider is recorded in the existing cache,
preparation JSON and HTML; older cache entries show unknown provider.
Non-transient HTTP errors and invalid VOTables are not silently retried.
ARI documentation: https://gaia.ari.uni-heidelberg.de/help.html

### Manual Gaia field acquisition (no TAP requests from ExoWindow)

When archive requests time out, export the exact ADQL from an offline plan:

```sh
exowindow --all-ephemerides plan --offline --target "HAT-P-32 b" \
  --instrument seestar-s30-pro --prepare --gaia-query output/field.adql
```

Open https://gea.esac.esa.int/archive/ and sign in if possible. In Search /
Advanced (ADQL), paste the entire exported query unchanged. Execute it as
an asynchronous job. Download the original complete TAP VOTable result,
with no additional row limit or filtering, as output/field.vot. Other DR3
TAP clients can be used if they retain the original QUERY_STATUS metadata.
A TOPCAT re-export that strips TAP status is not accepted. The import needs
a successful QUERY_STATUS and rejects overflow, missing columns, empty
fields, and rows outside the requested cone/magnitude limit.

```sh
exowindow --all-ephemerides plan --offline --target "HAT-P-32 b" \
  --instrument seestar-s30-pro --prepare \
  --gaia-import output/field.vot --gaia-import-query output/field.adql \
  --prep-json output/preparation.json --html output/report.html
```

Use the same instrument and ephemeris selection as when exporting the query.
The query must match exactly. By supplying the file you attest it is the
unmodified complete result of that query. The importer checks membership,
not catalogue completeness or authenticity; manual provenance is explicitly
labelled in the cache and report. The SHA-256 of the original file is stored
in the cache. The snapshot time is import time, not the original download
time. Invalid imports do not overwrite any cache. Subsequent plans reuse
the validated cache without the import flags. This path avoids automatic
TAP calls but cannot make an unavailable archive produce data.

### Optimized comparison field

Default Gaia coverage is now `comparison`: the rotation-safe circle plus a
crowding/position margin, rounded outward to 0.05 degrees. S30 Pro defaults
produce radius 1.15 degrees instead of 2.38647 degrees. The full detector
geometry is unchanged. Choose `--gaia-field full` or `gaia_field = "full"`
in [instrument] to query the full detector including corners. Each query has
its own cache key. Both use a spherical bounding rectangle (RA wraparound
and poles handled) before the exact cone filter. The finding chart labels
comparison-only coverage and shows its boundary; empty corners are not
surveyed. Fast execution is not guaranteed. Import accepts the exact exported
query (ignoring whitespace/case) or a strictly recognized single-rectangle
query with identical cone, columns, magnitude and row limits and bounds
containing the canonical rectangle. The supplied query is stored in the cache;
completeness is still user-attested.

Manual import also accepts original gzip-compressed VOTables (.vot.gz),
without manual decompression. Uncompressed XML is limited to 64 MiB.
The cache retains SHA-256 hashes of both decoded XML and original input
bytes. When the VOTable includes the executed ADQL, it is checked against
the intended field as well as the user-supplied query. The original catalogue
is still required to be complete and unmodified.
Preparation reports enumerate all catalogued neighbours within the target
crowding radius, including sources fainter than the comparison blend cut.
They include G-band flux ratios and nominal pixel separations for inspection;
no dilution correction is applied. These ratios are not instrument-specific
photometry. Finding charts use smaller background symbols and label placement
to improve dense-field readability.


### Practice sessions (v0.6.1)

Find short sessions even when no predicted transit is occurring:


```bash
exowindow --config config.allsky.toml --all-ephemerides practice --offline \
    --start 2026-12-11T19:00:00+01:00 --hours 12 --minutes 30 --limit 10 \
    --json output/practice.json
```

The planner searches the usable cached NASA host records, deduplicates by host,
and selects one highest-scoring complete sampled session per host. The session
must stay within configured altitude, azimuth and darkness bounds; mandatory
preferred altitude and Moon separation are respected. Brightness limit is
retained, but transit depth, duration, TTV, timing uncertainty and ExoClock
filters do not apply. This is not a prediction that a transit is occurring
or absent. No weather or measured instrument precision is inferred.

Practice score = 45% brightness (existing magnitude anchors), 35% atmosphere
(existing worst-airmass/change heuristic), 20% lunar conditions (existing
Moon interference heuristic). Scores are not directly comparable to transit
scores. Search starts are sampled on a grid with spacing no greater than
60 seconds or the configured sample interval (practice requires at least
5 seconds configured); exact session duration is preserved. Search horizon
is at most 24 hours.


```bash
exowindow --config config.allsky.toml --all-ephemerides practice --offline \
    --target HAT-P-32 --minutes 30 --instrument seestar-s30-pro --prepare \
    --prep-json output/practice-preparation.json --finding-charts output/practice-finding
```

Gaia preparation only reads caches for the shortlist. Missing fields are
reported as unavailable, not unsuitable. For a single explicitly selected
target, use the same --gaia-query or --gaia-import / --gaia-import-query
workflow as transit planning. No implicit Gaia downloads. The practice
midpoint is the session midpoint, not an ephemeris midpoint. Preparation
includes nominal acquisition estimates and finding charts where available.
