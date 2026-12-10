# Prediction engine validation protocol (M2 acceptance gate)

**Status: pending. No independent observed or Swarthmore prediction comparison
was executed in the development sandbox.** A BJD round-trip only verifies
internal consistency; it cannot detect every systematic error.

## 1. Verify actual schema and catalogue access

```sh
exowindow catalogue update
EXOWINDOW_LIVE=1 python -m pytest -m live -v
python -m pytest -ra
```

Check that the astronomy suite is not skipped, that reasonable numbers of PS rows
are retrieved, and that rejected time systems and missing fields are logged.
Keep the exact cache snapshot and record the software/dependency versions:

```sh
sha256sum .cache/catalogue.csv
python -m pip freeze > output-dependencies.txt
```

The catalogue contains public astronomy data; the local config is private.

## 2. Compare with the independent Swarthmore Transit Finder

Open https://astro.swarthmore.edu/transits/transits.cgi on a local browser.
First generate a deterministic planning interval (choose any date of interest):

```sh
exowindow plan --offline --start 2026-12-10T00:00:00+01:00 --days 30 \
  --csv output/events.csv --samples output/trajectories.csv
```

Select at least five events across three or more targets, if available. Include
targets with substantially different sky coordinates and periods. If strict
window constraints yield few events, use a temporary private validation config
with a wider sky window and `--include-partial`; do not change production defaults.

### Isolate prediction mathematics from catalogue selection

For each candidate, select **Single object with given ephemeris** in Swarthmore:

- RA: ExoWindow `ra_hms` (or decimal RA hours = `ra_deg / 15`).
- Dec: `dec_dms` (or decimal degrees).
- BJD of mid-transit: `epoch_bjd_tdb`, **not** the predicted midpoint.
- Period: `period_days`.
- Duration: `duration_hours`.
- Depth (ppt): `depth_percent * 10` (1% = 10 ppt).
- Target name: `planet`.
- Observatory: choose manual coordinates in the drop-down, then enter the same
  latitude, longitude and timezone from the private TOML; select UTC output.
- Date window: include the event date and surrounding night.
- Baseline: 0.5 h; uncheck extension by uncertainty for the nominal test.
- Set night definition to Sun altitude -12 degrees and elevation constraints as
  appropriate; use the space-observing option if necessary to expose the raw
  transit timing, then verify the time convention of the displayed output.

Compare nominal ingress, midpoint and egress in **UTC**, not BJD or local time.
Swarthmore display precision can be coarser than ExoWindow's. Use CSV output if
it supplies greater precision; verify the columns/units before parsing.

Suggested initial engineering acceptance criteria (not established accuracy):

- Identical cycle/nominal BJD prediction for identical inputs, within 1 second.
- UTC midpoint and contacts within 60 seconds if displayed to minute precision;
  investigate any larger discrepancy and aim for agreement at the actual output
  resolution. Check rounding, barycentric/topocentric correction, time scale,
  and whether uncertainty is included in displayed bounds.
- Independently check target altitude/azimuth against Stellarium at several
  timestamps with the same site, UTC instant and geometric/no-refraction setting.
  Suggested tolerance 0.2 degrees (investigate larger differences).
- Ensure any event with a sampled point outside the window is not classified
  `complete`. Test both baseline edges, solar twilight and a north-crossing
  azimuth window. Inspect `trajectories.csv`.

Swarthmore does not enforce the same custom azimuth/upper-altitude window, so a
Swarthmore-visible event rejected by ExoWindow can be entirely correct.

### Check catalogue selection separately

Repeat with Swarthmore's NASA Exoplanet Archive target list and filter on the
planet name. The two services may use different references or catalogue snapshots.
A mismatch here is not automatically a numerical prediction bug: record both
published ephemerides, their time systems and propagated uncertainty.

## 3. Record results (do not mark validated until completed)

| Target | Cycle | Reference | BJD residual (s) | UTC mid residual (s) | Ingress/egress residual (s) | Result |
|---|---:|---|---:|---:|---|---|
| Pending | | | | | | NOT RUN |

Repeat across seasons (barycentric correction sign changes), including a DST
boundary and a stale ephemeris. Keep screenshots/CSV evidence privately if they
include personal observatory coordinates. Record versions and catalogue hash.

Before using for a real observation, verify latest published ephemeris, comparison
stars, predicted uncertainty, local visibility, weather and telescope acquisition
settings. M1 uses an illustrative linear orbit and is not a validated photometry
pipeline.

### v0.2.1 timing model screening

The WASP-12 b regression uses the published NASA linear predictions at
2461393.657292 and 2461405.6629153 BJD_TDB, and ExoClock's published linear
parameters (2457368.4973 BJD_TDB, 1.091418859 days). The expected signed
external-minus-NASA difference is approximately -10.4 minutes for each.
Both must be classified risky, even with no external cache because orbital
decay is independently established (Yee et al. 2020,
https://doi.org/10.3847/2041-8213/ab5c16). This is a risk-screening regression,
not an accurate quadratic prediction or a Swarthmore UTC validation.

To test the live schema run `exowindow exoclock update` and inspect the
snapshot with `exowindow exoclock status`. Compare HAT-P-32 b and TOI-3540 A b
with Swarthmore using the original NASA epoch and period, regardless of
whether ExoClock is present. The new guard never changes those parameters.
For diagnostic comparison of rejected events, add `--allow-timing-risk`.
