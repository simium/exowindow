"""Command-line entry point; no UI-specific logic in the planner."""

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import logging
from pathlib import Path
import sys

from .catalogue import load_catalogue
from .config import load_config

LOG = logging.getLogger(__name__)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="exowindow", description=__doc__)
    root.add_argument("--config", type=Path, default=Path("config.local.toml"))
    root.add_argument("--verbose", action="store_true")
    root.add_argument("--all-ephemerides", action="store_true",
                      help="Use alternative BJD-TDB solutions (separate cache)")
    commands = root.add_subparsers(dest="command", required=True)
    catalogue = commands.add_parser("catalogue", help="Manage NASA cache")
    catalogue.add_argument("action", choices=("update", "status"))
    external = commands.add_parser("exoclock", help="Manage ExoClock comparison cache")
    external.add_argument("action", choices=("update", "status"))
    plan = commands.add_parser("plan", help="Predict observable transits")
    mode = plan.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--refresh", action="store_true")
    plan.add_argument("--start", help="ISO timestamp with UTC offset, e.g. "
                      "2026-12-10T18:00:00+00:00")
    plan.add_argument("--days", type=float)
    plan.add_argument("--target", help="Case-insensitive planet name substring")
    plan.add_argument("--include-partial", action="store_true")
    plan.add_argument("--allow-timing-risk", action="store_true",
                      help="Include risky timing models, clearly labelled")
    plan.add_argument("--sort", choices=("time", "score"),
                      help="Sort by time or decreasing photometric suitability")
    plan.add_argument("--csv", type=Path)
    plan.add_argument("--json", type=Path)
    plan.add_argument("--samples", type=Path, help="Export sampled trajectories to CSV")
    plan.add_argument("--plots", type=Path, help="Export observation plots to a directory")
    plan.add_argument("--plot-format", choices=("png", "svg", "both"),
                      default="both", help="Plot file format (default: both)")
    plan.add_argument("--html", type=Path, help="Export a self-contained HTML report")
    plan.add_argument("--html-no-charts", action="store_true",
                      help="Skip embedded plots in the HTML report")
    plan.add_argument("--ics", type=Path, help="Export tentative calendar events")
    plan.add_argument("--ics-include-all", action="store_true",
                      help="Also export partial and timing-risk candidates")
    plan.add_argument("--prepare", action="store_true", help="Prepare observation acquisition")
    plan.add_argument("--instrument", choices=("seestar-s30-pro",),
                      help="Select nominal instrument profile instead of TOML profile")
    gaia_mode = plan.add_mutually_exclusive_group()
    gaia_mode.add_argument("--gaia-refresh", action="store_true",
                           help="Explicitly download Gaia DR3 fields (not with --offline)")
    gaia_mode.add_argument("--gaia-query", type=Path,
                           help="Export exact DR3 ADQL for one selected field")
    gaia_mode.add_argument("--gaia-import", type=Path,
                           help="Import complete original TAP VOTable for one selected field")
    plan.add_argument("--gaia-import-query", type=Path,
                      help="Original exported ADQL file (required with --gaia-import)")
    plan.add_argument("--gaia-field", choices=("comparison", "full"),
                      help="Gaia coverage (default: comparison; full includes detector corners)")
    plan.add_argument("--gaia-target-id", help="Override ambiguous Gaia match; requires one planet")
    plan.add_argument("--prep-json", type=Path, help="Export acquisition and comparison data")
    plan.add_argument("--finding-charts", type=Path, help="Export catalogue finding charts as SVG")
    practice = commands.add_parser("practice", help="Find short observing sessions without transit predictions")
    mode = practice.add_mutually_exclusive_group()
    mode.add_argument("--offline", action="store_true")
    mode.add_argument("--refresh", action="store_true")
    practice.add_argument("--start", help="ISO timestamp with explicit UTC offset; default now")
    practice.add_argument("--hours", type=float, default=12., help="Search horizon in hours (max 24)")
    practice.add_argument("--minutes", type=float, default=30., help="Exact session duration in minutes")
    practice.add_argument("--limit", type=int, default=10)
    practice.add_argument("--target", help="Case-insensitive host or planet name substring")
    practice.add_argument("--json", type=Path)
    practice.add_argument("--prepare", action="store_true", help="Use cached Gaia fields for the shortlist")
    practice.add_argument("--instrument", choices=("seestar-s30-pro",))
    practice.add_argument("--prep-json", type=Path)
    practice.add_argument("--finding-charts", type=Path)
    gaia = practice.add_mutually_exclusive_group()
    gaia.add_argument("--gaia-query", type=Path)
    gaia.add_argument("--gaia-import", type=Path)
    practice.add_argument("--gaia-import-query", type=Path)
    return root


def parse_start(value: str | None) -> datetime:
    if value is None:
        return datetime.now(timezone.utc)
    result = datetime.fromisoformat(value)
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("--start requires an explicit timezone offset or Z")
    return result.astimezone(timezone.utc)


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(levelname)s: %(message)s")
    try:
        config = load_config(args.config)
        if args.all_ephemerides:
            config = replace(config, catalogue=replace(
                config.catalogue, all_ephemerides=True))
        from . import exoclock

        if args.command == "plan":
            preparation_requested = args.prepare or args.prep_json or args.finding_charts
            if bool(args.gaia_import) != bool(args.gaia_import_query):
                raise ValueError("--gaia-import and --gaia-import-query must be used together")
            if (args.gaia_refresh or args.gaia_query or args.gaia_import
                    or args.gaia_target_id or args.instrument or args.gaia_field) and not preparation_requested:
                raise ValueError("Instrument/Gaia options require --prepare, --prep-json or --finding-charts")
            if args.gaia_refresh and args.offline:
                raise ValueError("--gaia-refresh cannot be combined with --offline")
            if args.instrument:
                from .instrument import Instrument
                config = replace(config, instrument=Instrument())
            if preparation_requested and config.instrument is None:
                raise ValueError("Select --instrument seestar-s30-pro or configure [instrument]")
            if args.gaia_field:
                config = replace(config, instrument=replace(config.instrument, gaia_field=args.gaia_field))

        if args.command == "plan" and args.plots:
            try:
                from .plots import export_plots
            except ImportError as exc:
                raise RuntimeError(
                    "Plotting requires Matplotlib; install with "
                    "python -m pip install -e '.[plots]'"
                ) from exc

        external_path = config.catalogue.cache_path.with_name("exoclock.json")
        if args.command == "exoclock":
            external = (exoclock.update(external_path) if args.action == "update"
                        else exoclock.load(external_path))
            LOG.info("ExoClock: %d entries, snapshot %s; stale=%s",
                     len(external.entries), external.downloaded_at.isoformat(),
                     external.stale(config.timing.max_cache_age_hours))
            return 0
        if args.command == "catalogue":
            snapshot = load_catalogue(config.catalogue,
                                      offline=args.action == "status",
                                      refresh=args.action == "update")
        else:
            snapshot = load_catalogue(config.catalogue, offline=args.offline,
                                      refresh=args.refresh)
        LOG.info("Catalogue: %d rows, %d usable, snapshot %s", snapshot.raw_count,
                 len(snapshot.planets), snapshot.downloaded_at.isoformat())
        LOG.info("Catalogue mode: %s; %d unique usable planets; cache %s",
                 "all BJD-TDB" if config.catalogue.all_ephemerides else "default",
                 len({p.name for p in snapshot.planets}),
                 config.catalogue.active_cache_path)
        for reason, count in snapshot.skipped.most_common():
            LOG.info("Skipped %d: %s", count, reason)
        if args.command == "catalogue":
            return 0
        from astropy.time import Time, TimeDelta
        from astropy.utils import iers
        from .output import export, export_samples, print_table, record
        from .planner import plan

        # Disable IERS downloads in offline mode; bundled IERS data may be stale.
        iers.conf.auto_download = not args.offline
        if args.command == "practice":
            from .practice import run
            return run(args, snapshot.planets, config,
                       Time(parse_start(args.start), scale="utc"))
        if args.days is not None:
            config = replace(config, search=replace(config.search, days=args.days))
        start = Time(parse_start(args.start), scale="utc")
        end = start + TimeDelta(config.search.days, format="jd")
        planets = snapshot.planets
        if args.target:
            planets = [p for p in planets if args.target.casefold() in p.name.casefold()]
        if config.catalogue.all_ephemerides:
            from .selection import select_ephemerides

            before = len(planets)
            planets = select_ephemerides(planets, start.tdb.jd, end.tdb.jd)
            LOG.info("Selected %d solutions from %d usable rows; %d non-default",
                     len(planets), before,
                     sum(p.default_solution is False for p in planets))
        LOG.info("Planning %s to %s UTC; output zone %s", start.isot, end.isot,
                 config.observatory.timezone)
        external = None
        try:
            external = exoclock.load(external_path)
        except (OSError, ValueError, TypeError, KeyError) as exc:
            LOG.warning("ExoClock unavailable (%s); run exowindow exoclock update", exc)
        if external and external.stale(config.timing.max_cache_age_hours):
            LOG.warning("ExoClock snapshot is stale; refresh before observing")
        if args.allow_timing_risk:
            config = replace(config, timing=replace(config.timing, allow_risk=True))
        if args.sort:
            config = replace(config, scoring=replace(config.scoring, sort_by=args.sort))
        candidates, rejected = plan(planets, start, end, config,
                                    include_partial=args.include_partial,
                                    external=external)
        rows = [record(candidate, config) for candidate in candidates]
        print_table(rows)
        for reason, count in rejected.most_common():
            LOG.info("Rejected %d: %s", count, reason)
        if args.csv:
            export(rows, args.csv, "csv")
        if args.json:
            export(rows, args.json, "json")
        if args.samples:
            export_samples(candidates, args.samples, config)
        if args.plots:
            paths = export_plots(candidates, config, args.plots, args.plot_format)
            LOG.info("Wrote %d plot files to %s", len(paths), args.plots)
        preparation = None
        if preparation_requested:
            from .preparation import prepare, export_preparation, export_finding_charts

            if args.gaia_target_id and len({c.transit.planet.name for c in candidates}) != 1:
                raise ValueError("--gaia-target-id requires exactly one candidate planet")
            if args.gaia_target_id and not args.gaia_target_id.isascii():
                raise ValueError("Invalid Gaia target source ID")
            if args.gaia_target_id and not args.gaia_target_id.isdigit():
                raise ValueError("Invalid Gaia target source ID")
            if args.gaia_query or args.gaia_import:
                from .gaia import query, import_field

                fields = {(c.transit.planet.name, c.transit.planet.ra_deg,
                           c.transit.planet.dec_deg) for c in candidates}
                if len(fields) != 1:
                    raise ValueError("Gaia query export/import requires exactly one selected planet field")
                _, ra, dec = fields.pop()
                if args.gaia_query:
                    args.gaia_query.parent.mkdir(parents=True, exist_ok=True)
                    args.gaia_query.write_text(query(ra, dec, config.instrument) + "\n",
                                               encoding="utf-8")
                    LOG.info("Wrote exact Gaia ADQL to %s", args.gaia_query)
                else:
                    import_field(config.catalogue.cache_path.parent / "gaia",
                                 ra, dec, config.instrument, args.gaia_import,
                                 args.gaia_import_query)
            preparation = prepare(candidates, config, refresh=args.gaia_refresh,
                                  target_id=args.gaia_target_id)
            for item in preparation:
                LOG.info("Preparation %s: Gaia %s, %d comparisons, %d nominal frames, %.2f GiB reserved",
                         item["planet"], item["gaia_status"], len(item["comparisons"]),
                         item["acquisition"]["nominal_frames"],
                         item["acquisition"]["reserved_bytes"]/2**30)
            if args.prep_json:
                export_preparation(preparation, args.prep_json)
            if args.finding_charts:
                count = export_finding_charts(preparation, args.finding_charts)
                LOG.info("Wrote %d finding charts to %s", count, args.finding_charts)
        if args.html or args.ics:
            from .reports import export_html, export_calendar

            generated = datetime.now(timezone.utc)
            if args.html:
                embedded = export_html(
                    rows, candidates, config, args.html,
                    charts=not args.html_no_charts, preparation=preparation,
                    include_all=args.ics_include_all, generated_at=generated,
                    search_start=start.utc.isot + "Z",
                    search_end=end.utc.isot + "Z",
                    catalogue_snapshot=snapshot.downloaded_at.isoformat(),
                    external_snapshot=external.downloaded_at.isoformat() if external else None,
                )
                if rows and not embedded and not args.html_no_charts:
                    LOG.warning("HTML report has no embedded charts; install .[plots]")
                LOG.info("Wrote HTML report to %s", args.html)
            if args.ics:
                count = export_calendar(rows, args.ics, include_all=args.ics_include_all,
                                        generated_at=generated)
                LOG.info("Wrote %d tentative calendar events to %s", count, args.ics)
        LOG.warning("Predictions are provisional; cross-check with Swarthmore.")
        return 0
    except (OSError, ValueError, RuntimeError, TypeError, KeyError, ImportError) as exc:
        LOG.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
