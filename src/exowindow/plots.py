"""Headless observation plots from existing, unmodified planner samples."""

from datetime import timezone, tzinfo
from hashlib import sha256
from pathlib import Path
import re
from textwrap import wrap
from typing import Literal
from zoneinfo import ZoneInfo

import astropy.units as u
from astropy.time import Time, TimeDelta
import numpy as np
from numpy.typing import NDArray
from matplotlib.axes import Axes
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from .config import Config
from .planner import Candidate

PlotFormat = Literal["png", "svg", "both"]
BLUE = "#23669d"
GREEN = "#227c65"
ORANGE = "#c46a24"
GREY = "#64748b"


def minutes_since(times: Time, origin: Time) -> NDArray[np.float64]:
    return np.asarray((times - origin).to_value(u.min), dtype=float)


def time_labels(origin: Time, offsets: NDArray[np.float64],
                zone: tzinfo) -> list[str]:
    """Format elapsed-time ticks with dates and explicit UTC offsets."""
    times = origin + TimeDelta(offsets * 60, format="sec")
    return [t.strftime("%m-%d\n%H:%M %z")
            for t in times.utc.to_datetime(timezone=zone)]


def azimuth_sector(lower: float, upper: float) -> NDArray[np.float64]:
    """A continuous clockwise arc, including north-crossing windows."""
    if lower == 0 and upper == 360:
        span = 360.0
    else:
        span = (upper - lower) % 360.0
    return np.deg2rad(np.linspace(lower, lower + span, 361))


def illustrative_flux(offsets: NDArray[np.float64], ingress: float,
                      egress: float, depth_percent: float,
                      ramp_fraction: float = 0.1) -> NDArray[np.float64]:
    """Trapezoid, not a fitted model: depth in percent, ramp per contact."""
    if not ingress < egress or not 0 < ramp_fraction <= 0.5:
        raise ValueError("Invalid illustrative transit duration or ramp")
    if not 0 < depth_percent <= 100:
        raise ValueError("Invalid illustrative transit depth")
    ramp = (egress - ingress) * ramp_fraction
    shape = np.clip(np.minimum((offsets - ingress) / ramp,
                               (egress - offsets) / ramp), 0.0, 1.0)
    return 1.0 - depth_percent / 100.0 * shape


def event_folder(candidate: Candidate) -> str:
    event = candidate.transit
    name = event.planet.name
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "-", name).strip("-_")[:64] or "target"
    stamp = event.mid.utc.to_datetime(timezone=timezone.utc).strftime(
        "%Y%m%dT%H%M%SZ")
    digest = sha256(name.encode("utf-8")).hexdigest()[:10]
    return f"{slug}-{stamp}-cycle{event.cycle}-{digest}"


def _figure(candidate: Candidate, config: Config, subtitle: str,
            size: tuple[float, float]) -> Figure:
    fig = Figure(figsize=size, layout="constrained", facecolor="white")
    FigureCanvasAgg(fig)
    event = candidate.transit
    zone = ZoneInfo(config.observatory.timezone)
    mid = event.mid.utc.to_datetime(timezone=zone)
    # Separate the subject, plot type and status into short lines. On narrow
    # figures, wrap long catalogue names as well as unusually long subtitles.
    width = max(24, int(size[0] * 6))
    lines = (
        f"{event.planet.name} | {mid:%Y-%m-%d %H:%M %Z}",
        subtitle,
        f"{candidate.visibility.status} | "
        f"score {candidate.quality.score:.1f}/100 | timing {candidate.timing.status}",
    )
    title = fig.suptitle(
        "\n".join(part for line in lines for part in wrap(line, width=width)),
        fontsize=12, fontweight="semibold", parse_math=False)
    # Character counts alone do not account for different glyph widths.
    # Measure with Agg and shrink only if a line still exceeds the canvas.
    available = fig.bbox.width * 0.94
    actual = title.get_window_extent(fig.canvas.get_renderer()).width
    if actual > available:
        title.set_fontsize(title.get_fontsize() * available / actual)
    return fig


def _contact_offsets(candidate: Candidate) -> tuple[float, float, float]:
    event, vis = candidate.transit, candidate.visibility
    return tuple(float(minutes_since(t, vis.start))
                 for t in (event.ingress, event.mid, event.egress))


def _time_axis(ax: Axes, candidate: Candidate, config: Config, *,
               local: bool = True, utc: bool = True) -> None:
    vis = candidate.visibility
    end = float(minutes_since(vis.end, vis.start))
    ticks = np.linspace(0.0, end, 5)
    ax.set_xlim(0, end)
    ax.set_xticks(ticks)
    if local:
        zone = ZoneInfo(config.observatory.timezone)
        ax.set_xticklabels(time_labels(vis.start, ticks, zone), fontsize=8)
        ax.set_xlabel(f"Local time ({config.observatory.timezone})")
    else:
        ax.tick_params(axis="x", labelbottom=False)
    if utc:
        top = ax.secondary_xaxis("top")
        top.set_xticks(ticks, labels=time_labels(vis.start, ticks, timezone.utc),
                       fontsize=8)
        top.set_xlabel("UTC")


def _timeline(ax: Axes, candidate: Candidate, *, uncertainty: bool = False,
              labels: bool = False) -> None:
    event, vis = candidate.transit, candidate.visibility
    x = minutes_since(vis.times, vis.start)
    first, mid, fourth = _contact_offsets(candidate)
    ax.axvspan(first, fourth, color=GREY, alpha=0.11,
               label="Nominal transit" if labels else None, zorder=0)
    # Merge adjacent intervals; either failed endpoint makes that interval
    # uncertain/unusable. Do not imply continuous validation between samples.
    invalid = ~(vis.valid[:-1] & vis.valid[1:])
    edges = np.flatnonzero(np.diff(np.r_[False, invalid, False]))
    for i, (start, stop) in enumerate(zip(edges[::2], edges[1::2], strict=True)):
        ax.axvspan(x[start], x[stop], color=ORANGE, alpha=0.16,
                   label="Invalid sampled interval" if labels and i == 0 else None,
                   zorder=0)
    if uncertainty:
        for i, (contact, sigma) in enumerate(
                ((first, event.contact_sigma_minutes),
                 (fourth, event.contact_sigma_minutes))):
            if sigma is not None and sigma > 0:
                ax.axvspan(contact - sigma, contact + sigma, color=BLUE, alpha=0.17,
                           label="Contact ±1σ" if labels and i == 0 else None)
        sigma = event.timing_sigma_minutes
        if sigma is not None and sigma > 0:
            ax.axvspan(mid - sigma, mid + sigma, color=GREEN, alpha=0.15,
                       label="Midpoint ±1σ" if labels else None)
    ax.axvline(first, color=GREY, linestyle=":", linewidth=1.1,
               label="First/fourth contact" if labels else None)
    ax.axvline(fourth, color=GREY, linestyle=":", linewidth=1.1)
    ax.axvline(mid, color=GREY, linestyle="--", linewidth=1.0,
               label="Mid-transit" if labels else None)
    ax.grid(axis="y", alpha=0.22)


def altitude_plot(candidate: Candidate, config: Config) -> Figure:
    vis, obs = candidate.visibility, config.observatory
    fig = _figure(candidate, config, "Target altitude", (10.4, 5.2))
    ax = fig.subplots()
    x = minutes_since(vis.times, vis.start)
    _timeline(ax, candidate, uncertainty=True, labels=True)
    ax.axhspan(obs.alt_min_deg, obs.alt_max_deg, color=GREEN, alpha=0.07,
               label="Physical altitude range")
    ax.axhline(obs.alt_min_deg, color=GREEN, linewidth=1)
    ax.axhline(obs.alt_max_deg, color=GREEN, linewidth=1)
    ax.axhline(config.search.preferred_min_alt_deg, color=GREEN, linestyle="--",
               label="Preferred minimum")
    ax.plot(x, vis.altitude, color=BLUE, linewidth=2, label="Target")
    ax.scatter(x[~vis.valid], vis.altitude[~vis.valid], color=ORANGE, s=12,
               label="Invalid sample" if np.any(~vis.valid) else None, zorder=4)
    ax.set_ylabel("Geometric altitude (°)")
    ax.set_ylim(min(0.0, float(np.min(vis.altitude)) - 3.0), 90.0)
    _time_axis(ax, candidate, config)
    ax.legend(loc="best", fontsize=8, ncol=2)
    return fig


def sky_plot(candidate: Candidate, config: Config) -> Figure:
    event, vis, obs = candidate.transit, candidate.visibility, config.observatory
    fig = _figure(candidate, config, "Sky trajectory (above horizon only)", (7.5, 7.5))
    ax = fig.add_subplot(projection="polar")
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 90)
    ax.set_thetagrids(np.arange(0, 360, 45),
                     ["N", "NE", "E", "SE", "S", "SW", "W", "NW"])
    ax.set_rgrids([10, 20, 40, 60, 80, 90],
                  ["80°", "70°", "50°", "30°", "10°", "0°"])
    ax.set_rlabel_position(20)
    theta = azimuth_sector(obs.az_min_deg, obs.az_max_deg)
    ax.fill_between(theta, 90 - obs.alt_max_deg, 90 - obs.alt_min_deg,
                    color=GREEN, alpha=0.19, label="Physical sky window")
    preferred = max(obs.alt_min_deg, config.search.preferred_min_alt_deg)
    if preferred <= obs.alt_max_deg:
        ax.fill_between(theta, 90 - obs.alt_max_deg, 90 - preferred,
                        color=GREEN, alpha=0.20, label="Preferred altitude")
    ax.plot(np.linspace(0, 2 * np.pi, 361),
            np.full(361, 90 - config.search.preferred_min_alt_deg),
            color=GREEN, linestyle="--", linewidth=1, label="_nolegend_")
    az = np.unwrap(np.deg2rad(vis.azimuth))
    radius = 90 - vis.altitude
    above = vis.altitude >= 0
    ax.plot(az, np.where(above, radius, np.nan), color=GREY,
            linewidth=1.4, label="Sampled path")
    good = above & vis.valid
    bad = above & ~vis.valid
    ax.plot(az, np.where(good, radius, np.nan), color=BLUE, linewidth=2.3)
    ax.scatter(az[good], radius[good], color=BLUE, s=6, label="Valid")
    if np.any(bad):
        ax.scatter(az[bad], radius[bad], color=ORANGE, s=14, label="Invalid")
    markers = ((vis.start, "Start", "s"), (event.ingress, "First contact", "^"),
               (event.mid, "Midpoint", "o"), (event.egress, "Fourth contact", "v"),
               (vis.end, "End", "X"))
    for time, label, marker in markers:
        index = int(np.argmin(np.abs(minutes_since(vis.times, time))))
        if above[index]:
            ax.scatter(az[index], radius[index], s=56, marker=marker,
                       facecolor="white", edgecolor=BLUE if good[index] else ORANGE,
                       linewidth=1.6, zorder=5, label=label)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.07),
              ncol=3, fontsize=8)
    return fig


def lightcurve_plot(candidate: Candidate, config: Config) -> Figure:
    vis, event = candidate.visibility, candidate.transit
    fig = _figure(candidate, config, "Illustrative light curve — not measured data",
                  (10.4, 5.2))
    ax = fig.subplots()
    end = float(minutes_since(vis.end, vis.start))
    first, mid, fourth = _contact_offsets(candidate)
    ramp = (fourth - first) * 0.1
    x = np.unique(np.r_[np.linspace(0, end, 500), first, first + ramp,
                        mid, fourth - ramp, fourth])
    depth = event.planet.depth_percent
    flux = illustrative_flux(x, first, fourth, depth)
    _timeline(ax, candidate, uncertainty=True, labels=True)
    ax.plot(x, flux, color=BLUE, linewidth=2.2, label="Illustrative trapezoid")
    ax.set_ylabel("Normalized relative flux")
    ax.set_ylim(1 - 1.25 * depth / 100, 1 + 0.25 * depth / 100)
    ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.text(0.02, 0.04, f"Depth: {depth:.3f}% | Assumed ramps: 10% of transit each",
            transform=ax.transAxes, fontsize=9)
    _time_axis(ax, candidate, config)
    ax.legend(loc="best", fontsize=8, ncol=2)
    return fig


def conditions_plot(candidate: Candidate, config: Config) -> Figure:
    vis, q = candidate.visibility, candidate.quality
    fig = _figure(candidate, config, "Observing conditions", (10.4, 9.0))
    axes = fig.subplots(4, 1, sharex=True)
    x = minutes_since(vis.times, vis.start)
    for i, ax in enumerate(axes):
        _timeline(ax, candidate, labels=i == 0)
    axes[0].plot(x, q.airmass, color=BLUE, label="Target")
    axes[0].set_ylabel("Airmass")
    axes[1].plot(x, q.moon_separation, color=BLUE, label="Moon separation")
    axes[1].axhline(config.scoring.preferred_moon_separation_deg,
                    color=ORANGE, linestyle="--", label="Preferred separation")
    axes[1].set_ylim(0, 180)
    axes[1].set_ylabel("Separation (°)")
    axes[2].plot(x, 100 * q.moon_illumination, color=BLUE, label="Illuminated disc")
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel("Moon lit (%)")
    axes[3].plot(x, q.moon_altitude, color=BLUE, label="Moon")
    axes[3].plot(x, vis.sun_altitude, color=ORANGE, label="Sun")
    axes[3].axhline(0, color=GREY, linewidth=1, label="Horizon")
    axes[3].axhline(config.search.max_sun_alt_deg, color=ORANGE,
                    linestyle="--", label="Sun limit")
    axes[3].set_ylim(-90, 90)
    axes[3].set_ylabel("Altitude (°)")
    for ax in axes:
        ax.legend(loc="best", fontsize=8, ncol=2)
    # Shared axes share locator/formatter; set labels only on the bottom axes.
    _time_axis(axes[0], candidate, config, local=False)
    for ax in axes[1:-1]:
        ax.tick_params(axis="x", labelbottom=False)
    _time_axis(axes[-1], candidate, config, utc=False)
    return fig


def export_plots(candidates: list[Candidate], config: Config, directory: Path,
                 plot_format: PlotFormat = "both") -> list[Path]:
    """Write all requested figures without a display or pyplot global state."""
    if plot_format not in ("png", "svg", "both"):
        raise ValueError("Unsupported plot format")
    formats = ("png", "svg") if plot_format == "both" else (plot_format,)
    builders = (("altitude", altitude_plot), ("sky", sky_plot),
                ("lightcurve", lightcurve_plot), ("conditions", conditions_plot))
    paths = []
    for candidate in candidates:
        folder = directory / event_folder(candidate)
        folder.mkdir(parents=True, exist_ok=True)
        for name, builder in builders:
            fig = builder(candidate, config)
            try:
                for fmt in formats:
                    path = folder / f"{name}.{fmt}"
                    fig.savefig(path, format=fmt, dpi=160)
                    paths.append(path)
            finally:
                fig.clear()
    return paths
