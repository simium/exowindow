"""Nominal sensor geometry and acquisition estimates; no hardware control."""

from dataclasses import dataclass
from math import atan, ceil, degrees, floor, hypot, isfinite


@dataclass(frozen=True)
class Instrument:
    # Nominal full-frame S30 Pro telephoto profile, not a measured FITS header.
    name: str = "Seestar S30 Pro (telephoto)"
    focal_length_mm: float = 160.0
    width_px: int = 3840
    height_px: int = 2160
    pixel_um: float = 2.9
    edge_margin_arcmin: float = 5.0
    exposure_seconds: float = 10.0
    overhead_seconds: float = 2.0
    bytes_per_pixel: int = 2
    planes: int = 1
    storage_reserve_fraction: float = 0.20
    # Field query and comparison selection.
    catalogue_faint_g: float = 18.0
    gaia_field: str = "comparison"
    match_radius_arcsec: float = 8.0
    crowding_arcsec: float = 20.0
    blend_delta_g: float = 4.0
    max_delta_g: float = 2.0
    max_delta_color: float = 0.8
    max_ruwe: float = 1.4
    max_comparisons: int = 12

    def __post_init__(self):
        for v in (self.focal_length_mm, self.pixel_um, self.exposure_seconds,
                  self.match_radius_arcsec, self.crowding_arcsec,
                  self.blend_delta_g, self.max_delta_g, self.max_delta_color,
                  self.max_ruwe):
            if not isfinite(v) or v <= 0:
                raise ValueError("Instrument parameters must be finite and positive")
        for v in (self.width_px, self.height_px, self.bytes_per_pixel,
                  self.planes, self.max_comparisons):
            if type(v) is not int or v <= 0:
                raise ValueError("Instrument counts must be positive integers")
        if not 0 <= self.edge_margin_arcmin < self.short_radius_arcmin:
            raise ValueError("Edge margin must be smaller than the sensor half-height")
        if not isfinite(self.overhead_seconds) or self.overhead_seconds < 0:
            raise ValueError("Frame overhead must be nonnegative and finite")
        if not 0 <= self.storage_reserve_fraction <= 10:
            raise ValueError("Invalid storage reserve")
        if not 5 <= self.catalogue_faint_g <= 21:
            raise ValueError("Gaia faint limit must be between G=5 and G=21")
        if self.gaia_field not in ("comparison", "full"):
            raise ValueError("gaia_field must be comparison or full")
        if self.query_radius_deg > 5:
            raise ValueError("Field too large for the bounded Gaia cone query")
        if self.max_comparisons > 100:
            raise ValueError("At most 100 comparison candidates may be labelled")

    @property
    def plate_scale_arcsec(self) -> float:
        return 206264.806247 * self.pixel_um / 1000 / self.focal_length_mm

    @property
    def half_width(self) -> float:
        """Gnomonic plane extent (dimensionless tangent coordinate)."""
        return self.width_px * self.pixel_um / 2000 / self.focal_length_mm

    @property
    def half_height(self) -> float:
        return self.height_px * self.pixel_um / 2000 / self.focal_length_mm

    @property
    def fov_width_deg(self) -> float:
        return 2 * degrees(atan(self.half_width))

    @property
    def fov_height_deg(self) -> float:
        return 2 * degrees(atan(self.half_height))

    @property
    def short_radius_arcmin(self) -> float:
        return 60 * degrees(atan(min(self.half_width, self.half_height)))

    @property
    def safe_radius_arcmin(self) -> float:
        return self.short_radius_arcmin - self.edge_margin_arcmin

    @property
    def query_radius_deg(self) -> float:
        # Extra border for neighbouring stars and typical position shifts.
        margin = max(0.1, self.crowding_arcsec / 3600 + 0.02)
        if self.gaia_field == "comparison":
            # Round outward to 0.05 degrees for stable, practical query sizes.
            return ceil((self.safe_radius_arcmin / 60 + margin) * 20) / 20
        return degrees(atan(hypot(self.half_width, self.half_height))) + margin

    def acquisition(self, duration_seconds: float) -> dict:
        if not isfinite(duration_seconds) or duration_seconds < 0:
            raise ValueError("Invalid acquisition duration")
        cadence = self.exposure_seconds + self.overhead_seconds
        # First exposure starts at t=0; last exposure must finish before end.
        frames = max(0, floor((duration_seconds + self.overhead_seconds) / cadence))
        payload = self.width_px * self.height_px * self.bytes_per_pixel * self.planes
        frame_bytes = 2880 + ceil(payload / 2880) * 2880
        total = frame_bytes * frames
        return {
            "duration_seconds": duration_seconds,
            "exposure_seconds": self.exposure_seconds,
            "cadence_seconds": cadence,
            "nominal_frames": frames,
            "integration_seconds": frames * self.exposure_seconds,
            "frame_bytes": frame_bytes,
            "estimated_bytes": total,
            "reserved_bytes": ceil(total * (1 + self.storage_reserve_fraction)),
        }
