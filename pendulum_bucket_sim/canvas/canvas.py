"""
canvas/canvas.py
================
2D paint accumulation canvas and material configs.

The Canvas holds three float32 arrays of shape (H, W):
    Wet_Volume   — paint that is still wet (m³/pixel)
    Dry_Volume   — paint that has dried (m³/pixel)
    Color_RGB    — (H, W, 3) pixel colour (monochrome white in Phase 3)

World-to-pixel mapping:
    The canvas represents a physical region of WORLD_WIDTH × WORLD_HEIGHT metres.
    Pixel (row, col) maps to world (x, y) via:
        x = (col + 0.5) / W * WORLD_WIDTH  - WORLD_WIDTH/2
        y = (row + 0.5) / H * WORLD_HEIGHT - WORLD_HEIGHT/2
    Impact positions from CollisionDetector are in XZ world coords
    (canvas lies in the Y=canvas_y plane, so x→col and z→row).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from config import CanvasConfig


# ---------------------------------------------------------------------------
# CanvasMaterial
# ---------------------------------------------------------------------------

@dataclass
class CanvasMaterial:
    """
    Physical properties of the canvas substrate.

    These parameters control splat geometry, satellite generation,
    porosity diffusion, and dripping thresholds.

    Attributes:
        name:              Human-readable material name.
        K_critical:        Splash parameter threshold (We·√Re). Below this,
                           no satellite droplets are generated.
        holding_capacity:  Max wet volume per pixel before dripping starts (m³).
        porosity:          Fraction of paint that bleeds into neighbours
                           per frame [0=solid, 1=fully porous].
        grain_bias_vec:    (3,) unit vector giving the direction of grain/fibre
                           bias for spreading. Zero vector = isotropic.
        spread_factor:     Multiplier on β_max spread diameter. Metal > 1,
                           Fabric < 1 (absorbed before spreading).
        absorption_rate:   Fraction of wet volume absorbed into substrate
                           per second (effectively removed from simulation).
    """
    name: str = "Generic"
    K_critical: float = 3000.0
    holding_capacity: float = 1e-7      # m³ per pixel ~ 0.1 µL
    porosity: float = 0.0
    grain_bias_vec: np.ndarray = field(
        default_factory=lambda: np.zeros(3, dtype=np.float64)
    )
    spread_factor: float = 1.0
    absorption_rate: float = 0.0

    def __post_init__(self) -> None:
        self.grain_bias_vec = np.asarray(self.grain_bias_vec, dtype=np.float64)
        n = np.linalg.norm(self.grain_bias_vec)
        if n > 1e-12:
            self.grain_bias_vec /= n

    # ------------------------------------------------------------------
    # Pre-configured material presets
    # ------------------------------------------------------------------

    @classmethod
    def metal(cls) -> "CanvasMaterial":
        """Smooth, non-porous metal. Easy splashing, heavy dripping."""
        return cls(
            name="Metal",
            K_critical=2000.0,
            holding_capacity=5e-9,       # Very low — paint runs quickly
            porosity=0.0,
            spread_factor=1.3,
            absorption_rate=0.0,
        )

    @classmethod
    def fabric(cls) -> "CanvasMaterial":
        """Highly porous fabric. No satellites, fuzzy edges, high absorption."""
        return cls(
            name="Fabric",
            K_critical=6000.0,           # Very hard to splash
            holding_capacity=5e-7,       # Holds a lot before dripping
            porosity=0.15,               # 15% bleed to neighbours per frame
            spread_factor=0.75,          # Paint absorbed before full spread
            absorption_rate=0.05,        # Permanent absorption
        )

    @classmethod
    def wood(cls) -> "CanvasMaterial":
        """Semi-porous wood with directional grain."""
        return cls(
            name="Wood",
            K_critical=3500.0,
            holding_capacity=2e-7,
            porosity=0.05,
            grain_bias_vec=np.array([1.0, 0.0, 0.0]),
            spread_factor=1.0,
            absorption_rate=0.01,
        )

    @classmethod
    def canvas_cloth(cls) -> "CanvasMaterial":
        """Standard artist canvas — the default material."""
        return cls(
            name="Canvas",
            K_critical=3000.0,
            holding_capacity=3e-7,
            porosity=0.03,
            spread_factor=1.0,
            absorption_rate=0.005,
        )


# ---------------------------------------------------------------------------
# Canvas
# ---------------------------------------------------------------------------

class Canvas:
    """
    2D paint accumulation surface.

    Holds the complete state of the painted canvas at any simulation time.
    All arrays are float32 for GPU readiness (Phase 6C).

    Args:
        width_px:    Horizontal resolution in pixels.
        height_px:   Vertical resolution in pixels.
        world_width: Physical width of the canvas (metres).
        world_height: Physical height of the canvas (metres).
        material:    Substrate material (controls splat/drip behaviour).
    """

    def __init__(
        self,
        width_px: int = CanvasConfig.WIDTH_PX,
        height_px: int = CanvasConfig.HEIGHT_PX,
        world_width: float = CanvasConfig.WORLD_WIDTH,
        world_height: float = CanvasConfig.WORLD_HEIGHT,
        material: CanvasMaterial | None = None,
    ) -> None:
        self.W = width_px
        self.H = height_px
        self.world_width = world_width
        self.world_height = world_height
        self.material = material or CanvasMaterial.canvas_cloth()

        # Pixels-per-metre scale factors
        self.px_per_m_x = width_px  / world_width
        self.px_per_m_y = height_px / world_height

        # ── Core paint arrays ─────────────────────────────────────────────
        self.Wet_Volume = np.zeros((height_px, width_px), dtype=np.float32)
        self.Dry_Volume = np.zeros((height_px, width_px), dtype=np.float32)
        # Monochrome white in Phase 3; Phase 4 will extend to full K-M colour
        self.Color_RGB  = np.ones((height_px, width_px, 3), dtype=np.float32)

        # ── Diagnostic counters ───────────────────────────────────────────
        self.total_volume_deposited: float = 0.0
        self.total_splats: int = 0

        # ── ROI Tracking ──────────────────────────────────────────────────
        self.roi_min_r: int = height_px
        self.roi_max_r: int = 0
        self.roi_min_c: int = width_px
        self.roi_max_c: int = 0
        
        # We also need a dirty region for the renderer texture update
        self.dirty_r1: int = height_px
        self.dirty_r2: int = 0
        self.dirty_c1: int = width_px
        self.dirty_c2: int = 0

    # ------------------------------------------------------------------
    # Coordinate transforms
    # ------------------------------------------------------------------

    def world_to_pixel(self, x: float, z: float) -> Tuple[int, int]:
        """
        Convert world-space (x, z) impact position to pixel (row, col).

        The canvas lies in the Y=canvas_y plane. Impact XZ coords map to
        the 2D canvas image (x→column, z→row).

        Returns:
            (row, col) — clamped to valid pixel range.
        """
        col = int((x + self.world_width  / 2) * self.px_per_m_x)
        row = int((z + self.world_height / 2) * self.px_per_m_y)
        col = int(np.clip(col, 0, self.W - 1))
        row = int(np.clip(row, 0, self.H - 1))
        return row, col

    def world_to_pixel_batch(
        self, positions_xz: np.ndarray
    ) -> np.ndarray:
        """
        Batch version: (N, 2) array of (x, z) → (N, 2) array of (row, col).
        """
        cols = ((positions_xz[:, 0] + self.world_width  / 2) * self.px_per_m_x).astype(int)
        rows = ((positions_xz[:, 1] + self.world_height / 2) * self.px_per_m_y).astype(int)
        cols = np.clip(cols, 0, self.W - 1)
        rows = np.clip(rows, 0, self.H - 1)
        return np.stack([rows, cols], axis=1)

    def metres_to_pixels(self, metres: float) -> float:
        """Convert a distance in metres to pixels (average of X and Y scale)."""
        return metres * (self.px_per_m_x + self.px_per_m_y) / 2.0

    def expand_roi(self, margin: int) -> None:
        """Expand the wet ROI bounding box by margin pixels."""
        if self.roi_min_r >= self.roi_max_r or self.roi_min_c >= self.roi_max_c:
            return  # Empty ROI
        self.roi_min_r = max(0, self.roi_min_r - margin)
        self.roi_max_r = min(self.H, self.roi_max_r + margin)
        self.roi_min_c = max(0, self.roi_min_c - margin)
        self.roi_max_c = min(self.W, self.roi_max_c + margin)

    def shrink_roi(self) -> None:
        """Recalculate exact ROI from Wet_Volume to let it shrink as paint dries."""
        active_rows, active_cols = np.where(self.Wet_Volume > 1e-10)
        if len(active_rows) == 0:
            self.roi_min_r = self.H
            self.roi_max_r = 0
            self.roi_min_c = self.W
            self.roi_max_c = 0
        else:
            self.roi_min_r = int(np.min(active_rows))
            self.roi_max_r = int(np.max(active_rows)) + 1
            self.roi_min_c = int(np.min(active_cols))
            self.roi_max_c = int(np.max(active_cols)) + 1

    def mark_texture_dirty(self, r1: int, r2: int, c1: int, c2: int) -> None:
        """Expand the texture dirty region to include the given box."""
        if r1 >= r2 or c1 >= c2:
            return
        self.dirty_r1 = min(self.dirty_r1, r1)
        self.dirty_r2 = max(self.dirty_r2, r2)
        self.dirty_c1 = min(self.dirty_c1, c1)
        self.dirty_c2 = max(self.dirty_c2, c2)

    def clear_dirty_texture(self) -> None:
        """Reset the texture dirty region after upload."""
        self.dirty_r1 = self.H
        self.dirty_r2 = 0
        self.dirty_c1 = self.W
        self.dirty_c2 = 0

    # ------------------------------------------------------------------
    # Volume deposition
    # ------------------------------------------------------------------

    def deposit(
        self,
        mask: np.ndarray,
        row0: int,
        col0: int,
        volume: float,
    ) -> float:
        """
        Deposit `volume` (m³) into the Wet_Volume array using a normalised mask.

        The mask must already be normalised (mask.sum() == 1.0) — the caller
        (EllipseMaskGenerator) guarantees this.

        Args:
            mask:   (mH, mW) float32 normalised distribution mask.
            row0:   Top-left row of the mask bounding box on the canvas.
            col0:   Top-left col of the mask bounding box on the canvas.
            volume: Total volume to deposit (m³).

        Returns:
            Actual volume deposited (may be less if mask clips canvas edge).
        """
        mH, mW = mask.shape

        # Compute the overlap of the mask bbox with the canvas
        r_start = max(0, row0)
        r_end   = min(self.H, row0 + mH)
        c_start = max(0, col0)
        c_end   = min(self.W, col0 + mW)

        if r_start >= r_end or c_start >= c_end:
            return 0.0

        # Local slice of the mask (may be partial at canvas edges)
        mr_start = r_start - row0
        mr_end   = r_end   - row0
        mc_start = c_start - col0
        mc_end   = c_end   - col0
        mask_clip = mask[mr_start:mr_end, mc_start:mc_end]

        # Re-normalise clipped mask so partial-edge splats still conserve volume
        clip_sum = float(mask_clip.sum())
        if clip_sum < 1e-10:
            return 0.0
        mask_clip = mask_clip / clip_sum

        deposited = float(volume)
        self.Wet_Volume[r_start:r_end, c_start:c_end] += (
            mask_clip * deposited
        ).astype(np.float32)

        # Expand ROI
        self.roi_min_r = min(self.roi_min_r, r_start)
        self.roi_max_r = max(self.roi_max_r, r_end)
        self.roi_min_c = min(self.roi_min_c, c_start)
        self.roi_max_c = max(self.roi_max_c, c_end)

        self.total_volume_deposited += deposited
        self.total_splats += 1
        return deposited

    # ------------------------------------------------------------------
    # State accessors
    # ------------------------------------------------------------------

    @property
    def total_volume(self) -> float:
        """Total paint volume currently on canvas (wet + dry)."""
        return float(self.Wet_Volume.sum() + self.Dry_Volume.sum())

    @property
    def wet_fraction(self) -> float:
        """Fraction of total canvas volume that is still wet."""
        total = self.total_volume
        if total < 1e-20:
            return 0.0
        return float(self.Wet_Volume.sum()) / total

    def reset(self) -> None:
        """Clear the canvas to blank state."""
        self.Wet_Volume[:] = 0.0
        self.Dry_Volume[:] = 0.0
        self.Color_RGB[:]  = 1.0
        self.total_volume_deposited = 0.0
        self.total_splats = 0
        self.roi_min_r = self.H
        self.roi_max_r = 0
        self.roi_min_c = self.W
        self.roi_max_c = 0
        self.clear_dirty_texture()

    def __repr__(self) -> str:
        return (
            f"Canvas({self.W}×{self.H}px, {self.world_width}×{self.world_height}m, "
            f"material={self.material.name}, "
            f"splats={self.total_splats}, "
            f"vol={self.total_volume:.3e}m³)"
        )
