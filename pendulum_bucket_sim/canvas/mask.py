"""
canvas/mask.py
==============
Normalised elliptical gradient mask generator.

Rasterization Mask Normalization (addresses roadmap review point #6)
---------------------------------------------------------------------
All masks produced by this module satisfy:
    abs(mask.sum() - 1.0) < 1e-6

This is enforced by dividing the raw gradient by its sum after generation.
Without normalisation, every splat leaks or gains volume due to the discrete
pixel grid approximation of a continuous ellipse.

Mask Generation:
    For each pixel (r, c) in the bounding box, compute the normalised
    distance from the ellipse centre along major and minor axes:

        d² = (Δu / a)² + (Δv / b)²

    where (u, v) are coordinates in the rotated ellipse frame.

    The gradient profile is a raised cosine (Gaussian-like but compact):
        profile(d²) = max(0, cos(π/2 * sqrt(d²)))²

    This gives a smooth bell shape that reaches exactly zero at d=1
    (the ellipse boundary), preventing hard edge artifacts.

    After filling all pixels, the mask is divided by its sum:
        mask /= mask.sum()   →  mask.sum() == 1.0  (within float32 precision)
"""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


# ---------------------------------------------------------------------------
# EllipseMaskGenerator
# ---------------------------------------------------------------------------

class EllipseMaskGenerator:
    """
    Generates normalised 2D elliptical gradient masks for splat rasterization.

    All generated masks satisfy mask.sum() == 1.0 (within 1e-6 tolerance).

    Usage:
        gen = EllipseMaskGenerator()

        # Circular splat, radius 5 pixels
        mask, (row0, col0) = gen.generate(
            center_row=100, center_col=150,
            a_px=5.0, b_px=5.0, angle_rad=0.0,
        )

        # Angled ellipse, major axis 10px, minor 4px, rotated 30°
        mask, (row0, col0) = gen.generate(
            center_row=200, center_col=300,
            a_px=10.0, b_px=4.0, angle_rad=math.radians(30),
        )

        # Deposit: canvas.Wet_Volume[row0:row0+mH, col0:col0+mW] += mask * volume
    """

    def generate(
        self,
        center_row: float,
        center_col: float,
        a_px: float,
        b_px: float,
        angle_rad: float = 0.0,
        min_radius_px: float = 1.0,
    ) -> Tuple[np.ndarray, Tuple[int, int]]:
        """
        Generate a normalised elliptical gradient mask.

        Args:
            center_row:   Fractional row coordinate of the splat centre.
            center_col:   Fractional col coordinate of the splat centre.
            a_px:         Semi-major axis length in pixels.
            b_px:         Semi-minor axis length in pixels.
            angle_rad:    Rotation angle of the major axis from the column
                          direction (radians). 0 = horizontal ellipse.
            min_radius_px: Minimum semi-axis clamped (prevents 0-pixel masks).

        Returns:
            Tuple (mask, (row0, col0)):
                mask:       (mH, mW) float32 array with mask.sum() ≈ 1.0
                (row0,col0): Top-left pixel of the mask bounding box in canvas
                             coordinates. Caller adds this offset when depositing.
        """
        a_px = max(float(a_px), min_radius_px)
        b_px = max(float(b_px), min_radius_px)

        # Bounding box (ceil to include all touched pixels)
        half_w = math.ceil(a_px) + 1
        half_h = math.ceil(a_px) + 1   # Use max axis for square bbox

        row0 = int(math.floor(center_row)) - half_h
        col0 = int(math.floor(center_col)) - half_w

        mH = 2 * half_h + 1
        mW = 2 * half_w + 1

        # Pixel grid relative to bbox top-left
        cols = np.arange(mW, dtype=np.float32)
        rows = np.arange(mH, dtype=np.float32)
        gc, gr = np.meshgrid(cols, rows)   # (mH, mW)

        # Offset from splat centre (fractional pixel coordinates)
        dc = gc - (center_col - col0)
        dr = gr - (center_row - row0)

        # Rotate into ellipse frame
        cos_a = math.cos(angle_rad)
        sin_a = math.sin(angle_rad)

        # u = component along major axis, v = component along minor axis
        u =  dc * cos_a + dr * sin_a   # major direction
        v = -dc * sin_a + dr * cos_a   # minor direction

        # Normalised squared distance from centre
        d_sq = (u / a_px) ** 2 + (v / b_px) ** 2   # (mH, mW)

        # Raised-cosine gradient profile: zero outside ellipse (d>1), smooth inside
        d = np.sqrt(np.clip(d_sq, 0.0, None))
        profile = np.where(d <= 1.0, np.cos(0.5 * math.pi * d) ** 2, 0.0)

        # ── NORMALISE (roadmap hard requirement) ─────────────────────────
        total = float(profile.sum())
        if total < 1e-10:
            # Degenerate: single pixel
            mask = np.zeros((mH, mW), dtype=np.float32)
            mask[half_h, half_w] = 1.0
        else:
            mask = (profile / total).astype(np.float32)

        return mask, (row0, col0)

    def validate_normalisation(self, mask: np.ndarray) -> bool:
        """Return True if mask satisfies the normalisation requirement."""
        return abs(float(mask.sum()) - 1.0) < 1e-5
