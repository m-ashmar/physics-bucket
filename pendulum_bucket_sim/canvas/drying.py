"""
canvas/drying.py
================
DryingCycle — wet-to-dry paint transition per simulation frame.

Model:
    Each frame, a fraction of the wet paint dries:
        delta = min(Wet_Volume, drying_rate * dt * Wet_Volume)  (proportional)
        Wet_Volume -= delta
        Dry_Volume += delta

    The proportional model (not constant-rate) ensures the drying rate
    naturally slows as the wet layer thins — matching real paint behaviour.

    Optionally, porosity diffusion is applied after drying:
        For each pixel, a fraction of Wet_Volume bleeds to its 4-neighbours.
        This creates fuzzy edges on fabric-like materials.

    Absorption (permanent loss):
        A fraction of Wet_Volume is removed entirely per frame (absorbed
        into the substrate — appropriate for porous materials like fabric).
"""

from __future__ import annotations

import numpy as np

from canvas.canvas import Canvas


class DryingCycle:
    """
    Per-frame drying, porosity diffusion, and absorption model.

    Args:
        drying_rate:  Fraction of wet volume that dries per second.
                      0.001 = 0.1%/s → fully dry in ~1000s.
    """

    def __init__(self, drying_rate: float = 0.001) -> None:
        self.drying_rate = drying_rate
        self._tmp_buffer: Optional[np.ndarray] = None

    def step(self, canvas: Canvas, dt: float) -> None:
        """
        Advance the wet→dry transition by one physics step.

        Steps (in order):
            1. Proportional drying: wet → dry
            2. Porosity diffusion: wet paint bleeds to neighbours
            3. Absorption: permanent removal of wet paint into substrate

        Args:
            canvas:  The Canvas to update in-place.
            dt:      Physics time step (seconds).
        """
        c = canvas
        mat = c.material
        r1, r2 = c.roi_min_r, c.roi_max_r
        c1, c2 = c.roi_min_c, c.roi_max_c
        
        if r1 >= r2 or c1 >= c2:
            return
            
        if self._tmp_buffer is None or self._tmp_buffer.shape != c.Wet_Volume.shape:
            self._tmp_buffer = np.zeros_like(c.Wet_Volume)

        wet_roi = c.Wet_Volume[r1:r2, c1:c2]
        scratch = self._tmp_buffer[r1:r2, c1:c2]

        # ── 1. Drying: wet → dry ─────────────────────────────────────
        # Proportional: delta = rate * wet * dt  (slows as wet thins)
        np.multiply(wet_roi, self.drying_rate * dt, out=scratch)
        np.minimum(scratch, wet_roi, out=scratch)   # Never exceed available

        c.Wet_Volume[r1:r2, c1:c2] -= scratch
        c.Dry_Volume[r1:r2, c1:c2] += scratch

        # ── 2. Porosity diffusion ─────────────────────────────────────
        if mat.porosity > 0.0:
            c.expand_roi(1)
            r1, r2 = c.roi_min_r, c.roi_max_r
            c1, c2 = c.roi_min_c, c.roi_max_c
            wet_roi = c.Wet_Volume[r1:r2, c1:c2]
            
            bleed = wet_roi * (mat.porosity * dt)

            # 4-neighbour diffusion using ROI slices (zero-allocation, wrap-safe)
            diff = self._tmp_buffer[r1:r2, c1:c2]
            diff.fill(0.0)
            
            diff[1:, :] += bleed[:-1, :] * 0.25   # from row above
            diff[:-1, :] += bleed[1:, :] * 0.25   # from row below
            diff[:, 1:] += bleed[:, :-1] * 0.25   # from col left
            diff[:, :-1] += bleed[:, 1:] * 0.25   # from col right

            wet_roi -= bleed
            wet_roi += diff
            np.maximum(wet_roi, 0.0, out=wet_roi)

        # ── 3. Absorption ─────────────────────────────────────────────
        if mat.absorption_rate > 0.0:
            scratch = self._tmp_buffer[r1:r2, c1:c2]
            np.multiply(wet_roi, mat.absorption_rate * dt, out=scratch)
            np.minimum(scratch, wet_roi, out=scratch)
            wet_roi -= scratch
            # Absorbed volume is lost (gone into substrate)
