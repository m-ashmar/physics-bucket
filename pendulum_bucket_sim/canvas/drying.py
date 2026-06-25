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
        mat = canvas.material

        # ── 1. Drying: wet → dry ─────────────────────────────────────
        # Proportional: delta = rate * wet * dt  (slows as wet thins)
        delta = canvas.Wet_Volume * self.drying_rate * dt
        delta = np.minimum(delta, canvas.Wet_Volume)   # Never exceed available

        canvas.Wet_Volume -= delta
        canvas.Dry_Volume += delta

        # ── 2. Porosity diffusion ─────────────────────────────────────
        if mat.porosity > 0.0:
            bleed = canvas.Wet_Volume * mat.porosity * dt

            # 4-neighbour diffusion (wrap-safe using np.roll)
            diffused = (
                np.roll(bleed,  1, axis=0) +   # from row above
                np.roll(bleed, -1, axis=0) +   # from row below
                np.roll(bleed,  1, axis=1) +   # from col left
                np.roll(bleed, -1, axis=1)     # from col right
            ) * 0.25

            canvas.Wet_Volume -= bleed
            canvas.Wet_Volume += diffused
            canvas.Wet_Volume = np.maximum(canvas.Wet_Volume, 0.0)

        # ── 3. Absorption ─────────────────────────────────────────────
        if mat.absorption_rate > 0.0:
            absorbed = canvas.Wet_Volume * mat.absorption_rate * dt
            absorbed = np.minimum(absorbed, canvas.Wet_Volume)
            canvas.Wet_Volume -= absorbed
            # Absorbed volume is lost (gone into substrate)
