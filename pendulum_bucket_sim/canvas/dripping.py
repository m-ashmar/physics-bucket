"""
canvas/dripping.py
==================
DrippingModel — gravity-driven paint drip simulation.

Physics: Height-field Shallow-Water Diffusion
---------------------------------------------
When the wet paint volume in a pixel exceeds the canvas material's
holding_capacity, the excess paint flows downward (in the canvas-plane
gravity direction, default: +row direction).

Per-frame update:
    1. Compute excess: excess[i,j] = max(0, Wet[i,j] - holding_capacity)
    2. Flow fraction per step: flow = excess * drip_factor * dt
    3. Deposit flow into the pixel directly below (row+1), with optional
       lateral spread for realistic drip width.

The drip_factor controls how fast paint flows once it becomes mobile.
The lateral_spread parameter (0–1) splits a fraction of each drip into
the two adjacent columns, creating realistic drip shapes.

Roadmap criterion:
    DrippingModel must activate ONLY when Wet_Volume > holding_capacity.
    When all pixels are below threshold, no state change occurs.
"""

from __future__ import annotations

import numpy as np

from canvas.canvas import Canvas


class DrippingModel:
    """
    Gravity-driven drip model for accumulated wet paint.

    Args:
        drip_factor:      Speed of paint flow once mobile (fraction/second).
                          Higher = faster drip. Default 0.5 → 50% excess flows/sec.
        lateral_spread:   Fraction of drip that spreads laterally (0=vertical only,
                          0.3=30% splits into neighbours).
        gravity_direction: 'down' (row+1) or 'up' (row-1). Default 'down'.
    """

    def __init__(
        self,
        drip_factor: float = 0.5,
        lateral_spread: float = 0.1,
        gravity_direction: str = "down",
    ) -> None:
        self.drip_factor = drip_factor
        self.lateral_spread = lateral_spread
        self._gravity_dir = 1 if gravity_direction == "down" else -1

    def step(self, canvas: Canvas, dt: float) -> None:
        """
        Advance drip simulation by one physics step.

        Only pixels where Wet_Volume > holding_capacity are affected.

        Args:
            canvas:  Canvas to update in-place.
            dt:      Physics time step (seconds).
        """
        holding = canvas.material.holding_capacity

        # Excess above holding capacity
        excess = np.maximum(0.0, canvas.Wet_Volume - holding)

        # Compute flow volume this step
        flow = excess * self.drip_factor * dt
        flow = np.minimum(flow, excess)   # Can't drain more than excess

        if float(flow.sum()) < 1e-20:
            return   # Nothing to drip — short-circuit

        # Remove flow from source pixels
        canvas.Wet_Volume -= flow

        # ── Add to downward neighbour ─────────────────────────────────
        main_flow = flow * (1.0 - self.lateral_spread)
        lateral   = flow * self.lateral_spread

        # Shift in gravity direction (row+1 = down in image coords)
        shifted_main = np.roll(main_flow, self._gravity_dir, axis=0)

        # Edge pixels: drip flows off the canvas (paint falls off edge)
        if self._gravity_dir == 1:
            shifted_main[0, :] = 0.0   # Top row can't receive drip from above edge
        else:
            shifted_main[-1, :] = 0.0

        canvas.Wet_Volume += shifted_main

        # ── Lateral spread ────────────────────────────────────────────
        # Split lateral equally left and right of the downward pixel
        lat_shifted = np.roll(main_flow, self._gravity_dir, axis=0)
        left  = np.roll(lat_shifted * 0.5, -1, axis=1)
        right = np.roll(lat_shifted * 0.5,  1, axis=1)

        canvas.Wet_Volume += lateral * 0.5  # Some stays in column
        canvas.Wet_Volume += left
        canvas.Wet_Volume += right

        # Clamp to non-negative (safety guard against floating-point drift)
        np.clip(canvas.Wet_Volume, 0.0, None, out=canvas.Wet_Volume)

    @property
    def drip_active_pixels(self) -> callable:
        """Return a function to count drip-active pixels on a canvas."""
        def _count(canvas: Canvas) -> int:
            return int(np.sum(canvas.Wet_Volume > canvas.material.holding_capacity))
        return _count
