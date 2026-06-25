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
        self._tmp_flow: Optional[np.ndarray] = None

    def step(self, canvas: Canvas, dt: float) -> None:
        """
        Advance drip simulation by one physics step.

        Only pixels where Wet_Volume > holding_capacity are affected.

        Args:
            canvas:  Canvas to update in-place.
            dt:      Physics time step (seconds).
        """
        c = canvas
        r1, r2 = c.roi_min_r, c.roi_max_r
        c1, c2 = c.roi_min_c, c.roi_max_c
        
        if r1 >= r2 or c1 >= c2:
            return
            
        if self._tmp_flow is None or self._tmp_flow.shape != c.Wet_Volume.shape:
            self._tmp_flow = np.zeros_like(c.Wet_Volume)
            
        holding = c.material.holding_capacity
        wet_roi = c.Wet_Volume[r1:r2, c1:c2]

        # Excess above holding capacity
        excess = wet_roi - holding
        np.maximum(excess, 0.0, out=excess)

        # Compute flow volume this step
        flow = excess
        flow *= (self.drip_factor * dt)
        np.minimum(flow, excess, out=flow)   # Can't drain more than excess

        if float(flow.sum()) < 1e-20:
            return   # Nothing to drip — short-circuit

        # Remove flow from source pixels
        wet_roi -= flow

        # Save flow to tmp buffer so we can safely roll within expanded bounds
        self._tmp_flow[r1:r2, c1:c2] = flow
        
        c.expand_roi(1)
        er1, er2 = c.roi_min_r, c.roi_max_r
        ec1, ec2 = c.roi_min_c, c.roi_max_c
        
        expanded_wet = c.Wet_Volume[er1:er2, ec1:ec2]
        expanded_flow = self._tmp_flow[er1:er2, ec1:ec2]

        # ── Add to downward neighbour ─────────────────────────────────
        main_flow = expanded_flow * (1.0 - self.lateral_spread)
        lateral   = expanded_flow * self.lateral_spread

        # Shift in gravity direction (row+1 = down in image coords)
        shifted_main = np.roll(main_flow, self._gravity_dir, axis=0)
        lat_shifted = np.roll(main_flow, self._gravity_dir, axis=0)

        # Edge pixels: drip flows off the canvas (prevent internal wrap-around)
        if self._gravity_dir == 1:
            shifted_main[0, :] = 0.0
            lat_shifted[0, :] = 0.0
            if er2 == c.H:
                shifted_main[-1, :] = 0.0
                lat_shifted[-1, :] = 0.0
        else:
            shifted_main[-1, :] = 0.0
            lat_shifted[-1, :] = 0.0
            if er1 == 0:
                shifted_main[0, :] = 0.0
                lat_shifted[0, :] = 0.0

        expanded_wet += shifted_main

        # ── Lateral spread ────────────────────────────────────────────
        left  = np.roll(lat_shifted * 0.5, -1, axis=1)
        left[:, -1] = 0.0  # Prevent column wrap-around

        right = np.roll(lat_shifted * 0.5,  1, axis=1)
        right[:, 0] = 0.0  # Prevent column wrap-around

        expanded_wet += lateral * 0.5  # Some stays in column
        expanded_wet += left
        expanded_wet += right

        # Clamp to non-negative (safety guard against floating-point drift)
        np.maximum(expanded_wet, 0.0, out=expanded_wet)
        
        # Clean up tmp buffer for next use
        self._tmp_flow[er1:er2, ec1:ec2] = 0.0

    @property
    def drip_active_pixels(self) -> callable:
        """Return a function to count drip-active pixels on a canvas."""
        def _count(canvas: Canvas) -> int:
            return int(np.sum(canvas.Wet_Volume > canvas.material.holding_capacity))
        return _count
