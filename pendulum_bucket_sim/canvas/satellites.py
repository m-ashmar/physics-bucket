"""
canvas/satellites.py
====================
SecondaryDropletEmitter — generates satellite droplets when K > K_critical.

Physics (from impact_physics_design.md)
----------------------------------------
When K = We·√Re > K_critical:

  1. Mass reduction: The primary splat volume is reduced by a fraction
     proportional to excess energy above threshold.

  2. Number of satellites:
        N = round(N_max * (K - K_critical) / K_critical)
        Clamped to [1, N_max].

  3. Kinematics:
     a) Normal impact (v_t ≈ 0): 360° corona spray.
            θ_i = 2π * i / N  (uniform azimuth)
            v_sat = v_corona * [cos θ_i, 0, sin θ_i]  (outward radially)

     b) Angled impact (v_t > 0): Forward cone.
            Satellites inherit tangential_fraction of v_t.
            Cone half-angle = cone_angle_rad (default 30°).
            v_sat = v_t_dir * v_t * tangential_fraction
                  + random_in_cone * v_corona

  4. Each satellite is injected back into the ParticleSystem as a new
     particle at the canvas position (y = canvas_y) with upward or
     forward velocity — it will re-impact the canvas and generate smaller
     secondary splats.

The emitter returns a list of satellite dicts (position, velocity, mass,
radius) that the caller passes to ParticleSystem.emit_batch().
"""

from __future__ import annotations

import math
from typing import List, Optional

import numpy as np

from canvas.canvas import CanvasMaterial
from config import CanvasConfig


# ---------------------------------------------------------------------------
# SecondaryDropletEmitter
# ---------------------------------------------------------------------------

class SecondaryDropletEmitter:
    """
    Generates satellite droplets for high-energy impacts (K > K_critical).

    Args:
        canvas_y:             World Y coordinate of the canvas plane.
        N_max:                Maximum satellites per splash event.
        corona_speed:         Outward speed for corona satellites (m/s).
        tangential_fraction:  Fraction of v_t inherited by forward-cone satellites.
        cone_angle_rad:       Half-angle of the forward cone (radians).
        satellite_mass_frac:  Fraction of primary mass distributed to satellites.
        rng_seed:             Random seed for reproducibility.
    """

    def __init__(
        self,
        canvas_y: float = CanvasConfig.CANVAS_Z,
        N_max: int = 12,
        corona_speed: float = 0.8,
        tangential_fraction: float = 0.6,
        cone_angle_rad: float = math.radians(30.0),
        satellite_mass_frac: float = 0.15,
        rng_seed: Optional[int] = None,
    ) -> None:
        self.canvas_y = canvas_y
        self.N_max = N_max
        self.corona_speed = corona_speed
        self.tangential_fraction = tangential_fraction
        self.cone_angle_rad = cone_angle_rad
        self.satellite_mass_frac = satellite_mass_frac
        self._rng = np.random.default_rng(rng_seed)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(
        self,
        impact_pos: np.ndarray,       # (3,) world XYZ
        v_impact: np.ndarray,         # (3,) m/s at impact
        mass: float,                  # kg — primary droplet mass
        radius: float,                # m  — primary droplet radius
        K: float,                     # splash parameter
        material: CanvasMaterial,
    ) -> List[dict]:
        """
        Generate satellite droplets for one impact event.

        Args:
            impact_pos:  (3,) world impact position.
            v_impact:    (3,) impact velocity.
            mass:        Primary droplet mass (kg).
            radius:      Primary droplet radius (m).
            K:           Splash parameter (We·√Re).
            material:    Canvas material (provides K_critical).

        Returns:
            List of dicts, each with keys:
                'position'  (3,) float32
                'velocity'  (3,) float32
                'mass'      float
                'radius'    float
            Returns [] if K <= K_critical.
        """
        if K <= material.K_critical:
            return []

        # Number of satellites proportional to excess energy
        excess = (K - material.K_critical) / material.K_critical
        N = int(round(min(self.N_max * excess, self.N_max)))
        N = max(1, N)

        # Velocity decomposition
        v = np.asarray(v_impact, dtype=np.float64)
        normal = np.array([0.0, 1.0, 0.0])
        v_n_scalar = float(np.dot(v, normal))
        v_tang_vec = v - v_n_scalar * normal
        v_t = float(np.linalg.norm(v_tang_vec))

        # Satellite mass and radius
        sat_total_mass = mass * self.satellite_mass_frac
        sat_mass = sat_total_mass / N
        sat_radius = radius * 0.3    # Satellites are 30% the primary radius

        # Spawn position: just above canvas plane
        pos = np.asarray(impact_pos, dtype=np.float32).copy()
        pos[1] = self.canvas_y + 0.001   # 1mm above canvas to avoid immediate re-hit

        satellites = []

        if v_t < 0.3:
            # ── Corona spray (normal impact) ──────────────────────────
            for i in range(N):
                theta = 2.0 * math.pi * i / N
                # Add small random jitter to angle
                theta += self._rng.uniform(-math.pi / N, math.pi / N)
                vx = self.corona_speed * math.cos(theta)
                vz = self.corona_speed * math.sin(theta)
                vy = self.corona_speed * 0.3   # Small upward bounce

                satellites.append({
                    'position': pos.copy(),
                    'velocity': np.array([vx, vy, vz], dtype=np.float32),
                    'mass': sat_mass,
                    'radius': sat_radius,
                })
        else:
            # ── Forward cone (angled impact) ──────────────────────────
            v_t_dir = v_tang_vec / (v_t + 1e-12)

            for _ in range(N):
                # Random direction within cone
                phi   = self._rng.uniform(0, 2.0 * math.pi)
                theta_cone = self._rng.uniform(0, self.cone_angle_rad)

                # Tangent vectors perpendicular to v_t_dir in XZ plane
                perp = np.array([-v_t_dir[2], 0.0, v_t_dir[0]])
                perp_norm = np.linalg.norm(perp)
                if perp_norm < 1e-10:
                    perp = np.array([1.0, 0.0, 0.0])
                else:
                    perp /= perp_norm

                # Cone direction: blend tangential + random perturbation
                sat_dir = (
                    v_t_dir * math.cos(theta_cone)
                    + perp * math.sin(theta_cone) * math.cos(phi)
                )
                sat_dir /= max(np.linalg.norm(sat_dir), 1e-12)

                speed = v_t * self.tangential_fraction + self.corona_speed * 0.3
                vel = sat_dir * speed
                vel[1] = abs(vel[1]) + 0.1   # Ensure slight upward component

                satellites.append({
                    'position': pos.copy(),
                    'velocity': vel.astype(np.float32),
                    'mass': sat_mass,
                    'radius': sat_radius,
                })

        return satellites

    def to_emit_batch_arrays(
        self,
        satellites: List[dict],
        color: Optional[np.ndarray] = None,
    ) -> dict:
        """
        Convert a list of satellite dicts to emit_batch()-compatible arrays.

        Args:
            satellites: List returned by generate().
            color:      (4,) RGBA for all satellites. Default: white.

        Returns:
            Dict with 'positions', 'velocities', 'colors', 'masses', 'radii'.
            Pass directly to ParticleSystem.emit_batch(**arrays).
        """
        if not satellites:
            return {
                'positions':  np.empty((0, 3), dtype=np.float32),
                'velocities': np.empty((0, 3), dtype=np.float32),
                'colors':     np.empty((0, 4), dtype=np.float32),
                'masses':     np.empty(0, dtype=np.float32),
                'radii':      np.empty(0, dtype=np.float32),
            }

        N = len(satellites)
        c = color if color is not None else np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32)

        return {
            'positions':  np.stack([s['position'] for s in satellites]).astype(np.float32),
            'velocities': np.stack([s['velocity'] for s in satellites]).astype(np.float32),
            'colors':     np.tile(c, (N, 1)).astype(np.float32),
            'masses':     np.array([s['mass']   for s in satellites], dtype=np.float32),
            'radii':      np.array([s['radius'] for s in satellites], dtype=np.float32),
        }
