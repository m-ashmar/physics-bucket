"""
canvas/splat.py
===============
SplatProcessor — converts impact physics into 2D canvas geometry.

Physics Pipeline (per impacting particle)
-----------------------------------------
Given: r_impact (XZ world coords), v_impact (3D m/s), mass (kg), radius (m),
       material (CanvasMaterial), canvas (Canvas)

Step 1 — Velocity decomposition:
    v_normal     = dot(v_impact, canvas_normal) * canvas_normal
    v_tangential = v_impact - v_normal
    v_n = |v_normal|,  v_t = |v_tangential|

Step 2 — Droplet initial diameter:
    D0 = 2 * radius  (metres)

Step 3 — Dimensionless numbers:
    We = ρ_paint * v_n² * D0 / σ       (Weber, inertia vs surface tension)
    Re = ρ_paint * v_n * D0 / μ        (Reynolds, inertia vs viscosity)

Step 4 — Maximum spread factor (empirical Pasandideh-Fard model):
    β_max = 1 + 0.48 * We^0.5 * exp(-1.48 * We^0.22 * Re^-0.21)
    D_max = β_max * D0 * material.spread_factor

Step 5 — Ellipse geometry from impact angle:
    The splat is elongated in the tangential direction by the ratio v_t/v_n.
    elongation = max(1.0, 1.0 + v_t / max(v_n, 0.1))
    a = D_max/2 * elongation     (semi-major, tangential direction)
    b = D_max/2 / elongation     (semi-minor, normal direction, clamped ≥ D_max/4)
    angle = atan2(v_tangential.z, v_tangential.x)  (orientation on canvas)

Step 6 — Splash parameter:
    K = We * sqrt(Re)
    if K > K_critical: trigger SecondaryDropletEmitter

Step 7 — Volume deposit:
    particle_volume = mass / ρ_paint
    mask = EllipseMaskGenerator.generate(center, a_px, b_px, angle)
    canvas.deposit(mask, row0, col0, particle_volume)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from canvas.canvas import Canvas, CanvasMaterial
from canvas.mask import EllipseMaskGenerator

# Paint physical properties (default acrylic/latex)
_PAINT_DENSITY: float = 1300.0    # kg/m³
_PAINT_VISCOSITY: float = 0.1     # Pa·s  (~100 cP — medium-consistency acrylic)
_PAINT_SURFACE_TENSION: float = 0.035  # N/m  (~35 mN/m for water-based paint)

# Canvas normal — always +Y (vertical canvas in world frame)
_CANVAS_NORMAL: np.ndarray = np.array([0.0, 1.0, 0.0], dtype=np.float64)


# ---------------------------------------------------------------------------
# SplatResult (diagnostic data returned per impact)
# ---------------------------------------------------------------------------

@dataclass
class SplatResult:
    """Diagnostic data from one splat event."""
    We: float           # Weber number
    Re: float           # Reynolds number
    K: float            # Splash parameter
    beta_max: float     # Maximum spread factor
    D_max_m: float      # Max splat diameter (metres)
    D_max_px: float     # Max splat diameter (pixels)
    a_px: float         # Semi-major axis (pixels)
    b_px: float         # Semi-minor axis (pixels)
    angle_rad: float    # Ellipse orientation (radians)
    volume: float       # Deposited volume (m³)
    splashed: bool      # True if K > K_critical → satellites spawned
    center_row: int     # Pixel row of impact centre
    center_col: int     # Pixel col of impact centre


# ---------------------------------------------------------------------------
# SplatProcessor
# ---------------------------------------------------------------------------

class SplatProcessor:
    """
    Converts a particle impact event into a normalised elliptical splat
    on the canvas, and optionally triggers satellite droplet emission.

    Args:
        canvas:          Target Canvas object.
        mask_gen:        EllipseMaskGenerator instance.
        paint_density:   kg/m³ (used to compute volume from mass).
        paint_viscosity: Pa·s (μ, dynamic viscosity).
        surface_tension: N/m  (σ, liquid-air surface tension).
    """

    def __init__(
        self,
        canvas: Canvas,
        mask_gen: Optional[EllipseMaskGenerator] = None,
        paint_density: float = _PAINT_DENSITY,
        paint_viscosity: float = _PAINT_VISCOSITY,
        surface_tension: float = _PAINT_SURFACE_TENSION,
    ) -> None:
        self.canvas = canvas
        self.mask_gen = mask_gen or EllipseMaskGenerator()
        self.rho = paint_density
        self.mu = paint_viscosity
        self.sigma = surface_tension

    # ------------------------------------------------------------------
    # Primary interface
    # ------------------------------------------------------------------

    def process_impact(
        self,
        impact_pos_world: np.ndarray,   # (3,) XYZ world coords
        v_impact: np.ndarray,           # (3,) m/s velocity at impact
        mass: float,                    # kg
        radius: float,                  # m (droplet radius before impact)
        material: Optional[CanvasMaterial] = None,
    ) -> SplatResult:
        """
        Process a single particle impact: compute splat geometry, deposit
        volume on canvas, and return diagnostic data.

        Args:
            impact_pos_world: (3,) impact position (world XYZ). Y is canvas plane.
            v_impact:         (3,) impact velocity vector (m/s).
            mass:             Particle mass (kg).
            radius:           Particle radius before impact (m).
            material:         Override material. Uses canvas.material if None.

        Returns:
            SplatResult with all computed geometry and diagnostics.
        """
        mat = material or self.canvas.material

        # ── 1. Velocity decomposition ──────────────────────────────────
        v = np.asarray(v_impact, dtype=np.float64)
        normal = _CANVAS_NORMAL

        v_n_scalar = float(np.dot(v, normal))    # signed (negative = toward canvas)
        v_normal_vec = v_n_scalar * normal
        v_tang_vec = v - v_normal_vec

        # Speed magnitudes (use absolute values)
        v_n = abs(v_n_scalar)
        v_t = float(np.linalg.norm(v_tang_vec))

        # Clamp to avoid numerical issues with near-zero impact
        v_n = max(v_n, 0.01)

        # ── 2. Initial droplet diameter ───────────────────────────────
        D0 = 2.0 * max(radius, 1e-4)   # metres

        # ── 3. Dimensionless numbers ──────────────────────────────────
        We = self.rho * v_n**2 * D0 / self.sigma
        Re = self.rho * v_n * D0 / self.mu

        # ── 4. Maximum spread factor (Pasandideh-Fard, 1996) ──────────
        # β_max = 1 + 0.48·We^0.5·exp(-1.48·We^0.22·Re^-0.21)
        exponent = -1.48 * (We ** 0.22) * (Re ** -0.21)
        beta_max = 1.0 + 0.48 * math.sqrt(We) * math.exp(max(exponent, -100.0))
        D_max = beta_max * D0 * mat.spread_factor

        # ── 5. Ellipse geometry ───────────────────────────────────────
        # Elongation along tangential direction proportional to v_t/v_n ratio
        elongation = max(1.0, 1.0 + v_t / (v_n + 0.1))

        # Convert metres to pixels
        D_max_px = self.canvas.metres_to_pixels(D_max)
        a_px = max(0.5 * D_max_px * elongation, 1.0)
        b_px = max(0.5 * D_max_px / elongation, 0.5)

        # Orientation: angle of tangential velocity in XZ canvas plane
        if v_t > 0.01:
            angle_rad = math.atan2(v_tang_vec[2], v_tang_vec[0])
        else:
            angle_rad = 0.0

        # ── 6. Splash parameter ───────────────────────────────────────
        K = We * math.sqrt(max(Re, 1.0))
        splashed = K > mat.K_critical

        # ── 7. Map impact position to canvas pixels ───────────────────
        # Canvas is in Y-plane; X and Z world coords → col and row
        x_world = float(impact_pos_world[0])
        z_world = float(impact_pos_world[2])
        center_row, center_col = self.canvas.world_to_pixel(x_world, z_world)

        # ── 8. Generate normalised mask ───────────────────────────────
        mask, (row0, col0) = self.mask_gen.generate(
            center_row=center_row,
            center_col=center_col,
            a_px=a_px,
            b_px=b_px,
            angle_rad=angle_rad,
        )

        # ── 9. Deposit volume ─────────────────────────────────────────
        volume = mass / self.rho
        self.canvas.deposit(mask, row0, col0, volume)

        return SplatResult(
            We=We, Re=Re, K=K, beta_max=beta_max,
            D_max_m=D_max, D_max_px=D_max_px,
            a_px=a_px, b_px=b_px, angle_rad=angle_rad,
            volume=volume, splashed=splashed,
            center_row=center_row, center_col=center_col,
        )

    def process_batch(
        self,
        impact_data: dict,
        material: Optional[CanvasMaterial] = None,
    ) -> list[SplatResult]:
        """
        Process multiple impacts from CollisionDetector output dict.

        Args:
            impact_data: Dict with keys 'positions', 'velocities', 'masses',
                         'radii' — as returned by kinematics.get_impact_data().
            material:    Override material for all impacts.

        Returns:
            List of SplatResult, one per impact.
        """
        results = []
        positions  = impact_data.get('positions',  np.empty((0, 3)))
        velocities = impact_data.get('velocities', np.empty((0, 3)))
        masses     = impact_data.get('masses',     np.empty(0))
        radii      = impact_data.get('radii',      np.empty(0))

        for i in range(len(positions)):
            result = self.process_impact(
                impact_pos_world=positions[i],
                v_impact=velocities[i],
                mass=float(masses[i]),
                radius=float(radii[i]),
                material=material,
            )
            results.append(result)

        return results
