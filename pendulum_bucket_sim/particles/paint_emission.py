"""
particles/paint_emission.py
============================
Physics-driven, multi-hole paint emission subsystem.

Physics Model — Torricelli's Theorem
--------------------------------------
Paint exits each hole according to Torricelli's law for viscous fluids
under a hydrostatic pressure head:

    v_exit = Cd · √(2 · g_eff · h_eff)

where:
    Cd      — discharge coefficient (0.6 for sharp-edged holes)
    g_eff   — effective gravitational acceleration along the bucket axis
              g_eff = g · |cos(α)|, α = tilt angle from vertical
    h_eff   — effective fluid head above the hole centre
              h_eff = (fluid_level − hole_y_local) · cos(α)

Volumetric flow rate through a hole:
    Q = Cd · A_hole · v_exit      [m³/s]

Particle emission rate:
    n_per_second = Q · ρ_paint / m_particle

Bucket Orientation
------------------
The bucket hangs from the rope; its local y-axis (the "up" direction)
always points from the bucket centre toward the pivot.  Given the bucket's
world-space position P (from PendulumSolver.get_position()):

    bucket_up_world = −normalize(P)         ← toward pivot
    g_eff_factor    = |dot(bucket_up_world, (0,1,0))|   ← cos of tilt angle

Any hole's local 3D position is transformed to world space:
    hole_world = bucket_pos + R_bucket · hole_local
    exit_dir_world = normalize(R_bucket · hole_local_exit_dir)

Hole Types
----------
  CircularHole     — circular cross-section, bottom or side of bucket.
  RectangularHole  — slot-shaped opening, bottom or side of bucket.
  SideHole         — alias for a circular/rectangular hole on the cylindrical
                     wall.  The local exit direction is radially outward.

Coordinate Convention (bucket local frame)
------------------------------------------
    +y  — upward toward pivot (along rope)
    y=0 — bucket bottom centre
    y=h_bucket — bucket top / open end
    Holes on the bottom have y_local ≈ 0
    Holes on the side have y_local > 0 and |x_local|≈bucket_radius
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Optional

import numpy as np

from config import GRAVITY, PAINT_DENSITY, ParticleConfig
from particles.particle_system import ParticleSystem
from utils.math_utils import Vector3

from utils.logger import setup_logger
logger = setup_logger("paint_emission")


# ---------------------------------------------------------------------------
# Enums & Constants
# ---------------------------------------------------------------------------

class HoleLocation(Enum):
    BOTTOM = auto()   # Centre of bucket floor
    SIDE   = auto()   # Cylindrical side wall


DISCHARGE_CD: float = 0.62   # Standard discharge coefficient, sharp-edged orifice


# ---------------------------------------------------------------------------
# Hole Geometry Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class CircularHole:
    """
    Circular orifice.

    Attributes:
        radius:          Hole radius (metres).
        position_local:  (3,) centre position in bucket local frame.
                         For bottom holes: (x, 0, z).
                         For side holes:   (±bucket_radius, y, 0).
        exit_dir_local:  Unit vector of outflow in bucket local frame.
                         Bottom: (0, -1, 0).  Side: (+/-1, 0, 0).
        discharge_cd:    Discharge coefficient (default 0.62).
        location:        HoleLocation enum (BOTTOM or SIDE).
    """
    radius: float
    position_local: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    exit_dir_local: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0, 0.0]))
    discharge_cd: float = DISCHARGE_CD
    location: HoleLocation = HoleLocation.BOTTOM

    def __post_init__(self) -> None:
        if self.radius <= 0.0:
            raise ValueError(f"Hole radius must be positive, got {self.radius}.")
        self.position_local = np.asarray(self.position_local, dtype=np.float64)
        self.exit_dir_local = np.asarray(self.exit_dir_local, dtype=np.float64)
        n = np.linalg.norm(self.exit_dir_local)
        if n > 1e-12:
            self.exit_dir_local /= n

    @property
    def area(self) -> float:
        """Cross-sectional area of the hole (m²)."""
        return math.pi * self.radius ** 2

    def sample_positions(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """
        Sample n spawn positions uniformly within the disk.
        Uses rejection-free disk sampling:  r = R·√U,  θ = 2π·V
        Returns (n, 3) array in bucket local frame.
        """
        u = rng.random(n)
        v = rng.random(n)
        r = self.radius * np.sqrt(u)
        angle = 2.0 * math.pi * v

        # Tangent plane of the disk: if exit is -y (bottom), disk is in XZ plane.
        # We construct a local tangent frame from exit_dir.
        t1, t2 = _tangent_frame(self.exit_dir_local)

        offsets = (r * np.cos(angle))[:, None] * t1 + (r * np.sin(angle))[:, None] * t2
        return self.position_local + offsets   # (n, 3)


@dataclass
class RectangularHole:
    """
    Rectangular slot orifice.

    Attributes:
        width:           Slot width (metres).
        height:          Slot height (metres).
        position_local:  (3,) centre in bucket local frame.
        exit_dir_local:  Unit outflow direction in bucket local frame.
        discharge_cd:    Discharge coefficient (default 0.62).
        location:        HoleLocation enum.
    """
    width: float
    height: float
    position_local: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=np.float64))
    exit_dir_local: np.ndarray = field(default_factory=lambda: np.array([0.0, -1.0, 0.0]))
    discharge_cd: float = DISCHARGE_CD
    location: HoleLocation = HoleLocation.BOTTOM

    def __post_init__(self) -> None:
        if self.width <= 0.0 or self.height <= 0.0:
            raise ValueError("Rectangular hole dimensions must be positive.")
        self.position_local = np.asarray(self.position_local, dtype=np.float64)
        self.exit_dir_local = np.asarray(self.exit_dir_local, dtype=np.float64)
        n = np.linalg.norm(self.exit_dir_local)
        if n > 1e-12:
            self.exit_dir_local /= n

    @property
    def area(self) -> float:
        """Cross-sectional area (m²)."""
        return self.width * self.height

    def sample_positions(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Sample n positions uniformly within the rectangle."""
        t1, t2 = _tangent_frame(self.exit_dir_local)
        u = (rng.random(n) - 0.5) * self.width
        v = (rng.random(n) - 0.5) * self.height
        offsets = u[:, None] * t1 + v[:, None] * t2
        return self.position_local + offsets


# Union type for any hole
AnyHole = CircularHole | RectangularHole


# ---------------------------------------------------------------------------
# Fluid State
# ---------------------------------------------------------------------------

@dataclass
class FluidState:
    """
    Tracks the dynamic state of paint inside the bucket.

    Args:
        fill_volume:    Initial volume of paint (m³).
        density:        Paint density (kg/m³). Default: latex/acrylic.
        bucket_volume:  Total inner volume of the bucket (m³).
    """
    fill_volume: float
    density: float = PAINT_DENSITY
    bucket_volume: float = 0.0212   # ~22-litre standard paint bucket inner vol

    def __post_init__(self) -> None:
        if self.fill_volume < 0.0:
            raise ValueError("fill_volume cannot be negative.")
        self.fill_volume = min(self.fill_volume, self.bucket_volume)

    @property
    def fill_fraction(self) -> float:
        """Current fill level as a fraction [0, 1] of bucket_volume."""
        if self.bucket_volume < 1e-12:
            return 0.0
        return float(np.clip(self.fill_volume / self.bucket_volume, 0.0, 1.0))

    @property
    def fill_height(self, bucket_height: float = 0.30) -> float:
        """
        Approximate height of fluid column inside the bucket (metres).
        Assumes cylindrical bucket; height ∝ volume.
        """
        return self.fill_fraction * bucket_height

    @property
    def is_empty(self) -> bool:
        return self.fill_volume <= 1e-9

    def drain(self, volume_rate: float, dt: float) -> float:
        """
        Remove paint at volumetric flow rate `volume_rate` (m³/s) for `dt` seconds.

        Returns the actual volume drained (may be less if bucket runs dry).
        """
        requested = volume_rate * dt
        actual = min(requested, self.fill_volume)
        self.fill_volume = max(0.0, self.fill_volume - actual)
        return actual


# ---------------------------------------------------------------------------
# BucketGeometry
# ---------------------------------------------------------------------------

@dataclass
class BucketGeometry:
    """
    Physical dimensions of the paint bucket.

    Args:
        height:  Interior height of the bucket (metres).
        radius:  Interior radius (metres).
        holes:   List of circular or rectangular holes in the bucket.
    """
    height: float = 0.30
    radius: float = 0.15
    holes: List[AnyHole] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.height <= 0.0 or self.radius <= 0.0:
            raise ValueError("Bucket height and radius must be positive.")

    @property
    def inner_volume(self) -> float:
        """Cylindrical inner volume (m³)."""
        return math.pi * self.radius ** 2 * self.height

    def add_hole(self, hole: AnyHole) -> None:
        self.holes.append(hole)


# ---------------------------------------------------------------------------
# Orientation Utilities
# ---------------------------------------------------------------------------

def bucket_orientation_matrix(bucket_pos: Vector3) -> np.ndarray:
    """
    Build the 3×3 rotation matrix R that maps bucket local → world frame.

    The bucket hangs freely from the rope; its local +y axis points toward
    the pivot (i.e., in the direction of the rope tension).

    Construction:
        y_world = −normalize(bucket_pos)   ← from bucket toward pivot
        x_world = cross(z_ref, y_world) normalised
        z_world = cross(y_world, x_world)

    Returns:
        (3, 3) float64 matrix R.  Columns are the world-space directions of
        the bucket's local x, y, z axes respectively.
    """
    pos = np.array([bucket_pos.x, bucket_pos.y, bucket_pos.z], dtype=np.float64)
    mag = np.linalg.norm(pos)
    if mag < 1e-12:
        return np.eye(3, dtype=np.float64)

    # Bucket local y-axis in world space: toward pivot = -pos_hat
    y_world = -pos / mag

    # Choose a reference vector not parallel to y_world
    ref = np.array([0.0, 0.0, 1.0]) if abs(y_world[2]) < 0.9 else np.array([1.0, 0.0, 0.0])

    x_world = np.cross(y_world, ref)
    x_world /= np.linalg.norm(x_world)
    z_world = np.cross(x_world, y_world)

    R = np.stack([x_world, y_world, z_world], axis=1)   # (3, 3) columns = axes
    return R


def effective_gravity_factor(bucket_pos: Vector3, gravity: float = GRAVITY) -> float:
    """
    Compute the effective gravitational factor along the bucket's down-axis.

    When the bucket hangs vertically:  g_eff = g  (cos 0 = 1)
    When the bucket is horizontal:     g_eff = 0  (cos 90 = 0)

    Returns:
        g_eff = g · |cos α| where α = tilt angle from vertical.
    """
    pos = np.array([bucket_pos.x, bucket_pos.y, bucket_pos.z], dtype=np.float64)
    mag = np.linalg.norm(pos)
    if mag < 1e-12:
        return gravity
    # Bucket down-axis in world space = pos / mag
    bucket_down = pos / mag
    # World gravity direction = (0, -1, 0)
    cos_alpha = abs(float(np.dot(bucket_down, np.array([0.0, -1.0, 0.0]))))
    return gravity * cos_alpha


def effective_head(
    hole: AnyHole,
    fluid_state: FluidState,
    bucket_geometry: BucketGeometry,
    g_eff: float,
) -> float:
    """
    Compute the effective fluid head h_eff above a given hole (metres).

    For a bottom hole at local y ≈ 0:
        h_eff = fill_height − hole_y_local  (clamped to ≥ 0)

    For a side hole at local y = y_hole:
        h_eff = fill_height − y_hole_local   (clamped to ≥ 0)
        The hole is submerged only when fill_height > y_hole.

    g_eff already accounts for bucket tilt, so we only need the geometric head.

    Returns:
        Effective fluid head in metres.  0.0 if hole is above fluid surface.
    """
    fill_h = fluid_state.fill_fraction * bucket_geometry.height
    hole_y = float(hole.position_local[1])
    return max(0.0, fill_h - hole_y)


# ---------------------------------------------------------------------------
# PaintEmissionSystem
# ---------------------------------------------------------------------------

class PaintEmissionSystem:
    """
    Multi-hole, physics-driven paint emission orchestrator.

    For each registered hole, every physics step:
      1. Compute effective fluid head and g_eff for current bucket orientation.
      2. Apply Torricelli's theorem to get exit velocity.
      3. Compute volumetric flow rate Q and particle emission rate n/s.
      4. Spawn particles with correct world-space position and velocity.
      5. Drain the corresponding fluid volume from FluidState.

    Args:
        particle_system:  The shared SoA particle pool.
        bucket_geometry:  Physical dimensions and hole list.
        fluid_state:      Dynamic paint volume tracker.
        gravity:          Gravitational acceleration (m/s²).
        velocity_jitter:  Gaussian std-dev added to exit velocity (m/s).
        particle_mass:    Mass of each emitted droplet (kg).
        particle_radius:  Radius of each emitted droplet (m).
        paint_color:      RGBA float32 array in [0, 1].
        rng_seed:         Optional seed for reproducibility in tests.
    """

    def __init__(
        self,
        particle_system: ParticleSystem,
        bucket_geometry: BucketGeometry,
        fluid_state: FluidState,
        gravity: float = GRAVITY,
        velocity_jitter: float = 0.05,
        particle_mass: float = ParticleConfig.PARTICLE_MASS,
        particle_radius: float = ParticleConfig.PARTICLE_RADIUS,
        paint_color: Optional[np.ndarray] = None,
        rng_seed: Optional[int] = None,
    ) -> None:
        self._system = particle_system
        self._bucket = bucket_geometry
        self._fluid = fluid_state
        self.gravity = gravity
        self.velocity_jitter = velocity_jitter
        self.particle_mass = particle_mass
        self.particle_radius = particle_radius
        self.paint_color = (
            paint_color if paint_color is not None
            else np.array([0.72, 0.11, 0.11, 1.0], dtype=np.float32)
        )
        self._rng = np.random.default_rng(rng_seed)

        # Sub-frame accumulators per hole (maintains fractional particle counts)
        self._accumulators: list[float] = [0.0] * len(bucket_geometry.holes)

        # Statistics
        self.total_emitted: int = 0
        self.total_volume_drained: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def process(
        self,
        bucket_position: Vector3,
        bucket_velocity: Vector3,
        dt: float,
    ) -> int:
        """
        Main emission tick. Call once per physics step.

        Args:
            bucket_position:  3D world-space position of the bucket centre.
            bucket_velocity:  3D world-space velocity of the bucket.
            dt:               Physics time step (seconds).

        Returns:
            Total particles emitted this step across all holes.
        """
        if self._fluid.is_empty:
            if not getattr(self, '_empty_logged', False):
                logger.info("[EVENT] Bucket is completely empty. Paint emission stopped.")
                self._empty_logged = True
            return 0
            
        if self._system.is_full:
            return 0

        R = bucket_orientation_matrix(bucket_position)
        g_eff = effective_gravity_factor(bucket_position, self.gravity)
        bucket_pos_arr = np.array(
            [bucket_position.x, bucket_position.y, bucket_position.z],
            dtype=np.float64,
        )
        bucket_vel_arr = np.array(
            [bucket_velocity.x, bucket_velocity.y, bucket_velocity.z],
            dtype=np.float64,
        )

        total_emitted = 0

        for hole_idx, hole in enumerate(self._bucket.holes):
            n = self._process_hole(
                hole=hole,
                hole_idx=hole_idx,
                R=R,
                g_eff=g_eff,
                bucket_pos_arr=bucket_pos_arr,
                bucket_vel_arr=bucket_vel_arr,
                dt=dt,
            )
            total_emitted += n

        self.total_emitted += total_emitted
        return total_emitted

    # ------------------------------------------------------------------
    # Per-hole processing
    # ------------------------------------------------------------------

    def _process_hole(
        self,
        hole: AnyHole,
        hole_idx: int,
        R: np.ndarray,
        g_eff: float,
        bucket_pos_arr: np.ndarray,
        bucket_vel_arr: np.ndarray,
        dt: float,
    ) -> int:
        """
        Compute and emit particles for a single hole.

        Returns:
            Number of particles emitted this step from this hole.
        """
        # ── Effective head & exit velocity (Torricelli) ───────────────────
        h_eff = effective_head(hole, self._fluid, self._bucket, g_eff)
        if h_eff <= 0.0:
            return 0    # Hole is above fluid surface or bucket is empty.

        # v_exit = Cd · √(2 · g_eff · h_eff)
        v_exit = hole.discharge_cd * math.sqrt(2.0 * g_eff * h_eff)
        if v_exit < 1e-6:
            return 0

        # ── Volumetric flow rate and particle emission rate ────────────────
        # Q = Cd · A · v_exit  [m³/s]
        Q = hole.discharge_cd * hole.area * v_exit

        if not hasattr(self, '_tick_counter'):
            self._tick_counter = 0
        self._tick_counter += 1
        
        if self._tick_counter % 200 == 0:
            logger.debug(f"[TORRICELLI] Hole {hole_idx} | h_eff: {h_eff*100:.1f}cm | v_exit: {v_exit:.2f}m/s | Flow (Q): {Q*1000*60:.1f} L/min")

        # n_particles/s = Q · ρ / m_particle
        emission_rate = Q * self._fluid.density / self.particle_mass

        # ── Sub-frame accumulator ─────────────────────────────────────────
        self._accumulators[hole_idx] += emission_rate * dt
        n_emit = int(self._accumulators[hole_idx])
        self._accumulators[hole_idx] -= n_emit
        n_emit = min(n_emit, len(self._system._free_list))

        if n_emit <= 0:
            return 0

        # ── Spawn positions (world space) ─────────────────────────────────
        local_positions = hole.sample_positions(n_emit, self._rng)   # (n, 3) local
        world_positions = (R @ local_positions.T).T + bucket_pos_arr  # (n, 3) world

        # ── Exit velocity (world space) ────────────────────────────────────
        # Exit direction in world = R · exit_dir_local
        exit_dir_world = R @ hole.exit_dir_local                     # (3,)
        exit_dir_world /= max(np.linalg.norm(exit_dir_world), 1e-12)

        # Base velocity = bucket velocity + exit component
        base_vel = bucket_vel_arr + exit_dir_world * v_exit          # (3,)

        # Gaussian jitter in the tangent plane
        t1, t2 = _tangent_frame(exit_dir_world)
        jitter = (
            self._rng.normal(0.0, self.velocity_jitter, n_emit)[:, None] * t1 +
            self._rng.normal(0.0, self.velocity_jitter, n_emit)[:, None] * t2
        )   # (n, 3)

        world_velocities = (base_vel + jitter).astype(np.float32)    # (n, 3)

        # ── Emit batch ────────────────────────────────────────────────────
        colors = np.tile(self.paint_color, (n_emit, 1))
        masses = np.full(n_emit, self.particle_mass, dtype=np.float32)
        radii  = np.full(n_emit, self.particle_radius, dtype=np.float32)

        emitted = self._system.emit_batch(
            world_positions.astype(np.float32),
            world_velocities,
            colors, masses, radii,
        )

        # ── Drain fluid volume ────────────────────────────────────────────
        drained = self._fluid.drain(Q, dt)
        self.total_volume_drained += drained

        return len(emitted)

    # ------------------------------------------------------------------
    # State query helpers
    # ------------------------------------------------------------------

    def get_hole_flow_rate(
        self,
        hole_idx: int,
        bucket_position: Vector3,
    ) -> float:
        """
        Return the current volumetric flow rate Q (m³/s) for a specific hole.
        """
        if hole_idx >= len(self._bucket.holes):
            return 0.0
        hole = self._bucket.holes[hole_idx]
        g_eff = effective_gravity_factor(bucket_position, self.gravity)
        h_eff = effective_head(hole, self._fluid, self._bucket, g_eff)
        if h_eff <= 0.0:
            return 0.0
        v_exit = hole.discharge_cd * math.sqrt(2.0 * g_eff * h_eff)
        return hole.discharge_cd * hole.area * v_exit

    @property
    def fluid_state(self) -> FluidState:
        return self._fluid

    def __repr__(self) -> str:
        return (
            f"PaintEmissionSystem(holes={len(self._bucket.holes)}, "
            f"fill={self._fluid.fill_fraction:.1%}, "
            f"emitted={self.total_emitted})"
        )


# ---------------------------------------------------------------------------
# Private Helpers
# ---------------------------------------------------------------------------

def _tangent_frame(normal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute two unit vectors (t1, t2) orthogonal to `normal`.
    Used to generate positions and velocity jitter in the plane of a hole.
    """
    n = np.asarray(normal, dtype=np.float64)
    n = n / max(np.linalg.norm(n), 1e-12)

    # Pick a reference vector not parallel to n
    ref = np.array([0.0, 1.0, 0.0]) if abs(n[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    t1 = np.cross(n, ref)
    t1 /= max(np.linalg.norm(t1), 1e-12)
    t2 = np.cross(n, t1)
    t2 /= max(np.linalg.norm(t2), 1e-12)
    return t1, t2
