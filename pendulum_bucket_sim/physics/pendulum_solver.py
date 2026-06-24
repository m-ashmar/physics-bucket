"""
physics/pendulum_solver.py
==========================
Complete 3D Spherical Pendulum Engine.

Models a paint bucket (bob) suspended from a fixed pivot by a massless,
inextensible rope.  The system is described using Lagrangian mechanics in
spherical coordinates (θ, φ), which naturally enforces the rope-length
constraint without penalty methods.

Physics Summary
---------------
Generalised coordinates:
    θ  — polar angle measured from the downward vertical  [0, π]
    φ  — azimuthal angle in the horizontal plane          [−π, π]

Cartesian position of the bucket (pivot at origin, y-axis pointing UP):
    x = L sin(θ) cos(φ)
    y = −L cos(θ)          (negative because θ=0 is straight down)
    z = L sin(θ) sin(φ)

Lagrangian:
    T = ½ m L² (θ̇² + sin²θ · φ̇²)         (kinetic energy)
    V = −mgL cos(θ)                          (potential energy, zero at pivot)
    L = T − V

Euler-Lagrange equations (conservative terms only):
    θ̈ =  sin(θ)cos(θ)·φ̇² − (g/L)·sin(θ)
    φ̈ = −2·cot(θ)·θ̇·φ̇

Dissipative additions (non-conservative generalised forces):
    (1) Linear damping — models rope viscoelasticity and pivot friction:
            Q_θ^damp = −κ·θ̇           κ = b / (mL²)
            Q_φ^damp = −κ·φ̇

    (2) Quadratic aerodynamic drag — models air resistance on the bucket:
            speed  = L·√(θ̇² + sin²θ·φ̇²)
            drag_n = (½·ρ·Cd·A / m) · speed
            Q_θ^drag = −drag_n·θ̇
            Q_φ^drag = −drag_n·φ̇   (the sin²θ terms from Q_φ cancel in φ̈)

Full equations of motion integrated by this solver:
    θ̈ = sin(θ)cos(θ)·φ̇² − (g/L)·sin(θ) − (κ + drag_n)·θ̇
    φ̈ = −2·cot(θ)·θ̇·φ̇               − (κ + drag_n)·φ̇

Rope Tension:
    The constraint force (rope tension) is derived from Newton's second law
    in the radial direction:
        T = m·L·(θ̇² + sin²θ·φ̇²) + m·g·cos(θ)
    Tension must always be ≥ 0. If T < 0, the rope would need to push,
    meaning it goes slack. A `rope_slack` flag is set in this case.

Integration:
    RK4 (4th-order Runge-Kutta) is used to integrate the 4-component
    state vector y = [θ, φ, θ̇, φ̇] with a fixed time step dt from config.

    Energy conservation is verified via the Hamiltonian:
        H = T + V = ½mL²(θ̇² + sin²θ·φ̇²) − mgL·cos(θ)
    In the absence of damping and drag, H must remain constant.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Tuple

import numpy as np

from config import GRAVITY, AIR_DENSITY, PendulumConfig
from physics.integrators import rk4_step
from utils.math_utils import Vector3


# ---------------------------------------------------------------------------
# Data Classes
# ---------------------------------------------------------------------------

@dataclass
class Rope:
    """
    Represents the massless, inextensible rope connecting the pivot to the bucket.

    In the Lagrangian formulation, the rope enforces the holonomic constraint:
        |r_bucket − r_pivot| = length  (constant)
    This eliminates the radial degree of freedom, reducing the system to 2 DOFs.
    """
    length: float = PendulumConfig.ROPE_LENGTH    # metres
    damping: float = PendulumConfig.DAMPING_COEFFICIENT  # N·m·s — rope/pivot damping

    def __post_init__(self) -> None:
        if self.length <= 0.0:
            raise ValueError(f"Rope length must be positive, got {self.length}.")
        if self.damping < 0.0:
            raise ValueError(f"Damping coefficient cannot be negative, got {self.damping}.")


@dataclass
class Bucket:
    """
    Represents the paint bucket acting as the pendulum bob.

    The bucket is treated as a rigid body with lumped mass.  Its aerodynamic
    properties determine the quadratic drag force experienced mid-swing.
    """
    mass: float = PendulumConfig.BUCKET_MASS                # kg
    drag_coefficient: float = PendulumConfig.BUCKET_DRAG_COEFF  # Cd (dimensionless)
    frontal_area: float = PendulumConfig.BUCKET_FRONTAL_AREA    # m²

    def __post_init__(self) -> None:
        if self.mass <= 0.0:
            raise ValueError(f"Bucket mass must be positive, got {self.mass}.")
        if self.drag_coefficient < 0.0:
            raise ValueError(f"Drag coefficient cannot be negative.")
        if self.frontal_area <= 0.0:
            raise ValueError(f"Frontal area must be positive.")

    @property
    def drag_factor(self) -> float:
        """
        Pre-computed drag scale factor:  C = ½ ρ_air · Cd · A
        Units: kg/m (force when multiplied by speed²)
        """
        return 0.5 * AIR_DENSITY * self.drag_coefficient * self.frontal_area


@dataclass
class PendulumState:
    """
    The complete instantaneous state of the pendulum at a given simulation time.

    Attributes:
        theta      — Polar angle from downward vertical (radians). θ ∈ [0, π].
        phi        — Azimuthal angle in horizontal plane (radians). φ ∈ [−π, π].
        theta_dot  — Angular velocity in the θ direction (rad/s).
        phi_dot    — Angular velocity in the φ direction (rad/s).
        time       — Simulation time at this state (seconds).
        tension    — Rope tension scalar (Newtons). Negative → slack rope.
        rope_slack — True if the rope would need to push (physically impossible).
    """
    theta: float = PendulumConfig.INITIAL_THETA
    phi: float = PendulumConfig.INITIAL_PHI
    theta_dot: float = PendulumConfig.INITIAL_THETA_DOT
    phi_dot: float = PendulumConfig.INITIAL_PHI_DOT
    time: float = 0.0
    tension: float = 0.0
    rope_slack: bool = False

    def to_array(self) -> np.ndarray:
        """Pack [θ, φ, θ̇, φ̇] into a NumPy array for the integrator."""
        return np.array([self.theta, self.phi, self.theta_dot, self.phi_dot], dtype=np.float64)

    @staticmethod
    def from_array(y: np.ndarray, time: float = 0.0) -> "PendulumState":
        """Unpack a NumPy integrator output into a PendulumState."""
        return PendulumState(
            theta=float(y[0]),
            phi=float(y[1]),
            theta_dot=float(y[2]),
            phi_dot=float(y[3]),
            time=time,
        )


# ---------------------------------------------------------------------------
# PendulumSolver
# ---------------------------------------------------------------------------

class PendulumSolver:
    """
    3D Spherical Pendulum solver using Lagrangian mechanics and RK4 integration.

    Usage:
        rope   = Rope(length=2.0, damping=0.05)
        bucket = Bucket(mass=3.5, drag_coefficient=1.0, frontal_area=0.02)
        solver = PendulumSolver(rope, bucket)

        for _ in range(1000):
            solver.step(dt=0.005)
            pos = solver.get_position()   # Vector3
            vel = solver.get_velocity()   # Vector3
    """

    def __init__(
        self,
        rope: Rope | None = None,
        bucket: Bucket | None = None,
        initial_state: PendulumState | None = None,
        gravity: float = GRAVITY,
    ) -> None:
        self.rope = rope or Rope()
        self.bucket = bucket or Bucket()
        self.state = initial_state or PendulumState()
        self.gravity = gravity

        # Pre-compute normalised coefficients (avoids per-step division)
        # κ  = b / (mL²)  — normalised linear damping (s⁻¹)
        self._kappa: float = (
            self.rope.damping / (self.bucket.mass * self.rope.length ** 2)
        )

        # C_n = ½ρCdA / m  — normalised drag factor (m⁻¹)
        self._drag_norm: float = self.bucket.drag_factor / self.bucket.mass

        # Update tension in the initial state
        self._update_tension()

    # ------------------------------------------------------------------
    # Equations of Motion
    # ------------------------------------------------------------------

    def _derivatives(self, t: float, y: np.ndarray) -> np.ndarray:
        """
        Compute dy/dt for the state vector y = [θ, φ, θ̇, φ̇].

        This is the derivative function passed to the RK4 integrator.
        All physics live here.

        Args:
            t:  Current time (not explicitly used for autonomous system,
                but kept for general integrator interface compatibility).
            y:  State vector [θ, φ, θ̇, φ̇].

        Returns:
            dy/dt = [θ̇, φ̇, θ̈, φ̈]
        """
        theta, phi, theta_dot, phi_dot = y[0], y[1], y[2], y[3]

        L = self.rope.length
        g = self.gravity

        sin_theta = math.sin(theta)
        cos_theta = math.cos(theta)

        # ── Speed of the bucket tip (metres/second) ──────────────────────
        # |v| = L · √(θ̇² + sin²θ · φ̇²)
        speed = L * math.sqrt(theta_dot**2 + (sin_theta * phi_dot)**2)

        # ── Normalised total dissipation coefficient ──────────────────────
        # Combines linear damping κ and quadratic drag C_n · speed.
        # Applied uniformly to both angular velocity components.
        dissipation = self._kappa + self._drag_norm * speed

        # ── θ̈ : Polar angular acceleration ───────────────────────────────
        # Conservative: centrifugal term + gravity restoring torque
        theta_ddot_conservative = (
            sin_theta * cos_theta * phi_dot**2
            - (g / L) * sin_theta
        )
        # Dissipative: linear damping + quadratic air drag (oppose θ̇)
        theta_ddot = theta_ddot_conservative - dissipation * theta_dot

        # ── φ̈ : Azimuthal angular acceleration ───────────────────────────
        # Conservative: Coriolis-like coupling term
        # Guard against θ ≈ 0 or π (gimbal singularity) with a small epsilon
        if abs(sin_theta) < 1e-9:
            phi_ddot = 0.0
        else:
            phi_ddot_conservative = -2.0 * (cos_theta / sin_theta) * theta_dot * phi_dot
            phi_ddot = phi_ddot_conservative - dissipation * phi_dot

        return np.array([theta_dot, phi_dot, theta_ddot, phi_ddot], dtype=np.float64)

    # ------------------------------------------------------------------
    # Tension Calculation
    # ------------------------------------------------------------------

    def _update_tension(self) -> None:
        """
        Compute and store the rope tension for the current state.

        Derived from Newton's second law in the radial (rope) direction:
            T − mg·cos(θ) = m·L·ω_centripetal²
        where ω_centripetal² = θ̇² + sin²θ·φ̇²

        Rearranging:
            T = m · [L·(θ̇² + sin²θ·φ̇²) + g·cos(θ)]

        Physical interpretation:
          - At θ=0 (straight down), θ̇=φ̇=0:  T = mg  (static weight).
          - During fast swinging, centripetal term adds to tension.
          - T < 0 means the rope would need to pull downward — slack condition.
        """
        s = self.state
        m = self.bucket.mass
        L = self.rope.length
        g = self.gravity

        sin_theta = math.sin(s.theta)
        centripetal = L * (s.theta_dot**2 + (sin_theta * s.phi_dot)**2)
        self.state.tension = m * (centripetal + g * math.cos(s.theta))
        self.state.rope_slack = self.state.tension < 0.0

    # ------------------------------------------------------------------
    # Integration Step
    # ------------------------------------------------------------------

    def step(self, dt: float) -> None:
        """
        Advance the pendulum state by one fixed time step using RK4.

        Args:
            dt: Time step in seconds. Should match SimConfig.PHYSICS_DT.
        """
        y_current = self.state.to_array()
        y_next = rk4_step(self._derivatives, self.state.time, y_current, dt)

        # Wrap φ to [−π, π] to prevent numerical accumulation
        y_next[1] = _wrap_angle(y_next[1])

        # NOTE: θ is NOT clamped here. The singularity at θ≈0 is handled
        # inside _derivatives by zeroing φ̈ when sin(θ) < 1e-9. Clamping θ
        # away from zero would inject artificial potential energy on every
        # oscillation, causing a 30%+ energy drift in undamped runs.
        # θ naturally stays in (0, π] for physically valid initial conditions.

        self.state = PendulumState.from_array(y_next, time=self.state.time + dt)
        self._update_tension()

    # ------------------------------------------------------------------
    # State Accessors
    # ------------------------------------------------------------------

    def get_position(self) -> Vector3:
        """
        Return the 3D world-space position of the bucket centre.

        Coordinate system (pivot at origin, y pointing UP):
            x = L sin(θ) cos(φ)
            y = −L cos(θ)
            z = L sin(θ) sin(φ)
        """
        return Vector3.from_spherical(
            r=self.rope.length,
            theta=self.state.theta,
            phi=self.state.phi,
        )

    def get_velocity(self) -> Vector3:
        """
        Return the 3D world-space velocity vector of the bucket.

        Computed by differentiating the spherical-to-Cartesian transform
        with respect to time:
            vx = L (θ̇ cos(θ) cos(φ) − φ̇ sin(θ) sin(φ))
            vy = L  θ̇ sin(θ)
            vz = L (θ̇ cos(θ) sin(φ) + φ̇ sin(θ) cos(φ))
        """
        s = self.state
        L = self.rope.length
        sin_t = math.sin(s.theta)
        cos_t = math.cos(s.theta)
        sin_p = math.sin(s.phi)
        cos_p = math.cos(s.phi)

        vx = L * (s.theta_dot * cos_t * cos_p - s.phi_dot * sin_t * sin_p)
        vy = L * s.theta_dot * sin_t
        vz = L * (s.theta_dot * cos_t * sin_p + s.phi_dot * sin_t * cos_p)

        return Vector3(vx, vy, vz)

    def get_speed(self) -> float:
        """Return the scalar speed |v| of the bucket tip (m/s)."""
        return self.get_velocity().magnitude()

    def get_angular_momentum(self) -> float:
        """
        Return the magnitude of the generalised angular momentum about the
        azimuthal axis (z-axis):
            Lz = m L² sin²(θ) · φ̇
        This is conserved when there is no azimuthal torque (no drag/damping).
        """
        s = self.state
        sin_t = math.sin(s.theta)
        return self.bucket.mass * self.rope.length**2 * sin_t**2 * s.phi_dot

    def get_energy(self) -> Tuple[float, float, float]:
        """
        Compute the mechanical energy components.

        Returns:
            Tuple (kinetic, potential, total) in Joules.

        Kinetic energy:
            T = ½ m L² (θ̇² + sin²θ · φ̇²)

        Potential energy (zero at pivot height, negative below):
            V = −m g L cos(θ)

        Total:
            H = T + V
        """
        s = self.state
        m = self.bucket.mass
        L = self.rope.length
        g = self.gravity

        sin_theta = math.sin(s.theta)
        kinetic = 0.5 * m * L**2 * (s.theta_dot**2 + (sin_theta * s.phi_dot)**2)
        potential = -m * g * L * math.cos(s.theta)
        return kinetic, potential, kinetic + potential

    def reset(self, state: PendulumState | None = None) -> None:
        """Reset the pendulum to the given state or the default initial conditions."""
        self.state = state or PendulumState()
        self._update_tension()


# ---------------------------------------------------------------------------
# Private Helpers
# ---------------------------------------------------------------------------

def _wrap_angle(angle: float) -> float:
    """Wrap an angle to the range [−π, π]."""
    return float((angle + math.pi) % (2 * math.pi) - math.pi)
