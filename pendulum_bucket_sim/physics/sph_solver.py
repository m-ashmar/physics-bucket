"""
physics/sph_solver.py
=====================
Complete SPH (Smoothed Particle Hydrodynamics) fluid solver.

Reference: Müller, Charypar & Gross (2003) — SCA '03.

SPH Fundamentals
----------------
SPH approximates a continuous field A(r) by sampling it at particle positions
and convolving with a smoothing kernel W:

    A(rᵢ) ≈ Σⱼ mⱼ · (Aⱼ / ρⱼ) · W(|rᵢ − rⱼ|, h)

All quantities (density, pressure, velocity) are derived from this principle.

Simulation Pipeline (one step)
-------------------------------
    ┌─────────────────────────────────────────────────────────────────┐
    │  1. Rebuild SpatialHash with current particle positions         │
    │  2. Density pass: ρᵢ = Σⱼ mⱼ W_poly6(|rᵢ−rⱼ|², h²)           │
    │  3. Pressure pass: Pᵢ = k_s · (ρᵢ − ρ₀)   [linear EOS]       │
    │  4. Force pass:                                                 │
    │       F_pressure  = −mᵢ Σⱼ mⱼ (Pᵢ/ρᵢ² + Pⱼ/ρⱼ²) ∇W_spiky   │
    │       F_viscosity =  μ mᵢ Σⱼ mⱼ (vⱼ−vᵢ)/ρⱼ · ∇²W_visc       │
    │       F_gravity   = mᵢ g  (−y direction)                       │
    │  5. Integration: Semi-Implicit Euler on SPH acceleration        │
    └─────────────────────────────────────────────────────────────────┘

Equation of State (EOS)
-----------------------
Weakly Compressible SPH uses a linear EOS that permits small density
deviations from the rest density ρ₀:

    P = k_s · (ρ − ρ₀)

    - At rest density (ρ = ρ₀):  P = 0  (no net pressure force).
    - Over-compressed (ρ > ρ₀):  P > 0  (repulsive pressure, resists compression).
    - Under-compressed (ρ < ρ₀): P < 0  (attractive pressure, resists expansion).

Symmetric Pressure Force
------------------------
The pressure force on particle i due to j uses the symmetric formulation:

    F_pressure = −mᵢ Σⱼ mⱼ · (Pᵢ/ρᵢ² + Pⱼ/ρⱼ²) · ∇W_spiky(rᵢ − rⱼ, h)

This is derived from the gradient of the pressure field and ensures that
F_ij = −F_ji exactly, guaranteeing global momentum conservation.

Viscosity Force
---------------
    F_viscosity = μ mᵢ Σⱼ mⱼ · (vⱼ − vᵢ) / ρⱼ · ∇²W_viscosity(|rᵢ−rⱼ|, h)

The positive Laplacian kernel guarantees this force always acts to diffuse
velocity differences (correct physical damping).

Surface Tension (optional, disabled by default)
-----------------------------------------------
A colour-field-based surface tension term can be added in a future pass.
The CSF (Continuum Surface Force) model is the standard approach.

Numba Readiness
---------------
The critical inner loops are isolated inside private `_pass_*` methods
with only NumPy array operations.  Phase 7 will wrap these with @njit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from config import GRAVITY, AIR_DENSITY
from particles.particle_system import ParticleSystem, SpatialHash
from physics.sph_kernels import (
    KernelCoefficients,
    kernel_coefficients,
    W_poly6_vec,
    grad_W_spiky_batch,
    lap_W_viscosity_vec,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class SPHConfig:
    """
    All parameters governing the SPH fluid simulation.

    Physical baseline (water at 20°C):
        ρ₀ = 998 kg/m³,  μ = 0.001 Pa·s

    Paint is considerably more viscous:
        ρ₀ ≈ 1300 kg/m³,  μ ≈ 0.1–1.0 Pa·s  (depends on paint type).
    """
    smoothing_length: float = 0.05     # h — support radius (metres)
    rest_density: float = 1300.0       # ρ₀ — rest density of paint (kg/m³)
    stiffness: float = 500.0           # k_s — EOS stiffness constant (Pa·m³/kg)
    viscosity: float = 0.5             # μ  — dynamic viscosity (Pa·s)
    gravity: float = GRAVITY           # g  — gravitational acceleration (m/s²)
    surface_tension: float = 0.0       # σ  — surface tension coefficient (disabled)
    min_density: float = 1.0           # ρ_min — floor to prevent division by zero


# ---------------------------------------------------------------------------
# SPHSolver
# ---------------------------------------------------------------------------

class SPHSolver:
    """
    Full SPH fluid solver operating on a shared ParticleSystem.

    The solver reads from and writes to the ParticleSystem's pre-allocated
    SPH extension fields (densities, pressures, smoothing_h).  Integration
    updates the core positions and velocities arrays.

    Args:
        particle_system: The shared SoA particle pool (from Phase 4).
        spatial_hash:    The spatial hash structure (rebuilt each step).
        config:          SPH simulation parameters.
    """

    def __init__(
        self,
        particle_system: ParticleSystem,
        spatial_hash: SpatialHash,
        config: Optional[SPHConfig] = None,
    ) -> None:
        self._sys = particle_system
        self._hash = spatial_hash
        self.config = config or SPHConfig()

        # Pre-compute kernel coefficients (expensive; done once per h change).
        self._kcoeff: KernelCoefficients = kernel_coefficients(self.config.smoothing_length)

        # Transient acceleration buffer — allocated once, reused every step.
        # Shape: (capacity, 3).  Written during force pass, read during integration.
        self._accelerations = np.zeros(
            (particle_system.capacity, 3), dtype=np.float64
        )

        # Statistics
        self.step_count: int = 0
        self.last_density_min: float = 0.0
        self.last_density_max: float = 0.0

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def step(self, dt: float) -> None:
        """
        Advance the SPH simulation by one fixed time step.

        Pipeline:
            rebuild hash → density → pressure → forces → integrate

        Args:
            dt: Fixed physics time step (seconds).
        """
        idx = self._sys.active_indices
        if len(idx) == 0:
            return

        # 1. Rebuild spatial hash with current positions
        self._hash.build(self._sys.positions, self._sys.active)

        # 2. Compute density for each particle
        self._pass_density(idx)

        # 3. Apply Equation of State to compute pressures
        self._pass_pressure(idx)

        # 4. Compute all forces → write to acceleration buffer
        self._accelerations[idx] = 0.0          # clear stale data
        self._pass_forces(idx)

        # 5. Integrate: Semi-Implicit Euler
        self._integrate(idx, dt)

        # 6. Update statistics
        self.last_density_min = float(self._sys.densities[idx].min())
        self.last_density_max = float(self._sys.densities[idx].max())
        self.step_count += 1

    def set_smoothing_length(self, h: float) -> None:
        """Change the smoothing length and recompute kernel coefficients."""
        self.config.smoothing_length = h
        self._kcoeff = kernel_coefficients(h)
        self._hash.cell_size = h

    # ------------------------------------------------------------------
    # 1. Density Pass
    # ------------------------------------------------------------------

    def _pass_density(self, idx: np.ndarray) -> None:
        """
        Compute mass-weighted density for each active particle.

        Density estimator:
            ρᵢ = Σⱼ mⱼ · W_poly6(|rᵢ − rⱼ|², h²)

        The self-contribution (j = i) is included naturally — each particle
        contributes its own mass to its density estimate.

        Complexity: O(N · k) where k = mean neighbors per particle.
        Numba target: outer for-loop over idx.
        """
        h = self.config.smoothing_length
        kc = self._kcoeff
        positions = self._sys.positions
        masses    = self._sys.masses

        for i in idx:
            pos_i = positions[i].astype(np.float64)

            # Neighbor query via spatial hash — O(k) retrieval
            neighbors = self._hash.query_radius(
                query_pos=pos_i,
                radius=h,
                positions=positions,
            )

            if len(neighbors) == 0:
                self._sys.densities[i] = self.config.min_density
                continue

            pos_j  = positions[neighbors].astype(np.float64)   # (k, 3)
            diff   = pos_i - pos_j                              # (k, 3)
            r_sq   = np.einsum("ij,ij->i", diff, diff)          # (k,)  r²

            # Vectorised Poly6 kernel evaluation
            w_vals = W_poly6_vec(r_sq, kc)                      # (k,)

            # ρᵢ = Σⱼ mⱼ · W(|rᵢ − rⱼ|², h²)
            density = float(np.dot(masses[neighbors].astype(np.float64), w_vals))
            self._sys.densities[i] = max(density, self.config.min_density)

    # ------------------------------------------------------------------
    # 2. Pressure Pass  —  Equation of State
    # ------------------------------------------------------------------

    def _pass_pressure(self, idx: np.ndarray) -> None:
        """
        Compute pressure from density using the linear Equation of State.

        P = k_s · (ρ − ρ₀)

        Vectorised over all active particles simultaneously.
        """
        ks = self.config.stiffness
        rho0 = self.config.rest_density

        densities = self._sys.densities[idx]
        self._sys.pressures[idx] = (ks * (densities - rho0)).astype(np.float32)

    # ------------------------------------------------------------------
    # 3. Force Pass
    # ------------------------------------------------------------------

    def _pass_forces(self, idx: np.ndarray) -> None:
        """
        Compute pressure + viscosity + gravity forces for all active particles.
        Results are written to self._accelerations[i] (force / mass = acceleration).

        Pressure Force (symmetric, momentum-conserving):
            F_p(i) = −mᵢ Σⱼ mⱼ (Pᵢ/ρᵢ² + Pⱼ/ρⱼ²) · ∇W_spiky(rᵢ−rⱼ, h)

        Viscosity Force:
            F_v(i) = μ mᵢ Σⱼ mⱼ (vⱼ−vᵢ)/ρⱼ · ∇²W_viscosity(|rᵢ−rⱼ|, h)

        Gravity:
            a_g = [0, −g, 0]

        Numba target: outer for-loop over idx.
        """
        h   = self.config.smoothing_length
        mu  = self.config.viscosity
        g   = self.config.gravity
        kc  = self._kcoeff

        positions  = self._sys.positions
        velocities = self._sys.velocities
        masses     = self._sys.masses
        densities  = self._sys.densities
        pressures  = self._sys.pressures

        for i in idx:
            pos_i = positions[i].astype(np.float64)
            vel_i = velocities[i].astype(np.float64)
            rho_i = float(densities[i])
            p_i   = float(pressures[i])
            m_i   = float(masses[i])

            neighbors = self._hash.query_radius(pos_i, h, positions)

            # Exclude self from force computation (self-force is zero by symmetry)
            neighbors = neighbors[neighbors != i]

            if len(neighbors) == 0:
                self._accelerations[i, 1] -= g  # gravity only
                continue

            pos_j  = positions[neighbors].astype(np.float64)    # (k, 3)
            vel_j  = velocities[neighbors].astype(np.float64)   # (k, 3)
            m_j    = masses[neighbors].astype(np.float64)        # (k,)
            rho_j  = densities[neighbors].astype(np.float64)    # (k,)
            p_j    = pressures[neighbors].astype(np.float64)    # (k,)

            r_vecs = pos_i - pos_j                               # (k, 3)  rᵢ − rⱼ
            rs     = np.linalg.norm(r_vecs, axis=1)              # (k,)

            # ── Pressure force ────────────────────────────────────────────
            # Symmetric pressure term: (Pᵢ/ρᵢ² + Pⱼ/ρⱼ²)
            safe_rho_j = np.maximum(rho_j, self.config.min_density)
            pressure_term = (
                p_i  / (rho_i ** 2) +
                p_j  / (safe_rho_j ** 2)
            )                                                     # (k,)

            # Spiky gradient: (k, 3)
            grad_w = grad_W_spiky_batch(r_vecs, rs, kc)          # (k, 3)

            # F_p / m_i = −Σⱼ mⱼ · pressure_term · ∇W
            # (k,) * (k,3) → (k,3) → sum → (3,)
            a_pressure = -np.sum(
                (m_j * pressure_term)[:, np.newaxis] * grad_w,
                axis=0,
            )                                                     # (3,)

            # ── Viscosity force ───────────────────────────────────────────
            # ∇²W_visc — Laplacian: (k,)
            lap_w = lap_W_viscosity_vec(rs, kc)                  # (k,)

            # Relative velocity: vⱼ − vᵢ,  shape (k, 3)
            vel_diff = vel_j - vel_i

            # F_v / m_i = μ Σⱼ mⱼ (vⱼ−vᵢ)/ρⱼ · ∇²W
            # (k,) / (k,) → (k,),  then *(k,3) → (k,3)
            visc_scale = (m_j / safe_rho_j) * lap_w              # (k,)
            a_viscosity = mu * np.sum(
                visc_scale[:, np.newaxis] * vel_diff,
                axis=0,
            )                                                     # (3,)

            # ── Gravity ───────────────────────────────────────────────────
            a_gravity = np.array([0.0, -g, 0.0])

            # ── Accumulate total acceleration ─────────────────────────────
            self._accelerations[i] += a_pressure + a_viscosity + a_gravity

    # ------------------------------------------------------------------
    # 4. Integration  —  Semi-Implicit Euler
    # ------------------------------------------------------------------

    def _integrate(self, idx: np.ndarray, dt: float) -> None:
        """
        Advance velocity and position using Semi-Implicit Euler.

            v_new = v + a · dt        (update velocity with SPH acceleration)
            p_new = p + v_new · dt    (update position with NEW velocity)

        Vectorised over all active particles simultaneously.
        """
        accel = self._accelerations[idx].astype(np.float32)   # (N, 3)
        vel   = self._sys.velocities[idx]                      # (N, 3) view
        pos   = self._sys.positions[idx]                       # (N, 3) view

        vel_new = vel + accel * dt
        pos_new = pos + vel_new * dt

        self._sys.velocities[idx] = vel_new
        self._sys.positions[idx]  = pos_new

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def get_total_kinetic_energy(self) -> float:
        """
        Compute the total kinetic energy of the SPH fluid.
            KE = Σᵢ ½ mᵢ |vᵢ|²
        """
        idx = self._sys.active_indices
        if len(idx) == 0:
            return 0.0
        vel = self._sys.velocities[idx].astype(np.float64)
        m   = self._sys.masses[idx].astype(np.float64)
        speed_sq = np.einsum("ij,ij->i", vel, vel)
        return float(0.5 * np.dot(m, speed_sq))

    def get_total_momentum(self) -> np.ndarray:
        """
        Compute the total linear momentum p = Σᵢ mᵢ vᵢ.
        Should be conserved under symmetric pressure forces.
        """
        idx = self._sys.active_indices
        if len(idx) == 0:
            return np.zeros(3, dtype=np.float64)
        vel = self._sys.velocities[idx].astype(np.float64)
        m   = self._sys.masses[idx].astype(np.float64)
        return np.einsum("i,ij->j", m, vel)

    def get_mean_density(self) -> float:
        """Return the mean density of all active particles."""
        idx = self._sys.active_indices
        if len(idx) == 0:
            return 0.0
        return float(np.mean(self._sys.densities[idx]))

    def __repr__(self) -> str:
        return (
            f"SPHSolver(h={self.config.smoothing_length}, "
            f"ρ₀={self.config.rest_density}, "
            f"k={self.config.stiffness}, "
            f"μ={self.config.viscosity}, "
            f"steps={self.step_count})"
        )
