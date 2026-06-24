"""
particles/kinematics.py
=======================
Vectorised mid-air particle force integration and canvas collision detection.

All functions operate directly on the SoA NumPy arrays of a ParticleSystem
using pure NumPy — no Python loops over particles.  This gives near-C speeds
via NumPy's internal BLAS/LAPACK routines and is the correct preparation for
the Numba @njit(parallel=True) pass planned for Phase 7.

Forces Applied
--------------
1. Gravity (body force):
       F_gravity = m · g   (direction: −y)
       a_gravity = [0, −g, 0]   (independent of mass → uniform acceleration)

2. Quadratic Aerodynamic Drag (velocity-dependent):
       F_drag = −½ · ρ_air · Cd · A · |v| · v
       a_drag = F_drag / m = −(½ · ρ_air · Cd · A / m) · |v| · v

   Per-particle drag coefficient:
       drag_coeff[i] = ½ · ρ_air · Cd · π · r²[i] / m[i]

   The magnitude |v| = ‖v‖ is computed once per particle per step, then
   used to scale the velocity vector:
       Δv_drag = −drag_coeff · |v| · v · dt

Integration Scheme — Semi-Implicit Euler
-----------------------------------------
As decided in the roadmap (O(dt) accuracy, symplectic, no drift):
    v_new = v + a_total · dt    (velocity first)
    p_new = p + v_new · dt      (position with new velocity)

Collision Detection
-------------------
A particle is considered to have hit the canvas when its y-coordinate
crosses below the canvas Z-plane (stored as canvas_y in world space).
    hit_mask = active AND (positions[:, 1] <= canvas_y)

The function returns the indices of all hitting particles so the caller
(SimulationContext) can pass them to SplatProcessor and then kill them.
"""

from __future__ import annotations

import numpy as np

from config import GRAVITY, AIR_DENSITY, CanvasConfig
from particles.particle_system import ParticleSystem


# ---------------------------------------------------------------------------
# Force Integration
# ---------------------------------------------------------------------------

def integrate(
    system: ParticleSystem,
    dt: float,
    gravity: float = GRAVITY,
    air_density: float = AIR_DENSITY,
    drag_coefficient_cd: float = 0.47,
) -> None:
    """
    Advance all active particles by one physics step using Semi-Implicit Euler.

    This is an O(N) fully vectorised operation.  There are no Python-level
    loops over particles.

    Steps:
        1. Gather indices of all active particles.
        2. Compute per-particle drag coefficient (scalar per particle).
        3. Compute |v| (speed) for each particle.
        4. Accumulate total acceleration: a = a_gravity + a_drag.
        5. Update velocity: v_new = v + a · dt
        6. Update position: p_new = p + v_new · dt
        7. Age particles by dt.

    Args:
        system:             The ParticleSystem to update in-place.
        dt:                 Physics time step in seconds.
        gravity:            Gravitational acceleration magnitude (m/s²).
        air_density:        Air density ρ (kg/m³).
        drag_coefficient_cd: Cd — drag coefficient for a sphere (default 0.47).
    """
    idx = system.active_indices  # shape (N_active,)
    if len(idx) == 0:
        return

    # ── Gather active slices (views, not copies) ──────────────────────────
    pos = system.positions[idx]   # (N, 3) float32
    vel = system.velocities[idx]  # (N, 3) float32
    mass = system.masses[idx]     # (N,)   float32
    radii = system.radii[idx]     # (N,)   float32

    # ── Gravity acceleration ──────────────────────────────────────────────
    # a_gravity = [0, −g, 0], same for all particles
    a_gravity = np.zeros_like(vel)         # (N, 3)
    a_gravity[:, 1] = -gravity

    # ── Aerodynamic drag acceleration ─────────────────────────────────────
    # Per-particle frontal area: A = π r²
    frontal_area = np.pi * radii ** 2      # (N,) float32

    # Per-particle normalised drag coefficient: C_n = ½ρCdA / m
    # Shape: (N,)
    drag_norm = (0.5 * air_density * drag_coefficient_cd * frontal_area / mass)

    # Speed |v| per particle — L2 norm along axis=1, shape (N,)
    speed = np.linalg.norm(vel, axis=1)    # (N,)

    # a_drag = −C_n · |v| · v
    # Broadcasting: drag_norm (N,) * speed (N,) → (N,), then * vel (N,3) → (N,3)
    drag_scale = drag_norm * speed         # (N,)
    a_drag = -(drag_scale[:, np.newaxis] * vel)   # (N, 3)

    # ── Total acceleration ────────────────────────────────────────────────
    a_total = a_gravity + a_drag           # (N, 3)

    # ── Semi-Implicit Euler integration ───────────────────────────────────
    vel_new = vel + a_total * dt           # Update velocity first
    pos_new = pos + vel_new * dt           # Then use new velocity for position

    # ── Write back into SoA arrays ────────────────────────────────────────
    system.velocities[idx] = vel_new
    system.positions[idx]  = pos_new
    system.ages[idx]       += dt


# ---------------------------------------------------------------------------
# Collision Detection
# ---------------------------------------------------------------------------

def detect_canvas_collisions(
    system: ParticleSystem,
    canvas_y: float = CanvasConfig.CANVAS_Z,
) -> np.ndarray:
    """
    Detect active particles that have crossed the canvas Y-plane.

    The canvas is modelled as an infinite horizontal plane at y = canvas_y
    (in world space, Y is the up-axis, so the floor is at a negative Y value).

    Args:
        system:    The particle system.
        canvas_y:  World-space Y coordinate of the canvas surface.

    Returns:
        1-D int64 array of particle indices that have hit the canvas this step.
        These particles are still active — the caller must call system.kill_batch()
        after processing the impacts.
    """
    idx = system.active_indices
    if len(idx) == 0:
        return np.empty(0, dtype=np.int64)

    y_positions = system.positions[idx, 1]     # (N_active,) — Y coordinates
    hit_mask = y_positions <= canvas_y          # (N_active,) bool

    return idx[hit_mask]


def get_impact_data(
    system: ParticleSystem,
    hit_indices: np.ndarray,
) -> dict:
    """
    Extract the collision data needed by SplatProcessor for each impacting particle.

    Returns a dict of arrays (one row per hit particle) rather than a list of
    structs to keep data locality high and avoid Python object overhead.

    Args:
        system:       The particle system.
        hit_indices:  1-D int64 array of indices returned by detect_canvas_collisions.

    Returns:
        dict with keys:
            'positions'  — (K, 3) float32 — world-space impact XYZ
            'velocities' — (K, 3) float32 — velocity at impact
            'colors'     — (K, 4) float32 — particle RGBA colour
            'masses'     — (K,)   float32 — particle mass
            'radii'      — (K,)   float32 — particle radius
            'speeds'     — (K,)   float32 — scalar impact speed |v|
    """
    if len(hit_indices) == 0:
        return {
            'positions':  np.empty((0, 3), dtype=np.float32),
            'velocities': np.empty((0, 3), dtype=np.float32),
            'colors':     np.empty((0, 4), dtype=np.float32),
            'masses':     np.empty(0,      dtype=np.float32),
            'radii':      np.empty(0,      dtype=np.float32),
            'speeds':     np.empty(0,      dtype=np.float32),
        }

    vels = system.velocities[hit_indices]
    return {
        'positions':  system.positions[hit_indices].copy(),
        'velocities': vels.copy(),
        'colors':     system.colors[hit_indices].copy(),
        'masses':     system.masses[hit_indices].copy(),
        'radii':      system.radii[hit_indices].copy(),
        'speeds':     np.linalg.norm(vels, axis=1).astype(np.float32),
    }
