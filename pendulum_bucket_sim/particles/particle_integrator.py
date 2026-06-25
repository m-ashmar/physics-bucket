"""
particles/particle_integrator.py
=================================
Upgraded particle force integrator with analytic drag and noise field turbulence.

Replaces the simple semi-implicit Euler drag in kinematics.py with the
roadmap-mandated analytic drag integration, which is unconditionally stable
regardless of dt or particle mass.

Analytic Drag Integration (addresses roadmap review point #4)
-------------------------------------------------------------
Standard Euler drag: v_new = v + (-k|v|v) dt  — conditionally unstable for
large dt or small mass (velocity can reverse sign in a single step).

Analytic solution for quadratic drag (applied per-axis):
    v(t+dt) = v(t) / (1 + k * |v(t)| * dt)
    where k = (rho_air * Cd * A) / (2 * m)

This is unconditionally stable — velocity decays monotonically toward zero
regardless of dt. Even with dt=10s and m=0.001kg, no reversal occurs.

Integration Sequence (per timestep):
    1. Compute turbulence from NoiseField (pre-generated, trilinearly interpolated)
    2. Apply gravity: v += [0, -g, 0] * dt
    3. Apply analytic drag: v_i = v_i / (1 + k * |v| * dt)   [per axis, using |v| before drag]
    4. Apply turbulence: v += noise_sample(pos, t)              [additive velocity kick]
    5. Update position:  p += v * dt   (semi-implicit: uses updated v)
    6. Age particles: age += dt

The turbulence is applied as a velocity perturbation (not an acceleration),
scaled by dt to be frame-rate independent.

CCD Collision Detection
-----------------------
Standard threshold detection can miss canvas impacts when dt is large enough
that a particle tunnels through the Z=0 plane in a single step. CCD (Continuous
Collision Detection) intercepts this:

    For each active particle:
        If pos_old.y > canvas_y AND pos_new.y <= canvas_y:
            Compute exact fraction t_frac = (pos_old.y - canvas_y) / (pos_old.y - pos_new.y)
            Impact point: x_impact = x_old + t_frac * (x_new - x_old)
            Store corrected impact position instead of below-canvas position.

This guarantees zero particles below canvas in the active pool after CCD.
"""

from __future__ import annotations

import numpy as np

from config import GRAVITY, AIR_DENSITY, CanvasConfig
from particles.particle_system import ParticleSystem
from particles.noise_field import NoiseField

from utils.logger import setup_logger
logger = setup_logger("particle_integrator")


# ---------------------------------------------------------------------------
# Analytic Drag Integrator
# ---------------------------------------------------------------------------

def integrate_analytic(
    system: ParticleSystem,
    dt: float,
    noise_field: NoiseField | None = None,
    sim_time: float = 0.0,
    gravity: float = GRAVITY,
    air_density: float = AIR_DENSITY,
    drag_coefficient_cd: float = 0.47,
    noise_scale: float = 1.0,
) -> None:
    """
    Advance all active particles using analytic drag integration.

    This is an O(N) vectorised operation — no Python loops over particles.

    The analytic drag formula v_new = v / (1 + k|v|dt) is unconditionally
    stable and monotonically decreasing in speed, regardless of dt or mass.

    Args:
        system:              ParticleSystem to update in-place.
        dt:                  Physics time step (seconds).
        noise_field:         Pre-generated NoiseField for turbulence. Pass None
                             to disable turbulence (useful for deterministic tests).
        sim_time:            Current simulation time (seconds), used to index
                             the noise field time dimension.
        gravity:             Gravitational acceleration (m/s²).
        air_density:         Air density ρ (kg/m³).
        drag_coefficient_cd: Cd — aerodynamic drag coefficient (sphere: 0.47).
        noise_scale:         Multiplicative scale for turbulence amplitude.
    """
    idx = system.active_indices  # (N_active,)
    if len(idx) == 0:
        return

    # Gather active slices
    pos = system.positions[idx]    # (N, 3) float32
    vel = system.velocities[idx]   # (N, 3) float32
    mass = system.masses[idx]      # (N,) float32
    radii = system.radii[idx]      # (N,) float32

    # ── 1. Gravity ────────────────────────────────────────────────────────
    vel[:, 1] -= gravity * dt

    # ── 2. Analytic drag (per-particle, per-axis) ─────────────────────────
    # k = (ρ_air * Cd * π * r²) / (2 * m)  — per particle
    frontal_area = np.pi * radii ** 2                   # (N,)
    k = (air_density * drag_coefficient_cd * frontal_area) / (2.0 * mass)  # (N,)

    # |v| before drag update — used to scale the per-axis decay
    speed = np.linalg.norm(vel, axis=1)                  # (N,)

    # Denominator for analytic drag: 1 + k * |v| * dt — shape (N, 1) for broadcast
    denom = (1.0 + k * speed * dt)[:, np.newaxis]       # (N, 1)
    # Guard against near-zero denominator (stationary particles: denom = 1.0)
    denom = np.maximum(denom, 1.0)
    vel = vel / denom                                    # (N, 3) — analytic drag

    # ── 3. Turbulence from noise field ────────────────────────────────────
    if noise_field is not None and noise_scale > 0.0:
        turb = noise_field.sample_batch(pos, sim_time)   # (N, 3)
        vel += turb * (noise_scale * dt)

    # ── 4. Position update (semi-implicit: use updated velocity) ──────────
    pos_new = pos + vel * dt                             # (N, 3)

    # ── 5. Write back ─────────────────────────────────────────────────────
    system.velocities[idx] = vel
    system.positions[idx]  = pos_new
    system.ages[idx]       += dt
    
    # ── 6. Log kinematics periodically ────────────────────────────────────
    if not hasattr(system, '_kinematics_tick'):
        system._kinematics_tick = 0
    system._kinematics_tick += 1
    
    if system._kinematics_tick % 200 == 0:
        avg_speed = np.mean(speed)
        logger.debug(f"[KINEMATICS] Integrated {len(idx)} particles | Avg Speed: {avg_speed:.2f} m/s | Analytic Drag applied")


# ---------------------------------------------------------------------------
# CCD Collision Detector
# ---------------------------------------------------------------------------

class CollisionDetector:
    """
    Continuous Collision Detection (CCD) for canvas impacts.

    Detects particles that crossed the canvas Y-plane between the previous
    frame and the current frame, even if dt is large enough to cause tunneling.

    The canvas is modelled as an infinite horizontal plane at y = canvas_y.

    Usage:
        detector = CollisionDetector(canvas_y=-2.0)
        # Before integration, save old positions:
        old_pos = system.positions.copy()
        # Integrate...
        integrate_analytic(system, dt, ...)
        # Detect CCD impacts:
        hit_indices, impact_pos = detector.detect(system, old_pos)
        # Correct positions to exact impact point:
        system.positions[hit_indices] = impact_pos
        # Kill impacted particles after SplatProcessor handles them:
        system.kill_batch(hit_indices)
    """

    def __init__(self, canvas_y: float = CanvasConfig.CANVAS_Z) -> None:
        self.canvas_y = canvas_y

    def detect(
        self,
        system: ParticleSystem,
        positions_before: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Run CCD ray-plane intersection test for all active particles.

        Args:
            system:            The particle system (positions already updated).
            positions_before:  (MAX_N, 3) float32 — positions before integration.

        Returns:
            Tuple (hit_indices, impact_positions):
                hit_indices:     (K,) int64 array of particles that hit the canvas.
                impact_positions:(K, 3) float32 — exact world-space impact point
                                 on the canvas plane, interpolated by CCD.
        """
        idx = system.active_indices
        if len(idx) == 0:
            return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.float32)

        pos_old = positions_before[idx]       # (N, 3)
        pos_new = system.positions[idx]       # (N, 3)

        y_old = pos_old[:, 1]
        y_new = pos_new[:, 1]
        canvas_y = self.canvas_y

        # CCD condition: particle was above canvas and is now at or below it.
        # This catches both normal crossings AND tunneling (large dt).
        crossed = (y_old > canvas_y) & (y_new <= canvas_y)

        # Also catch particles that started below (already-impacted, shouldn't
        # happen if kill_batch is called each frame, but guard defensively)
        already_below = y_old <= canvas_y
        hit_mask = crossed | already_below

        if not np.any(hit_mask):
            return np.empty(0, dtype=np.int64), np.empty((0, 3), dtype=np.float32)

        hit_local = np.where(hit_mask)[0]          # local indices into idx
        hit_global = idx[hit_local]                # global particle indices

        pos_o = pos_old[hit_local]                 # (K, 3)
        pos_n = pos_new[hit_local]                 # (K, 3)
        y_o   = pos_o[:, 1]
        y_n   = pos_n[:, 1]

        # CCD fraction: t_frac = (y_old - canvas_y) / (y_old - y_new)
        # For "already below" particles, t_frac = 0 (use old position)
        dy = y_o - y_n
        safe_dy = np.where(np.abs(dy) > 1e-10, dy, 1.0)  # avoid div-by-zero
        t_frac = np.clip((y_o - canvas_y) / safe_dy, 0.0, 1.0)

        # Exact impact positions on the canvas plane
        impact_pos = pos_o + t_frac[:, np.newaxis] * (pos_n - pos_o)
        impact_pos[:, 1] = canvas_y   # Snap Y exactly to canvas plane

        if not hasattr(self, '_ccd_tick'):
            self._ccd_tick = 0
        self._ccd_tick += 1
        
        # Log collisions
        if len(hit_global) > 0:
            if self._ccd_tick % 10 == 0:
                logger.debug(f"[CCD] {len(hit_global)} particle(s) collided with canvas at Y={canvas_y:.2f}")

        return hit_global, impact_pos.astype(np.float32)

    def detect_simple(self, system: ParticleSystem) -> np.ndarray:
        """
        Simple (non-CCD) canvas collision detection — particles at or below canvas_y.

        Use this when dt is small enough that tunneling is not a concern,
        or when positions have already been CCD-corrected.

        Returns:
            (K,) int64 array of hit particle indices.
        """
        idx = system.active_indices
        if len(idx) == 0:
            return np.empty(0, dtype=np.int64)
        y_positions = system.positions[idx, 1]
        hit_mask = y_positions <= self.canvas_y
        return idx[hit_mask]


# ---------------------------------------------------------------------------
# PaintVolume tracker
# ---------------------------------------------------------------------------

class PaintVolume:
    """
    Tracks the total remaining paint volume in the bucket.

    Each emitted particle represents a volume of ΔV = mass / density.
    This is the canonical source of truth for when emission should stop.

    Args:
        initial_volume:  Total paint volume at simulation start (m³).
        paint_density:   Paint density (kg/m³). Used to convert particle
                         mass to volume for depletion tracking.
    """

    def __init__(
        self,
        initial_volume: float,
        paint_density: float = 1300.0,
    ) -> None:
        if initial_volume < 0.0:
            raise ValueError(f"Initial volume must be ≥ 0, got {initial_volume}.")
        self._initial_volume = initial_volume
        self._remaining = float(initial_volume)
        self._density = paint_density
        self._total_drained = 0.0

    @property
    def remaining(self) -> float:
        """Current paint volume remaining (m³)."""
        return self._remaining

    @property
    def initial_volume(self) -> float:
        return self._initial_volume

    @property
    def is_empty(self) -> bool:
        return self._remaining <= 1e-12

    @property
    def fill_fraction(self) -> float:
        """Fraction of original volume remaining [0, 1]."""
        if self._initial_volume < 1e-12:
            return 0.0
        return float(np.clip(self._remaining / self._initial_volume, 0.0, 1.0))

    def drain_by_mass(self, total_mass_emitted: float) -> float:
        """
        Drain volume equivalent to the given particle mass.

        Args:
            total_mass_emitted: Total mass of particles emitted this step (kg).

        Returns:
            Actual volume drained (may be less if bucket runs dry) (m³).
        """
        volume_requested = total_mass_emitted / self._density
        volume_drained = min(volume_requested, self._remaining)
        self._remaining = max(0.0, self._remaining - volume_drained)
        self._total_drained += volume_drained
        return volume_drained

    def drain_volume(self, volume: float) -> float:
        """Drain a specific volume (m³). Returns actual volume drained."""
        vol = min(float(volume), self._remaining)
        self._remaining = max(0.0, self._remaining - vol)
        self._total_drained += vol
        return vol

    def reset(self) -> None:
        self._remaining = self._initial_volume
        self._total_drained = 0.0

    def __repr__(self) -> str:
        return (
            f"PaintVolume(remaining={self._remaining*1000:.3f}L, "
            f"fill={self.fill_fraction:.1%})"
        )


# ---------------------------------------------------------------------------
# __main__ standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

    print("=== Analytic Drag Stability Test ===")
    # Large dt=0.1s, tiny mass=0.001kg — should be stable with analytic drag
    from particles.particle_system import ParticleSystem

    sys_p = ParticleSystem(capacity=10)
    idx = sys_p.emit(
        position=np.array([0.0, 5.0, 0.0], dtype=np.float32),
        velocity=np.array([10.0, 5.0, 0.0], dtype=np.float32),
        color=np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
        mass=0.001,
        radius=0.005,
    )

    prev_speed = float(np.linalg.norm(sys_p.velocities[idx]))
    reversed_count = 0
    for step in range(50):
        integrate_analytic(sys_p, dt=0.1, noise_field=None, gravity=0.0)
        speed = float(np.linalg.norm(sys_p.velocities[idx]))
        if speed > prev_speed + 1e-6:
            reversed_count += 1
        prev_speed = speed

    print(f"  Large dt=0.1s analytic drag: {'PASS' if reversed_count == 0 else f'FAIL ({reversed_count} reversals)'}")

    print("\n=== CCD Tunneling Test ===")
    sys_p2 = ParticleSystem(capacity=10)
    # Particle starts at y=0.1, large dt will put it at y=-5 in one step
    idx2 = sys_p2.emit(
        position=np.array([1.0, 0.1, 0.5], dtype=np.float32),
        velocity=np.array([0.0, -50.0, 0.0], dtype=np.float32),
        color=np.array([0.0, 1.0, 0.0, 1.0], dtype=np.float32),
        mass=1e-5,
        radius=0.001,
    )
    canvas_y = -2.0
    detector = CollisionDetector(canvas_y=canvas_y)
    pos_before = sys_p2.positions.copy()
    integrate_analytic(sys_p2, dt=0.1, noise_field=None, gravity=GRAVITY)
    hit_idx, impact_pos = detector.detect(sys_p2, pos_before)
    print(f"  Particle ended at y={sys_p2.positions[idx2, 1]:.4f} (below canvas at {canvas_y})")
    print(f"  CCD hit detected: {'YES' if len(hit_idx) > 0 else 'NO'}")
    if len(hit_idx) > 0:
        print(f"  CCD impact position: {impact_pos[0]} (y should be {canvas_y})")
        y_ok = abs(impact_pos[0, 1] - canvas_y) < 1e-5
        print(f"  Impact Y at canvas: {'PASS' if y_ok else 'FAIL'}")

    print("\n=== PaintVolume Test ===")
    pv = PaintVolume(initial_volume=0.010)  # 10 litres
    print(f"  Initial: {pv}")
    pv.drain_by_mass(0.001 * 1300.0)  # drain 1 litre
    print(f"  After drain: {pv}")
    print(f"  Fill fraction: {pv.fill_fraction:.1%} (expected 90%): {'PASS' if abs(pv.fill_fraction - 0.9) < 0.001 else 'FAIL'}")
