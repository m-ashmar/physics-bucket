"""
particles/emitter.py
====================
Pendulum-to-particle bridge.

The Emitter reads the instantaneous 3D position and velocity of the
pendulum bucket tip and converts them into a stream of paint droplets
using a probabilistic sub-frame emission model.

Emission Model
--------------
Paint exits the bucket through a circular hole of radius r_hole in the
bottom face.  The flow velocity relative to the bucket is governed by
Torricelli's theorem:
    v_exit = √(2 g h_fluid)
where h_fluid is the effective fluid head above the hole.  We simplify
this to a configurable exit_speed parameter set during construction.

Each physics step the emitter accumulates a fractional particle count:
    n_accumulator += emission_rate * dt

When the accumulator ≥ 1, floor(accumulator) new particles are spawned
and the fractional remainder is carried forward.  This ensures the
correct average rate regardless of the fixed dt chosen.

Velocity jitter (spray dispersion):
    Each particle receives the bucket velocity plus a Gaussian random
    perturbation in the tangent plane of the hole opening:
        v_particle = v_bucket + v_exit_dir + N(0, σ_jitter)
    σ_jitter controls how wide the spray cone is.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from config import GRAVITY, ParticleConfig
from particles.particle_system import ParticleSystem
from utils.math_utils import Vector3


# ---------------------------------------------------------------------------
# Emitter
# ---------------------------------------------------------------------------

class Emitter:
    """
    Spawns paint particles from the pendulum bucket tip.

    Args:
        particle_system: The shared ParticleSystem to emit into.
        emission_rate:   Target emission rate in particles per second.
        exit_speed:      Downward exit speed of paint leaving the hole (m/s).
                         Governed by Torricelli's theorem: v = √(2gh).
        velocity_jitter: Std-dev of Gaussian noise added to each particle's
                         exit velocity (m/s).  Controls spray cone width.
        particle_mass:   Mass of each emitted droplet (kg).
        particle_radius: Radius of each emitted droplet (m).
        color:           RGBA float32 array in [0, 1]. Default is opaque red.
        rng_seed:        Optional random seed for reproducibility in testing.
    """

    def __init__(
        self,
        particle_system: ParticleSystem,
        emission_rate: float = ParticleConfig.EMISSION_RATE,
        exit_speed: float = 1.5,
        velocity_jitter: float = 0.15,
        particle_mass: float = ParticleConfig.PARTICLE_MASS,
        particle_radius: float = ParticleConfig.PARTICLE_RADIUS,
        color: Optional[np.ndarray] = None,
        rng_seed: Optional[int] = None,
    ) -> None:
        self._system = particle_system
        self.emission_rate: float = emission_rate
        self.exit_speed: float = exit_speed
        self.velocity_jitter: float = velocity_jitter
        self.particle_mass: float = particle_mass
        self.particle_radius: float = particle_radius
        self.color: np.ndarray = (
            color if color is not None
            else np.array([0.85, 0.12, 0.08, 1.0], dtype=np.float32)
        )
        self._rng = np.random.default_rng(rng_seed)

        # Sub-frame accumulator — carries the fractional particle count
        # between steps so the long-run average equals emission_rate exactly.
        self._accumulator: float = 0.0

        # Statistics
        self.total_emitted: int = 0

    # ------------------------------------------------------------------
    # Primary API
    # ------------------------------------------------------------------

    def process(
        self,
        bucket_position: Vector3,
        bucket_velocity: Vector3,
        dt: float,
    ) -> int:
        """
        Advance the emitter by one physics step and spawn pending particles.

        Args:
            bucket_position: Current 3D world-space position of bucket tip.
            bucket_velocity: Current 3D world-space velocity of bucket.
            dt:              Physics time step (seconds).

        Returns:
            Number of particles successfully emitted this step.
        """
        if self._system.is_full:
            return 0

        # Accumulate fractional particles
        self._accumulator += self.emission_rate * dt
        n_to_emit = int(self._accumulator)
        self._accumulator -= n_to_emit

        if n_to_emit <= 0:
            return 0

        # Clamp to available pool slots
        n_available = len(self._system._free_list)
        n_to_emit = min(n_to_emit, n_available)

        if n_to_emit == 0:
            return 0

        # Build batch arrays
        positions  = self._sample_positions(bucket_position, n_to_emit)
        velocities = self._sample_velocities(bucket_velocity, n_to_emit)
        colors     = np.tile(self.color, (n_to_emit, 1))
        masses     = np.full(n_to_emit, self.particle_mass,  dtype=np.float32)
        radii      = np.full(n_to_emit, self.particle_radius, dtype=np.float32)

        emitted_indices = self._system.emit_batch(
            positions, velocities, colors, masses, radii
        )
        n_actual = len(emitted_indices)
        self.total_emitted += n_actual
        return n_actual

    # ------------------------------------------------------------------
    # Sampling helpers
    # ------------------------------------------------------------------

    def _sample_positions(
        self, bucket_position: Vector3, n: int
    ) -> np.ndarray:
        """
        Sample n spawn positions near the bucket's hole centre.

        Particles originate uniformly within a disk of radius r_hole
        below the bucket centre.  Disk sampling uses the rejection-free
        formula:  r = r_hole · √U,  θ = 2π · V  (U, V ~ Uniform[0,1])
        This gives a uniform area distribution (not a clumped centre).
        """
        hole_radius = ParticleConfig.HOLE_RADIUS

        # Uniform disk sampling
        u = self._rng.random(n).astype(np.float32)
        v = self._rng.random(n).astype(np.float32)
        r = hole_radius * np.sqrt(u)
        angle = 2.0 * math.pi * v

        # Disk lies in the XZ plane (bucket hole points downward along -Y)
        dx = r * np.cos(angle)
        dz = r * np.sin(angle)
        dy = np.zeros(n, dtype=np.float32)

        offsets = np.stack([dx, dy, dz], axis=1)

        origin = np.array(
            [bucket_position.x, bucket_position.y, bucket_position.z],
            dtype=np.float32,
        )
        return origin + offsets

    def _sample_velocities(
        self, bucket_velocity: Vector3, n: int
    ) -> np.ndarray:
        """
        Sample n initial velocities for emitted particles.

        Each particle receives:
          - The full bucket velocity (paint is carried with the bucket)
          - A downward exit component along -Y (Torricelli flow)
          - Gaussian jitter in XZ plane (spray cone dispersion)

        v_i = v_bucket + [jitter_x, −exit_speed, jitter_z]
        jitter ~ N(0, σ_jitter²)
        """
        base_vel = np.array(
            [bucket_velocity.x, bucket_velocity.y, bucket_velocity.z],
            dtype=np.float32,
        )

        jitter_xz = self._rng.normal(
            loc=0.0,
            scale=self.velocity_jitter,
            size=(n, 3),
        ).astype(np.float32)

        # Y jitter replaced by deterministic downward exit
        jitter_xz[:, 1] = 0.0

        exit_component = np.zeros((n, 3), dtype=np.float32)
        exit_component[:, 1] = -self.exit_speed  # Paint falls downward

        return base_vel + exit_component + jitter_xz

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------

    def set_color(self, rgba: np.ndarray) -> None:
        """Change the paint colour.  rgba must be a (4,) float32 in [0, 1]."""
        self.color = np.asarray(rgba, dtype=np.float32)

    def reset(self) -> None:
        """Reset the accumulator and statistics counter."""
        self._accumulator = 0.0
        self.total_emitted = 0

    def __repr__(self) -> str:
        return (
            f"Emitter(rate={self.emission_rate}/s, "
            f"emitted={self.total_emitted}, "
            f"pool_free={len(self._system._free_list)})"
        )
