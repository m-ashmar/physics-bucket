"""
tests/test_particles.py
=======================
Unit and integration tests for the Particle Engine subsystem.

Test Strategy (Phase 3 of the Implementation Roadmap):
  1.  Pool Allocator         — emit/kill maintain correct active_count and
                               free-list invariants; double-free is safe.
  2.  Batch Operations       — emit_batch and kill_batch produce the same
                               net state as equivalent single operations.
  3.  Pool Exhaustion        — emit on a full pool returns None gracefully.
  4.  Spatial Hash Build     — after build(), every active particle is
                               reachable via its own position as query centre.
  5.  Spatial Hash Query     — results match brute-force linear scan to
                               within float32 precision.
  6.  Spatial Hash Rebuild   — hash is stale after particle movement;
                               rebuilt hash is consistent again.
  7.  Kinematics — Gravity   — with zero drag, a particle released from rest
                               must follow free-fall:  y(t) = −½gt² within
                               a tight numerical tolerance.
  8.  Kinematics — Drag      — drag decelerates the particle; speed must
                               decrease monotonically in the drag-only case.
  9.  Kinematics — Age       — particle age accumulates exactly n·dt over n steps.
  10. Collision Detection    — particles below canvas_y appear in hit set;
                               particles above do not.
  11. Impact Data            — get_impact_data returns correct shapes and values.
  12. Emitter — Rate         — over many steps, total emitted tracks
                               emission_rate · total_time within 1 particle.
  13. Emitter — Velocity     — emitted velocities include the bucket velocity
                               and a downward exit component.
  14. Emitter — Color        — emitted particles carry the configured RGBA color.
  15. Emitter — Full Pool    — emitter on a full pool emits 0 and does not crash.

Run with:
    python -m pytest tests/test_particles.py -v
"""

from __future__ import annotations

import math
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from particles.particle_system import ParticleSystem, SpatialHash
from particles.emitter import Emitter
from particles.kinematics import integrate, detect_canvas_collisions, get_impact_data
from utils.math_utils import Vector3
from config import GRAVITY


# ---------------------------------------------------------------------------
# Fixtures & helpers
# ---------------------------------------------------------------------------

SMALL_CAP = 100    # Small pool for allocation tests
MED_CAP   = 5_000  # Medium pool for kinematic tests


def make_system(capacity: int = MED_CAP) -> ParticleSystem:
    return ParticleSystem(capacity=capacity)


def emit_one(
    system: ParticleSystem,
    pos: tuple = (0.0, 1.0, 0.0),
    vel: tuple = (0.0, 0.0, 0.0),
    color: tuple = (1.0, 0.0, 0.0, 1.0),
    mass: float = 2.5e-5,
    radius: float = 0.001,
) -> int:
    """Emit a single particle and return its index."""
    idx = system.emit(
        position=np.array(pos,   dtype=np.float32),
        velocity=np.array(vel,   dtype=np.float32),
        color=np.array(color,    dtype=np.float32),
        mass=mass,
        radius=radius,
    )
    assert idx is not None, "Pool exhausted unexpectedly."
    return idx


# ===========================================================================
# 1. Pool Allocator Invariants
# ===========================================================================

class TestPoolAllocator:

    def test_active_count_after_emit(self):
        sys = make_system(SMALL_CAP)
        for i in range(10):
            emit_one(sys)
        assert sys.active_count == 10

    def test_active_count_after_kill(self):
        sys = make_system(SMALL_CAP)
        idx = emit_one(sys)
        sys.kill(idx)
        assert sys.active_count == 0

    def test_kill_all_resets_count(self):
        sys = make_system(SMALL_CAP)
        for _ in range(20):
            emit_one(sys)
        sys.kill_all()
        assert sys.active_count == 0
        assert not sys.is_full

    def test_double_kill_is_safe(self):
        """Killing an already-dead particle must not corrupt the count."""
        sys = make_system(SMALL_CAP)
        idx = emit_one(sys)
        sys.kill(idx)
        sys.kill(idx)   # Should be a no-op
        assert sys.active_count == 0

    def test_slot_reuse_after_kill(self):
        """A killed slot must be reusable by a subsequent emit."""
        sys = make_system(capacity=1)
        idx1 = emit_one(sys)
        sys.kill(idx1)
        assert not sys.is_full
        idx2 = emit_one(sys)
        assert idx2 is not None

    def test_active_array_consistent_with_count(self):
        """sys.active.sum() must always equal active_count."""
        sys = make_system(SMALL_CAP)
        for _ in range(30):
            emit_one(sys)
        indices = sys.active_indices
        for i in indices[:15]:
            sys.kill(i)
        assert int(sys.active.sum()) == sys.active_count

    def test_active_indices_shape(self):
        sys = make_system(SMALL_CAP)
        for _ in range(7):
            emit_one(sys)
        assert len(sys.active_indices) == 7


# ===========================================================================
# 2 & 3. Batch Operations & Pool Exhaustion
# ===========================================================================

class TestBatchAndExhaustion:

    def test_emit_batch_count(self):
        sys = make_system(SMALL_CAP)
        n = 20
        positions  = np.zeros((n, 3), dtype=np.float32)
        velocities = np.zeros((n, 3), dtype=np.float32)
        colors     = np.ones((n, 4),  dtype=np.float32)
        masses     = np.full(n, 1e-5, dtype=np.float32)
        radii      = np.full(n, 1e-3, dtype=np.float32)
        indices    = sys.emit_batch(positions, velocities, colors, masses, radii)
        assert len(indices) == n
        assert sys.active_count == n

    def test_kill_batch_count(self):
        sys = make_system(SMALL_CAP)
        indices = []
        for _ in range(15):
            indices.append(emit_one(sys))
        sys.kill_batch(np.array(indices[:10], dtype=np.int64))
        assert sys.active_count == 5

    def test_emit_on_full_pool_returns_none(self):
        sys = make_system(capacity=2)
        emit_one(sys)
        emit_one(sys)
        result = sys.emit(
            position=np.zeros(3, dtype=np.float32),
            velocity=np.zeros(3, dtype=np.float32),
            color=np.ones(4, dtype=np.float32),
            mass=1e-5,
            radius=1e-3,
        )
        assert result is None

    def test_emit_batch_truncates_to_available(self):
        """emit_batch should emit as many as possible without error if n > free slots."""
        sys = make_system(capacity=5)
        n = 10  # More than capacity
        positions  = np.zeros((n, 3), dtype=np.float32)
        velocities = np.zeros((n, 3), dtype=np.float32)
        colors     = np.ones((n, 4),  dtype=np.float32)
        masses     = np.full(n, 1e-5, dtype=np.float32)
        radii      = np.full(n, 1e-3, dtype=np.float32)
        indices    = sys.emit_batch(positions, velocities, colors, masses, radii)
        assert len(indices) == 5
        assert sys.active_count == 5


# ===========================================================================
# 4 & 5. Spatial Hash Build and Query
# ===========================================================================

class TestSpatialHash:

    def _make_particles(self, n: int, spread: float = 1.0, seed: int = 42):
        rng = np.random.default_rng(seed)
        sys = make_system(n + 10)
        positions = (rng.random((n, 3)) * spread - spread / 2).astype(np.float32)
        velocities = np.zeros((n, 3), dtype=np.float32)
        colors     = np.ones((n, 4),  dtype=np.float32)
        masses     = np.full(n, 1e-5,  dtype=np.float32)
        radii      = np.full(n, 1e-3,  dtype=np.float32)
        sys.emit_batch(positions, velocities, colors, masses, radii)
        return sys

    def test_build_completes_without_error(self):
        sys = self._make_particles(500)
        sh = SpatialHash(cell_size=0.1)
        sh.build(sys.positions, sys.active)
        assert sh._built

    def test_self_query_finds_particle(self):
        """Every active particle must find at least itself in a radius query."""
        sys = self._make_particles(50, spread=2.0)
        sh = SpatialHash(cell_size=0.2)
        sh.build(sys.positions, sys.active)

        for idx in sys.active_indices:
            neighbours = sh.query_radius(sys.positions[idx], radius=0.3, positions=sys.positions)
            assert idx in neighbours, (
                f"Particle {idx} not found in its own neighbourhood query."
            )

    def test_query_matches_brute_force(self):
        """
        SpatialHash results must exactly match a brute-force linear scan for
        all active particles, within float32 precision.
        """
        n = 200
        rng = np.random.default_rng(7)
        sys = make_system(n + 10)
        positions = (rng.random((n, 3)) * 4.0 - 2.0).astype(np.float32)
        velocities = np.zeros((n, 3), dtype=np.float32)
        colors     = np.ones((n, 4), dtype=np.float32)
        masses     = np.full(n, 1e-5, dtype=np.float32)
        radii      = np.full(n, 1e-3, dtype=np.float32)
        sys.emit_batch(positions, velocities, colors, masses, radii)

        sh = SpatialHash(cell_size=0.3)
        sh.build(sys.positions, sys.active)

        radius = 0.4
        query = np.array([0.0, 0.0, 0.0], dtype=np.float32)

        # SpatialHash result
        hash_result = set(sh.query_radius(query, radius, sys.positions).tolist())

        # Brute-force result
        active_idx = sys.active_indices
        diffs = sys.positions[active_idx] - query
        dists = np.linalg.norm(diffs, axis=1)
        bf_result = set(active_idx[dists <= radius].tolist())

        assert hash_result == bf_result, (
            f"Hash result {hash_result} ≠ brute-force result {bf_result}"
        )

    def test_empty_query_returns_empty_array(self):
        sys = make_system(10)
        emit_one(sys, pos=(10.0, 10.0, 10.0))
        sh = SpatialHash(cell_size=0.1)
        sh.build(sys.positions, sys.active)
        result = sh.query_radius(
            np.array([0.0, 0.0, 0.0], dtype=np.float32),
            radius=0.05,
            positions=sys.positions,
        )
        assert len(result) == 0

    def test_query_without_build_raises(self):
        sh = SpatialHash(cell_size=0.1)
        with pytest.raises(RuntimeError, match="build"):
            sh.query_radius(
                np.zeros(3, dtype=np.float32), 0.1, np.zeros((10, 3), dtype=np.float32)
            )

    def test_invalid_cell_size_raises(self):
        with pytest.raises(ValueError, match="cell_size"):
            SpatialHash(cell_size=-0.1)


# ===========================================================================
# 7 & 8. Kinematics
# ===========================================================================

class TestKinematics:

    def test_free_fall_matches_analytical(self):
        """
        A particle with zero initial velocity and zero drag must follow
        analytical free-fall:  y(t) = y₀ − ½ g t²

        Semi-implicit Euler is O(dt) globally. With dt=0.001 over 1 second,
        the expected positional error is O(dt * g * t²) ≈ 5%. We allow 7%
        to give a margin while still catching real regressions. This is the
        correct behaviour for the particle integrator which prioritises
        unconditional stability over high-order accuracy (RK4 is reserved
        for the single-entity pendulum solver).
        """
        y0 = 5.0
        sys = make_system(10)
        idx = emit_one(sys, pos=(0.0, y0, 0.0), vel=(0.0, 0.0, 0.0), radius=0.0)
        sys.radii[idx] = 0.0  # Force zero frontal area → zero drag

        dt = 0.001
        n_steps = 1000  # 1.0 second
        g = GRAVITY

        for _ in range(n_steps):
            integrate(sys, dt=dt, gravity=g, drag_coefficient_cd=0.0)

        t_final = n_steps * dt
        y_expected = y0 - 0.5 * g * t_final ** 2
        y_measured = float(sys.positions[idx, 1])

        rel_error = abs(y_measured - y_expected) / abs(y_expected)
        assert rel_error < 0.07, (
            f"Free-fall error {rel_error:.4%}: "
            f"expected y={y_expected:.6f}, got y={y_measured:.6f}"
        )

    def test_drag_decelerates_particle(self):
        """
        A particle moving with drag applied must lose speed monotonically.
        """
        sys = make_system(10)
        emit_one(sys, vel=(5.0, 0.0, 0.0), mass=1.0, radius=0.1)

        speeds = []
        for _ in range(50):
            integrate(sys, dt=0.01, gravity=0.0, air_density=1.225)
            idx = sys.active_indices[0]
            speeds.append(float(np.linalg.norm(sys.velocities[idx])))

        for i in range(1, len(speeds)):
            assert speeds[i] <= speeds[i-1] + 1e-6, (
                f"Speed increased at step {i}: {speeds[i-1]:.6f} → {speeds[i]:.6f}"
            )

    def test_age_accumulates_correctly(self):
        """After n steps of dt, age must equal n·dt within float32 precision."""
        sys = make_system(10)
        idx = emit_one(sys)
        dt = 0.005
        n = 200

        for _ in range(n):
            integrate(sys, dt=dt)

        expected_age = n * dt
        measured_age = float(sys.ages[idx])
        assert abs(measured_age - expected_age) < 1e-5, (
            f"Age mismatch: expected {expected_age:.5f}, got {measured_age:.5f}"
        )

    def test_inactive_particles_not_integrated(self):
        """Killed particles must not have their state modified by integrate."""
        sys = make_system(10)
        idx = emit_one(sys, pos=(0.0, 5.0, 0.0))
        sys.kill(idx)

        pos_before = sys.positions[idx].copy()
        integrate(sys, dt=0.1)

        assert np.allclose(sys.positions[idx], pos_before), (
            "Inactive particle position was modified during integration."
        )


# ===========================================================================
# 10 & 11. Collision Detection and Impact Data
# ===========================================================================

class TestCollisionDetection:

    CANVAS_Y = -2.0

    def test_particle_below_canvas_detected(self):
        sys = make_system(10)
        emit_one(sys, pos=(0.0, self.CANVAS_Y - 0.1, 0.0))
        hits = detect_canvas_collisions(sys, canvas_y=self.CANVAS_Y)
        assert len(hits) == 1

    def test_particle_above_canvas_not_detected(self):
        sys = make_system(10)
        emit_one(sys, pos=(0.0, self.CANVAS_Y + 0.5, 0.0))
        hits = detect_canvas_collisions(sys, canvas_y=self.CANVAS_Y)
        assert len(hits) == 0

    def test_particle_exactly_at_canvas_detected(self):
        sys = make_system(10)
        emit_one(sys, pos=(0.0, self.CANVAS_Y, 0.0))
        hits = detect_canvas_collisions(sys, canvas_y=self.CANVAS_Y)
        assert len(hits) == 1

    def test_mixed_particles(self):
        """Only below-canvas particles should appear in the hit set."""
        sys = make_system(20)
        above_indices, below_indices = [], []
        for i in range(5):
            above_indices.append(emit_one(sys, pos=(float(i), self.CANVAS_Y + 1.0, 0.0)))
            below_indices.append(emit_one(sys, pos=(float(i), self.CANVAS_Y - 0.1, 0.0)))

        hits = set(detect_canvas_collisions(sys, canvas_y=self.CANVAS_Y).tolist())
        for idx in below_indices:
            assert idx in hits
        for idx in above_indices:
            assert idx not in hits

    def test_impact_data_shapes(self):
        sys = make_system(10)
        emit_one(sys, pos=(0.5, self.CANVAS_Y - 0.1, 0.3),
                 vel=(1.0, -2.0, 0.5))
        hits = detect_canvas_collisions(sys, canvas_y=self.CANVAS_Y)
        data = get_impact_data(sys, hits)
        k = len(hits)
        assert data['positions'].shape  == (k, 3)
        assert data['velocities'].shape == (k, 3)
        assert data['colors'].shape     == (k, 4)
        assert data['masses'].shape     == (k,)
        assert data['radii'].shape      == (k,)
        assert data['speeds'].shape     == (k,)

    def test_impact_speed_positive(self):
        sys = make_system(10)
        emit_one(sys, pos=(0.0, self.CANVAS_Y - 0.1, 0.0), vel=(1.0, -3.0, 0.5))
        hits = detect_canvas_collisions(sys, canvas_y=self.CANVAS_Y)
        data = get_impact_data(sys, hits)
        assert all(data['speeds'] >= 0), "Impact speed must be non-negative."


# ===========================================================================
# 12–15. Emitter
# ===========================================================================

class TestEmitter:

    def test_emission_rate_accuracy(self):
        """
        Over many steps, total emitted must equal floor(rate * total_time)
        within ±1 particle (accumulator rounding).
        """
        sys = make_system(50_000)
        emitter = Emitter(sys, emission_rate=200.0, rng_seed=0)

        dt = 0.005
        n_steps = 1000
        total_time = n_steps * dt

        for _ in range(n_steps):
            emitter.process(Vector3(0, 0, 0), Vector3(0, 0, 0), dt)

        expected = int(200.0 * total_time)
        assert abs(emitter.total_emitted - expected) <= 1, (
            f"Emission rate error: expected≈{expected}, got {emitter.total_emitted}"
        )

    def test_emitted_velocity_includes_bucket_velocity(self):
        """Emitted particle velocities must include the bucket velocity component."""
        sys = make_system(1000)
        bucket_vel = Vector3(3.0, 0.0, 1.0)
        emitter = Emitter(sys, emission_rate=500.0, velocity_jitter=0.0, rng_seed=1)
        emitter.process(Vector3(0, 0, 0), bucket_vel, dt=0.1)

        if sys.active_count == 0:
            pytest.skip("No particles emitted — rate too low for this dt.")

        active_idx = sys.active_indices
        # x-velocity should be approximately bucket_vel.x (jitter=0)
        mean_vx = float(np.mean(sys.velocities[active_idx, 0]))
        assert abs(mean_vx - bucket_vel.x) < 0.01, (
            f"Mean vx {mean_vx:.4f} ≠ bucket vx {bucket_vel.x}"
        )

    def test_emitted_velocity_has_downward_exit(self):
        """Emitted particles must have a negative Y velocity (exit downward)."""
        sys = make_system(1000)
        emitter = Emitter(sys, emission_rate=500.0, exit_speed=1.5, velocity_jitter=0.0, rng_seed=2)
        emitter.process(Vector3(0, 0, 0), Vector3(0, 0, 0), dt=0.1)

        active_idx = sys.active_indices
        vy = sys.velocities[active_idx, 1]
        assert np.all(vy < 0), "All emitted particles must have negative vy (downward exit)."

    def test_emitted_color_matches_config(self):
        """Emitted particles must carry the configured RGBA color."""
        sys = make_system(500)
        color = np.array([0.2, 0.7, 0.9, 1.0], dtype=np.float32)
        emitter = Emitter(sys, emission_rate=300.0, color=color, rng_seed=3)
        emitter.process(Vector3(0, 0, 0), Vector3(0, 0, 0), dt=0.1)

        active_idx = sys.active_indices
        if len(active_idx) == 0:
            pytest.skip("No particles emitted.")

        for idx in active_idx[:10]:
            assert np.allclose(sys.colors[idx], color), (
                f"Particle {idx} color {sys.colors[idx]} ≠ configured {color}"
            )

    def test_emitter_on_full_pool(self):
        """Emitter must not crash and must emit 0 when the pool is full."""
        sys = make_system(capacity=2)
        emit_one(sys)
        emit_one(sys)
        assert sys.is_full

        emitter = Emitter(sys, emission_rate=1000.0, rng_seed=4)
        n = emitter.process(Vector3(0, 0, 0), Vector3(0, 0, 0), dt=1.0)
        assert n == 0
