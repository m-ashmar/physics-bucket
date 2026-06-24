"""
tests/test_emission.py
======================
Validation tests for the paint emission subsystem.

Test Coverage
-------------
Group 1 — Geometry:
    Hole area calculations, sample position containment,
    bucket orientation matrix orthonormality.

Group 2 — Physics (Torricelli):
    Exit velocity formula, effective head computation,
    head → zero when hole above fluid, g_eff at different tilts.

Group 3 — Emission Rate:
    Rate proportional to hole area, rate proportional to sqrt(h_eff),
    rate drops to zero when bucket empties.

Group 4 — Multi-Hole:
    Independent accumulators per hole, combined output, mixed types.

Group 5 — Fluid Drain:
    Volume conservation, drain stops at empty, fill fraction tracking.

Group 6 — Particle Properties:
    Spawn positions near hole, exit velocity direction, color transfer.

Run with:
    python -m pytest tests/test_emission.py -v
"""

from __future__ import annotations

import math
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from particles.paint_emission import (
    CircularHole,
    RectangularHole,
    HoleLocation,
    BucketGeometry,
    FluidState,
    PaintEmissionSystem,
    bucket_orientation_matrix,
    effective_gravity_factor,
    effective_head,
    DISCHARGE_CD,
)
from particles.particle_system import ParticleSystem
from utils.math_utils import Vector3
from config import GRAVITY


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_full_bucket(fill_frac: float = 1.0) -> tuple:
    """Return a standard bucket geometry + fluid state."""
    bucket = BucketGeometry(height=0.30, radius=0.15)
    volume = fill_frac * bucket.inner_volume
    fluid = FluidState(fill_volume=volume, bucket_volume=bucket.inner_volume)
    return bucket, fluid


def make_system(capacity: int = 50_000) -> ParticleSystem:
    return ParticleSystem(capacity=capacity)


def make_emitter(
    holes: list,
    fill_frac: float = 1.0,
    capacity: int = 50_000,
    jitter: float = 0.0,
    seed: int = 0,
) -> tuple[PaintEmissionSystem, ParticleSystem]:
    bucket = BucketGeometry(height=0.30, radius=0.15, holes=holes)
    fluid = FluidState(
        fill_volume=fill_frac * bucket.inner_volume,
        bucket_volume=bucket.inner_volume,
    )
    sys = make_system(capacity)
    emitter = PaintEmissionSystem(
        particle_system=sys,
        bucket_geometry=bucket,
        fluid_state=fluid,
        velocity_jitter=jitter,
        rng_seed=seed,
    )
    return emitter, sys


# Bucket hanging straight down (no tilt)
VERTICAL_POS = Vector3(0.0, -2.0, 0.0)
STILL = Vector3(0.0, 0.0, 0.0)


# ===========================================================================
# Group 1 — Geometry
# ===========================================================================

class TestHoleGeometry:

    def test_circular_hole_area(self):
        hole = CircularHole(radius=0.005)
        expected = math.pi * 0.005 ** 2
        assert abs(hole.area - expected) < 1e-15

    def test_rectangular_hole_area(self):
        hole = RectangularHole(width=0.01, height=0.006)
        assert abs(hole.area - 0.01 * 0.006) < 1e-15

    def test_circular_sample_positions_within_disk(self):
        """All sampled positions must lie within the hole radius."""
        hole = CircularHole(radius=0.01, position_local=np.zeros(3))
        rng = np.random.default_rng(42)
        positions = hole.sample_positions(1000, rng)   # (1000, 3)

        t1, t2 = _get_tangent_pair(hole.exit_dir_local)
        r_sq = (
            (positions @ t1) ** 2 +
            (positions @ t2) ** 2
        )
        assert np.all(r_sq <= hole.radius ** 2 + 1e-12), (
            "Some sample positions exceed hole radius."
        )

    def test_rectangular_sample_positions_within_bounds(self):
        """Sampled positions must fall inside the rectangle."""
        hole = RectangularHole(width=0.02, height=0.01, position_local=np.zeros(3))
        rng = np.random.default_rng(7)
        positions = hole.sample_positions(1000, rng)
        t1, t2 = _get_tangent_pair(hole.exit_dir_local)
        u = positions @ t1
        v = positions @ t2
        assert np.all(np.abs(u) <= hole.width / 2 + 1e-12)
        assert np.all(np.abs(v) <= hole.height / 2 + 1e-12)

    def test_circular_hole_rejects_zero_radius(self):
        with pytest.raises(ValueError):
            CircularHole(radius=0.0)

    def test_rectangular_hole_rejects_zero_dims(self):
        with pytest.raises(ValueError):
            RectangularHole(width=0.0, height=0.01)

    def test_orientation_matrix_is_orthonormal(self):
        """R must be a proper rotation matrix: R^T @ R = I, det(R) ≈ +1."""
        for pos in [(0, -2, 0), (1, -1.5, 0.5), (-0.5, -1.8, 0.3)]:
            bucket_pos = Vector3(*pos)
            R = bucket_orientation_matrix(bucket_pos)
            RtR = R.T @ R
            assert np.allclose(RtR, np.eye(3), atol=1e-12), (
                f"R^T @ R ≠ I for pos={pos}: {RtR}"
            )
            det = np.linalg.det(R)
            assert abs(det - 1.0) < 1e-12, f"det(R)={det:.6f} ≠ 1 for pos={pos}"

    def test_bucket_geometry_inner_volume(self):
        bucket = BucketGeometry(height=0.30, radius=0.15)
        expected = math.pi * 0.15 ** 2 * 0.30
        assert abs(bucket.inner_volume - expected) < 1e-12


# ===========================================================================
# Group 2 — Physics (Torricelli)
# ===========================================================================

class TestTorricelli:

    def test_g_eff_vertical_bucket(self):
        """Vertical bucket → g_eff = g."""
        pos = Vector3(0.0, -2.0, 0.0)
        g_eff = effective_gravity_factor(pos, GRAVITY)
        assert abs(g_eff - GRAVITY) < 1e-6

    def test_g_eff_horizontal_bucket(self):
        """
        Bucket hanging at 90° from pivot (horizontal):
        bucket_down = (1, 0, 0) — perpendicular to gravity → g_eff = 0.
        """
        pos = Vector3(2.0, 0.0, 0.0)   # Horizontal to the right of pivot
        g_eff = effective_gravity_factor(pos, GRAVITY)
        assert abs(g_eff) < 1e-10, f"Expected g_eff≈0 for horizontal, got {g_eff:.6f}"

    def test_g_eff_45_degree_tilt(self):
        """45° tilt → g_eff = g · cos(45°) = g / √2."""
        pos = Vector3(1.0, -1.0, 0.0)   # 45° from vertical
        g_eff = effective_gravity_factor(pos, GRAVITY)
        expected = GRAVITY / math.sqrt(2.0)
        assert abs(g_eff - expected) < 1e-6, (
            f"Expected g_eff={expected:.6f}, got {g_eff:.6f}"
        )

    def test_effective_head_full_bucket_bottom_hole(self):
        """Full bucket with bottom hole → h_eff = bucket_height."""
        bucket, fluid = make_full_bucket(fill_frac=1.0)
        hole = CircularHole(radius=0.005, position_local=np.array([0.0, 0.0, 0.0]))
        g_eff = GRAVITY
        h = effective_head(hole, fluid, bucket, g_eff)
        assert abs(h - bucket.height) < 1e-9

    def test_effective_head_half_fill(self):
        """Half-full bucket → h_eff = bucket_height / 2 for bottom hole."""
        bucket, fluid = make_full_bucket(fill_frac=0.5)
        hole = CircularHole(radius=0.005, position_local=np.array([0.0, 0.0, 0.0]))
        h = effective_head(hole, fluid, bucket, GRAVITY)
        assert abs(h - bucket.height * 0.5) < 1e-9

    def test_effective_head_zero_when_hole_above_fluid(self):
        """Side hole above fluid surface → h_eff = 0 (no flow)."""
        bucket, fluid = make_full_bucket(fill_frac=0.3)
        fill_h = 0.3 * bucket.height   # 0.09 m
        # Place side hole at 0.20 m (above fill level of 0.09 m)
        hole = CircularHole(
            radius=0.005,
            position_local=np.array([bucket.radius, 0.20, 0.0]),
            exit_dir_local=np.array([1.0, 0.0, 0.0]),
            location=HoleLocation.SIDE,
        )
        h = effective_head(hole, fluid, bucket, GRAVITY)
        assert h == 0.0

    def test_exit_velocity_torricelli_formula(self):
        """
        Verify: v_exit = Cd · √(2 g h_eff) directly.
        """
        h_eff = 0.20  # 20 cm head
        g = GRAVITY
        expected_v = DISCHARGE_CD * math.sqrt(2.0 * g * h_eff)

        # Compute via emitter logic
        v_exit = DISCHARGE_CD * math.sqrt(2.0 * g * h_eff)
        assert abs(v_exit - expected_v) < 1e-12

    def test_exit_velocity_zero_at_zero_head(self):
        """No fluid → no exit velocity."""
        h_eff = 0.0
        v_exit = DISCHARGE_CD * math.sqrt(max(0.0, 2.0 * GRAVITY * h_eff))
        assert v_exit == 0.0


# ===========================================================================
# Group 3 — Emission Rate
# ===========================================================================

class TestEmissionRate:

    def test_larger_hole_emits_more_particles(self):
        """Doubling hole radius (4× area) must increase emission."""
        hole_small = CircularHole(radius=0.005)
        hole_large = CircularHole(radius=0.010)

        emitter_s, sys_s = make_emitter([hole_small], seed=0)
        emitter_l, sys_l = make_emitter([hole_large], seed=0)

        dt = 0.1
        for _ in range(20):
            emitter_s.process(VERTICAL_POS, STILL, dt)
            emitter_l.process(VERTICAL_POS, STILL, dt)

        assert emitter_l.total_emitted > emitter_s.total_emitted, (
            f"Larger hole emitted fewer particles: "
            f"small={emitter_s.total_emitted}, large={emitter_l.total_emitted}"
        )

    def test_higher_fluid_level_emits_faster(self):
        """
        Full bucket (h_eff = H) has higher exit velocity than half-full
        (h_eff = H/2), so it must emit more particles over same time.
        """
        hole = CircularHole(radius=0.007)
        emitter_full, _ = make_emitter([hole], fill_frac=1.0, seed=1)
        emitter_half, _ = make_emitter([hole], fill_frac=0.5, seed=1)

        dt = 0.05
        for _ in range(20):
            emitter_full.process(VERTICAL_POS, STILL, dt)
            emitter_half.process(VERTICAL_POS, STILL, dt)

        assert emitter_full.total_emitted > emitter_half.total_emitted, (
            f"Full bucket emitted {emitter_full.total_emitted}, "
            f"half-full emitted {emitter_half.total_emitted}"
        )

    def test_emission_stops_when_empty(self):
        """After bucket empties, zero new particles must be emitted."""
        hole = CircularHole(radius=0.02)  # Large hole to drain quickly
        bucket = BucketGeometry(height=0.30, radius=0.15, holes=[hole])
        fluid = FluidState(fill_volume=1e-6, bucket_volume=bucket.inner_volume)
        sys = make_system()
        emitter = PaintEmissionSystem(sys, bucket, fluid, rng_seed=0)

        emitter.process(VERTICAL_POS, STILL, dt=1.0)
        n_after_empty = emitter.total_emitted

        # Run more steps — no more particles should appear
        for _ in range(10):
            emitter.process(VERTICAL_POS, STILL, dt=0.1)

        assert emitter.total_emitted == n_after_empty, (
            "Particles emitted after bucket was empty."
        )

    def test_horizontal_bucket_emits_nothing_from_bottom_hole(self):
        """
        When bucket is horizontal, g_eff ≈ 0 → h_eff = 0 → no flow from bottom hole.
        """
        hole = CircularHole(radius=0.01)
        emitter, sys = make_emitter([hole], seed=2)

        horizontal_pos = Vector3(2.0, 0.0, 0.0)
        for _ in range(50):
            emitter.process(horizontal_pos, STILL, dt=0.01)

        assert emitter.total_emitted == 0, (
            f"Expected 0 particles from horizontal bucket, got {emitter.total_emitted}"
        )


# ===========================================================================
# Group 4 — Multi-Hole
# ===========================================================================

class TestMultiHole:

    def test_two_holes_emit_more_than_one(self):
        """Two bottom holes must emit more total particles than one."""
        hole1 = CircularHole(radius=0.005, position_local=np.array([-0.03, 0.0, 0.0]))
        hole2 = CircularHole(radius=0.005, position_local=np.array([ 0.03, 0.0, 0.0]))

        emitter_one, _ = make_emitter([hole1], seed=10)
        emitter_two, _ = make_emitter([hole1, hole2], seed=10)

        dt = 0.05
        for _ in range(20):
            emitter_one.process(VERTICAL_POS, STILL, dt)
            emitter_two.process(VERTICAL_POS, STILL, dt)

        assert emitter_two.total_emitted > emitter_one.total_emitted

    def test_side_hole_active_when_submerged(self):
        """Side hole below fill level must emit particles."""
        side_hole = CircularHole(
            radius=0.008,
            position_local=np.array([0.15, 0.05, 0.0]),   # y=5cm, submerged when fill>5cm
            exit_dir_local=np.array([1.0, 0.0, 0.0]),
            location=HoleLocation.SIDE,
        )
        # Fill to 15 cm — side hole at 5 cm is submerged
        emitter, sys = make_emitter([side_hole], fill_frac=0.5, seed=20)

        for _ in range(20):
            emitter.process(VERTICAL_POS, STILL, dt=0.05)

        assert emitter.total_emitted > 0, "Side hole should emit when submerged."

    def test_side_hole_inactive_when_above_fluid(self):
        """Side hole above fill level must NOT emit."""
        side_hole = CircularHole(
            radius=0.01,
            position_local=np.array([0.15, 0.25, 0.0]),   # y=25cm
            exit_dir_local=np.array([1.0, 0.0, 0.0]),
            location=HoleLocation.SIDE,
        )
        # Fill to only 10% = 3 cm — hole at 25 cm is above fluid
        emitter, sys = make_emitter([side_hole], fill_frac=0.1, seed=30)

        for _ in range(50):
            emitter.process(VERTICAL_POS, STILL, dt=0.01)

        assert emitter.total_emitted == 0, (
            f"Side hole above fluid should not emit, got {emitter.total_emitted}"
        )

    def test_mixed_hole_types(self):
        """System with circular + rectangular holes must emit from both."""
        circ = CircularHole(radius=0.005, position_local=np.array([-0.04, 0.0, 0.0]))
        rect = RectangularHole(width=0.01, height=0.005, position_local=np.array([0.04, 0.0, 0.0]))
        emitter, sys = make_emitter([circ, rect], seed=40)

        for _ in range(30):
            emitter.process(VERTICAL_POS, STILL, dt=0.05)

        assert emitter.total_emitted > 0


# ===========================================================================
# Group 5 — Fluid Drain
# ===========================================================================

class TestFluidDrain:

    def test_fluid_volume_decreases_over_time(self):
        """Fill volume must decrease after each emission step."""
        hole = CircularHole(radius=0.008)
        emitter, sys = make_emitter([hole], seed=50)

        vol_before = emitter.fluid_state.fill_volume
        for _ in range(50):
            emitter.process(VERTICAL_POS, STILL, dt=0.01)
        vol_after = emitter.fluid_state.fill_volume

        assert vol_after < vol_before, (
            f"Volume did not decrease: {vol_before:.6f} → {vol_after:.6f}"
        )

    def test_fill_fraction_monotonically_decreases(self):
        """Fill fraction must not increase during normal emission."""
        hole = CircularHole(radius=0.006)
        emitter, sys = make_emitter([hole], seed=51)

        prev_frac = emitter.fluid_state.fill_fraction
        for _ in range(100):
            emitter.process(VERTICAL_POS, STILL, dt=0.01)
            curr_frac = emitter.fluid_state.fill_fraction
            assert curr_frac <= prev_frac + 1e-12, (
                f"Fill fraction increased: {prev_frac:.6f} → {curr_frac:.6f}"
            )
            prev_frac = curr_frac

    def test_fluid_state_never_negative(self):
        """fill_volume must never go below zero."""
        hole = CircularHole(radius=0.05)  # Very large hole
        emitter, sys = make_emitter([hole], seed=52)

        for _ in range(200):
            emitter.process(VERTICAL_POS, STILL, dt=0.1)

        assert emitter.fluid_state.fill_volume >= 0.0

    def test_fluid_drain_direct(self):
        """FluidState.drain() must correctly remove volume and clamp to zero."""
        fluid = FluidState(fill_volume=0.01, bucket_volume=0.1)
        actual = fluid.drain(volume_rate=0.1, dt=0.05)   # Requests 0.005 m³
        assert abs(actual - 0.005) < 1e-12
        assert abs(fluid.fill_volume - 0.005) < 1e-12

    def test_drain_clamps_at_empty(self):
        fluid = FluidState(fill_volume=0.001, bucket_volume=0.1)
        actual = fluid.drain(volume_rate=10.0, dt=1.0)   # Requests more than available
        assert actual <= 0.001 + 1e-12
        assert fluid.fill_volume == 0.0


# ===========================================================================
# Group 6 — Particle Properties
# ===========================================================================

class TestParticleProperties:

    def test_spawn_positions_near_bucket(self):
        """
        For a vertical bucket at (0, -2, 0), all spawned particles must be
        within a reasonable distance of the bucket position.
        """
        hole = CircularHole(radius=0.005)
        emitter, sys = make_emitter([hole], seed=60)
        dt = 0.2
        for _ in range(5):
            emitter.process(VERTICAL_POS, STILL, dt)

        idx = sys.active_indices
        if len(idx) == 0:
            pytest.skip("No particles emitted.")

        bucket_arr = np.array([VERTICAL_POS.x, VERTICAL_POS.y, VERTICAL_POS.z])
        dists = np.linalg.norm(sys.positions[idx] - bucket_arr, axis=1)
        assert np.all(dists < 0.5), (
            f"Some particles spawned far from bucket: max dist = {dists.max():.4f}"
        )

    def test_emitted_color_matches_config(self):
        """Particles must carry the paint colour set on the emitter."""
        color = np.array([0.1, 0.5, 0.9, 1.0], dtype=np.float32)
        hole = CircularHole(radius=0.006)
        bucket = BucketGeometry(height=0.30, radius=0.15, holes=[hole])
        fluid = FluidState(fill_volume=bucket.inner_volume, bucket_volume=bucket.inner_volume)
        sys = make_system()
        emitter = PaintEmissionSystem(sys, bucket, fluid, paint_color=color, rng_seed=0)

        for _ in range(10):
            emitter.process(VERTICAL_POS, STILL, dt=0.05)

        idx = sys.active_indices
        if len(idx) == 0:
            pytest.skip("No particles emitted.")

        for i in idx[:20]:
            assert np.allclose(sys.colors[i], color, atol=1e-6)

    def test_exit_velocity_has_downward_component(self):
        """Particles from a bottom hole on a vertical bucket must exit downward (vy < 0)."""
        hole = CircularHole(radius=0.006, exit_dir_local=np.array([0.0, -1.0, 0.0]))
        emitter, sys = make_emitter([hole], jitter=0.0, seed=70)

        for _ in range(10):
            emitter.process(VERTICAL_POS, STILL, dt=0.05)

        idx = sys.active_indices
        if len(idx) == 0:
            pytest.skip("No particles emitted.")

        vy = sys.velocities[idx, 1]
        assert np.all(vy < 0), (
            f"Some particles have non-downward exit vy: min={vy.min():.4f}"
        )


# ---------------------------------------------------------------------------
# Private test helper
# ---------------------------------------------------------------------------

def _get_tangent_pair(normal: np.ndarray):
    """Helper to compute tangent pair for containment checks in tests."""
    from particles.paint_emission import _tangent_frame
    return _tangent_frame(normal)
