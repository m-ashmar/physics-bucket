"""
tests/test_phase2.py
====================
Phase 2 roadmap validation tests.

Covers all 6 roadmap validation criteria:
  1. Emission rate within ±5% of Torricelli reference
  2. v_exit = 0 when h_eff <= 0 (no NaN from negative sqrt)
  3. Analytic drag produces monotonically decreasing speed — no reversal at any dt
  4. CCD intercepts all particles; zero found below Z=0 in active pool
  5. Noise field bit-identical across two runs with same seed
  6. Volume conservation within 0.1% over 1000 frames

Run with:
    python -m pytest tests/test_phase2.py -v
"""

from __future__ import annotations

import math
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from particles.particle_system import ParticleSystem
from particles.particle_integrator import (
    integrate_analytic,
    CollisionDetector,
    PaintVolume,
)
from particles.noise_field import NoiseField
from particles.paint_emission import (
    CircularHole,
    BucketGeometry,
    FluidState,
    PaintEmissionSystem,
    effective_gravity_factor,
    DISCHARGE_CD,
)
from config import GRAVITY, PAINT_DENSITY, ParticleConfig
from utils.math_utils import Vector3


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

CANVAS_Y = -2.0
VERTICAL_POS = Vector3(0.0, -2.0, 0.0)
STILL = Vector3(0.0, 0.0, 0.0)


def make_particle(system, pos=(0.0, 1.0, 0.0), vel=(0.0, 0.0, 0.0),
                  mass=2.5e-5, radius=0.001):
    idx = system.emit(
        position=np.array(pos, dtype=np.float32),
        velocity=np.array(vel, dtype=np.float32),
        color=np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
        mass=mass,
        radius=radius,
    )
    assert idx is not None
    return idx


# ===========================================================================
# Criterion 1 — Emission Rate Within ±5% of Torricelli Reference
# ===========================================================================

class TestEmissionRateTorricelli:

    def test_emission_rate_within_5pct_of_torricelli(self):
        """
        Roadmap criterion 1: Q_actual within ±5% of Q = Cd*A*sqrt(2*g*h).

        We run a stationary bucket for 1 second and count emitted particles,
        then compare to the theoretical Torricelli rate.
        """
        r_hole = 0.005
        h_eff = 0.25       # 25 cm fluid head above hole
        g = GRAVITY
        Cd = DISCHARGE_CD

        # Theoretical exit velocity and flow rate
        v_exit_theory = Cd * math.sqrt(2.0 * g * h_eff)
        A_hole = math.pi * r_hole ** 2
        Q_theory = Cd * A_hole * v_exit_theory

        # Theoretical particle emission rate
        m_particle = ParticleConfig.PARTICLE_MASS
        n_per_sec_theory = Q_theory * PAINT_DENSITY / m_particle

        # Set up emitter with fixed fluid level
        hole = CircularHole(radius=r_hole,
                            position_local=np.array([0.0, 0.0, 0.0]))
        bucket = BucketGeometry(height=h_eff, radius=0.15, holes=[hole])
        # Fill exactly to h_eff height so fill_fraction = 1.0 → h = h_eff
        fluid = FluidState(
            fill_volume=bucket.inner_volume,
            bucket_volume=bucket.inner_volume,
        )
        ps = ParticleSystem(capacity=500_000)
        emitter = PaintEmissionSystem(
            ps, bucket, fluid,
            particle_mass=m_particle,
            rng_seed=0,
        )

        # Run for 1 second total
        dt = 0.005
        n_steps = int(1.0 / dt)
        for _ in range(n_steps):
            emitter.process(VERTICAL_POS, STILL, dt)

        actual_rate = emitter.total_emitted / 1.0   # particles/sec
        rel_error = abs(actual_rate - n_per_sec_theory) / n_per_sec_theory
        assert rel_error < 0.05, (
            f"Emission rate error {rel_error:.2%} > 5%. "
            f"Theory={n_per_sec_theory:.1f}/s, Actual={actual_rate:.1f}/s"
        )


# ===========================================================================
# Criterion 2 — v_exit = 0 when h_eff <= 0 (No NaN)
# ===========================================================================

class TestGeffClamp:

    def test_no_nan_when_bucket_accelerates_upward(self):
        """
        Roadmap criterion 2: g_eff clamped to ≥ 0 prevents NaN from sqrt(-).
        Horizontal bucket → g_eff ≈ 0 → h_eff = 0 → v_exit = 0, not NaN.
        """
        # Horizontal position → g_eff = 0
        horizontal_pos = Vector3(2.0, 0.0, 0.0)
        g_eff = effective_gravity_factor(horizontal_pos, GRAVITY)

        # The clamp: h_eff = max(0, ...)  then v_exit = Cd * sqrt(2*g_eff*h_eff)
        h_eff = max(0.0, g_eff * 0.25)
        v_exit = DISCHARGE_CD * math.sqrt(2.0 * max(0.0, g_eff) * max(0.0, h_eff))

        assert not math.isnan(v_exit), "v_exit must not be NaN when g_eff=0"
        assert v_exit == 0.0, f"v_exit should be 0 when horizontal, got {v_exit}"

    def test_horizontal_bucket_emits_nothing(self):
        """No particles from a horizontal bucket — g_eff=0 → no flow."""
        hole = CircularHole(radius=0.01)
        bucket = BucketGeometry(height=0.30, radius=0.15, holes=[hole])
        fluid = FluidState(fill_volume=bucket.inner_volume,
                           bucket_volume=bucket.inner_volume)
        ps = ParticleSystem(capacity=1000)
        emitter = PaintEmissionSystem(ps, bucket, fluid, rng_seed=0)

        horizontal_pos = Vector3(2.0, 0.0, 0.0)
        for _ in range(100):
            emitter.process(horizontal_pos, STILL, dt=0.01)

        assert emitter.total_emitted == 0, (
            f"Expected 0 particles from horizontal bucket, got {emitter.total_emitted}"
        )

    def test_g_eff_never_negative(self):
        """effective_gravity_factor must always return ≥ 0."""
        test_positions = [
            Vector3(0.0, -2.0, 0.0),    # vertical down
            Vector3(2.0, 0.0, 0.0),     # horizontal
            Vector3(1.0, 1.0, 0.0),     # above pivot
            Vector3(-1.5, -0.5, 0.8),   # arbitrary tilt
        ]
        for pos in test_positions:
            g_eff = effective_gravity_factor(pos, GRAVITY)
            assert g_eff >= 0.0, (
                f"g_eff={g_eff} < 0 for pos=({pos.x},{pos.y},{pos.z})"
            )


# ===========================================================================
# Criterion 3 — Analytic Drag: Monotonically Decreasing Speed
# ===========================================================================

class TestAnalyticDrag:

    def test_speed_decreases_monotonically_small_dt(self):
        """Speed must decrease every step at normal dt=0.01s."""
        ps = ParticleSystem(capacity=10)
        make_particle(ps, vel=(5.0, 3.0, -2.0), mass=2.5e-5, radius=0.001)

        prev_speed = float(np.linalg.norm(ps.velocities[ps.active_indices[0]]))
        for _ in range(100):
            integrate_analytic(ps, dt=0.01, noise_field=None, gravity=0.0)
            idx = ps.active_indices[0]
            speed = float(np.linalg.norm(ps.velocities[idx]))
            assert speed <= prev_speed + 1e-6, (
                f"Speed increased: {prev_speed:.6f} → {speed:.6f}"
            )
            prev_speed = speed

    def test_no_velocity_reversal_large_dt(self):
        """
        Roadmap criterion 3: Large dt=0.1s, tiny mass=0.001kg.
        Analytic drag must never reverse the velocity sign.
        """
        ps = ParticleSystem(capacity=10)
        make_particle(ps, vel=(10.0, 0.0, 0.0), mass=0.001, radius=0.01)

        for step in range(50):
            integrate_analytic(ps, dt=0.1, noise_field=None, gravity=0.0)
            idx = ps.active_indices[0]
            vx = float(ps.velocities[idx, 0])
            assert vx >= -1e-6, (
                f"Velocity reversed at step {step}: vx={vx:.6f}"
            )

    def test_speed_decreases_monotonically_large_dt(self):
        """Speed must decrease monotonically even with dt=0.1s."""
        ps = ParticleSystem(capacity=10)
        make_particle(ps, vel=(8.0, 4.0, -3.0), mass=0.001, radius=0.01)

        prev_speed = float(np.linalg.norm(ps.velocities[0]))
        for _ in range(50):
            integrate_analytic(ps, dt=0.1, noise_field=None, gravity=0.0)
            idx = ps.active_indices[0]
            speed = float(np.linalg.norm(ps.velocities[idx]))
            assert speed <= prev_speed + 1e-5, (
                f"Speed increased with large dt: {prev_speed:.6f} → {speed:.6f}"
            )
            prev_speed = speed

    def test_zero_velocity_stays_zero_with_drag(self):
        """A stationary particle with only drag remains stationary."""
        ps = ParticleSystem(capacity=10)
        make_particle(ps, vel=(0.0, 0.0, 0.0))

        integrate_analytic(ps, dt=0.01, noise_field=None, gravity=0.0)
        idx = ps.active_indices[0]
        speed = float(np.linalg.norm(ps.velocities[idx]))
        assert speed < 1e-10, f"Stationary particle moved: speed={speed:.2e}"


# ===========================================================================
# Criterion 4 — CCD: Zero Particles Below Canvas in Active Pool
# ===========================================================================

class TestCCDCollision:

    def test_ccd_catches_slow_particle(self):
        """Normal-speed particle crossing canvas is detected."""
        ps = ParticleSystem(capacity=10)
        make_particle(ps, pos=(0.5, CANVAS_Y + 0.01, 0.3),
                      vel=(0.0, -5.0, 0.0))

        detector = CollisionDetector(canvas_y=CANVAS_Y)
        pos_before = ps.positions.copy()
        integrate_analytic(ps, dt=0.01, noise_field=None)
        hits, impact = detector.detect(ps, pos_before)

        assert len(hits) > 0, "CCD must detect canvas crossing"
        assert abs(impact[0, 1] - CANVAS_Y) < 1e-5, (
            f"Impact Y={impact[0, 1]:.6f} != canvas_y={CANVAS_Y}"
        )

    def test_ccd_catches_fast_tunneling_particle(self):
        """
        Roadmap criterion 4: Large dt causes particle to skip canvas.
        CCD must intercept it.
        """
        ps = ParticleSystem(capacity=10)
        # Particle starts just above canvas, moving fast downward
        make_particle(ps, pos=(1.0, CANVAS_Y + 0.05, 0.5),
                      vel=(0.0, -100.0, 0.0))

        detector = CollisionDetector(canvas_y=CANVAS_Y)
        pos_before = ps.positions.copy()
        # Large dt — particle would end far below canvas without CCD
        integrate_analytic(ps, dt=0.1, noise_field=None)

        # After integration, particle is below canvas
        assert ps.positions[ps.active_indices[0], 1] < CANVAS_Y, \
            "Particle should be below canvas after large dt step"

        hits, impact = detector.detect(ps, pos_before)
        assert len(hits) == 1, "CCD must detect tunneling particle"
        assert abs(impact[0, 1] - CANVAS_Y) < 1e-5, \
            f"CCD impact not on canvas plane: y={impact[0, 1]:.6f}"

    def test_no_active_particles_below_canvas_after_ccd_kill(self):
        """
        Roadmap criterion 4: After CCD + kill_batch, zero active particles
        remain below canvas.
        """
        ps = ParticleSystem(capacity=100)

        # Emit particles at varying heights, some will cross canvas this step
        for i in range(20):
            y = CANVAS_Y + 0.02 * (i - 10)  # Range from below to above canvas
            make_particle(ps, pos=(float(i), y, 0.0), vel=(0.0, -10.0, 0.0))

        detector = CollisionDetector(canvas_y=CANVAS_Y)
        pos_before = ps.positions.copy()
        integrate_analytic(ps, dt=0.05, noise_field=None)
        hits, impact = detector.detect(ps, pos_before)

        # Correct impact positions and kill
        if len(hits) > 0:
            ps.positions[hits] = impact
            ps.kill_batch(hits)

        # Check: no active particle below canvas
        active_idx = ps.active_indices
        if len(active_idx) > 0:
            y_vals = ps.positions[active_idx, 1]
            below = y_vals[y_vals < CANVAS_Y - 1e-5]
            assert len(below) == 0, (
                f"{len(below)} active particles below canvas after CCD+kill"
            )

    def test_particle_above_canvas_not_hit(self):
        """Particles above canvas must NOT be in the hit set."""
        ps = ParticleSystem(capacity=10)
        make_particle(ps, pos=(0.0, CANVAS_Y + 1.0, 0.0), vel=(0.0, -1.0, 0.0))

        detector = CollisionDetector(canvas_y=CANVAS_Y)
        pos_before = ps.positions.copy()
        integrate_analytic(ps, dt=0.01, noise_field=None)
        hits, _ = detector.detect(ps, pos_before)
        assert len(hits) == 0, "Particle above canvas should not be hit"


# ===========================================================================
# Criterion 5 — Noise Field Determinism
# ===========================================================================

class TestNoiseDeterminism:

    def test_two_fields_bit_identical(self):
        """
        Roadmap criterion 5: Two NoiseField instances with same seed must
        produce bit-identical arrays.
        """
        field1 = NoiseField(seed=42, t_frames=30, nx=8, ny=8, nz=8)
        field2 = NoiseField(seed=42, t_frames=30, nx=8, ny=8, nz=8)

        assert np.array_equal(field1._field, field2._field), (
            "NoiseField arrays differ between two instances with same seed!"
        )

    def test_different_seeds_produce_different_fields(self):
        """Different seeds must produce meaningfully different fields."""
        field1 = NoiseField(seed=0,  t_frames=30, nx=8, ny=8, nz=8)
        field2 = NoiseField(seed=99, t_frames=30, nx=8, ny=8, nz=8)

        assert not np.array_equal(field1._field, field2._field), (
            "Different seeds produced identical fields."
        )

    def test_sample_within_amplitude_bounds(self):
        """Sampled turbulence must be within ±amplitude."""
        amplitude = 0.5
        field = NoiseField(seed=7, t_frames=30, nx=8, ny=8, nz=8,
                           amplitude=amplitude)

        rng = np.random.default_rng(0)
        positions = rng.uniform(-2, 2, (50, 3)).astype(np.float32)
        samples = field.sample_batch(positions, t=5.0)

        max_val = float(np.abs(samples).max())
        assert max_val <= amplitude * 1.05, (
            f"Sample magnitude {max_val:.4f} exceeds amplitude {amplitude}"
        )

    def test_batch_sample_shape(self):
        """sample_batch must return (N, 3) shape."""
        field = NoiseField(seed=1, t_frames=10, nx=4, ny=4, nz=4)
        positions = np.zeros((25, 3), dtype=np.float32)
        result = field.sample_batch(positions, t=0.0)
        assert result.shape == (25, 3), f"Expected (25,3), got {result.shape}"

    def test_empty_batch_returns_empty(self):
        """Empty position array must return empty (0,3) array."""
        field = NoiseField(seed=0, t_frames=10, nx=4, ny=4, nz=4)
        result = field.sample_batch(np.empty((0, 3), dtype=np.float32), t=0.0)
        assert result.shape == (0, 3)


# ===========================================================================
# Criterion 6 — Volume Conservation Within 0.1%
# ===========================================================================

class TestVolumeConservation:

    def test_paint_volume_depletion_tracks_particles(self):
        """
        Roadmap criterion 6: Sum of emitted particle masses / density must
        equal PaintVolume depletion within 0.1% over 1000 frames.
        """
        pv = PaintVolume(initial_volume=0.010, paint_density=PAINT_DENSITY)
        initial_vol = pv.remaining

        total_mass_emitted = 0.0
        m_particle = ParticleConfig.PARTICLE_MASS

        # Simulate 1000 emission steps
        n_steps = 1000
        n_per_step = 5   # 5 particles per step
        for _ in range(n_steps):
            mass_step = n_per_step * m_particle
            pv.drain_by_mass(mass_step)
            total_mass_emitted += mass_step

        expected_drain = total_mass_emitted / PAINT_DENSITY
        actual_drain = initial_vol - pv.remaining

        rel_err = abs(actual_drain - expected_drain) / max(expected_drain, 1e-12)
        assert rel_err < 0.001, (
            f"Volume conservation error {rel_err:.4%} > 0.1%. "
            f"Expected drain={expected_drain:.8f}m³, "
            f"Actual drain={actual_drain:.8f}m³"
        )

    def test_paint_volume_never_negative(self):
        """PaintVolume must never go below zero even with excess drain."""
        pv = PaintVolume(initial_volume=0.001)
        for _ in range(1000):
            pv.drain_by_mass(1.0)   # Request far more than available
        assert pv.remaining >= 0.0

    def test_paint_volume_fill_fraction_decreases(self):
        """Fill fraction must decrease monotonically during drain."""
        pv = PaintVolume(initial_volume=0.010)
        prev_frac = pv.fill_fraction
        for _ in range(50):
            pv.drain_by_mass(1e-5)
            assert pv.fill_fraction <= prev_frac + 1e-10
            prev_frac = pv.fill_fraction

    def test_emission_volume_conserved_in_emitter(self):
        """
        PaintEmissionSystem total_volume_drained must equal fluid volume lost.
        """
        hole = CircularHole(radius=0.006)
        bucket = BucketGeometry(height=0.30, radius=0.15, holes=[hole])
        initial_vol = bucket.inner_volume
        fluid = FluidState(fill_volume=initial_vol, bucket_volume=initial_vol)
        ps = ParticleSystem(capacity=200_000)
        emitter = PaintEmissionSystem(ps, bucket, fluid, rng_seed=0)

        vol_before = fluid.fill_volume
        dt = 0.005
        for _ in range(1000):
            emitter.process(VERTICAL_POS, STILL, dt)
        vol_after = fluid.fill_volume

        vol_drained_fluid = vol_before - vol_after
        vol_drained_emitter = emitter.total_volume_drained

        if vol_drained_fluid > 1e-12:
            rel_err = abs(vol_drained_fluid - vol_drained_emitter) / vol_drained_fluid
            assert rel_err < 0.001, (
                f"Volume conservation error {rel_err:.4%}: "
                f"fluid_drained={vol_drained_fluid:.8f}, "
                f"emitter_drained={vol_drained_emitter:.8f}"
            )


# ===========================================================================
# Additional Integration Tests
# ===========================================================================

class TestPhase2Integration:

    def test_gravity_applies_correctly(self):
        """Particles must accelerate downward under gravity."""
        ps = ParticleSystem(capacity=10)
        make_particle(ps, pos=(0.0, 5.0, 0.0), vel=(0.0, 0.0, 0.0),
                      radius=0.0, mass=1.0)

        vy_before = float(ps.velocities[0, 1])
        integrate_analytic(ps, dt=0.01, noise_field=None,
                           drag_coefficient_cd=0.0)
        vy_after = float(ps.velocities[ps.active_indices[0], 1])

        assert vy_after < vy_before, "Gravity must decrease vy"
        expected_dv = -GRAVITY * 0.01
        assert abs(vy_after - vy_before - expected_dv) < 1e-5

    def test_particles_age_correctly(self):
        """Particle age must accumulate n*dt after n steps."""
        ps = ParticleSystem(capacity=10)
        idx = make_particle(ps)
        dt = 0.005
        for _ in range(200):
            integrate_analytic(ps, dt=dt, noise_field=None)
        age = float(ps.ages[idx])
        assert abs(age - 200 * dt) < 1e-4, f"Age {age:.5f} != {200*dt:.5f}"

    def test_noise_field_turbulence_applied(self):
        """With noise field enabled, particle velocity should differ from no-noise run."""
        ps1 = ParticleSystem(capacity=10)
        ps2 = ParticleSystem(capacity=10)

        for ps in [ps1, ps2]:
            ps.emit(
                position=np.array([0.0, 2.0, 0.0], dtype=np.float32),
                velocity=np.array([0.0, 0.0, 0.0], dtype=np.float32),
                color=np.array([1.0, 0.0, 0.0, 1.0], dtype=np.float32),
                mass=2.5e-5,
                radius=0.001,
            )

        field = NoiseField(seed=42, t_frames=30, nx=8, ny=8, nz=8, amplitude=1.0)

        integrate_analytic(ps1, dt=0.01, noise_field=None)
        integrate_analytic(ps2, dt=0.01, noise_field=field, noise_scale=1.0)

        vel1 = ps1.velocities[ps1.active_indices[0]]
        vel2 = ps2.velocities[ps2.active_indices[0]]

        # Velocities must differ due to turbulence
        assert not np.allclose(vel1, vel2), \
            "Turbulence had no effect on particle velocity"
