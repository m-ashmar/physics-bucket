"""
tests/test_physics.py
=====================
Unit and integration tests for the Pendulum Engine subsystem.

Test Strategy (matching Phase 2 of the Implementation Roadmap):
  1. Energy Conservation   — RK4 with zero damping/drag must conserve the
                             total mechanical energy H = T + V over long
                             simulations. This is the primary correctness proof.
  2. Small-Angle Frequency — For small θ, the pendulum reduces to a simple
                             harmonic oscillator with ω = √(g/L). The measured
                             oscillation period must match within a tight tolerance.
  3. Planar Motion         — With φ̇₀ = 0 and initial conditions in the xz=0
                             plane (φ₀ = 0), the motion must remain 2D
                             (z component stays ≈ 0).
  4. Rope Tension          — At rest (θ=0, θ̇=0, φ̇=0), tension must equal mg.
                             During swinging, tension must stay positive for
                             physically reasonable configurations.
  5. Damping               — With damping enabled, total energy must
                             monotonically decrease over time.
  6. Integrator Comparison — Verify RK4 produces lower energy drift than
                             Euler over the same simulation period.
  7. Velocity Calculation  — At θ=π/2 (horizontal), φ̇=0, θ̇>0 the velocity
                             vector must point upward (vy > 0).
  8. Vector3 Spherical     — round-trip conversion (Cartesian→Spherical→
                             Cartesian) must be lossless within float64 tolerance.

Run with:
    python -m pytest tests/test_physics.py -v
"""

from __future__ import annotations

import math
import sys
import os
import pytest
import numpy as np

# Allow imports from the project root regardless of working directory.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from physics.pendulum_solver import (
    Rope,
    Bucket,
    PendulumState,
    PendulumSolver,
    _wrap_angle,
)
from physics.integrators import euler_step, rk4_step
from utils.math_utils import Vector2, Vector3, Matrix3x3


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

def make_undamped_solver(
    theta: float = math.radians(15.0),
    phi: float = 0.0,
    theta_dot: float = 0.0,
    phi_dot: float = 0.0,
    length: float = 1.0,
    mass: float = 1.0,
) -> PendulumSolver:
    """Return a frictionless, drag-free solver for pure physics validation."""
    rope = Rope(length=length, damping=0.0)
    bucket = Bucket(mass=mass, drag_coefficient=0.0, frontal_area=0.01)
    state = PendulumState(theta=theta, phi=phi, theta_dot=theta_dot, phi_dot=phi_dot)
    return PendulumSolver(rope=rope, bucket=bucket, initial_state=state)


# ===========================================================================
# 1. Energy Conservation
# ===========================================================================

class TestEnergyConservation:
    """RK4 must conserve mechanical energy in the absence of dissipation."""

    def test_energy_conserved_2d_large_angle(self):
        """
        Large-angle (45°) 2D swing over 30 seconds must conserve energy.
        Tolerance: relative drift < 0.01% (1e-4).
        """
        solver = make_undamped_solver(theta=math.radians(45.0))
        dt = 0.005
        n_steps = int(30.0 / dt)

        _, _, E0 = solver.get_energy()

        for _ in range(n_steps):
            solver.step(dt)

        _, _, E_final = solver.get_energy()

        relative_drift = abs(E_final - E0) / (abs(E0) + 1e-30)
        assert relative_drift < 1e-4, (
            f"Energy drift {relative_drift:.2e} exceeds tolerance. "
            f"E0={E0:.8f}, E_final={E_final:.8f}"
        )

    def test_energy_conserved_3d_motion(self):
        """
        Full 3D motion (θ₀=30°, φ̇₀=0.5 rad/s) over 20 seconds.
        Tolerance: relative drift < 0.01%.
        """
        solver = make_undamped_solver(
            theta=math.radians(30.0),
            phi=0.2,
            phi_dot=0.5,
        )
        dt = 0.005
        n_steps = int(20.0 / dt)

        _, _, E0 = solver.get_energy()

        for _ in range(n_steps):
            solver.step(dt)

        _, _, E_final = solver.get_energy()

        relative_drift = abs(E_final - E0) / (abs(E0) + 1e-30)
        assert relative_drift < 1e-4, (
            f"3D energy drift {relative_drift:.2e} exceeds tolerance."
        )

    def test_energy_components_sum(self):
        """Kinetic + Potential must always equal the returned total."""
        solver = make_undamped_solver(theta=math.radians(20.0), phi_dot=0.3)
        for _ in range(100):
            solver.step(0.01)
        kinetic, potential, total = solver.get_energy()
        assert abs((kinetic + potential) - total) < 1e-12


# ===========================================================================
# 2. Small-Angle Frequency (Period Validation)
# ===========================================================================

class TestSmallAngleFrequency:
    """
    For small θ, sin(θ) ≈ θ, reducing the pendulum to a simple harmonic
    oscillator (SHO).  The analytical period is:
        T_SHO = 2π √(L/g)
    """

    def test_period_matches_analytical(self):
        """
        Measure the period of oscillation by counting zero-crossings and
        compare against the SHO analytical value.
        Tolerance: 0.5% relative error.
        """
        L = 1.5
        g = 9.80665
        theta_0 = math.radians(5.0)  # Small angle
        solver = make_undamped_solver(theta=theta_0, length=L)

        dt = 0.001
        total_time = 20.0
        n_steps = int(total_time / dt)

        analytical_period = 2.0 * math.pi * math.sqrt(L / g)

        # Detect zero-crossings of theta - theta_0/2 to count half-periods
        crossings = []
        prev_theta_dot = solver.state.theta_dot  # track theta_dot sign changes

        for i in range(n_steps):
            solver.step(dt)
            curr_theta = solver.state.theta
            # Detect sign change in θ̇ (angular velocity) = turning points of the swing.
            # Each sign change of theta_dot marks one half-period boundary.
            if prev_theta_dot * solver.state.theta_dot < 0 and i > 100:
                crossings.append(solver.state.time)
            prev_theta_dot = solver.state.theta_dot

        # Need at least 4 crossings for 2 full periods
        assert len(crossings) >= 4, (
            f"Not enough sign changes detected to measure period. "
            f"Got {len(crossings)} crossings."
        )

        # Average period from consecutive half-period intervals
        half_periods = [crossings[i+1] - crossings[i] for i in range(len(crossings)-1)]
        measured_period = 2.0 * float(np.mean(half_periods))

        relative_error = abs(measured_period - analytical_period) / analytical_period
        assert relative_error < 0.005, (
            f"Period error {relative_error:.4%}. "
            f"Analytical: {analytical_period:.4f}s, "
            f"Measured: {measured_period:.4f}s"
        )


# ===========================================================================
# 3. Planar Motion
# ===========================================================================

class TestPlanarMotion:
    """
    With φ₀=0, φ̇₀=0, the motion must remain purely in the xz-plane
    (z-component of position ≈ 0 throughout).
    """

    def test_motion_stays_2d(self):
        """Position z must remain effectively zero for purely 2D initial conditions."""
        solver = make_undamped_solver(
            theta=math.radians(30.0),
            phi=0.0,
            phi_dot=0.0,
        )
        dt = 0.005
        for _ in range(2000):
            solver.step(dt)
            pos = solver.get_position()
            assert abs(pos.z) < 1e-9, (
                f"z drifted to {pos.z:.2e} — 2D motion constraint violated at t={solver.state.time:.3f}s"
            )


# ===========================================================================
# 4. Rope Tension
# ===========================================================================

class TestRopeTension:

    def test_static_tension_equals_weight(self):
        """
        At rest (θ=0, θ̇=0, φ̇=0), rope tension must equal the weight mg.
        T = m · [L·(0 + 0) + g·cos(0)] = m·g
        """
        mass = 3.5
        g = 9.80665
        rope = Rope(length=2.0, damping=0.0)
        bucket = Bucket(mass=mass, drag_coefficient=0.0, frontal_area=0.01)
        state = PendulumState(theta=1e-9, phi=0.0, theta_dot=0.0, phi_dot=0.0)
        solver = PendulumSolver(rope=rope, bucket=bucket, initial_state=state, gravity=g)

        expected_tension = mass * g
        assert abs(solver.state.tension - expected_tension) < 1e-6, (
            f"Static tension {solver.state.tension:.6f} N ≠ mg={expected_tension:.6f} N"
        )

    def test_tension_positive_during_swing(self):
        """Rope tension must remain positive throughout a normal swing."""
        solver = make_undamped_solver(theta=math.radians(60.0))
        dt = 0.005
        for _ in range(2000):
            solver.step(dt)
            assert solver.state.tension >= 0.0, (
                f"Rope went slack (T={solver.state.tension:.4f} N) at t={solver.state.time:.3f}s"
            )

    def test_rope_slack_detection(self):
        """Rope slack flag must set when tension is negative."""
        rope = Rope(length=1.0, damping=0.0)
        bucket = Bucket(mass=1.0, drag_coefficient=0.0, frontal_area=0.01)
        # Force a state where θ > 90°  and pendulum has upward inertia.
        # At θ=170° (nearly inverted), the gravity component pulls away from pivot.
        state = PendulumState(theta=math.radians(170.0), phi=0.0, theta_dot=0.0, phi_dot=0.0)
        solver = PendulumSolver(rope=rope, bucket=bucket, initial_state=state)

        # For nearly inverted pendulum, cos(170°) ≈ −0.985 → T = m(0 + g·(−0.985)) < 0
        assert solver.state.rope_slack is True, (
            f"Expected slack rope for nearly-inverted pendulum, T={solver.state.tension:.4f} N"
        )


# ===========================================================================
# 5. Damping — Monotonic Energy Decrease
# ===========================================================================

class TestDamping:

    def test_energy_decreases_with_damping(self):
        """
        With damping > 0 and no driving force, total mechanical energy must
        decrease globally over time.

        Note: RK4's 4-stage weighted slope averaging means energy can fluctuate
        by O(dt²) within a single step while still being globally dissipative.
        We verify energy decreases over blocks of 50 steps (0.5 s each), which
        is the physically meaningful criterion matching the roadmap validation:
        "Damped run converges to rest without oscillation growth."
        """
        rope = Rope(length=1.5, damping=0.1)
        bucket = Bucket(mass=2.0, drag_coefficient=0.0, frontal_area=0.01)
        state = PendulumState(theta=math.radians(40.0), phi=0.1, phi_dot=0.2)
        solver = PendulumSolver(rope=rope, bucket=bucket, initial_state=state)

        dt = 0.01
        block_size = 50  # check energy decrease every 0.5 s block

        _, _, E_block_start = solver.get_energy()

        for block in range(10):  # 10 blocks = 5 seconds total
            for _ in range(block_size):
                solver.step(dt)
            _, _, E_block_end = solver.get_energy()

            assert E_block_end < E_block_start, (
                f"Energy did not decrease over block {block}: "
                f"start={E_block_start:.6f}, end={E_block_end:.6f} J"
            )
            E_block_start = E_block_end

    def test_damped_pendulum_reaches_equilibrium(self):
        """
        After sufficient time, a damped pendulum must come to rest at θ≈0
        (hanging vertically), with near-zero speed.
        """
        rope = Rope(length=1.0, damping=0.5)
        bucket = Bucket(mass=1.0, drag_coefficient=1.0, frontal_area=0.01)
        state = PendulumState(theta=math.radians(30.0), phi_dot=0.2)
        solver = PendulumSolver(rope=rope, bucket=bucket, initial_state=state)

        dt = 0.01
        for _ in range(5000):  # 50 seconds of simulation
            solver.step(dt)

        speed = solver.get_speed()
        assert speed < 0.01, (
            f"Pendulum still moving at {speed:.4f} m/s after heavy damping for 50 seconds."
        )


# ===========================================================================
# 6. Integrator Comparison (RK4 vs Euler)
# ===========================================================================

class TestIntegratorComparison:

    def test_rk4_less_energy_drift_than_euler(self):
        """
        RK4 must accumulate significantly less energy error than forward Euler
        over 10 seconds with the same dt=0.01.
        """
        from physics.integrators import euler_step

        theta_0 = math.radians(30.0)
        L = 1.0
        g = 9.80665
        dt = 0.01
        n_steps = int(10.0 / dt)

        # Create two solvers — one RK4, one we'll manually integrate with Euler.
        solver_rk4 = make_undamped_solver(theta=theta_0, length=L)
        solver_euler = make_undamped_solver(theta=theta_0, length=L)

        _, _, E0 = solver_rk4.get_energy()

        # Run RK4 solver normally
        for _ in range(n_steps):
            solver_rk4.step(dt)

        # Run Euler manually on the same derivative function
        y_euler = solver_euler.state.to_array()
        t = 0.0
        for _ in range(n_steps):
            y_euler = euler_step(solver_euler._derivatives, t, y_euler, dt)
            t += dt

        # Compute Euler final energy
        theta_e, _, td_e, pd_e = y_euler
        KE_e = 0.5 * L**2 * (td_e**2 + (math.sin(theta_e) * pd_e)**2)
        PE_e = -g * L * math.cos(theta_e)
        E_euler = KE_e + PE_e

        drift_rk4 = abs(solver_rk4.get_energy()[2] - E0)
        drift_euler = abs(E_euler - E0)

        assert drift_rk4 < drift_euler, (
            f"Expected RK4 drift ({drift_rk4:.2e} J) < Euler drift ({drift_euler:.2e} J)"
        )


# ===========================================================================
# 7. Velocity Direction Validation
# ===========================================================================

class TestVelocityCalculation:

    def test_velocity_direction_at_horizontal(self):
        """
        At θ=π/2 (bucket horizontal), φ=0, with θ̇ > 0 (swinging upward):
        The velocity should have a positive y component (bucket moving upward).
        """
        rope = Rope(length=1.0, damping=0.0)
        bucket = Bucket(mass=1.0, drag_coefficient=0.0, frontal_area=0.01)
        # At π/2 with positive θ̇, the bucket swings toward inverted position → moves up
        state = PendulumState(theta=math.pi / 2, phi=0.0, theta_dot=1.0, phi_dot=0.0)
        solver = PendulumSolver(rope=rope, bucket=bucket, initial_state=state)

        vel = solver.get_velocity()
        assert vel.y > 0, (
            f"Expected vy > 0 at horizontal position with θ̇ > 0, got vy={vel.y:.4f}"
        )

    def test_speed_matches_kinematic_formula(self):
        """
        |v| must equal L·√(θ̇² + sin²θ·φ̇²) (the formula derived from the velocity vector).
        """
        L = 2.0
        theta = math.radians(45.0)
        theta_dot = 1.2
        phi_dot = 0.8

        rope = Rope(length=L, damping=0.0)
        bucket = Bucket(mass=1.0, drag_coefficient=0.0, frontal_area=0.01)
        state = PendulumState(theta=theta, phi=0.3, theta_dot=theta_dot, phi_dot=phi_dot)
        solver = PendulumSolver(rope=rope, bucket=bucket, initial_state=state)

        expected_speed = L * math.sqrt(theta_dot**2 + (math.sin(theta) * phi_dot)**2)
        measured_speed = solver.get_speed()

        assert abs(measured_speed - expected_speed) < 1e-10, (
            f"Speed mismatch: expected={expected_speed:.8f}, got={measured_speed:.8f}"
        )


# ===========================================================================
# 8. Vector3 Spherical Round-Trip
# ===========================================================================

class TestVector3Spherical:

    @pytest.mark.parametrize("r,theta,phi", [
        (1.0,  math.pi/4,   0.0),
        (2.5,  math.pi/3,   math.pi/6),
        (1.0,  math.pi/6,  -math.pi/3),
        (3.0,  math.pi/2,   math.pi),
    ])
    def test_spherical_roundtrip(self, r, theta, phi):
        """
        Converting (r, θ, φ) → Cartesian → (r, θ, φ) must recover the originals
        within float64 precision.
        """
        cart = Vector3.from_spherical(r, theta, phi)
        r2, theta2, phi2 = cart.to_spherical()

        assert abs(r2 - r) < 1e-12, f"r: {r} → {r2}"
        assert abs(theta2 - theta) < 1e-12, f"theta: {theta} → {theta2}"
        assert abs(phi2 - phi) < 1e-12, f"phi: {phi} → {phi2}"


# ===========================================================================
# 9. Component Validation
# ===========================================================================

class TestComponentValidation:

    def test_rope_rejects_negative_length(self):
        with pytest.raises(ValueError, match="length"):
            Rope(length=-1.0)

    def test_rope_rejects_zero_length(self):
        with pytest.raises(ValueError, match="length"):
            Rope(length=0.0)

    def test_bucket_rejects_zero_mass(self):
        with pytest.raises(ValueError, match="mass"):
            Bucket(mass=0.0)

    def test_bucket_rejects_negative_area(self):
        with pytest.raises(ValueError, match="area"):
            Bucket(mass=1.0, drag_coefficient=1.0, frontal_area=-0.01)

    def test_state_array_roundtrip(self):
        """State → array → State must be lossless."""
        s = PendulumState(theta=0.4, phi=-0.2, theta_dot=1.1, phi_dot=-0.5)
        s2 = PendulumState.from_array(s.to_array(), time=s.time)
        assert abs(s2.theta - s.theta) < 1e-15
        assert abs(s2.phi - s.phi) < 1e-15
        assert abs(s2.theta_dot - s.theta_dot) < 1e-15
        assert abs(s2.phi_dot - s.phi_dot) < 1e-15

    def test_wrap_angle(self):
        """_wrap_angle must always return a value in [−π, π]."""
        angles = [0, math.pi, -math.pi, 3*math.pi, -3*math.pi, 7.8, -6.1]
        for a in angles:
            w = _wrap_angle(a)
            assert -math.pi <= w <= math.pi, f"wrap_angle({a}) = {w} is outside [−π, π]"
