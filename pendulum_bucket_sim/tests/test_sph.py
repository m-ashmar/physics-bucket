"""
tests/test_sph.py
=================
Validation tests for the SPH fluid simulation subsystem.

Test Philosophy
---------------
SPH is inherently a statistical/continuum approximation.  Tests must
therefore be formulated as physical property checks on the emergent
behaviour of particle ensembles, not exact numerical equalities.

Validation Hierarchy
--------------------
Level 1 — Mathematical correctness of kernels:
    Normalization, gradient direction, Laplacian sign.

Level 2 — Physical correctness of SPH estimators:
    Density of a regular lattice, pressure at rest density.

Level 3 — Conservation laws:
    Momentum conservation under symmetric pressure forces,
    energy dissipation under viscosity.

Level 4 — Qualitative physics:
    Compression → repulsion, velocity diffusion via viscosity.

Run with:
    python -m pytest tests/test_sph.py -v
"""

from __future__ import annotations

import math
import sys
import os

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from physics.sph_kernels import (
    kernel_coefficients,
    W_poly6,
    W_poly6_vec,
    grad_W_spiky,
    grad_W_spiky_batch,
    lap_W_viscosity,
    lap_W_viscosity_vec,
    integrate_poly6_numerical,
)
from physics.sph_solver import SPHSolver, SPHConfig
from particles.particle_system import ParticleSystem, SpatialHash


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

H = 0.1           # smoothing length used across all tests
RHO0 = 1000.0     # rest density
KS = 300.0        # stiffness
MU = 0.1          # viscosity


def make_solver(
    capacity: int = 500,
    h: float = H,
    rho0: float = RHO0,
    ks: float = KS,
    mu: float = MU,
) -> tuple[SPHSolver, ParticleSystem, SpatialHash]:
    sys = ParticleSystem(capacity=capacity)
    sh  = SpatialHash(cell_size=h)
    cfg = SPHConfig(
        smoothing_length=h,
        rest_density=rho0,
        stiffness=ks,
        viscosity=mu,
        gravity=0.0,       # disable gravity by default for isolation tests
    )
    solver = SPHSolver(sys, sh, cfg)
    return solver, sys, sh


def place_particle(
    system: ParticleSystem,
    pos: tuple,
    vel: tuple = (0.0, 0.0, 0.0),
    mass: float = 0.001,
    radius: float = 0.01,
) -> int:
    idx = system.emit(
        position=np.array(pos,   dtype=np.float32),
        velocity=np.array(vel,   dtype=np.float32),
        color=np.array([1, 0, 0, 1], dtype=np.float32),
        mass=mass,
        radius=radius,
    )
    assert idx is not None
    return idx


# ===========================================================================
# Level 1 — Kernel Mathematics
# ===========================================================================

class TestKernelNormalization:
    """The Poly6 kernel must integrate to 1 over its support sphere."""

    @pytest.mark.parametrize("h", [0.05, 0.1, 0.2])
    def test_poly6_normalization(self, h: float):
        """
        ∫₀ʰ W_poly6(r) · 4πr² dr ≈ 1.0
        Tolerance: 0.1% (numerical integration with 500 shells).
        """
        coeff = kernel_coefficients(h)
        integral = integrate_poly6_numerical(coeff, n_shells=500)
        assert abs(integral - 1.0) < 0.001, (
            f"Poly6 normalization error for h={h}: integral={integral:.6f}"
        )

    def test_poly6_zero_outside_support(self):
        """W_poly6 must be exactly 0 for r > h."""
        coeff = kernel_coefficients(H)
        assert W_poly6((H * 1.001) ** 2, coeff) == 0.0
        assert W_poly6((H * 2.0) ** 2, coeff) == 0.0

    def test_poly6_maximum_at_origin(self):
        """W_poly6 must be maximised at r=0."""
        coeff = kernel_coefficients(H)
        w_origin = W_poly6(0.0, coeff)
        for r in [0.01, 0.03, 0.05, 0.08]:
            w_r = W_poly6(r ** 2, coeff)
            assert w_origin >= w_r, f"W_poly6 not maximal at origin: W(0)={w_origin}, W({r})={w_r}"

    def test_poly6_positive_inside_support(self):
        coeff = kernel_coefficients(H)
        for r in [0.0, 0.02, 0.05, 0.09]:
            assert W_poly6(r ** 2, coeff) >= 0.0

    def test_poly6_vec_matches_scalar(self):
        """Vectorised Poly6 must give identical results to the scalar version."""
        coeff = kernel_coefficients(H)
        r_sq = np.array([0.0, 0.001, 0.005, H**2 * 0.5, H**2, H**2 * 1.1])
        vec_result = W_poly6_vec(r_sq, coeff)
        for i, rs in enumerate(r_sq):
            scalar = W_poly6(float(rs), coeff)
            assert abs(vec_result[i] - scalar) < 1e-15


class TestSpikyGradient:
    """Spiky gradient must point from j→i (repulsion direction) with correct sign."""

    def test_gradient_direction(self):
        """
        For particle i at origin and j at (d, 0, 0), the gradient
        ∇W_spiky(rᵢ − rⱼ) must point in the +x direction (away from j).
        """
        coeff = kernel_coefficients(H)
        d = H * 0.5
        r_vec = np.array([d, 0.0, 0.0])   # rᵢ − rⱼ = (d, 0, 0)
        grad = grad_W_spiky(r_vec, d, coeff)
        # Negative sign in formula: -magnitude * r̂  — but r̂ = +x here,
        # so the gradient points in −x direction (i toward j direction).
        # The FORCE on i is: −mᵢ mⱼ (P term) · ∇W.
        # With P>0 (compressed), F on i is in −(−x) = +x direction (repulsion). ✓
        assert grad[0] < 0.0, f"Expected grad[0] < 0, got {grad[0]}"
        assert abs(grad[1]) < 1e-14
        assert abs(grad[2]) < 1e-14

    def test_gradient_zero_outside_support(self):
        coeff = kernel_coefficients(H)
        r_vec = np.array([H * 1.1, 0.0, 0.0])
        grad = grad_W_spiky(r_vec, H * 1.1, coeff)
        assert np.allclose(grad, 0.0)

    def test_gradient_zero_at_origin(self):
        """At r=0, gradient is undefined → must return zero vector safely."""
        coeff = kernel_coefficients(H)
        grad = grad_W_spiky(np.zeros(3), 0.0, coeff)
        assert np.allclose(grad, 0.0)

    def test_batch_matches_scalar(self):
        """Batch spiky gradient must match individual scalar calls."""
        coeff = kernel_coefficients(H)
        rng = np.random.default_rng(42)
        r_vecs = (rng.random((10, 3)) - 0.5) * H * 1.5
        rs = np.linalg.norm(r_vecs, axis=1)
        batch = grad_W_spiky_batch(r_vecs, rs, coeff)
        for i in range(10):
            scalar = grad_W_spiky(r_vecs[i], rs[i], coeff)
            assert np.allclose(batch[i], scalar, atol=1e-12)


class TestViscosityLaplacian:
    """Viscosity Laplacian must be non-negative inside support (physical damping)."""

    def test_laplacian_positive_inside(self):
        coeff = kernel_coefficients(H)
        for r in [0.0, H * 0.3, H * 0.7, H * 0.99]:
            assert lap_W_viscosity(r, coeff) >= 0.0

    def test_laplacian_zero_outside(self):
        coeff = kernel_coefficients(H)
        assert lap_W_viscosity(H * 1.001, coeff) == 0.0

    def test_laplacian_decreases_with_r(self):
        """Laplacian = coeff·(h−r) is strictly decreasing with r inside support."""
        coeff = kernel_coefficients(H)
        rs = np.linspace(0.0, H * 0.99, 20)
        vals = [lap_W_viscosity(r, coeff) for r in rs]
        for i in range(1, len(vals)):
            assert vals[i] <= vals[i-1] + 1e-12

    def test_vec_matches_scalar(self):
        coeff = kernel_coefficients(H)
        rs = np.array([0.0, 0.03, 0.07, H, H * 1.1])
        vec_result = lap_W_viscosity_vec(rs, coeff)
        for i, r in enumerate(rs):
            assert abs(vec_result[i] - lap_W_viscosity(float(r), coeff)) < 1e-14


# ===========================================================================
# Level 2 — SPH Estimator Correctness
# ===========================================================================

class TestDensityEstimation:

    def test_zero_pressure_at_rest_density(self):
        """
        When ρᵢ = ρ₀, the EOS must give P = 0.
        """
        solver, sys, sh = make_solver(rho0=RHO0, ks=KS)
        idx = place_particle(sys, (0.0, 0.0, 0.0))
        # Force density to exactly ρ₀
        sys.densities[idx] = RHO0
        active = sys.active_indices
        solver._pass_pressure(active)
        assert abs(float(sys.pressures[idx])) < 1e-9, (
            f"Expected P=0 at rest density, got P={sys.pressures[idx]:.2e}"
        )

    def test_positive_pressure_above_rest_density(self):
        """ρ > ρ₀ → P > 0 (compression → repulsion)."""
        solver, sys, sh = make_solver(rho0=RHO0, ks=KS)
        idx = place_particle(sys, (0.0, 0.0, 0.0))
        sys.densities[idx] = RHO0 * 1.1
        solver._pass_pressure(sys.active_indices)
        assert sys.pressures[idx] > 0.0

    def test_negative_pressure_below_rest_density(self):
        """ρ < ρ₀ → P < 0 (tension → attraction)."""
        solver, sys, sh = make_solver(rho0=RHO0, ks=KS)
        idx = place_particle(sys, (0.0, 0.0, 0.0))
        sys.densities[idx] = RHO0 * 0.9
        solver._pass_pressure(sys.active_indices)
        assert sys.pressures[idx] < 0.0

    def test_density_increases_with_particle_count(self):
        """
        Placing more particles near a query point must increase its density.
        """
        solver1, sys1, sh1 = make_solver(capacity=200, h=H)
        solver2, sys2, sh2 = make_solver(capacity=200, h=H)

        # 1 particle at origin
        place_particle(sys1, (0.0, 0.0, 0.0))
        sh1.build(sys1.positions, sys1.active)
        solver1._pass_density(sys1.active_indices)
        rho_single = float(sys1.densities[0])

        # 5 particles clustered at origin
        for _ in range(5):
            dx = (np.random.random() - 0.5) * H * 0.1
            place_particle(sys2, (dx, dx, dx))

        sh2.build(sys2.positions, sys2.active)
        solver2._pass_density(sys2.active_indices)
        rho_cluster = float(np.mean(sys2.densities[sys2.active_indices]))

        assert rho_cluster > rho_single, (
            f"Expected higher density with more particles: "
            f"single={rho_single:.4f}, cluster={rho_cluster:.4f}"
        )


# ===========================================================================
# Level 3 — Conservation Laws
# ===========================================================================

class TestMomentumConservation:
    """
    The symmetric pressure formulation must conserve linear momentum:
        Σᵢ Fᵢ_pressure = 0
    This implies the total momentum change per step should be zero (ignoring gravity).
    """

    def test_pressure_forces_sum_to_zero(self):
        """
        For an isolated group of particles with gravity disabled,
        total momentum must not change over 10 SPH steps.
        """
        solver, sys, sh = make_solver(capacity=100, gravity_off=False, h=H, mu=0.0)
        # Override gravity to zero for pure pressure test
        solver.config.gravity = 0.0

        rng = np.random.default_rng(0)
        for _ in range(20):
            pos = (rng.random(3) * H * 3.0).tolist()
            place_particle(sys, tuple(pos), mass=0.01)

        # Run density + pressure + force + integrate
        p0 = solver.get_total_momentum().copy()
        for _ in range(10):
            solver.step(dt=0.001)
        p1 = solver.get_total_momentum()

        delta_p = np.linalg.norm(p1 - p0)
        assert delta_p < 1e-9, (
            f"|Δp| = {delta_p:.2e} — momentum not conserved under symmetric pressure."
        )

    def test_total_momentum_conserved_two_particles(self):
        """
        Two particles repelling each other must gain equal and opposite momenta.
        Δp₁ = −Δp₂  ⟹  Σ pᵢ = const.
        """
        solver, sys, sh = make_solver(capacity=10, h=H, mu=0.0)
        solver.config.gravity = 0.0

        # Two particles close enough to interact
        i0 = place_particle(sys, (0.0, 0.0, 0.0), mass=0.01)
        i1 = place_particle(sys, (H * 0.3, 0.0, 0.0), mass=0.01)

        p0 = solver.get_total_momentum().copy()
        for _ in range(5):
            solver.step(dt=0.0005)
        p1 = solver.get_total_momentum()

        delta_p = np.linalg.norm(p1 - p0)
        assert delta_p < 1e-10, (
            f"Momentum changed by {delta_p:.2e} for two-particle system."
        )


class TestEnergyDissipation:
    """Viscosity must monotonically reduce kinetic energy."""

    def test_viscosity_dissipates_kinetic_energy(self):
        """
        Two particles with opposite velocities under high viscosity must
        lose kinetic energy over time (velocities equalise).
        """
        solver, sys, sh = make_solver(h=H, mu=5.0)
        solver.config.gravity = 0.0

        i0 = place_particle(sys, (0.0, 0.0, 0.0), vel=(1.0, 0.0, 0.0), mass=0.01)
        i1 = place_particle(sys, (H * 0.2, 0.0, 0.0), vel=(-1.0, 0.0, 0.0), mass=0.01)

        ke0 = solver.get_total_kinetic_energy()
        for _ in range(50):
            solver.step(dt=0.001)
        ke_final = solver.get_total_kinetic_energy()

        assert ke_final < ke0, (
            f"KE did not decrease under viscosity: KE₀={ke0:.6f}, KE_final={ke_final:.6f}"
        )


# ===========================================================================
# Level 4 — Qualitative Physics
# ===========================================================================

class TestQualitativePhysics:

    def test_compression_causes_repulsion(self):
        """
        Two overlapping particles (r < h) with P > 0 must be pushed apart
        — their separation must increase after one SPH step.
        """
        solver, sys, sh = make_solver(h=H, mu=0.0, rho0=0.001, ks=KS)
        solver.config.gravity = 0.0

        separation = H * 0.1
        i0 = place_particle(sys, (0.0, 0.0, 0.0), mass=0.01)
        i1 = place_particle(sys, (separation, 0.0, 0.0), mass=0.01)

        sep_before = float(np.linalg.norm(
            sys.positions[i0].astype(np.float64) - sys.positions[i1].astype(np.float64)
        ))

        for _ in range(10):
            solver.step(dt=0.0001)

        sep_after = float(np.linalg.norm(
            sys.positions[i0].astype(np.float64) - sys.positions[i1].astype(np.float64)
        ))

        assert sep_after > sep_before, (
            f"Compressed particles did not separate: before={sep_before:.6f}, after={sep_after:.6f}"
        )

    def test_viscosity_equalises_velocities(self):
        """
        Two particles with different velocities must converge toward the same
        velocity under pure viscosity (no pressure, no gravity).
        """
        solver, sys, sh = make_solver(h=H, mu=10.0, rho0=0.001, ks=0.0)
        solver.config.gravity = 0.0

        i0 = place_particle(sys, (0.0, 0.0, 0.0), vel=(2.0, 0.0, 0.0), mass=0.01)
        i1 = place_particle(sys, (H * 0.2, 0.0, 0.0), vel=(0.0, 0.0, 0.0), mass=0.01)

        def rel_speed():
            v0 = sys.velocities[i0].astype(np.float64)
            v1 = sys.velocities[i1].astype(np.float64)
            return float(np.linalg.norm(v0 - v1))

        initial_rel = rel_speed()
        for _ in range(50):
            solver.step(dt=0.001)
        final_rel = rel_speed()

        assert final_rel < initial_rel, (
            f"Relative speed increased under viscosity: {initial_rel:.4f} → {final_rel:.4f}"
        )

    def test_gravity_accelerates_particles_downward(self):
        """
        With gravity enabled and no other forces, particles must gain
        downward (−y) velocity over time.
        """
        solver, sys, sh = make_solver(h=H, mu=0.0, rho0=RHO0, ks=0.0)
        solver.config.gravity = 9.80665

        idx = place_particle(sys, (0.0, 5.0, 0.0), vel=(0.0, 0.0, 0.0))

        vy_before = float(sys.velocities[idx, 1])
        for _ in range(20):
            solver.step(dt=0.01)
        vy_after = float(sys.velocities[idx, 1])

        assert vy_after < vy_before, (
            f"Gravity not applied: vy_before={vy_before:.4f}, vy_after={vy_after:.4f}"
        )

    def test_empty_system_step_is_safe(self):
        """Calling step() on an empty system must not raise."""
        solver, sys, sh = make_solver()
        try:
            solver.step(dt=0.01)
        except Exception as e:
            pytest.fail(f"step() on empty system raised: {e}")


# ===========================================================================
# Kernel Coefficient Validation
# ===========================================================================

class TestKernelCoefficients:

    def test_invalid_h_raises(self):
        with pytest.raises(ValueError, match="positive"):
            kernel_coefficients(-0.1)

    def test_zero_h_raises(self):
        with pytest.raises(ValueError, match="positive"):
            kernel_coefficients(0.0)

    def test_coefficients_scale_with_h(self):
        """
        Poly6 coefficient scales as 1/h⁹ — doubling h should reduce
        it by factor 2⁹ = 512.
        """
        c1 = kernel_coefficients(0.1)
        c2 = kernel_coefficients(0.2)
        ratio = c1.poly6 / c2.poly6
        assert abs(ratio - 512.0) < 0.01, f"Expected ratio=512, got {ratio:.4f}"


# ---------------------------------------------------------------------------
# Helper: allow gravity to be configured off via keyword in make_solver
# ---------------------------------------------------------------------------

def make_solver(
    capacity: int = 500,
    h: float = H,
    rho0: float = RHO0,
    ks: float = KS,
    mu: float = MU,
    gravity_off: bool = True,
) -> tuple:
    sys = ParticleSystem(capacity=capacity)
    sh  = SpatialHash(cell_size=h)
    cfg = SPHConfig(
        smoothing_length=h,
        rest_density=rho0,
        stiffness=ks,
        viscosity=mu,
        gravity=0.0 if gravity_off else 9.80665,
    )
    solver = SPHSolver(sys, sh, cfg)
    return solver, sys, sh
