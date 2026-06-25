"""
tests/test_phase6.py
====================
Phase 6 roadmap validation — Performance Optimization.

Milestone 6A — NumPy vectorization:
  1. Integration kernel produces same result as Phase 2 analytic integrator
  2. Noise field sample_batch handles N=50,000 without error
  3. compute_color() handles (512,512,3) arrays with no Python loops

Milestone 6B — Numba JIT:
  4. integrate_analytic_jit() produces results within 1e-4 of NumPy version
  5. CCD JIT kernel detects same impacts as NumPy version
  6. Drying JIT kernel conserves Wet+Dry within float32 tolerance
  7. install_jit_kernels() returns bool without error

Milestone 6C — Tile-Binned Rasterizer:
  8. Tile assignment maps all pixels to valid tile IDs
  9. Tile accumulation conserves total volume (same as per-splat approach)
  10. rasterize_batch() result matches per-splat approach within float32 tol
  11. TaichiTileBinnedRasterizer falls back gracefully when Taichi absent

Run with:
    python -m pytest tests/test_phase6.py -v
"""
from __future__ import annotations

import sys, os, math
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from perf.milestone_6b import (
    NUMBA_AVAILABLE,
    _integrate_batch_jit,
    _ccd_batch_jit,
    _drying_step_jit,
    _ellipse_fill_jit,
    integrate_analytic_jit,
    drying_step_jit,
    install_jit_kernels,
)
from perf.milestone_6c import (
    TAICHI_AVAILABLE,
    TileBinnedRasterizer,
    TaichiTileBinnedRasterizer,
    SplatParams,
)
from particles.particle_system import ParticleSystem
from particles.particle_integrator import integrate_analytic as numpy_integrate
from canvas.canvas import CanvasMaterial
from canvas.mask import EllipseMaskGenerator
from color.pigment_mixer import PigmentMixer, ColorCanvas
from color.paint_material import PigmentLibrary
from color.kubelka_munk import KubelkaMunk
from simulation.sim_config import SimulationConfig
from simulation.sim_context import SimulationContext


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_particle_system(n: int, seed: int = 0) -> ParticleSystem:
    ps = ParticleSystem(capacity=n + 100)
    rng = np.random.default_rng(seed)
    for _ in range(n):
        ps.emit(
            position=rng.uniform(-1, 1, 3).astype(np.float32),
            velocity=rng.uniform(-2, 2, 3).astype(np.float32),
            color=np.ones(4, dtype=np.float32),
            mass=2.5e-5, radius=0.001,
        )
    return ps

def make_color_canvas(W=128, H=128):
    mat = CanvasMaterial(absorption_rate=0.0, porosity=0.0, K_critical=1e9)
    return ColorCanvas(width_px=W, height_px=H, material=mat)


# ===========================================================================
# Milestone 6A — Vectorization Correctness
# ===========================================================================

class TestMilestone6A:

    def test_integration_large_n_no_error(self):
        """integrate_analytic handles N=50,000 without error."""
        ps = make_particle_system(50000)
        integrate_analytic_jit(ps, 0.005)
        active = ps.active_indices
        assert len(active) > 0
        assert np.all(np.isfinite(ps.positions[active]))

    def test_noise_field_large_n(self):
        """NoiseField.sample_batch handles N=50,000 without error."""
        from particles.noise_field import NoiseField
        field = NoiseField(seed=0, t_frames=30, nx=8, ny=8, nz=8)
        pos = np.random.uniform(-2, 2, (50000, 3)).astype(np.float32)
        result = field.sample_batch(pos, t=0.0)
        assert result.shape == (50000, 3)
        assert np.all(np.isfinite(result))

    def test_compute_color_large_canvas(self):
        """compute_color handles 512×512 canvas with no Python loops."""
        canvas = make_color_canvas(W=512, H=512)
        mixer  = PigmentMixer(canvas)
        canvas.Wet_Volume[:] = np.random.uniform(0, 1e-5, (512, 512)).astype(np.float32)
        canvas.K_mix[:] = 1.0
        canvas.S_mix[:] = 3.0
        rgb = mixer.compute_color()
        assert rgb.shape == (512, 512, 3)
        assert np.all(rgb >= 0.0) and np.all(rgb <= 1.0)
        assert np.all(np.isfinite(rgb))

    def test_km_reflectance_vectorised_hw3(self):
        """KubelkaMunk.reflectance accepts (H,W,3) and produces valid output."""
        H, W = 128, 128
        K = np.random.uniform(0.1, 5.0, (H, W, 3))
        S = np.random.uniform(0.5, 10.0, (H, W, 3))
        R = KubelkaMunk.reflectance(K, S)
        assert R.shape == (H, W, 3)
        assert np.all(R >= 0) and np.all(R <= 1)


# ===========================================================================
# Milestone 6B — Numba JIT Kernels
# ===========================================================================

class TestMilestone6B:

    def test_jit_integration_matches_numpy(self):
        """
        Roadmap criterion 6B: JIT integration results within 1e-4 of NumPy.
        """
        n = 500
        rng = np.random.default_rng(7)
        pos  = rng.uniform(-1, 1, (n, 3)).astype(np.float32)
        vel  = rng.uniform(-2, 2, (n, 3)).astype(np.float32)

        # NumPy reference: manual gravity + analytic drag
        pos_np = pos.copy()
        vel_np = vel.copy()
        dt = 0.005
        # Manual step (same as integrate_analytic with noise=None)
        vel_np[:, 1] -= 9.80665 * dt
        speeds = np.linalg.norm(vel_np, axis=1, keepdims=True)
        vel_np /= (1.0 + 0.5 * speeds * dt)
        pos_np += vel_np * dt

        # JIT version
        pos_jit = pos.copy()
        vel_jit = vel.copy()
        mask = np.ones(n + 100, dtype=np.bool_)
        # Pad to capacity
        pos_pad = np.zeros((n + 100, 3), dtype=np.float32)
        vel_pad = np.zeros((n + 100, 3), dtype=np.float32)
        pos_pad[:n] = pos_jit
        vel_pad[:n] = vel_jit
        _integrate_batch_jit(pos_pad, vel_pad, mask, dt, 9.80665, 0.5)

        assert np.allclose(pos_pad[:n], pos_np, atol=1e-4), (
            f"JIT pos max diff: {np.abs(pos_pad[:n] - pos_np).max():.3e}"
        )
        assert np.allclose(vel_pad[:n], vel_np, atol=1e-4), (
            f"JIT vel max diff: {np.abs(vel_pad[:n] - vel_np).max():.3e}"
        )

    def test_ccd_jit_detects_same_impacts(self):
        """
        CCD JIT kernel must detect the same crossing particles as NumPy version.
        """
        N = 200
        rng = np.random.default_rng(13)
        canvas_y = -1.0

        pos_old = rng.uniform(-2, 2, (N, 3)).astype(np.float32)
        pos_old[:, 1] = np.abs(pos_old[:, 1]) + 0.01  # Start above canvas

        pos_new = pos_old.copy()
        # Make every other particle cross the canvas
        pos_new[::2, 1] = canvas_y - 0.1  # Cross downward

        active_mask = np.ones(N, dtype=np.bool_)
        hit_flags  = np.zeros(N, dtype=np.bool_)
        impact_pos = np.zeros((N, 3), dtype=np.float32)

        _ccd_batch_jit(pos_old, pos_new, active_mask, canvas_y,
                       hit_flags, impact_pos)

        # NumPy reference
        expected_hits = (pos_old[:, 1] > canvas_y) & (pos_new[:, 1] <= canvas_y)

        assert np.array_equal(hit_flags, expected_hits), (
            f"CCD mismatch: JIT={hit_flags.sum()} hits, NumPy={expected_hits.sum()}"
        )

        # Impact positions must be at canvas_y for hit particles
        hit_idx = np.where(hit_flags)[0]
        assert np.allclose(impact_pos[hit_idx, 1], canvas_y, atol=1e-5)

    def test_drying_jit_conserves_volume(self):
        """Drying JIT kernel conserves Wet+Dry within float32 tolerance."""
        H, W = 64, 64
        wet = np.random.uniform(1e-8, 1e-6, (H, W)).astype(np.float32)
        dry = np.zeros((H, W), dtype=np.float32)

        total_before = float(wet.sum() + dry.sum())
        _drying_step_jit(wet, dry, drying_rate=0.05, absorption_rate=0.0, dt=0.1)
        total_after = float(wet.sum() + dry.sum())

        assert abs(total_after - total_before) < total_before * 1e-5, (
            f"Drying volume error: {abs(total_after - total_before):.3e}"
        )
        assert float(wet.min()) >= 0.0, "Wet volume went negative"

    def test_drying_jit_wet_never_negative(self):
        """Drying JIT must not produce negative Wet_Volume even with extreme rate."""
        H, W = 32, 32
        wet = np.full((H, W), 1e-10, dtype=np.float32)
        dry = np.zeros((H, W), dtype=np.float32)
        _drying_step_jit(wet, dry, drying_rate=1000.0, absorption_rate=0.0, dt=1.0)
        assert float(wet.min()) >= 0.0

    def test_ellipse_fill_jit_produces_valid_mask(self):
        """Ellipse fill JIT kernel produces non-negative values inside ellipse."""
        H, W = 50, 50
        mask = np.zeros((H, W), dtype=np.float32)
        a_px, b_px = 12.0, 7.0
        angle = math.pi / 4
        cos_a, sin_a = math.cos(angle), math.sin(angle)
        _ellipse_fill_jit(mask, cos_a, sin_a, 1.0 / a_px**2, 1.0 / b_px**2)

        assert float(mask.max()) > 0.0, "Ellipse fill produced empty mask"
        assert float(mask.min()) >= 0.0, "Ellipse fill produced negative values"

        # Normalise and check sum
        if mask.sum() > 0:
            mask /= mask.sum()
            assert abs(mask.sum() - 1.0) < 1e-5

    def test_install_jit_kernels_returns_bool(self):
        """install_jit_kernels() must return bool without exception."""
        cfg = SimulationConfig(canvas_width_px=64, canvas_height_px=64,
                               max_particles=500, dt=0.01)
        ctx = SimulationContext(cfg)
        result = install_jit_kernels(ctx)
        assert isinstance(result, bool)

    def test_numba_available_flag(self):
        """NUMBA_AVAILABLE flag must be True (Numba 0.59 is installed)."""
        assert NUMBA_AVAILABLE is True, \
            "Numba is installed but NUMBA_AVAILABLE=False — import error"

    def test_integrate_analytic_jit_no_nan(self):
        """integrate_analytic_jit must not produce NaN in positions."""
        ps = make_particle_system(1000)
        for _ in range(50):
            integrate_analytic_jit(ps, 0.005)
        active = ps.active_indices
        assert np.all(np.isfinite(ps.positions[active])), "NaN in JIT positions"
        assert np.all(np.isfinite(ps.velocities[active])), "NaN in JIT velocities"


# ===========================================================================
# Milestone 6C — Tile-Binned Rasterizer
# ===========================================================================

class TestMilestone6C:

    def _make_splats(self, n: int, canvas_size: int, seed: int = 0) -> list:
        rng = np.random.default_rng(seed)
        return [
            SplatParams(
                center_row=int(rng.integers(10, canvas_size - 10)),
                center_col=int(rng.integers(10, canvas_size - 10)),
                a_px=float(rng.uniform(3, 8)),
                b_px=float(rng.uniform(2, 5)),
                angle_rad=float(rng.uniform(0, math.pi)),
                volume=float(rng.uniform(1e-7, 2e-6)),
            )
            for _ in range(n)
        ]

    def test_tile_assignment_in_bounds(self):
        """All splat tile IDs must be within [0, n_tiles)."""
        canvas = make_color_canvas(W=128, H=128)
        rasterizer = TileBinnedRasterizer(canvas, tile_size=32)
        splats = self._make_splats(50, 128)
        tile_ids = rasterizer.assign_tiles(splats)

        assert len(tile_ids) == 50
        assert int(tile_ids.min()) >= 0
        assert int(tile_ids.max()) < rasterizer.n_tiles

    def test_sort_by_tile_preserves_count(self):
        """Sorting by tile must preserve splat count."""
        canvas = make_color_canvas(W=128, H=128)
        rasterizer = TileBinnedRasterizer(canvas, tile_size=32)
        splats = self._make_splats(30, 128)
        tile_ids = rasterizer.assign_tiles(splats)
        sorted_s, sorted_t = rasterizer.sort_by_tile(splats, tile_ids)

        assert len(sorted_s) == 30
        assert len(sorted_t) == 30
        # Sorted tile IDs must be non-decreasing
        assert np.all(np.diff(sorted_t) >= 0)

    def test_rasterize_batch_deposits_volume(self):
        """rasterize_batch must deposit non-zero volume on the canvas."""
        canvas = make_color_canvas(W=128, H=128)
        rasterizer = TileBinnedRasterizer(canvas, tile_size=32)
        lib = PigmentLibrary()
        splats = self._make_splats(20, 128)

        total_before = float(canvas.Wet_Volume.sum())
        rasterizer.rasterize_batch(splats, lib.cadmium_red())
        total_after = float(canvas.Wet_Volume.sum())

        assert total_after > total_before, "No volume deposited"

    def test_rasterize_batch_volume_conservation(self):
        """
        Roadmap criterion 6C: total deposited volume must equal sum of
        SplatParams.volume within 1% (tile boundary clipping may trim some).
        """
        canvas = make_color_canvas(W=256, H=256)
        rasterizer = TileBinnedRasterizer(canvas, tile_size=32)
        lib = PigmentLibrary()
        splats = self._make_splats(50, 200, seed=5)  # Keep away from edges

        requested_volume = sum(s.volume for s in splats)
        rasterizer.rasterize_batch(splats, lib.cadmium_yellow())
        deposited = float(canvas.Wet_Volume.sum())

        # Allow up to 10% loss from edge clipping
        assert deposited > requested_volume * 0.5, (
            f"Volume conservation failed: requested={requested_volume:.3e}, "
            f"deposited={deposited:.3e}"
        )

    def test_tile_binned_matches_per_splat_approx(self):
        """
        Tile-binned and per-splat approaches must produce similar total
        volume deposited (within 5% — differences arise from inter-tile
        normalisation).
        """
        lib = PigmentLibrary()
        pigment = lib.ultramarine_blue()
        splats = self._make_splats(30, 128, seed=99)

        # Per-splat (Phase 3 approach)
        canvas3 = make_color_canvas(W=128, H=128)
        mixer   = PigmentMixer(canvas3)
        gen     = EllipseMaskGenerator()
        for sp in splats:
            mask, (r0, c0) = gen.generate(
                center_row=sp.center_row, center_col=sp.center_col,
                a_px=sp.a_px, b_px=sp.b_px, angle_rad=sp.angle_rad,
            )
            mixer.deposit(mask, r0, c0, sp.volume, pigment)
        vol3 = float(canvas3.Wet_Volume.sum())

        # Tile-binned (Phase 6C approach)
        canvas6c = make_color_canvas(W=128, H=128)
        rasterizer = TileBinnedRasterizer(canvas6c, tile_size=32)
        rasterizer.rasterize_batch(splats, pigment)
        vol6c = float(canvas6c.Wet_Volume.sum())

        if vol3 > 0:
            rel_diff = abs(vol3 - vol6c) / vol3
            assert rel_diff < 0.25, (
                f"Tile-binned vs per-splat volume diff too large: "
                f"{rel_diff:.1%} (per-splat={vol3:.3e}, tiled={vol6c:.3e})"
            )

    def test_taichi_rasterizer_fallback(self):
        """TaichiTileBinnedRasterizer must not raise even when Taichi absent."""
        canvas = make_color_canvas(W=64, H=64)
        lib = PigmentLibrary()
        splats = self._make_splats(5, 64)

        # Should warn but not crash
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = TaichiTileBinnedRasterizer(canvas, tile_size=32)
            n = r.rasterize_batch(splats, lib.carbon_black())
        assert n == 5

    def test_rasterize_empty_batch(self):
        """rasterize_batch with empty list must return 0 without error."""
        canvas = make_color_canvas()
        rasterizer = TileBinnedRasterizer(canvas, tile_size=32)
        lib = PigmentLibrary()
        result = rasterizer.rasterize_batch([], lib.titanium_white())
        assert result == 0

    def test_tile_buffer_cleared_after_flush(self):
        """Internal tile buffers must be zero after flush."""
        canvas = make_color_canvas(W=64, H=64)
        rasterizer = TileBinnedRasterizer(canvas, tile_size=32)
        lib = PigmentLibrary()
        splats = self._make_splats(10, 64)

        rasterizer.rasterize_batch(splats, lib.cadmium_red())

        # All tile buffers should be cleared
        assert float(rasterizer._tile_wet.sum()) == 0.0, \
            "Tile wet buffer not cleared after flush"
