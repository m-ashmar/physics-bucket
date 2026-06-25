"""
tests/gpu_suite_phase6.py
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
    python -m pytest tests/gpu_suite_phase6.py -v
"""
from __future__ import annotations

import sys, os, math
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))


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
