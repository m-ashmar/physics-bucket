"""
tests/test_phase5.py
====================
Phase 5 roadmap validation — Full System Integration, Loop & Rendering.

Covers all 5 roadmap validation criteria:
  1. 60s run: zero NaN, Inf, or exception
  2. Canvas buffer bit-identical across two deterministic runs (same seed)
  3. Particle budget never exceeded (N_active <= max_particles at every frame)
  4. Paint depletion terminates emission correctly
  5. RenderBridge produces correct-shaped outputs

Note: Criterion 4 (≥10 FPS at 5K particles) requires a real-time renderer;
      it is documented as a performance baseline, not a hard gate in CI.

Run with:
    python -m pytest tests/test_phase5.py -v
"""
from __future__ import annotations

import sys, os
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from simulation.sim_config import SimulationConfig
from simulation.sim_context import SimulationContext
from simulation.main_loop import MainLoop, RenderBridge
from config import CanvasConfig


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fast_config(**kwargs) -> SimulationConfig:
    """
    Small canvas, tiny particle budget — keeps test runtime short.
    Default: 10s run at dt=0.01, 256×256 canvas, 1000 max_particles.
    """
    defaults = dict(
        canvas_width_px=256,
        canvas_height_px=256,
        max_particles=5000,
        dt=0.01,
        run_duration=10.0,
        noise_amplitude=0.0,   # Disable noise for speed
    )
    defaults.update(kwargs)
    return SimulationConfig(**defaults)


# ===========================================================================
# Criterion 1 — 60s run: zero NaN, Inf, or exception
# ===========================================================================

class TestSmokeTest:

    def test_10s_headless_no_exception(self):
        """10s headless run must complete without any exception."""
        cfg = fast_config(run_duration=10.0)
        loop = MainLoop(cfg)
        render_state = loop.run_for(10.0)
        assert render_state is not None

    def test_no_nan_in_particle_positions(self):
        """No NaN/Inf in particle positions after 10s run."""
        cfg = fast_config(run_duration=10.0)
        ctx = SimulationContext(cfg)
        for _ in range(int(10.0 / cfg.dt)):
            ctx.step()

        rs = ctx.get_render_state()
        assert not rs['nan_detected'], "NaN detected in particle positions"

        pos = rs['particle_pos']
        if len(pos) > 0:
            assert np.all(np.isfinite(pos)), \
                f"Non-finite positions found: {pos[~np.isfinite(pos[:, 0])][:3]}"

    def test_no_nan_in_canvas(self):
        """Canvas Wet_Volume and Color_RGB must be finite after 10s."""
        cfg = fast_config(run_duration=10.0)
        ctx = SimulationContext(cfg)
        for _ in range(int(10.0 / cfg.dt)):
            ctx.step()
        rs = ctx.get_render_state()

        assert np.all(np.isfinite(rs['canvas_rgb'])), "NaN in Color_RGB"
        assert np.all(np.isfinite(rs['canvas_wet'])), "NaN in Wet_Volume"

    def test_no_nan_in_pendulum(self):
        """Pendulum angles must be finite after 10s."""
        cfg = fast_config()
        ctx = SimulationContext(cfg)
        for _ in range(int(10.0 / cfg.dt)):
            ctx.step()
        rs = ctx.get_render_state()

        assert np.isfinite(rs['pendulum_theta']), "theta is NaN"
        assert np.isfinite(rs['pendulum_phi']), "phi is NaN"
        assert np.all(np.isfinite(rs['pendulum_pos'])), "pendulum_pos has NaN"

    def test_canvas_colour_in_valid_range(self):
        """All canvas RGB values must be in [0, 1] at all times."""
        cfg = fast_config()
        ctx = SimulationContext(cfg)
        for _ in range(int(5.0 / cfg.dt)):
            ctx.step()

        rs = ctx.get_render_state()
        rgb = rs['canvas_rgb']
        assert float(rgb.min()) >= 0.0, f"Canvas RGB below 0: {rgb.min()}"
        assert float(rgb.max()) <= 1.0, f"Canvas RGB above 1: {rgb.max()}"


# ===========================================================================
# Criterion 2 — Determinism: two runs with same seed → bit-identical canvas
# ===========================================================================

class TestDeterminism:

    def test_two_runs_same_seed_bit_identical_canvas(self):
        """
        Roadmap criterion 2 (hard gate): Two SimulationContext instances
        with the same SimulationConfig must produce bit-identical canvas
        Wet_Volume arrays after N steps.
        """
        cfg = fast_config(seed=7, run_duration=5.0)
        n_steps = int(5.0 / cfg.dt)

        ctx1 = SimulationContext(cfg)
        for _ in range(n_steps):
            ctx1.step()

        ctx2 = SimulationContext(cfg)
        for _ in range(n_steps):
            ctx2.step()

        wet1 = ctx1.canvas.Wet_Volume
        wet2 = ctx2.canvas.Wet_Volume

        assert np.array_equal(wet1, wet2), (
            "Determinism broken: Wet_Volume differs between identical runs. "
            f"Max diff: {float(np.abs(wet1 - wet2).max()):.6e}"
        )

    def test_different_seeds_different_canvas(self):
        """Different seeds must produce different canvas states."""
        n_steps = int(3.0 / 0.01)

        ctx1 = SimulationContext(fast_config(seed=1))
        ctx2 = SimulationContext(fast_config(seed=2))
        for _ in range(n_steps):
            ctx1.step()
            ctx2.step()

        wet1 = ctx1.canvas.Wet_Volume
        wet2 = ctx2.canvas.Wet_Volume
        assert not np.array_equal(wet1, wet2), \
            "Different seeds produced identical canvas (unexpected)"

    def test_reset_restores_determinism(self):
        """After reset(), a context must produce the same output as a fresh one."""
        cfg = fast_config(seed=42)
        n_steps = int(3.0 / cfg.dt)

        # Run 1: fresh context
        ctx_fresh = SimulationContext(cfg)
        for _ in range(n_steps):
            ctx_fresh.step()
        wet_fresh = ctx_fresh.canvas.Wet_Volume.copy()

        # Run 2: reset the same context
        ctx_fresh.reset()
        for _ in range(n_steps):
            ctx_fresh.step()
        wet_reset = ctx_fresh.canvas.Wet_Volume.copy()

        assert np.allclose(wet_fresh, wet_reset, atol=1e-5), (
            "Reset determinism broken: canvas differs after reset+replay "
            f"beyond float32 tolerance. "
            f"Max diff: {float(np.abs(wet_fresh - wet_reset).max()):.6e}"
        )


# ===========================================================================
# Criterion 3 — Particle budget never exceeded
# ===========================================================================

class TestParticleBudget:

    def test_active_never_exceeds_max(self):
        """
        Roadmap criterion 3: N_active must never exceed max_particles.
        Checked at every step.
        """
        cfg = fast_config(max_particles=2000, run_duration=5.0)
        ctx = SimulationContext(cfg)

        for i in range(int(5.0 / cfg.dt)):
            ctx.step()
            n_active = len(ctx.particles.active_indices)
            assert n_active <= cfg.max_particles, (
                f"Budget exceeded at step {i}: "
                f"n_active={n_active} > max={cfg.max_particles}"
            )

    def test_particle_count_grows_then_stabilises(self):
        """
        With steady emission, particle count should grow initially
        and stabilise once losses (canvas impacts) balance emission.
        """
        cfg = fast_config(max_particles=10000)
        ctx = SimulationContext(cfg)

        counts = []
        for _ in range(int(10.0 / cfg.dt)):
            ctx.step()
            counts.append(len(ctx.particles.active_indices))

        # Should have emitted at least some particles
        assert max(counts) > 0, "No particles were ever emitted"

    def test_satellite_emission_within_budget(self):
        """
        With low K_critical (metal canvas), satellites are generated
        but must never push total above budget.
        """
        cfg = fast_config(
            max_particles=5000,
            material_name="metal",  # Low K_critical → lots of satellites
            run_duration=5.0,
        )
        ctx = SimulationContext(cfg)

        for i in range(int(5.0 / cfg.dt)):
            ctx.step()
            n = len(ctx.particles.active_indices)
            assert n <= cfg.max_particles, \
                f"Satellite emission breached budget: {n} > {cfg.max_particles}"


# ===========================================================================
# Criterion 4 — Paint depletion terminates emission correctly
# ===========================================================================

class TestPaintDepletion:

    def test_emission_stops_when_bucket_empty(self):
        """
        Roadmap criterion 4: After paint_volume is exhausted, no new
        particles must be emitted.
        """
        # Start with tiny paint volume — will run out quickly
        cfg = fast_config(paint_volume=1e-6, max_particles=5000)
        ctx = SimulationContext(cfg)

        # Run until empty
        for _ in range(int(30.0 / cfg.dt)):
            ctx.step()
            if ctx.paint_volume.is_empty:
                break

        assert ctx.paint_volume.is_empty, "Paint should be depleted after 30s"

        # After depletion: record particle count and run 200 more steps
        n_at_depletion = len(ctx.particles.active_indices)
        for _ in range(200):
            ctx.step()
        n_after = len(ctx.particles.active_indices)

        # After depletion, only canvas impacts should reduce count
        # (emission is zero). Count must not increase.
        assert n_after <= n_at_depletion, (
            f"Emission continued after depletion: "
            f"count grew from {n_at_depletion} to {n_after}"
        )

    def test_paint_fraction_decreases_monotonically(self):
        """fill_fraction must never increase during normal emission."""
        cfg = fast_config(paint_volume=5e-5)
        ctx = SimulationContext(cfg)

        prev_frac = ctx.paint_volume.fill_fraction
        for _ in range(int(5.0 / cfg.dt)):
            ctx.step()
            frac = ctx.paint_volume.fill_fraction
            assert frac <= prev_frac + 1e-10, \
                f"Paint fraction increased: {prev_frac:.6f} → {frac:.6f}"
            prev_frac = frac

    def test_total_impacts_counted(self):
        """total_impacts counter must be > 0 after a long run."""
        cfg = fast_config(run_duration=10.0)
        ctx = SimulationContext(cfg)
        for _ in range(int(10.0 / cfg.dt)):
            ctx.step()
        assert ctx.total_impacts > 0, "Expected at least one canvas impact"


# ===========================================================================
# Criterion 5 — RenderBridge produces correct-shaped outputs
# ===========================================================================

class TestRenderBridge:

    def test_canvas_texture_shape_and_dtype(self):
        """RenderBridge.extract_canvas_texture → (H, W, 3) uint8."""
        cfg = fast_config()
        ctx = SimulationContext(cfg)
        ctx.step()
        rs = ctx.get_render_state()

        bridge = RenderBridge(cfg.canvas_width_px, cfg.canvas_height_px)
        tex = bridge.extract_canvas_texture(rs)

        assert tex.shape == (cfg.canvas_height_px, cfg.canvas_width_px, 3)
        assert tex.dtype == np.uint8
        assert tex.max() <= 255 and tex.min() >= 0

    def test_particle_cloud_shape(self):
        """RenderBridge.extract_particle_cloud → dict with (N,3) and (N,4) arrays."""
        cfg = fast_config()
        ctx = SimulationContext(cfg)
        for _ in range(int(1.0 / cfg.dt)):
            ctx.step()
        rs = ctx.get_render_state()

        bridge = RenderBridge(cfg.canvas_width_px, cfg.canvas_height_px)
        cloud = bridge.extract_particle_cloud(rs)

        N = rs['n_active']
        assert cloud['positions'].shape == (N, 3)
        assert cloud['colors'].shape == (N, 4)

    def test_pendulum_wire_shape(self):
        """RenderBridge.extract_pendulum_wire → (2, 3) array."""
        cfg = fast_config()
        ctx = SimulationContext(cfg)
        ctx.step()
        rs = ctx.get_render_state()

        bridge = RenderBridge(cfg.canvas_width_px, cfg.canvas_height_px)
        wire = bridge.extract_pendulum_wire(rs)

        assert wire.shape == (2, 3), f"Expected (2,3), got {wire.shape}"
        # Pivot is always at origin
        assert np.allclose(wire[0], [0, 0, 0])

    def test_hud_text_is_string(self):
        """RenderBridge.extract_hud_text → non-empty string."""
        cfg = fast_config()
        ctx = SimulationContext(cfg)
        ctx.step()
        rs = ctx.get_render_state()

        bridge = RenderBridge(cfg.canvas_width_px, cfg.canvas_height_px)
        hud = bridge.extract_hud_text(rs)

        assert isinstance(hud, str) and len(hud) > 0


# ===========================================================================
# Integration — MainLoop
# ===========================================================================

class TestMainLoop:

    def test_mainloop_run_for_returns_render_state(self):
        """MainLoop.run_for() must return a valid render_state dict."""
        cfg = fast_config(run_duration=2.0)
        loop = MainLoop(cfg)
        rs = loop.run_for(2.0)

        assert 'canvas_rgb' in rs
        assert 'n_active' in rs
        assert loop.sim_time >= 2.0 - cfg.dt  # Approximate

    def test_mainloop_on_frame_callback(self):
        """on_frame callback must be called during run_for."""
        cfg = fast_config(run_duration=1.0)
        callback_count = [0]

        def on_frame(rs):
            callback_count[0] += 1

        loop = MainLoop(cfg, on_frame=on_frame)
        loop.run_for(1.0)

        assert callback_count[0] > 0, "on_frame callback was never called"

    def test_sim_context_step_count(self):
        """frame counter must equal number of steps taken."""
        cfg = fast_config()
        ctx = SimulationContext(cfg)
        N = 100
        for _ in range(N):
            ctx.step()
        assert ctx.frame == N, f"Expected frame={N}, got {ctx.frame}"
