"""
simulation/main_loop.py
=======================
MainLoop — fixed-timestep accumulator decoupling physics from render rate.

The accumulator pattern ensures physics runs at exactly dt=0.005s regardless
of how fast the renderer runs. If the renderer is slow, physics catches up
with multiple steps. If fast, physics waits.

Usage (headless):
    loop = MainLoop(config)
    loop.run_for(60.0)         # runs 60s of simulation without rendering

Usage (with renderer callback):
    def on_frame(render_state):
        ...draw to screen...

    loop = MainLoop(config, on_frame=on_frame)
    loop.run_for(60.0)

RenderBridge:
    Maps render_state dict to renderer-friendly primitives:
    - canvas_rgb → (H,W,3) texture
    - particle_pos → (N,3) point cloud
    - pendulum_pos → wire endpoint
"""
from __future__ import annotations

import time
from typing import Callable, Optional

import numpy as np

from simulation.sim_config import SimulationConfig
from simulation.sim_context import SimulationContext

from utils.logger import setup_logger
logger = setup_logger("main_loop")


# ---------------------------------------------------------------------------
# RenderBridge
# ---------------------------------------------------------------------------

class RenderBridge:
    """
    Lightweight adapter between SimulationContext.get_render_state()
    and a downstream renderer (VisPy, PyGame, or test harness).

    Extracts and optionally transforms arrays for display.
    """

    def __init__(self, canvas_width: int, canvas_height: int) -> None:
        self.canvas_width  = canvas_width
        self.canvas_height = canvas_height

    def extract_canvas_texture(self, render_state: dict) -> np.ndarray:
        """
        Return canvas colour as uint8 RGB for display.

        Converts float32 [0,1] → uint8 [0,255].
        """
        rgb = render_state['canvas_rgb']  # (H, W, 3) float32
        return (np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)

    def extract_particle_cloud(self, render_state: dict) -> dict:
        """
        Return particle point cloud data.

        Returns:
            dict with 'positions' (N,3) float32, 'colors' (N,4) float32.
        """
        return {
            'positions': render_state['particle_pos'],
            'colors':    render_state['particle_color'],
        }

    def extract_pendulum_wire(self, render_state: dict) -> np.ndarray:
        """
        Return (2, 3) float32 array: [pivot_pos, bucket_pos].
        Pivot is always at world origin (0, 0, 0).
        """
        pivot  = np.zeros(3, dtype=np.float32)
        bucket = render_state['pendulum_pos']
        return np.stack([pivot, bucket])

    def extract_hud_text(self, render_state: dict) -> str:
        """Format a HUD status string for overlay display."""
        return (
            f"t={render_state['t']:.1f}s  "
            f"particles={render_state['n_active']:,}  "
            f"paint={render_state['paint_remaining']:.0%}  "
            f"frame={render_state['frame']}"
        )


# ---------------------------------------------------------------------------
# MainLoop
# ---------------------------------------------------------------------------

class MainLoop:
    """
    Fixed-timestep accumulator loop.

    The physics step is always dt (default 0.005s). Accumulator tracks
    how much real time has passed and runs as many physics steps as needed
    to catch up, capped at max_steps_per_frame to prevent spiral-of-death.

    Args:
        config:            SimulationConfig (supplies dt and all params).
        on_frame:          Optional callback called once per render frame
                           with the render_state dict. If None, runs headless.
        max_steps_per_frame: Safety cap on physics steps per frame.
    """

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        on_frame: Optional[Callable[[dict], None]] = None,
        max_steps_per_frame: int = 20,
    ) -> None:
        self.config = config or SimulationConfig()
        self.context = SimulationContext(self.config)
        self.bridge  = RenderBridge(
            self.config.canvas_width_px,
            self.config.canvas_height_px,
        )
        self.on_frame = on_frame
        self.max_steps_per_frame = max_steps_per_frame

        self._accumulator: float = 0.0
        self._last_real_time: float = time.monotonic()
        self.fps_history: list[float] = []

    # ------------------------------------------------------------------
    # Headless run
    # ------------------------------------------------------------------

    def run_for(self, duration_s: float) -> dict:
        """
        Run the simulation for `duration_s` seconds of simulation time.
        Headless — no real-time pacing.

        Args:
            duration_s: Simulation seconds to run.

        Returns:
            Final render_state dict.
        """
        dt = self.config.dt
        n_steps = int(duration_s / dt)
        for _ in range(n_steps):
            self.context.step(dt)
            if self.on_frame is not None and self.context.frame % 6 == 0:
                render_state = self.context.get_render_state()
                self.on_frame(render_state)

        return self.context.get_render_state()

    # ------------------------------------------------------------------
    # Real-time frame tick (called by renderer each frame)
    # ------------------------------------------------------------------

    def tick(self) -> dict:
        """
        Advance physics by the time elapsed since the last tick.
        Called once per render frame.

        Returns:
            Current render_state dict.
        """
        import time
        from utils.logger import setup_logger
        logger = setup_logger("main_loop")

        now = time.monotonic()
        elapsed = now - self._last_real_time
        self._last_real_time = now

        # Track FPS
        if elapsed > 0:
            self.fps_history.append(1.0 / elapsed)
            if len(self.fps_history) > 60:
                self.fps_history.pop(0)

        # Clamp max elapsed time to prevent spiral of death
        elapsed = min(elapsed, 0.1)

        self._accumulator += elapsed
        dt = self.config.dt
        steps = 0

        t0 = time.perf_counter()
        while self._accumulator >= dt and steps < self.max_steps_per_frame:
            self.context.step(dt)
            self._accumulator -= dt
            steps += 1
        t1 = time.perf_counter()

        step_ms = (t1 - t0) * 1000.0
        
        # Log performance
        if steps > 0 and self.context.frame % 60 == 0:
            active_count = len(self.context.particles.active_indices)
            logger.info(f"Frame {self.context.frame} | FPS: {self.fps:.1f} | "
                        f"{steps} physics steps took {step_ms:.1f}ms | Active Particles: {active_count}")

        if step_ms > 20.0:
            logger.debug(f"Slow frame: {steps} physics steps took {step_ms:.1f}ms")

        render_state = self.context.get_render_state()
        if self.on_frame:
            self.on_frame(render_state)
        return render_state

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def fps(self) -> float:
        """Moving-average FPS over last 60 frames."""
        if not self.fps_history:
            return 0.0
        return float(np.mean(self.fps_history[-60:]))

    @property
    def sim_time(self) -> float:
        return self.context.t

    @property
    def n_active_particles(self) -> int:
        return len(self.context.particles.active_indices)
