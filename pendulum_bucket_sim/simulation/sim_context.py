"""
simulation/sim_context.py
=========================
SimulationContext — facade owning all subsystems.

Wires together (in dependency order):
    1. ParticleSystem         (SoA buffer, Phase 2)
    2. PendulumSolver         (RK4 + Lagrangian EOM, Phase 1)
    3. PaintEmissionSystem    (Torricelli multi-hole, Phase 2)
    4. NoiseField             (deterministic turbulence, Phase 2)
    5. CollisionDetector      (CCD ray-plane, Phase 2)
    6. ColorCanvas            (Wet/Dry/K/S arrays, Phases 3-4)
    7. SplatProcessor         (β_max impact physics, Phase 3)
    8. SecondaryDropletEmitter (corona/cone satellites, Phase 3)
    9. DryingCycle            (wet→dry, Phase 3)
    10. DrippingModel         (gravity drip, Phase 3)
    11. PigmentMixer          (volume-weighted K/S, Phase 4)

Exposes:
    step(dt)          — advance physics by one fixed timestep
    get_render_state()— returns dict of arrays for the renderer
    reset()           — restore initial conditions

Determinism Contract:
    numpy.random.seed(config.seed) is called once in __init__.
    All subsystem RNGs are seeded from config.seed.
    NoiseField pre-generated from config.seed.
    → Two SimulationContext(same_config) instances produce bit-identical
      get_render_state() at every step.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from simulation.sim_config import SimulationConfig
from config import GRAVITY, AIR_DENSITY, PAINT_DENSITY

from particles.particle_system import ParticleSystem
from particles.particle_integrator import integrate_analytic, CollisionDetector, PaintVolume
from particles.noise_field import NoiseField
from particles.paint_emission import (
    CircularHole, BucketGeometry, FluidState, PaintEmissionSystem,
)

from physics.pendulum_solver import PendulumSolver, PendulumState
from physics.pendulum_solver import Rope, Bucket

from canvas.drying import DryingCycle
from canvas.dripping import DrippingModel
from canvas.splat import SplatProcessor
from canvas.satellites import SecondaryDropletEmitter
from canvas.mask import EllipseMaskGenerator

from utils.logger import setup_logger
logger = setup_logger("sim_context")

from color.pigment_mixer import PigmentMixer, ColorCanvas

from utils.math_utils import Vector3


class SimulationContext:
    """
    Top-level simulation facade.

    All subsystems are constructed from a single SimulationConfig.
    The only public mutation methods are step(), reset(), and
    update_damping() / update_material() for live UI control.

    Args:
        config: Immutable simulation parameters + seed.
    """

    def __init__(self, config: Optional[SimulationConfig] = None) -> None:
        self.config = config or SimulationConfig()
        cfg = self.config

        # ── Determinism: lock all randomness to seed ──────────────────
        np.random.seed(cfg.seed)

        # ── Simulation time ───────────────────────────────────────────
        self.t: float = 0.0
        self.frame: int = 0

        # ── 1. Particle system ────────────────────────────────────────
        self.particles = ParticleSystem(capacity=cfg.max_particles)
        logger.debug(f"Allocated ParticleSystem with capacity: {cfg.max_particles}")

        # ── 2. Pendulum ───────────────────────────────────────────────
        rope   = Rope(length=cfg.rope_length, damping=cfg.damping)
        bucket = Bucket(mass=cfg.bucket_mass)
        init_state = PendulumState(
            theta=cfg.initial_theta,
            phi=cfg.initial_phi,
            theta_dot=cfg.initial_theta_dot,
            phi_dot=cfg.initial_phi_dot,
        )
        self.pendulum = PendulumSolver(
            rope=rope,
            bucket=bucket,
            initial_state=init_state,
        )
        self._initial_state = init_state

        # ── 3. Paint emission ─────────────────────────────────────────
        hole = CircularHole(radius=cfg.hole_radius)
        bucket_height = 0.30   # 30 cm bucket
        bucket_geom = BucketGeometry(
            height=bucket_height,
            radius=0.15,
            holes=[hole],
        )
        fluid = FluidState(
            fill_volume=cfg.paint_volume,
            bucket_volume=bucket_geom.inner_volume,
        )
        material = cfg.make_material()
        self.pigment = cfg.make_pigment()
        rgb = self.pigment.opaque_reflectance
        paint_color = np.array([rgb[0], rgb[1], rgb[2], 1.0], dtype=np.float32)

        self.emitter = PaintEmissionSystem(
            self.particles, bucket_geom, fluid,
            particle_mass=cfg.particle_mass,
            rng_seed=cfg.seed,
            paint_color=paint_color,
        )
        self.paint_volume = PaintVolume(
            initial_volume=cfg.paint_volume,
            paint_density=PAINT_DENSITY,
        )

        # ── 4. Noise field ────────────────────────────────────────────
        self.noise_field = NoiseField(
            seed=cfg.seed,
            t_frames=120,
            nx=16, ny=16, nz=16,
            amplitude=cfg.noise_amplitude,
            use_simplex=(cfg.backend != "gpu"),
        )
        logger.info(f"Generated NoiseField (use_simplex={self.noise_field.use_simplex})")

        # ── 5. Collision detector ─────────────────────────────────────
        self.collision_detector = CollisionDetector(canvas_y=cfg.canvas_y)

        # ── 6. Color canvas ───────────────────────────────────────────
        self.canvas = ColorCanvas(
            width_px=cfg.canvas_width_px,
            height_px=cfg.canvas_height_px,
            world_width=cfg.canvas_world_w,
            world_height=cfg.canvas_world_h,
            material=material,
        )
        logger.info(f"Canvas initialized ({cfg.canvas_width_px}x{cfg.canvas_height_px}) with material: {cfg.material_name}")

        # ── 7. Splat processor ────────────────────────────────────────
        self.mask_gen = EllipseMaskGenerator()
        self.splat    = SplatProcessor(self.canvas, self.mask_gen)

        # ── 8. Secondary droplet emitter ──────────────────────────────
        self.sat_emitter = SecondaryDropletEmitter(
            canvas_y=cfg.canvas_y,
            rng_seed=cfg.seed,
        )

        # ── 9. Drying cycle ───────────────────────────────────────────
        self.dryer = DryingCycle(drying_rate=cfg.drying_rate)

        # ── 10. Dripping model ────────────────────────────────────────
        self.dripper = DrippingModel(drip_factor=cfg.drip_factor)

        # ── 11. Pigment mixer ─────────────────────────────────────────
        self.mixer = PigmentMixer(self.canvas)
        self.pigment = cfg.make_pigment()

        # ── Diagnostics ───────────────────────────────────────────────
        self.total_impacts: int = 0
        self.total_satellites: int = 0
        self._nan_detected: bool = False
        self.last_color_t: float = -1.0
        self.color_update_hz: float = 30.0
        self.color_updated: bool = False

        # ── Backend Initialization ─────────────────────────────────────
        if cfg.backend == "cpu":
            try:
                from perf.milestone_6b import install_jit_kernels
                install_jit_kernels(self)
            except ImportError:
                pass
        elif cfg.backend == "gpu":
            # Numba bypassed to avoid LLVM collision. GPU user attaches Taichi rasterizer.
            pass

    # ------------------------------------------------------------------
    # Main step
    # ------------------------------------------------------------------

    def step(self, dt: Optional[float] = None) -> None:
        """
        Advance the simulation by one fixed timestep.

        Order of operations (matches roadmap §Phase 5):
            1. Advance pendulum (RK4)
            2. Emit particles from bucket holes
            3. Save pre-integration positions (for CCD)
            4. Integrate particle kinematics
            5. CCD canvas impact detection
            6. Process impacts → splats → satellites
            7. Drying + dripping
            8. Advance simulation time
        """
        if dt is None:
            dt = self.config.dt

        # ── 1. Pendulum ───────────────────────────────────────────────
        self.pendulum.step(dt)
        state = self.pendulum.state
        bucket_pos = Vector3(
            self.config.rope_length * math.sin(state.theta) * math.cos(state.phi),
            -self.config.rope_length * math.cos(state.theta),
            self.config.rope_length * math.sin(state.theta) * math.sin(state.phi),
        )
        # Bucket velocity (finite difference from pendulum angular velocity)
        omega = Vector3(
            state.theta_dot * math.cos(state.theta) * math.cos(state.phi)
            - state.phi_dot * math.sin(state.theta) * math.sin(state.phi),
            state.theta_dot * math.sin(state.theta),
            state.theta_dot * math.cos(state.theta) * math.sin(state.phi)
            + state.phi_dot * math.sin(state.theta) * math.cos(state.phi),
        ) * self.config.rope_length
        bucket_vel = omega

        # ── 2. Emit particles ─────────────────────────────────────────
        if not self.paint_volume.is_empty:
            n_before = len(self.particles.active_indices)
            self.emitter.process(bucket_pos, bucket_vel, dt)
            n_after = len(self.particles.active_indices)
            n_emitted = n_after - n_before
            if n_emitted > 0:
                mass_emitted = n_emitted * self.config.particle_mass
                self.paint_volume.drain_by_mass(mass_emitted)

        # ── 3. Save pre-integration positions (CCD) ───────────────────
        positions_before = self.particles.positions.copy()

        # ── 4. Integrate kinematics ───────────────────────────────────
        integrate_analytic(
            self.particles, dt,
            noise_field=self.noise_field,
            sim_time=self.t,
        )

        # ── 5. CCD collision detection ────────────────────────────────
        hit_idx, impact_pos = self.collision_detector.detect(
            self.particles, positions_before
        )

        # ── 6. Process impacts ────────────────────────────────────────
        if len(hit_idx) > 0:
            self.total_impacts += len(hit_idx)

            use_rasterizer = hasattr(self, 'rasterizer') and self.rasterizer is not None
            if use_rasterizer:
                from perf.milestone_6c import SplatParams
                batch_splats = []

            for i, pidx in enumerate(hit_idx):
                pos_world = impact_pos[i]          # (3,) world XYZ
                vel       = self.particles.velocities[pidx]
                mass      = float(self.particles.masses[pidx])
                radius    = float(self.particles.radii[pidx])

                # Splat: compute geometry, deposit via PigmentMixer
                splat_result = self.splat.process_impact(
                    pos_world, vel, mass, radius,
                    material=self.canvas.material,
                )

                if use_rasterizer:
                    batch_splats.append(SplatParams(
                        center_row=splat_result.center_row,
                        center_col=splat_result.center_col,
                        a_px=splat_result.a_px,
                        b_px=splat_result.b_px,
                        angle_rad=splat_result.angle_rad,
                        volume=splat_result.volume
                    ))
                else:
                    # Deposit pigment (overrides Canvas.deposit with K/S update)
                    mask, (r0, c0) = self.mask_gen.generate(
                        center_row=splat_result.center_row,
                        center_col=splat_result.center_col,
                        a_px=splat_result.a_px,
                        b_px=splat_result.b_px,
                        angle_rad=splat_result.angle_rad,
                    )
                    self.mixer.deposit(mask, r0, c0, splat_result.volume, self.pigment)

                # Secondary droplets
                if splat_result.splashed:
                    satellites = self.sat_emitter.generate(
                        pos_world, vel, mass, radius,
                        K=splat_result.K,
                        material=self.canvas.material,
                    )
                    if satellites:
                        self.total_satellites += len(satellites)
                        arrays = self.sat_emitter.to_emit_batch_arrays(satellites)
                        for j in range(len(satellites)):
                            if len(self.particles.active_indices) < self.config.max_particles:
                                self.particles.emit(
                                    position=arrays['positions'][j],
                                    velocity=arrays['velocities'][j],
                                    color=self.particles.colors[pidx],
                                    mass=float(arrays['masses'][j]),
                                    radius=float(arrays['radii'][j])
                                )

            if use_rasterizer and len(batch_splats) > 0:
                self.rasterizer.rasterize_batch(batch_splats, self.pigment)

            # Kill impacted particles
            self.particles.positions[hit_idx] = impact_pos
            self.particles.kill_batch(hit_idx)

        # ── 7. Drying + dripping ──────────────────────────────────────
        self.dryer.step(self.canvas, dt)
        self.dripper.step(self.canvas, dt)

        # ── 8. Advance time ───────────────────────────────────────────
        self.t += dt
        self.frame += 1
        
        # Periodically shrink the ROI to stay tight as paint dries
        if self.frame % 60 == 0:
            self.canvas.shrink_roi()

        # ── NaN guard ─────────────────────────────────────────────────
        if not self._nan_detected:
            active = self.particles.active_indices
            if len(active) > 0:
                if np.any(~np.isfinite(self.particles.positions[active])):
                    self._nan_detected = True

    # ------------------------------------------------------------------
    # Render state
    # ------------------------------------------------------------------

    def get_render_state(self) -> dict:
        """
        Return the current state for the renderer.

        Returns a dict with:
            'canvas_rgb':       (H, W, 3) float32
            'canvas_wet':       (H, W) float32
            'particle_pos':     (N, 3) float32 — active particle world positions
            'particle_color':   (N, 4) float32 — RGBA
            'pendulum_pos':     (3,) float32 — bucket world position
            'pendulum_theta':   float
            'pendulum_phi':     float
            't':                float — simulation time
            'frame':            int
            'n_active':         int — active particle count
            'paint_remaining':  float — fraction 0-1
            'nan_detected':     bool
            'color_updated':    bool
        """
        state = self.pendulum.state
        bucket_world = np.array([
            self.config.rope_length * math.sin(state.theta) * math.cos(state.phi),
            -self.config.rope_length * math.cos(state.theta),
            self.config.rope_length * math.sin(state.theta) * math.sin(state.phi),
        ], dtype=np.float32)

        # Compute display colour (throttled for performance)
        if self.t - self.last_color_t >= 1.0 / self.color_update_hz:
            self.mixer.compute_color()
            self.last_color_t = self.t
            self.color_updated = True
        else:
            self.color_updated = False

        active_idx = self.particles.active_indices
        return {
            'canvas_rgb':      self.canvas.Color_RGB,
            'canvas_wet':      self.canvas.Wet_Volume,
            'particle_pos':    self.particles.positions[active_idx],
            'particle_color':  self.particles.colors[active_idx],
            'pendulum_pos':    bucket_world,
            'pendulum_theta':  float(state.theta),
            'pendulum_phi':    float(state.phi),
            't':               self.t,
            'frame':           self.frame,
            'n_active':        len(active_idx),
            'paint_remaining': self.paint_volume.fill_fraction,
            'nan_detected':    self._nan_detected,
            'color_updated':   self.color_updated,
        }

    # ------------------------------------------------------------------
    # Live parameter updates (for UI sliders)
    # ------------------------------------------------------------------

    def update_damping(self, new_damping: float) -> None:
        """Change pendulum damping coefficient live (via rope.damping)."""
        self.pendulum.rope.damping = new_damping

    def update_pigment(self, pigment_name: str) -> None:
        """Switch paint colour live."""
        lib = PigmentLibrary()
        new_pig = lib.all().get(pigment_name)
        if new_pig:
            self.pigment = new_pig

    # ------------------------------------------------------------------
    # Reset
    # ------------------------------------------------------------------

    def reset(self) -> None:
        """Restore initial conditions."""
        np.random.seed(self.config.seed)
        self.t = 0.0
        self.frame = 0
        self._nan_detected = False
        self.total_impacts = 0
        self.total_satellites = 0
        self.particles = ParticleSystem(capacity=self.config.max_particles)
        self.paint_volume.reset()
        self.canvas.reset()
        self.pendulum.reset()
