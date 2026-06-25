"""
simulation/sim_config.py
========================
SimulationConfig — immutable parameter container.

All randomness in the simulation is seeded from config.seed at construction
time, satisfying the determinism contract (roadmap Phase 5, review point #8).

After construction, no attribute may be changed — the dataclass is frozen.
Two SimulationConfig instances with the same fields produce bit-identical
simulation output.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from config import (
    GRAVITY, AIR_DENSITY, PAINT_DENSITY,
    PendulumConfig, ParticleConfig, CanvasConfig, SimConfig,
)
from canvas.canvas import CanvasMaterial
from color.paint_material import PaintMaterial, PigmentLibrary


@dataclass(frozen=True)
class SimulationConfig:
    """
    Immutable configuration for one complete simulation run.

    Fields mirror the config.py classes but are bundled here for
    single-source injection into SimulationContext.

    The `seed` field controls ALL randomness:
      - numpy.random seed (satellite jitter, spawn jitter)
      - NoiseField pre-generation
      - SecondaryDropletEmitter RNG

    Args:
        seed:               Master random seed. Default 42.
        dt:                 Fixed physics timestep (s). Default 0.005.
        max_particles:      SoA pre-allocated buffer size.
        canvas_width_px:    Canvas horizontal resolution.
        canvas_height_px:   Canvas vertical resolution.
        canvas_world_w:     Canvas physical width (m).
        canvas_world_h:     Canvas physical height (m).
        canvas_y:           World Y of canvas plane.
        rope_length:        Pendulum rope length (m).
        bucket_mass:        Pendulum bob mass (kg).
        damping:            Linear damping coefficient (N·m·s/rad).
        initial_theta:      Initial polar angle (rad).
        initial_phi:        Initial azimuthal angle (rad).
        initial_theta_dot:  Initial polar angular velocity (rad/s).
        initial_phi_dot:    Initial azimuthal angular velocity (rad/s).
        paint_volume:       Total paint in bucket at start (m³).
        particle_mass:      Mass per particle (kg).
        particle_radius:    Radius per particle (m).
        hole_radius:        Bucket hole radius (m).
        material_name:      Canvas material ('canvas','metal','fabric','wood').
        pigment_name:       Paint pigment ('white','blue','yellow','black','red').
        noise_amplitude:    Turbulence amplitude (m/s).
        drying_rate:        Wet→dry fraction per second.
        drip_factor:        Drip speed when Wet > holding_capacity.
        run_duration:       Simulation duration for headless tests (s).
        backend:            Engine backend to use ("cpu" or "gpu"). Default "cpu".
                            "cpu" enables Numba JIT. "gpu" enables Taichi.
    """
    backend: str = "cpu"
    seed: int = 42
    dt: float = 0.005
    max_particles: int = ParticleConfig.MAX_PARTICLES
    canvas_width_px: int = CanvasConfig.WIDTH_PX
    canvas_height_px: int = CanvasConfig.HEIGHT_PX
    canvas_world_w: float = CanvasConfig.WORLD_WIDTH
    canvas_world_h: float = CanvasConfig.WORLD_HEIGHT
    canvas_y: float = CanvasConfig.CANVAS_Z
    rope_length: float = PendulumConfig.ROPE_LENGTH
    bucket_mass: float = PendulumConfig.BUCKET_MASS
    damping: float = PendulumConfig.DAMPING_COEFFICIENT
    initial_theta: float = PendulumConfig.INITIAL_THETA
    initial_phi: float = PendulumConfig.INITIAL_PHI
    initial_theta_dot: float = PendulumConfig.INITIAL_THETA_DOT
    initial_phi_dot: float = PendulumConfig.INITIAL_PHI_DOT
    paint_volume: float = 0.010           # 10 litres
    particle_mass: float = ParticleConfig.PARTICLE_MASS
    particle_radius: float = ParticleConfig.PARTICLE_RADIUS
    hole_radius: float = ParticleConfig.HOLE_RADIUS
    material_name: str = "canvas"
    pigment_name: str = "blue"
    noise_amplitude: float = 0.3
    drying_rate: float = CanvasConfig.DRYING_RATE
    drip_factor: float = 0.5
    run_duration: float = 60.0

    def make_material(self) -> CanvasMaterial:
        """Instantiate the canvas material from material_name."""
        lookup = {
            "metal":  CanvasMaterial.metal,
            "fabric": CanvasMaterial.fabric,
            "wood":   CanvasMaterial.wood,
            "canvas": CanvasMaterial.canvas_cloth,
        }
        factory = lookup.get(self.material_name, CanvasMaterial.canvas_cloth)
        return factory()

    def make_pigment(self) -> PaintMaterial:
        """Instantiate the paint pigment from pigment_name."""
        lib = PigmentLibrary()
        all_pigments = lib.all()
        return all_pigments.get(self.pigment_name, lib.titanium_white())
