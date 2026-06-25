"""
config.py
=========
Centralised configuration registry for the Pendulum Paint Bucket Simulation.

All tunable constants, physical parameters, and performance settings are
defined here so that every subsystem reads from a single source of truth.
Do NOT scatter magic numbers inside module implementations.

Sections:
  1. Physical Constants
  2. Pendulum Configuration
  3. Particle System Configuration
  4. Canvas Configuration
  5. Rendering Configuration
  6. Performance Configuration
"""

from __future__ import annotations
import math


# ---------------------------------------------------------------------------
# 1. Physical Constants
# ---------------------------------------------------------------------------

GRAVITY: float = 9.80665           # m/s² — standard gravitational acceleration (NIST)
AIR_DENSITY: float = 1.225         # kg/m³ — air density at sea level, 15 °C
PAINT_DENSITY: float = 1300.0      # kg/m³ — approximate density of latex/acrylic paint


# ---------------------------------------------------------------------------
# 2. Pendulum Configuration
# ---------------------------------------------------------------------------

class PendulumConfig:
    """All parameters governing the rope-bucket pendulum system."""

    # Rope (treated as massless, inextensible constraint)
    ROPE_LENGTH: float = 2.0        # metres — distance from pivot to bucket centre

    # Bucket (the paint container acting as the bob)
    BUCKET_MASS: float = 3.5        # kg — mass of bucket + residual paint
    BUCKET_DRAG_COEFF: float = 1.0  # Cd — drag coefficient (sphere-like ≈ 0.47, box-like ≈ 1.05)
    BUCKET_FRONTAL_AREA: float = 0.02 # m² — projected cross-sectional area facing motion

    # Initial conditions (spherical coordinates)
    INITIAL_THETA: float = math.radians(30.0)  # rad — polar angle from vertical
    INITIAL_PHI: float = 0.0                   # rad — azimuthal angle in horizontal plane
    INITIAL_THETA_DOT: float = 0.0             # rad/s — initial polar angular velocity
    INITIAL_PHI_DOT: float = 0.5               # rad/s — initial azimuthal angular velocity (gives 3D motion)

    # Damping (linear velocity-proportional damping, simulates rope flexibility / pivot friction)
    DAMPING_COEFFICIENT: float = 0.20  # Increased from 0.05 so pendulum settles in ~1 minute


# ---------------------------------------------------------------------------
# 3. Particle System Configuration
# ---------------------------------------------------------------------------

class ParticleConfig:
    """Parameters governing paint droplet emission and kinematics."""

    MAX_PARTICLES: int = 500_000          # Upper bound for the SoA pre-allocated buffers
    EMISSION_RATE: float = 200.0          # particles per second emitted from the bucket hole
    HOLE_RADIUS: float = 0.010            # Increased from 0.005 (10mm) to drain paint 4x faster

    # Kinematic particle properties
    PARTICLE_MASS: float = 2.5e-5         # kg — ~0.025 g per droplet
    PARTICLE_DRAG_COEFF: float = 0.47     # Cd — sphere approximation
    PARTICLE_RADIUS: float = 0.001        # m — ~1 mm radius (used for drag area)
    PARTICLE_FRONTAL_AREA: float = math.pi * PARTICLE_RADIUS ** 2  # m²


# ---------------------------------------------------------------------------
# 4. Canvas Configuration
# ---------------------------------------------------------------------------

class CanvasConfig:
    """Parameters defining the target surface (the floor/canvas)."""

    WIDTH_PX: int = 2048            # pixels — horizontal resolution
    HEIGHT_PX: int = 2048           # pixels — vertical resolution
    WORLD_WIDTH: float = 4.0        # metres — physical width the canvas represents
    WORLD_HEIGHT: float = 4.0       # metres — physical height the canvas represents
    CANVAS_Z: float = -2.0          # metres — Z-plane position of the canvas below the pivot

    # Paint drying simulation
    DRYING_RATE: float = 0.001      # fractional wetness lost per second (1.0 = fully dry)


# ---------------------------------------------------------------------------
# 5. Rendering Configuration
# ---------------------------------------------------------------------------

class RenderConfig:
    """Window and visual settings."""

    WINDOW_WIDTH: int = 1280
    WINDOW_HEIGHT: int = 720
    TARGET_FPS: int = 60
    SHOW_PENDULUM_WIRE: bool = True
    SHOW_PARTICLE_TRAILS: bool = False
    BACKGROUND_COLOR: tuple = (0.05, 0.05, 0.05, 1.0)  # Dark near-black (RGBA float)


# ---------------------------------------------------------------------------
# 6. Physics Loop Configuration
# ---------------------------------------------------------------------------

class SimConfig:
    """Fixed-timestep physics loop parameters."""

    PHYSICS_DT: float = 0.005       # seconds — fixed physics time step (200 Hz)
    MAX_STEPS_PER_FRAME: int = 20   # safety cap to prevent spiral-of-death under load
