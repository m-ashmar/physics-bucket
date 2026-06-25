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






GRAVITY: float = 9.80665           
AIR_DENSITY: float = 1.225         
PAINT_DENSITY: float = 1300.0      






class PendulumConfig:
    """All parameters governing the rope-bucket pendulum system."""


    ROPE_LENGTH: float = 2.0        


    BUCKET_MASS: float = 3.5        
    BUCKET_DRAG_COEFF: float = 1.0  
    BUCKET_FRONTAL_AREA: float = 0.02 


    INITIAL_THETA: float = math.radians(30.0)  
    INITIAL_PHI: float = 0.0                   
    INITIAL_THETA_DOT: float = 0.0             
    INITIAL_PHI_DOT: float = 0.5               


    DAMPING_COEFFICIENT: float = 0.20  






class ParticleConfig:
    """Parameters governing paint droplet emission and kinematics."""

    MAX_PARTICLES: int = 500_000          
    EMISSION_RATE: float = 200.0          
    HOLE_RADIUS: float = 0.010            


    PARTICLE_MASS: float = 2.5e-5         
    PARTICLE_DRAG_COEFF: float = 0.47     
    PARTICLE_RADIUS: float = 0.001        
    PARTICLE_FRONTAL_AREA: float = math.pi * PARTICLE_RADIUS ** 2  






class CanvasConfig:
    """Parameters defining the target surface (the floor/canvas)."""

    WIDTH_PX: int = 2048            
    HEIGHT_PX: int = 2048           
    WORLD_WIDTH: float = 4.0        
    WORLD_HEIGHT: float = 4.0       
    CANVAS_Z: float = -2.0          


    DRYING_RATE: float = 0.001      






class RenderConfig:
    """Window and visual settings."""

    WINDOW_WIDTH: int = 1280
    WINDOW_HEIGHT: int = 720
    TARGET_FPS: int = 60
    SHOW_PENDULUM_WIRE: bool = True
    SHOW_PARTICLE_TRAILS: bool = False
    BACKGROUND_COLOR: tuple = (0.05, 0.05, 0.05, 1.0)  






class SimConfig:
    """Fixed-timestep physics loop parameters."""

    PHYSICS_DT: float = 0.005       
    MAX_STEPS_PER_FRAME: int = 20   
