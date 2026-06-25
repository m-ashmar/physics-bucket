# Pendulum Paint Bucket Simulation: System Overview

## 1. System Architecture (UML)

The following diagram illustrates the core architecture and the high-level relationships between the main components of the simulation:

```mermaid
classDiagram
    class RunApp {
        <<Entry Point>>
        +app.run()
    }
    class MainLoop {
        +tick()
        +run_for(duration)
    }
    class SimulationContext {
        <<Facade>>
        +step(dt)
        +get_render_state()
        +reset()
    }
    
    class PendulumSolver {
        +step(dt)
        +get_position()
        +get_velocity()
    }
    class ParticleSystem {
        +emit()
        +kill_batch()
        +positions: ndarray
        +active: ndarray
    }
    class PaintEmissionSystem {
        +process(bucket_pos, bucket_vel, dt)
    }
    class ParticleIntegrator {
        <<Module>>
        +integrate_analytic()
    }
    class CollisionDetector {
        +detect(particles, old_pos)
    }
    class ColorCanvas {
        +Wet_Volume
        +Dry_Volume
        +Color_RGB
        +deposit()
    }
    class SplatProcessor {
        +process_impact()
    }
    class PigmentMixer {
        +deposit()
        +compute_color()
    }

    RunApp --> MainLoop : Instantiates
    MainLoop --> SimulationContext : Drives physics steps
    
    SimulationContext *-- PendulumSolver : owns
    SimulationContext *-- ParticleSystem : owns
    SimulationContext *-- PaintEmissionSystem : owns
    SimulationContext *-- CollisionDetector : owns
    SimulationContext *-- ColorCanvas : owns
    SimulationContext *-- SplatProcessor : owns
    SimulationContext *-- PigmentMixer : owns
    
    PaintEmissionSystem --> ParticleSystem : Adds new particles
    ParticleIntegrator --> ParticleSystem : Updates kinematics
    CollisionDetector --> ParticleSystem : Checks bounds
    SplatProcessor --> ColorCanvas : Determines splat geometry
    PigmentMixer --> ColorCanvas : Updates K/S values and RGB
```

---

## 2. File Purpose Directory

Below is a detailed breakdown of every `.py` file in the application and its explicit role in the simulation.

### Root Directory
* **`run_app.py`**: The main entry point for the interactive real-time viewer. It bridges the physics engine (`MainLoop`) with a hardware-accelerated 3D renderer (using VisPy) and handles user inputs/events.
* **`config.py`**: The centralized configuration registry. It acts as the single source of truth for all tunable physical constants (gravity, densities), pendulum parameters, particle constraints, and canvas resolutions.
* **`profile_sim.py`**: A profiling script used to run the simulation headlessly to measure performance and identify bottlenecks (e.g., using `cProfile`).

### `simulation/` (Simulation Core)
* **`sim_context.py`**: The main facade class (`SimulationContext`). It instantiates, wires together, and orchestrates all physical subsystems in the correct order during every fixed timestep (Pendulum -> Emitter -> Kinematics -> Collision -> Splat/Mix).
* **`main_loop.py`**: Implements the fixed-timestep accumulator pattern. It ensures the physics engine runs consistently (e.g., at exactly `dt=0.005s`) regardless of how fast or slow the UI frame rate is rendering.
* **`sim_config.py`**: Contains the `SimulationConfig` dataclass, which bundles parameters from `config.py` along with runtime options (like RNG seed, backend type) to pass a unified config object to the simulation context.

### `physics/` (Core Physics Solvers)
* **`pendulum_solver.py`**: Solves the 3D spherical pendulum equations of motion using Lagrangian mechanics and 4th-order Runge-Kutta (RK4) integration. It calculates the bucket's position, velocity, and rope tension while factoring in aerodynamic drag and damping.
* **`integrators.py`**: Contains generic numerical integration algorithms (like `rk4_step`) used by the physics solvers.
* **`sph_solver.py` / `sph_kernels.py`**: Implements Smoothed Particle Hydrodynamics (SPH) logic and kernel functions (like Cubic Spline) for advanced fluid volume simulation (e.g., density and pressure calculations between particles).

### `particles/` (Droplet and Fluid Simulation)
* **`particle_system.py`**: A high-performance, Data-Oriented (Structure of Arrays - SoA) container for all paint droplets. Uses pre-allocated NumPy arrays and a free-list object pool for $O(1)$ allocation/deallocation without garbage collection overhead.
* **`paint_emission.py`**: Simulates Torricelli's Law for fluid flow out of the bucket's hole. It calculates how many droplets should spawn based on the current fluid volume, bucket speed, and hole geometry.
* **`particle_integrator.py`**: Contains vectorized routines for integrating the kinematics (position and velocity) of all airborne paint droplets, applying gravity and air drag.
* **`noise_field.py`**: Generates deterministic 3D turbulence (using Simplex or Perlin noise) to apply chaotic wind/aerodynamic drift to falling particles, making the paint trails look organic.
* **`emitter.py` / `kinematics.py`**: Supporting modules for emission logic and kinematic math.

### `canvas/` (Canvas and Impact Processing)
* **`canvas.py`**: Defines the `ColorCanvas` grid. It stores the physical state of the paper/floor, including `Wet_Volume`, `Dry_Volume`, and `Color_RGB` arrays. Also defines the `CanvasMaterial` properties (e.g., porosity).
* **`splat.py`**: Processes droplet impacts using fluid mechanics (Reynolds and Weber numbers). It determines the size, shape, and angle of the paint splat upon hitting the canvas.
* **`mask.py`**: Generates anti-aliased 2D elliptical masks for splats so paint is deposited smoothly onto the pixel grid.
* **`satellites.py`**: Responsible for "Secondary Droplet Emission". If a drop hits with enough energy, it calculates and spawns smaller satellite droplets splashing outward.
* **`drying.py`**: Simulates the evaporation process, gradually converting `Wet_Volume` into `Dry_Volume` over time.
* **`dripping.py`**: Simulates gravity-induced dripping/running of paint if the wet volume exceeds the canvas material's holding capacity.

### `color/` (Color Theory and Mixing)
* **`pigment_mixer.py`**: Implements the volume-weighted Kubelka-Munk color mixing model. It updates the Absorption (K) and Scattering (S) coefficients on the canvas when new paint arrives, and computes the final RGB display colors.
* **`kubelka_munk.py`**: The mathematical core of the subtractive color mixing theory. It converts K/S constants into reflectance spectra to accurately mix colors (e.g., correctly mixing yellow and cyan to get green).
* **`paint_material.py`**: Defines the specific optical properties (K and S RGB curves) of different real-world pigments (e.g., Titanium White, Ultramarine Blue).

### `utils/` (Utilities)
* **`math_utils.py`**: Contains generic 3D math helpers, vector operations, and coordinate transformations.
* **`logger.py`**: Provides a standardized application logger for debugging, performance tracking, and system events.

### `perf/` (Performance Backends)
* **`milestone_6a.py`, `milestone_6b.py`, `milestone_6c.py`**: Contain implementations of performance optimizations. These include Numba Just-In-Time (JIT) compiled kernels and Taichi GPU kernels aimed at maintaining 60 FPS under massive particle loads.

### `tests/` (Test Suite)
* **`test_*.py`**: Contains unit and integration tests for every subsystem (e.g., `test_physics.py`, `test_sph.py`, `test_emission.py`), validating that energy is conserved, color mixing is accurate, and data structures don't leak memory.
