# Pendulum Paint Bucket Simulation - Engineering Architecture

## 1. System Decomposition

The simulation is broken down into five primary subsystems to ensure clean separation of concerns, scalability, and maintainability.

1.  **Core Physics Engine**: Handles the classical mechanics of the pendulum and the kinematics of the falling paint.
2.  **Particle & Emitter System**: Manages the life-cycle, state, and emission rate of paint droplets.
3.  **Collision & Splat Engine**: Detects impacts between paint particles and the canvas, and calculates realistic splash geometries (splatting).
4.  **Canvas Texture Manager**: Accumulates color data, handles pigment mixing, and manages the underlying pixel buffers.
5.  **Simulation Controller & Loop**: The central nervous system orchestrating the time-step integration and data flow between subsystems.

---

## 2. Main Simulation Modules

-   `PendulumSolver`: Calculates the state (angle, angular velocity, tension) of the pendulum over time. Can be configured for simple or double pendulums.
-   `Emitter`: Acts as the bridge between the pendulum and the particle system. Reads the pendulum's 3D position and velocity, calculates the mass flow rate based on the hole configuration, and spawns new particle entities.
-   `ParticleIntegrator`: Processes external forces (gravity, air resistance) on mid-air paint particles and updates their trajectories.
-   `SplatProcessor`: Defines how a 3D spherical particle transitions into a 2D canvas splat. Uses collision velocity to determine radius, splash fingering, and droplet fragmentation.
-   `PigmentMixer`: A dedicated module utilizing subtractive color mixing models to blend wet paint layers dynamically.

---

## 3. Data Flow Between Modules

```text
[Time Step (dt)] 
       │
       ▼
┌──────────────────┐    Position, Velocity    ┌──────────────────┐
│  PendulumSolver  │ ───────────────────────► │     Emitter      │
└──────────────────┘                          └──────────────────┘
                                                       │
                                                       │ Spawns Particles (Pos, Vel, Mass, Color)
                                                       ▼
┌──────────────────┐    Position Update       ┌──────────────────┐
│ParticleIntegrator│ ◄─────────────────────── │  ParticleSystem  │
└──────────────────┘                          └──────────────────┘
                                                       │
                                                       │ Z <= Canvas_Z
                                                       ▼
┌──────────────────┐    Impact Parameters     ┌──────────────────┐
│  SplatProcessor  │ ◄─────────────────────── │ CollisionEngine  │
└──────────────────┘                          └──────────────────┘
       │
       │ Splat Geometry & Color Data
       ▼
┌──────────────────┐
│ PigmentMixer &   │ ───► [Render Output]
│ Canvas Manager   │
└──────────────────┘
```

---

## 4. Mathematical Models

### 4.1 Pendulum Mechanics
For a simple pendulum in 3D (spherical pendulum), Lagrangian mechanics or direct Newtonian equations (with constraints) are used. 
- **Equations of Motion**: 
  $\theta'' = -\frac{g}{L} \sin\theta$ (for 2D)
  For 3D, spherical coordinates $(\theta, \phi)$ are integrated using the **Runge-Kutta 4th Order (RK4)** method to ensure energy conservation over time.

### 4.2 Particle Kinematics & Drag
Mid-air paint particles are treated as point masses subject to gravity and air resistance.
- **Integration**: Semi-implicit Euler or Verlet integration.
- **Drag Force**: $F_d = -\frac{1}{2} \rho C_d A |v| v$. Given the low mass, aerodynamic drag is crucial for realistic dispersion.

### 4.3 Splat Generation (Fluid Impact)
The impact shape is governed by the **Weber Number ($We$)** and **Reynolds Number ($Re$)**.
- Maximum spreading ratio: $\beta_{max} = \frac{D_{max}}{D_0} \approx \sqrt{We / Re}$
- Impact velocity determines if the splat remains a perfect circle or generates "corona splash" (fingering).

### 4.4 Subtractive Color Mixing
Instead of additive RGB blending (which turns colors white), the system uses the **Kubelka-Munk theory** or a weighted CMYK/RYB subtractive model to simulate realistic pigment blending (e.g., Yellow + Blue = Green, not White/Gray).

---

## 5. Object-Oriented Design

The architecture follows a strictly data-oriented approach within an OOP wrapper. While classes represent the logical entities, high-volume data (particles, pixels) are stored contiguously to maximize CPU cache utilization.

**Design Patterns Used:**
- **Facade**: `SimulationContext` acts as a facade hiding the complexity of the subsystems from the rendering loop.
- **Strategy**: Different ODE solvers (Euler, RK4) and Color Mixing models implement a common strategy interface, allowing hot-swapping.
- **Structure of Arrays (SoA)**: Rather than an array of `Particle` objects, the `ParticleSystem` holds flat arrays (e.g., `positions_x`, `velocities_y`) to prepare for vectorization.

---

## 6. Class Diagrams (Textual UML)

```text
+-----------------------+
| SimulationContext     |
|-----------------------|
| - dt: float           |
| - time: float         |
| - pendulum: Pendulum  |
| - particles: PSystem  |
| - canvas: Canvas      |
|-----------------------|
| + step()              |
| + get_render_state()  |
+-----------------------+
           | 1
           |
           v
+-----------------------+      +-----------------------+
| Pendulum              |      | ParticleSystem (SoA)  |
|-----------------------|      |-----------------------|
| - length: float       |      | - pos: float32[]      |
| - mass: float         |      | - vel: float32[]      |
| - theta, phi: float   |      | - color: uint32[]     |
| - omega_t, omega_p    |      | - active: bool[]      |
|-----------------------|      |-----------------------|
| + update(dt)          |      | + emit(pos, vel, col) |
| + get_position()      |      | + integrate(dt)       |
+-----------------------+      +-----------------------+
           | 1
           | owns
           v
+-----------------------+      +-----------------------+
| Emitter               |      | Canvas                |
|-----------------------|      |-----------------------|
| - flow_rate: float    |      | - width, height: int  |
| - hole_radius: float  |      | - pixel_buffer: array |
| - emission_prob: float|      | - wet_map: array      |
|-----------------------|      |-----------------------|
| + calculate_emission()|      | + apply_splat(splat)  |
+-----------------------+      | + update_drying(dt)   |
                               +-----------------------+
```

---

## 7. Update Loop Architecture

The core loop strictly enforces a fixed time-step `dt` to guarantee deterministic physics, decoupling the simulation rate from the render frame rate.

```python
def main_loop():
    accumulator = 0.0
    dt = 0.01  # Fixed physics step
    
    while running:
        frame_time = get_delta_time()
        accumulator += frame_time
        
        # Physics Step
        while accumulator >= dt:
            pendulum.update(dt)
            emitter.process(pendulum.get_position(), pendulum.get_velocity(), dt)
            particles.integrate(dt)
            
            collisions = collision_engine.detect(particles, canvas_z)
            for hit in collisions:
                splat = splat_processor.generate(hit)
                canvas.apply(splat)
                
            accumulator -= dt
            
        # Render Step
        render(canvas.buffer, pendulum.state, particles.get_active())
```

---

## 8. Performance Bottlenecks

1. **Particle Integration Overhead**: Looping through millions of mid-air particles in pure native Python will drop CPU performance to single-digit FPS due to global interpreter lock (GIL) and dynamic typing overhead.
2. **Splat Rasterization**: Drawing thousands of distinct splash geometries onto a high-resolution 2D array (Canvas) per frame.
3. **Pigment Mixing Calculation**: Running Kubelka-Munk formulas per-pixel when splashes overlap is computationally expensive.

---

## 9. Optimization Opportunities

- **Vectorization (NumPy)**: Implementing the `ParticleSystem` entirely as NumPy arrays (Structure of Arrays). This pushes the $O(N)$ particle kinematics loop into highly optimized C routines.
- **JIT Compilation (Numba)**: Wrapping the bottleneck functions (like splat rasterization and collision detection) with Numba's `@njit(parallel=True)`. This bypasses the Python interpreter completely for mathematical heavy-lifting.
- **Spatial Grid Partitioning**: Though particles don't collide with each other mid-air, partitioning the canvas into a uniform grid allows multi-threaded processing of splat overlaps without race conditions.
- **Integer Approximation**: Converting color mixing calculations from floating-point math to bitwise integer approximations where acceptable.

---

## 10. Recommended Python Libraries (For Rendering/Math)

*Note: Physics remain 100% written from scratch.*

1. **NumPy**: Essential for mathematical vectorization and handling the particle data buffers efficiently.
2. **Numba**: Crucial for Just-In-Time (JIT) compiling the custom physics and mixing algorithms to approach C++ speeds.
3. **VisPy / ModernGL**: High-performance OpenGL wrappers for Python. They can take the NumPy arrays generated by your physics engine and render millions of points/splats via shaders at 60+ FPS, completely unblocking the rendering bottleneck.
4. **PyGame** (Optional alternative): Excellent for window management and 2D rendering if a slightly lower particle count constraint is acceptable, due to its ease of use.
