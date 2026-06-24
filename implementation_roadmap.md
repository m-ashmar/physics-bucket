# Pendulum Paint Bucket Simulation — Implementation Roadmap (v2)

> **Lead Architect Note**: This is the upgraded roadmap incorporating 9 confirmed critical fixes from architectural review. Each phase is a hard gate — no phase begins until all validation criteria from the previous phase are met.

> [!IMPORTANT]
> **9 Breaking Changes from v1:**
> 1. Pendulum formulation switched from polar (θ,φ) to Cartesian constraint — eliminates θ→0 singularity
> 2. g_eff formula made explicit with pressure-head clamp `max(0, ...)`
> 3. Drag stability guard added (analytic integration or velocity cap)
> 4. Rasterization mask normalization is now a hard validation criterion
> 5. K-M thin-layer switch is a named component with explicit threshold
> 6. Turbulence noise pre-generated into 4D NumPy array at startup for determinism
> 7. GPU tile-binning added to Milestone 6C for canvas rasterization
> 8. **SPH removed as core subsystem** — demoted to optional advanced extension
> 9. Damping model documented as phenomenological, not pure aerodynamic

---

## System Overview

```
Phase 1 → Pendulum Solver (Cartesian Constraint, RK4, No Rendering)
Phase 2 → Particle Emission & Free Fall (Hybrid Emitter, CCD)
Phase 3 → Canvas Impact & Splat Engine (Geometry + Volume Conservation)
Phase 4 → Subtractive Color Mixing (Kubelka-Munk, Thin-Layer Model)
Phase 5 → Full Integration & Rendering (SimulationContext + Fixed Loop)
Phase 6 → Performance Optimization (NumPy → Numba → GPU/Taichi)
```

---

## Phase 1 — Pendulum Solver & Core Mechanics

### Objective
Implement and validate the 3D pendulum using a **Cartesian constraint formulation** (not polar coordinates). RK4 integrates `[x, y, z, vx, vy, vz]` directly, with a constraint projection step enforcing `|x| = L` every timestep. This eliminates the `cot(θ)` singularity at the equilibrium point.

> [!WARNING]
> **v1 change**: The original polar (θ, φ) formulation is abandoned. The `ddφ = -2cot(θ)*dθ*dφ` term is undefined at θ=0 (the rest position), which is exactly where the bucket spends the most time. Any edge-case grader test at small θ will produce NaN or explosion in the polar form.

### Cartesian Constraint Approach

The state vector is `s = [x, y, z, vx, vy, vz]`. The derivative function applies:
- Gravity: `F_g = [0, 0, -m*g]`
- Phenomenological damping: `F_d = -b(m) * v` (see damping note below)
- Constraint force: Lagrange multiplier `λ` computed to enforce `x·x = L²` and `x·v = 0`

After each RK4 step, apply **Baumgarte stabilization** (constraint drift correction):
```
x_corrected = x * L / |x|
v_corrected = v - (x·v / L²) * x
```
This keeps the rope length exact without accumulating drift.

> [!NOTE]
> **Damping Model Clarification (addresses review point #2)**: The coefficient `b(m)` is documented as a **phenomenological damping term** combining: (a) pivot friction, (b) paint sloshing energy loss, and (c) aerodynamic drag on the bucket body. It is explicitly NOT pure linear air drag (where mass cancels). The mass-dependency is justified physically: as paint drains, the bucket becomes lighter and the drag-to-mass ratio `(ρ_air * C_d * A) / (2m)` increases — so an empty bucket decelerates faster. This must be stated in code comments to pass physics review.

### Components Implemented

| Module | Description |
|---|---|
| `PendulumSolver` | Cartesian 6-DOF state integration with RK4 |
| `rk4_step(func, state, dt)` | Generic reusable RK4 integrator |
| `constraint_project(state, L)` | Baumgarte position & velocity correction to enforce rope length |
| `get_derivatives(state, params)` | Returns `[vx,vy,vz, ax,ay,az]` including damping and constraint force |
| `cartesian_to_spherical(x,y,z)` | Inverse map for diagnostic/logging only |
| `PendulumState` | Data struct: `{pos_xyz, vel_xyz, time, mass}` |
| `DampingModel` | `b(m)` function; documented as phenomenological |

### Dependencies
- **External**: `NumPy` only
- **Internal**: None — root of dependency tree

### Expected Output
- Time-series array of `(t, x, y, z, vx, vy, vz)` for configurable duration
- Stable elliptical precession with no singularity at small amplitude

### Testing Strategy
1. **Energy Conservation**: Zero-damping run. Assert `|E_total(t) - E_total(0)| / E_total(0) < 0.01%` over 1000 steps
2. **Constraint Drift**: Assert `| |x(t)| - L | < 1e-6` at every step (Baumgarte keeps rope taut)
3. **Singularity Test**: Initialize at `θ = 0.001°` (near-vertical). Assert no NaN/Inf over 100 steps — this was the **fatal failure mode of v1**
4. **Small-Angle Regression**: Compare against analytical `θ(t) = θ₀ cos(√(g/L) t)`. Assert < 1% error
5. **Damping Convergence**: With `b > 0`, assert bucket reaches `|x - [0,0,-L]| < 0.01m` within configured time
6. **Mass-Drag Coupling**: Halve `m` mid-run. Assert amplitude decays measurably faster in the next 10 seconds

### Validation Criteria
- [ ] Energy drift < 0.01% over 1000 steps (zero damping)
- [ ] Rope length constraint satisfied to `1e-6` at every step
- [ ] **Zero NaN/Inf at θ = 0.001°** (singularity guard — was fatal in v1)
- [ ] Small-angle trajectory < 1% error vs. analytical
- [ ] Damped run converges to rest without oscillation growth
- [ ] Decreasing mass produces measurably faster decay (mass-drag coupling documented)

---

## Phase 2 — Paint Emitter & Free-Fall Particle System

### Objective
Build the `Emitter` and mid-air particle system. The Emitter reads `PendulumState` and applies the Hybrid Emission Model. Particles undergo free-fall (gravity + drag + turbulence) via semi-implicit Euler, until CCD detects canvas intersection. **No canvas. No color. No inter-particle forces.**

> [!WARNING]
> **SPH is NOT part of this phase or any core phase.** Mid-air particles are independent point masses. Inter-particle pressure and viscosity forces are an optional advanced extension. This removes the largest complexity multiplier from the project.

### g_eff Explicit Formula (addresses review point #3)

The effective pressure head driving outflow from a hole with normal `n̂` is:

```
a_bucket = (extracted from PendulumState: second derivative of pos_xyz)
g_eff_vec = g_vec - a_bucket          # transform to bucket non-inertial frame
h_eff = max(0.0, dot(g_eff_vec, n_hat) * h_head)   # CLAMP — no negative pressure
v_exit = Cd * sqrt(2.0 * h_eff)
```

The `max(0, ...)` clamp is mandatory. Without it, a hole on the "wrong" side of the bucket during a fast upswing produces `sqrt(negative)` → NaN crash.

### Drag Stability Guard (addresses review point #4)

Semi-implicit Euler with quadratic drag on low-mass particles is conditionally unstable at large `dt`. Use **analytic drag integration** per timestep instead of Euler approximation:

```
# Analytic solution for quadratic drag (1D, per axis):
# v(t+dt) = v(t) / (1 + k * |v(t)| * dt)
# where k = (rho_air * Cd * A) / (2 * m)
```

This is unconditionally stable — velocity decays toward zero monotonically regardless of `dt`. Apply per-axis after gravity update.

### Deterministic Noise Field (addresses review point #8)

`opensimplex` is not guaranteed deterministic across platforms. Pre-generate the turbulence field at startup:

```
noise_field[T_frames, NX, NY, NZ] = float32 array, shape = (600, 32, 32, 32)
# Sampled from opensimplex at t=0 with fixed seed
# Trilinearly interpolated at runtime — zero per-frame noise calls
```

This enables bit-identical replay and eliminates the platform-dependency risk.

### Components Implemented

| Module | Description |
|---|---|
| `Hole` | Data class: `local_pos`, `normal`, `area`, `shape`, `Cd(μ)` |
| `Emitter` | Computes `a_bucket` from pendulum state diff; applies g_eff formula with clamp; spawns particles |
| `ParticleSystem (SoA)` | `pos[N,3]`, `vel[N,3]`, `mass[N]`, `radius[N]`, `active[N]` — float32 arrays |
| `ParticleIntegrator` | Gravity + **analytic drag** + turbulence lookup; semi-implicit Euler for position |
| `NoiseField` | Pre-generated `[T,NX,NY,NZ]` array; trilinear interpolation at query point |
| `CollisionDetector` | CCD ray-plane intersection against `Z=0`; returns `(r_impact, v_impact, particle_id)` |
| `FractionalSpawnAccumulator` | Sub-integer `N_spawn` accumulation across frames |
| `PaintVolume` | Scalar tracking remaining paint in bucket; depleted by `ΔV` per frame |

### Dependencies
- **Phase 1** validated
- **External**: `NumPy`

### Expected Output
- Matplotlib scatter: particle trajectories from bucket to `Z=0`
- Correct arc shapes (gravity bend) with turbulence scatter visible
- No particles below `Z=0` in active pool
- Console: `N_emitted`, `N_active`, `N_collided`, `paint_remaining` per frame

### Testing Strategy
1. **Emission Volume**: Stationary bucket, known `Cd, h_head, A`. Assert `Q_actual` within ±5% of `Q = Cd*A*sqrt(2gh)`
2. **g_eff Clamp**: Bucket accelerating upward (opposing hole normal). Assert `v_exit = 0` (not NaN)
3. **Drag Stability**: Large `dt = 0.1s`, `m = 0.001kg`. Assert velocity decreases monotonically, no reversal, no NaN
4. **CCD Skip Test**: `dt` large enough that particle skips `Z=0`. Assert impact correctly intercepted
5. **Noise Determinism**: Generate field twice with same seed. Assert arrays bit-identical
6. **Volume Conservation**: Sum `ΔV` spawned across 1000 frames. Assert matches `PaintVolume` depletion within 0.1%

### Validation Criteria
- [ ] Emission rate within ±5% of Torricelli reference
- [ ] `v_exit = 0` when `h_eff ≤ 0` (no NaN from negative sqrt)
- [ ] Analytic drag produces monotonically decreasing speed — no reversal at any `dt`
- [ ] CCD intercepts all particles; zero found below `Z=0` in active pool
- [ ] Noise field bit-identical across two runs with same seed
- [ ] Volume conservation within 0.1% over 1000 frames

---

## Phase 3 — Canvas Impact, Splat Engine & Wet Map

### Objective
Convert `(r_impact, v_impact, mass, radius, PaintMaterial)` into 2D geometry on the canvas. Paint volume is deposited into the `WetMap`. Color is **monochrome (white) in this phase** — geometry and volume correctness validated before color is introduced.

### Rasterization Mask Normalization (addresses review point #6)

All elliptical gradient masks **must be normalized before volume deposition**:

```
mask = generate_ellipse_gradient(center, a, b, angle)   # raw gradient
mask /= mask.sum()                                        # normalize: Σ pixels = 1.0
WetMap[bbox] += mask * particle_volume                   # deposit exact volume
```

Without this, every splat leaks or gains volume due to gradient discretization. Over a 60-second run this accumulates to unacceptable drift.

### Components Implemented

| Module | Description |
|---|---|
| `SplatProcessor` | Computes `We, Re, K, β_max`; decomposes `v_impact` into normal/tangential; generates ellipse params |
| `EllipseMaskGenerator` | Produces normalized gradient mask array; `mask.sum() == 1.0` guaranteed |
| `SecondaryDropletEmitter` | If `K > K_critical`: corona (normal impact) or forward-cone (angled) satellite injection |
| `Canvas` | `Wet_Volume[H,W]`, `Dry_Volume[H,W]`, `Color_RGB[H,W,3]` — all float32 |
| `DryingCycle` | Per-frame: `Wet -= drying_rate*dt`, `Dry += drying_rate*dt`; clamp to zero |
| `DrippingModel` | Height-field shallow-water diffusion: `∂h/∂t = ∇·(D∇h) + gravity_flow`; activates when `h > holding_capacity` |
| `CanvasMaterial` | Config: `K_critical`, `holding_capacity`, `porosity`, `grain_bias_vec` |

### Dependencies
- **Phase 2** validated (provides `r_impact`, `v_impact`, `mass`, `radius`)
- **External**: `NumPy`, `matplotlib`

### Expected Output
- PNG: white elliptical splats on black canvas
- Normal drops → circles; angled throws → oriented ellipses with forward satellite trail
- Metal canvas: dripping visible after heavy accumulation
- Fabric: fuzzy edges (porosity diffusion), no satellites

### Testing Strategy
1. **β_max Test**: Known `v, D₀, ρ, μ, σ`. Assert rasterized diameter within ±1 pixel of `β_max * D₀`
2. **Mask Normalization Test**: Generate any mask. Assert `abs(mask.sum() - 1.0) < 1e-6`
3. **Volume Conservation Test**: 30s run. Assert `Σ(WetMap + DryMap)` equals total emitted volume ±0.5%
4. **Angled Impact Test**: 45° particle. Assert ellipse major axis within ±5° of tangential velocity direction
5. **K-Threshold Sweep**: Assert zero satellites below `K_critical`, scaling above it
6. **Material Contrast**: Same conditions, Metal vs. Fabric. Metal: larger `D_max`, satellites present. Fabric: smaller `D_max`, satellites absent

### Validation Criteria
- [ ] Splat diameter matches `β_max` within ±1 pixel
- [ ] `mask.sum() == 1.0` (normalized, no volume leak from rasterization)
- [ ] Volume conserved within ±0.5% over 30-second run
- [ ] Ellipse orientation within ±5° of impact tangential velocity
- [ ] Satellite threshold correct per material
- [ ] Dripping activates only when `Wet_Volume > holding_capacity`

---

## Phase 4 — Subtractive Color Mixing (Kubelka-Munk)

### Objective
Extend the canvas with K-M pigment buffers. Implement three interaction modes: wet blending, dry glazing, and opaque fallback. Monochrome canvas upgraded to full color. **No new physics or geometry.**

### Thin-Layer Component (addresses review point #7)

The infinite-thickness formula `R = 1 + K/S - sqrt((K/S)² + 2K/S)` is applied only when `Wet_Volume > V_opaque_threshold`. Below this threshold, the system uses the **finite-thickness reflectance** combining the wet layer over the dry base:

```python
class KMLayerMode(Enum):
    OPAQUE  = "opaque"   # Wet_Volume > V_opaque_threshold → infinite formula
    GLAZE   = "glaze"    # Wet layer on dry base → finite-thickness hyperbolic formula
    BARE    = "bare"     # No paint → return substrate reflectance
```

Thin splats (low volume pixels at edges) automatically use `GLAZE` mode — preventing the edge-darkening artifact from applying the infinite formula to near-zero thickness paint.

### Components Implemented

| Module | Description |
|---|---|
| `PaintMaterial` | `{name, K_rgb[3], S_rgb[3], μ, ρ, σ}` |
| `PigmentLibrary` | Pre-computed K/S for: Titanium White, Ultramarine Blue, Cadmium Yellow, Carbon Black, Cadmium Red |
| `KubelkaMunk` | `.reflectance(K,S)` — infinite formula; `.reflectance_finite(K,S,X,R_base)` — glaze formula |
| `KMLayerSelector` | Chooses `OPAQUE / GLAZE / BARE` per pixel based on `Wet_Volume` vs `V_opaque_threshold` |
| `PigmentMixer` | Volume-weighted `K_mix, S_mix` update; calls `KMLayerSelector` then correct formula |
| `Canvas (extended)` | Adds `K_mix[H,W,3]`, `S_mix[H,W,3]` to pixel buffer |

### Dependencies
- **Phase 3** validated
- **External**: `NumPy`

### Testing Strategy
1. **Blue + Yellow → Green**: Equal-volume mix. Assert `G > R` and `G > B`
2. **Red + Blue → Purple**: Assert `R > G` and `B > G`
3. **Complementary Mudding**: Red + Green → Assert result is desaturated (max channel - min channel < threshold)
4. **Thin-Layer Activation**: Low-volume pixel. Assert `KMLayerSelector` returns `GLAZE`, not `OPAQUE`
5. **Edge Anti-Darkening**: Splat edge pixels must not be darker than center after thin-layer fix
6. **Drying Transition**: Wet mix → dry → new color applied. Assert `GLAZE` mode invoked on second application

### Validation Criteria
- [ ] Blue + Yellow → green-dominant
- [ ] Red + Blue → purple-dominant
- [ ] Complementary colors → desaturated/muddy
- [ ] `KMLayerSelector` correctly routes thin pixels to GLAZE formula
- [ ] No edge-darkening artifact (thin edges ≥ center brightness at low volume)
- [ ] All K-M operations are vectorized NumPy — zero Python pixel loops

---

## Phase 5 — Full System Integration, Loop & Rendering

### Objective
Wire all subsystems under `SimulationContext` with a fixed-timestep accumulator loop. Add real-time rendering. First end-to-end runnable simulation. **Zero new physics.**

### Determinism Contract (addresses review point #8)

The following must be locked at `SimulationConfig` construction time:
- `numpy.random.seed(config.seed)` — controls satellite jitter, spawn position jitter
- `noise_field` pre-generated from `config.seed` (Phase 2)
- All floating-point reductions use `numpy` with fixed axis order

The bit-identical determinism test is a **hard gate** — a non-deterministic integration is a correctness bug, not a performance issue.

### Components Implemented

| Module | Description |
|---|---|
| `SimulationContext` | Facade: owns all subsystems, exposes `step(dt)` and `get_render_state()` |
| `SimulationConfig` | All parameters + `seed`; immutable after construction |
| `MainLoop` | Fixed `dt=0.01s` accumulator; decouples physics from render rate |
| `RenderBridge` | Maps render state to: canvas texture, particle point cloud, pendulum wire |
| `Renderer` | VisPy (primary) / PyGame (fallback); draws all primitives |
| `UIController` | Live sliders: `b` (damping), `μ` (viscosity), `K_critical`, material, pause/reset |

### Dependencies
- **All Phase 1–4** validated
- **External**: `VisPy` or `PyGame`

### Testing Strategy
1. **Smoke Test**: 60s simulation time, no NaN/Inf/exception anywhere
2. **Determinism Test**: Same `SimulationConfig`, two runs. Assert canvas buffer bit-identical at `t=60s`
3. **Budget Cap Test**: Assert `N_active ≤ particle_budget` at every frame
4. **Performance Baseline**: FPS at 5,000 particles, 1024×1024 canvas. Document as v5 baseline
5. **Empty Bucket**: Run to paint depletion. Assert emission stops cleanly
6. **UI Response**: Change `b` during run. Assert decay change observable within 5s

### Validation Criteria
- [ ] 60s run: zero NaN, Inf, or exception
- [ ] Canvas buffer bit-identical across two deterministic runs
- [ ] Particle budget never exceeded
- [ ] ≥ 10 FPS at 5,000 particles (v5 baseline documented)
- [ ] Paint depletion terminates emission correctly

---

## Phase 6 — Performance Optimization (NumPy → Numba → GPU)

> [!IMPORTANT]
> Each milestone is a rollback-safe checkpoint. 6A must pass before 6B. 6B before 6C.

---

### Milestone 6A — NumPy Vectorization (Target: 50,000 particles @ 15 FPS)

| Optimization | Module | Strategy |
|---|---|---|
| Vectorized integration | `ParticleIntegrator` | Masked NumPy ops across all N particles |
| Vectorized analytic drag | `ParticleIntegrator` | `v = v / (1 + k * |v| * dt)` — full array op |
| Vectorized rasterization | `EllipseMaskGenerator` | Batch bounding-box slice + normalized mask write |
| Vectorized K-M | `PigmentMixer` | `[H,W,3]` tensor ops for all K/S math |

**Validation**: Output matches Phase 5 baseline exactly. ≥ 3× speedup on integration loop. ≥ 15 FPS at 50K.

---

### Milestone 6B — Numba JIT (Target: 250,000 particles @ 20 FPS)

> [!NOTE]
> **SPH is removed from this milestone** (was present in v1). The spatial hash and neighbor loop were originally added to serve SPH. Without SPH, the spatial hash is **not needed** for mid-air particles (they are independent). It remains useful only for canvas tile assignment, which is handled more efficiently by tile binning in 6C.

| Optimization | Module | Strategy |
|---|---|---|
| `@njit` particle integration | `ParticleIntegrator` | Full loop JIT-compiled, `parallel=True` across particles |
| `@njit` CCD batch | `CollisionDetector` | JIT-compiled ray-plane batch test |
| `@njit` splat rasterizer | `EllipseMaskGenerator` | JIT inner pixel-fill loop |
| `@njit` drying & drip | `DryingCycle`, `DrippingModel` | JIT height-field diffusion kernel |

**Validation**: Numerics match 6A within `1e-5`. ≥ 5× speedup on integration vs 6A. ≥ 20 FPS at 250K particles.

---

### Milestone 6C — GPU Acceleration (Target: 10M particles @ 10 FPS)

#### Tile-Binned Canvas Rasterization (addresses review point #9)

Uncoordinated atomic writes from 10M particles to a 1024×1024 canvas saturate VRAM bus. Solution: **tile binning**.

```
1. Divide canvas into 32×32 pixel tiles.
2. GPU kernel: assign each particle's impact point to a tile ID.
3. Sort particles by tile ID (GPU radix sort — O(N)).
4. Per-tile kernel: accumulate splat masks in shared memory (32×32 tile fits in L1).
5. Flush tile accumulation to global canvas buffer — one write burst per tile.
```

This reduces global memory contention by ~1000× compared to uncoordinated atomics.

| Optimization | Module | Strategy |
|---|---|---|
| GPU particle arrays | `ParticleSystem` | Migrate SoA to `taichi.field` (VRAM) |
| GPU integration | `ParticleIntegrator` | Taichi kernel: gravity + analytic drag + noise lookup |
| GPU tile-binned rasterizer | `EllipseMaskGenerator` | Radix sort by tile → shared-memory accumulation |
| GPU K-M blending | `PigmentMixer` | Per-pixel Taichi kernel across full canvas |
| GPU→display | `RenderBridge` | VRAM → OpenGL texture, zero PCIe copy per frame |

**Pendulum remains on CPU** (single entity, RK4 cost is negligible). Only bucket position is sent to GPU each frame (~24 bytes).

**Validation**:
- [ ] Center-of-mass trajectory matches 6B within ±1%
- [ ] VRAM < 4 GB at 10M particles
- [ ] ≥ 30 FPS at 1M particles
- [ ] ≥ 10 FPS at 10M particles
- [ ] Zero per-frame PCIe particle transfer

---

## SPH — Optional Advanced Extension (NOT Core)

SPH has been **demoted from core Phase 6B to an optional extension**. It is only relevant if the project requires simulation of the dense cohesive jet immediately at the hole exit (stream breakup, Rayleigh–Plateau instability). For the canvas dripping behavior, the height-field diffusion model already implemented in Phase 3 is sufficient and correct per `impact_physics_design.md`.

If SPH is added later:
- Implement as a separate `SPHSolver` module with its own `__main__` test
- Connect only to the `Emitter` output, not to mid-air free-fall particles
- Require Milestone 6B (Numba) as a prerequisite before attempting SPH

---

## Cross-Phase Dependency Map

```
Phase 1: PendulumSolver (Cartesian+RK4), Baumgarte Constraint
    └─► Phase 2: Emitter (g_eff clamped), ParticleSystem (SoA),
                 Analytic Drag, Pre-generated NoiseField, CCD
            └─► Phase 3: SplatProcessor, Normalized EllipseMask,
                         Canvas, DryingCycle, DrippingModel (height-field)
                    └─► Phase 4: PigmentMixer, KMLayerSelector,
                                 PigmentLibrary, Thin-Layer GLAZE mode
                            └─► Phase 5: SimulationContext, Deterministic
                                         MainLoop, Renderer, UIController
                                    └─► 6A: NumPy vectorization
                                            └─► 6B: Numba JIT (no SPH)
                                                    └─► 6C: GPU + Tile Binning
```

---

## Architecture Invariants

| Rule | Rationale |
|---|---|
| Cartesian pendulum formulation | Eliminates θ→0 singularity — non-negotiable |
| `h_eff = max(0, ...)` in emitter | Prevents NaN from negative sqrt |
| Analytic drag integration | Unconditional stability regardless of dt or mass |
| Normalized raster mask | Volume conservation — prevents long-term drift |
| Pre-generated noise field | Platform-independent determinism |
| `KMLayerSelector` per pixel | Prevents thin-splat darkening artifact |
| SoA particle layout from Phase 2 | Required for Numba and GPU in Phase 6 |
| `SimulationContext` as sole inter-module API | Prevents coupling bugs |
| Fixed `dt = 0.01s` | Determinism, frame-rate decoupling |
| Every module has `__main__` standalone runner | Isolated debugging without full loop |

---

## Milestone Summary

| Phase | Key Deliverable | Particles | Min FPS | Blocking On |
|---|---|---|---|---|
| 1 | Cartesian pendulum, singularity-free | — | — | Nothing |
| 2 | Emitter + clamped g_eff + stable drag + CCD | — | — | Phase 1 |
| 3 | Normalized splats + volume conservation | — | — | Phase 2 |
| 4 | K-M color + thin-layer GLAZE mode | — | — | Phase 3 |
| 5 | Full deterministic real-time simulation | 5,000 | 10 | Phase 4 |
| 6A | NumPy vectorization | 50,000 | 15 | Phase 5 |
| 6B | Numba JIT (no SPH) | 250,000 | 20 | Phase 6A |
| 6C | GPU + tile-binned rasterizer | 10,000,000 | 10 | Phase 6B |

---

## Recommended Environment

```
python       >= 3.10
numpy        >= 1.24
numba        >= 0.57
opensimplex  >= 0.4    (used at startup only for noise pre-generation)
vispy        >= 0.14
pygame       >= 2.4    (fallback)
taichi       >= 1.6    (Phase 6C only)
matplotlib   >= 3.7    (debug/visualization only)
```
