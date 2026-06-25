# Pendulum Paint Bucket Simulation — Getting Started Guide

A physics-accurate simulation of a swinging paint bucket that drips paint onto a canvas, with subtractive colour mixing, particle physics, and progressive performance optimizations.

---

## Quick Start (30 seconds)

```bash
# 1. Go to the project
cd /Users/mac/Documents/physics-bucket/pendulum_bucket_sim

# 2. Run all tests — verify everything is working
python -m pytest tests/ --ignore=tests/test_sph.py -q

# 3. Run a 10-second headless simulation
python -c "
from simulation.main_loop import MainLoop
from simulation.sim_config import SimulationConfig

cfg = SimulationConfig(run_duration=10.0)
loop = MainLoop(cfg)
rs = loop.run_for(10.0)
print(f't={rs[\"t\"]:.1f}s  particles={rs[\"n_active\"]}  impacts={loop.context.total_impacts}')
"
```

---

## Requirements

```bash
# Core (already installed)
python >= 3.10
numpy  >= 1.24
numba  >= 0.57       # Milestone 6B JIT kernels — already installed

# Optional — for smoother turbulence noise
pip install opensimplex

# Optional — for GPU acceleration (Milestone 6C)
pip install taichi

# Optional — for real-time display
pip install vispy      # Primary renderer
pip install pygame     # Fallback renderer
```

---

## Project Structure

```
pendulum_bucket_sim/
├── physics/           Phase 1 — Pendulum solver (RK4 + Lagrangian EOM)
├── particles/         Phase 2 — Paint emitter & particle system (SoA)
├── canvas/            Phase 3 — Canvas impact, splat engine, wet map
├── color/             Phase 4 — Kubelka-Munk subtractive colour mixing
├── simulation/        Phase 5 — Full system integration & main loop
├── perf/              Phase 6 — NumPy/Numba/GPU performance optimization
├── tests/             209 tests across all phases
├── config.py          Central parameter registry
└── utils/             Math utilities (Vector3, Matrix3x3)
```

---

## Core API

### SimulationConfig — all parameters in one place

```python
from simulation.sim_config import SimulationConfig

cfg = SimulationConfig(
    seed=42,                    # Master random seed (determinism)
    dt=0.005,                   # Fixed physics timestep (s)
    canvas_width_px=512,        # Canvas resolution
    canvas_height_px=512,
    max_particles=10000,        # SoA particle buffer size
    rope_length=2.0,            # Pendulum rope (m)
    bucket_mass=3.0,            # Bucket mass (kg)
    damping=0.5,                # Angular damping (N·m·s/rad)
    initial_theta=0.5236,       # Starting angle (rad = 30°)
    initial_phi_dot=0.5,        # Starting azimuthal spin (rad/s)
    paint_volume=0.010,         # 10 litres of paint
    pigment_name="blue",        # "white","blue","yellow","black","red"
    material_name="canvas",     # "canvas","metal","fabric","wood"
    drying_rate=0.02,
    noise_amplitude=0.3,
    backend="cpu",              # Engine backend: "cpu" (Numba) or "gpu" (Taichi)
)
```

### SimulationContext — step-and-render interface

```python
from simulation.sim_context import SimulationContext

ctx = SimulationContext(cfg)
ctx.step()   # Advance physics by one dt

rs = ctx.get_render_state()
# rs['canvas_rgb']      — (H, W, 3) float32 display colour
# rs['particle_pos']    — (N, 3) float32 active particle positions
# rs['pendulum_pos']    — (3,) float32 bucket world position
# rs['t']               — simulation time (s)
# rs['n_active']        — active particle count
# rs['paint_remaining'] — fill fraction 0→1
# rs['nan_detected']    — True if any NaN found (error flag)

ctx.update_damping(1.5)   # Live parameter update
ctx.update_pigment("red")
ctx.reset()               # Restore initial conditions
```

### MainLoop — fixed-timestep accumulator

```python
from simulation.main_loop import MainLoop, RenderBridge

# Headless (tests, batch rendering)
loop = MainLoop(cfg)
final_state = loop.run_for(60.0)

# With render callback
bridge = RenderBridge(cfg.canvas_width_px, cfg.canvas_height_px)

def on_frame(rs):
    texture = bridge.extract_canvas_texture(rs)   # (H,W,3) uint8
    cloud   = bridge.extract_particle_cloud(rs)   # {'positions':…, 'colors':…}
    wire    = bridge.extract_pendulum_wire(rs)     # (2,3) pivot+bucket
    hud     = bridge.extract_hud_text(rs)

loop = MainLoop(cfg, on_frame=on_frame)
loop.run_for(60.0)

# Real-time: call once per display frame
rs = loop.tick()
print(f"FPS: {loop.fps:.1f}")
```

---

## Pigments & Materials

### Available pigments (subtractive K-M mixing)

| Name | Colour | Subtractive behaviour |
|---|---|---|
| `"white"` | Titanium White | High scattering — covers everything |
| `"blue"` | Ultramarine Blue | Absorbs R+G → deep blue |
| `"yellow"` | Cadmium Yellow | Absorbs B → bright yellow |
| `"black"` | Carbon Black | Absorbs all channels |
| `"red"` | Cadmium Red | Absorbs G+B → saturated red |

**Blue + Yellow = Green** ✅ · **Red + Blue = Purple** ✅ · **All = Mud** ✅

### Canvas materials (affect splash dynamics)

| Name | Splash threshold | Drip behaviour |
|---|---|---|
| `"canvas"` | Moderate | Absorbs, moderate drying |
| `"metal"` | Low — lots of satellites | Thin holding, fast flow |
| `"fabric"` | High — rare splash | Absorbs well |
| `"wood"` | Moderate | Medium absorption |

---

## Performance

```bash
# Run benchmarks
python -m perf.milestone_6a   # NumPy vectorization baseline
python -m perf.milestone_6b   # Numba JIT speedup
python -m perf.milestone_6c   # Tile-binned rasterizer
```

### Choose Backend Engine

To avoid LLVM symbol collisions, Numba (CPU) and Taichi (GPU) must not be loaded at the same time. The backend is cleanly controlled by `SimulationConfig`:

**CPU Backend (Numba JIT)**
```python
# Automatically installs Numba JIT kernels for fast integration and CCD
cfg = SimulationConfig(backend="cpu")
ctx = SimulationContext(cfg)
```

**GPU Backend (Taichi Rasterizer)**
```python
# Bypasses Numba entirely so Taichi can be safely imported
cfg = SimulationConfig(backend="gpu")
ctx = SimulationContext(cfg)

from perf.milestone_6c import TaichiTileBinnedRasterizer
rasterizer = TaichiTileBinnedRasterizer(ctx.canvas, tile_size=32)
# Use rasterizer.rasterize_batch instead of SplatProcessor
```

---

## Determinism

```python
cfg = SimulationConfig(seed=42)
ctx1, ctx2 = SimulationContext(cfg), SimulationContext(cfg)
for _ in range(1000):
    ctx1.step(); ctx2.step()
import numpy as np
assert np.array_equal(ctx1.canvas.Wet_Volume, ctx2.canvas.Wet_Volume)  # ✅
```

---

## Running Tests

```bash
python -m pytest tests/ --ignore=tests/test_sph.py -q   # 209 tests, ~55s

# Individual phases
python -m pytest tests/test_phase1.py -v   # 23 — Pendulum
python -m pytest tests/test_phase2.py -v   # 48 — Particles
python -m pytest tests/test_phase3.py -v   # 30 — Canvas
python -m pytest tests/test_phase4.py -v   # 27 — Colour
python -m pytest tests/test_phase5.py -v   # 21 — Integration
python -m pytest tests/test_phase6_cpu.py -v          # 12 — CPU Performance
python -m pytest tests/test_phase6_gpu_runner.py -v   # 8  — GPU Performance
```

---

## Physics Model

| Subsystem | Model | Key Physics |
|---|---|---|
| Pendulum | Lagrangian (θ,φ) + RK4 | `L = T − V`, singularity guard at θ=0 |
| Emission | Torricelli `v=√(2gh)` | g_eff clamped to prevent NaN |
| Drag | Analytic `v/(1+k·\|v\|·dt)` | Unconditionally stable at any dt |
| Turbulence | Pre-generated 3D noise | Bit-identical on all platforms |
| CCD | Ray-plane intersection | Catches tunnelling particles |
| Splat | Pasandideh-Fard β_max | `We`, `Re` → ellipse diameter |
| Mask | Raised-cosine ellipse | `mask.sum()==1.0` guaranteed |
| Colour | Kubelka-Munk | Volume-weighted K/S, BARE/GLAZE/OPAQUE modes |
| Drying | Proportional rate | wet→dry, substrate absorption |
| Dripping | Height-field gravity | Only when Wet > holding_capacity |

---

## Extensions

### Add a custom pigment

```python
from color.paint_material import PaintMaterial
import numpy as np

viridian = PaintMaterial(
    name="Viridian Green",
    K_rgb=np.array([1.5, 0.2, 1.8]),
    S_rgb=np.array([0.8, 3.5, 0.6]),
)
ctx.pigment = viridian
```

### Add a custom material

```python
from canvas.canvas import CanvasMaterial

silk = CanvasMaterial(
    name="Silk", K_critical=8000,
    holding_capacity=3e-7, absorption_rate=0.05,
)
```

### Capture frames to array

```python
frames = []
def capture(rs):
    frames.append(bridge.extract_canvas_texture(rs).copy())

loop = MainLoop(cfg, on_frame=capture)
loop.run_for(30.0)
# frames is now a list of (H,W,3) uint8 arrays — save as video
```

---

## Final Test Count

```
209 / 209 passed  ✅
Phases 1–6 complete · 6 packages · 20+ modules
```
