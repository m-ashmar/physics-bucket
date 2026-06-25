"""
run_app.py
==========
Interactive Real-Time Simulation Viewer using VisPy.

This is the primary entrypoint for the Pendulum Paint Bucket Simulation.
It links the physics `MainLoop` with a hardware-accelerated OpenGL 3D viewer.
"""
import sys
import numpy as np
try:
    from vispy import scene, app
except ImportError:
    print("VisPy is required to run the real-time viewer. Install with: pip install vispy")
    sys.exit(1)

from simulation.sim_config import SimulationConfig
from simulation.main_loop import MainLoop, RenderBridge

# ---------------------------------------------------------------------------
# 1. Initialize Simulation
# ---------------------------------------------------------------------------
from utils.logger import setup_logger
logger = setup_logger("run_app")

import argparse

parser = argparse.ArgumentParser(description="Pendulum Paint Bucket Simulation")
parser.add_argument("--gpu", action="store_true", help="Run with the Taichi GPU backend")
args = parser.parse_args()

backend = "gpu" if args.gpu else "cpu"
logger.info(f"Initializing Physics Engine (Backend: {backend.upper()})...")

cfg = SimulationConfig(backend=backend, noise_amplitude=0.5, dt=0.005)
loop = MainLoop(cfg)

if backend == "gpu":
    # Hook up the Taichi rasterizer for GPU mode
    from perf.milestone_6c import TaichiTileBinnedRasterizer
    rasterizer = TaichiTileBinnedRasterizer(loop.context.canvas, tile_size=32)
    # The actual Taichi kernels are pending, so we don't assign loop.context.rasterizer
    # This forces sim_context to use the much faster NumPy PigmentMixer.deposit fallback
    print("Taichi initialized but kernels pending. Using fast NumPy fallback for 60 FPS.")

bridge = RenderBridge(cfg.canvas_width_px, cfg.canvas_height_px)

# ---------------------------------------------------------------------------
# 2. Setup VisPy 3D Scene
# ---------------------------------------------------------------------------
canvas = scene.SceneCanvas(
    keys='interactive', 
    title='Pendulum Paint Bucket Simulation',
    show=True, 
    size=(1024, 768),
    bgcolor='black'
)

# 3D Turntable view
view = canvas.central_widget.add_view()
view.camera = scene.TurntableCamera(
    elevation=20, 
    azimuth=30, 
    distance=3.5, 
    center=(0, -1, 0)
)

# --- Controllers Logging ---
@canvas.events.mouse_press.connect
def on_mouse_press(event):
    logger.debug(f"[CONTROLLER] Mouse pressed at {event.pos} with button {event.button}")

@canvas.events.mouse_release.connect
def on_mouse_release(event):
    logger.debug(f"[CONTROLLER] Mouse released at {event.pos}")

@canvas.events.key_press.connect
def on_key_press(event):
    logger.info(f"[CONTROLLER] Key pressed: {event.key.name}")
    if event.key.name == 'Escape':
        logger.info("Escape key pressed. Exiting...")
        app.quit()
        
@canvas.events.close.connect
def on_close(event):
    logger.info("Canvas window closed by user.")

# --- Visuals ---

# A) Canvas plane (Image drawn in 3D space)
# VisPy Image visual is 2D, but we can put it in 3D with a transform
# Canvas size in world units
w_w = cfg.canvas_world_w
w_h = cfg.canvas_world_h
px_w = cfg.canvas_width_px
px_h = cfg.canvas_height_px

image_visual = scene.visuals.Image(
    np.zeros((px_h, px_w, 3), dtype=np.uint8), 
    parent=view.scene, 
    method='subdivide'
)
# The image is by default in the XY plane. 
# Our world has Y as UP, and X,Z as horizontal. 
# We need to rotate the image so it lies flat on the XZ plane at Y = canvas_y.
transform = scene.transforms.MatrixTransform()
# 1. Scale pixels to world size
transform.scale((w_w / px_w, w_h / px_h, 1.0))
# 2. Translate so center of image is at origin
transform.translate((-w_w / 2, -w_h / 2, 0))
# 3. Rotate 90 degrees around X to lie flat on XZ plane
transform.rotate(90, (1, 0, 0))
# 4. Translate down to canvas Y position
transform.translate((0, cfg.canvas_y, 0))
image_visual.transform = transform

# B) Particle Cloud
scatter = scene.visuals.Markers(parent=view.scene, spherical=True)

# C) Pendulum Wire & Bucket
line = scene.visuals.Line(parent=view.scene, width=2.0)
bucket_vis = scene.visuals.Sphere(radius=0.15, color=(0.8, 0.8, 0.8, 1.0), parent=view.scene)

# D) HUD Text
text = scene.visuals.Text(
    text='', 
    parent=canvas.scene, 
    color='white', 
    anchor_x='left', 
    anchor_y='top', 
    pos=(20, 20),
    font_size=12
)

# ---------------------------------------------------------------------------
# 3. Main Loop Callback
# ---------------------------------------------------------------------------
def on_timer(event):
    import time
    t_start = time.perf_counter()
    # Advance physics by real elapsed time
    rs = loop.tick()
    
    # 1. Update Canvas Texture (Throttled via color_update_hz)
    if rs.get('color_updated', True):
        tex = bridge.extract_canvas_texture(rs)
        image_visual.set_data(tex)
    
    # 2. Update Particles
    cloud = bridge.extract_particle_cloud(rs)
    pos = cloud['positions']
    colors = cloud['colors']
    if len(pos) > 0:
        scatter.set_data(
            pos=pos, 
            edge_color=None, 
            face_color=colors, 
            size=8,
            edge_width=0
        )
    else:
        scatter.set_data(pos=np.empty((0,3)), face_color=np.empty((0,4)))
        
    # 3. Update Pendulum Wire & Bucket
    wire = bridge.extract_pendulum_wire(rs)  # (2, 3) array: [pivot, bucket]
    line.set_data(pos=wire, color=(0.8, 0.8, 0.8, 1.0))
    
    bucket_vis.transform = scene.transforms.MatrixTransform()
    bucket_vis.transform.translate(wire[1])
    
    # 4. Update HUD
    hud_str = bridge.extract_hud_text(rs)
    hud_str += f"\nFPS: {loop.fps:.1f}\nBackend: {cfg.backend.upper()}"
    text.text = hud_str
    
    t_end = time.perf_counter()
    render_ms = (t_end - t_start) * 1000
    if render_ms > 20:
        logger.debug(f"Slow render: {render_ms:.1f}ms (Extract textures and geometry)")

# ---------------------------------------------------------------------------
# 4. Start Event Loop
# ---------------------------------------------------------------------------
logger.info("Starting real-time 3D renderer and event loop...")
timer = app.Timer(interval='auto', connect=on_timer, start=True)

if __name__ == '__main__':
    try:
        app.run()
    finally:
        logger.info("Simulation shut down successfully.")
