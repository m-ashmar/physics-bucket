import time
import numpy as np
from simulation.sim_config import SimulationConfig
from simulation.sim_context import SimulationContext
from canvas.drying import DryingCycle
from color.pigment_mixer import PigmentMixer
import cProfile
import pstats
from io import StringIO

def profile_frame():
    config = SimulationConfig(canvas_width_px=2048, canvas_height_px=2048)
    sim = SimulationContext(config)
    
    # Let's drop some paint so it actually does something
    sim.paint_volume.drain_by_mass(0.1) # fake some draining
    # just run a few steps to let it emit
    sim.step(0.016)
    sim.step(0.016)
    
    # now let's profile step()
    pr = cProfile.Profile()
    pr.enable()
    for _ in range(5):
        sim.step(0.016)
        state = sim.get_render_state()
    pr.disable()
    
    s = StringIO()
    sortby = 'tottime'
    ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
    ps.print_stats(20)
    print("=== 2048x2048 Profiling ===")
    print(s.getvalue())

def test_resolutions():
    for res in [512, 1024, 2048]:
        config = SimulationConfig(canvas_width_px=res, canvas_height_px=res)
        sim = SimulationContext(config)
        
        # prime it
        sim.step(0.016)
        
        start = time.perf_counter()
        for _ in range(10):
            sim.step(0.016)
            sim.get_render_state()
        end = time.perf_counter()
        
        print(f"Resolution {res}x{res}: {(end-start)/10 * 1000:.2f} ms / frame")

if __name__ == "__main__":
    profile_frame()
    test_resolutions()
