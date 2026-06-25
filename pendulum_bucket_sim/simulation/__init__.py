"""
simulation/__init__.py
======================
Simulation integration package — Phase 5 components.
"""
from simulation.sim_config import SimulationConfig
from simulation.sim_context import SimulationContext
from simulation.main_loop import MainLoop, RenderBridge

__all__ = ["SimulationConfig", "SimulationContext", "MainLoop", "RenderBridge"]
