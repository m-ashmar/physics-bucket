"""
perf/__init__.py
================
Performance optimization package — Phase 6 milestones.

Note: milestone_6b (Numba) and milestone_6c (Taichi) are NOT imported here
at the module level to prevent an LLVM symbol collision (abort trap) on macOS
when both are installed. They must be imported dynamically based on the 
chosen SimulationConfig.backend.
"""
from perf.milestone_6a import Benchmark6A

__all__ = [
    "Benchmark6A",
]
