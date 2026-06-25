"""
perf/__init__.py
================
Performance optimization package — Phase 6 milestones.
"""
from perf.milestone_6a import Benchmark6A
from perf.milestone_6b import (
    NUMBA_AVAILABLE,
    integrate_analytic_jit,
    drying_step_jit,
    install_jit_kernels,
    Benchmark6B,
)
from perf.milestone_6c import (
    TAICHI_AVAILABLE,
    TileBinnedRasterizer,
    TaichiTileBinnedRasterizer,
    SplatParams,
    Benchmark6C,
)

__all__ = [
    "Benchmark6A",
    "NUMBA_AVAILABLE", "integrate_analytic_jit", "drying_step_jit",
    "install_jit_kernels", "Benchmark6B",
    "TAICHI_AVAILABLE", "TileBinnedRasterizer", "TaichiTileBinnedRasterizer",
    "SplatParams", "Benchmark6C",
]
