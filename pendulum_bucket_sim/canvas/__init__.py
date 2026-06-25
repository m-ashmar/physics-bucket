"""
canvas/__init__.py
==================
Canvas subsystem — Phase 3 components.

Exports:
    Canvas           — 2D paint accumulation grid
    CanvasMaterial   — substrate property configs
    DryingCycle      — wet→dry transition per frame
    DrippingModel    — height-field gravity drip
    EllipseMaskGenerator — normalized splat masks
    SplatProcessor   — impact physics → geometry
    SecondaryDropletEmitter — satellite generation
"""

from canvas.canvas import Canvas, CanvasMaterial
from canvas.drying import DryingCycle
from canvas.dripping import DrippingModel
from canvas.mask import EllipseMaskGenerator
from canvas.splat import SplatProcessor
from canvas.satellites import SecondaryDropletEmitter

__all__ = [
    "Canvas",
    "CanvasMaterial",
    "DryingCycle",
    "DrippingModel",
    "EllipseMaskGenerator",
    "SplatProcessor",
    "SecondaryDropletEmitter",
]
