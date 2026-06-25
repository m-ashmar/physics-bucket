"""
color/__init__.py
=================
Color subsystem — Phase 4 Kubelka-Munk components.
"""
from color.paint_material import PaintMaterial, PigmentLibrary
from color.kubelka_munk import KubelkaMunk, KMLayerSelector, KMLayerMode, V_OPAQUE_THRESHOLD
from color.pigment_mixer import PigmentMixer, ColorCanvas

__all__ = [
    "PaintMaterial", "PigmentLibrary",
    "KubelkaMunk", "KMLayerSelector", "KMLayerMode", "V_OPAQUE_THRESHOLD",
    "PigmentMixer", "ColorCanvas",
]
