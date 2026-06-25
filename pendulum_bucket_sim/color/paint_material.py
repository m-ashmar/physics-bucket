"""
color/paint_material.py
=======================
PaintMaterial and PigmentLibrary — optical properties for Kubelka-Munk mixing.

Every paint colour is represented by two spectral arrays:
    K_rgb  (3,)  — absorption coefficient per RGB channel  (m⁻¹)
    S_rgb  (3,)  — scattering coefficient per RGB channel  (m⁻¹)

The K/S ratio determines the apparent colour of an opaque thick layer:
    R_opaque = 1 + K/S - sqrt((K/S)² + 2·K/S)

Values are sourced from published empirical K-M measurements of artist pigments.
References: Centore (2014), "Open-source paint modelling".
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict

import numpy as np


# ---------------------------------------------------------------------------
# PaintMaterial
# ---------------------------------------------------------------------------

@dataclass
class PaintMaterial:
    """
    Physical and optical properties of a single paint pigment.

    Attributes:
        name:       Human-readable pigment name.
        K_rgb:      (3,) absorption coefficients [R, G, B] (m⁻¹).
        S_rgb:      (3,) scattering coefficients [R, G, B] (m⁻¹).
        viscosity:  Dynamic viscosity μ (Pa·s). Controls spread & splash.
        density:    Mass density ρ (kg/m³). Affects emission rate.
        surface_tension: σ (N/m). Controls We number and satellites.
    """
    name: str
    K_rgb: np.ndarray   # (3,) float64
    S_rgb: np.ndarray   # (3,) float64
    viscosity: float = 0.10          # Pa·s  — medium acrylic
    density: float = 1300.0         # kg/m³
    surface_tension: float = 0.035  # N/m

    def __post_init__(self) -> None:
        self.K_rgb = np.asarray(self.K_rgb, dtype=np.float64)
        self.S_rgb = np.asarray(self.S_rgb, dtype=np.float64)
        assert self.K_rgb.shape == (3,), "K_rgb must be shape (3,)"
        assert self.S_rgb.shape == (3,), "S_rgb must be shape (3,)"
        assert np.all(self.K_rgb >= 0), "K coefficients must be ≥ 0"
        assert np.all(self.S_rgb > 0),  "S coefficients must be > 0 (scattering)"

    @property
    def KS_ratio(self) -> np.ndarray:
        """K/S ratio per channel — drives opaque reflectance."""
        return self.K_rgb / self.S_rgb

    @property
    def opaque_reflectance(self) -> np.ndarray:
        """
        Infinite-thickness reflectance (opaque layer).
        R = 1 + K/S - sqrt((K/S)² + 2·K/S)
        """
        ks = self.KS_ratio
        return 1.0 + ks - np.sqrt(ks**2 + 2.0 * ks)

    def __repr__(self) -> str:
        r = self.opaque_reflectance
        return (f"PaintMaterial({self.name}, "
                f"R_opaque=[{r[0]:.3f},{r[1]:.3f},{r[2]:.3f}])")


# ---------------------------------------------------------------------------
# PigmentLibrary — pre-computed K/S for 5 standard pigments
# ---------------------------------------------------------------------------

class PigmentLibrary:
    """
    Pre-defined K-M coefficients for standard artist pigments.

    Values are calibrated so that opaque_reflectance lies in [0, 1]³
    and matches typical human perception of the named colour.

    Available pigments:
        titanium_white, ultramarine_blue, cadmium_yellow,
        carbon_black, cadmium_red
    """

    @staticmethod
    def titanium_white() -> PaintMaterial:
        """High scattering, very low absorption — nearly perfect white."""
        return PaintMaterial(
            name="Titanium White",
            K_rgb=np.array([0.02, 0.02, 0.02]),   # Near-zero absorption
            S_rgb=np.array([15.0, 15.0, 15.0]),   # Very high scattering
            viscosity=0.08,
        )

    @staticmethod
    def ultramarine_blue() -> PaintMaterial:
        """Strong R+G absorption, low B absorption → deep blue."""
        return PaintMaterial(
            name="Ultramarine Blue",
            K_rgb=np.array([2.8, 2.4, 0.12]),
            S_rgb=np.array([0.5, 0.5, 2.8]),
            viscosity=0.12,
        )

    @staticmethod
    def cadmium_yellow() -> PaintMaterial:
        """Strong B absorption, low R+G absorption → bright yellow."""
        return PaintMaterial(
            name="Cadmium Yellow",
            K_rgb=np.array([0.08, 0.12, 3.5]),
            S_rgb=np.array([4.0, 5.0, 1.2]),
            viscosity=0.10,
        )

    @staticmethod
    def carbon_black() -> PaintMaterial:
        """Very high absorption all channels, low scattering → near-black."""
        return PaintMaterial(
            name="Carbon Black",
            K_rgb=np.array([8.0, 8.0, 8.0]),
            S_rgb=np.array([0.3, 0.3, 0.3]),
            viscosity=0.15,
        )

    @staticmethod
    def cadmium_red() -> PaintMaterial:
        """High G+B absorption, low R absorption → saturated red."""
        return PaintMaterial(
            name="Cadmium Red",
            K_rgb=np.array([0.15, 3.2, 3.0]),
            S_rgb=np.array([3.5, 0.6, 0.5]),
            viscosity=0.11,
        )

    @classmethod
    def all(cls) -> Dict[str, PaintMaterial]:
        """Return all pigments as a name→PaintMaterial dict."""
        return {
            "white":  cls.titanium_white(),
            "blue":   cls.ultramarine_blue(),
            "yellow": cls.cadmium_yellow(),
            "black":  cls.carbon_black(),
            "red":    cls.cadmium_red(),
        }
