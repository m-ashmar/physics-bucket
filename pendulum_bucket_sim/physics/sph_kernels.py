"""
physics/sph_kernels.py
======================
Pure mathematical SPH smoothing kernels.

Reference: Müller, Charypar & Gross (2003) — "Particle-Based Fluid Simulation
for Interactive Applications", SCA '03.

All kernel functions are implemented as standalone pure functions that take
pre-computed scalar distances and normalisation coefficients.  This design
enables:
  - Easy unit testing of the mathematics in isolation.
  - Direct @njit wrapping in Phase 7 (no class overhead, no Python objects).
  - Reuse across density and force passes without object instantiation.

Notation
--------
  r      — scalar distance between particles i and j:  r = |rᵢ − rⱼ|
  r_vec  — vector rᵢ − rⱼ  (shape (3,))
  h      — smoothing length (support radius)
  W      — kernel value (scalar)
  ∇W     — kernel gradient (vector, shape (3,))
  ∇²W    — kernel Laplacian (scalar)

Kernels implemented
-------------------
  1. Poly6       — W_poly6    — used for density estimation.
                   Smooth at r=0, NOT for pressure (gradient→0 there).
  2. Spiky       — ∇W_spiky   — gradient used for pressure forces.
                   Non-zero gradient as r→0 prevents particle clumping.
  3. Viscosity   — ∇²W_visc   — Laplacian used for viscosity forces.
                   Positive Laplacian guarantees physically correct diffusion.

Pre-computed Coefficients (call `kernel_coefficients(h)` once per h change):
  poly6_coeff   = 315 / (64π h⁹)
  spiky_coeff   = -45 / (π h⁶)     (negative absorbed into formula)
  visc_coeff    = 45 / (π h⁶)
"""

from __future__ import annotations

import math
from typing import NamedTuple

import numpy as np


# ---------------------------------------------------------------------------
# Coefficient Cache
# ---------------------------------------------------------------------------

class KernelCoefficients(NamedTuple):
    """
    Pre-computed, h-dependent normalisation constants.
    Computing these once per smoothing-length change avoids repeated
    expensive divisions and powers inside the inner SPH loop.
    """
    h: float          # smoothing length (m)
    h_sq: float       # h²
    poly6: float      # 315 / (64π h⁹)
    spiky: float      # 45  / (π h⁶)   — note: sign applied in gradient formula
    viscosity: float  # 45  / (π h⁶)


def kernel_coefficients(h: float) -> KernelCoefficients:
    """
    Compute and return all kernel normalisation coefficients for a given h.

    Call once whenever the smoothing length changes (typically once at startup).

    Args:
        h: Smoothing length / support radius (metres).  Must be > 0.

    Returns:
        KernelCoefficients namedtuple.
    """
    if h <= 0.0:
        raise ValueError(f"Smoothing length h must be positive, got {h}.")

    h2 = h * h
    h6 = h2 * h2 * h2
    h9 = h6 * h2 * h

    poly6     = 315.0 / (64.0 * math.pi * h9)
    spiky     = 45.0  / (math.pi * h6)   # sign applied in gradient
    viscosity = 45.0  / (math.pi * h6)

    return KernelCoefficients(
        h=h, h_sq=h2,
        poly6=poly6,
        spiky=spiky,
        viscosity=viscosity,
    )


# ---------------------------------------------------------------------------
# 1. Poly6 Kernel  —  Density estimation
# ---------------------------------------------------------------------------

def W_poly6(r_sq: float, coeff: KernelCoefficients) -> float:
    """
    Poly6 smoothing kernel value.

    Mathematical form:
        W_poly6(r, h) = (315 / 64πh⁹) · (h² − r²)³    if r ≤ h
                        0                                otherwise

    Takes r² directly to avoid a redundant sqrt (r is never needed alone
    for density accumulation — only r² is compared against h²).

    Args:
        r_sq:   Squared distance |rᵢ − rⱼ|² (metres²).
        coeff:  Pre-computed kernel coefficients.

    Returns:
        Scalar kernel weight W ≥ 0.
    """
    if r_sq > coeff.h_sq:
        return 0.0
    diff = coeff.h_sq - r_sq          # (h² − r²), always ≥ 0 inside support
    return coeff.poly6 * diff * diff * diff


def W_poly6_vec(r_sq_array: np.ndarray, coeff: KernelCoefficients) -> np.ndarray:
    """
    Vectorised Poly6 kernel for a batch of squared distances.

    Args:
        r_sq_array:  (N,) float64 array of squared distances.
        coeff:       Pre-computed kernel coefficients.

    Returns:
        (N,) float64 array of kernel weights.
    """
    inside = r_sq_array <= coeff.h_sq
    diff = np.where(inside, coeff.h_sq - r_sq_array, 0.0)
    return coeff.poly6 * diff ** 3


# ---------------------------------------------------------------------------
# 2. Spiky Kernel Gradient  —  Pressure forces
# ---------------------------------------------------------------------------

def grad_W_spiky(
    r_vec: np.ndarray,
    r: float,
    coeff: KernelCoefficients,
) -> np.ndarray:
    """
    Gradient of the Spiky kernel.

    Mathematical form:
        ∇W_spiky(r, h) = −(45 / πh⁶) · (h − r)² · r̂    if 0 < r ≤ h
                          0                               otherwise

    The negative sign means the gradient always points FROM particle j
    TOWARD particle i (repulsion direction for pressure forces).

    Key design property: Unlike Poly6, |∇W_spiky| → 45/(πh⁶) · h² as r→0.
    This non-zero gradient at small separations prevents particle clumping
    (the "tensile instability" of using Poly6 for pressure).

    Args:
        r_vec:  Vector rᵢ − rⱼ, shape (3,).
        r:      Scalar distance |r_vec|.
        coeff:  Pre-computed kernel coefficients.

    Returns:
        (3,) gradient vector ∇W.  Zero vector if r == 0 or r > h.
    """
    if r < 1e-12 or r > coeff.h:
        return np.zeros(3, dtype=np.float64)

    h_minus_r = coeff.h - r
    magnitude = coeff.spiky * h_minus_r * h_minus_r   # 45/πh⁶ · (h−r)²
    r_hat = r_vec / r                                  # unit vector r̂

    # Negative sign: gradient points from j toward i
    return -magnitude * r_hat


def grad_W_spiky_batch(
    r_vecs: np.ndarray,
    rs: np.ndarray,
    coeff: KernelCoefficients,
) -> np.ndarray:
    """
    Vectorised Spiky gradient for a batch of neighbor vectors.

    Args:
        r_vecs:  (N, 3) array of rᵢ − rⱼ vectors.
        rs:      (N,)   array of scalar distances |rᵢ − rⱼ|.
        coeff:   Pre-computed kernel coefficients.

    Returns:
        (N, 3) array of gradient vectors.
    """
    inside = (rs > 1e-12) & (rs <= coeff.h)      # (N,) bool
    h_minus_r = np.where(inside, coeff.h - rs, 0.0)
    magnitude = coeff.spiky * h_minus_r ** 2       # (N,)

    # Safe normalise — avoid division by zero at r≈0
    safe_r = np.where(rs > 1e-12, rs, 1.0)
    r_hat = r_vecs / safe_r[:, np.newaxis]         # (N, 3)

    return -magnitude[:, np.newaxis] * r_hat        # (N, 3)


# ---------------------------------------------------------------------------
# 3. Viscosity Kernel Laplacian  —  Viscosity forces
# ---------------------------------------------------------------------------

def lap_W_viscosity(r: float, coeff: KernelCoefficients) -> float:
    """
    Laplacian of the viscosity kernel.

    Mathematical form:
        ∇²W_viscosity(r, h) = (45 / πh⁶) · (h − r)    if r ≤ h
                               0                         otherwise

    This Laplacian is always ≥ 0 inside the support, which is essential:
    a positive Laplacian guarantees that the viscosity force correctly
    diffuses velocities toward the mean (acts as a physical damper).

    Args:
        r:      Scalar distance |rᵢ − rⱼ| (metres).
        coeff:  Pre-computed kernel coefficients.

    Returns:
        Scalar Laplacian value ≥ 0.
    """
    if r > coeff.h:
        return 0.0
    return coeff.viscosity * (coeff.h - r)


def lap_W_viscosity_vec(rs: np.ndarray, coeff: KernelCoefficients) -> np.ndarray:
    """
    Vectorised viscosity Laplacian for a batch of distances.

    Args:
        rs:     (N,) array of scalar distances.
        coeff:  Pre-computed kernel coefficients.

    Returns:
        (N,) array of Laplacian values.
    """
    inside = rs <= coeff.h
    return np.where(inside, coeff.viscosity * (coeff.h - rs), 0.0)


# ---------------------------------------------------------------------------
# Analytical Normalization Check (for validation)
# ---------------------------------------------------------------------------

def integrate_poly6_numerical(coeff: KernelCoefficients, n_shells: int = 500) -> float:
    """
    Numerically integrate W_poly6 over a sphere of radius h using spherical shells.

    ∫ W(r) dV = ∫₀ʰ W(r) · 4πr² dr  (by spherical symmetry)

    This must equal 1.0 for a correctly normalised kernel.

    Args:
        coeff:    Pre-computed kernel coefficients.
        n_shells: Number of radial integration shells (higher = more accurate).

    Returns:
        Numerical approximation of ∫ W dV.  Should be ≈ 1.0.
    """
    dr = coeff.h / n_shells
    total = 0.0
    for i in range(n_shells):
        r = (i + 0.5) * dr
        r_sq = r * r
        w = W_poly6(r_sq, coeff)
        shell_vol = 4.0 * math.pi * r_sq * dr
        total += w * shell_vol
    return total
