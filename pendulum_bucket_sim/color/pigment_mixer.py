"""
color/pigment_mixer.py
======================
PigmentMixer — volume-weighted K/S accumulation and canvas colour update.

Mixing Model (Subtractive, Kubelka-Munk)
-----------------------------------------
When two paint volumes mix, their K and S coefficients combine linearly
weighted by volume:

    K_mix = (K1·V1 + K2·V2) / (V1 + V2)
    S_mix = (S1·V1 + S2·V2) / (V1 + V2)

This is the standard K-M wet-mixing rule. It correctly predicts:
    - Blue + Yellow → Green  (subtractive overlap kills R)
    - Red + Blue   → Purple  (subtractive overlap kills G)
    - Complementary colours → desaturated/muddy

Canvas Extension (Phase 4)
---------------------------
The canvas gains two additional (H, W, 3) float32 arrays:
    K_mix[H, W, 3]  — accumulated absorption coefficient per pixel
    S_mix[H, W, 3]  — accumulated scattering coefficient per pixel

These are updated by PigmentMixer.deposit() each time a splat lands.
The rendered colour for each pixel is then computed by:
    1. KMLayerSelector.classify_pixels(Wet_Volume) → mode masks
    2. BARE pixels   → substrate_reflectance
    3. OPAQUE pixels → KubelkaMunk.reflectance(K_mix, S_mix)
    4. GLAZE pixels  → KubelkaMunk.reflectance_finite(K_mix, S_mix, X, R_dry_base)

All operations are vectorised — zero Python pixel loops.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from color.paint_material import PaintMaterial
from color.kubelka_munk import KubelkaMunk, KMLayerSelector, V_OPAQUE_THRESHOLD
from canvas.canvas import Canvas


# ---------------------------------------------------------------------------
# ColorCanvas — extends Canvas with K/S pigment buffers
# ---------------------------------------------------------------------------

class ColorCanvas(Canvas):
    """
    Canvas extended with Kubelka-Munk pigment accumulation buffers.

    Adds to Canvas:
        K_mix  (H, W, 3) float32  — accumulated absorption coefficient
        S_mix  (H, W, 3) float32  — accumulated scattering coefficient

    The inherited Color_RGB array is overwritten each frame by PigmentMixer
    using the K-M formulas rather than being set directly.

    Args:
        All Canvas args, plus:
        v_opaque_threshold:    Volume (m³/pixel) above which OPAQUE mode used.
        substrate_reflectance: (3,) bare canvas reflectance (default warm white).
    """

    def __init__(
        self,
        *args,
        v_opaque_threshold: float = V_OPAQUE_THRESHOLD,
        substrate_reflectance: Optional[np.ndarray] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)

        # Pigment coefficient buffers — initialised to white (K≈0, S≈1)
        self.K_mix = np.zeros((self.H, self.W, 3), dtype=np.float32)
        self.S_mix = np.ones((self.H, self.W, 3),  dtype=np.float32)

        self.km = KubelkaMunk()
        self.selector = KMLayerSelector(
            v_opaque_threshold=v_opaque_threshold,
            substrate_reflectance=substrate_reflectance,
        )

    def reset(self) -> None:
        """Reset canvas and pigment buffers."""
        super().reset()
        self.K_mix[:] = 0.0
        self.S_mix[:] = 1.0


# ---------------------------------------------------------------------------
# PigmentMixer
# ---------------------------------------------------------------------------

class PigmentMixer:
    """
    Handles volume-weighted K/S mixing and canvas colour computation.

    Usage:
        mixer = PigmentMixer(color_canvas)

        # Each time a splat lands:
        mixer.deposit(mask, row0, col0, volume, material)

        # Each frame, update the display colour:
        mixer.compute_color()   # → updates canvas.Color_RGB in-place
    """

    def __init__(self, canvas: ColorCanvas) -> None:
        if not isinstance(canvas, ColorCanvas):
            raise TypeError("PigmentMixer requires a ColorCanvas instance.")
        self.canvas = canvas

    # ------------------------------------------------------------------
    # Deposit: volume-weighted K/S mixing
    # ------------------------------------------------------------------

    def deposit(
        self,
        mask: np.ndarray,
        row0: int,
        col0: int,
        volume: float,
        material: PaintMaterial,
    ) -> None:
        """
        Deposit a paint splat and update the K_mix/S_mix buffers.

        The volume is first deposited into Wet_Volume by the parent Canvas.
        Then K_mix and S_mix are updated with volume-weighted averaging.

        Args:
            mask:     (mH, mW) normalised float32 splat mask (sum ≈ 1.0).
            row0:     Top-left row of the mask bounding box.
            col0:     Top-left col of the mask bounding box.
            volume:   Total paint volume (m³) of this splat.
            material: PaintMaterial providing K_rgb and S_rgb.
        """
        c = self.canvas
        mH, mW = mask.shape

        # Canvas-clipped bounding box
        r_start = max(0, row0)
        r_end   = min(c.H, row0 + mH)
        c_start = max(0, col0)
        c_end   = min(c.W, col0 + mW)

        if r_start >= r_end or c_start >= c_end:
            return

        # Local mask slice
        mr_s = r_start - row0; mr_e = r_end - row0
        mc_s = c_start - col0; mc_e = c_end - col0
        mask_clip = mask[mr_s:mr_e, mc_s:mc_e]   # (pH, pW)
        clip_sum = float(mask_clip.sum())
        if clip_sum < 1e-12:
            return
        mask_norm = mask_clip / clip_sum          # Renormalise clipped mask

        # Volume per pixel from this splat: shape (pH, pW)
        vol_pp = mask_norm * volume               # (pH, pW)

        # Current wet volume in the affected region: (pH, pW)
        wet_old = c.Wet_Volume[r_start:r_end, c_start:c_end].astype(np.float64)

        # New wet volume after deposit (what Canvas.deposit will set)
        wet_new = wet_old + vol_pp               # (pH, pW)

        # Volume-weighted K/S update
        # K_mix_new = (K_old * wet_old + K_new * vol_pp) / wet_new
        K_in = material.K_rgb.astype(np.float64)   # (3,)
        S_in = material.S_rgb.astype(np.float64)   # (3,)

        K_old = c.K_mix[r_start:r_end, c_start:c_end].astype(np.float64)  # (pH,pW,3)
        S_old = c.S_mix[r_start:r_end, c_start:c_end].astype(np.float64)

        # wet_old and vol_pp are (pH,pW); expand to (pH,pW,1) for broadcast
        wet_old_3 = wet_old[..., np.newaxis]         # (pH,pW,1)
        vol_pp_3  = vol_pp[...,  np.newaxis]         # (pH,pW,1)
        wet_new_3 = wet_new[..., np.newaxis]         # (pH,pW,1)

        K_new_mix = (K_old * wet_old_3 + K_in * vol_pp_3) / np.maximum(wet_new_3, 1e-20)
        S_new_mix = (S_old * wet_old_3 + S_in * vol_pp_3) / np.maximum(wet_new_3, 1e-20)

        c.K_mix[r_start:r_end, c_start:c_end] = K_new_mix.astype(np.float32)
        c.S_mix[r_start:r_end, c_start:c_end] = S_new_mix.astype(np.float32)

        # Deposit volume into the Wet_Volume array (parent Canvas method)
        c.deposit(mask_norm.astype(np.float32), r_start, c_start, volume)

    # ------------------------------------------------------------------
    # compute_color: full vectorised canvas colour update
    # ------------------------------------------------------------------

    def compute_color(self) -> np.ndarray:
        """
        Compute the display colour for every pixel using K-M formulas.

        All operations are vectorised NumPy — zero Python pixel loops.

        Steps:
            1. Classify all pixels: BARE / GLAZE / OPAQUE
            2. BARE   → substrate_reflectance
            3. OPAQUE → KubelkaMunk.reflectance(K_mix, S_mix)
            4. GLAZE  → KubelkaMunk.reflectance_finite(K_mix, S_mix, X, R_base)
                        where X = Wet_Volume (normalised layer thickness)
                        R_base = KubelkaMunk.reflectance(K_mix[dry], S_mix[dry])
                        (approximated by Dry reflectance from K_mix, S_mix)

        Updates canvas.Color_RGB in-place.

        Returns:
            (H, W, 3) float32 display colour.
        """
        c = self.canvas
        K = c.K_mix.astype(np.float64)   # (H, W, 3)
        S = c.S_mix.astype(np.float64)   # (H, W, 3)

        bare_mask, glaze_mask, opaque_mask = c.selector.classify_pixels(c.Wet_Volume)

        # Initialise output to substrate colour
        substrate = c.selector.substrate_reflectance   # (3,)
        color_out = np.ones((c.H, c.W, 3), dtype=np.float64) * substrate

        # ── OPAQUE pixels ───────────────────────────────────────────────
        if np.any(opaque_mask):
            R_opaque = KubelkaMunk.reflectance(K, S)    # (H, W, 3)
            color_out[opaque_mask] = R_opaque[opaque_mask]

        # ── GLAZE pixels ────────────────────────────────────────────────
        if np.any(glaze_mask):
            # Layer thickness proxy: Wet_Volume per pixel (m³)
            X = c.Wet_Volume.astype(np.float64)[..., np.newaxis]   # (H, W, 1)
            # Base is the dry reflectance (approximated by K/S of accumulated mix)
            R_base = KubelkaMunk.reflectance(K, S)      # (H, W, 3)
            R_glaze = KubelkaMunk.reflectance_finite(K, S, X, R_base)
            color_out[glaze_mask] = R_glaze[glaze_mask]

        # ── BARE pixels ─────────────────────────────────────────────────
        # Already set to substrate above.

        c.Color_RGB[:] = np.clip(color_out, 0.0, 1.0).astype(np.float32)
        return c.Color_RGB

    # ------------------------------------------------------------------
    # Convenience: apply splat end-to-end (deposit + color update)
    # ------------------------------------------------------------------

    def apply_splat(
        self,
        mask: np.ndarray,
        row0: int,
        col0: int,
        volume: float,
        material: PaintMaterial,
    ) -> None:
        """Deposit pigment and immediately update the pixel colour."""
        self.deposit(mask, row0, col0, volume, material)
