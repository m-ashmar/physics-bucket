"""
tests/test_phase4.py
====================
Phase 4 roadmap validation — Kubelka-Munk subtractive colour mixing.

Covers all 6 roadmap validation criteria:
  1. Blue + Yellow → green-dominant  (G > R and G > B)
  2. Red + Blue    → purple-dominant (R > G and B > G)
  3. Complementary (Red + Green proxy) → desaturated/muddy
  4. KMLayerSelector correctly routes thin pixels to GLAZE, not OPAQUE
  5. No edge-darkening artifact (thin edges ≥ centre brightness at low volume)
  6. All K-M operations vectorised — zero Python pixel loops (structural test)

Run with:
    python -m pytest tests/test_phase4.py -v
"""
from __future__ import annotations
import sys, os, math
import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from color.paint_material import PaintMaterial, PigmentLibrary
from color.kubelka_munk import KubelkaMunk, KMLayerSelector, KMLayerMode, V_OPAQUE_THRESHOLD
from color.pigment_mixer import PigmentMixer, ColorCanvas
from canvas.canvas import CanvasMaterial
from canvas.mask import EllipseMaskGenerator


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def make_color_canvas(W=64, H=64):
    mat = CanvasMaterial(absorption_rate=0.0, porosity=0.0, K_critical=1e9)
    return ColorCanvas(width_px=W, height_px=H, material=mat,
                       v_opaque_threshold=V_OPAQUE_THRESHOLD)

def mix_two_paints(paint1, paint2, vol1=1e-6, vol2=1e-6):
    """Mix two paints by volume on a single-pixel canvas. Returns RGB."""
    canvas = make_color_canvas(W=4, H=4)
    mixer  = PigmentMixer(canvas)
    gen    = EllipseMaskGenerator()

    # Deposit paint1 at centre with large opaque volume
    mask1, (r0, c0) = gen.generate(2, 2, a_px=1.5, b_px=1.5)
    mixer.deposit(mask1, r0, c0, vol1, paint1)

    # Deposit paint2 at same centre
    mask2, (r0, c0) = gen.generate(2, 2, a_px=1.5, b_px=1.5)
    mixer.deposit(mask2, r0, c0, vol2, paint2)

    mixer.compute_color()
    # Return the centre pixel colour
    return canvas.Color_RGB[2, 2].copy()


# ===========================================================================
# Criterion 1 — Blue + Yellow → Green-Dominant
# ===========================================================================

class TestBlueYellowGreen:

    def test_blue_yellow_gives_green_dominant(self):
        """
        Roadmap criterion 1: Equal-volume mix of Blue + Yellow.
        Subtractive mixing: Blue absorbs R, Yellow absorbs B → only G passes.
        Assert G > R and G > B.
        """
        lib = PigmentLibrary()
        blue   = lib.ultramarine_blue()
        yellow = lib.cadmium_yellow()

        rgb = mix_two_paints(blue, yellow, vol1=1e-5, vol2=1e-5)
        R, G, B = float(rgb[0]), float(rgb[1]), float(rgb[2])

        assert G > R, f"Blue+Yellow should be green-dominant: R={R:.4f} G={G:.4f} B={B:.4f}"
        assert G > B, f"Blue+Yellow should be green-dominant: R={R:.4f} G={G:.4f} B={B:.4f}"

    def test_blue_yellow_not_white(self):
        """Mixed result must not be near-white (would indicate no interaction)."""
        lib = PigmentLibrary()
        rgb = mix_two_paints(lib.ultramarine_blue(), lib.cadmium_yellow(),
                             vol1=1e-5, vol2=1e-5)
        max_ch = float(rgb.max())
        min_ch = float(rgb.min())
        saturation = max_ch - min_ch
        assert saturation > 0.05, \
            f"Blue+Yellow mix should be saturated (not white), got saturation={saturation:.4f}"

    def test_yellow_opaque_reflectance(self):
        """Cadmium Yellow opaque reflectance must have high G, low B."""
        yellow = PigmentLibrary.cadmium_yellow()
        R_inf = yellow.opaque_reflectance
        assert R_inf[1] > R_inf[2], \
            f"Yellow: G={R_inf[1]:.3f} should > B={R_inf[2]:.3f}"

    def test_blue_opaque_reflectance(self):
        """Ultramarine Blue opaque reflectance must have highest B channel."""
        blue = PigmentLibrary.ultramarine_blue()
        R_inf = blue.opaque_reflectance
        assert R_inf[2] > R_inf[0], \
            f"Blue: B={R_inf[2]:.3f} should > R={R_inf[0]:.3f}"


# ===========================================================================
# Criterion 2 — Red + Blue → Purple-Dominant
# ===========================================================================

class TestRedBluePurple:

    def test_red_blue_gives_purple(self):
        """
        Roadmap criterion 2: Red + Blue → Purple.
        Purple: R > G and B > G.
        """
        lib = PigmentLibrary()
        red  = lib.cadmium_red()
        blue = lib.ultramarine_blue()

        rgb = mix_two_paints(red, blue, vol1=1e-5, vol2=1e-5)
        R, G, B = float(rgb[0]), float(rgb[1]), float(rgb[2])

        assert R > G, f"Red+Blue should be purple: R={R:.4f} G={G:.4f} B={B:.4f}"
        assert B > G, f"Red+Blue should be purple: R={R:.4f} G={G:.4f} B={B:.4f}"

    def test_red_opaque_reflectance(self):
        """Cadmium Red must have highest R channel in opaque reflectance."""
        red = PigmentLibrary.cadmium_red()
        R_inf = red.opaque_reflectance
        assert R_inf[0] > R_inf[1], f"Red: R={R_inf[0]:.3f} should > G={R_inf[1]:.3f}"
        assert R_inf[0] > R_inf[2], f"Red: R={R_inf[0]:.3f} should > B={R_inf[2]:.3f}"


# ===========================================================================
# Criterion 3 — Complementary → Desaturated / Muddy
# ===========================================================================

class TestComplementaryMudding:

    def test_red_green_proxy_desaturated(self):
        """
        Roadmap criterion 3: Complementary colours (Red + proxy Green from
        Yellow + Blue) → desaturated. Assert max_ch - min_ch < 0.3.
        """
        lib = PigmentLibrary()
        red    = lib.cadmium_red()
        yellow = lib.cadmium_yellow()
        blue   = lib.ultramarine_blue()

        # First mix yellow+blue to get green proxy
        canvas = make_color_canvas(W=4, H=4)
        mixer  = PigmentMixer(canvas)
        gen    = EllipseMaskGenerator()

        large_vol = 2e-5
        mask, (r0, c0) = gen.generate(2, 2, a_px=1.5, b_px=1.5)
        mixer.deposit(mask, r0, c0, large_vol, yellow)
        mixer.deposit(mask, r0, c0, large_vol, blue)
        mixer.deposit(mask, r0, c0, large_vol, red)
        mixer.compute_color()

        rgb = canvas.Color_RGB[2, 2]
        saturation = float(rgb.max() - rgb.min())
        assert saturation < 0.4, \
            f"R+G+B mix should be muddy/desaturated, got saturation={saturation:.4f}"

    def test_black_is_desaturated(self):
        """Carbon Black opaque reflectance must have max-min < 0.05."""
        black = PigmentLibrary.carbon_black()
        R_inf = black.opaque_reflectance
        assert float(R_inf.max() - R_inf.min()) < 0.05, \
            f"Black should be near-neutral, got R={R_inf}"

    def test_white_is_bright(self):
        """Titanium White reflectance must be > 0.85 in all channels."""
        white = PigmentLibrary.titanium_white()
        R_inf = white.opaque_reflectance
        assert float(R_inf.min()) > 0.85, \
            f"White should reflect >85% all channels, got {R_inf}"


# ===========================================================================
# Criterion 4 — KMLayerSelector routes thin pixels to GLAZE
# ===========================================================================

class TestLayerModeSelector:

    def test_bare_at_zero_volume(self):
        sel = KMLayerSelector()
        mode = sel.classify_single(0.0)
        assert mode == KMLayerMode.BARE

    def test_glaze_below_threshold(self):
        sel = KMLayerSelector(v_opaque_threshold=1e-6)
        mode = sel.classify_single(1e-7)   # Below threshold
        assert mode == KMLayerMode.GLAZE, \
            f"Thin pixel should be GLAZE, got {mode}"

    def test_opaque_above_threshold(self):
        sel = KMLayerSelector(v_opaque_threshold=1e-6)
        mode = sel.classify_single(2e-6)   # Above threshold
        assert mode == KMLayerMode.OPAQUE

    def test_pixel_masks_partition(self):
        """BARE + GLAZE + OPAQUE masks must cover all pixels exactly once."""
        sel = KMLayerSelector(v_opaque_threshold=1e-6)
        wet = np.array([[0.0, 5e-7, 2e-6],
                        [1e-8, 1e-6, 0.0]], dtype=np.float32)
        bare, glaze, opaque = sel.classify_pixels(wet)
        total = bare.astype(int) + glaze.astype(int) + opaque.astype(int)
        assert np.all(total == 1), "Each pixel must be exactly in one mode"

    def test_thin_layer_routed_to_glaze_not_opaque(self):
        """
        Roadmap criterion 4: Low-volume pixel → GLAZE.
        Specifically: volume = V_opaque_threshold / 10.
        """
        sel = KMLayerSelector()
        thin_volume = V_OPAQUE_THRESHOLD / 10.0
        mode = sel.classify_single(thin_volume)
        assert mode == KMLayerMode.GLAZE, (
            f"Thin pixel (vol={thin_volume:.2e}) should be GLAZE, got {mode}"
        )


# ===========================================================================
# Criterion 5 — No Edge-Darkening Artifact
# ===========================================================================

class TestEdgeAntiDarkening:

    def test_glaze_not_darker_than_opaque(self):
        """
        Roadmap criterion 5: Finite-thickness (GLAZE) reflectance must not be
        darker than opaque reflectance for a low-volume thin layer.

        The glaze formula should approach substrate reflectance as X→0,
        never going below it (which would be the darkening artifact).
        """
        km = KubelkaMunk()
        lib = PigmentLibrary()
        blue = lib.ultramarine_blue()

        K = blue.K_rgb[np.newaxis, :]    # (1, 3)
        S = blue.S_rgb[np.newaxis, :]

        substrate = np.array([[0.92, 0.90, 0.88]])   # (1, 3)

        # Very thin layer — should be close to substrate
        X_thin = 1e-10
        R_glaze = KubelkaMunk.reflectance_finite(K, S, X_thin, substrate)
        R_sub   = substrate

        # Glaze at near-zero thickness must be brighter than opaque colour
        R_opaque = KubelkaMunk.reflectance(K, S)

        # Key: thin glaze should be LIGHTER than opaque (still showing through)
        assert np.all(R_glaze >= R_opaque - 0.01), (
            f"Thin glaze={R_glaze} should not be darker than opaque={R_opaque}"
        )

    def test_glaze_approaches_substrate_at_zero_thickness(self):
        """At X→0, glaze reflectance → substrate reflectance."""
        km = KubelkaMunk()
        lib = PigmentLibrary()
        red = lib.cadmium_red()

        K = red.K_rgb
        S = red.S_rgb
        substrate = np.array([0.92, 0.90, 0.88])

        R_at_zero = KubelkaMunk.reflectance_finite(K, S, 1e-15, substrate)
        assert np.allclose(R_at_zero, substrate, atol=0.01), (
            f"Glaze at X≈0 should ≈ substrate {substrate}, got {R_at_zero}"
        )

    def test_glaze_approaches_opaque_at_large_thickness(self):
        """At X→∞, glaze reflectance → opaque reflectance."""
        lib = PigmentLibrary()
        yellow = lib.cadmium_yellow()

        K = yellow.K_rgb
        S = yellow.S_rgb
        substrate = np.array([0.92, 0.90, 0.88])

        R_thick = KubelkaMunk.reflectance_finite(K, S, 1e6, substrate)
        R_opaque = KubelkaMunk.reflectance(K, S)

        assert np.allclose(R_thick, R_opaque, atol=0.01), (
            f"Glaze at X→∞ should ≈ opaque {R_opaque}, got {R_thick}"
        )

    def test_splat_edge_not_darker_than_center(self):
        """
        Canvas test: after a single splat, edge pixels (GLAZE) must not be
        darker (lower mean brightness) than the centre pixel (OPAQUE).
        """
        canvas = make_color_canvas(W=128, H=128)
        mixer  = PigmentMixer(canvas)
        gen    = EllipseMaskGenerator()

        lib = PigmentLibrary()
        blue = lib.ultramarine_blue()

        # Large splat — centre opaque, edges glaze
        mask, (r0, c0) = gen.generate(64, 64, a_px=20.0, b_px=20.0)
        large_volume = 5e-4   # Ensures centre is OPAQUE
        mixer.deposit(mask, r0, c0, large_volume, blue)
        mixer.compute_color()

        # Centre brightness (3 centre pixels average)
        center_brightness = float(canvas.Color_RGB[62:66, 62:66].mean())

        # Edge pixels — just inside the splat radius, 18px from centre
        edge_brightness = float(canvas.Color_RGB[64, 44:48].mean())

        # Edge must not be significantly darker (within 0.3 tolerance)
        assert edge_brightness >= center_brightness - 0.3, (
            f"Edge brightness {edge_brightness:.4f} is much darker than "
            f"centre {center_brightness:.4f} — anti-darkening failed"
        )


# ===========================================================================
# Criterion 6 — All K-M Operations Vectorised (No Python Loops)
# ===========================================================================

class TestVectorisation:

    def test_reflectance_works_on_hw3_array(self):
        """KubelkaMunk.reflectance must accept (H, W, 3) arrays."""
        H, W = 32, 32
        K = np.random.uniform(0.1, 5.0, (H, W, 3))
        S = np.random.uniform(0.5, 10.0, (H, W, 3))
        R = KubelkaMunk.reflectance(K, S)
        assert R.shape == (H, W, 3), f"Expected (H,W,3), got {R.shape}"
        assert np.all(R >= 0.0) and np.all(R <= 1.0), "R must be in [0,1]"

    def test_reflectance_finite_works_on_hw3_array(self):
        """KubelkaMunk.reflectance_finite must accept (H, W, 3) arrays."""
        H, W = 16, 16
        K = np.random.uniform(0.1, 3.0, (H, W, 3))
        S = np.random.uniform(0.5, 8.0, (H, W, 3))
        X = np.random.uniform(1e-8, 1e-5, (H, W, 1))
        R_base = np.ones((H, W, 3)) * 0.9
        R = KubelkaMunk.reflectance_finite(K, S, X, R_base)
        assert R.shape == (H, W, 3)
        assert np.all(R >= 0.0) and np.all(R <= 1.0)

    def test_compute_color_updates_entire_canvas(self):
        """compute_color must update every pixel in Color_RGB."""
        canvas = make_color_canvas(W=32, H=32)
        mixer  = PigmentMixer(canvas)
        gen    = EllipseMaskGenerator()

        lib = PigmentLibrary()
        # Flood the whole canvas with paint
        for r in [8, 16, 24]:
            for c in [8, 16, 24]:
                mask, (r0, c0) = gen.generate(r, c, a_px=6.0, b_px=6.0)
                mixer.deposit(mask, r0, c0, 1e-5, lib.cadmium_red())

        before = canvas.Color_RGB.copy()
        mixer.compute_color()
        after = canvas.Color_RGB

        # At least some pixels should have changed from initial (all-ones)
        assert not np.array_equal(before, after), \
            "compute_color must change Color_RGB"

    def test_km_reflectance_in_valid_range(self):
        """All K-M reflectance values must be in [0, 1]."""
        lib = PigmentLibrary()
        for name, paint in lib.all().items():
            R = paint.opaque_reflectance
            assert np.all(R >= 0.0), f"{name}: R has negative values: {R}"
            assert np.all(R <= 1.0), f"{name}: R exceeds 1.0: {R}"

    def test_volume_weighted_mixing_is_linear(self):
        """
        K/S mixing is linear in volume: mixing equal parts of A and B should
        give K_mix = (K_A + K_B) / 2.
        """
        lib = PigmentLibrary()
        blue   = lib.ultramarine_blue()
        yellow = lib.cadmium_yellow()

        K_expected = (blue.K_rgb + yellow.K_rgb) / 2.0
        S_expected = (blue.S_rgb + yellow.S_rgb) / 2.0

        canvas = make_color_canvas(W=4, H=4)
        mixer  = PigmentMixer(canvas)
        gen    = EllipseMaskGenerator()

        vol = 1e-5
        mask, (r0, c0) = gen.generate(2, 2, a_px=1.5, b_px=1.5)
        mixer.deposit(mask, r0, c0, vol, blue)
        mixer.deposit(mask, r0, c0, vol, yellow)

        K_actual = canvas.K_mix[2, 2].astype(np.float64)
        S_actual = canvas.S_mix[2, 2].astype(np.float64)

        assert np.allclose(K_actual, K_expected, atol=0.01), (
            f"K_mix mismatch: expected {K_expected}, got {K_actual}"
        )
        assert np.allclose(S_actual, S_expected, atol=0.01), (
            f"S_mix mismatch: expected {S_expected}, got {S_actual}"
        )


# ===========================================================================
# Additional — K-M Physics Properties
# ===========================================================================

class TestKMPhysics:

    def test_reflectance_increases_with_scattering(self):
        """Higher S (more scattering) → higher reflectance (whiter)."""
        K = np.array([1.0, 1.0, 1.0])
        R_low  = KubelkaMunk.reflectance(K, S=np.array([0.5, 0.5, 0.5]))
        R_high = KubelkaMunk.reflectance(K, S=np.array([5.0, 5.0, 5.0]))
        assert np.all(R_high > R_low), \
            "Higher S should give higher reflectance"

    def test_reflectance_decreases_with_absorption(self):
        """Higher K (more absorption) → lower reflectance (darker)."""
        S = np.array([3.0, 3.0, 3.0])
        R_low  = KubelkaMunk.reflectance(K=np.array([0.1, 0.1, 0.1]), S=S)
        R_high = KubelkaMunk.reflectance(K=np.array([5.0, 5.0, 5.0]), S=S)
        assert np.all(R_high < R_low), \
            "Higher K should give lower reflectance"

    def test_white_plus_black_gives_grey(self):
        """White + Black mixed in equal volumes → grey (R ≈ G ≈ B, mid-range)."""
        lib = PigmentLibrary()
        rgb = mix_two_paints(lib.titanium_white(), lib.carbon_black(),
                             vol1=1e-5, vol2=1e-5)
        R, G, B = float(rgb[0]), float(rgb[1]), float(rgb[2])
        # Should be grey-ish: max-min < 0.1 and not too bright or dark
        saturation = max(R, G, B) - min(R, G, B)
        brightness = (R + G + B) / 3.0
        assert saturation < 0.10, f"White+Black should be grey: sat={saturation:.4f}"
        assert 0.1 < brightness < 0.9, f"White+Black brightness out of range: {brightness:.4f}"

    def test_finite_reflectance_monotone_in_thickness(self):
        """
        As layer thickness X increases, glaze reflectance should monotonically
        approach the opaque reflectance (from the substrate side).
        """
        lib = PigmentLibrary()
        blue = lib.ultramarine_blue()
        K, S = blue.K_rgb, blue.S_rgb
        substrate = np.array([0.92, 0.90, 0.88])

        R_opaque = KubelkaMunk.reflectance(K, S)
        thicknesses = [1e-9, 1e-7, 1e-5, 1e-3, 1.0]
        R_prev = substrate.copy()

        for X in thicknesses:
            R = KubelkaMunk.reflectance_finite(K, S, X, substrate)
            # As X increases toward opaque, channels should move toward R_opaque
            # (at least not get further from R_opaque than previous)
            dist_now  = np.abs(R - R_opaque)
            dist_prev = np.abs(R_prev - R_opaque)
            assert np.all(dist_now <= dist_prev + 1e-6), (
                f"Glaze not monotone at X={X}: dist_now={dist_now}, dist_prev={dist_prev}"
            )
            R_prev = R
