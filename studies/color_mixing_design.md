# Color Mixing & Pigment Simulation - Subsystem Design

## 1. Color Mixing Models Comparison

Standard computer graphics color mixing fails drastically when applied to physical paints. We must evaluate four approaches to achieve realistic wet-blending and accumulation.

| Method | Concept | Realism | Complexity | Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **RGB Mixing** | Additive mixing (averaging RGB values). | **Terrible**. Red + Green = Yellow. Blue + Yellow = Gray. It simulates light, not physical paint. | Trivial | **Rejected**. Breaks immersion immediately. |
| **HSV Mixing** | Interpolating Hue, Saturation, and Value. | **Poor**. Fails to account for light absorption and physical pigment interactions. | Low | **Rejected**. |
| **CMYK / RYB Mixing** | Converting to subtractive color spaces, averaging, and converting back. | **Good**. Cyan + Yellow = Green. Produces acceptable results for simple applications. | Low | **Runner Up**. Lacks support for opacity and paint "thickness". |
| **Kubelka-Munk Approximation** | Models physical light absorption ($K$) and scattering ($S$) through a pigment layer. | **Excellent**. The industry standard for digital painting (e.g., Corel Painter). Perfectly handles wet-blending and glazing. | Medium-High | **Winner (Modified)**. |

### Recommendation: Simplified 3-Channel Kubelka-Munk
Implementing a full-spectral Kubelka-Munk model (evaluating 32+ wavelengths of light per pixel) would cripple Python's performance. Instead, we recommend a **Simplified 3-Channel Kubelka-Munk Approximation**. 
By applying the K-M equations directly to the R, G, and B channels rather than the full light spectrum, we achieve incredibly realistic physical blending (Blue + Yellow = Green, muddying of complementary colors, opacity-based layering) with only a tiny fraction of the computational cost.

---

## 2. Governing Equations (Kubelka-Munk Approximation)

Every paint color is defined not just by an RGB value, but by two arrays:
1.  **Absorption Coefficients ($K$)**: $[K_r, K_g, K_b]$. How much light the pigment absorbs.
2.  **Scattering Coefficients ($S$)**: $[S_r, S_g, S_b]$. How much light the pigment bounces back.

### 2.1 Calculating Reflectance ($R$)
For an opaque layer of paint, the observable color (Reflectance $R$) is derived from $K$ and $S$:
$$ R = 1 + \frac{K}{S} - \sqrt{\left(\frac{K}{S}\right)^2 + 2\frac{K}{S}} $$
*(This is evaluated per channel: Red, Green, and Blue).*

### 2.2 Wet Paint Blending
When a new droplet (Paint $A$) hits a pixel that already contains wet paint (Paint $B$), they physically mix. The new combined properties are simply the volume-weighted averages of their $K$ and $S$ coefficients:

Let $V_A$ be the incoming volume, and $V_B$ be the existing wet volume on the canvas.
$$ c_A = \frac{V_A}{V_A + V_B}, \quad c_B = \frac{V_B}{V_A + V_B} $$
$$ K_{mix} = c_A K_A + c_B K_B $$
$$ S_{mix} = c_A S_A + c_B S_B $$

After calculating $K_{mix}$ and $S_{mix}$, we pass them back through the Reflectance equation (2.1) to find the new, perfectly mixed RGB color of that pixel.

### 2.3 Layer Accumulation (Glazing)
If Paint A lands on *dry* paint, they do not mix volumetrically. Instead, Paint A acts as a semi-transparent glaze over the dry layer. The Kubelka-Munk model handles finite-thickness layers perfectly. 
If $X$ is the thickness of the new wet paint layer, the total reflectance is calculated using a hyperbolic cotangent function combining the dry layer's reflectance with the wet layer's $K$, $S$, and $X$. 
*(To save compute, if the wet layer thickness $X$ exceeds a small threshold, we treat it as fully opaque, reverting to Equation 2.1).*

---

## 3. Implementation Strategy

1.  **Paint Material Definition**: 
    Create a `PaintMaterial` class that stores basic RGB, $K_{rgb}$, and $S_{rgb}$. 
    *(We can pre-compute $K$ and $S$ for standard colors like Titanium White, Ultramarine Blue, Cadmium Yellow using known physical reference tables, or approximate them via inversion equations from desired RGBs).*
2.  **The Canvas Pixel Buffer**: 
    The 2D canvas cannot just be an image array. It must be a structured grid (or multi-channel NumPy array) storing:
    *   `Color_RGB` (float32 x 3)
    *   `K_mix` (float32 x 3)
    *   `S_mix` (float32 x 3)
    *   `Wet_Volume` (float32)
    *   `Dry_Volume` (float32)
3.  **The Impact Event (Splat Processor)**:
    When the Splat Engine determines a particle hits pixel `(x, y)`:
    *   Read the particle's volume and material.
    *   Add the particle's volume to the pixel's `Wet_Volume`.
    *   Recalculate `K_mix` and `S_mix` using the volumetric weighting equations (2.2).
    *   Update `Color_RGB` using the Reflectance equation (2.1).
4.  **The Drying Cycle**:
    Every frame, subtract a tiny `drying_rate * dt` from `Wet_Volume` and add it to `Dry_Volume`. Once `Wet_Volume == 0`, the paint is completely dry and subsequent impacts will glaze over it rather than mixing.
5.  **Vectorization**:
    Because this math must execute across thousands of pixels per frame, the entire Canvas Buffer update step will be written as a vectorized **NumPy** operation or a **Numba** `@njit` kernel to ensure flawless 60 FPS performance.
