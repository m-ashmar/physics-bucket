# Canvas Impact & Splash - Subsystem Design

## 1. Physics-Based Impact Model

To avoid generating unrealistic, perfectly circular splats, the simulation relies on fundamental fluid mechanics—specifically the relationship between inertia, viscosity, and surface tension at the exact moment of impact.

The behavior of a paint droplet hitting the canvas is governed by two dimensionless numbers:
*   **Weber Number ($We$)**: Ratio of inertia to surface tension. Controls whether the drop stays together or shatters. $We = \frac{\rho v^2 D_0}{\sigma}$
*   **Reynolds Number ($Re$)**: Ratio of inertia to viscous friction. Controls how far the paint spreads before friction stops it. $Re = \frac{\rho v D_0}{\mu}$

**Maximum Spread Factor ($\beta_{max}$):**
The maximum diameter of the resulting splat is calculated using empirical impact models:
$$ \beta_{max} = \frac{D_{max}}{D_0} \approx 1 + 0.48 \ We^{0.5} \ e^{-1.48 We^{0.22} Re^{-0.21}} $$
*High velocity + low viscosity = massive spread. High viscosity = tight, thick splat.*

---

## 2. Canvas Material Interactions

The substrate (canvas) fundamentally alters the splash geometry based on its porosity, surface energy (contact angle), and roughness ($R_a$).

| Material | Physical Properties | Simulation Effect |
| :--- | :--- | :--- |
| **Metal** | Smooth, Non-porous, High surface energy. | Massive, even spread. Very low critical splash threshold (splatters easily). Zero absorption. Paint tends to run/drip easily once accumulated. |
| **Wood** | Rough, Semi-porous, Directional grain. | Asymmetrical spreading. The spread equation is modified by a directional bias vector representing the wood grain. Moderate splashing. |
| **Fabric** | Highly porous, Capillary action. | Paint undergoes heavy absorption. High critical splash threshold (the fabric "cushions" the impact, resulting in very few satellite droplets). Creates fuzzy edges due to capillary bleeding. |

---

## 3. Splash Generation Algorithm & Critical Threshold

A droplet will only break apart into a messy splash if its kinetic energy exceeds the surface tension holding it together, mediated by surface roughness.

**The Splash Parameter ($K$):**
$$ K = We \sqrt{Re} $$
A splash occurs if $K > K_{critical}$. 
*(Where $K_{critical}$ is determined by the canvas material. e.g., Metal $\approx 2000$, Fabric $\approx 4000$)*.

### Impact Angle & Directional Streaks
If the particle hits the canvas at an angle, the splash is no longer radially symmetric. 
*   The velocity vector $\mathbf{v}_{impact}$ is decomposed into $\mathbf{v}_{normal}$ (perpendicular to canvas) and $\mathbf{v}_{tangential}$ (parallel to canvas).
*   The primary splat shape is stretched into an **ellipse** proportional to the ratio of tangential to normal velocity.

---

## 4. Secondary Droplet Generation

If $K > K_{critical}$, the droplet shatters, invoking the secondary droplet emitter.

1.  **Mass Reduction**: The primary splat loses a percentage of its mass/volume to the splash.
2.  **Number of Satellites**: The number of secondary droplets spawned is proportional to the excess energy: $N_{splatters} \propto \frac{K - K_{critical}}{K_{critical}}$.
3.  **Kinematics of Satellites**:
    *   If $\mathbf{v}_{tangential}$ is near zero (straight drop): Satellites are spawned in a 360° "corona", creating a chaotic starburst pattern.
    *   If $\mathbf{v}_{tangential}$ is high (angled throw): Satellites inherit a high percentage of the tangential velocity. They are emitted in a narrow forward cone, landing ahead of the main splat to create **directional streaks**.

---

## 5. Paint Accumulation & Dripping Model

Paint splats do not just color a pixel; they add physical thickness. We simulate this using a 2.5D **Wet Map** (a grid of scalar values representing paint volume per pixel).

### 5.1 Volume Rasterization
When a splat (main or satellite) hits the canvas:
1.  It renders an elliptical gradient mask to the Wet Map.
2.  The volume of the particle is deposited into the pixels.

### 5.2 Gravity-Driven Dripping
At the end of every frame, the Wet Map evaluates a simplified shallow-water equation:
$$ \frac{\partial h}{\partial t} = \nabla \cdot (D \nabla h) + \text{GravityFlow} $$
*If the paint thickness ($h$) in a specific pixel exceeds the holding capacity of the canvas material (e.g., metal holds very little, fabric holds a lot), gravity pulls the paint downward into the neighboring pixel, creating incredibly realistic running drips over time.*

### 5.3 Color Blending (Kubelka-Munk)
When a new splat lands on a pixel that is already "wet", the pigment vectors do not just overwrite each other. The system blends them using subtractive color mixing based on the ratio of existing volume to incoming volume, creating realistic muddy browns and greens where colors overlap.
