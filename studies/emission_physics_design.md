# Paint Emission & Hole Geometry - Subsystem Design

## 1. Emission Models Comparison

To model paint exiting the bucket holes realistically, we evaluated four approaches:

1. **Torricelli Outflow**: Computationally trivial ($v = \sqrt{2gh}$), but completely ignores viscosity, hole shape, and bucket swinging momentum.
2. **Bernoulli-Based**: Relates pressure, velocity, and height. Can account for pressure differences but assumes inviscid (zero viscosity) flow. Paint is highly viscous, so Bernoulli alone overestimates flow rate.
3. **Pure Particle Approach**: Simulating the bucket *full* of millions of SPH particles and letting them physically squeeze through the hole. Absolute maximum physical realism, but causes **Catastrophic Performance** due to particle jamming and wasted compute inside the bucket.
4. **Hybrid Method**: Macroscopic analytical equations inside the bucket $\rightarrow$ SPH Particle Emission at the exit plane. Perfect balance of performance and realism.

### Recommendation: The Hybrid Emission Model (Most Realistic Solution)
We **strongly recommend the Hybrid Method** as the most realistic practical solution for a Python-based university simulation. It guarantees the mathematical accuracy of fluid pressure and centrifugal forces without the massive $O(N^2)$ overhead of simulating millions of stagnant particles inside the bucket. 

---

## 2. Governing Equations (Hybrid Method)

The bucket acts as a dynamic pressure vessel. We use a modified Bernoulli equation equipped with viscous head-loss to calculate the exact exit velocity ($v_{exit}$) and Volumetric Flow Rate ($Q$) at any given frame.

### 2.1 Effective Gravity & Bucket Dynamics
When the bucket swings, centrifugal forces press the paint against the walls. The "gravity" pulling the paint through the hole is the **Effective Acceleration Vector** ($\mathbf{g}_{eff}$):
$$ \mathbf{g}_{eff} = \mathbf{g} - \mathbf{a}_{bucket} $$
Where $\mathbf{a}_{bucket}$ is the bucket's absolute linear acceleration (including tangential and centripetal components).
This allows paint to naturally spray outward from a *side hole* when the bucket swings forcefully, directly mimicking real-world inertia.

### 2.2 Modified Outflow Equation
By applying Bernoulli's equation from the fluid surface to the hole centroid, the exit velocity relative to the bucket is:
$$ v_{exit} = C_d \sqrt{\max\left(0, 2 \cdot (\mathbf{g}_{eff} \cdot \mathbf{\hat{n}}_{hole}) \cdot h_{head}\right)} $$
Where:
- $\mathbf{\hat{n}}_{hole}$ = normalized vector of the hole's opening.
- $h_{head}$ = fluid height relative to the hole's position.
- $C_d$ = **Discharge Coefficient**, controlling geometry and viscosity.

### 2.3 Discharge Coefficient ($C_d$) - Geometry & Viscosity
The geometry and paint thickness are entirely controlled by tuning $C_d$.
*   **Hole Geometry**: A sharp circular hole has $C_d \approx 0.61$. A rectangular slot has a lower $C_d$ due to higher perimeter-to-area friction.
*   **Viscosity**: High viscosity lowers the Reynolds number ($Re = \frac{\rho v D}{\mu}$). As $Re$ drops, laminar friction dominates. We map paint dynamic viscosity ($\mu$) inversely to $C_d$. Thick paint flows slowly ($C_d = 0.2$), while thin water flows fast ($C_d \approx 0.98$).

### 2.4 Volumetric Conversion & Spawning Kinematics
The volume of paint escaping in time $dt$ is:
$$ \Delta V = A_{hole} \cdot v_{exit} \cdot dt $$
If an SPH particle represents a specific volume $V_p = m_p / \rho$, the exact number of particles to spawn this frame is:
$$ N_{spawn} = \frac{\Delta V}{V_p} $$

For every new particle spawned, its absolute initial velocity in the world frame is the sum of the bucket's motion and the fluid's exit velocity:
$$ \mathbf{v}_{particle\_world} = \mathbf{v}_{bucket} + (\mathbf{\omega}_{bucket} \times \mathbf{r}_{hole}) + (v_{exit} \cdot \mathbf{\hat{n}}_{hole\_world}) $$

---

## 3. Implementation Strategy

1.  **State Tracking**: 
    * Maintain a `PaintVolume` scalar inside the bucket class. 
    * Calculate fluid height $h_{head}$ dynamically based on current volume and bucket geometry (e.g., $h = V_{current} / (\pi R^2_{bucket})$ for a standard cylindrical bucket).
2.  **Effective Acceleration Computation**: 
    * Extract the current linear acceleration $\mathbf{a}_{bucket}$ and angular velocity $\mathbf{\omega}_{bucket}$ from the RK4 Pendulum solver.
    * Compute $\mathbf{g}_{eff}$ for the current frame.
3.  **Hole Interface**: 
    * Implement a configurable `Hole` class containing: `local_position`, `normal_vector`, `area`, `shape_type`, and a dynamically updated `discharge_coefficient` based on the globally set paint viscosity $\mu$.
4.  **Emission Update Loop (Per Frame)**:
    * Iterate through all active `Hole` objects on the bucket.
    * Evaluate $v_{exit}$ based on $\mathbf{g}_{eff}$ and $h_{head}$.
    * Calculate $N_{spawn}$ (accumulating fractional particles across frames until they equal $\ge 1.0$).
    * Inject the new particles into the SPH `ParticleSystem` structure. Set their global positions (randomly jittered across the hole area to prevent perfect artificial alignment) and exact world velocities.
    * Subtract the spawned volume $\Delta V$ from the bucket's internal `PaintVolume` pool.
