# Free Fall & Air Interaction - Subsystem Design

## 1. Physical Principles & Forces

Once a paint particle exits the bucket, it enters the Free Fall phase. While SPH forces (pressure and viscosity) continue to act if the paint remains in a thick stream, these internal fluid forces rapidly drop to zero if the fluid breaks apart into independent droplets. 

At this stage, external environmental forces dictate the trajectory. The total force acting on a mid-air particle is:
$$ \Sigma \mathbf{F} = \mathbf{F}_g + \mathbf{F}_{drag} + \mathbf{F}_{turb} \ (+ \mathbf{F}_{SPH}) $$

### 1.1 Gravity & Particle Inertia
By Newton's Second Law, the particle's inertia resists changes in velocity proportionally to its mass $m_p$. Gravity provides a constant downward force:
$$ \mathbf{F}_g = m_p \mathbf{g} $$
*(Where $\mathbf{g} = [0, 0, -9.81]$).*

### 1.2 Air Drag & Wind
Paint droplets have a high surface-area-to-mass ratio, meaning air resistance dictates whether the paint lands as a tight circle or scatters in the wind. We use **Newton's Quadratic Drag** for macroscopic spheres:
$$ \mathbf{F}_{drag} = -\frac{1}{2} \rho_{air} C_D A |\mathbf{v}_{rel}| \mathbf{v}_{rel} $$

Where:
- $\rho_{air}$ = Air density ($1.225 \ kg/m^3$).
- $C_D$ = Drag coefficient (approx. $0.47$ for a sphere).
- $A = \pi r_{particle}^2$ (cross-sectional area).
- $\mathbf{v}_{rel} = \mathbf{v}_p - \mathbf{v}_{wind}$. By subtracting the wind vector, the air drag naturally pushes the paint droplet in the direction of the wind.

### 1.3 Turbulence Approximation
Constant wind pushes all paint equally. To simulate the chaotic scattering of paint droplets falling through turbulent air, we apply a stochastic force. Simulating true aerodynamics (Navier-Stokes for the air) is impossible in this budget.
**Solution**: Use a 3D **Simplex/Perlin Noise Vector Field**.
$$ \mathbf{F}_{turb} = m_p \cdot k_{turb} \cdot \text{Noise}(\mathbf{r}_p \cdot s, \ t) $$
Where $k_{turb}$ is the turbulence intensity, and $s$ is the spatial scale of the eddies. The noise function generates a smooth, pseudo-random force vector based on the particle's position and time, causing falling droplets to drift realistically rather than relying on pure RNG.

---

## 2. Equations of Motion

Dividing the total force by the particle's mass yields the absolute acceleration $\mathbf{a}_p$:
$$ \frac{d\mathbf{v}_p}{dt} = \mathbf{g} - \left( \frac{\rho_{air} C_D A}{2 m_p} \right) |\mathbf{v}_{rel}| \mathbf{v}_{rel} + k_{turb}\text{Noise} + \frac{\mathbf{F}_{SPH}}{m_p} $$

As $m_p$ drops (smaller droplets), the $\frac{1}{m_p}$ term attached to the drag force causes acceleration to be dominated by air resistance, resulting in a much lower terminal velocity. This is physically accurate: large drops fall straight; tiny mist droplets float.

---

## 3. Numerical Integration Strategy

While we used RK4 for the pendulum, using RK4 on 50,000+ fluid particles is computationally prohibitive ($O(4N)$ per frame). We must use a faster symplectic integrator that handles the stiffness of SPH pressure.

**Recommendation: Semi-Implicit Euler (Symplectic Euler)**
This is a 1st-order symplectic integrator. It perfectly conserves the stability of spring-like systems (SPH pressure) while being computationally lightweight ($O(N)$).

The integration steps executed sequentially for every particle:
1.  **Velocity Update**: $\mathbf{v}_{t+1} = \mathbf{v}_t + \mathbf{a}_p \cdot dt$
2.  **Position Update**: $\mathbf{r}_{t+1} = \mathbf{r}_t + \mathbf{v}_{t+1} \cdot dt$

*Crucial Note*: Position is updated using the *new* velocity ($\mathbf{v}_{t+1}$), not the old one. This is what distinguishes Semi-Implicit from Explicit Euler and grants it immense numerical stability for fluid simulations.

---

## 4. Collision Preparation Before Impact

The canvas exists at plane $Z = 0$. Because gravity and the bucket's downward swing can impart high velocities, a particle might be at $Z = 0.5$ in Frame 1, and $Z = -0.5$ in Frame 2. A naïve collision check (`if Z <= 0`) will result in the particle teleporting below the canvas and splatting incorrectly.

**Solution: Continuous Collision Detection (CCD) via Ray Casting**

Instead of checking where the particle *is*, we check the trajectory line segment from $\mathbf{r}_t$ to $\mathbf{r}_{t+1}$.
1.  **Ray-Plane Intersection**: If the Z-component of velocity is negative, we calculate the exact fraction of the timestep $f$ where the particle hit $Z = 0$:
    $$ f = \frac{Z_t}{Z_t - Z_{t+1}} $$
2.  **Impact Coordinates**: If $0 \le f \le 1$, a collision occurred this frame.
    $$ \mathbf{r}_{impact} = \mathbf{r}_t + f \cdot (\mathbf{r}_{t+1} - \mathbf{r}_t) $$
3.  **State Hand-off**: The particle's status is flagged as `COLLIDED`. The exact $\mathbf{r}_{impact}$ and the impact velocity $\mathbf{v}_{impact} = \mathbf{v}_{t+1}$ are handed off to the **Splat Engine** for the next phase of the simulation, and the particle is removed from the mid-air integration loop.
