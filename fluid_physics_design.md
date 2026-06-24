# Particle Fluid Simulation - Subsystem Design

## 1. Fluid Simulation Methods Comparison

To simulate paint as interacting particles with realistic viscosity, density, and volume preservation, we must evaluate the standard computational fluid dynamics (CFD) approaches.

| Method | Characteristics | Complexity | Suitability |
| :--- | :--- | :--- | :--- |
| **Simple Particle Systems** | Particles move under gravity with no inter-particle interaction. No pressure or volume preservation. | Very Low | **Rejected**. Fails the requirement for realistic paint behavior and interacting particles. |
| **Material Point Method (MPM)** | Hybrid approach using both particles (Lagrangian) and a background grid (Eulerian). Extremely realistic. | Very High | **Rejected**. The particle-to-grid transfer overhead is massive in Python. Better suited for C++/CUDA and massive VFX teams (e.g., Disney). |
| **Position Based Fluids (PBF)** | Solves density constraints by directly shifting particle positions iteratively. Highly stable, handles incompressibility well. | High | **Runner Up**. Great for stability, but implementing the iterative constraint solver from scratch in Python can be notoriously difficult to debug. |
| **Smoothed Particle Hydrodynamics (SPH)** | Pure particle-based (Lagrangian) approach. Solves Navier-Stokes equations by smoothing properties over neighboring particles. | Medium | **Winner**. The definitive standard for university-level particle simulations. Highly parallelizable with Numba, provides gorgeous viscosity, and the math maps perfectly to OOP data arrays. |

**Conclusion**: We will implement **Weakly Compressible Smoothed Particle Hydrodynamics (WCSPH)**. It fulfills all requirements (adjustable viscosity/density) and hits the perfect sweet spot between mathematical realism and implementability in Python.

---

## 2. Smoothed Particle Hydrodynamics (SPH) Foundation

### 2.1 Physical Principles
SPH discretizes a fluid into discrete "particles". Each particle represents a small volume of fluid carrying properties like mass, density, velocity, and pressure. To find the property of the fluid at any continuous point in space, SPH "smooths" or interpolates the properties of all nearby particles using a weighting function called a **Smoothing Kernel** ($W$). The influence of a neighbor drops to zero outside a smoothing radius ($h$).

### 2.2 Governing Equations
The fluid motion is driven by the Lagrangian form of the **Navier-Stokes Momentum Equation**:
$$ \frac{d\mathbf{v}_i}{dt} = \mathbf{f}_{pressure} + \mathbf{f}_{viscosity} + \mathbf{f}_{external} $$

Where:
- $\mathbf{f}_{external}$ = Gravity ($\mathbf{g}$)
- $\mathbf{f}_{pressure} = -\frac{1}{\rho} \nabla P$ (Pushes particles apart to preserve volume)
- $\mathbf{f}_{viscosity} = \nu \nabla^2 \mathbf{v}$ (Friction between particles, creating paint "thickness")

---

## 3. SPH Algorithmic Breakdown

### 3.1 Density Estimation
Before calculating forces, we must know the current density around every particle $i$. If particles are squished together, density rises.
$$ \rho_i = \sum_{j} m_j W(\mathbf{r}_i - \mathbf{r}_j, h) $$
*Where $m_j$ is the mass of neighbor $j$, and $W$ is the Poly6 Smoothing Kernel.*

### 3.2 Pressure Computation (State Equation)
Once density is known, we calculate the pressure $P_i$. Real liquids are incompressible, but WCSPH allows tiny compressions to avoid infinite forces. We use **Tait's Equation** (or a stiff gas equation):
$$ P_i = k \left( \left(\frac{\rho_i}{\rho_0}\right)^\gamma - 1 \right) $$
*Where $k$ is the pressure stiffness constant (controls paint "hardness"), $\rho_0$ is the rest density (adjustable), and $\gamma$ is usually 7 for water-like fluids.*

The pressure force acting on particle $i$ due to neighbor $j$ is calculated symmetrically to satisfy Newton's Third Law:
$$ \mathbf{F}_{pressure, i} = -m_i \sum_{j} m_j \left( \frac{P_i}{\rho_i^2} + \frac{P_j}{\rho_j^2} \right) \nabla W(\mathbf{r}_i - \mathbf{r}_j, h) $$
*(Uses the Spiky Gradient Kernel to prevent particle clumping).*

### 3.3 Viscosity Model
Viscosity pulls a particle's velocity toward the average velocity of its neighbors. This is how we make the paint "thick" and stringy.
$$ \mathbf{F}_{viscosity, i} = \mu \cdot m_i \sum_{j} m_j \left( \frac{\mathbf{v}_j - \mathbf{v}_i}{\rho_j} \right) \nabla^2 W(\mathbf{r}_i - \mathbf{r}_j, h) $$
*Where $\mu$ is the adjustable viscosity coefficient (higher = thicker paint).*

---

## 4. Spatial Hashing & Neighbor Search

Checking every particle against every other particle creates an $O(N^2)$ algorithm, which will freeze Python instantly. We must implement **Spatial Hashing**.

1.  **The Grid**: Divide the 3D world into cubic cells of width equal to the smoothing radius $h$.
2.  **Hashing**: Assign each particle a grid coordinate `(cx, cy, cz) = floor(pos / h)`. Convert this to a 1D hash key using a prime number formula:
    `hash = (cx * 73856093 ^ cy * 19349663 ^ cz * 83492791) % table_size`
3.  **Neighbor Lookup**: When searching for neighbors of particle $i$, we only look at particles inside its home cell and the 26 immediately surrounding cells.
4.  **Result**: This completely eliminates unnecessary distance checks.

---

## 5. Time Integration

Because SPH generates very stiff pressure forces (particles aggressively pushing each other away when compressed), we cannot use explicit Euler. 

We will use **Semi-Implicit Euler** (or Symplectic Euler):
1.  Calculate all forces (Density -> Pressure -> Viscosity).
2.  Update Velocities: $\mathbf{v}_{t+1} = \mathbf{v}_t + \frac{\mathbf{F}_{total}}{m} dt$
3.  Update Positions: $\mathbf{r}_{t+1} = \mathbf{r}_t + \mathbf{v}_{t+1} dt$

This ensures that positions are updated using the *new* velocities, drastically increasing the numerical stability of the fluid.

---

## 6. Computational Complexity Estimate

*   **Naïve Method (No Hashing)**: $O(N^2)$. Simulating 10,000 particles takes 100,000,000 checks per frame. Impossible in Python.
*   **Spatial Hashing Method**: $O(N \cdot k)$, where $k$ is the average number of neighbors within radius $h$ (usually around 30-50). Simulating 10,000 particles takes only ~400,000 checks.
*   **Memory Complexity**: $O(N)$ for particle arrays, plus $O(C)$ for the spatial hash table where $C$ is the number of grid cells.

With **NumPy** arrays and **Numba JIT** compilation applied to the Spatial Hash and Force calculations, the SPH loop can execute entirely in native C-speeds, allowing the simulation to scale to tens of thousands of particles locally while maintaining real-time or near real-time performance.
