# Pendulum Paint Bucket - Physics & Subsystem Design

## 1. Pendulum Models Comparison

To model a paint bucket suspended from a rope, we must evaluate three foundational pendulum models:

1. **Simple Pendulum (2D)**:
   - *Concept*: A point mass attached to a massless, inextensible string swinging in a single plane.
   - *Pros*: Extremely simple equations.
   - *Cons*: Cannot move in 3D space. Paint patterns would only ever form a straight line. Unrealistic.

2. **Physical Pendulum (2D or 3D)**:
   - *Concept*: A rigid body with a distributed mass (inertia tensor) pivoting from a fixed point.
   - *Pros*: Accounts for the bucket's shape, size, and wobbling momentum.
   - *Cons*: High mathematical complexity (requires quaternions and Euler's rotation equations). Overkill for initial versions where the bucket is small compared to the rope length.

3. **Spherical Pendulum (3D)**:
   - *Concept*: A point mass on an inextensible string moving freely in 3D space, mapping its trajectory onto the surface of a sphere.
   - *Pros*: Produces beautiful, highly realistic 3D trajectories (ellipses, precessing orbits, and Lissajous-like curves). Perfectly mimics how a bucket behaves when pushed at an angle.
   - *Cons*: Non-linear coupled differential equations.

**Conclusion**: The **Spherical Pendulum** provides the highest realism for paint splat generation without introducing unnecessary rigid-body complexity. It will serve as the mathematical foundation for this simulation.

---

## 2. Governing Physics & Differential Equations (Spherical Pendulum)

We define a coordinate system where the pivot is at the origin $(0, 0, 0)$ and gravity acts along the negative Z-axis.

**Variables:**
- $L$: Length of the rope
- $m$: Mass of the bucket (and paint)
- $\theta$: Polar angle (angle from the downward vertical axis Z)
- $\phi$: Azimuthal angle (rotation in the XY plane)
- $g$: Acceleration due to gravity

Using Lagrangian mechanics ($L = T - V$), the kinetic energy ($T$) and potential energy ($V$) are:
$$T = \frac{1}{2} m L^2 (\dot{\theta}^2 + \sin^2\theta \cdot \dot{\phi}^2)$$
$$V = -m g L \cos\theta$$

Applying the Euler-Lagrange equations, we get the **coupled non-linear Ordinary Differential Equations (ODEs)**:

1. **Polar Acceleration ($\ddot{\theta}$):**
   $$\ddot{\theta} = \sin\theta \cos\theta \cdot \dot{\phi}^2 - \frac{g}{L} \sin\theta$$

2. **Azimuthal Acceleration ($\ddot{\phi}$):**
   $$\ddot{\phi} = -2 \cot\theta \cdot \dot{\theta} \cdot \dot{\phi}$$

### Adding Damping & Air Resistance
To prevent the bucket from swinging infinitely, we must introduce energy loss. 
- **Internal Damping**: Friction at the pivot point (proportional to angular velocity).
- **Aerodynamic Drag**: Air resistance acting on the bucket body ($F_d \propto v^2$).

To simplify without losing realism, we introduce a generalized damping coefficient $b$ that encompasses both friction and air drag. The modified ODEs become:

$$\ddot{\theta} = \sin\theta \cos\theta \cdot \dot{\phi}^2 - \frac{g}{L} \sin\theta - b \dot{\theta}$$
$$\ddot{\phi} = -2 \cot\theta \cdot \dot{\theta} \cdot \dot{\phi} - b \dot{\phi}$$

*(Note: As the bucket empties, mass $m$ decreases. While $m$ cancels out in basic gravity equations, the drag-to-mass ratio increases, meaning an empty bucket slows down faster due to air resistance. This can be dynamically simulated by making $b$ a function of current mass).*

---

## 3. Future Extensions Analysis

The architecture will be designed to support the following physical upgrades in the future:

*   **Rope Elasticity (Spring Pendulum)**: Replacing the fixed length $L$ with a variable radial distance $r(t)$ driven by Hooke's Law ($F = -k(r - L_0)$). This introduces chaotic vertical bouncing.
*   **Rope Twisting (Torsion)**: Modeling the rope as a torsional spring ($T = -\kappa \psi$). As the bucket rotates, tension builds and reverses the spin.
*   **Bucket Wobbling & Rotation**: Upgrading from a Spherical Pendulum to a 3D Physical Pendulum. This allows centrifugal forces to spray paint outward radially from the hole if the bucket spins rapidly around its local Z-axis.

---

## 4. Numerical Integration Methods Comparison

To simulate the pendulum, we must step the ODEs forward in time.

| Method | Characteristics | Conservation of Energy | Verdict |
| :--- | :--- | :--- | :--- |
| **Explicit Euler** | 1st Order. $v_{new} = v + a \cdot dt$. <br> $x_{new} = x + v \cdot dt$. | Terrible. Gains energy rapidly. | **Rejected.** The bucket will swing higher over time and explode. |
| **Semi-Implicit Euler** | 1st Order Symplectic. Calculates $v_{new}$ first, then uses it to calculate $x_{new}$. | Good. Bounded oscillation. | **Acceptable.** Fast, standard in games, but low accuracy for complex orbits. |
| **Velocity Verlet** | 2nd Order Symplectic. Standard in molecular dynamics. | Excellent. No long-term energy drift. | **Strong Candidate.** Great if we add highly stiff rope elasticity later. |
| **Runge-Kutta 4 (RK4)** | 4th Order. Calculates 4 intermediate slopes per timestep and averages them. | Excellent for short-to-medium timeframes. | **Winner.** The highest precision for non-linear ODEs. |

### Integration Recommendation: Runge-Kutta 4 (RK4)
Because our primary goal is **maximum realism**, the precessing elliptical orbits of a spherical pendulum must be flawlessly smooth. RK4 provides the highest numerical accuracy ($O(dt^4)$ error), virtually eliminating the orbit drift that plagues Euler methods. Since we only have one bucket (unlike thousands of fluid particles), the slight computational overhead of RK4 is completely negligible.

---

## 5. Implementation Plan (Architecture)

1.  **State Vectorization**: Define the pendulum state as a 1D array: `[theta, phi, d_theta, d_phi]`.
2.  **Derivative Function**: Create a pure mathematical function `get_derivatives(state, t, parameters)` that returns the rate of change `[d_theta, d_phi, dd_theta, dd_phi]` using the ODEs derived in Section 2.
3.  **RK4 Integrator**: Implement a generic `rk4_step(func, state, dt)` function. This separates the math from the physics.
4.  **Coordinate Transformation**: Create a function to map the spherical coordinates $(\theta, \phi)$ to 3D Cartesian coordinates $(x, y, z)$ so the Particle Emitter knows exactly where the bucket hole is in 3D space:
    *   $X = L \cdot \sin\theta \cos\phi$
    *   $Y = L \cdot \sin\theta \sin\phi$
    *   $Z = L - L \cdot \cos\theta$ *(shifted so Z=0 is the lowest point)*
5.  **Dynamic Mass Processing**: Link the Emitter's mass-loss rate to the Pendulum's damping physics so the swing characteristics subtly shift as paint is depleted.
