"""
physics/integrators.py
=======================
Numerical integration schemes for Ordinary Differential Equations (ODEs).

All integrators in this module operate on the general first-order system:
    dy/dt = f(t, y)

where `y` is the state vector (e.g., [θ, ω] for a pendulum) and `f` is
the derivative function (equations of motion).

Implemented Schemes
-------------------
1. Explicit (Forward) Euler        — O(dt)    error, cheapest, unstable for stiff systems.
2. Semi-Implicit (Symplectic) Euler — O(dt)   error, energy-preserving for Hamiltonian systems.
3. Velocity Verlet                 — O(dt²)   error, excellent long-term stability for mechanics.
4. Runge-Kutta 4th Order (RK4)    — O(dt⁴)   error, gold standard for accuracy; used by PendulumSolver.

Design Notes
------------
- All integrators accept and return plain NumPy arrays for maximum
  compatibility with Numba @njit compilation (Phase 7 optimisation).
- `DerivativeFunction` is a Protocol type for static analysis.
- Each scheme has a self-contained docstring with its derivation.
"""

from __future__ import annotations

import numpy as np
from typing import Callable, Protocol, Tuple


# ---------------------------------------------------------------------------
# Type Aliases
# ---------------------------------------------------------------------------

# A derivative function takes (t: float, y: np.ndarray) and returns dy/dt.
DerivativeFunction = Callable[[float, np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# 1. Explicit (Forward) Euler
# ---------------------------------------------------------------------------

def euler_step(
    f: DerivativeFunction,
    t: float,
    y: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Explicit (Forward) Euler integration step.

    Mathematical derivation:
        From the Taylor expansion of y(t + dt):
            y(t + dt) = y(t) + dt * y'(t) + O(dt²)

        Truncating at first order gives the Euler update rule:
            y_new = y + dt * f(t, y)

    Properties:
        - Local truncation error: O(dt²)
        - Global error:           O(dt)
        - Stability:              Conditionally stable. For oscillatory
          systems (e.g., pendulum), the numerical energy will grow over
          time if dt is too large. NOT recommended for the main physics loop.
        - Cost:                   1 derivative evaluation per step.

    Args:
        f:   Derivative function  f(t, y) → dy/dt.
        t:   Current simulation time.
        y:   Current state vector (any shape NumPy array).
        dt:  Time step size.

    Returns:
        New state vector at time t + dt.
    """
    return y + dt * f(t, y)


# ---------------------------------------------------------------------------
# 2. Semi-Implicit (Symplectic) Euler
# ---------------------------------------------------------------------------

def semi_implicit_euler_step(
    f_velocity: DerivativeFunction,
    f_position: DerivativeFunction,
    t: float,
    q: np.ndarray,
    p: np.ndarray,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Semi-Implicit (Symplectic) Euler integration step.

    This scheme splits the state into position q and momentum/velocity p,
    and evaluates them in a specific order to achieve symplecticity
    (approximate energy conservation) without extra cost over Euler.

    Mathematical derivation:
        Standard Euler evaluates both updates at time t (explicit):
            p_new = p + dt * F(t, q)           ← force at old position
            q_new = q + dt * v(t, p)            ← velocity at old momentum

        Symplectic Euler first updates momentum, then uses the NEW momentum
        to update position:
            p_new = p + dt * F(t, q)            ← 1. update momentum first
            q_new = q + dt * v(t, p_new)        ← 2. use NEW momentum

        This small reordering is equivalent to a first-order symplectic
        integrator and preserves a modified Hamiltonian, preventing the
        secular energy drift seen in forward Euler.

    Properties:
        - Local truncation error: O(dt²) per step
        - Global error:           O(dt)
        - Energy behaviour:       Bounded oscillation (no secular drift).
          Ideal for particle kinematics (gravity + drag) in Phase 3.
        - Cost:                   2 derivative evaluations per step.

    Args:
        f_velocity: Derivative of position  dq/dt = f_v(t, p).
                    For Newtonian systems, this is simply velocity.
        f_position: Derivative of momentum  dp/dt = f_p(t, q).
                    For Newtonian systems, this is Force / Mass.
        t:          Current simulation time.
        q:          Current position vector (generalised coordinates).
        p:          Current velocity/momentum vector.
        dt:         Time step size.

    Returns:
        Tuple (q_new, p_new) — updated position and velocity.
    """
    # Step 1: Update velocity/momentum using force at current position.
    p_new = p + dt * f_position(t, q)

    # Step 2: Update position using the newly updated velocity.
    q_new = q + dt * f_velocity(t, p_new)

    return q_new, p_new


# ---------------------------------------------------------------------------
# 3. Velocity Verlet
# ---------------------------------------------------------------------------

def verlet_step(
    acceleration_fn: Callable[[float, np.ndarray], np.ndarray],
    t: float,
    position: np.ndarray,
    velocity: np.ndarray,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Velocity Verlet integration step.

    A second-order, time-reversible, symplectic integrator well-suited for
    Newtonian mechanics where acceleration is a function of position only:
        a = a(t, x)

    Mathematical derivation (from Taylor expansion of position to O(dt³)):
        x(t+dt) = x(t) + v(t)*dt + ½ a(t)*dt²          [position update]

        a(t+dt) = a(t+dt, x(t+dt))                      [eval new accel]

        v(t+dt) = v(t) + ½ (a(t) + a(t+dt)) * dt       [velocity update]

    This averages the accelerations at the start and end of the step,
    giving second-order accuracy in velocity (vs. first-order in standard Verlet).

    Properties:
        - Local truncation error (position): O(dt³)
        - Global error:                      O(dt²)
        - Energy behaviour:                  Symplectic — excellent long-term
          stability for conservative (Hamiltonian) systems.
        - Time reversibility:                Yes. Running the integrator
          backward recovers the initial state exactly.
        - Cost:                              2 acceleration evaluations per step.
        - Limitation:                        Assumes a = a(x) only, not a(v).
          Drag forces (which depend on v) require special treatment
          (see the velocity-dependent drag patch in kinematics.py).

    Args:
        acceleration_fn: Function a(t, x) → acceleration vector.
        t:               Current simulation time.
        position:        Current position vector.
        velocity:        Current velocity vector.
        dt:              Time step size.

    Returns:
        Tuple (position_new, velocity_new).
    """
    # Step 1: Evaluate acceleration at current position.
    a_current = acceleration_fn(t, position)

    # Step 2: Update position using current velocity and acceleration.
    position_new = position + velocity * dt + 0.5 * a_current * (dt ** 2)

    # Step 3: Evaluate acceleration at the new position.
    a_next = acceleration_fn(t + dt, position_new)

    # Step 4: Update velocity by averaging start and end accelerations.
    velocity_new = velocity + 0.5 * (a_current + a_next) * dt

    return position_new, velocity_new


# ---------------------------------------------------------------------------
# 4. Runge-Kutta 4th Order (RK4)
# ---------------------------------------------------------------------------

def rk4_step(
    f: DerivativeFunction,
    t: float,
    y: np.ndarray,
    dt: float,
) -> np.ndarray:
    """
    Runge-Kutta 4th Order (RK4) integration step.

    The gold standard general-purpose integrator.  Evaluates the derivative
    function at four strategically chosen points within [t, t+dt] and
    combines them using a weighted average that cancels all error terms
    up to O(dt⁴).

    Mathematical derivation (4-stage explicit Runge-Kutta, Butcher tableau):
        k1 = f(t,           y)                  ← slope at start
        k2 = f(t + dt/2,   y + dt/2 * k1)      ← slope at midpoint (Euler)
        k3 = f(t + dt/2,   y + dt/2 * k2)      ← slope at midpoint (corrected)
        k4 = f(t + dt,     y + dt   * k3)      ← slope at endpoint

        y_new = y + (dt/6) * (k1 + 2*k2 + 2*k3 + k4)

    Butcher Tableau for classical RK4:
         c | a
        ---|-----
         0 |
        1/2| 1/2
        1/2|  0   1/2
         1 |  0    0    1
        ---|-----
           | 1/6  1/3  1/3  1/6   ← weights (b)

    Properties:
        - Local truncation error: O(dt⁵)
        - Global error:           O(dt⁴)
        - Stability:              Excellent for smooth, non-stiff problems.
          For the pendulum θ'' = -(g/L)sin(θ), RK4 with dt=0.01 s
          conserves energy to within float64 precision for thousands of seconds.
        - Cost:                   4 derivative evaluations per step.
          This is the primary reason to use RK4 selectively — it is used
          by the PendulumSolver but NOT for the million-particle integrator
          (where semi-implicit Euler is used instead for raw throughput).

    Args:
        f:   Derivative function  f(t, y) → dy/dt.
        t:   Current simulation time.
        y:   Current state vector.
        dt:  Time step size.

    Returns:
        New state vector at time t + dt.
    """
    k1 = f(t,            y)
    k2 = f(t + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = f(t + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = f(t + dt,       y + dt * k3)

    return y + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)


# ---------------------------------------------------------------------------
# Integrator Comparison Utility (for testing / validation)
# ---------------------------------------------------------------------------

def compare_integrators(
    f: DerivativeFunction,
    t0: float,
    y0: np.ndarray,
    dt: float,
    n_steps: int,
) -> dict[str, np.ndarray]:
    """
    Run all integrators side-by-side for validation and benchmarking.

    Runs Euler and RK4 (both operate on a unified f(t, y) interface).
    Verlet and semi-implicit Euler require split position/velocity interfaces
    and must be compared separately.

    Args:
        f:       Derivative function.
        t0:      Initial time.
        y0:      Initial state vector.
        dt:      Time step size.
        n_steps: Number of integration steps to run.

    Returns:
        Dict mapping integrator name → final state vector.
    """
    states: dict[str, np.ndarray] = {
        "euler": y0.copy(),
        "rk4":   y0.copy(),
    }

    t = t0
    for _ in range(n_steps):
        states["euler"] = euler_step(f, t, states["euler"], dt)
        states["rk4"]   = rk4_step(f, t, states["rk4"],   dt)
        t += dt

    return states
