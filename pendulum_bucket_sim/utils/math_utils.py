"""
utils/math_utils.py
====================
Mathematical primitives for the Pendulum Paint Bucket Simulation.

Provides:
  - Vector2  : 2D vector for canvas/UV-space operations.
  - Vector3  : 3D vector for world-space physics calculations.
  - Matrix3x3: 3×3 rotation/transform utilities.

Design Notes:
  - All types are implemented as lightweight Python classes backed by
    NumPy float64 arrays so they can be passed directly into NumPy
    and Numba routines without copying.
  - Operator overloading follows standard mathematical conventions.
  - All mutating methods return `self` to support method chaining.
"""

from __future__ import annotations

import math
import numpy as np
from typing import Tuple


# ---------------------------------------------------------------------------
# Vector2
# ---------------------------------------------------------------------------

class Vector2:
    """
    Immutable-style 2D vector used primarily for canvas-space coordinates.

    Internally stored as a contiguous float64 NumPy array of shape (2,)
    so it can be passed to vectorised NumPy operations without allocation.

    Coordinate convention:
        x → horizontal axis (canvas width)
        y → vertical axis   (canvas height)
    """

    __slots__ = ("_data",)

    def __init__(self, x: float = 0.0, y: float = 0.0) -> None:
        self._data = np.array([x, y], dtype=np.float64)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def x(self) -> float:
        return float(self._data[0])

    @property
    def y(self) -> float:
        return float(self._data[1])

    @property
    def array(self) -> np.ndarray:
        """Return the underlying NumPy array (no copy — read-only intent)."""
        return self._data

    # ------------------------------------------------------------------
    # Magnitude & Direction
    # ------------------------------------------------------------------

    def magnitude(self) -> float:
        """Euclidean length:  |v| = √(x² + y²)"""
        return float(np.linalg.norm(self._data))

    def magnitude_squared(self) -> float:
        """Squared length (cheaper than magnitude — avoids sqrt):  x² + y²"""
        return float(np.dot(self._data, self._data))

    def normalized(self) -> "Vector2":
        """Return a unit vector.  Raises ZeroDivisionError if |v| == 0."""
        mag = self.magnitude()
        if mag < 1e-12:
            raise ZeroDivisionError("Cannot normalize a zero-length vector.")
        return Vector2(*(self._data / mag))

    # ------------------------------------------------------------------
    # Dot & Cross (scalar cross for 2D)
    # ------------------------------------------------------------------

    def dot(self, other: "Vector2") -> float:
        """Dot product:  a · b = ax*bx + ay*by"""
        return float(np.dot(self._data, other._data))

    def cross(self, other: "Vector2") -> float:
        """
        Scalar (pseudo-) cross product for 2D vectors.
        Result is the z-component of the 3D cross product:
          a × b = ax*by − ay*bx
        Positive ⟹ 'b' is counter-clockwise from 'a'.
        """
        return float(self._data[0] * other._data[1] - self._data[1] * other._data[0])

    # ------------------------------------------------------------------
    # Arithmetic operators
    # ------------------------------------------------------------------

    def __add__(self, other: "Vector2") -> "Vector2":
        return Vector2(*(self._data + other._data))

    def __sub__(self, other: "Vector2") -> "Vector2":
        return Vector2(*(self._data - other._data))

    def __mul__(self, scalar: float) -> "Vector2":
        return Vector2(*(self._data * scalar))

    def __rmul__(self, scalar: float) -> "Vector2":
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> "Vector2":
        if abs(scalar) < 1e-12:
            raise ZeroDivisionError("Division by near-zero scalar.")
        return Vector2(*(self._data / scalar))

    def __neg__(self) -> "Vector2":
        return Vector2(*(-self._data))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vector2):
            return NotImplemented
        return np.allclose(self._data, other._data)

    def __repr__(self) -> str:
        return f"Vector2(x={self.x:.6f}, y={self.y:.6f})"

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def zero() -> "Vector2":
        return Vector2(0.0, 0.0)

    @staticmethod
    def from_array(arr: np.ndarray) -> "Vector2":
        """Construct from a (2,) NumPy array."""
        return Vector2(float(arr[0]), float(arr[1]))

    def distance_to(self, other: "Vector2") -> float:
        """Euclidean distance between two points."""
        return (self - other).magnitude()

    def lerp(self, other: "Vector2", t: float) -> "Vector2":
        """
        Linear interpolation:  result = self*(1-t) + other*t
        t ∈ [0, 1] where t=0 returns self, t=1 returns other.
        """
        t = float(np.clip(t, 0.0, 1.0))
        return Vector2(*(self._data + t * (other._data - self._data)))


# ---------------------------------------------------------------------------
# Vector3
# ---------------------------------------------------------------------------

class Vector3:
    """
    3D vector used for all world-space physics calculations.

    Coordinate convention (right-handed):
        x → right
        y → up
        z → towards the viewer (depth)

    Internally stored as a contiguous float64 NumPy array of shape (3,).
    """

    __slots__ = ("_data",)

    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0) -> None:
        self._data = np.array([x, y, z], dtype=np.float64)

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def x(self) -> float:
        return float(self._data[0])

    @property
    def y(self) -> float:
        return float(self._data[1])

    @property
    def z(self) -> float:
        return float(self._data[2])

    @property
    def array(self) -> np.ndarray:
        """Return the underlying NumPy array (no copy — read-only intent)."""
        return self._data

    # ------------------------------------------------------------------
    # Magnitude & Direction
    # ------------------------------------------------------------------

    def magnitude(self) -> float:
        """Euclidean length:  |v| = √(x² + y² + z²)"""
        return float(np.linalg.norm(self._data))

    def magnitude_squared(self) -> float:
        """Squared length:  x² + y² + z²"""
        return float(np.dot(self._data, self._data))

    def normalized(self) -> "Vector3":
        """Return a unit vector.  Raises ZeroDivisionError if |v| == 0."""
        mag = self.magnitude()
        if mag < 1e-12:
            raise ZeroDivisionError("Cannot normalize a zero-length vector.")
        return Vector3(*(self._data / mag))

    # ------------------------------------------------------------------
    # Dot & Cross products
    # ------------------------------------------------------------------

    def dot(self, other: "Vector3") -> float:
        """
        Dot product:  a · b = ax*bx + ay*by + az*bz
        Geometric interpretation: a · b = |a||b|cos(θ)
        """
        return float(np.dot(self._data, other._data))

    def cross(self, other: "Vector3") -> "Vector3":
        """
        Cross product:  a × b
        Result is perpendicular to both a and b.
        |a × b| = |a||b|sin(θ)

        Component formula:
          (a × b)x = ay*bz − az*by
          (a × b)y = az*bx − ax*bz
          (a × b)z = ax*by − ay*bx
        """
        return Vector3(*np.cross(self._data, other._data))

    def angle_to(self, other: "Vector3") -> float:
        """
        Angle (in radians) between two vectors using the dot product formula:
          cos(θ) = (a · b) / (|a| * |b|)
        Clamped to [-1, 1] to guard against floating-point rounding errors
        before passing to arccos.
        """
        denom = self.magnitude() * other.magnitude()
        if denom < 1e-12:
            return 0.0
        cos_theta = np.clip(self.dot(other) / denom, -1.0, 1.0)
        return float(math.acos(cos_theta))

    # ------------------------------------------------------------------
    # Arithmetic operators
    # ------------------------------------------------------------------

    def __add__(self, other: "Vector3") -> "Vector3":
        return Vector3(*(self._data + other._data))

    def __sub__(self, other: "Vector3") -> "Vector3":
        return Vector3(*(self._data - other._data))

    def __mul__(self, scalar: float) -> "Vector3":
        return Vector3(*(self._data * scalar))

    def __rmul__(self, scalar: float) -> "Vector3":
        return self.__mul__(scalar)

    def __truediv__(self, scalar: float) -> "Vector3":
        if abs(scalar) < 1e-12:
            raise ZeroDivisionError("Division by near-zero scalar.")
        return Vector3(*(self._data / scalar))

    def __neg__(self) -> "Vector3":
        return Vector3(*(-self._data))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vector3):
            return NotImplemented
        return np.allclose(self._data, other._data)

    def __repr__(self) -> str:
        return f"Vector3(x={self.x:.6f}, y={self.y:.6f}, z={self.z:.6f})"

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @staticmethod
    def zero() -> "Vector3":
        return Vector3(0.0, 0.0, 0.0)

    @staticmethod
    def from_array(arr: np.ndarray) -> "Vector3":
        """Construct from a (3,) NumPy array."""
        return Vector3(float(arr[0]), float(arr[1]), float(arr[2]))

    def distance_to(self, other: "Vector3") -> float:
        """Euclidean distance between two points."""
        return (self - other).magnitude()

    def lerp(self, other: "Vector3", t: float) -> "Vector3":
        """
        Linear interpolation:  result = self*(1-t) + other*t
        t ∈ [0, 1] where t=0 returns self, t=1 returns other.
        """
        t = float(np.clip(t, 0.0, 1.0))
        return Vector3(*(self._data + t * (other._data - self._data)))

    def project_onto(self, other: "Vector3") -> "Vector3":
        """
        Vector projection of self onto `other`:
          proj = (self · other / |other|²) * other
        """
        mag_sq = other.magnitude_squared()
        if mag_sq < 1e-12:
            raise ZeroDivisionError("Cannot project onto a zero-length vector.")
        return other * (self.dot(other) / mag_sq)

    def reflect(self, normal: "Vector3") -> "Vector3":
        """
        Reflection of self around a surface normal n̂:
          r = v − 2(v · n̂)n̂
        The normal is assumed to already be unit length.
        """
        return self - normal * (2.0 * self.dot(normal))

    def to_spherical(self) -> Tuple[float, float, float]:
        """
        Convert Cartesian (x, y, z) to spherical coordinates (r, θ, φ).
          r     — radial distance from origin
          θ     — polar angle from +y axis (inclination), [0, π]
          φ     — azimuthal angle from +x axis in the xz-plane, [−π, π]
        """
        r = self.magnitude()
        if r < 1e-12:
            return (0.0, 0.0, 0.0)
        theta = float(math.acos(np.clip(self.y / r, -1.0, 1.0)))
        phi = float(math.atan2(self.z, self.x))
        return (r, theta, phi)

    @staticmethod
    def from_spherical(r: float, theta: float, phi: float) -> "Vector3":
        """
        Convert spherical (r, θ, φ) back to Cartesian (x, y, z).
          x = r sin(θ) cos(φ)
          y = r cos(θ)
          z = r sin(θ) sin(φ)
        This is the primary coordinate transform used by the PendulumSolver
        to compute the 3D position of the pivot bob.
        """
        sin_theta = math.sin(theta)
        x = r * sin_theta * math.cos(phi)
        y = r * math.cos(theta)
        z = r * sin_theta * math.sin(phi)
        return Vector3(x, y, z)


# ---------------------------------------------------------------------------
# Matrix3x3
# ---------------------------------------------------------------------------

class Matrix3x3:
    """
    3×3 matrix for rotation, scaling, and coordinate-frame transforms.

    Stored as a row-major float64 NumPy array of shape (3, 3).
    Matrix multiplication is standard linear-algebra convention:
      (AB)ij = Σ_k A_ik * B_kj
    """

    __slots__ = ("_data",)

    def __init__(self, data: np.ndarray | None = None) -> None:
        if data is not None:
            self._data = np.array(data, dtype=np.float64).reshape(3, 3)
        else:
            self._data = np.eye(3, dtype=np.float64)

    @property
    def array(self) -> np.ndarray:
        return self._data

    # ------------------------------------------------------------------
    # Factory constructors
    # ------------------------------------------------------------------

    @staticmethod
    def identity() -> "Matrix3x3":
        """Return the identity matrix I₃."""
        return Matrix3x3()

    @staticmethod
    def rotation_x(angle_rad: float) -> "Matrix3x3":
        """
        Rotation matrix around the X-axis by angle θ (radians):
          Rx = | 1    0       0    |
               | 0   cos(θ) -sin(θ)|
               | 0   sin(θ)  cos(θ)|
        """
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        return Matrix3x3(np.array([[1, 0, 0], [0, c, -s], [0, s, c]], dtype=np.float64))

    @staticmethod
    def rotation_y(angle_rad: float) -> "Matrix3x3":
        """
        Rotation matrix around the Y-axis by angle θ (radians):
          Ry = | cos(θ)  0  sin(θ)|
               |   0     1    0   |
               |-sin(θ)  0  cos(θ)|
        """
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        return Matrix3x3(np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], dtype=np.float64))

    @staticmethod
    def rotation_z(angle_rad: float) -> "Matrix3x3":
        """
        Rotation matrix around the Z-axis by angle θ (radians):
          Rz = | cos(θ) -sin(θ)  0|
               | sin(θ)  cos(θ)  0|
               |   0       0     1|
        """
        c, s = math.cos(angle_rad), math.sin(angle_rad)
        return Matrix3x3(np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], dtype=np.float64))

    @staticmethod
    def scale(sx: float, sy: float, sz: float) -> "Matrix3x3":
        """Diagonal scaling matrix."""
        return Matrix3x3(np.diag([sx, sy, sz]).astype(np.float64))

    # ------------------------------------------------------------------
    # Operations
    # ------------------------------------------------------------------

    def transpose(self) -> "Matrix3x3":
        """Transpose:  (Mᵀ)ij = Mji"""
        return Matrix3x3(self._data.T.copy())

    def determinant(self) -> float:
        """Scalar determinant of the 3×3 matrix."""
        return float(np.linalg.det(self._data))

    def inverse(self) -> "Matrix3x3":
        """
        Matrix inverse M⁻¹ such that M * M⁻¹ = I.
        Raises numpy.linalg.LinAlgError if the matrix is singular.
        """
        return Matrix3x3(np.linalg.inv(self._data))

    def transform_vector(self, v: Vector3) -> Vector3:
        """Apply this matrix as a linear transform to a Vector3:  result = M * v"""
        result = self._data @ v.array
        return Vector3.from_array(result)

    def __matmul__(self, other: "Matrix3x3") -> "Matrix3x3":
        """Matrix multiplication:  A @ B"""
        return Matrix3x3(self._data @ other._data)

    def __mul__(self, scalar: float) -> "Matrix3x3":
        return Matrix3x3(self._data * scalar)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Matrix3x3):
            return NotImplemented
        return np.allclose(self._data, other._data)

    def __repr__(self) -> str:
        return f"Matrix3x3(\n{self._data}\n)"
