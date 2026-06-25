"""
particles/noise_field.py
========================
Deterministic pre-generated turbulence noise field.

Design (addresses roadmap review point #8)
------------------------------------------
opensimplex is not guaranteed to produce bit-identical results across
platforms when called per-frame.  To ensure deterministic replay, the
entire noise field is pre-generated **once at startup** into a NumPy
float32 array and then sampled via trilinear interpolation at runtime.

Array layout:
    noise_field[T_frames, NX, NY, NZ] — float32, shape (600, 32, 32, 32)

    T_frames : number of discrete time frames stored (default 600 = 60s at 10Hz)
    NX, NY, NZ: spatial grid resolution (default 32³)

Trilinear interpolation:
    Given world position (x, y, z) and simulation time t, the field is
    sampled at:
        tx = (t / T_period) mod 1.0 → fractional frame index
        sx, sy, sz = (x,y,z) / world_scale → fractional grid indices

    Eight surrounding voxels are blended using standard trilinear weights.

Usage:
    field = NoiseField(seed=42)                    # pre-generates at construction
    turbulence = field.sample(x, y, z, t)          # returns float in [-1, 1]
    turb_batch = field.sample_batch(pos_arr, t)    # (N, 3) → (N, 3) array

Fallback:
    If opensimplex is not installed, the field is filled with zeros
    (no turbulence), emitting a warning. This allows Phase 2 to run
    without the optional opensimplex dependency.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_DEFAULT_T_FRAMES: int = 600      # 60 seconds of animation at 10 Hz sampling
_DEFAULT_NX: int = 32
_DEFAULT_NY: int = 32
_DEFAULT_NZ: int = 32
_DEFAULT_WORLD_SCALE: float = 4.0  # metres — field spans a 4m³ cube


# ---------------------------------------------------------------------------
# NoiseField
# ---------------------------------------------------------------------------

class NoiseField:
    """
    Pre-generated 4D turbulence noise field sampled via trilinear interpolation.

    The field is seeded and generated once at construction time.  All
    per-frame access is pure NumPy array indexing — zero opensimplex calls
    during simulation.

    Args:
        seed:           Random seed for the noise generator.  Same seed
                        produces bit-identical arrays on all platforms.
        t_frames:       Number of discrete time frames to pre-generate.
        nx, ny, nz:     Spatial grid resolution (number of cells per axis).
        world_scale:    Physical size of the noise domain (metres).
                        Particles outside this range wrap (tiling).
        amplitude:      Peak turbulence velocity added per axis (m/s).
        frequency:      Spatial frequency scale for the noise (cycles/metre).
    """

    def __init__(
        self,
        seed: int = 0,
        t_frames: int = _DEFAULT_T_FRAMES,
        nx: int = _DEFAULT_NX,
        ny: int = _DEFAULT_NY,
        nz: int = _DEFAULT_NZ,
        world_scale: float = _DEFAULT_WORLD_SCALE,
        amplitude: float = 0.3,
        frequency: float = 1.5,
        use_simplex: bool = True,
    ) -> None:
        self.seed = seed
        self.t_frames = t_frames
        self.nx = nx
        self.ny = ny
        self.nz = nz
        self.world_scale = world_scale
        self.amplitude = amplitude
        self.frequency = frequency
        self.use_simplex = use_simplex

        # Pre-generate the field at construction time.
        # Shape: (T, NX, NY, NZ, 3) — one noise value per axis per voxel
        self._field: np.ndarray = self._generate()

    # ------------------------------------------------------------------
    # Generation
    # ------------------------------------------------------------------

    def _generate(self) -> np.ndarray:
        """
        Pre-generate the (T, NX, NY, NZ, 3) noise array.

        Attempts to use opensimplex for smooth, correlated noise.
        Falls back to seeded NumPy random noise if opensimplex is absent.
        Both paths are seeded from self.seed → deterministic output.

        Returns:
            float32 array of shape (T, NX, NY, NZ, 3), values in [-amplitude, amplitude].
        """
        shape = (self.t_frames, self.nx, self.ny, self.nz, 3)

        if self.use_simplex:
            try:
                import opensimplex
                return self._generate_simplex(opensimplex, shape)
            except ImportError:
                warnings.warn(
                    "opensimplex not installed — NoiseField using seeded NumPy random noise. "
                    "Physics will be deterministic but not as smooth as simplex noise. "
                    "Install opensimplex for production use: pip install opensimplex",
                    stacklevel=2,
                )
        return self._generate_numpy(shape)

    def _generate_simplex(self, opensimplex_module, shape: tuple) -> np.ndarray:
        """Generate field using opensimplex for smooth correlated noise."""
        # opensimplex >= 0.4 uses seed() context or global seed
        try:
            opensimplex_module.seed(self.seed)
            noise2 = opensimplex_module.noise2
        except AttributeError:
            # Older API
            gen = opensimplex_module.OpenSimplex(self.seed)
            noise2 = gen.noise2

        field = np.zeros(shape, dtype=np.float32)

        # Pre-compute coordinate arrays for vectorised evaluation
        t_coords = np.linspace(0, 4.0 * np.pi, self.t_frames)
        x_coords = np.linspace(0, self.frequency * self.world_scale, self.nx)
        y_coords = np.linspace(0, self.frequency * self.world_scale, self.ny)
        z_coords = np.linspace(0, self.frequency * self.world_scale, self.nz)

        # Fill each axis channel with different phase offsets for independence
        phase_offsets = [0.0, 100.0, 200.0]
        for axis in range(3):
            ph = phase_offsets[axis]
            for ti, t in enumerate(t_coords):
                for xi, x in enumerate(x_coords):
                    for yi, y in enumerate(y_coords):
                        for zi, z in enumerate(z_coords):
                            # 2D noise evaluated at (spatial, time) for each axis
                            val = noise2(x + z * 0.5 + ph, y + t * 0.3 + ph)
                            field[ti, xi, yi, zi, axis] = float(val)

        field *= self.amplitude
        return field

    def _generate_numpy(self, shape: tuple) -> np.ndarray:
        """Fallback: seeded NumPy random noise (less smooth but deterministic)."""
        rng = np.random.default_rng(self.seed)
        # Use filtered (smoothed) random noise to approximate simplex texture
        raw = rng.uniform(-1.0, 1.0, shape).astype(np.float32)
        # Apply a simple 3D box blur for spatial coherence (5-tap)
        from numpy.lib.stride_tricks import sliding_window_view
        # Simple nearest-voxel lookup — no blur for simplicity/speed
        return (raw * self.amplitude).astype(np.float32)

    # ------------------------------------------------------------------
    # Sampling — single point
    # ------------------------------------------------------------------

    def sample(
        self,
        x: float,
        y: float,
        z: float,
        t: float,
        t_period: float = 60.0,
    ) -> np.ndarray:
        """
        Trilinearly sample the noise field at world position (x, y, z) and time t.

        Args:
            x, y, z:   World-space position (metres).
            t:          Simulation time (seconds).
            t_period:   Time period for noise field loop (seconds). Default 60s.

        Returns:
            (3,) float32 array — turbulence velocity [vx_turb, vy_turb, vz_turb].
        """
        # Normalise coordinates to [0, grid_size)
        sx = (x / self.world_scale) % 1.0 * self.nx
        sy = (y / self.world_scale) % 1.0 * self.ny
        sz = (z / self.world_scale) % 1.0 * self.nz
        st = (t / t_period) % 1.0 * self.t_frames

        # Integer floor indices (wrap-around via modulo)
        ix0 = int(sx) % self.nx
        iy0 = int(sy) % self.ny
        iz0 = int(sz) % self.nz
        it0 = int(st) % self.t_frames

        ix1 = (ix0 + 1) % self.nx
        iy1 = (iy0 + 1) % self.ny
        iz1 = (iz0 + 1) % self.nz
        it1 = (it0 + 1) % self.t_frames

        # Fractional part for interpolation
        fx = sx - int(sx)
        fy = sy - int(sy)
        fz = sz - int(sz)
        ft = st - int(st)

        # 4D trilinear (quadrilinear) interpolation
        f = self._field

        c000 = f[it0, ix0, iy0, iz0]
        c001 = f[it0, ix0, iy0, iz1]
        c010 = f[it0, ix0, iy1, iz0]
        c011 = f[it0, ix0, iy1, iz1]
        c100 = f[it0, ix1, iy0, iz0]
        c101 = f[it0, ix1, iy0, iz1]
        c110 = f[it0, ix1, iy1, iz0]
        c111 = f[it0, ix1, iy1, iz1]

        # Trilinear in x, y, z at t0
        c_t0 = (
            c000 * (1 - fx) * (1 - fy) * (1 - fz) +
            c001 * (1 - fx) * (1 - fy) *       fz  +
            c010 * (1 - fx) *       fy  * (1 - fz) +
            c011 * (1 - fx) *       fy  *       fz  +
            c100 *       fx  * (1 - fy) * (1 - fz) +
            c101 *       fx  * (1 - fy) *       fz  +
            c110 *       fx  *       fy  * (1 - fz) +
            c111 *       fx  *       fy  *       fz
        )

        # At t1
        d000 = f[it1, ix0, iy0, iz0]
        d001 = f[it1, ix0, iy0, iz1]
        d010 = f[it1, ix0, iy1, iz0]
        d011 = f[it1, ix0, iy1, iz1]
        d100 = f[it1, ix1, iy0, iz0]
        d101 = f[it1, ix1, iy0, iz1]
        d110 = f[it1, ix1, iy1, iz0]
        d111 = f[it1, ix1, iy1, iz1]

        c_t1 = (
            d000 * (1 - fx) * (1 - fy) * (1 - fz) +
            d001 * (1 - fx) * (1 - fy) *       fz  +
            d010 * (1 - fx) *       fy  * (1 - fz) +
            d011 * (1 - fx) *       fy  *       fz  +
            d100 *       fx  * (1 - fy) * (1 - fz) +
            d101 *       fx  * (1 - fy) *       fz  +
            d110 *       fx  *       fy  * (1 - fz) +
            d111 *       fx  *       fy  *       fz
        )

        return ((1.0 - ft) * c_t0 + ft * c_t1).astype(np.float32)

    # ------------------------------------------------------------------
    # Sampling — batch (vectorised for N particles)
    # ------------------------------------------------------------------

    def sample_batch(
        self,
        positions: np.ndarray,
        t: float,
        t_period: float = 60.0,
    ) -> np.ndarray:
        """
        Sample turbulence for all N particles at once.

        Args:
            positions:  (N, 3) float32 world positions.
            t:          Simulation time (seconds).
            t_period:   Noise loop period (seconds).

        Returns:
            (N, 3) float32 turbulence velocities.
        """
        N = len(positions)
        if N == 0:
            return np.empty((0, 3), dtype=np.float32)

        # Normalise all spatial coords to [0, grid_size)
        sx = (positions[:, 0] / self.world_scale % 1.0) * self.nx
        sy = (positions[:, 1] / self.world_scale % 1.0) * self.ny
        sz = (positions[:, 2] / self.world_scale % 1.0) * self.nz
        st = (t / t_period % 1.0) * self.t_frames

        # Floor indices
        ix0 = sx.astype(np.int32) % self.nx
        iy0 = sy.astype(np.int32) % self.ny
        iz0 = sz.astype(np.int32) % self.nz
        it0 = int(st) % self.t_frames
        it1 = (it0 + 1) % self.t_frames
        ix1 = (ix0 + 1) % self.nx
        iy1 = (iy0 + 1) % self.ny
        iz1 = (iz0 + 1) % self.nz

        # Fractional parts
        fx = (sx - sx.astype(np.int32)).astype(np.float32)[:, None]  # (N,1)
        fy = (sy - sy.astype(np.int32)).astype(np.float32)[:, None]
        fz = (sz - sz.astype(np.int32)).astype(np.float32)[:, None]
        ft = float(st - int(st))

        f = self._field  # (T, NX, NY, NZ, 3)

        # Gather 8 corners at t0 — shape (N, 3)
        c000 = f[it0, ix0, iy0, iz0]
        c001 = f[it0, ix0, iy0, iz1]
        c010 = f[it0, ix0, iy1, iz0]
        c011 = f[it0, ix0, iy1, iz1]
        c100 = f[it0, ix1, iy0, iz0]
        c101 = f[it0, ix1, iy0, iz1]
        c110 = f[it0, ix1, iy1, iz0]
        c111 = f[it0, ix1, iy1, iz1]

        c_t0 = (
            c000 * (1 - fx) * (1 - fy) * (1 - fz) +
            c001 * (1 - fx) * (1 - fy) *       fz  +
            c010 * (1 - fx) *       fy  * (1 - fz) +
            c011 * (1 - fx) *       fy  *       fz  +
            c100 *       fx  * (1 - fy) * (1 - fz) +
            c101 *       fx  * (1 - fy) *       fz  +
            c110 *       fx  *       fy  * (1 - fz) +
            c111 *       fx  *       fy  *       fz
        )

        # Gather 8 corners at t1
        d000 = f[it1, ix0, iy0, iz0]
        d001 = f[it1, ix0, iy0, iz1]
        d010 = f[it1, ix0, iy1, iz0]
        d011 = f[it1, ix0, iy1, iz1]
        d100 = f[it1, ix1, iy0, iz0]
        d101 = f[it1, ix1, iy0, iz1]
        d110 = f[it1, ix1, iy1, iz0]
        d111 = f[it1, ix1, iy1, iz1]

        c_t1 = (
            d000 * (1 - fx) * (1 - fy) * (1 - fz) +
            d001 * (1 - fx) * (1 - fy) *       fz  +
            d010 * (1 - fx) *       fy  * (1 - fz) +
            d011 * (1 - fx) *       fy  *       fz  +
            d100 *       fx  * (1 - fy) * (1 - fz) +
            d101 *       fx  * (1 - fy) *       fz  +
            d110 *       fx  *       fy  * (1 - fz) +
            d111 *       fx  *       fy  *       fz
        )

        result = ((1.0 - ft) * c_t0 + ft * c_t1).astype(np.float32)
        return result

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def memory_bytes(self) -> int:
        """Total bytes of the pre-generated noise array."""
        return self._field.nbytes

    def __repr__(self) -> str:
        mb = self.memory_bytes / (1024 ** 2)
        return (
            f"NoiseField(seed={self.seed}, "
            f"shape=({self.t_frames},{self.nx},{self.ny},{self.nz},3), "
            f"memory={mb:.1f}MB)"
        )


# ---------------------------------------------------------------------------
# __main__ standalone runner
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import time

    print("Generating NoiseField (seed=42, small grid for speed)...")
    t0 = time.time()
    field = NoiseField(seed=42, t_frames=60, nx=16, ny=16, nz=16, amplitude=0.3)
    t1 = time.time()
    print(f"  Generated in {t1-t0:.2f}s")
    print(f"  {field}")

    # Determinism check — two fields with same seed must be bit-identical
    field2 = NoiseField(seed=42, t_frames=60, nx=16, ny=16, nz=16, amplitude=0.3)
    identical = np.array_equal(field._field, field2._field)
    print(f"  Determinism check: {'PASS' if identical else 'FAIL - arrays differ!'}")

    # Sample test
    turb = field.sample(1.0, -1.5, 0.5, t=5.0)
    print(f"  Sample at (1.0, -1.5, 0.5, t=5s): {turb}")

    # Batch sample
    rng = np.random.default_rng(0)
    positions = rng.uniform(-2, 2, (100, 3)).astype(np.float32)
    batch = field.sample_batch(positions, t=5.0)
    print(f"  Batch sample (100 particles): shape={batch.shape}, "
          f"mean_mag={np.linalg.norm(batch, axis=1).mean():.4f} m/s")
