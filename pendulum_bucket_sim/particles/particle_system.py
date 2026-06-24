"""
particles/particle_system.py
============================
Structure of Arrays (SoA) particle pool with integrated spatial hashing.

Design Goals
------------
1. SoA layout  — flat NumPy arrays maximise CPU cache locality and allow
   the kinematics integrator to run as single vectorised NumPy expressions.
2. Pool allocator — a free-list enables O(1) emit/kill without memory
   reallocation. The pool is pre-allocated once at startup.
3. SPH-ready fields — density, pressure, and smoothing-length arrays are
   pre-allocated so future SPH passes add zero allocation overhead.
4. SpatialHash — a compact grid hash built each frame in O(N) supports
   O(k) average-case radius queries needed by SPH density estimation.

SoA Array Layout (all arrays share the same index space 0..MAX_N-1):
    positions       (MAX_N, 3)  float32  — world-space XYZ
    velocities      (MAX_N, 3)  float32  — m/s XYZ
    colors          (MAX_N, 4)  float32  — RGBA in [0, 1]
    masses          (MAX_N,)    float32  — kg
    radii           (MAX_N,)    float32  — m  (droplet radius, used for drag)
    ages            (MAX_N,)    float32  — seconds since emission
    active          (MAX_N,)    bool     — pool slot occupied flag
    # SPH extension fields (unused until Phase 7+)
    densities       (MAX_N,)    float32  — kg/m³
    pressures       (MAX_N,)    float32  — Pa
    smoothing_h     (MAX_N,)    float32  — SPH smoothing length h (m)
"""

from __future__ import annotations

import math
from collections import deque
from typing import Optional, Tuple

import numpy as np

from config import ParticleConfig


# ---------------------------------------------------------------------------
# SpatialHash
# ---------------------------------------------------------------------------

class SpatialHash:
    """
    Uniform-grid spatial hash for O(1) average-case nearest-neighbour queries.

    Algorithm — "Compact Hashing" (Teschner et al., 2003):
      Build:
        For each active particle i at position p:
          cell = floor(p / cell_size)
          bucket = hash(cell) mod TABLE_SIZE
          table[bucket].append(i)
        Complexity: O(N)

      Query (radius r search around point q):
        Determine the range of cells overlapping the AABB of the search ball:
          [floor((q - r) / h), ceil((q + r) / h)]
        For each cell in that range, retrieve all particle indices from the
        hash table, then filter by true Euclidean distance.
        Complexity: O(27k) average where k = mean particles per cell.

    Hash function (universal spatial hash with large primes):
        h(ix, iy, iz) = (ix·p1 XOR iy·p2 XOR iz·p3) mod TABLE_SIZE
    where p1=73856093, p2=19349663, p3=83492791.

    Args:
        cell_size:   Side length of each grid cell (m). Set equal to the
                     SPH smoothing length h for optimal SPH performance.
        table_size:  Hash table capacity. Power of 2 preferred. Should be
                     larger than expected particle count to minimise collisions.
    """

    _P1: int = 73_856_093
    _P2: int = 19_349_663
    _P3: int = 83_492_791

    def __init__(self, cell_size: float = 0.05, table_size: int = 262_144) -> None:
        if cell_size <= 0.0:
            raise ValueError(f"cell_size must be positive, got {cell_size}.")
        self.cell_size: float = cell_size
        self.table_size: int = table_size
        # The hash table: list of particle-index lists, one per bucket.
        self._table: list[list[int]] = [[] for _ in range(table_size)]
        self._built: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _hash_cell(self, ix: int, iy: int, iz: int) -> int:
        """Map integer cell coordinates to a flat bucket index."""
        return int((ix * self._P1 ^ iy * self._P2 ^ iz * self._P3) % self.table_size)

    def _world_to_cell(self, pos: np.ndarray) -> Tuple[int, int, int]:
        """Convert a world-space position to integer cell coordinates."""
        h = self.cell_size
        return (int(math.floor(pos[0] / h)),
                int(math.floor(pos[1] / h)),
                int(math.floor(pos[2] / h)))

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self, positions: np.ndarray, active: np.ndarray) -> None:
        """
        Rebuild the hash table from scratch using current particle positions.

        Must be called once per physics frame before any queries.

        Args:
            positions:  (MAX_N, 3) float32 position array from ParticleSystem.
            active:     (MAX_N,)   bool    active-flag array from ParticleSystem.
        """
        # Clear all buckets
        for bucket in self._table:
            bucket.clear()

        h = self.cell_size
        active_indices = np.where(active)[0]

        for i in active_indices:
            pos = positions[i]
            ix = int(math.floor(pos[0] / h))
            iy = int(math.floor(pos[1] / h))
            iz = int(math.floor(pos[2] / h))
            bucket = self._hash_cell(ix, iy, iz)
            self._table[bucket].append(int(i))

        self._built = True

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query_radius(
        self,
        query_pos: np.ndarray,
        radius: float,
        positions: np.ndarray,
    ) -> np.ndarray:
        """
        Return indices of all active particles within `radius` of `query_pos`.

        The search visits all grid cells whose AABB intersects the query
        sphere, then filters by exact Euclidean distance.

        Args:
            query_pos:  (3,) world-space centre of the search sphere.
            radius:     Search radius (metres). Typically the SPH h value.
            positions:  The full (MAX_N, 3) position array.

        Returns:
            1-D integer array of particle indices within the radius.
        """
        if not self._built:
            raise RuntimeError("SpatialHash.build() must be called before querying.")

        h = self.cell_size
        r2 = radius * radius

        # Range of cells that overlap the search sphere
        ix_min = int(math.floor((query_pos[0] - radius) / h))
        ix_max = int(math.floor((query_pos[0] + radius) / h))
        iy_min = int(math.floor((query_pos[1] - radius) / h))
        iy_max = int(math.floor((query_pos[1] + radius) / h))
        iz_min = int(math.floor((query_pos[2] - radius) / h))
        iz_max = int(math.floor((query_pos[2] + radius) / h))

        candidates: list[int] = []
        for ix in range(ix_min, ix_max + 1):
            for iy in range(iy_min, iy_max + 1):
                for iz in range(iz_min, iz_max + 1):
                    bucket = self._hash_cell(ix, iy, iz)
                    candidates.extend(self._table[bucket])

        if not candidates:
            return np.empty(0, dtype=np.int64)

        # Exact distance filter (vectorised)
        cand_arr = np.array(candidates, dtype=np.int64)
        diff = positions[cand_arr] - query_pos  # (k, 3)
        dist_sq = np.einsum("ij,ij->i", diff, diff)  # (k,)
        mask = dist_sq <= r2
        return cand_arr[mask]

    def query_radius_batch(
        self,
        query_positions: np.ndarray,
        radius: float,
        positions: np.ndarray,
    ) -> list[np.ndarray]:
        """
        Run `query_radius` for each row in `query_positions`.

        Returns a list of index arrays, one per query point.
        This is the primary SPH density-estimation entry point.

        Args:
            query_positions: (M, 3) array of query centres.
            radius:          Search radius (metres).
            positions:       The full (MAX_N, 3) position array.

        Returns:
            List of length M, each element a 1-D int64 index array.
        """
        return [
            self.query_radius(query_positions[i], radius, positions)
            for i in range(len(query_positions))
        ]


# ---------------------------------------------------------------------------
# ParticleSystem
# ---------------------------------------------------------------------------

class ParticleSystem:
    """
    Pre-allocated, pool-managed, SoA particle container.

    Allocation strategy:
      - All arrays are allocated once with shape (capacity,) or (capacity, 3).
      - A free-list (deque) holds available indices. emit() pops from the
        front; kill() appends to the back. Both are O(1).
      - 'active' bool array acts as a fast validity mask for NumPy operations.

    SPH readiness:
      The 'densities', 'pressures', and 'smoothing_h' arrays are pre-allocated
      as zero-filled float32 arrays. Future SPH phases write into them directly
      without requiring any structural changes to this class.

    Thread safety:
      Not thread-safe by design. The simulation runs a single-threaded physics
      loop as specified in the architecture. The Numba parallel pass in Phase 7
      will use the raw NumPy arrays directly, bypassing this class's methods.
    """

    def __init__(self, capacity: int = ParticleConfig.MAX_PARTICLES) -> None:
        if capacity <= 0:
            raise ValueError(f"Capacity must be positive, got {capacity}.")

        self.capacity: int = capacity

        # ── SoA core arrays ───────────────────────────────────────────────
        self.positions   = np.zeros((capacity, 3), dtype=np.float32)
        self.velocities  = np.zeros((capacity, 3), dtype=np.float32)
        self.colors      = np.zeros((capacity, 4), dtype=np.float32)
        self.masses      = np.zeros(capacity,      dtype=np.float32)
        self.radii       = np.zeros(capacity,      dtype=np.float32)
        self.ages        = np.zeros(capacity,      dtype=np.float32)
        self.active      = np.zeros(capacity,      dtype=bool)

        # ── SPH extension fields (pre-allocated, unused until Phase 7+) ───
        self.densities   = np.zeros(capacity, dtype=np.float32)
        self.pressures   = np.zeros(capacity, dtype=np.float32)
        self.smoothing_h = np.full(capacity, 0.05, dtype=np.float32)

        # ── Pool allocator free-list ───────────────────────────────────────
        # All indices start free.
        self._free_list: deque[int] = deque(range(capacity))
        self._active_count: int = 0

    # ------------------------------------------------------------------
    # Properties
    # ------------------------------------------------------------------

    @property
    def active_count(self) -> int:
        """Number of currently live particles."""
        return self._active_count

    @property
    def is_full(self) -> bool:
        """True when the pool is exhausted."""
        return len(self._free_list) == 0

    @property
    def active_indices(self) -> np.ndarray:
        """Return a 1-D int64 array of all active slot indices."""
        return np.where(self.active)[0]

    # ------------------------------------------------------------------
    # Emission
    # ------------------------------------------------------------------

    def emit(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        color: np.ndarray,
        mass: float,
        radius: float,
        smoothing_h: float = 0.05,
    ) -> Optional[int]:
        """
        Allocate one particle from the free pool and initialise it.

        Args:
            position:    (3,) world-space XYZ in metres.
            velocity:    (3,) initial velocity in m/s.
            color:       (4,) RGBA colour in [0, 1].
            mass:        Particle mass in kg.
            radius:      Droplet radius in metres (used for drag area).
            smoothing_h: SPH smoothing length h (pre-populated for future use).

        Returns:
            The integer slot index that was allocated, or None if the pool
            is full (caller must handle gracefully).
        """
        if self.is_full:
            return None

        idx = self._free_list.popleft()

        self.positions[idx]   = position
        self.velocities[idx]  = velocity
        self.colors[idx]      = color
        self.masses[idx]      = mass
        self.radii[idx]       = radius
        self.ages[idx]        = 0.0
        self.active[idx]      = True
        self.densities[idx]   = 0.0
        self.pressures[idx]   = 0.0
        self.smoothing_h[idx] = smoothing_h

        self._active_count += 1
        return idx

    def emit_batch(
        self,
        positions: np.ndarray,
        velocities: np.ndarray,
        colors: np.ndarray,
        masses: np.ndarray,
        radii: np.ndarray,
    ) -> np.ndarray:
        """
        Emit multiple particles at once. Fills as many as the pool allows.

        Args:
            positions:   (N, 3) float32
            velocities:  (N, 3) float32
            colors:      (N, 4) float32
            masses:      (N,)   float32
            radii:       (N,)   float32

        Returns:
            1-D int64 array of successfully allocated indices.
            May be shorter than N if the pool is nearly full.
        """
        n_request = len(positions)
        n_available = len(self._free_list)
        n_emit = min(n_request, n_available)

        if n_emit == 0:
            return np.empty(0, dtype=np.int64)

        indices = np.array(
            [self._free_list.popleft() for _ in range(n_emit)], dtype=np.int64
        )

        self.positions[indices]  = positions[:n_emit]
        self.velocities[indices] = velocities[:n_emit]
        self.colors[indices]     = colors[:n_emit]
        self.masses[indices]     = masses[:n_emit]
        self.radii[indices]      = radii[:n_emit]
        self.ages[indices]       = 0.0
        self.active[indices]     = True

        self._active_count += n_emit
        return indices

    # ------------------------------------------------------------------
    # Deallocation
    # ------------------------------------------------------------------

    def kill(self, index: int) -> None:
        """
        Deactivate a single particle and return its slot to the free pool.
        """
        if not self.active[index]:
            return
        self.active[index] = False
        self._free_list.append(index)
        self._active_count -= 1

    def kill_batch(self, indices: np.ndarray) -> None:
        """
        Deactivate multiple particles at once. O(k) where k = len(indices).
        Used by the collision engine to retire impacted particles en masse.
        """
        if len(indices) == 0:
            return
        # Filter out any already-inactive indices to prevent double-free
        valid = indices[self.active[indices]]
        if len(valid) == 0:
            return
        self.active[valid] = False
        self._free_list.extend(valid.tolist())
        self._active_count -= len(valid)

    def kill_all(self) -> None:
        """Reset the entire pool — useful for simulation restart."""
        self.active[:] = False
        self._free_list = deque(range(self.capacity))
        self._active_count = 0

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def memory_usage_bytes(self) -> int:
        """Return total bytes consumed by all SoA arrays."""
        arrays = [
            self.positions, self.velocities, self.colors,
            self.masses, self.radii, self.ages, self.active,
            self.densities, self.pressures, self.smoothing_h,
        ]
        return sum(a.nbytes for a in arrays)

    def __repr__(self) -> str:
        mb = self.memory_usage_bytes() / (1024 ** 2)
        return (
            f"ParticleSystem(capacity={self.capacity}, "
            f"active={self._active_count}, "
            f"memory={mb:.1f} MB)"
        )
