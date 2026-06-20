"""Spatial indices that answer DBSCAN's epsilon range query.

Every index is built once over a fixed point cloud (the *initialisation* phase
we time separately) and then answers many ``region_query`` calls (the *query*
phase). Keeping a single :class:`SpatialIndex` interface lets the benchmark swap
backends without touching the clustering code.

A query returns the indices of all points within Euclidean distance ``epsilon``
of the query point, *including the query point itself* -- this is the standard
DBSCAN neighbourhood, so a core point needs ``minpts`` neighbours counting
itself.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from numpy.typing import NDArray


class SpatialIndex(ABC):
    """Common interface for the three range-query backends.

    Parameters
    ----------
    points:
        ``(N, 2)`` array of 2D coordinates. Stored by reference; callers should
        not mutate it after building an index.
    epsilon:
        Neighbourhood radius. Some backends (the grid) bake this into their
        structure, so it is fixed at construction time.
    """

    def __init__(self, points: NDArray[np.float64], epsilon: float) -> None:
        self.points = np.ascontiguousarray(points, dtype=np.float64)
        self.epsilon = float(epsilon)
        self.n = self.points.shape[0]

    @abstractmethod
    def region_query(self, i: int) -> NDArray[np.intp]:
        """Return indices of all points within ``epsilon`` of point ``i``.

        The result includes ``i`` itself.
        """
        raise NotImplementedError


class LinearIndex(SpatialIndex):
    """Brute-force backend: compare the query point against every other point.

    Initialisation is essentially free (we only keep a reference to the points),
    which is exactly the baseline the assignment wants -- zero overhead up front,
    but an O(N) cost on every query, giving O(N^2) overall.
    """

    def region_query(self, i: int) -> NDArray[np.intp]:
        # Squared distances avoid a sqrt over the whole array; we compare
        # against epsilon^2 instead.
        deltas = self.points - self.points[i]
        sq_dist = np.einsum("ij,ij->i", deltas, deltas)
        return np.nonzero(sq_dist <= self.epsilon * self.epsilon)[0]


class _QuadNode:
    """A node of the quadtree: either holds points or has four children."""

    __slots__ = ("x0", "y0", "x1", "y1", "indices", "children")

    def __init__(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1
        # Point indices held directly in this node (only leaves keep these).
        self.indices: list[int] | None = []
        self.children: list[_QuadNode] | None = None


class QuadtreeIndex(SpatialIndex):
    """Point quadtree: recursively split space into four quadrants.

    A leaf splits once it holds more than ``capacity`` points (and the node is
    still larger than ``min_cell``, which stops infinite recursion when many
    points coincide). A range query walks the tree, pruning any quadrant whose
    bounding box cannot intersect the epsilon query box, then refines the
    surviving candidates by true Euclidean distance.

    Build cost is roughly O(N log N) for well-spread data; queries are O(log N)
    plus the handful of points that survive pruning.
    """

    def __init__(
        self,
        points: NDArray[np.float64],
        epsilon: float,
        capacity: int = 16,
        min_cell: float | None = None,
    ) -> None:
        super().__init__(points, epsilon)
        self.capacity = capacity
        # Below this cell size we stop subdividing to avoid pathological depth
        # when points are (near-)coincident. Default to a fraction of epsilon.
        self.min_cell = epsilon / 8.0 if min_cell is None else min_cell

        if self.n == 0:
            self.root = _QuadNode(0.0, 0.0, 0.0, 0.0)
            return

        # Pad the bounding box slightly so points on the max edge fall inside.
        xs, ys = self.points[:, 0], self.points[:, 1]
        pad = 1e-9 + 0.0
        self.root = _QuadNode(
            float(xs.min()) - pad,
            float(ys.min()) - pad,
            float(xs.max()) + pad,
            float(ys.max()) + pad,
        )
        for idx in range(self.n):
            self._insert(self.root, idx)

    def _insert(self, node: _QuadNode, idx: int) -> None:
        # Descend to the correct leaf iteratively to keep the call stack flat.
        while node.children is not None:
            node = self._child_for(node, idx)

        assert node.indices is not None
        node.indices.append(idx)

        width = node.x1 - node.x0
        if len(node.indices) > self.capacity and width > self.min_cell:
            self._subdivide(node)

    def _child_for(self, node: _QuadNode, idx: int) -> _QuadNode:
        assert node.children is not None
        midx = 0.5 * (node.x0 + node.x1)
        midy = 0.5 * (node.y0 + node.y1)
        px, py = self.points[idx]
        # children order: 0=SW, 1=SE, 2=NW, 3=NE
        east = px >= midx
        north = py >= midy
        return node.children[(2 if north else 0) + (1 if east else 0)]

    def _subdivide(self, node: _QuadNode) -> None:
        midx = 0.5 * (node.x0 + node.x1)
        midy = 0.5 * (node.y0 + node.y1)
        node.children = [
            _QuadNode(node.x0, node.y0, midx, midy),  # SW
            _QuadNode(midx, node.y0, node.x1, midy),  # SE
            _QuadNode(node.x0, midy, midx, node.y1),  # NW
            _QuadNode(midx, midy, node.x1, node.y1),  # NE
        ]
        held = node.indices or []
        node.indices = None
        for idx in held:
            self._insert(self._child_for(node, idx), idx)

    def region_query(self, i: int) -> NDArray[np.intp]:
        px, py = self.points[i]
        eps = self.epsilon
        qx0, qy0, qx1, qy1 = px - eps, py - eps, px + eps, py + eps

        candidates: list[int] = []
        stack: list[_QuadNode] = [self.root]
        while stack:
            node = stack.pop()
            # Prune: skip nodes whose box does not overlap the query box.
            if node.x1 < qx0 or node.x0 > qx1 or node.y1 < qy0 or node.y0 > qy1:
                continue
            if node.children is not None:
                stack.extend(node.children)
            elif node.indices:
                candidates.extend(node.indices)

        if not candidates:
            return np.empty(0, dtype=np.intp)

        cand = np.asarray(candidates, dtype=np.intp)
        deltas = self.points[cand] - self.points[i]
        sq_dist = np.einsum("ij,ij->i", deltas, deltas)
        return cand[sq_dist <= eps * eps]


class BoxGraphIndex(SpatialIndex):
    """Uniform grid ("box graph") with cells of side ``epsilon``.

    With cell side equal to ``epsilon``, every point within ``epsilon`` of a
    query point must lie in the query's own cell or one of the eight neighbours
    -- a fixed 3x3 block. Building the grid is O(N); each query touches a
    constant number of cells, so the work is proportional to the points that
    actually fall in that neighbourhood. For roughly uniform density this is the
    closest of the three to O(N) overall.
    """

    def __init__(self, points: NDArray[np.float64], epsilon: float) -> None:
        super().__init__(points, epsilon)
        self.cells: dict[tuple[int, int], list[int]] = {}
        if self.n == 0:
            self.origin = np.zeros(2, dtype=np.float64)
            return

        # Anchor the grid at the data minimum so cell coordinates stay small.
        self.origin = self.points.min(axis=0)
        self._cell_coords = np.floor(
            (self.points - self.origin) / self.epsilon
        ).astype(np.int64)
        for idx in range(self.n):
            key = (int(self._cell_coords[idx, 0]), int(self._cell_coords[idx, 1]))
            self.cells.setdefault(key, []).append(idx)

    def region_query(self, i: int) -> NDArray[np.intp]:
        cx, cy = int(self._cell_coords[i, 0]), int(self._cell_coords[i, 1])
        eps = self.epsilon

        candidates: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                bucket = self.cells.get((cx + dx, cy + dy))
                if bucket:
                    candidates.extend(bucket)

        cand = np.asarray(candidates, dtype=np.intp)
        deltas = self.points[cand] - self.points[i]
        sq_dist = np.einsum("ij,ij->i", deltas, deltas)
        return cand[sq_dist <= eps * eps]
