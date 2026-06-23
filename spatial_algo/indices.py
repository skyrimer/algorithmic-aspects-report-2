"""Spatial indices that answer DBSCAN's epsilon range query.

Every index is built once over a fixed point cloud (the *initialisation* phase
we time separately) and then answers many ``region_query`` calls (the *query*
phase). Keeping a single :class:`SpatialIndex` interface lets the benchmark swap
backends without touching the clustering code.

A query returns the indices of all points within Euclidean distance ``epsilon``
of the query point, *including the query point itself* -- this is the standard
DBSCAN neighbourhood, so a core point needs ``minpts`` neighbours counting
itself.

Every backend receives the point cloud as the **same** plain Python list of
``(x, y)`` tuples (built once, outside any index, from the raw array). Sharing
that representation means all three pay the *identical* per-element access cost in
their distance loops, so a timing difference reflects only the data structure --
not NumPy-vs-list indexing speed. Distance computation is pure Python throughout.

Build costs (the only structure-specific work, measured as init time):
  - LinearIndex   -- O(1): keeps a reference to the shared list; builds nothing.
  - BoxGraphIndex -- O(N): builds the uniform grid.
  - QuadtreeIndex -- O(N log N): builds the tree.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

Coords = list[tuple[float, float]]


class SpatialIndex(ABC):
    """Common interface for the three range-query backends.

    Parameters
    ----------
    coords:
        Shared ``list`` of ``(x, y)`` tuples. Stored by reference; the base class
        does no further work so that LinearIndex truly pays O(1) to initialise.
    epsilon:
        Neighbourhood radius fixed at construction time.
    """

    def __init__(self, coords: Coords, epsilon: float) -> None:
        self.coords = coords          # shared list reference — O(1), no copy
        self.epsilon = float(epsilon)
        self.n = len(coords)

    @abstractmethod
    def region_query(self, i: int) -> list[int]:
        """Return indices of all points within ``epsilon`` of point ``i``.

        The result includes ``i`` itself.
        """
        raise NotImplementedError


class LinearIndex(SpatialIndex):
    """Brute-force O(N²) backend.

    Initialisation is O(1): it keeps a reference to the shared coordinate list and
    builds no structure at all. Every query then walks the full list with a
    pure-Python loop, so the total cost over N queries is O(N²).
    """

    def region_query(self, i: int) -> list[int]:
        coords = self.coords
        qx, qy = coords[i]
        eps2 = self.epsilon * self.epsilon
        result = []
        for j, (px, py) in enumerate(coords):
            dx = px - qx
            dy = py - qy
            if dx * dx + dy * dy <= eps2:
                result.append(j)
        return result


class _QuadNode:
    """A node of the quadtree: either holds points or has four children."""

    __slots__ = ("x0", "y0", "x1", "y1", "indices", "children")

    def __init__(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.x0 = x0
        self.y0 = y0
        self.x1 = x1
        self.y1 = y1
        self.indices: list[int] | None = []
        self.children: list[_QuadNode] | None = None


class QuadtreeIndex(SpatialIndex):
    """Point quadtree: recursively split space into four quadrants.

    Build cost is O(N log N) for well-spread data. Queries are O(log N) plus the
    handful of candidates that survive bounding-box pruning, refined by a
    pure-Python distance loop.
    """

    def __init__(
        self,
        coords: Coords,
        epsilon: float,
        capacity: int = 16,
        min_cell: float | None = None,
    ) -> None:
        super().__init__(coords, epsilon)
        self.capacity = capacity
        self.min_cell = epsilon / 8.0 if min_cell is None else min_cell

        if self.n == 0:
            self.root = _QuadNode(0.0, 0.0, 0.0, 0.0)
            return

        xs = [p[0] for p in self.coords]
        ys = [p[1] for p in self.coords]
        pad = 1e-9
        self.root = _QuadNode(
            min(xs) - pad,
            min(ys) - pad,
            max(xs) + pad,
            max(ys) + pad,
        )
        for idx in range(self.n):
            self._insert(self.root, idx)

    def _insert(self, node: _QuadNode, idx: int) -> None:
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
        px, py = self.coords[idx]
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

    def region_query(self, i: int) -> list[int]:
        coords = self.coords
        qx, qy = coords[i]
        eps = self.epsilon
        eps2 = eps * eps
        qx0, qy0, qx1, qy1 = qx - eps, qy - eps, qx + eps, qy + eps

        candidates: list[int] = []
        stack: list[_QuadNode] = [self.root]
        while stack:
            node = stack.pop()
            if node.x1 < qx0 or node.x0 > qx1 or node.y1 < qy0 or node.y0 > qy1:
                continue
            if node.children is not None:
                stack.extend(node.children)
            elif node.indices:
                candidates.extend(node.indices)

        result = []
        for j in candidates:
            px, py = coords[j]
            dx = px - qx
            dy = py - qy
            if dx * dx + dy * dy <= eps2:
                result.append(j)
        return result


class BoxGraphIndex(SpatialIndex):
    """Uniform grid ("box graph") with cells of side ``epsilon``.

    Build cost is O(N). Each query touches a fixed 3×3 block of cells, so work is
    proportional only to the points in that neighbourhood — O(1) per query under
    constant density — refined by a pure-Python distance loop.
    """

    def __init__(self, coords: Coords, epsilon: float) -> None:
        super().__init__(coords, epsilon)
        self.cells: dict[tuple[int, int], list[int]] = {}
        self._cell_keys: list[tuple[int, int]] = []

        if self.n == 0:
            self._ox = 0.0
            self._oy = 0.0
            return

        self._ox = min(p[0] for p in self.coords)
        self._oy = min(p[1] for p in self.coords)

        for idx, (px, py) in enumerate(self.coords):
            key = (
                int(math.floor((px - self._ox) / epsilon)),
                int(math.floor((py - self._oy) / epsilon)),
            )
            self._cell_keys.append(key)
            bucket = self.cells.get(key)
            if bucket is None:
                self.cells[key] = [idx]
            else:
                bucket.append(idx)

    def region_query(self, i: int) -> list[int]:
        coords = self.coords
        cx, cy = self._cell_keys[i]
        qx, qy = coords[i]
        eps2 = self.epsilon * self.epsilon

        candidates: list[int] = []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                bucket = self.cells.get((cx + dx, cy + dy))
                if bucket:
                    candidates.extend(bucket)

        result = []
        for j in candidates:
            px, py = coords[j]
            dx_ = px - qx
            dy_ = py - qy
            if dx_ * dx_ + dy_ * dy_ <= eps2:
                result.append(j)
        return result
