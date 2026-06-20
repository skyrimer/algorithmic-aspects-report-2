"""Spatial-query backends and a backend-agnostic DBSCAN implementation.

The package exists to compare three ways of answering the *range query* that
DBSCAN relies on -- "give me every point within `epsilon` of point i":

* :class:`~spatial_algo.indices.LinearIndex`  -- brute force, O(N) per query.
* :class:`~spatial_algo.indices.QuadtreeIndex` -- recursive 2D space partition.
* :class:`~spatial_algo.indices.BoxGraphIndex` -- uniform grid of epsilon-sized cells.

All three expose the same :class:`~spatial_algo.indices.SpatialIndex` interface
so :func:`~spatial_algo.dbscan.dbscan` can run unchanged on any of them.
"""

from spatial_algo.indices import (
    BoxGraphIndex,
    LinearIndex,
    QuadtreeIndex,
    SpatialIndex,
)

__all__ = [
    "SpatialIndex",
    "LinearIndex",
    "QuadtreeIndex",
    "BoxGraphIndex",
    "INDEX_BACKENDS",
]

#: Maps a friendly name to the index class, in the order we report them.
INDEX_BACKENDS: dict[str, type[SpatialIndex]] = {
    "Linear": LinearIndex,
    "Quadtree": QuadtreeIndex,
    "Box-graph": BoxGraphIndex,
}
