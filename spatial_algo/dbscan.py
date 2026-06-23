"""Backend-agnostic DBSCAN.

The classic DBSCAN (Ester et al., 1996) with its single tunable swapped out:
neighbourhood lookups go through a :class:`~spatial_algo.indices.SpatialIndex`,
so the *only* thing that differs between runs is how the epsilon range query is
answered. That isolation is the whole point of the benchmark -- the clustering
logic, point order, and results are identical across backends.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from spatial_algo.indices import SpatialIndex  # region_query now returns list[int]

#: Label for points that belong to no cluster.
NOISE = -1
#: Internal sentinel for "not yet visited".
_UNCLASSIFIED = 0


def dbscan(index: SpatialIndex, minpts: int) -> NDArray[np.intp]:
    """Cluster the points held by ``index``.

    Parameters
    ----------
    index:
        A *built* spatial index over the point cloud. The radius lives on the
        index (``index.epsilon``); this function only needs ``minpts``.
    minpts:
        Minimum neighbourhood size (counting the point itself) for a point to be
        a core point.

    Returns
    -------
    labels:
        ``(N,)`` array. Cluster ids are ``1, 2, ...``; noise points are
        :data:`NOISE` (``-1``). Cluster numbering follows the order points are
        first reached, so it is identical for every backend.
    """
    n = index.n
    # Use a signed dtype: clusters are positive, NOISE is -1, 0 means unseen.
    labels = np.full(n, _UNCLASSIFIED, dtype=np.intp)
    cluster_id = 0

    for i in range(n):
        if labels[i] != _UNCLASSIFIED:
            continue

        neighbors = index.region_query(i)
        if len(neighbors) < minpts:
            labels[i] = NOISE
            continue

        cluster_id += 1
        _expand_cluster(index, labels, i, neighbors, cluster_id, minpts)

    return labels


def _expand_cluster(
    index: SpatialIndex,
    labels: NDArray[np.intp],
    seed: int,
    seed_neighbors: NDArray[np.intp],
    cluster_id: int,
    minpts: int,
) -> None:
    """Flood-fill a cluster outward from a core point ``seed``."""
    labels[seed] = cluster_id

    # A growable frontier of points to examine. We track membership in a set to
    # avoid pushing the same point twice, which would re-query it needlessly.
    queue: list[int] = list(seed_neighbors)
    queued = set(queue)
    queued.add(seed)

    head = 0
    while head < len(queue):
        point = queue[head]
        head += 1

        if labels[point] == NOISE:
            # Border point previously flagged as noise: claim it, but it cannot
            # extend the cluster further (it is not a core point).
            labels[point] = cluster_id
            continue
        if labels[point] != _UNCLASSIFIED:
            continue

        labels[point] = cluster_id
        point_neighbors = index.region_query(point)
        if len(point_neighbors) < minpts:
            continue  # density-reachable but not a core point itself

        for nb in point_neighbors:
            if nb not in queued:
                queued.add(nb)
                queue.append(nb)
