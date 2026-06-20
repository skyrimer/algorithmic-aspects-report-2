"""Synthetic dataset generation for the benchmark.

We want data that (a) actually clusters, so DBSCAN has something to find, and
(b) scales in a way that lets the *complexity classes* of the backends separate.

The subtle part is (b). If we kept a fixed number of clusters in a fixed-size
box, growing N would simply make that box denser, so the number of points within
``epsilon`` of any query point would grow ∝ N. Then *every* backend does O(N)
work per query and all three collapse to O(N^2) -- the spatial structures would
only ever win by a constant factor.

To expose the real complexity difference we instead hold **density constant**:
the number of clusters grows ∝ N and they are spread over a domain whose area
grows ∝ N (so its linear extent grows ∝ sqrt(N)), with cluster spread and the
noise rate held fixed. Each ``epsilon``-ball then contains O(1) points on
average regardless of N, so the per-query cost reflects the data structure
(O(N), O(log N), or O(1)) rather than a ballooning neighbourhood -- and the
totals separate into O(N^2), O(N log N), and O(N).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import make_blobs

def generate_dataset(
    n_points: int,
    *,
    points_per_cluster: int = 200,
    cluster_std: float = 1.0,
    cluster_spacing: float = 10.0,
    noise_fraction: float = 0.10,
    random_state: int = 42,
) -> NDArray[np.float64]:
    """Build a ``(n_points, 2)`` cloud of constant-density blobs plus noise.

    The number of blobs scales as ``n_blob / points_per_cluster`` and they are
    scattered over a square box whose area grows with the cluster count (side
    ∝ ``cluster_spacing * sqrt(n_clusters)``), keeping clusters-per-area -- and
    hence local density -- fixed as N grows. ``noise_fraction`` of the points are
    uniform outliers drawn from that same box. A fixed ``random_state`` keeps a
    given size reproducible across repeated timings.
    """
    if n_points <= 0:
        return np.empty((0, 2), dtype=np.float64)

    n_noise = int(round(n_points * noise_fraction))
    n_blob = n_points - n_noise

    # Cluster count grows with N; the box that holds the centres grows so that
    # clusters-per-area (and thus density) stays constant.
    n_clusters = max(1, round(n_blob / points_per_cluster))
    half_extent = 0.5 * cluster_spacing * np.sqrt(n_clusters)

    blobs, _ = make_blobs(
        n_samples=n_blob,
        centers=n_clusters,
        cluster_std=cluster_std,
        center_box=(-half_extent, half_extent),
        n_features=2,
        random_state=random_state,
    )
    blobs = blobs.astype(np.float64)

    if n_noise == 0:
        return blobs

    # Spread noise across the blobs' bounding box so outliers are interleaved
    # with real clusters; since the box scales with N, noise density is constant
    # too.
    lo = blobs.min(axis=0)
    hi = blobs.max(axis=0)
    rng = np.random.default_rng(random_state)
    noise = rng.uniform(low=lo, high=hi, size=(n_noise, 2))

    points = np.vstack([blobs, noise])
    # Shuffle so noise is not all at the tail -- otherwise DBSCAN's visit order
    # would treat the two groups very differently.
    rng.shuffle(points)
    return points
