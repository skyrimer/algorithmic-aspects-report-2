"""Synthetic dataset generation for the benchmark.

We want data that (a) actually clusters, so DBSCAN has something to find, and
(b) lets us *control the neighbourhood density* -- the average number of points
``k`` within ``epsilon`` of a query point -- since that is the variable that
governs how the three backends compare.

Two scaling regimes are supported via ``scaling``:

* ``"constant"`` -- the number of clusters grows ∝ N and they are spread over a
  domain whose area grows ∝ N (linear extent ∝ sqrt(N)). Local density, and thus
  ``k``, stays O(1) as N grows, so per-query cost reflects the data structure
  (O(N), O(log N), O(1)) and the totals separate into O(N^2), O(N log N), O(N).

* ``"fixed"`` -- a *fixed* number of clusters in a *fixed* domain. Growing N then
  packs more points into the same box, so ``k`` grows ∝ N and every backend's
  per-query candidate set balloons -- all three collapse toward O(N^2) and the
  spatial structures keep only a constant-factor edge (or lose it).

Independently, ``domain_scale`` multiplies the domain half-extent. Shrinking it
packs clusters together until they overlap, which raises ``k`` toward N -- the
knob used to sweep density at a fixed N.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import make_blobs


def to_coords(points: NDArray[np.float64]) -> list[tuple[float, float]]:
    """Convert an ``(N, 2)`` array to a plain Python list of ``(x, y)`` tuples.

    This is the shared input representation every index is built from. It is a
    one-time data-loading step (not part of any algorithm), so the benchmark runs
    it *outside* the timed sections — keeping LinearIndex's build genuinely O(1)
    while giving every backend the same fast per-element access.
    """
    return [(float(p[0]), float(p[1])) for p in points]

def generate_dataset(
    n_points: int,
    *,
    points_per_cluster: int = 200,
    cluster_std: float = 1.0,
    cluster_spacing: float = 10.0,
    noise_fraction: float = 0.10,
    random_state: int = 42,
    scaling: str = "constant",
    fixed_clusters: int = 10,
    domain_scale: float = 1.0,
) -> NDArray[np.float64]:
    """Build a ``(n_points, 2)`` cloud of clustered points plus uniform noise.

    Parameters
    ----------
    scaling:
        ``"constant"`` grows the cluster count and domain area ∝ N, holding local
        density (and ``k``) fixed. ``"fixed"`` keeps ``fixed_clusters`` clusters
        in a fixed-area domain, so density -- and ``k`` -- grows ∝ N.
    fixed_clusters:
        Number of clusters when ``scaling="fixed"`` (ignored otherwise).
    domain_scale:
        Multiplier on the domain half-extent. ``< 1`` packs clusters together
        (denser, larger ``k``); ``> 1`` spreads them apart. Used to sweep density
        at a fixed N.

    ``noise_fraction`` of the points are uniform outliers drawn from the same
    box. A fixed ``random_state`` keeps a given configuration reproducible.
    """
    if n_points <= 0:
        return np.empty((0, 2), dtype=np.float64)

    n_noise = int(round(n_points * noise_fraction))
    n_blob = n_points - n_noise

    if scaling == "fixed":
        # Fixed cluster count in a fixed-area domain: density grows with N.
        n_clusters = max(1, fixed_clusters)
    else:
        # Cluster count grows with N; the box grows so density stays constant.
        n_clusters = max(1, round(n_blob / points_per_cluster))
    half_extent = 0.5 * cluster_spacing * np.sqrt(n_clusters) * domain_scale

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
