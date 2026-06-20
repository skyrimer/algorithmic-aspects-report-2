"""Timing harness for the three DBSCAN backends.

For each dataset size we time, per backend and over several repeats:

* **init time**   -- building the spatial index (near zero for Linear),
* **query time**  -- the DBSCAN clustering loop, which is dominated by range
  queries, and
* **total time**  -- init + query.

Separating init from query is the crux of the research question: the grid and
quadtree pay an up-front O(N) build cost that the linear scan skips, and we want
to see where that overhead starts paying for itself.

Each cell is summarised as a **mean with a 95% confidence interval** over the
repeats (a Student-t interval, since the sample is small), so the plots can show
error bands and we can say *whether* a gap between backends is real rather than
noise. A warmup run is discarded first to avoid cold-cache / lazy-import costs
polluting the timings.

To keep the comparison honest, every backend clusters the *same* points with the
*same* epsilon/minpts, and we assert that all three produce identical clusterings
(up to the cluster-id relabelling that is inherent to DBSCAN's visit order).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from spatial_algo import INDEX_BACKENDS
from spatial_algo.dbscan import dbscan
from spatial_algo.data import generate_dataset

@dataclass
class RunResult:
    """Mean timings (with 95% CI half-widths) for one (backend, size) cell."""

    backend: str
    n_points: int
    init_time: float
    init_ci: float
    query_time: float
    query_ci: float
    total_time: float
    total_ci: float
    n_clusters: int
    n_noise: int
    repeats: int


@dataclass
class BenchmarkConfig:
    """Knobs for a full sweep.

    Defaults here match ``conf/config.yaml``, which is the single source of
    truth.  ``main.py`` always constructs this from the Hydra-loaded config;
    the in-code defaults exist only so the class remains usable in tests or
    notebooks without Hydra.
    """

    sizes: tuple[int, ...] = field(
        default_factory=lambda: tuple(range(100, 2001, 100)) + (3000, 5000, 7500, 10000)
    )
    epsilon: float = 0.5
    minpts: int = 5
    repeats: int = 10
    warmup: int = 1
    confidence: float = 0.95
    points_per_cluster: int = 200
    cluster_std: float = 1.0
    cluster_spacing: float = 10.0
    noise_fraction: float = 0.10
    random_state: int = 42
    backends: tuple[str, ...] = field(default_factory=lambda: tuple(INDEX_BACKENDS))
    asymptotic_min_n: int = 1000


def _mean_ci(samples: list[float], confidence: float) -> tuple[float, float]:
    """Return (mean, half-width of the Student-t confidence interval).

    With ``n`` repeats the interval is ``mean +/- t_{(1+c)/2, n-1} * s/sqrt(n)``.
    Falls back to a zero-width interval when there is no spread (or one sample).
    """
    arr = np.asarray(samples, dtype=float)
    mean = float(arr.mean())
    n = arr.size
    if n < 2:
        return mean, 0.0
    sem = float(stats.sem(arr))
    if sem == 0.0:
        return mean, 0.0
    half = float(sem * stats.t.ppf(0.5 + confidence / 2.0, n - 1))
    return mean, half


def fit_power_law(
    ns: list[int] | NDArray,
    times: list[float] | NDArray,
    *,
    min_n: int = 0,
) -> tuple[float, float]:
    """Fit ``time ~ N^slope`` by least squares on log-log axes.

    Returns ``(slope, r2)``. The slope is the empirically measured complexity
    exponent (≈2 for the linear scan, ≈1 for a linear-scaling backend); ``r2``
    reports how clean the power-law fit is. ``min_n`` restricts the fit to the
    asymptotic tail (``N >= min_n``), where the power law holds; smaller sizes
    carry a constant overhead that biases the slope downward.
    """
    n_arr = np.asarray(ns, dtype=float)
    t_arr = np.asarray(times, dtype=float)
    mask = (n_arr > 0) & (t_arr > 0) & (n_arr >= min_n)
    log_n = np.log(n_arr[mask])
    log_t = np.log(t_arr[mask])
    if log_n.size < 2:
        return float("nan"), float("nan")

    slope, intercept = np.polyfit(log_n, log_t, 1)
    pred = slope * log_n + intercept
    ss_res = float(((log_t - pred) ** 2).sum())
    ss_tot = float(((log_t - log_t.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0
    return float(slope), float(r2)


def _time_single(
    backend: str, points: NDArray[np.float64], cfg: BenchmarkConfig
) -> tuple[float, float, NDArray[np.intp]]:
    """One build + cluster pass; returns (init_time, query_time, labels)."""
    index_cls = INDEX_BACKENDS[backend]

    start = time.perf_counter()
    index = index_cls(points, cfg.epsilon)
    init_time = time.perf_counter() - start

    start = time.perf_counter()
    labels = dbscan(index, cfg.minpts)
    query_time = time.perf_counter() - start

    return init_time, query_time, labels


def _clustering_signature(labels: NDArray[np.intp]) -> frozenset[frozenset[int]]:
    """Backend-independent fingerprint of a clustering.

    DBSCAN's cluster *ids* depend on visit order, but the partition of points
    into groups does not. Representing each cluster as the set of its member
    indices (and ignoring noise, which carries no id) lets us assert two
    backends agree regardless of how they numbered the clusters.
    """
    groups: dict[int, set[int]] = {}
    for idx, lab in enumerate(labels.tolist()):
        if lab > 0:
            groups.setdefault(lab, set()).add(idx)
    return frozenset(frozenset(g) for g in groups.values())


def run_size(
    backend: str, n_points: int, cfg: BenchmarkConfig
) -> tuple[RunResult, frozenset[frozenset[int]]]:
    """Benchmark one backend at one size; also return its clustering signature.

    Timings are the mean over ``cfg.repeats`` runs (after ``cfg.warmup`` discarded
    runs), each reported with a 95% CI half-width.
    """
    points = generate_dataset(
        n_points,
        points_per_cluster=cfg.points_per_cluster,
        cluster_std=cfg.cluster_std,
        cluster_spacing=cfg.cluster_spacing,
        noise_fraction=cfg.noise_fraction,
        random_state=cfg.random_state,
    )

    for _ in range(cfg.warmup):
        _time_single(backend, points, cfg)

    init_times: list[float] = []
    query_times: list[float] = []
    total_times: list[float] = []
    last_labels: NDArray[np.intp] | None = None

    for _ in range(cfg.repeats):
        init_time, query_time, labels = _time_single(backend, points, cfg)
        init_times.append(init_time)
        query_times.append(query_time)
        total_times.append(init_time + query_time)
        last_labels = labels

    assert last_labels is not None
    n_clusters = int(last_labels.max()) if last_labels.size and last_labels.max() > 0 else 0
    n_noise = int(np.count_nonzero(last_labels < 0))

    init_mean, init_ci = _mean_ci(init_times, cfg.confidence)
    query_mean, query_ci = _mean_ci(query_times, cfg.confidence)
    total_mean, total_ci = _mean_ci(total_times, cfg.confidence)

    result = RunResult(
        backend=backend,
        n_points=n_points,
        init_time=init_mean,
        init_ci=init_ci,
        query_time=query_mean,
        query_ci=query_ci,
        total_time=total_mean,
        total_ci=total_ci,
        n_clusters=n_clusters,
        n_noise=n_noise,
        repeats=cfg.repeats,
    )
    return result, _clustering_signature(last_labels)


def run_benchmark(
    cfg: BenchmarkConfig | None = None, *, verbose: bool = True
) -> list[RunResult]:
    """Run the full sweep over every backend and size.

    As a correctness gate, the three backends are checked to produce identical
    clusterings at each size (using the signatures already computed during
    timing, so no extra runs are needed).
    """
    cfg = cfg or BenchmarkConfig()
    results: list[RunResult] = []

    for n_points in cfg.sizes:
        if verbose:
            print(f"\n=== N = {n_points} ===")

        signature: frozenset[frozenset[int]] | None = None
        for backend in cfg.backends:
            result, sig = run_size(backend, n_points, cfg)
            results.append(result)

            if signature is None:
                signature = sig
            elif sig != signature:
                raise AssertionError(
                    f"{backend} disagrees with the other backends at N={n_points}"
                )

            if verbose:
                print(
                    f"  {backend:10s} "
                    f"init={result.init_time * 1e3:8.3f}±{result.init_ci * 1e3:6.3f} ms  "
                    f"query={result.query_time * 1e3:9.3f}±{result.query_ci * 1e3:6.3f} ms  "
                    f"total={result.total_time * 1e3:9.3f} ms  "
                    f"(clusters={result.n_clusters}, noise={result.n_noise})"
                )

    return results
