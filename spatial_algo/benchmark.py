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
from dataclasses import dataclass, field, replace

import numpy as np
from numpy.typing import NDArray
from scipy import stats

from spatial_algo import INDEX_BACKENDS
from spatial_algo.dbscan import dbscan
from spatial_algo.data import generate_dataset, to_coords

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
    # Mean number of points within epsilon of a query point (the neighbourhood
    # size k). Same for all backends at a given dataset; the variable that drives
    # how the structured backends compare to the linear scan.
    neighbourhood_size: float = 0.0


@dataclass
class BenchmarkConfig:
    """Knobs for a full sweep.

    Defaults here match ``conf/config.yaml``, which is the single source of
    truth.  ``main.py`` always constructs this from the Hydra-loaded config;
    the in-code defaults exist only so the class remains usable in tests or
    notebooks without Hydra.
    """

    sizes: tuple[int, ...] = field(
        default_factory=lambda: tuple(range(100, 2001, 100))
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
    # Data-scaling regime (see spatial_algo.data.generate_dataset).
    scaling: str = "constant"
    fixed_clusters: int = 10
    domain_scale: float = 1.0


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


def mean_neighbourhood_size(
    coords: list[tuple[float, float]], epsilon: float, *, sample: int = 400
) -> float:
    """Mean number of points within ``epsilon`` of a query point (the density k).

    Uses ``LinearIndex`` (the exact neighbourhood, no pruning) over an evenly
    spaced sample of query points so it stays cheap on large clouds.
    """
    from spatial_algo.indices import LinearIndex

    n = len(coords)
    if n == 0:
        return 0.0
    index = LinearIndex(coords, epsilon)
    step = max(1, n // sample)
    counts = [len(index.region_query(i)) for i in range(0, n, step)]
    return float(np.mean(counts))


def _make_dataset(
    cfg: BenchmarkConfig, n_points: int, random_state: int
) -> NDArray[np.float64]:
    """Generate a dataset from ``cfg``'s data/scaling parameters."""
    return generate_dataset(
        n_points,
        points_per_cluster=cfg.points_per_cluster,
        cluster_std=cfg.cluster_std,
        cluster_spacing=cfg.cluster_spacing,
        noise_fraction=cfg.noise_fraction,
        random_state=random_state,
        scaling=cfg.scaling,
        fixed_clusters=cfg.fixed_clusters,
        domain_scale=cfg.domain_scale,
    )


def _time_single(
    backend: str, coords: list[tuple[float, float]], cfg: BenchmarkConfig
) -> tuple[float, float, NDArray[np.intp]]:
    """One build + cluster pass over a shared coord list; returns timings + labels.

    ``coords`` is the pre-built Python list (data loading is untimed), so the
    init timing captures only structure-specific build work.
    """
    index_cls = INDEX_BACKENDS[backend]

    start = time.perf_counter()
    index = index_cls(coords, cfg.epsilon)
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

    Each timed repeat uses an independently generated dataset (seed =
    ``cfg.random_state + i``), so the 95% CIs capture both timing noise *and*
    between-dataset variance.  Repeat i=0 uses ``cfg.random_state`` itself, which
    is the same base seed for every backend at this N — that result doubles as the
    correctness reference with no extra untimed run required.

    Warmup runs use the base-seed dataset to avoid cold-cache effects without
    introducing an extra dataset.
    """
    # Data loading (numpy -> shared Python coord list) is untimed input prep.
    base_coords = to_coords(_make_dataset(cfg, n_points, cfg.random_state))
    k = mean_neighbourhood_size(base_coords, cfg.epsilon)

    for _ in range(cfg.warmup):
        _time_single(backend, base_coords, cfg)

    init_times: list[float] = []
    query_times: list[float] = []
    total_times: list[float] = []
    ref_labels: NDArray[np.intp] | None = None  # from i=0 (base seed), used for correctness

    for i in range(cfg.repeats):
        coords = to_coords(_make_dataset(cfg, n_points, cfg.random_state + i))
        init_time, query_time, labels = _time_single(backend, coords, cfg)
        init_times.append(init_time)
        query_times.append(query_time)
        total_times.append(init_time + query_time)
        if i == 0:
            ref_labels = labels

    assert ref_labels is not None
    n_clusters = int(ref_labels.max()) if ref_labels.size and ref_labels.max() > 0 else 0
    n_noise = int(np.count_nonzero(ref_labels < 0))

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
        neighbourhood_size=k,
    )
    return result, _clustering_signature(ref_labels)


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


def run_density_sweep(
    cfg: BenchmarkConfig,
    n_fixed: int,
    cluster_stds: tuple[float, ...],
    *,
    verbose: bool = True,
) -> list[RunResult]:
    """Sweep neighbourhood density at a fixed N by varying ``cluster_std``.

    N is held at ``n_fixed`` in a single Gaussian blob (``scaling="fixed"`` with
    ``cfg.fixed_clusters`` — typically 1). Shrinking ``cluster_std`` tightens the
    blob so the measured neighbourhood size k rises from a small value up toward N
    (once the spread drops below ε, every point sees essentially all the others).
    Each (backend, std) cell is timed with the same machinery as ``run_size`` and
    carries its measured k, so downstream plots can use k as the x-axis.

    The clustering-agreement gate runs at every density, as in ``run_benchmark``.
    """
    results: list[RunResult] = []

    for std in cluster_stds:
        cell_cfg = replace(cfg, scaling="fixed", cluster_std=float(std))

        signature: frozenset[frozenset[int]] | None = None
        k_seen: float | None = None
        for backend in cfg.backends:
            result, sig = run_size(backend, n_fixed, cell_cfg)
            results.append(result)
            k_seen = result.neighbourhood_size

            if signature is None:
                signature = sig
            elif sig != signature:
                raise AssertionError(
                    f"{backend} disagrees with the other backends at "
                    f"cluster_std={std}"
                )

        if verbose and k_seen is not None:
            print(f"\n=== cluster_std = {std}  (k ≈ {k_seen:.1f}) ===")
            for r in results[-len(cfg.backends):]:
                print(
                    f"  {r.backend:10s} "
                    f"query={r.query_time * 1e3:9.3f}±{r.query_ci * 1e3:6.3f} ms  "
                    f"total={r.total_time * 1e3:9.3f} ms  "
                    f"(clusters={r.n_clusters}, noise={r.n_noise})"
                )

    return results
