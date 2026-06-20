"""Visualisations for the benchmark results.

Timing figures (driven by the benchmark results):

* ``total_time``      -- total time vs N with 95% CI bands, the headline.
* ``query_time``      -- query time vs N (log-log) with CI bands, reference
  O(N^2)/O(N log N) curves, and each backend's *measured* complexity exponent.
* ``init_time``       -- build cost vs N (line + CI band, log-y).
* ``time_breakdown``  -- stacked init-vs-query bars at selected sizes.
* ``speedup``         -- how many times faster the structures are than Linear.

Data figures (driven by the dataset generator):

* ``dataset``         -- a scatter of one clustered dataset, for context.
* ``dataset_scaling`` -- three sizes side by side, showing constant density.
* ``neighborhood_size`` -- average points within epsilon vs N (the empirical
  check that density really is held constant).

All figures are saved to an output directory rather than shown, so the script
runs headlessly.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless: write files, never open a window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from spatial_algo.benchmark import (  # noqa: E402
    BenchmarkConfig,
    RunResult,
    fit_power_law,
)
from spatial_algo.data import generate_dataset  # noqa: E402
from spatial_algo.dbscan import NOISE, dbscan  # noqa: E402
from spatial_algo.indices import LinearIndex  # noqa: E402

_COLORS = {"Linear": "#d62728", "Quadtree": "#1f77b4", "Box-graph": "#2ca02c"}
_MARKERS = {"Linear": "o", "Quadtree": "s", "Box-graph": "^"}
#: Floor for lower CI edges on log axes, where mean - ci can dip to <= 0.
_LOG_FLOOR = 1e-9


def _group_by_backend(results: list[RunResult]) -> dict[str, list[RunResult]]:
    grouped: dict[str, list[RunResult]] = defaultdict(list)
    for r in results:
        grouped[r.backend].append(r)
    for rows in grouped.values():
        rows.sort(key=lambda r: r.n_points)
    return grouped


def _style(backend: str) -> dict:
    return {
        "color": _COLORS.get(backend, "#555555"),
        "marker": _MARKERS.get(backend, "o"),
        "linewidth": 2,
        "markersize": 5,
    }


def _dataset_from_cfg(cfg: BenchmarkConfig, n_points: int) -> np.ndarray:
    """Generate a dataset using the same parameters as the benchmark sweep."""
    return generate_dataset(
        n_points,
        points_per_cluster=cfg.points_per_cluster,
        cluster_std=cfg.cluster_std,
        cluster_spacing=cfg.cluster_spacing,
        noise_fraction=cfg.noise_fraction,
        random_state=cfg.random_state,
    )


def _series(rows: list[RunResult], attr: str, ci_attr: str):
    """Extract (N, mean, lower, upper) arrays for a timing attribute."""
    xs = np.array([r.n_points for r in rows], dtype=float)
    ys = np.array([getattr(r, attr) for r in rows], dtype=float)
    ci = np.array([getattr(r, ci_attr) for r in rows], dtype=float)
    return xs, ys, ys - ci, ys + ci


def plot_total_time(results: list[RunResult], out_dir: Path) -> Path:
    grouped = _group_by_backend(results)
    fig, ax = plt.subplots(figsize=(8, 5))
    for backend, rows in grouped.items():
        xs, ys, lo, hi = _series(rows, "total_time", "total_ci")
        color = _COLORS.get(backend, "#555555")
        ax.plot(xs, ys, label=backend, **_style(backend))
        ax.fill_between(xs, lo, hi, color=color, alpha=0.2, linewidth=0)

    ax.set_xlabel("Number of points (N)")
    ax.set_ylabel("Total time (s)")
    ax.set_title("DBSCAN total time vs dataset size (mean ± 95% CI)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    return _save(fig, out_dir / "total_time.png")


def plot_query_time(
    results: list[RunResult], out_dir: Path, *, min_n: int = 1000
) -> Path:
    """Query time on log-log axes with CI bands, guide lines, and fitted slopes.

    On log-log axes a power law is a straight line whose slope is its exponent,
    so the linear backend (slope ~2) and the structured backends (slope ~1)
    separate visually. The legend reports each backend's least-squares slope, and
    dashed guides anchor the expected O(N^2) / O(N log N) shapes.
    """
    grouped = _group_by_backend(results)
    fig, ax = plt.subplots(figsize=(8, 5))
    for backend, rows in grouped.items():
        xs, ys, lo, hi = _series(rows, "query_time", "query_ci")
        slope, r2 = fit_power_law(xs, ys, min_n=min_n)
        color = _COLORS.get(backend, "#555555")
        label = f"{backend} (slope≈{slope:.2f}, R²={r2:.3f})"
        ax.plot(xs, ys, label=label, **_style(backend))
        ax.fill_between(
            xs, np.clip(lo, _LOG_FLOOR, None), hi, color=color, alpha=0.2, linewidth=0
        )

    # Anchor reference curves to the Linear backend's smallest point so they sit
    # alongside the measured data rather than at an arbitrary offset.
    linear = grouped.get("Linear")
    if linear:
        n0 = linear[0].n_points
        t0 = linear[0].query_time
        ns = np.array([r.n_points for r in linear], dtype=float)
        if t0 > 0:
            quad = t0 * (ns / n0) ** 2
            nlogn = t0 * (ns * np.log2(ns)) / (n0 * np.log2(n0))
            ax.plot(ns, quad, "k--", alpha=0.5, linewidth=1, label="O(N²) ref")
            ax.plot(ns, nlogn, "k:", alpha=0.6, linewidth=1, label="O(N log N) ref")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of points (N)")
    ax.set_ylabel("Query time (s)")
    ax.set_title("DBSCAN query time vs dataset size (log-log, mean ± 95% CI)")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.3)
    return _save(fig, out_dir / "query_time.png")


def plot_init_time(results: list[RunResult], out_dir: Path) -> Path:
    """Build (initialisation) time vs N as lines with CI bands, on a log-y axis.

    A line chart (not bars) because the sweep has many sizes; log-y because the
    three backends' build costs span several orders of magnitude.
    """
    grouped = _group_by_backend(results)
    fig, ax = plt.subplots(figsize=(8, 5))
    for backend, rows in grouped.items():
        xs, ys, lo, hi = _series(rows, "init_time", "init_ci")
        ys_ms, lo_ms, hi_ms = ys * 1e3, lo * 1e3, hi * 1e3  # seconds -> ms
        color = _COLORS.get(backend, "#555555")
        ax.plot(xs, ys_ms, label=backend, **_style(backend))
        ax.fill_between(
            xs, np.clip(lo_ms, _LOG_FLOOR, None), hi_ms, color=color, alpha=0.2, linewidth=0
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of points (N)")
    ax.set_ylabel("Initialisation time (ms)")
    ax.set_title("Index build (initialisation) time vs dataset size (log-log)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    return _save(fig, out_dir / "init_time.png")


def plot_dataset(
    points: np.ndarray, epsilon: float, minpts: int, out_dir: Path
) -> Path:
    """Scatter one dataset coloured by DBSCAN cluster, for report context."""
    labels = dbscan(LinearIndex(points, epsilon), minpts)
    fig, ax = plt.subplots(figsize=(7, 6))

    noise_mask = labels == NOISE
    ax.scatter(
        points[noise_mask, 0],
        points[noise_mask, 1],
        c="lightgray",
        s=10,
        label="noise",
    )
    clustered = points[~noise_mask]
    ax.scatter(
        clustered[:, 0],
        clustered[:, 1],
        c=labels[~noise_mask],
        cmap="tab10",
        s=12,
    )
    ax.set_title(
        f"Example dataset (N={len(points)}, eps={epsilon}, minPts={minpts})"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right")
    return _save(fig, out_dir / "dataset.png")


def plot_time_breakdown(
    results: list[RunResult], out_dir: Path, sizes: list[int] | None = None
) -> Path:
    """Share of total time spent on initialisation vs query, per backend.

    Absolute times span orders of magnitude (Linear's query dwarfs everything),
    which would squash the interesting part; showing the *fraction* of each
    backend's own total keeps it legible at every size. The takeaways:

    * Linear is ~100% query at every size -- there is no structure to build.
    * The grid's build is a small, roughly constant slice (~3-10%); construction
      is a cheap O(N) pass.
    * The quadtree spends a *notable* share on its build (~15-23%) that does not
      shrink with N, because the recursive pure-Python construction is O(N log N)
      -- the same order as its query work -- so build cost tracks query cost
      rather than vanishing beside it.
    """
    grouped = _group_by_backend(results)
    backends = list(grouped)
    all_sizes = sorted({r.n_points for r in results})
    if sizes is None:
        # A readable spread spanning the sweep on a roughly log scale.
        wanted = [100, 300, 1000, 3000, 10000]
        sizes = [s for s in wanted if s in all_sizes] or all_sizes

    x = np.arange(len(sizes))
    width = 0.8 / max(len(backends), 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    for k, backend in enumerate(backends):
        by_size = {r.n_points: r for r in grouped[backend]}
        init_pct, query_pct = [], []
        for s in sizes:
            r = by_size.get(s)
            total = (r.total_time if r else 0.0) or 1.0
            init_pct.append((r.init_time / total * 100.0) if r else 0.0)
            query_pct.append((r.query_time / total * 100.0) if r else 0.0)
        offset = (k - (len(backends) - 1) / 2) * width
        color = _COLORS.get(backend, "#555555")
        ax.bar(x + offset, init_pct, width, color=color, alpha=0.45,
               label=f"{backend} init")
        ax.bar(x + offset, query_pct, width, bottom=init_pct, color=color,
               label=f"{backend} query")

    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.set_ylim(0, 100)
    ax.set_xlabel("Number of points (N)")
    ax.set_ylabel("Share of total time (%)")
    ax.set_title("Where time goes: initialisation vs query (share of total)")
    ax.legend(fontsize=8, ncol=len(backends))
    ax.grid(True, axis="y", alpha=0.3)
    return _save(fig, out_dir / "time_breakdown.png")


def plot_speedup(results: list[RunResult], out_dir: Path) -> Path:
    """Speedup of each structured backend over Linear (Linear total / backend total).

    Directly answers "how much is the structure worth?": a value of 1 means
    parity, and the curve rising with N is the data-structure advantage growing.
    """
    grouped = _group_by_backend(results)
    linear = {r.n_points: r.total_time for r in grouped.get("Linear", [])}

    fig, ax = plt.subplots(figsize=(8, 5))
    for backend, rows in grouped.items():
        if backend == "Linear":
            continue
        xs = [r.n_points for r in rows if r.n_points in linear]
        ys = [linear[r.n_points] / r.total_time for r in rows if r.n_points in linear]
        ax.plot(xs, ys, label=backend, **_style(backend))

    ax.axhline(1.0, color="black", linewidth=1, linestyle="--", alpha=0.6,
               label="parity with Linear")
    ax.set_xscale("log")
    ax.set_xlabel("Number of points (N)")
    ax.set_ylabel("Speedup over Linear (×)")
    ax.set_title("How many times faster than the linear scan (total time)")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    return _save(fig, out_dir / "speedup.png")


def plot_dataset_scaling(
    cfg: BenchmarkConfig, out_dir: Path, sizes: list[int] | None = None
) -> Path:
    """Three datasets side by side to show the domain grows but density does not.

    Axes share equal aspect and the same data-units-per-inch is implied by the
    matched panel size, so the visual point is direct: bigger N spreads more
    clusters over a larger area at the *same* local density.
    """
    if sizes is None:
        sizes = [500, 2000, 10000]

    fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 5))
    if len(sizes) == 1:
        axes = [axes]

    for ax, n_points in zip(axes, sizes):
        points = _dataset_from_cfg(cfg, n_points)
        labels = dbscan(LinearIndex(points, cfg.epsilon), cfg.minpts)
        noise_mask = labels == NOISE
        ax.scatter(points[noise_mask, 0], points[noise_mask, 1],
                   c="lightgray", s=6)
        clustered = points[~noise_mask]
        ax.scatter(clustered[:, 0], clustered[:, 1],
                   c=labels[~noise_mask], cmap="tab20", s=8)
        n_clusters = int(labels.max()) if labels.size and labels.max() > 0 else 0
        ax.set_title(f"N = {n_points}  ({n_clusters} clusters)")
        ax.set_aspect("equal")
        ax.set_xlabel("x")
    axes[0].set_ylabel("y")
    fig.suptitle(
        "Constant-density scaling: domain area grows ∝ N, local density fixed"
    )
    return _save(fig, out_dir / "dataset_scaling.png")


def plot_neighborhood_size(
    cfg: BenchmarkConfig, out_dir: Path, sample: int = 400
) -> Path:
    """Average number of points within epsilon vs N -- the density check.

    DBSCAN's per-query work scales with the neighbourhood size. The whole point
    of the constant-density design is to hold this roughly flat as N grows; if it
    rose ∝ N, every backend would degrade to O(N^2). We sample points per dataset
    and plot the mean neighbourhood size with a min-max band.
    """
    sizes = sorted(cfg.sizes)
    means: list[float] = []
    los: list[float] = []
    his: list[float] = []
    for n_points in sizes:
        points = _dataset_from_cfg(cfg, n_points)
        index = LinearIndex(points, cfg.epsilon)
        n = points.shape[0]
        step = max(1, n // sample)
        counts = np.array(
            [index.region_query(i).size for i in range(0, n, step)], dtype=float
        )
        means.append(float(counts.mean()))
        los.append(float(np.percentile(counts, 10)))
        his.append(float(np.percentile(counts, 90)))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(sizes, means, color="#6a3d9a", marker="o", linewidth=2,
            label="mean neighbours within ε")
    ax.fill_between(sizes, los, his, color="#6a3d9a", alpha=0.2, linewidth=0,
                    label="10th–90th percentile")
    overall = float(np.mean(means))
    ax.axhline(overall, color="black", linestyle="--", linewidth=1, alpha=0.6,
               label=f"overall mean ≈ {overall:.1f}")
    ax.set_xscale("log")
    ax.set_xlabel("Number of points (N)")
    ax.set_ylabel("Points within ε of a query point")
    ax.set_ylim(bottom=0)
    ax.set_title("Neighbourhood size stays ~constant as N grows")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    return _save(fig, out_dir / "neighborhood_size.png")


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
