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
from spatial_algo.data import generate_dataset, to_coords  # noqa: E402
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


def plot_dataset(
    points: np.ndarray, epsilon: float, minpts: int, out_dir: Path
) -> Path:
    """Scatter one dataset coloured by DBSCAN cluster, for report context."""
    labels = dbscan(LinearIndex(to_coords(points), epsilon), minpts)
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
        f"DBSCAN output: {len(points)} points, ε = {epsilon}, minPts = {minpts}\n"
        "(colours = cluster labels, grey = noise / unclustered points)"
    )
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend(loc="upper right")
    return _save(fig, out_dir / "dataset.png")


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
        index = LinearIndex(to_coords(points), cfg.epsilon)
        n = points.shape[0]
        step = max(1, n // sample)
        counts = np.array(
            [len(index.region_query(i)) for i in range(0, n, step)], dtype=float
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
    ax.set_xlabel("Number of points (N)")
    ax.set_ylabel("Points within ε of a query point")
    ax.set_ylim(bottom=0)
    ax.set_title(
        "Constant-density design holds: average neighbourhood size k stays flat as N grows\n"
        "This keeps per-query work O(1) and lets the three complexity classes stay separate"
    )
    ax.legend()
    ax.grid(True, alpha=0.3)
    return _save(fig, out_dir / "neighborhood_size.png")


def plot_sensitivity_slopes(
    slopes_by_epsilon: dict[float, dict[str, float]],
    backends: list[str],
    out_dir: Path,
) -> Path:
    """Grouped bar chart of measured query-time complexity slopes across ε values.

    Each group of bars is one backend; each bar within the group is one epsilon
    value.  Reference lines at slope=1.0 (O(N)) and slope=2.0 (O(N²)) let the
    reader see how tightly each backend tracks its expected complexity class
    regardless of which epsilon was used.
    """
    epsilons = sorted(slopes_by_epsilon)
    n_eps = len(epsilons)
    x = np.arange(len(backends))
    width = 0.75 / max(n_eps, 1)
    # One distinct colour per ε, sampled from a sequential map so the ordering
    # low→high ε reads as light→dark.
    cmap = plt.get_cmap("viridis")
    eps_colors = [cmap(t) for t in np.linspace(0.12, 0.88, max(n_eps, 1))]

    fig, ax = plt.subplots(figsize=(8, 5))
    for k, eps in enumerate(epsilons):
        slopes = [slopes_by_epsilon[eps].get(b, float("nan")) for b in backends]
        offset = (k - (n_eps - 1) / 2.0) * width
        ax.bar(x + offset, slopes, width, label=f"ε = {eps}", color=eps_colors[k],
               alpha=0.95, edgecolor="white", linewidth=0.5)

    ax.axhline(2.0, color="gray", linestyle="--", linewidth=1.2, alpha=0.7,
               label="O(N²) reference (slope = 2)")
    ax.axhline(1.0, color="gray", linestyle=":",  linewidth=1.2, alpha=0.7,
               label="O(N) reference (slope = 1)")

    ax.set_xticks(x)
    ax.set_xticklabels(backends)
    ax.set_ylim(0, 2.6)
    ax.set_ylabel("Fitted query-time scaling exponent (T ∝ N^slope)")
    ax.set_title(
        "Each backend keeps its complexity class as ε varies\n"
        "Linear stays ≈ O(N²); quadtree and box-graph stay ≈ O(N) at every ε"
    )
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, axis="y", alpha=0.3)
    return _save(fig, out_dir / "sensitivity_slopes.png")


def _density_series(rows: list[RunResult], attr: str, ci_attr: str):
    """Extract (k, mean, lower, upper) arrays sorted by neighbourhood size k."""
    rows = sorted(rows, key=lambda r: r.neighbourhood_size)
    ks = np.array([r.neighbourhood_size for r in rows], dtype=float)
    ys = np.array([getattr(r, attr) for r in rows], dtype=float)
    ci = np.array([getattr(r, ci_attr) for r in rows], dtype=float)
    return ks, ys, ys - ci, ys + ci


def density_crossings(
    density_results: list[RunResult],
) -> dict[str, dict[str, float | None]]:
    """For each structured backend, find the neighbourhood size k at which Linear
    reaches *parity* (CIs touch) and at which Linear becomes *faster*.

    Returns ``{backend: {"parity_k": k|None, "faster_k": k|None}}`` using total
    time. ``None`` means the crossing is not reached within the swept range.
    """
    grouped = _group_by_backend(density_results)
    linear = {r.neighbourhood_size: r for r in grouped.get("Linear", [])}
    out: dict[str, dict[str, float | None]] = {}
    for backend, rows in grouped.items():
        if backend == "Linear":
            continue
        parity_k: float | None = None
        faster_k: float | None = None
        for r in sorted(rows, key=lambda r: r.neighbourhood_size):
            lin = linear.get(r.neighbourhood_size)
            if lin is None:
                continue
            # Parity: Linear no longer significantly slower (CI bands overlap).
            if parity_k is None and lin.total_time - lin.total_ci <= r.total_time + r.total_ci:
                parity_k = r.neighbourhood_size
            # Faster: Linear's mean total drops below the structure's.
            if faster_k is None and lin.total_time < r.total_time:
                faster_k = r.neighbourhood_size
        out[backend] = {"parity_k": parity_k, "faster_k": faster_k}
    return out


def plot_query_vs_density(
    density_results: list[RunResult], out_dir: Path, n_fixed: int
) -> Path:
    """Query time vs neighbourhood size k (log-log), at fixed N — the headline.

    Linear's query cost is flat in k (it always scans all N points), while the
    structured backends' cost rises with the candidate set k. Where the curves
    meet is where the spatial index stops paying off.
    """
    grouped = _group_by_backend(density_results)
    fig, ax = plt.subplots(figsize=(8, 5))
    for backend, rows in grouped.items():
        ks, ys, lo, hi = _density_series(rows, "query_time", "query_ci")
        ys_ms, lo_ms, hi_ms = ys * 1e3, lo * 1e3, hi * 1e3
        color = _COLORS.get(backend, "#555555")
        ax.plot(ks, ys_ms, label=backend, **_style(backend))
        ax.fill_between(ks, np.clip(lo_ms, _LOG_FLOOR, None), hi_ms,
                        color=color, alpha=0.2, linewidth=0)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Neighbourhood size k (mean points within ε)")
    ax.set_ylabel("Query time (ms)")
    ax.set_title(
        f"Linear query time is flat in k; structured backends slow as neighbourhoods grow\n"
        f"N = {n_fixed} fixed, DBSCAN query time (mean ± 95% CI)"
    )
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    return _save(fig, out_dir / "query_vs_density.png")


def plot_speedup_vs_density(
    density_results: list[RunResult], out_dir: Path, n_fixed: int
) -> Path:
    """Speedup of each structured backend over Linear vs neighbourhood size k.

    A value above 1 means the structure is still worth it; crossing 1.0 is where
    Linear reaches parity, and below 1.0 Linear is outright faster. Annotates
    both crossings per backend.
    """
    grouped = _group_by_backend(density_results)
    linear = {r.neighbourhood_size: r.total_time for r in grouped.get("Linear", [])}
    crossings = density_crossings(density_results)

    fig, ax = plt.subplots(figsize=(8, 5))
    for backend, rows in grouped.items():
        if backend == "Linear":
            continue
        rows = sorted(rows, key=lambda r: r.neighbourhood_size)
        ks = [r.neighbourhood_size for r in rows if r.neighbourhood_size in linear]
        ys = [linear[r.neighbourhood_size] / r.total_time
              for r in rows if r.neighbourhood_size in linear]
        ax.plot(ks, ys, label=backend, **_style(backend))

        parity = crossings.get(backend, {}).get("parity_k")
        if parity is not None:
            ax.axvline(parity, color=_COLORS.get(backend, "#555"),
                       linestyle=":", linewidth=1, alpha=0.6)

    ax.axhline(1.0, color="black", linewidth=1, linestyle="--", alpha=0.6,
               label="parity with Linear")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Neighbourhood size k (mean points within ε)")
    ax.set_ylabel("Speedup over Linear (×, total time)")
    ax.set_title(
        f"Speedup over the linear scan falls from ~30× to parity as neighbourhoods fill\n"
        f"N = {n_fixed}; dotted verticals = k where each structure reaches parity with Linear"
    )
    ax.legend(loc="upper right")
    ax.grid(True, which="both", alpha=0.3)
    return _save(fig, out_dir / "speedup_vs_density.png")


def plot_scaling_regimes(
    results_by_scaling: dict[str, list[RunResult]],
    out_dir: Path,
    *,
    min_n: int = 100,
) -> Path:
    """Total time vs N under each scaling regime, side by side, with fitted slopes.

    Under ``constant`` density the complexity classes separate (Linear ~O(N²),
    structures ~O(N)); under ``fixed`` domain the neighbourhood balloons ∝ N and
    all three collapse toward O(N²), so the structures keep only a constant-factor
    edge — or lose it to Linear's tighter loop.
    """
    modes = list(results_by_scaling)
    fig, axes = plt.subplots(1, len(modes), figsize=(8 * len(modes), 5), squeeze=False)
    titles = {
        "constant": "Constant density (k ≈ const)\nLinear ≈ O(N²) vs structures ≈ O(N) — complexity classes separate",
        "fixed":    "Fixed domain (k ∝ N)\nAll backends converge toward O(N²) — structures lose their asymptotic edge",
    }

    for ax, mode in zip(axes[0], modes):
        grouped = _group_by_backend(results_by_scaling[mode])
        for backend, rows in grouped.items():
            xs, ys, lo, hi = _series(rows, "total_time", "total_ci")
            ys_ms = ys * 1e3
            slope, r2 = fit_power_law(xs, ys, min_n=min_n)
            color = _COLORS.get(backend, "#555555")
            ax.plot(xs, ys_ms, label=f"{backend} (slope≈{slope:.2f})", **_style(backend))
            ax.fill_between(xs, np.clip(lo * 1e3, _LOG_FLOOR, None), hi * 1e3,
                            color=color, alpha=0.2, linewidth=0)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Number of points (N)")
        ax.set_title(titles.get(mode, mode))
        ax.legend(fontsize=8)
        ax.grid(True, which="both", alpha=0.3)
    axes[0][0].set_ylabel("Total time (ms)")
    fig.suptitle(
        "Constant density keeps complexity classes separate; growing density collapses them",
        fontsize=11,
    )
    return _save(fig, out_dir / "scaling_regimes.png")


def _save(fig: plt.Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
