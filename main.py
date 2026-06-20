"""Entry point: run the full DBSCAN spatial-query benchmark and save figures.

All experiment constants live in ``conf/config.yaml``.  Hydra loads that file
and passes a ``DictConfig`` here; every value can be overridden on the command
line without touching any Python source:

    uv run main.py benchmark.repeats=3
    uv run main.py benchmark.epsilon=0.3 data.noise_fraction=0.05
    uv run main.py 'benchmark.sizes.anchors=[5000,10000]'
"""

from __future__ import annotations

import csv
from pathlib import Path

import hydra
from omegaconf import DictConfig

from spatial_algo.benchmark import BenchmarkConfig, RunResult, fit_power_law, run_benchmark
from spatial_algo.data import generate_dataset
from spatial_algo.plots import (
    plot_dataset,
    plot_dataset_scaling,
    plot_init_time,
    plot_neighborhood_size,
    plot_query_time,
    plot_speedup,
    plot_time_breakdown,
    plot_total_time,
)


def _write_csv(results: list[RunResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "backend", "n_points", "repeats",
                "init_time_s", "init_ci_s",
                "query_time_s", "query_ci_s",
                "total_time_s", "total_ci_s",
                "n_clusters", "n_noise",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.backend, r.n_points, r.repeats,
                    f"{r.init_time:.6e}", f"{r.init_ci:.6e}",
                    f"{r.query_time:.6e}", f"{r.query_ci:.6e}",
                    f"{r.total_time:.6e}", f"{r.total_ci:.6e}",
                    r.n_clusters, r.n_noise,
                ]
            )


def _report_exponents(results: list[RunResult], *, min_n: int) -> None:
    print(f"\nMeasured complexity (query time ~ N^slope, fit on N ≥ {min_n}):")
    backends: dict[str, list[RunResult]] = {}
    for r in results:
        backends.setdefault(r.backend, []).append(r)
    for backend, rows in backends.items():
        rows.sort(key=lambda r: r.n_points)
        slope, r2 = fit_power_law(
            [r.n_points for r in rows], [r.query_time for r in rows], min_n=min_n
        )
        print(f"  {backend:10s} slope ≈ {slope:.2f}  (R² = {r2:.3f})")


def _report_crossover(results: list[RunResult]) -> None:
    by_size: dict[int, dict[str, RunResult]] = {}
    for r in results:
        by_size.setdefault(r.n_points, {})[r.backend] = r

    threshold: int | None = None
    for n_points in sorted(by_size):
        cell = by_size[n_points]
        if "Linear" not in cell:
            continue
        lin = cell["Linear"]
        others = [r for b, r in cell.items() if b != "Linear"]
        if not others:
            continue
        best = min(others, key=lambda r: r.total_time)
        if lin.total_time - lin.total_ci > best.total_time + best.total_ci:
            threshold = n_points
            break

    print("\nCrossover (Linear significantly slower, non-overlapping 95% CIs):")
    if threshold is None:
        print("  not reached within the tested range")
    else:
        print(f"  N ≈ {threshold}")


def _cfg_from_hydra(hydra_cfg: DictConfig) -> tuple[BenchmarkConfig, Path]:
    """Build a BenchmarkConfig and results path from the Hydra DictConfig."""
    b = hydra_cfg.benchmark
    sizes = (
        tuple(range(b.sizes.dense_start, b.sizes.dense_stop + 1, b.sizes.dense_step))
        + tuple(b.sizes.anchors)
    )
    cfg = BenchmarkConfig(
        sizes=sizes,
        epsilon=b.epsilon,
        minpts=b.minpts,
        repeats=b.repeats,
        warmup=b.warmup,
        confidence=b.confidence,
        points_per_cluster=hydra_cfg.data.points_per_cluster,
        cluster_std=hydra_cfg.data.cluster_std,
        cluster_spacing=hydra_cfg.data.cluster_spacing,
        noise_fraction=hydra_cfg.data.noise_fraction,
        random_state=b.random_state,
        backends=tuple(b.backends),
        asymptotic_min_n=b.asymptotic_min_n,
    )
    results_dir = Path(hydra_cfg.paths.results_dir)
    return cfg, results_dir


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(hydra_cfg: DictConfig) -> None:
    cfg, results_dir = _cfg_from_hydra(hydra_cfg)

    print("DBSCAN spatial-query benchmark")
    print(
        f"sizes={cfg.sizes}  epsilon={cfg.epsilon}  minpts={cfg.minpts}  "
        f"repeats={cfg.repeats}"
    )

    results = run_benchmark(cfg)

    _report_exponents(results, min_n=cfg.asymptotic_min_n)
    _report_crossover(results)

    _write_csv(results, results_dir / "timings.csv")

    figures = [
        plot_total_time(results, results_dir),
        plot_query_time(results, results_dir, min_n=cfg.asymptotic_min_n),
        plot_init_time(results, results_dir),
        plot_time_breakdown(results, results_dir),
        plot_speedup(results, results_dir),
    ]

    sample = generate_dataset(
        cfg.sizes[-1],
        points_per_cluster=cfg.points_per_cluster,
        cluster_std=cfg.cluster_std,
        cluster_spacing=cfg.cluster_spacing,
        noise_fraction=cfg.noise_fraction,
        random_state=cfg.random_state,
    )
    figures.append(plot_dataset(sample, cfg.epsilon, cfg.minpts, results_dir))
    figures.append(plot_dataset_scaling(cfg, results_dir))
    figures.append(plot_neighborhood_size(cfg, results_dir))

    print("\nSaved:")
    for path in (results_dir / "timings.csv", *figures):
        print(f"  {path}")


if __name__ == "__main__":
    main()
