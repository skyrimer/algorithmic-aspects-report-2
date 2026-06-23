"""Entry point: run the DBSCAN spatial-query density study and save figures.

The study asks how the linear, quadtree, and box-graph range-query backends
compare as the **neighbourhood density** k (mean points within ε) varies, and at
what k the linear scan becomes competitive. All experiment constants live in
``conf/config.yaml``; Hydra loads that file and every value can be overridden on
the command line:

    uv run main.py density.n_fixed=2000
    uv run main.py benchmark.epsilon=0.6 data.noise_fraction=0.05
"""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path

import hydra
from omegaconf import DictConfig

from spatial_algo.benchmark import (
    BenchmarkConfig,
    RunResult,
    fit_power_law,
    run_benchmark,
    run_density_sweep,
)
from spatial_algo.data import generate_dataset
from spatial_algo.plots import (
    density_crossings,
    plot_dataset,
    plot_neighborhood_size,
    plot_query_vs_density,
    plot_scaling_regimes,
    plot_sensitivity_slopes,
    plot_speedup_vs_density,
)


def _write_csv(results: list[RunResult], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "backend", "n_points", "repeats", "neighbourhood_size",
                "init_time_s", "init_ci_s",
                "query_time_s", "query_ci_s",
                "total_time_s", "total_ci_s",
                "n_clusters", "n_noise",
            ]
        )
        for r in results:
            writer.writerow(
                [
                    r.backend, r.n_points, r.repeats, f"{r.neighbourhood_size:.3f}",
                    f"{r.init_time:.6e}", f"{r.init_ci:.6e}",
                    f"{r.query_time:.6e}", f"{r.query_ci:.6e}",
                    f"{r.total_time:.6e}", f"{r.total_ci:.6e}",
                    r.n_clusters, r.n_noise,
                ]
            )


def _report_slopes(results: list[RunResult], label: str, *, min_n: int) -> dict[str, float]:
    """Print and return per-backend query-time slopes for an N-sweep."""
    print(f"\nMeasured complexity for {label} (query time ~ N^slope, fit N ≥ {min_n}):")
    backends: dict[str, list[RunResult]] = {}
    for r in results:
        backends.setdefault(r.backend, []).append(r)
    slopes: dict[str, float] = {}
    for backend, rows in backends.items():
        rows.sort(key=lambda r: r.n_points)
        slope, r2 = fit_power_law(
            [r.n_points for r in rows], [r.query_time for r in rows], min_n=min_n
        )
        slopes[backend] = slope
        print(f"  {backend:10s} slope ≈ {slope:.2f}  (R² = {r2:.3f})")
    return slopes


def _report_density(density_results: list[RunResult]) -> None:
    """Print, for each structured backend, the k at parity and where Linear wins."""
    crossings = density_crossings(density_results)
    print("\nDensity crossings (total time, vs Linear):")
    for backend, c in crossings.items():
        parity = c["parity_k"]
        faster = c["faster_k"]
        parity_s = f"k ≈ {parity:.0f}" if parity is not None else "not reached"
        faster_s = f"k ≈ {faster:.0f}" if faster is not None else "not reached"
        print(f"  {backend:10s} parity at {parity_s};  Linear faster at {faster_s}")


def _run_sensitivity(
    cfg: BenchmarkConfig, sens_raw, *, verbose: bool = True
) -> dict[float, dict[str, float]]:
    """Sweep over multiple epsilon values; return fitted query-time slopes.

    Uses fewer repeats than the main study — we only need slopes, not tight CIs.
    Each epsilon inherits all other parameters (constant scaling) from ``cfg``.
    """
    slopes: dict[float, dict[str, float]] = {}
    for eps in sens_raw.epsilons:
        sens_cfg = replace(
            cfg, epsilon=float(eps), repeats=sens_raw.repeats, warmup=sens_raw.warmup
        )
        results = run_benchmark(sens_cfg, verbose=False)
        eps_slopes: dict[str, float] = {}
        for backend in cfg.backends:
            ns = [r.n_points for r in results if r.backend == backend]
            ts = [r.query_time for r in results if r.backend == backend]
            slope, r2 = fit_power_law(ns, ts, min_n=cfg.asymptotic_min_n)
            eps_slopes[backend] = slope
            if verbose:
                print(f"  ε={eps}  {backend:10s} slope ≈ {slope:.2f}  (R² = {r2:.3f})")
        slopes[float(eps)] = eps_slopes
    return slopes


def _cfg_from_hydra(hydra_cfg: DictConfig) -> tuple[BenchmarkConfig, Path]:
    """Build the baseline (constant-density) BenchmarkConfig and results path."""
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
        scaling="constant",
    )
    results_dir = Path(hydra_cfg.paths.results_dir)
    return cfg, results_dir


@hydra.main(config_path="conf", config_name="config", version_base=None)
def main(hydra_cfg: DictConfig) -> None:
    cfg, results_dir = _cfg_from_hydra(hydra_cfg)
    figures = []

    print("DBSCAN range-query density study")
    print(f"epsilon={cfg.epsilon}  minpts={cfg.minpts}  repeats={cfg.repeats}")

    # --- Experiment A: density sweep at fixed N (headline) -------------------
    d = hydra_cfg.density
    print(f"\n### Experiment A — density sweep at N={d.n_fixed} ###")
    density_cfg = replace(
        cfg, repeats=d.repeats, warmup=d.warmup, fixed_clusters=d.fixed_clusters
    )
    density_results = run_density_sweep(
        density_cfg, d.n_fixed, tuple(d.cluster_std)
    )
    _write_csv(density_results, results_dir / "density.csv")
    _report_density(density_results)
    figures.append(plot_query_vs_density(density_results, results_dir, d.n_fixed))
    figures.append(plot_speedup_vs_density(density_results, results_dir, d.n_fixed))

    # --- Experiment B: N-sweep under two scaling regimes --------------------
    print("\n### Experiment B — scaling regimes ###")
    results_by_scaling: dict[str, list[RunResult]] = {}
    for mode in hydra_cfg.regimes.scalings:
        print(f"\n--- regime: {mode} ---")
        mode_cfg = replace(
            cfg, scaling=mode, fixed_clusters=hydra_cfg.regimes.fixed_clusters
        )
        res = run_benchmark(mode_cfg, verbose=False)
        results_by_scaling[mode] = res
        _report_slopes(res, f"{mode} density", min_n=cfg.asymptotic_min_n)
    _write_csv(results_by_scaling["constant"], results_dir / "timings.csv")
    figures.append(
        plot_scaling_regimes(results_by_scaling, results_dir, min_n=cfg.asymptotic_min_n)
    )

    # --- Supporting figures (constant-density context) ----------------------
    sample = generate_dataset(
        1000,
        points_per_cluster=cfg.points_per_cluster,
        cluster_std=cfg.cluster_std,
        cluster_spacing=cfg.cluster_spacing,
        noise_fraction=cfg.noise_fraction,
        random_state=cfg.random_state,
    )
    figures.append(plot_dataset(sample, cfg.epsilon, cfg.minpts, results_dir))
    figures.append(plot_neighborhood_size(cfg, results_dir))

    # --- Experiment C: epsilon sensitivity ----------------------------------
    print("\n### Experiment C — epsilon sensitivity (query-time slopes) ###")
    slopes_by_eps = _run_sensitivity(cfg, hydra_cfg.sensitivity)
    figures.append(plot_sensitivity_slopes(slopes_by_eps, list(cfg.backends), results_dir))

    print("\nSaved:")
    for path in (results_dir / "density.csv", results_dir / "timings.csv", *figures):
        print(f"  {path}")


if __name__ == "__main__":
    main()
