# Spatial-query strategies for DBSCAN

An empirical study of three ways to answer the *range query* at the heart of
DBSCAN — "give me every point within `epsilon` of point *i*" — and how their
cost scales with dataset size. The clustering algorithm is held fixed; only the
neighbour-lookup data structure changes, so every difference in timing is
attributable to the structure alone.

## Research question

> How does the efficiency (**initialisation time** vs **query time**) of the
> Quadtree, Box-graph, and Linear approaches compare as the dataset size scales,
> and at what threshold does the data-structure overhead become worth it?

## The three backends

DBSCAN repeatedly asks for the `epsilon`-neighbourhood of a point. Each backend
answers that query differently:

| Backend       | Idea                                                              | Build cost | Per-query cost | Total (expected) |
| ------------- | ---------------------------------------------------------------- | ---------- | -------------- | ---------------- |
| **Linear**    | Brute force — squared distance to *every* point, keep those ≤ ε   | O(1)       | O(N)           | **O(N²)**        |
| **Quadtree**  | Recursive 2-D space partition; prune quadrants that can't overlap the query box, refine survivors by distance | O(N log N) | ~O(log N) | **O(N log N)** |
| **Box-graph** | Uniform grid of ε-sized cells; a neighbour must lie in the point's own cell or one of its 8 neighbours (a 3×3 block) | O(N) | ~O(1) | **O(N)** |

Implementation notes (see [`spatial_algo/indices.py`](spatial_algo/indices.py)):

* **Linear** keeps only a reference to the points — zero build cost — and computes
  all squared distances with a single vectorised `einsum` per query.
* **Quadtree** splits a leaf once it holds more than 16 points, stopping at a
  minimum cell size of `ε/8` to avoid pathological depth when points coincide.
  Queries walk the tree with an explicit stack, discarding any node whose
  bounding box cannot intersect the `[x±ε, y±ε]` query box.
* **Box-graph** uses cells of side exactly `ε`, so the 3×3 block around a point
  is guaranteed to contain every point within `ε`. Cells are stored sparsely in
  a dictionary, so empty space costs nothing.

All three implement the same `SpatialIndex.region_query(i)` interface, and
[`spatial_algo/dbscan.py`](spatial_algo/dbscan.py) runs unchanged on any of them.

## Methodology

### Data generation — constant density

Datasets are `sklearn.datasets.make_blobs` clusters plus 10 % uniform noise. The
crucial design choice is **how the data scales with N**.

![Example dataset](results/dataset.png)

*A single generated dataset (N=10000): Gaussian blobs (coloured by DBSCAN
cluster) embedded in uniform noise (grey). Small stray colours are noise points
that happened to clump into incidental clusters — genuine DBSCAN behaviour.*

The naïve approach — a fixed number of clusters in a fixed-size box — has a trap.
As N grows, that fixed region just gets **denser**, so the number of points
within `ε` of any query point grows ∝ N. Then *every* backend does O(N) work per
query (the grid's 3×3 block, the quadtree's pruned region, and the linear scan
all return O(N) points), and all three collapse to O(N²), differing only by a
constant factor. This is not a hypothetical — it is exactly what an earlier
fixed-domain version of this benchmark showed.

To expose the true complexity classes we instead hold **density constant**: the
number of clusters grows ∝ N and they are scattered over a domain whose **area
grows ∝ N** (linear extent ∝ √N), with cluster spread and noise rate fixed. Each
`ε`-ball then contains O(1) points on average, regardless of N.

![Dataset scaling](results/dataset_scaling.png)

*The same generator at three sizes. The domain grows (±5 → ±15 → ±35) and the
cluster count grows with it (4 → 9 → 39), but each cluster keeps the same size,
spread, and spacing — the local density is identical.*

We verify this empirically by sampling points and counting how many neighbours
fall within `ε`:

![Neighbourhood size](results/neighborhood_size.png)

*Average neighbourhood size stays flat at ≈ 13 points across two orders of
magnitude of N (the dip at N=100 is the degenerate single-cluster regime). This
is the precondition that lets per-query cost reflect the data structure rather
than a ballooning neighbourhood.*

### Experimental setup

* **N sweep — dense and wide.** 100 → 2000 in steps of 100 (fine resolution
  through the crossover region) plus anchors at 3000, 5000, 7500, 10000 (so the
  asymptotic O(N²) divergence is unmistakable). 24 sizes in total.
* **Fixed parameters.** `epsilon = 0.5`, `minPts = 5`, `cluster_std = 1.0`,
  `cluster_spacing = 10`, `noise_fraction = 0.10`, held constant across every run
  so we compare *algorithmic efficiency*, not clustering accuracy.
* **Metrics**, recorded per run with `time.perf_counter`:
  1. **initialisation time** — building the index (≈ 0 for Linear),
  2. **query time** — the DBSCAN clustering loop, which is dominated by the range
     queries,
  3. **total time** — init + query.
* **Statistics.** Each (backend, size) cell runs **1 discarded warmup + 10 timed
  repeats**. The warmup absorbs cold-cache / lazy-import costs. Results are
  reported as **mean ± 95 % confidence interval** using a Student-t interval
  (appropriate for the small sample), drawn as shaded error bands.
* **Fairness gate.** Before any timing is trusted, all three backends are
  asserted to produce *identical* clusterings at each size. Cluster ids depend on
  DBSCAN's visit order, so the check compares the *partition* (each cluster as a
  set of member indices, ignoring noise), which is order-independent.

## Results

### Total time

![Total time](results/total_time.png)

On linear axes the story is immediate: Linear curves upward quadratically while
the two structured backends stay close to straight lines. CI bands are tight
enough to be barely visible at this scale.

| N      | Linear total | Quadtree total | Box-graph total |
| ------ | ------------ | -------------- | --------------- |
| 100    | 0.41 ms      | 0.84 ms        | 0.59 ms         |
| 500    | 3.90 ms      | 5.88 ms        | 3.58 ms         |
| 1000   | 11.98 ms     | 12.45 ms       | 7.20 ms         |
| 2000   | 40.74 ms     | 26.35 ms       | 15.29 ms        |
| 5000   | 219.6 ms     | 69.0 ms        | 36.9 ms         |
| 10000  | 827.5 ms     | 142.1 ms       | 74.7 ms         |

### Query time and measured complexity

![Query time](results/query_time.png)

On log-log axes a power law is a straight line whose slope is its exponent. The
legend reports each backend's slope from a least-squares fit on the asymptotic
tail (N ≥ 1000); below that, a fixed per-query overhead (the pure-Python driver
loop and per-call numpy cost) inflates small-N times and biases the slope
downward, so the asymptotic regime is the fair place to measure it.

| Backend   | Measured slope | R²    | Expected exponent |
| --------- | -------------- | ----- | ----------------- |
| Linear    | **≈ 1.85**     | 1.000 | 2.0  (O(N²))      |
| Quadtree  | **≈ 1.03**     | 0.999 | ~1   (O(N log N)) |
| Box-graph | **≈ 1.02**     | 0.989 | 1.0  (O(N))       |

Linear tracks the dashed O(N²) guide; both structured backends track the dotted
O(N log N) guide. The lines **diverge by slope**, not merely by a constant
offset — the defining signature of a different complexity class. (Linear's 1.85
rather than a clean 2.0 is honest: even at N=10000 a residual O(N) component — the
Python-level DBSCAN driver loop — slightly softens the quadratic; the slope keeps
creeping toward 2 as N grows.)

### Initialisation cost

![Init time](results/init_time.png)

Build cost on log-log axes. Linear is effectively free (~5 µs even at N=10000).
The grid builds in a cheap O(N) pass (~2.3 ms at N=10000). The quadtree's
recursive pure-Python construction is the priciest (~32 ms at N=10000) and grows
the fastest, as its O(N log N) build implies.

### Where the time goes

![Time breakdown](results/time_breakdown.png)

Splitting each backend's total into build vs query (as a share, since absolute
times span orders of magnitude):

* **Linear** is ~100 % query at every size — there is nothing to build.
* **Box-graph** spends a small, roughly constant slice (~3–10 %) on its build.
* **Quadtree** spends a *notable* ~15–23 % on its build, and this share does **not**
  shrink with N — because its O(N log N) build is the same order as its query
  work, build cost tracks query cost rather than vanishing beside it. This is the
  quadtree's main weakness here and why the simpler grid wins overall.

### Speedup over the linear scan

![Speedup](results/speedup.png)

The payoff, expressed as Linear-total ÷ backend-total:

* Below N ≈ 300–400 both structures sit **under** parity (slower than Linear) —
  their build and bookkeeping overhead is not yet repaid.
* They cross parity in the low hundreds and then accelerate away.
* By N=10000 the grid is **≈ 11×** faster and the quadtree **≈ 5.8×** faster, and
  both gaps keep widening because the complexity classes differ.

### Crossover threshold

The smallest N at which Linear's 95 % CI band for total time stops overlapping
the best structured backend's — i.e. it becomes *statistically significantly*
slower — is **N ≈ 500**. Concretely: at N=100 Linear is fastest (0.41 ms vs the
grid's 0.59 ms and the quadtree's 0.84 ms); by N=500 the grid has overtaken it
(3.58 ms vs 3.90 ms); and from there the structures pull away decisively.

## Findings

1. **The complexity classes separate cleanly once density is bounded.** Linear's
   measured exponent sits near 2, both structured backends near 1 — matching
   theory (O(N²) vs O(N log N) / O(N)). The headline result depends entirely on
   the constant-density data design; without it, all three degrade to O(N²) and
   the structures look like a mere constant-factor win.

2. **The crossover is early (~500 points).** Below it, the linear scan's zero
   build cost and tight inner loop make it the fastest option. Above it, the
   structures win, and the win is statistically significant (non-overlapping CIs),
   not noise.

3. **Initialisation overhead is real but modest, and the grid amortises it best.**
   The grid's build is an order of magnitude cheaper than the quadtree's and a
   small fraction of its own runtime. The quadtree pays a persistent ~1/5 of its
   time building — a consequence of an O(N log N) pure-Python construction — which
   is why, despite a better theoretical query bound than brute force, it loses to
   the structurally simpler grid across this whole range.

4. **The grid (Box-graph) is the best general choice here**, fastest at every size
   from ~500 points up and with the lowest build cost, because its constant-time
   3×3 cell scan does the least redundant distance work on roughly uniform-density
   data. The quadtree would be expected to pull ahead on strongly *non-uniform*
   data, where empty regions let its pruning shine and fixed grid cells waste
   memory — a natural follow-up experiment.

5. **Methodological takeaway.** The dense sweep and confidence intervals were what
   exposed the original fixed-domain flaw (parallel, not diverging, log-log lines)
   and confirmed the fix. Measuring asymptotic complexity requires both a wide N
   range *and* an experimental design that holds the per-query workload bounded.

## Project layout

```
spatial_algo/
  indices.py     # LinearIndex, QuadtreeIndex, BoxGraphIndex (shared interface)
  dbscan.py      # backend-agnostic DBSCAN
  data.py        # constant-density make_blobs + uniform noise generator
  benchmark.py   # timing harness, CIs, power-law fit, clustering-agreement check
  plots.py       # all figures
main.py          # runs the full sweep; writes results/ (CSV + PNGs) and prints
                 # the measured exponents and the crossover threshold
```

## Running

```bash
uv run main.py
```

Outputs land in `results/`: `timings.csv` (mean + CI columns for every cell) and
the eight figures referenced above. Tune the experiment via `BenchmarkConfig` in
[`spatial_algo/benchmark.py`](spatial_algo/benchmark.py) — sweep sizes, `epsilon`,
`minPts`, repeats, and the data density (`points_per_cluster`, `cluster_spacing`,
`noise_fraction`).
