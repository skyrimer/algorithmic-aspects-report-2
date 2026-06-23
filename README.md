# When does a linear scan beat a spatial index for DBSCAN?

An empirical investigation into the range-query backends of DBSCAN across varying
neighbourhood-density regimes. The clustering algorithm is held fixed throughout;
only the data structure used to answer "give me every point within `epsilon` of
point *i*" changes. Every timing difference is therefore attributable to the data
structure, not to the clustering logic.

---

## Research question

> Across neighbourhood-density regimes, how do the linear scan, quadtree, and
> box-graph DBSCAN range-query backends compare, and **at what neighbourhood size
> k does the linear scan become competitive with — or faster than — the structured
> approaches?**

This frames the problem as an investigative question rather than a foregone
conclusion. The conventional wisdom — "spatial indices always outperform brute
force for large N" — is only true when the data is sparse relative to the query
radius. The study makes the controlled variable explicit: **k**, the average
number of points within `epsilon` of a query point (the neighbourhood size), and
sweeps it from a small constant to k ≈ N to locate the exact crossover.

---

## Background: the three backends

DBSCAN repeatedly asks for the `epsilon`-neighbourhood of a point. Three
algorithms answer this query at different cost:

| Backend       | Core idea                                                         | Build | Per-query   | Total (sparse k) |
| ------------- | ----------------------------------------------------------------- | ----- | ----------- | ---------------- |
| **Linear**    | Brute force — compare every point, keep those within ε            | O(1)  | O(N)        | **O(N²)**        |
| **Quadtree**  | Recursive spatial partition; prune nodes whose box cannot overlap the ε-ball, refine survivors | O(N log N) | O(log N + k) | **O(N log N)** |
| **Box-graph** | Uniform grid of ε-wide cells; every neighbour falls in the 3×3 block around the query cell | O(N) | O(k)   | **O(N)**         |

### Implementation fairness

A subtle but critical correctness requirement: for the comparison to be
algorithmic rather than implementation-level, **all three backends must pay the
same per-element access cost** in their distance loops.

The point cloud is converted **once**, outside any index and untimed, into a
shared plain Python `list` of `(x, y)` tuples. Every backend is then built from
that same list. Linear keeps only a reference to it (O(1) build, genuinely no
preprocessing), while Box-graph and Quadtree build their structures on top. All
distance arithmetic is pure Python throughout — no NumPy vectorisation inside any
query — so timings measure how many comparisons each algorithm makes, not how fast
C code runs.

An earlier version of this study had Linear iterating the raw NumPy array (one
`float(pts[j,0])` call per element) while the structured backends iterated Python
tuples. That per-element penalty alone made Linear look slower than it should at
high density, masking the real crossover. The shared-list design removes this bias.

---

## Why neighbourhood density is the decisive variable

The per-query work of each backend, for a full DBSCAN run of N queries, breaks
down as:

| Backend   | Query work per DBSCAN run | Scales with k? |
| --------- | ------------------------- | -------------- |
| Linear    | N × N comparisons         | **No** — always scans all N |
| Box-graph | N × ~k comparisons        | Yes — proportional to k |
| Quadtree  | N × (log N + k) ops       | Yes — grows with k |

Linear's total cost is independent of k. The structured backends' cost grows with
k. This means the speedup ratio (Linear ÷ structure) ≈ N/k:

- **k small (e.g. k = 10, N = 1500):** ratio ≈ 150×. The structure is
  overwhelmingly faster.
- **k = N/2 (k = 750):** ratio ≈ 2×. Structures are barely worth the build cost.
- **k = N:** both backends do ~N distance checks per query, but the structures
  carry additional bookkeeping (9 dict lookups per query for the grid; tree
  traversal for the quadtree) that Linear does not. Linear can now win on the
  constant factor.

The crossover is therefore not a function of N alone — it is a function of k/N.
The study controls this directly by varying the spatial spread of the data.

---

## Methodology

### Data generation

Datasets are generated using `sklearn.datasets.make_blobs` (Gaussian clusters)
plus uniform noise, via [`spatial_algo/data.py`](spatial_algo/data.py). Two
scaling designs are used:

* **Constant density (`scaling="constant"`):** the number of clusters grows ∝ N
  and the domain area grows ∝ N (side ∝ √N). Each ε-ball therefore captures O(1)
  points on average regardless of N. This is the design that keeps the complexity
  classes separated.

* **Fixed domain (`scaling="fixed"`):** a small, fixed number of clusters in a
  fixed-area domain. Growing N packs more points into the same space, so k grows
  ∝ N. All three backends degrade toward O(N²) under this design.

For **Experiment A** (the density sweep), the neighbourhood size k is varied
directly by shrinking `cluster_std` — tightening a single Gaussian blob packs its
points closer together until every point sees every other within ε, driving
k from ~6 to ~N.

### Measuring k

k is **measured empirically** per cell, not assumed. After generating the
base-seed dataset, a sampled LinearIndex pass computes the mean neighbourhood
size. This is the x-axis of the headline figures: ground truth, not a proxy
derived from parameter values.

### Timing and statistics

Each `(backend, cell)` combination runs:

- **3 warmup passes** (discarded) to absorb cold-cache / interpreter JIT costs.
- **N timed repeats**, each on an **independently generated dataset** (seed =
  `random_state + i`). This means the 95 % confidence intervals capture
  **between-dataset variance** as well as timing jitter — the CIs speak to
  whether the result holds across datasets of this kind, not just one instance.
- Results are reported as **mean ± 95 % Student-t CI**, drawn as shaded bands.

Repeat 0 uses `random_state` for every backend at a given size, giving a common
reference dataset for the clustering-agreement check.

### Correctness gate

Before any timing is trusted, all three backends are asserted to produce
**identical clusterings** on the base-seed dataset. Cluster IDs depend on DBSCAN
visit order and are not meaningful, so the check compares the order-independent
*partition* (each cluster as a frozenset of member indices, ignoring noise). A
mismatch raises an immediate error.

---

## Experiments

### Experiment A — density sweep at fixed N (headline)

**Purpose:** directly locate the k at which each structure loses its advantage
over the linear scan, by holding N = 1500 fixed and sweeping k from sparse to
fully dense. `cluster_std` is shrunk from 6.0 → 0.1 (nine steps), raising the
measured k from ~6 to ~1500 ≈ N.

**Why this design:** varying N confounds the effect of density and dataset size.
Fixing N and varying k isolates the density variable cleanly.

![Query time vs density](results/query_vs_density.png)

*Query time vs measured k at N=1500. Linear's curve is nearly horizontal — it
always scans all 1500 points regardless of how many are returned. The structured
backends rise steeply, converging with Linear near k ≈ N.*

| k     | Linear    | Quadtree  | Box-graph | Quadtree speedup | Box-graph speedup |
| ----: | --------: | --------: | --------: | ---------------: | ----------------: |
|     6 | 107.4 ms  |   6.9 ms  |   3.4 ms  | **15.6×**        | **31.9×**         |
|    12 | 108.3 ms  |   9.0 ms  |   5.0 ms  | 12.0×            | 21.5×             |
|    29 | 111.2 ms  |  13.6 ms  |   9.3 ms  | 8.2×             | 12.0×             |
|    78 | 113.5 ms  |  25.4 ms  |  21.3 ms  | 4.5×             | 5.3×              |
|   169 | 120.2 ms  |  44.1 ms  |  41.3 ms  | 2.7×             | 2.9×              |
|   419 | 134.4 ms  |  88.9 ms  |  83.7 ms  | 1.5×             | 1.6×              |
|   916 | 153.8 ms  | 160.6 ms  | 133.8 ms  | **0.96×**        | 1.15×             |
|  1404 | 162.6 ms  | 196.0 ms  | 158.2 ms  | 0.83×            | 1.03×             |
|  1500 | 161.0 ms  | 184.0 ms  | 155.4 ms  | 0.87×            | **1.04×**         |

![Speedup vs density](results/speedup_vs_density.png)

*Speedup (Linear total time ÷ structure total time). Above the dashed line the
structure is faster; below it Linear wins. Dotted verticals mark where each
backend crosses parity.*

#### Crossover thresholds

| Structure | Linear reaches parity | Linear becomes faster |
| --------- | --------------------- | --------------------- |
| Quadtree  | k ≈ 916 (**≈ 0.61 N**) | k ≈ 916 (**≈ 0.61 N**) |
| Box-graph | k ≈ 1500 (**≈ N**)     | never within range     |

#### Why the two structures differ

**Quadtree loses to Linear once k ≳ 0.6 N.** When neighbourhoods are large,
almost no bounding boxes can be pruned — the tree traversal visits most nodes and
then still has to refine ~k ≈ N candidates with a distance loop. This means the
quadtree's total per-query work is approximately `log N (traversal) + N (refinement)`,
while Linear does only `N (scan)`. The traversal overhead is pure dead weight once
pruning stops working. At k=1500, Quadtree takes 184 ms vs Linear's 161 ms — a
14 % penalty.

**Box-graph never loses.** Its query consists of exactly nine dictionary lookups
(to read the 3×3 cell block) plus a distance loop over the k candidates. When
k = N all candidates are in those nine cells and the loop does N distance checks —
identical to Linear's scan. The nine dict lookups are O(1) overhead regardless of
k or N, so Box-graph's total work always stays at most slightly above Linear's.
At k=1500, Box-graph (155 ms) is marginally faster than Linear (161 ms) — the
grid's cell structure slightly concentrates cache-warm tuples, giving a 4 % edge.

---

### Experiment B — scaling under two density regimes

**Purpose:** show that Experiment A's per-k finding manifests as a *slope change*
when N is swept instead of k. Under constant density k stays O(1), so complexity
classes separate as expected; under a fixed domain k grows ∝ N, so the structured
backends lose their asymptotic advantage.

![Scaling regimes](results/scaling_regimes.png)

*Left: constant density (k ≈ constant) — clear separation of complexity classes.
Right: fixed domain (k ∝ N) — structured backends converge toward O(N²).*

#### Fitted complexity exponents

| Backend   | Constant density | Fixed domain | Change |
| --------- | :--------------: | :----------: | :----: |
| Linear    | 2.03 ≈ O(N²)     | 2.04 ≈ O(N²) | +0.01  |
| Quadtree  | 1.12 ≈ O(N log N)| 1.53         | **+0.41** |
| Box-graph | 1.05 ≈ O(N)      | 1.61         | **+0.56** |

**Linear's slope is unchanged** (2.03 → 2.04). It always does N² work; density
is invisible to it.

**Both structured backends degrade substantially.** Quadtree rises from 1.12 to
1.53; Box-graph from 1.05 to 1.61 — a larger absolute increase than the
quadtree's, because Box-graph has essentially no overhead when k is small, so the
relative growth is greater when k balloons.

Neither structure reaches slope 2.0 within N=50–1000 because the transition is
gradual. The fixed-domain slopes (~1.6) sit between O(N) and O(N²), reflecting a
mixed regime where k is already large but the N-sweep has not yet reached the
asymptotic tail. Experiment A shows this same transition from a different angle:
at k≈420 (roughly N/3), the quadtree speedup is already down to 1.5× — far from
the sparse-data 15× — matching the degrading-slope picture in Experiment B.

**The two experiments tell the same story from complementary viewpoints:** vary k
at fixed N (Experiment A) or vary N under two density conditions (Experiment B).
Both confirm that the crossover is driven by k/N, not N alone.

---

### Experiment C — epsilon sensitivity

**Purpose:** confirm that the findings from Experiments A and B are not artefacts
of the particular `epsilon = 0.7` chosen. The constant-density N-sweep is repeated
at four epsilon values to verify that each backend stays in its complexity class.

![Sensitivity slopes](results/sensitivity_slopes.png)

*Fitted exponents per backend across ε ∈ {0.5, 0.6, 0.7, 0.8}. All four ε values
give the same qualitative picture: Linear near O(N²), Quadtree near O(N log N),
Box-graph near O(N).*

| ε   | Linear | Quadtree | Box-graph |
| --- | :----: | :------: | :-------: |
| 0.5 |  2.02  |   1.14   |   1.06    |
| 0.6 |  2.04  |   1.12   |   1.06    |
| 0.7 |  2.02  |   1.14   |   1.07    |
| 0.8 |  2.02  |   1.12   |   1.06    |

**Slopes are stable to ±0.02 across a 60 % increase in ε.** Increasing ε raises
the expected neighbourhood size (larger ε captures more points), but the
constant-density design counteracts this: the domain grows proportionally so that
the actual measured k stays bounded at O(1). The conclusions are therefore
robust to the choice of epsilon within the tested range.

#### Constant-density validation

The precondition for complexity-class separation — k staying bounded as N grows —
is verified empirically:

![Neighbourhood size](results/neighborhood_size.png)

*Mean neighbours within ε plotted across the N-sweep. The curve is approximately
flat, confirming the constant-density design. Without this property, all three
backends would degrade to O(N²) and the study would only measure constant factors.*

---

## Discussion

### When should you use each backend?

The results support a concrete, characterisable recommendation:

**Use a spatial index whenever the data has genuine cluster structure.**
Under constant density (well-separated clusters, bounded neighbourhood size),
Box-graph is 10–32× faster than the linear scan at N=1500 and the advantage only
grows with N. The O(N) vs O(N²) complexity difference is not a theoretical nicety
— it is a factor-of-30 in wall-clock time at practical dataset sizes.

**The linear scan is competitive only when k ≳ 0.6 N.** This is the regime of
dense, few-cluster data where nearly every point is within ε of nearly every
other — DBSCAN itself would label the whole dataset as a single cluster and the
range query has no structure to exploit. In this regime:
- A quadtree is the worst choice: its tree traversal becomes dead weight,
  and it is up to 14 % *slower* than the linear scan.
- A box-graph just barely keeps pace with the linear scan (within 4 %).
- The linear scan is the simplest correct choice.

**Box-graph is the robust default.** It dominates at low density, degrades
gracefully at high density, and is never beaten. The quadtree is the most fragile
— strong when pruning works, but the first to lose when neighbourhoods are large.

### Why Box-graph degrades more gracefully than Quadtree

At high k, both structures end up doing ~N distance checks per query, just like
Linear. The question is what additional overhead they carry:

- **Box-graph:** exactly 9 dict lookups per query, O(1) regardless of k or N.
  Total overhead over N queries: 9N — a fixed additive term.
- **Quadtree:** a tree traversal visiting ~log N nodes per query, even when nothing
  prunes. Total overhead: N log N — a term that grows with N.

This is why Box-graph stays near Linear at k ≈ N while Quadtree falls measurably
behind. The grid is structurally closer to the brute-force scan.

### The fixed-domain trap

Experiment B shows what happens when density is not controlled: the structured
backends' slopes rise from ~1 toward 2. This is not a failure of the structures —
it is an inherent consequence of the data design. When k grows with N, every
backend does O(N) work per query and the total is O(N²) regardless. The spatial
structures keep a smaller constant factor, but the *complexity class advantage*
disappears.

This is why the data generation design is critical. A naïve experiment that uses a
fixed-size domain with increasing N would conclude "all algorithms are O(N²), the
structures just have a smaller constant" — which is true for that data but
misleading about the algorithms. The constant-density design exposes the real
difference.

### Implications for practical DBSCAN usage

1. **Profile your neighbourhood size before choosing a structure.** Compute the
   mean number of points within ε for a sample of query points. If k/N is well
   below 0.5, use a spatial index (preferably a grid). If k/N approaches 1.0,
   the linear scan is simpler and no slower.

2. **The crossover is early for well-clustered data.** In the constant-density
   regime, even at N=50 the structured backends are already 3–4× faster. There
   is no warm-up period where the linear scan is preferable.

3. **The quadtree's pruning advantage only holds when pruning actually works.**
   On data with large, spread-out clusters and a wide ε, most of the tree is
   visited anyway. The box-graph's fixed 3×3 cell lookup is more predictable.

4. **Epsilon matters for data quality, not algorithmic ordering.** As long as ε
   is chosen so that clusters form (k > minPts) and don't bridge (2ε < cluster gap),
   the relative ordering of the backends is stable across ε values.

---

## Findings

1. **Yes — the linear scan can beat a spatial index, and the crossover is
   characterisable.** At fixed N=1500, Linear overtakes the Quadtree once the
   average neighbourhood holds k ≳ 0.6 N points (~916 points). It reaches parity
   with the Box-graph only at k ≈ N. Both thresholds are defined by the ratio k/N,
   not N alone.

2. **The mechanism is the candidate-set size.** Linear's query cost is flat in k
   (always N comparisons); the structured backends' query cost rises with k. The
   speedup ratio ≈ N/k — a direct consequence of the relative work each algorithm
   does. Experiment B confirms this from the N-scaling direction: fix the domain
   so k ∝ N and the structured backends' complexity exponents climb from ~1 toward 2.

3. **Box-graph is the robust choice across all density regimes.** It is the fastest
   at every sparse setting (up to 32× over Linear at k=6) and never loses to Linear
   even at maximum density. The quadtree is the most fragile: its tree-traversal
   overhead becomes dead weight when pruning fails, making it the one structure
   the linear scan can definitively beat.

4. **The regime where Linear wins is also the regime where DBSCAN's premise fails.**
   k ≳ 0.6 N means most of the dataset is within ε of most other points — the data
   is essentially one dense mass with no separable cluster structure. A spatial
   index exists to exploit cluster structure; when that structure is absent, brute
   force is the right tool.

5. **Epsilon choice affects data quality but not the algorithmic ordering.**
   Across ε ∈ {0.5, 0.6, 0.7, 0.8}, all three backends maintain their complexity
   classes to within ±0.02 in fitted exponent. The conclusions are not
   epsilon-specific.

6. **Implementation fairness changed the result.** When Linear iterated raw NumPy
   array elements (per-element C→Python cost) while structured backends used Python
   tuples, Linear appeared uncompetitive even at k = N. Using the same shared Python
   list for all backends revealed the true crossover and confirmed that
   Box-graph is genuinely not beaten at any density tested.

---

## Project layout

```
spatial_algo/
  indices.py     # LinearIndex, QuadtreeIndex, BoxGraphIndex
                 #   — all built from a shared Python coords list
  dbscan.py      # backend-agnostic DBSCAN (region_query returns list[int])
  data.py        # dataset generator (constant/fixed scaling) + to_coords()
  benchmark.py   # timing harness, Student-t CIs, empirical k measurement,
                 #   run_density_sweep, run_benchmark, fit_power_law
  plots.py       # all six figures
main.py          # orchestrates Experiments A/B/C; saves results/
conf/config.yaml # all experiment constants — single source of truth
```

## Running

```bash
uv run main.py
```

All outputs land in `results/`:

| File | Contents |
| ---- | -------- |
| `density.csv` | Experiment A rows with measured k, per-backend timings |
| `timings.csv` | Constant-density N-sweep (Experiment B baseline) |
| `query_vs_density.png` | Headline: query time vs k at fixed N |
| `speedup_vs_density.png` | Speedup over Linear vs k, with parity crossings |
| `scaling_regimes.png` | Total time vs N under constant vs fixed density |
| `sensitivity_slopes.png` | Fitted exponents across four ε values |
| `dataset.png` | Example labelled dataset for visual context |
| `neighborhood_size.png` | k vs N — validates the constant-density design |

Tune via `conf/config.yaml` or override on the command line:

```bash
uv run main.py density.n_fixed=2000 density.repeats=20
uv run main.py benchmark.epsilon=0.6 regimes.fixed_clusters=5
uv run main.py 'density.cluster_std=[8.0,4.0,2.0,1.0,0.5,0.2,0.1]'
```
