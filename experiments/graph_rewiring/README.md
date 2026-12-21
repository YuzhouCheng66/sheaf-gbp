# Can tree rewiring relieve over-squashing?

A narrow bridge can carry a sum and lose most of a permutation. This experiment varies the target, the edges and the solver independently. The main result is that **which links a tree retains matters more than whether it is a tree**. Training labels identify useful links here. With those links available, even direct regression can be very competitive.

## Verify the results offline

Run from this directory with Python 3.11 or newer, standard library only. Keep assertions enabled.

```sh
python3 -B shift/twigverify.py
```

The verifier checks the package and 18 source/output manifests from nine successful stages. It checks 8,653 method runs, 2,068 summaries and 5,775 paired mean differences, including the consistency of road errors with the 14 daily measurements. It checks the timing record counts and does not train networks or recompute bootstrap intervals. The separate native timings refer to existing fits.

* [Run summaries](results/shift/twig-summary.csv) contain predictive errors, graph construction and fit times, inference costs and message counts.
* [Paired results](results/shift/twig-paired.csv) subtract the MSE of A from that of B. A positive gain favors A. Each comparison uses only common seeds or layouts.
* [Main protocol](shift/TWIG-PLAN.md), [GraphSAGE implementation](shift/TWIG-NEURAL.md), [width and layout follow-up](shift/TWIG-FOLLOW.md) and [early stopping](shift/TWIG-STOP.md) document which decisions came after the first results.

## The comparison

The two halves are depth-`h` binary trees with a ring through the leaves on each side. One edge joins the roots. The left leaves draw independent standard normal signals. The right leaves must recover either a hidden permutation, a normalized four-source mixture or the same normalized sum. With 16 sources, a static linear transfer of rank at most one has population MSE at least 15/16 per destination on the permutation by best rank-one approximation. A rank-one map suffices for the sum. The bound applies to the **total transfer rank**. Wider states or a sequence of different messages can raise it.

The table uses all eight seeds for depth 4. Each model gets 512 training, 256 validation and 2,048 test frames per seed. Topology-only heuristics use no target labels. Task edges connect each destination to a source ranked by absolute training correlation. The tree variant forces those links into a spanning tree. The full graph variant keeps the original edges too.

| Method | Permutation MSE | Mixture MSE | Shared sum MSE |
|---|---:|---:|---:|
| Original graph + GBP | 0.94960 | 0.78621 | < 1e-10 |
| Tree by path usage, deletions only + GBP | 0.94960 | 0.78621 | 0.47871 |
| FoSR + GBP | 0.93921 | 0.83450 | 0.22305 |
| Greedy total resistance reduction + GBP | 0.93881 | 0.81324 | 0.14699 |
| Full graph with task edges + GBP | 0.00885 | 0.37783 | 0.52835 |
| Tree with task edges + GBP | **0.00297** | 0.46424 | 0.79094 |
| Same tree construction with shuffled endpoints | 0.92856 | 0.89980 | 0.79094 |
| Learned combination of four task trees | 0.00227 | 0.13456 | 0.32666 |
| Tree plus four task edges, low-rank correction | 0.76082 | 0.78655 | 0.65016 |
| Full graph with task edges + validation-selected early GBP | < 1e-10 | 0.37677 | 0.69473 |
| Direct regression on four ranked sources | < 1e-10 | < 1e-10 | 0.76496 |

The Gaussian precision is `I + λL`. Each target has a training-fitted affine readout. With one correct adjacent source, one synchronous update gives a nonzero multiple of that source. Calibration can undo the multiplier. This explains the early result without implying that GBP has converged. The design also fails under a changed permutation, reported as `shifted`. Replacing the graph cannot guarantee accuracy for a different target.

### Accuracy, time and cost on the same three seeds

GraphSAGE uses seeds 17, 41 and 73. Filter the summaries to `pair4` and `matched3` for this comparison. Time is the median amortized microseconds per frame for the Python implementation, with a separate native C++ column where measured. Counts are mean directed scalar transmissions per frame. The last column charges a virtual edge once per shortest-path hop on the original graph.

| Method | MSE | Python µs | Native µs | Scalars | Scalar-hops |
|---|---:|---:|---:|---:|---:|
| Original GBP | 0.94523 | 17.30 | 1.460 | 3,162 | 3,162 |
| Deletion-only tree GBP | 0.94523 | 11.98 | 0.029 | 122 | 122 |
| Task tree GBP | 0.00318 | 12.28 | 0.029 | 122 | 378 |
| Task tree linear MPNN | < 1e-10 | 4.03 | 0.286 | 1,098 | 3,402 |
| Task tree residual GraphSAGE | 0.00198 | 95.25 | — | 17,568 | 54,432 |
| Direct regression on the top source | < 1e-10 | 0.26 | 0.004 | 16 | 144 |

The timings exclude data loading, network transport and training. Their order depends on implementation. `graph_ms` and `fit_ms` report setup and learning separately. `traffic` counts numeric bytes, four per GraphSAGE scalar and eight otherwise. `cache_us` times a centralized precomputed linear map. Scalar-hops do not include congestion, headers or link contention.

### PeMS tests and result keys

For PeMS04 and PeMS08, estimate **current** standardized flow anomalies at 16 hidden sensors from 16 observed sensors. A training-only daily profile defines each anomaly. Training, validation and test use 32, 7 and 14 days respectively. Road fits have 9,216, 2,016 and 4,032 frames. At fixed depth eight, a new link can also make an unreachable target reachable.

On the 12 far layouts, mean MSE for original GBP, one task tree and four learned trees is 0.69896, 0.57389 and 0.53627 on PeMS04 and 0.58115, 0.53267 and 0.49003 on PeMS08. On PeMS04, unrestricted direct regression reaches 0.50505. Layouts reuse the same days. Road intervals use paired daily differences averaged across layouts before circular three-day block resampling. Synthetic intervals resample paired seeds. Treat the many intervals as exploratory.

| Keys | Meaning |
|---|---|
| `pair`, `mix`, `avg` followed by 3, 4 or 5 | Permutation, mixture or shared sum with 8, 16 or 32 sources |
| `p04`, `p08` with optional `F` or `N` | Fixed corridor, far masks or near masks |
| `all`, `matched3` | All available runs for that model, or first three. These overlap |
| `orig`, `usage`, `base`, `taskG`, `task1`, `shuffle` | Original graph, path-usage tree, random tree, added task edges, forced task tree or shuffled task edges |
| `one`, `early`, `walk`, `sage`, `route` | One-step GBP, early GBP, linear MPNN, residual GraphSAGE or partial sums at specified width |
| `avg4`, `stack4`, `chord`, `restore` | Equal or learned fusion of four trees, low-rank task correction or restored original edges |

## Rebuild in a fresh directory

[replay.py](replay.py) runs serially and refuses to overwrite any existing directory. In the shell examples, run on a compute node. The `--tables` option needs NumPy and SciPy. It reuses the deposited records and regenerates both summary tables including resampling intervals.

```sh
work=$(mktemp -d)
python3 -B replay.py --tables "$work/tables"
```

For a full CPU replay, install NumPy, SciPy, PyTorch and a GNU C++17 compiler on Linux. The original environment used PyTorch 2.1.2. Place the four files from the [pinned PeMS source list](results/shift/jo-source.csv) in one folder according to the source project's terms. Pass that folder to the runner. It checks SHA-256 before staging copies. No raw traffic inputs are included here.

```sh
work=$(mktemp -d)
python3 -B replay.py --inputs /path/to/PeMS "$work/full"
```

The runner executes linear and Gaussian fits, neural fits, additional masks, width controls, native timings, stopping and summaries. Outputs go to `results/shift/` within the fresh directory. The [PBS scripts](hpc/) document the original partitioning and have checks tied to the archived stage outputs. Use the Python runner for a new experiment. The original width attempt encountered a singular matrix. [twigwidth.py](shift/src/twigwidth.py) handles the zero-penalty case by least squares and produced the retained records. The package excludes the failed executable and scheduler logs. Timings and numerical details may differ across builds.
