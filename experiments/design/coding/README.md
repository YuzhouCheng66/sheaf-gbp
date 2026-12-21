# Messages chosen before bandwidth is known

Compare digital designs with known and unknown width. Keep the certificate calculation separate from the traffic prediction task.

[Study index](../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Summary](summary.csv) · [Recorded tables](results/shift/)

[Stage commands](STAGES.md) list the original compiler flags and worker calls. Use separate scratch directories. Some tasks require upstream archives or earlier fitted arrays. No raw inputs or scheduler metadata are distributed.

## Mathematical replay

On a compute node with Python 3.11+ and GNU C++17 run

~~~sh
python3 -B replay.py 8
~~~

This calls the same verification components as the successful cluster check. It copies the saved discrete protocols and interval weights to a temporary directory, recomputes the policy enclosures using integers, rechecks the weight lower bounds and calls the C++ decision procedure on each price region with signed overflow checks. Expect 705 policies, 241 intervals and 11,968,507 boxes at .5825 with mixture floor .4457. The alternate tighter price search and the optimizer used only for proposing weights are in the lyrebound section of [STAGES.md](STAGES.md). Assertions are mandatory for these checks. The [earlier checker](../late_budget/) uses .5620.

## Traffic replay

Use a fresh working directory containing a copy of shift/src from this release. Keep frozen evidence separate. Use Python 3.11, NumPy, SciPy, CPU PyTorch and GNU C++17. No private dependency is needed by the traffic scripts. Place PEMS04.npz and PEMS08.npz from the [fixed ASTGNN snapshot](https://github.com/guoshnBJTU/ASTGNN/tree/9c2e19b98c4cedf1f35214d8789685b6381b3aad/data) under private/jo. For speed archives the source script uses the publicly linked [METR-LA](https://github.com/benedekrozemberczki/pytorch_geometric_temporal/blob/master/torch_geometric_temporal/dataset/metr_la.py) and [PeMS-BAY](https://github.com/benedekrozemberczki/pytorch_geometric_temporal/blob/master/torch_geometric_temporal/dataset/pems_bay.py) files. Source availability and applicable data terms remain with the distributors. Compare the resulting lyre-source0.csv with the release before analysis. The following serial outline is suitable for a compute allocation. The submitted scripts used ten shards in parallel.

~~~sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p results/shift
g++ -O3 -std=c++17 -march=native -fPIC -shared shift/src/lyre.cpp -o lyre.so
lib="$PWD/lyre.so"
python3 -B shift/src/lyrefetch.py
for i in 0 1 2 3 4 5 6 7 8 9
do
    python3 -B shift/src/lyreexact.py "$i" 10 "$lib" exact 04,08
    python3 -B shift/src/lyrespeed.py "$i" 10 "$lib"
    python3 -B shift/src/lyreexact.py "$i" 10 "$lib" clock 04,08 clock
    python3 -B shift/src/lyrenet.py "$i" 10 net
    python3 -B shift/src/lyrenet.py "$i" 10 nsp
    python3 -B shift/src/lyrecontrol.py "$i" 10 "$lib"
    python3 -B shift/src/lyrefast.py "$i" 10 "$lib"
    python3 -B shift/src/lyreheads.py "$i" 10
    python3 -B shift/src/lyrerecode.py "$i" 10
    python3 -B shift/src/lyreextra.py "$i" 10 "$lib" 1
    python3 -B shift/src/lyreextra.py "$i" 10 "$lib" 2
    python3 -B shift/src/lyrecorrect.py "$i" 10 "$lib" 0
    python3 -B shift/src/lyreworst.py "$i" 10
    python3 -B shift/src/lyreordered.py "$i" 10
    python3 -B shift/src/lyrealternate.py "$i" 10 "$lib"
    python3 -B shift/src/lyrematched.py "$i" 10 "$lib"
    python3 -B shift/src/lyrepolish.py "$i" 10 "$lib" dev
    python3 -B shift/src/lyrepolish.py "$i" 10 "$lib" final
done
python3 -B shift/src/lyreaudit.py "$lib"
~~~

Match predictions and gains with tolerance. Timing and file hashes of reruns will vary. Optimizer ties, numerical libraries and hardware can affect training. All locations are relative to the working directory. The scripts write exclusively and refuse to overwrite prior outputs.

## Prespecified follow-up

In the same fresh work directory, retrieve the publicly distributed archive versions using the successful fetch script. The URLs and exact digests in lyre-new0.csv should match before execution. The scripting environment and compiled library are as above.

~~~sh
python3 -B shift/src/lyrenewfetch.py
python3 -B shift/src/lyreprior.py
for i in 0 1 2 3 4 5 6 7 8 9
do
    python3 -B shift/src/lyreoutside.py "$i" 10 "$lib"
done
~~~

The files identified by LYRE-OUTSIDE and LYRE-OUTSIDE-NAMES are described in J.10. The primary contrast is order minus full. Native is the original hard network. Collector keeps all learned relay tuples. Full fixes just the six local reports and designs the downstream network. Files contain aggregate predictions in loss units. Optimization seeds share the same chronological records. No data licenses are transferred with the scripts.

## Reading the results

Each group identifier uses a panel, unit and endpoint h (0 vector, 1 sum). The panel identifiers 04, 08, 11, 12 denote PeMS04, PeMS08, METR-LA and PeMS-BAY. The exact and speed files include training gains a1–a3, training optima d1–d3, retrospective held-out optima p1–p3, and frozen test losses l1–l3. The variable audit uses p, and worst uses d. Threshold in the summary means fast, recomputing the reference within that local class. Decoder mono borrows d from the full search and is diagnostic. One-worker test uses training references and avg reports mean loss. Interval aggregates in the paper apply to Gaussian models only. The summary uses row means within panel and target. Results of fits using continuous readings are compared in loss units. The timing and continuous_timed rows concern the matched subsets only. The matched study holds the downstream maps fixed after the initial fit. The alternate study refits them after each cut sweep. In continuous_last, continuous_uniform and continuous_geometric, native means the original hard network. Order preserves its complete word partition. Steps 0 through 3 give the exact downstream refit and three rounds from that learned starting point.

Protocols are in shift/LYRE*.md. The speed transfer protocol was specified before the first speed scores. Later studies on those records are exploratory. The report distinguishes current measurement gains, geometric rank, fixed-model equivalence, empirical diagnostics and the all-signal calculation.
