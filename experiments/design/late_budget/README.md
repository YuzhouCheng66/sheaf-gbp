# Late knowledge of the channel budget

Compare a policy that knows the width before making its measurements with one that learns it later.

[Study index](../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Summary](summary.csv) · [Recorded tables](results/shift/)

[Stage commands](STAGES.md) list the original compiler flags and worker calls. Use separate scratch directories. Some tasks require upstream archives or earlier fitted arrays. No raw inputs or scheduler metadata are distributed.

## Replay the mathematical certificate

On a compute node with Python 3.11 and GNU C++17, use the following command. Use a single worker by omitting the argument.

```sh
python3 -B replay.py 8
```

It creates a clean temporary tree with only three source files, 705 frozen policy descriptions and 241 mixture entries. It recomputes every integer enclosure, checks the explicit mixtures, independently rebuilds the interval inputs and runs the decision checker with overflow instrumentation. Each of eight outputs must agree byte-for-byte with its archived counterpart. No network, raw observations, numerical Python packages or commercial solvers are required. On CX3 this procedure was run as job 267430. The price checker is independent of the optimizer, while the integer moment routines are shared. The proof of their error bounds is in Appendix D. Passing this replay does not prove the analytic derivations automatically.

## Interpret the tables

The summary has one measurement per row. The study column identifies the calculation.

* real comes from the frozen real-valued tree study. Gaussian gives pointwise certified lower bounds and the two uniform guarantees. The public result concerns the optimal common design at each known variance. The smaller specified bound is constructive.
* two_bits reports paired predictions in Appendix F. The brier fields are squared one-hot error including unconstrained affine scores. J25 and J100 denote calibration-label budgets.
* oracle and flow use a bijective collector with finite interfaces. open permits arbitrary collector functions. rescored uses the earlier protocols with the stronger open denominators. Digits is the six-view experiment in those four studies. rho is the weight of the aggregate or numerical component. Permutation 0 is the original grouping and 1, 2 use two additional seeds.
* audit is the minimum over held-out gains divided by the best held-out redesign in the relevant class, then averaged across groups. worst uses training denominators and can exceed one. train is the worst training ratio. l1 through l3 are the actual losses at each width. The audit digit losses in these four studies are variance-normalized. Multiply the class losses by .9 or numeric losses by 8.25 to recover raw endpoint units. The files atrium-six?.csv already give the unnormalized digit loss.
* Read atrium-days?.csv for the delete-block diagnostic. It recalculates predictions from the frozen programs and directly averages observations outside each time block. Do not use the discarded atrium-blocks?.csv files. The references remain fixed during deletion.

## Recreate training from public inputs

Use a **new** directory on a suitable computing system. Copy shift/src/ there, retaining that layout. Do not execute output-producing scripts against the evidence directory. See [STAGES.md](STAGES.md) for worker commands. Numerical refits use Python 3.11, NumPy, SciPy, pandas and scikit-learn. Dataset preparation requires network access and respect for each original data license. The JudgeFolio package also needs its upstream dependencies. Review upstream code before importing it.

```sh
mkdir -p private results/shift
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
python3 shift/src/icget.py
python3 shift/src/icprep.py
python3 shift/src/icgroup.py
python3 shift/src/icexpert.py trees
python3 shift/src/icexpert.py krr
python3 shift/src/jnfetch.py
python3 shift/src/jofetch.py
python3 shift/src/jqget.py
```

The last command obtains JudgeFolio at fdb7ff612f6277b8deb1debf3f6813df268a8d99. Compare its data digest with results/shift/jq-data.sha256 in the release. After reviewing the upstream package, prepare the split inputs.

```sh
export PYTHONPATH="$PWD/private/jq/repo/code:$PWD/shift/src"
python3 shift/src/jqprep.py
```

The next commands show a sequential equivalent of the data experiments. Parallelize separate shards on the scheduler if desired. The historical open driver emits an unused block diagnostic with a known denominator warning. The days driver supersedes that diagnostic and checks the original prediction losses. Model fits and timings can depend on numerical libraries and hardware.

```sh
set -eu
run_shards() {
  name=$1
  count=$2
  index=0
  while [ "$index" -lt "$count" ]; do
    python3 "shift/src/atrium$name.py" "$index" "$count"
    index=$((index+1))
  done
}
run_shards features 8
for stage in digits judge ad aj lift common flow; do run_shards "$stage" 10; done
for stage in har ah hl hc; do run_shards "$stage" 4; done
g++ -O3 -std=c++17 -shared -fPIC shift/src/atriumopen.cpp -o open.so
g++ -O3 -std=c++17 -shared -fPIC shift/src/atriummatch.cpp -o match.so
for index in 0 1 2 3 4 5 6 7 8 9; do
  python3 shift/src/atriumsix.py "$index"
  python3 shift/src/atriumoracle.py "$index"
  python3 shift/src/atriumopen.py "$index" 10 "$PWD/open.so"
  python3 shift/src/atriumdays.py "$index" 10
  python3 shift/src/atriumlot.py "$index" 10 "$PWD/match.so"
done
```

The uniform lottery comparison uses atriumlot.py linked to atriummatch.cpp. The preliminary lot job incorrectly expected every single matching to achieve the global full-width optimum in a search that required only the guard and mean policies. Use the match job and its lot output files.

The source protocol notes shift/ATRIUM*.md record adaptive decisions. For the Gaussian experiment the original generation code is atriumcert.py, followed by atriumceiling.cpp for discrete checks, atriumrank.py and atriumtight.cpp for the interval search, then atriumrecheck.py and atriumverify.cpp. Follow the argument lists in STAGES.md. Frozen certificate replay is the recommended way to test the published numerical claim. It avoids sensitivity to centroid initialization and external optimizers. See [digital trees](../digital_tree/) for the earlier menu.

## Exclusions and failure ledger

* Initial judge and har batches failed on a library import. Use judgefix and harfix. The first road batch failed an assertion on the reference mean. The successful flow run uses the corrected denominator.
* The exploratory box and span programs had a non-outward endpoint rounding issue. Their preliminary box, span and cover outputs have no evidentiary role in any numerical theorem. Use discrete, tight, primal and check. The replay bypasses both preliminary searches.
* For temporal sensitivity replace the discarded blocks outputs with days as explained above. Earlier monitor snapshots and failed partial output files are excluded. A failed batch is never counted as a successful experiment.
* Prediction improvements are conditional on the specified binary reporting interfaces. No online language model calls, radio energy, graph installation costs, or wall-clock performance of a deployed robot were inferred from these comparisons.
