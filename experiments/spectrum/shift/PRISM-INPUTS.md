# Rebuilding the historical inputs

The actual PBS jobs reused the earlier PromptEval archive and local arrays. The following portable replay recipe and [input helper](src/prisminputs.py) are supplied for an independent rebuild. They have not been executed as a separate end-to-end run. Start in a **fresh directory** containing a copy of `shift/`. Keep the original results separate for comparison. The scripts create new files and generally refuse to overwrite old results.

## Inputs

* [PromptEval MMLU](https://huggingface.co/datasets/PromptEval/PromptEval_MMLU_correctness/tree/1639d5ea14c362f6964f260ae81bd903af760187) supplies 855 files. The helper checks each file against [its recorded size and SHA-256](prompt-files.csv). Without `--download`, place the files at `private/quest/<name>` as listed in the manifest. For subject index `b` in sorted order, NumPy's default generator seeded with `920461+b` permutes models, templates, then questions. The helper reconstructs the first 64 training rows of block 1 and both splits of blocks 2 and 3. These five files per subject let [prismpanel.py](src/prismpanel.py) check the old splits before extracting positions 25–32 of the same template permutation. Questions and model roles are reused. No previous task scores, SWE-bench data or historical QUEST jobs are needed for this replay.
* [τ-bench](PRISM-DATA.md) uses zero-based rows 0–31 of [the source list](prism-tau.csv), followed by row 32 and the official splits. Compare the new `sha` and `panelhash` fields in `prism-intake.csv` and `prism-extra.csv` against the supplied tables before claiming identical data. The archive can change. The [coverage amendment](PRISM-AMEND.md) replaces index 19 with 32 for a possible separate banking analysis. The observed complete panel did not reach its minimum size. The three retained train/test counts after requiring all binary rewards were 27/20, 33/23 and 49/27. All 70 candidate masks per test task share that task.
* [Synthetic Ising trees](src/prismtree.py) need only NumPy and no downloads.

## Linux replay

Use Python 3.11, NumPy 1.x, SciPy, scikit-learn, PyArrow and mpi4py with a compatible MPI installation. A C++17 compiler builds the shared library loaded by `portcore.py` at import time. Run from the new root and adjust the MPI process count to the allocated CPU cores. Archive ingest requires network access. The commands use four workers for each MPI program.

```sh
set -eu
mkdir -p results/shift private/quest private/prism private/facet
export PYTHONPATH="$PWD/shift/src"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
g++ -O3 -std=c++17 -fPIC -shared shift/src/facetplan.cpp -o private/facet/plan.so
python3 -B shift/src/prisminputs.py --download
python3 -B shift/src/prismtau.py
python3 -B shift/src/prismextra.py
python3 -B shift/src/prismpanel.py
python3 -B shift/src/prismtree.py
mpirun -np 4 python3 -B shift/src/prismcore.py
mpirun -np 4 python3 -B shift/src/prismscore.py
mpirun -np 4 python3 -B shift/src/prismfield.py
python3 -B shift/src/prismsum.py --write
python3 -B shift/src/prismfieldcheck.py --write
```

The cluster scripts document their original environment and check additional historical manifests. The commands above bypass those cluster-specific wrappers. Check new panel identities and split sizes in `results/shift/prism-panel.csv` against the released table. Timing and serialized file bytes may vary by machine and library version. In the archived results directory, running the last two scripts **without** `--write` checks their reported summaries without fitting or downloading.
