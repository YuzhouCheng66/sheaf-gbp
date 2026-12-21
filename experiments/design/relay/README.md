# Relay direction and measurement selection

Vary the amount and timing of information about the receiver. Hold the number of measurements fixed and measure the effect of the chosen subspace.

[Study index](../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Recorded tables](results/shift/)

## Replay the new study

Use a fresh private Linux compute directory with at least 12 GB RAM. The neural workers used CPU PyTorch 2.1.2 and single-threaded mathematical libraries. For a portable environment use Python 3.11, NumPy 1.26.4, SciPy 1.12, PyTorch 2.1.2 CPU, pandas 2.2.3 and pyarrow 17.0.0. Different versions, CPU features and near-tied eigenvalues can change signs, fitted solutions and runtime. See [S/REPLAY.md](S/REPLAY.md) for the image study. The input builder in S checks public upstream downloads. Traffic and historical inputs are subject to their data providers' terms. These instructions reproduce the additional results in a separate directory. They use an archived packet histogram as an input. Nothing is automatically submitted to a cluster.

~~~sh
set -eu
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
test ! -e replay
for action in fetch build verify
do
  python3 -B S/shift/loom2rebuild/rebuild.py "$action" --work replay --groups mfeat network
done
mkdir -p replay/shift/src replay/results/shift
cp shift/src/grove*.py shift/src/iaget.py replay/shift/src/
cp shift/grove-input.sha256 replay/shift/
cp results/shift/loom2-trace.csv replay/results/shift/
cp replay.py replay/
cd replay
python3 -B shift/src/iaget.py
python3 -B replay.py --check
python3 -B replay.py --run
~~~

For the data-free controls run workers 0 and 1 of **shift/src/grovemechanism.py** with the same scientific Python dependencies and an empty **results/shift** directory. For the exact integer calculation call **check()** from **shift/src/groverange.py**. Table 1 timings include fitted prefix readouts. The seven-process measurement uses Unix sockets and should be run on a multicore Linux allocation. The narrow worker also downloads the [UCI Hydraulic archive](https://doi.org/10.24432/C5CW21) for the pressure tests. To work offline, stage the digest-matched file under **private/groveh/uci447.zip** inside replay. The hash is recorded in **grove-source447.csv**. The portable replay runs indices serially, so wall time can be substantial. Published submissions used one mathematical thread per worker, often multiple workers per allocation. Do not rerun the archived submission scripts blindly. They preserve historical commands and failed attempts.

## Evidence map

Paths below are stems under **results/shift/grove-**. The suffix is a data fold except for the neural workers whose suffix combines panel and seed. Standard folds are 0, 6, 7, 8. Folds 1–5 hold out the five consecutive digit pairs.

| Evidence | Stems |
|---|---|
| Scalar order and sharp proof checks | family, conflict, order, trunc, direction, proof, S/results/shift/loom2-opticcert |
| Noiseless, noisy and trace comparisons | front, profile, law, uniform, control, simple, timing |
| Sufficient test across 704 configurations | stress, range |
| Two early notices | notices, noticeavg, noticepair |
| Width-law controls, least favorable priors and pressure tests | narrow, nsource, npaired, game, least, leastpairs, source447, diag, moments, calibration, horder |
| Known widths and different link budgets | base, alloc, sweep |
| Neural initialization, matched rate, timing | fit, refit, ipc |
| Paired losses and resampling | units, aunits, funits, cunits, sunits, runits, fitunits, mean, pairs |
