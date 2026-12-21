# Replaying the projection and uplink studies

Run from the extracted archive root. The first command reads the plan without creating files, accessing the network or launching workers. The second checks archived output SHA-256 digests and script syntax. It also checks the selected programs against the supplied job manifests when present. These checks use only the Python standard library.

~~~sh
python3 -B replay_vision.py
python3 -B replay_vision.py --check
~~~

For an independent rerun, use a Linux CPU compute host with Python 3.11, NumPy 1.26.x and SciPy 1.12.x. Install PyTorch 2.1.2 CPU for the neural suite. A private working directory, at least 12 GB RAM and several GB of free disk are recommended. The controller runs the archived worker indices serially with single-thread numerical libraries. The timing experiments use local Unix socket pairs and forked processes. Allow multiple CPUs for these measurements. No scheduler, model API, GPU or participant records are needed.

## Choose what to run

| Suite | Contents | Input files |
|---|---|---|
| theory | Axis restrictions, decimal checks and minimax optics | None |
| linear | Projection design, reconstruction, uplink transitions, covariance checks, mismatch, sensitivity, transfer, confidence and digital controls | Seven image archives and eight uplink files |
| neural | Two sets of trained controls on MNIST and Fashion-MNIST | Four image archives |
| timing | Local communication, partial acquisition, deadlines, cost comparisons and conditional refits | Seven image archives |

Omit **--suites** for all four. The complete plan has 19 stages, 60 worker invocations and 106 generated CSV files. Use the same suite selection at each step. For example, the following commands replay the linear and timing suites. **Only --fetch requests downloads.** To work offline, populate a flat cache with the filenames printed in the plan and skip the first line. Existing cache files must match the archived hashes. An inaccessible or changed public object requires a permitted copy matching the recorded SHA-256.

~~~sh
python3 -B replay_vision.py --suites linear timing --fetch --cache raw-cache
python3 -B replay_vision.py --suites linear timing --check --cache raw-cache
python3 -B replay_vision.py --suites linear timing --run --cache raw-cache --work new-run
~~~

The destination **new-run** must not exist. The runner copies verified raw files and selected programs there and recomputes the tables in **new-run/results/shift/**. Use a separate fresh destination for another run. The theory-only command is **python3 -B replay_vision.py --suites theory --run --work new-theory**.

## Data and interpretation

The three source inventories give exact URLs and byte digests for [MNIST and Fashion-MNIST](results/shift/loom2-fetchimg.csv), [Kuzushiji-MNIST and CIFAR-10](results/shift/loom2-more.csv) and [Mahimahi uplink traces](results/shift/loom2-uplink.csv). Respect the upstream terms. No raw data are redistributed. The reader uses image intensities without labels. The replay reconstructs the transition counts for the 5, 20 and 100 millisecond bins and checks their digest. The link traces supply a simulated width process. The local timing experiment measures a separate workload.

The archived jobs used different CPU allocations. Some runs requested the Haswell OpenBLAS kernel. The portable runner uses the host's supported default. Timing, deadline outcomes, eigenvectors in tied subspaces, trained controls and numerical tolerances can vary. Compare statistical summaries rather than expecting identical regenerated CSV hashes. The corrected validation script is used throughout. The earlier unsuccessful validation and drift runs are excluded. The offline package checks were run during preparation. A fresh data download and full portable rerun have not been performed.
