# Linear transmission on a tree

Compare one reusable sequence of directions with separately optimized widths on synthetic trees, SARCOS, sensor windows and model panels.

[Study index](../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Summary](summary.csv) · [Recorded tables](results/shift/)

## Independent replay

Run `python3 -B replay.py /absolute/empty/scratch/path` and change to that new directory on a Linux compute node. The generated scripts use one process at a time. To parallelize inside a batch allocation use the original shard ranges. The generated scripts isolate the actual dependencies. Avoid running the failed or superseded job wrappers. The main environment was Python 3.11 with NumPy, SciPy and PyTorch 2.1.2 under foss 2023a. The optional central boosting run needs scikit-learn 1.5.2 and compatible SciPy. Use separate environments if necessary. Fit time is not part of the objective. Successful outputs are created exclusively. Use a clean scratch area for a second run.

* `bash theory.sh` needs no dataset. Includes the spectral optimizer, high-dimensional construction and Gaussian code comparisons.
* For `bash windows.sh` put the inner UCI HAR Dataset zip at private/ia/signals.zip and the two ASTGNN traffic npz files in private/jo. Check the three relevant hashes in shift/grove-input.sha256. The unused digit archive in that list is not needed. Source access examples are in shift/src/iaget.py and jofetch.py.
* For `bash robot.sh` obtain the two SARCOS files specified in results/shift/branch-source.csv in the release, and run `sha256sum -c shift/branch-input.sha256` in scratch. The original acquisition utility is branchget.py. The robot script generates the inputs for the audit, QR and neural controls before they are read.
* For `bash panels.sh` prepare SARCOS plus the complete training and evaluation arrays of the repeated panels. The legacy builders are included. With PyArrow installed run `python3 shift/src/prisminputs.py --download`, then prismtau.py, prismextra.py and prismpanel.py from the same source directory using Python, keeping the scratch root as working directory. These acquire large public archives. Check the digest of results/shift/prism-panel.csv and every private/prism file against shift/loom2-input.sha256. Unrelated historical form and graph inputs in that file are not used here. The panel loader also verifies each file on access. The latest jobs used the previously frozen arrays. A fresh rebuild from evolving external endpoints was not tested in this release.
* Run `bash combined.sh` after windows and panels to reconstruct leave-one-unit checks. See the [feedback study](../feedback/).

The analysis plans under shift/BRANCH-*.md were written in stages. Each describes the intent at that stage. The executed sources and output rows record later amendments and failed predictions. All substantive model fitting, simulations and evaluation on raw data ran on Imperial CX3. Local aggregation is sufficient for the summary. A code or data hash is evidence of identity and does not certify scientific validity.
