# Reproducing the six-view stress test

Run `python3 run.py` with NumPy and curl. From another directory, supply the path to the script. The default output location is beside the script. Use `--out /path/to/new-directory` to preserve the supplied results. To run offline, add `--archive /path/to/multiple+features.zip`. The script reads the six verified text files in memory and never extracts the archive. The default run downloads the official archive into memory. A change to the ZIP container is allowed only when all six member SHA-256 digests still match.

## Attribution and data

Robert Duin (1998), [Multiple Features](https://doi.org/10.24432/C5HC70), UCI Machine Learning Repository. The official dataset card lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The [source archive](https://archive.ics.uci.edu/static/public/72/multiple+features.zip) is omitted. The derived results standardize and split the published descriptors, fit linear models and report aggregate errors. No original digit images are used.

The SHA-256 digest of the downloaded ZIP was `898a50a7637f1ed5a8cee2493aaa0e7f4d52795c412f59b0969ec7c3046ee7bd`. Member digests and the fixed view order are in `run.py`. All 2,000 rows of every feature matrix are used. The 200-row digit order is specified by UCI.

## Outputs and checks

* `DESIGN.md` records the primary analysis and a subsequent exploratory comparison.
* `scores.json` gives aggregate MSEs, signed errors by source, counts of favorable and adverse view pairs, paired conditional bootstrap intervals, sensitivity folds and runtime versions. Values within 1e-12 of zero are ties for counting view pairs. A positive delta favors edge-specific messages.
* `sources.csv` gives validation-selected penalties, validation and test scores, and destination-specific test scores. In each row the source's own destination field is blank. Fold zero is the primary split. Folds 1 through 5 hold out classes 0/1, 2/3, 4/5, 6/7 and 8/9 respectively. The mean baseline has no penalty and appears only in the JSON. The `broadcast` key means shared rank 5b, while `plus` means the exploratory shared rank b+1.
* Closed-form optima are tested against independent Cholesky whitening and singular values at penalty 0.1 and ranks 1, 4 and 16 on the primary training sets. On every test set the script checks that orthonormal destination coordinates and projected source messages reproduce every fitted linear predictor. Floating-point roundoff may vary across linear algebra libraries.

The 30 task losses for each test image are paired throughout inference. Each source rotates through a different prediction problem, so these 30 tasks do not supply independent replicates. Physical transmission costs, estimator calibration, raw image recovery, and improvement over an unrestricted conventional factor graph are outside this test.
