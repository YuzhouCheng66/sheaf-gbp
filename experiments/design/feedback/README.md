# One bit of feedback before sensing

Use the same sensing budget and vary the time at which the encoder learns the requested group. Each row of paired.csv represents a held-out participant.

[Study index](../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Recorded tables](results/shift/)

## Replay on a compute node

Use a fresh scratch directory for replay. Use the same Python environment as the PBS scripts (PyTorch 2.1.2, foss 2023a with NumPy and SciPy, Python 3.11). One numerical thread per worker. Use `python3 -B replay.py /absolute/empty/scratch/path prepare` to copy sources there and print commands. Run the commands in that scratch directory under a CPU allocation. The two optional targets are `core` and `views`. The core replay uses the public recordings and needs sites to permit downloads. The alternate-views study needs four existing files matching shift/grove-input.sha256. UCI mfeat.zip and signals.zip are the Multiple Features and HAR archives. For PeMS04 and PeMS08 use precisely the NPZ files specified in the companion, verifying hashes. Do not run old acquisition attempts from the release.

## Read the tables

Paths under results/shift begin with field-. Panel indices 0, 1 and 2 denote REALDISP, HuGaDB and DSADS. Indices 3–5 use disjoint locations in that order. sf denotes REALDISP self placement. IDs are public dataset indices. Raw values are not exported.

* test, fit, cert and time contain per-person errors, training designs, objective bounds and linear microbenchmarks. For fit, sum the contributions of all groups before averaging across the two grants. Mask bits start at zero. Pair indices use lexicographic order. s0 and s1 are one-based device IDs.
* net and big contain neural scores with restricted and full input. Files i, i+3 and i+6 correspond to three seeds. Average with weight count across groups, then equally over grants, subjects and seeds.
* flags and joint give the ordered certificates and new test scores where the task split did not already match the joint optimum. In joint, curve and sweep, group losses are already weighted. Sum groups before averaging.
* price and cover vary the device budget and grouping. For cover, weight each group contribution by w and sum within a partition per subject, then average subjects and partitions equally. replay checks interleaving, rank gives training curves, fast compares searches. ext contains reference predictors and more records their designs.
* switch covers four archives. A threshold of 2 flags width preferred at zero and no strict task win by full reliability. A zero threshold includes a tie at zero. ramp records independent synthetic seeds. n=0 there uses population coefficients.
* cut and graph check the single-sink flow result. nest and corr give Gaussian fusion with a variable final port and the correlated-source boundary.
* paired.csv in the root contains the individual differences for the headline contrasts. Negative values favor the comparison policy. The six protocol documents in shift distinguish prospective freezes, secondary controls and exploratory tests.
