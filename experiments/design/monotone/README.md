# Monotone risk in repeated pair selection

Do the projected learner and its controls keep improving expected risk on the same streams? Use the GBP rows to distinguish solver error from the choice of a query.

[Study index](../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Summary](summary.csv) · [Recorded tables](results/shift/)

## Replay on a compute node

This directory retains the full analysis code, summary and input checks. Large per-trial files are regenerated in scratch. Run with assertions, Python 3.11+, NumPy, SciPy, scikit-learn, PyArrow, Clarabel and GNU C++17. Use an unused absolute path. Network access to the source tables is required. Keep the adjacent [incumbent](../incumbent/) directory for its compiler and dataset dependencies.

~~~sh
python3 -B reproduce.py /scratch/new-run --workers 4
python3 -B aggregate.py /scratch/new-run > /scratch/rebuilt-summary.csv
~~~

The timing columns depend on hardware and library versions. Review paired differences at the task level. Separate policy histories from independent tasks.

## Sources and coverage

The replay fetches the following frozen public tables. Observe the original access conditions and licenses. There are no live judge calls or model credentials. Raw third-party tables are not bundled.

* [WILD](https://huggingface.co/datasets/kensho/WILD/tree/fe90808058cbfe6748ce6d17f1af8e3bc087a681) supplies the 27 development tasks. The model list and extraction logic are in `shift/src/larchcap.py`. Every retained subtask-item key has exactly one binary score for each of twelve selected models.
* [Item-level score matrices](https://huggingface.co/datasets/madesai/what-ai-benchmarks-actually-measure/tree/312b2fc765628cadbdc6117afee77f76803f2ba1/scores) cover 48 candidate tables per panel. Each panel keeps unique, nonmissing item keys with all twelve scores in [0,1]. At least 16 eligible rows are required. The first panel retains 41 binary and four other tasks, the second retains 40 and four, and the third retains 32 and two. See `aspen-get0.csv`, `birch-testmeta*.csv` and `birch-newmeta*.csv` for the corresponding inclusion logs. An unavailable column set or zero qualifying rows can produce an excluded table. Read the binary flag only on retained tables.
* All panel analyses draw iid from each fixed empirical distribution with replacement. Model columns and items overlap across studies. The additional panel tests transfer to another set of columns on the same benchmark repository. These observations do not establish generalization to independent workloads. The complete scores are used to calculate conditional risk offline. Each online decision pays for two reports.

## Nine stages and raw fields

1. `dev` is the 16-tape WILD grid. The development kernel is `birch.cpp`. The fields `eta`, `step` and `valid` identify the normalized grid value, actual multiplier and feasibility check.
2. `test` uses the second score panel, 64 tapes. The fixed method is `node90` with endpoint controls, step 0.90 and eight pseudo-observations. The primary comparator `quarter` uses a random matching partition with a quarter MOSS bonus.
3. `new` uses the third panel, 64 tapes. Its selection in `birchtest.py` uses Yi, GPT and a mixed group of Phi and Mixtral columns.
4. `other` replays WILD and the first panel with 32 tapes. The groups `nine`, `other` and `soft` refer to the first panel. The assignment and projection audits in each of stages 2 to 4 use 96 test designs in `*audit0.csv`. The `*curve*.csv` files check the conditional gain identity at selected states from the first four trajectories. Their `t` is a zero-based state index.
5. [gbp](results/shift/birch-gbp0.csv) is a synthetic finite-iteration operator check on 12 and 24 vertices. The `exact_`, `raw_` and `fixed_` fields distinguish reference, truncated and corrected operators. Drift is in reward units. The squared-error interpretation requires balanced updates. The `rel_min` and `rel_observed` ratios compare the repaired operator to the exact projection. The timing fields cover full operators, including global operations for the repair. They are not distributed system latencies.
6. `graph` tests cycles, complete bipartite and complete tripartite graphs (codes 0, 1 and 2). Modes 0, 1 and 2 use endpoint control, the one-third baseline and the conservative schedule respectively. The incumbent on tripartite graphs is nonuniform. For sizes 6 through 48 there are 40 paths per cell, with 2,048 steps. The four-cycle has 2,048 paths per cell at 1,024 steps. At prefix `t`, `gain` and `regret` are cumulative MSE values, `current` is a single-step gain and `base` and `best` are mean disagreement rewards. Check `gain + regret = t * (best - base) / 4`.

7. `rate` adds the two schedules, step-scale sensitivity and a binary-coin ablation to the exact test and new tasks and histories. BIRCH-RATE.md specifies the post-comparison protocol. The labels c2, c8 and c16 use (6b) at the indicated constant and baseline one third. ep8 uses endpoint controls. coin8 replaces raw disagreement by an unbiased coin. In the summary only, moss, edgets and edgequarter use the paired records from the earlier runs, with their original times. Four reimplemented controls were compared with their original gains for each tape in the archival analysis.
8. `four` is a fresh model-column panel from the same score archive. See BIRCH-FOUR.md and birchfour.py for the exact order of columns and the 48 inclusion tests. In the two-factor design, c8 uses both decay and mixing, third uses neither, nomix only decays, mixonly only mixes with the c8 sequence. Field z is maximum relative contraction of an internal mass, with −1 for non-projected methods. Times here include the contraction diagnostic in the native update.
9. `cycle` uses all binary tasks of the three main evaluation panels. See BIRCH-CYCLE.md. The raw files give indices of each two-by-two panel, table sizes and counts of disagreements on the four eligible edges. Outcomes are cumulative MSE reductions without rescaling. The final digit is the number of rounds. ucb_num and ts_num have positive denominators 128 N^4 and 460800 N^3. The verifier recomputes all values using unexpanded probabilities and a second implementation of the four-cycle recursion. The target changes to the mean of four columns and the comparator is the uniform four-cycle, including fair matching tie breaks for the edge policy.

In the public-task summary, `delta` is the average gain of node90 minus the named method for test, new and other, and c8 minus the named method for rate and four. Wins and ties use that same orientation. Intervals are unadjusted, descriptive Student intervals across paired task means. The `loss` column counts gains below −1e−12 as a proportion of histories. Each bin in the new experiments is the mean within one of 16 consecutive segments (extra observations go to the earliest bins). Table and figure gains are multiplied by 1,000, except where explicitly cumulative.

For the public-data stages, `N` is the number of items in a tape. In the raw tables `base` denotes incumbent MSE, `uniform` the all-pair uniform MSE, and `face` and `allopt` the oracle MSEs on eligible and unrestricted pairs. The oracle uses the population of empirical rows. Positive `gain` is the per-item MSE reduction from `base`. Thus method risk is `base - gain`. The `last` field reports the last design, while `p8` through `p2048` average up to the named prefix or the task length, whichever is shorter. These are natural units, before any table multiplier. The `err` field is the largest deviation from target inclusion probability and `lo` is the minimum pair mass.

The fields `sec` and `setup` are seconds per trajectory for the measured loop and separate construction where applicable. The projected and assignment solvers both write native probability histories. Matching MOSS records arm choices and its conversion to a dense history occurs outside the timer. For `pilot` only fitting is timed and the initial incumbent observations count in the risk. All timings exclude offline risk evaluation, data extraction and model calls. The randomized assignment control permutes solver order and need not sample ties uniformly. The native Thompson sampler uses Gamma ratios and its draws can differ from a NumPy implementation.
