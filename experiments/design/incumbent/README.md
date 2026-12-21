# Improving an incumbent pairing

Compare the gains from changing the matching, updating the assignment, and adjusting the step size. The four-cycle tests isolate support restrictions.

[Study index](../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Summary](summary.csv) · [Recorded tables](results/shift/)

## Replay on a compute node

This directory retains the full analysis code, summary and input checks. Large per-trial files are regenerated in scratch. Run with assertions, Python 3.11+, NumPy, SciPy, scikit-learn, PyArrow, Clarabel and GNU C++17. Use an unused absolute path. Network access to the source tables is required.

~~~sh
python3 -B reproduce.py /scratch/new-run --workers 4
python3 -B aggregate.py /scratch/new-run > /scratch/rebuilt-summary.csv
~~~

The timing columns depend on hardware and library versions. Review paired differences at the task level. Separate policy histories from independent tasks.

## Read summary.csv

* For factor, start with group=newbin, task=ALL, stream=iid, plan=match. Reference D indicates improvement over the incumbent. Other references are paired differences for the same tape. Positive gain is better. Per-item MSE is in natural units. Multiply by 1,000 for the main tables. Wins and ties count task means. Loss is the fraction of tapes with negative integrated gain. The tenth percentile is pooled over tapes. Lower and upper are descriptive paired task intervals. The comparator column is the mean reference risk. Risk concerns the focal method. Timings are milliseconds per sequence and fit_ms includes applicable measured setup. The historical source banks have separate preparation and no target pilot.
* local and fresh are within-task studies. away and across concern ordered historical transfers, averaged by destination. same replays the learned eight-arm allocations with alternative learners and checks the matching MOSS rows. In those studies raw is a proposal with residual replicas, peel uses successive assignments and random is an untrained assignment list. cap2 and cap3 constrain the proposal by the corresponding multiple of D. In factor, match, perm and repeat correspond to Table 1. Only the newbin panel is primary for the matching comparison. Some fields are only defined in specific studies. In particular direct and best are absolute gains versus D where reported.
* restart uses a paid first segment of N//4 or N//8 corresponding to the plan suffix. The vertex, pool and fixed plans differ only in the suffix dictionary construction. Best in this study is a per-suffix-item oracle gain, before charging the first segment.
* edge contains the post-review online assignment controls and oracle reference values. prefix reports the mean through min(length, task size) using the original full horizon. For the edge and prefix tables method=match denotes full-horizon matching MOSS. The oracle columns do not describe implementable policies. In edge the replay loop time for match excludes setup. Read oracle gains from gain.
* stress and cert are in native cumulative MSE reduction units, with group denoting the signed matching gap. In stress, se is a one-standard-error Monte Carlo uncertainty and fraction is the mean allocated share for matching A. In cert, exact rational numbers are in results/shift/aspen-cert0.csv. The short pilot with fair tie handling is pilotfair and pilot in that file alone deliberately favors matching A on ties. The simulation uses fair ties for edge methods and pilot.
* moment records the analytical and sampled second moments and the first informed MSE gain. cycle uses cumulative native units. The early gains are in the raw factor files. The full reconstruction includes all methods, controls and exclusions. Source data are not redistributed.
