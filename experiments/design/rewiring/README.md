# Which two reports should we query?

Compare a direct assignment with controlled changes in pair probabilities, including changes in deployment order and off-support controls.

[Study index](../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Summary](summary.csv) · [Recorded tables](results/shift/)

## Replay on a compute node

This directory retains the full analysis code, summary and input checks. Large per-trial files are regenerated in scratch. Run with assertions, Python 3.11+, NumPy, SciPy, scikit-learn, PyArrow, Clarabel and GNU C++17. Use an unused absolute path. Network access to the source tables is required. Add CPU PyTorch for the inherited studies and keep [unlabelled](../unlabelled/) alongside this directory. Omit --all to run only the external tasks and four-vertex controls. Aggregation requires the full run.

~~~sh
python3 -B reproduce.py /scratch/new-run --workers 4 --all
python3 -B aggregate.py /scratch/new-run > /scratch/rebuilt-summary.csv
~~~

The timing columns depend on hardware and library versions. Review paired differences at the task level. Separate policy histories from independent tasks.

## Reading summary.csv

All MSE and gain columns use the original [0,1] scale. Multiply by 1,000 for the paper. Filter task=ALL for group means. gain is reference risk minus method risk. loss is the fraction of negative paired design gains and q10 is their tenth percentile including both signs. The MCSE is conditional on the tasks, computed from independent panels. lower and upper use task-level dispersion. The rare run is an exception, with cumulative gain and regret in its native units, task indexing the weight/horizon cell followed by the law (0 null, 1 positive, 2 negative, 3 local positive, 4 local negative).

* line covers development (small=.1, posterior=.5), test external (posterior=.1) and extra the remaining tasks (bound=Algorithm 1). The rate study adds adaptive rates to development and test. Frozen is direct assignment, half a half mixture with D, latent a component draw. The policy times in ms include one pilot fit and deployment for compiled learners. Negative timings in raw extra rows mean that a direct counterfactual design was integrated without timing it. Legacy, inside, one and unmasked are the four repeated/single-fit controls described in E. Plug uses the pilot second moment. Center and fast use a centered latent update at one and three times the fitted step, capped at .5.
* direction covers the first 24 tapes for all 91 original panels. cap changes to a second WILD panel, with 64 tapes per task. For cap3_minus_assignment the D column denotes the assignment comparator under Algorithm 1. The direct column holds the direct gain difference. In the other direction rows direct is gain of a pure policy versus D. For direction and cap, ms measures marginal proposal formation including checks, excluding the graph solve and deployment. For path, names specify the direction followed by the rule. Fixed=.1, slow=.01. The fresh run writes per-trial data under results/shift in scratch. Scripts beginning with larch contain the new work. No raw third-party response table is included.
* short, main and long use the second-panel pilot sweep. away groups all historical transfers by destination, pair retains every ordered source and target, and budget1/4/16 contain both orders. pure and alg denote the proposal and (4). For the repeats, recheck stores replicated policy contrasts for every original ordered pair. The method gain in the budget rows denotes the two-barrier rule. budget_fraction_median divides each allowance by default suffix risk and rate_range_tasks counts eligible tasks. mean_cumulative_gain sums MSE improvement over each target stream before averaging. bound averages (5) per item, cert_positive counts strictly positive empirical-law certificates.
