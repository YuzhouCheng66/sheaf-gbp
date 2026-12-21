# Learning to query two models under two risk constraints

[中文说明](README.zh-CN.md) · [Four-model panels](panels.csv) · [Pilot policies and updates](extension.csv) · [Twelve-model comparisons](summary.csv) · [Earlier methods](../design/)

Each round buys two reports. Can a policy improve the mean estimate and reduce parallel waiting time while keeping every endpoint's exposure fixed? This choice precedes inference. Its benefit comes from adapting the sampling distribution. Ordinary and Sheaf GBP can both use these observations.

## Try the policy offline

Run from this directory with Python 3.11+ and the standard library.

~~~sh
python3 -B - <<'EXAMPLE'
from cert import load_case, policy, Z
x = load_case('prefix', 'equal')['x']
for h in [(), (0, 4), (0, 6)]:
    print([Z[i] for i in h], [str(p) for p in policy(x, h)])
EXAMPLE
python3 -B verify.py --panels
~~~

The matching probabilities start at (1/3, 1/3, 1/3). The two histories lead to (1/3, 2/3, 0) and (0, 1/3, 2/3). Each index in Z specifies a matching and two signs. For each reward in [0,1], draw +1 with that probability and −1 otherwise, using independent coins. The --panels check skips rebuilding the twelve-model summary.

## What is being estimated?

Choose one of the matchings 12|34, 13|24 and 14|23, then query one of its two edges uniformly. Each endpoint has conditional inclusion probability 1/2. The two-report mean is unbiased for the full row mean. Expected additive charges are unchanged when endpoint costs are independent of partners.

On xRouteBench let $X_i$ be correctness under the answer key and $S_i=\min(\ell_i/10\,\mathrm{s},1)$ be normalized historical time. On the observed edge compute $A=(X_i-X_j)^2$ and $B=1-|S_i-S_j|$. With fixed exposure, a gain in mean $A$ reduces MSE by one quarter of the gain. A gain in mean $B$ reduces expected normalized wait by half.

We enumerate all 495 four-model subsets of the first 12 lexical endpoints on each of six tasks, using 2,100 questions. These 2,970 finite populations overlap. Histories sample with replacement from a fixed task. Protection compares expected risk each round with uniform sampling for every admissible law. Individual histories can lose.

| Fourth-round design | Common coefficient | MSE reduction × 1,000,000 | Normalized wait reduction × 1,000,000 |
|---|---:|---:|---:|
| Independent uniform pilots | 27/16 | 0.1880 | 0.3760 |
| Preplanned pilots | 243/128 | 0.2115 | 0.4230 |
| Adaptive pilots | 81/32 | 0.2820 | 0.5640 |
| Explicit cubic construction | — | 0.1253 | 0.2507 |
| Weighted update without separate protection | — | 76.3782 | 93.3687 |

For the first three rows, center the three matching means of each reward and multiply by 2/3. Call the vectors $u,v$. The common reward gain is the coefficient times $\|u\|^2\|v\|^2-(u^\top v)^2$. Aligned directions give zero. The 50% relative increase applies to the coefficient in this four-round problem. Absolute improvements are small. The weighted comparator worsens MSE on 524 panels and wait on 1,028, with 1,552 losing on at least one axis. The ceiling row of panels.csv is a bound.

* [Joint calculation](shift/src/lindenjoint.py) checks the cubic rule by tensor contraction. [Panel records](results/shift/linden-joint0.csv) include mean rewards, determinant, weighted alternatives and the known-law max-min benchmark.
* [Validation](shift/LINDEN-GATE.md) and [repeated updates](shift/LINDEN-LONG.md) use 64 histories per panel on the same populations.
* [Twelve-model protocol](shift/LINDEN.md) uses 57 PromptEval subjects, 48 TabRepo tasks with probability and vote targets, and six xRouteBench tasks with delay weights 0, 0.25 and 1. In [summary.csv](summary.csv) select task=ALL and method=c8. The paired task intervals against quarter-bonus matching MOSS include zero. Timings describe the policy implementation. Prices, tokens and delays come from archived reports.

## Verify deposited records offline

Use Python 3.11 or later with assertions enabled in this directory.

```sh
python3 -B cert.py
python3 -B verify.py
```

The first program checks four rational certificates without a solver. The second also checks the SHA256 inventory, the 28 source/result manifests from 14 successful compute jobs, the failed attempt's source manifest, complete cohort summaries, 1,728 corners, exact integer tail thresholds including the immediately lower cutoffs, 32 synthetic aligned values, 2,970 panels, long-horizon updates, both validation rules and timing pairs. This checks the deposited evidence and internal identities. It does not fetch raw benchmarks or re-execute the cluster. SHA256 provides integrity relative to the manifest, not independent provenance.

For preplanned and adaptive pilots the original numerical search omitted two first-round equalities. The exact checker adds the two equations and zero dual multipliers. It also checks the returned distribution at the empty history against uniform thirds. Both stored solutions satisfy these equalities without modification. Only the fourth-round-only control named end is exempt.

The flow solutions are in results/shift/linden-opt1.csv and linden-blind1.csv. In cert.py, call load_case(mode,'equal')['x'] with mode fixed, blind or prefix and pass the resulting vector and the history to policy. Each history element is the index in Z of a matching (0, 1, 2 in the paper's order) and two rounded signs. The code returns three exact fractions for the next action. Choose an edge uniformly from that matching. The three nonterminal actions are protected in expectation in all three cases. The additional end case asks for fourth-round protection only. Changing the solver can yield a different optimal basis. Check the rational proof on the deposited primal and dual arrays. A numerical optimizer result alone is insufficient.

Only the **equal primal** and **sum dual** are used for each proof. The exploratory fixed-pilot sum primal did not reconstruct exactly from bounded-denominator rounding. It is retained in the raw log and is not used. In particular, the statement is a maximum of the common coefficient. It does not require either coordinate alone to be maximized by the equal solution.

## Full replay from public tables

Use a Linux compute job with network access, GNU C++17, Python 3.11+, NumPy, SciPy including HiGHS and PyArrow. Use a fresh scratch directory with sufficient room for public tables, generated arrays and result shards. The aggregate replay invokes all current successful stages. No language model services or paid calls are needed.

```sh
python3 -B reproduce.py --plan /path/to/new-scratch
python3 -B reproduce.py --panels --workers 4 /path/to/new-four-model-run
python3 -B reproduce.py --workers 6 /path/to/new-scratch
```

The plan only lists the stages. Use --panels to restrict a new run to the four-model study and its LPs. Each run requires a different fresh directory. A full replay separately downloads all input tables (subject to continued availability and their source terms), compiles the kernels and recalculates outcomes. Timings, solver bases and pseudorandom sequences can change across compilers or library versions. The runner compares selected outputs with tolerances. Inspect differences before drawing conclusions. The HPC runs used the individual scripts in **hpc/**. The aggregate public runner is a convenience wrapper. Its command plan was checked, without an additional fresh network replay.

* [xRouteBench](https://huggingface.co/datasets/ulab-ai/xRouteBench/tree/ea4b6e1b29d9a734f55f0a637baf326bad6aa681) uses the six generic test tasks of pgxdata.py. The primary four-model study uses every subset of four of the first twelve lexical endpoints, with a target specific to the subset. Recorded times and snapshot charges are illustrative. They are not live prices or online measurements.
* [PromptEval](https://huggingface.co/datasets/PromptEval/PromptEval_MMLU_correctness/tree/1639d5ea14c362f6964f260ae81bd903af760187) uses the pinned manifest in shift/prompt-files.csv. Prompt selection and panel indices are in lindenrun.py.
* [TabRepo](https://huggingface.co/datasets/Tabrepo/tabrepo/tree/0889d0cec8a962f6df44454b4d9b994ac3c9c5d2) uses the 2023_11_14 release with fold-zero predictions selected by lindenget.py. Each eligible task contributes probability and thresholded-vote panels to separate analyses.
* See shift/LINDEN*.md for chronological design notes. The additional blind-schedule calculation follows the adaptive program. The small synthetic rotation was evaluated analytically and at rational inputs. The validation follow-up reuses the pilot data, including proposal and validation tapes, never a new test population.

The cluster log tables are results/shift/linden-accounting.csv and linden-failures.csv. Across the 14 successful jobs and one failed attempt the sum of PBS wall times was 809 seconds and recorded CPU time summed to 1,245 seconds. These are sums across overlapping jobs. The failed attempt (opt) was a two-dimensional sparse stacking error in the original LP script. Corrected script lindenlp.py completed in stage lp. Do not run the archived failed script lindenopt.py. Only successful trials contribute to the tables. Public accounting uses stage labels in place of scheduler IDs.
