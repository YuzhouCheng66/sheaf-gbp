# Does sharing a key help a reader?

[中文解读](README.zh-CN.md) · [Other domains and earlier failures](DOMAINS.zh-CN.md) · [Rebuild instructions](REBUILD.md) · [Experimental chronology](PLAN.md)

A biography can answer a question even when the question never names its subject. One article mentions a person, another has that person's name as its title. We retain this connection until selecting the pair. We test separately whether to pay for a stronger retriever.

**Main finding.** The relationship helps. An ordinary factor graph equipped with the same relationship recovers the same decisions. On the second fresh panel, a model with the directed features retrieved 91 more correct pairs than a model trained with query coverage alone. A supervised Beam Retrieval archive still beat the full local model by 77 pairs.

## Verify without models

From here, use Python 3.12 with NumPy and SciPy. The numerical checks need no API or cluster. They take several minutes. See [REBUILD.md](REBUILD.md) for scope and versions.

~~~sh
python3 -B code/verify_rank.py
bash verify.sh
~~~

## Data and information access

We use [HotpotQA distractor](https://huggingface.co/datasets/hotpotqa/hotpot_qa/tree/1908d6afbbead072334abe2965f91bd2709910ab/distractor). Each question comes with ten articles. We shuffle them before prediction. The gold set has exactly two articles. Retrieval EM means getting both. The official benchmark's supporting facts use sentence identifiers.

* The local model uses 20,000 labeled training questions. A separate 1,500 training questions supply development and calibration. Normalized development-set strings are excluded from training.
* We exclude the earlier 1,504 question groups. A and B are disjoint panels of 1,536 each. C is another disjoint batch of 2,600. These are internal subsets of the public development split. We saw A retrieval counts before freezing the [follow-up](FOLLOWUP.md) and the [batch audit](TARGET.md).
* The frozen cross-encoders receive no additional task labels here. We align the [Beam Retrieval authors' predictions](https://github.com/canghongjian/beam_retriever/blob/902980bfb5bd47a963569ab9c3621fd5ae81204a/results/retrieval/hotpot_pred_best_retr.json) using original question IDs, all article contents and the exact permutation. The authors' training code selects on development EM. Its archived service cost is unknown.

## Quality, latency and work

Counts of exact pairs and warm mean selection times. A CPU process uses one thread. Neural rows run on an L40S. The machines and training budgets differ. A dash means unavailable.

| Method | A / 1,536 | B / 1,536 | A ms | Local work per question |
|---|---:|---:|---:|---|
| BM25 | 480 | 471 | 0.35 | 10 articles |
| MiniLM | 685 | — | 8.18 | 1,444 non-padding tokens |
| BGE | 1,118 | — | 23.88 | 1,591 tokens |
| BGE with query expansion | 1,166 | — | 46.87 | 3,395 tokens |
| Trained document classifier | 1,231 | 1,215 | 2.26 | 10 scores |
| Personalized PageRank | 1,270 | 1,249 | 2.59 | 10 scores and graph |
| Gaussian graph smoothing | 1,241 | 1,213 | 2.56 | 10 scores and graph |
| Pair with only document features | 1,172 | 1,173 | 3.24 | 45 pairs |
| Pair plus coverage | 1,328 | 1,324 | 6.93 | 45 pairs |
| Pair plus incidence | 1,408 | 1,408 | 5.66 | 45 pairs |
| **Joint model with both** | **1,432** | **1,415** | **5.67** | 45 pairs, 132 features each |
| Ordinary max-sum | 1,432 | 1,415 | 5.70 | Same logits |
| Raw Gaussian projection | 1,223 | 1,213 | 5.70 | Same logits |
| Transformed Gaussian, T = 1 | 1,436 | 1,416 | 5.69 | Same logits |
| Transformed Gaussian, T = 0.1 | 1,432 | 1,415 | 5.69 | Same logits |
| Beam archive | 1,501 | 1,492 | — | Archived expert decision |

[All A arms](results/test-summary.csv) · [All B arms](results/confirm-summary.csv) · [B paired contrasts](results/confirm-contrasts.csv) · [Retrained ablations](results/confirm-factorial.csv) · [Five seeds](results/replicates.csv) · [Title overlap](results/strata.csv) · [GBP iteration check](results/gbp-iteration.csv)

Feature extraction for training used roughly 100 process-seconds. Fitting the full 262,480-byte estimator on assembled features took 12.32 seconds. The cost of acquiring the labels is outside these figures. Coverage and incidence ablations compute both feature groups even when the estimator uses just one.

## A common Qwen reader

Answer EM counts out of 384 per panel for Qwen2.5-1.5B-Instruct. Only the question position changes between columns. The final columns refer to A with the question first. Tokens include input and output at the reader. Times add separately measured selection and reading and exclude orchestration. The BGE row additionally uses 1,594 encoder tokens on average. A plus marks missing Beam time.

| Evidence | A first | A last | B first | B last | Reader tokens | Serial ms |
|---|---:|---:|---:|---:|---:|---:|
| All ten | 70 | 131 | 75 | 140 | 1,458 | 101.53 |
| BM25 | 95 | 103 | 94 | 102 | 325 | 91.46 |
| Raw Gaussian | 132 | 163 | 133 | 162 | 285 | 94.93 |
| Joint | 136 | 176 | 147 | 184 | 283 | 94.97 |
| Beam archive | 139 | 178 | 146 | 187 | 282 | 88.68+ |
| Gold evidence | 140 | 178 | 147 | 186 | 281 | 89.08 |

[A costs](results/qa-cost.csv) · [B costs](results/qa-confirm-cost.csv) · [Question last](results/last-confirm-cost.csv) · [Prompt intervention](results/confirm-order.csv) · [Listwise Qwen replication](results/listwise_summary.csv)

With the question first on A, frozen BGE followed by the same reader answers 119/384 at 112.67 ms. The joint method answers 17 more, with a paired interval for the gain of 1.56 to 7.29 percentage points. It spends extra CPU time and uses task labels. Against the much stronger Beam archive there is no established answer advantage.

## Fewer expert calls

1. **Labeled calibration.** Accept locally if the gap between the two best pairs exceeds the third-largest calibration error gap. The resulting gate needs 401 and 400 expert requests. It matches Beam's correct counts on A and B. Five corrections and five regressions cancel on B. Random skipping at the same quota would give 93.43% expected retrieval EM on B instead of 97.14%. With constant expert costs, a saving in serial processing time requires the avoided expert calls to cost over 7.98 ms each on B. The training-distribution guarantee does not automatically transfer to new data. [B threshold sweep](results/confirm-gates.csv)
2. **No labels in batch C.** Randomly audit 910 cases and charge them. Rank disagreements by the local margin and use the third-largest audited disagreement to set a strict threshold. This gives a worst-case probability of at most 4.47% for over 13 changed outputs in 2,600. The named run saved 803 calls, changing one pair. The exact expectation is 1,059.89 saved calls. Across 5,000 random masks, 223 exceeded the budget. [Replay](results/target-routing.csv) · [Exact expectations](results/target-exact.csv)
3. **A numerical trap.** Low temperature can round many Gaussian margins to one. Accurate summation and centering recover 804 skips with the same audit mask and no change to the local predictions. [Precision check](code/stable.py) · [Saturation counts](results/saturation.csv)

## What the mathematics separates

The join matches two local reports by a shared key. In the idealized case of one continuous shared key and independent distractors, global top-two selection by separate pointwise scorers succeeds with probability at most 1/(2n−1) for n items per role. A join succeeds exactly. Ordinary max-sum can implement this join. In a different lookup model, fixed affine readouts with d alternatives and b bits of prior interactive routing attain order min(1, √(d·2ᵇ/n)). Gaussian overlap likelihoods already escape this restriction.

The learned selector uses boosted trees and exhaustive pair maximization. A sheaf specifies what evidence is shared. It does not make the Gaussian solver intrinsically faster. The finite checks are in [theory](theory/finite). For older tasks, including control, mapping, digit recognition, multi-agent QA and audio, see the [cross-domain comparison](DOMAINS.zh-CN.md).
