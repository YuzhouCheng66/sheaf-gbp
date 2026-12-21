# Relative evidence across agents

**[Paper 2 foundations and evidence](../papers/README.md)** · [Trees](gbp_trees/) · [Rewiring](graph_rewiring/) · [Sheaf applications](sheaf_robotics/) · [Frozen Paper 1](../papers/safe_pairing/)

**[Eight main experiment tracks](MAINLINE.md)** · [中文导览](MAINLINE.zh-CN.md) · [Offline checks](check_mainline.py)

This page preserves the earlier relative-score, verification and retrieval studies.

**Two-hop study** · [When should agents share a key?](relay/README.md) covers 5,672 new question groups, two prompt orders, a fixed reader and an archived expert. The [cross-domain overview](relay/DOMAINS.zh-CN.md) compares results, runtime and resource units from the earlier reports.

[中文速览](README.zh-CN.md) · [Mapping project](../README.md#sheaf-gbp) · [Reproduction guide](audits/README.md) · [Historical comparison register](audits/archive/data/families.csv)

What does an extra measurement buy when different agents use different score origins? This branch separates three choices. We assign items to agents, decide whether another measurement is necessary, then estimate a global score. The final Gaussian fit can be implemented with ordinary block GBP. The design is useful when the available comparisons leave a small, identifiable set of alternatives.

## Start with nine items

From the repository root, run a standard-library example with Python 3.10 or newer.

~~~sh
python3 -B experiments/examples/relative_scores.py
~~~

Six reports can fit two different sets of scores, with winners 6 and 4. No additional optimization on those reports can resolve the disagreement. One measurement of items 0 and 4 distinguishes the two possibilities. The example checks both branches and all 36 signed single-coordinate faults in its small design.

For a deeper check, install NumPy and SciPy in a separate environment. The archived run used CPython 3.12.3, NumPy 1.26.4 and SciPy 1.13.1.

~~~sh
cd experiments/audits
python3 -B archive/build.py
python3 -B context/verify.py
bash verify.sh
~~~

The checks run offline and can take several minutes. Keep Python assertions enabled. The [full instructions](audits/README.md) separate numerical replay, new inference, and the small exhaustive tests. Run commands that regenerate tables in a disposable copy.

## Main comparisons

**Neural retrieval.** The same MiniLM reranker runs on 48 SciFact questions. Every policy recomputes the requested scores. A single injected shift changes one candidate in one packet. The absolute interfaces disclose more information. Scores refer to this experiment only.

| Method | nDCG@10 | Full recovery | NVIDIA L40S ms | Candidate evaluations | Unpadded input tokens | Rounds |
|---|---:|---:|---:|---:|---:|---:|
| Direct absolute | .4640 | 0/48 | 33.43 | 25 | 6,236 | 1 |
| Ordinary Gaussian fit | .3886 | 0/48 | 66.25 | 50 | 12,473 | 1 |
| Trim one packet | .6685 | 45/48 | 66.69 | 50 | 12,473 | 1 |
| Gaussian fit with identical audits | .6838 | 48/48 | 72.11 | 52 | 12,972 | 2 |
| **Selected audit** | **.6838** | **48/48** | **72.08** | **52** | **12,972** | **2** |
| Checked common anchor | .6838 | 48/48 | 85.27 | 62 | 15,487 | 2 |
| Absolute with verification | .6838 | 48/48 | 70.89 | 51 | 12,721 | 2 |
| Static redundancy | .6838 | 48/48 | 99.62 | 75 | 18,709 | 1 |

The 95% paired interval for time saved over static redundancy is 26.83 to 28.27 ms. Against the matched Gaussian audit, the difference is compatible with zero. Clean direct scoring was both accurate and inexpensive. See [GPU](audits/results/gpu.csv), [CPU](audits/results/live.csv), [paired times](audits/results/gpupaired.csv) and [all replay conditions](audits/results/means.csv).

**Speech delays.** Actual FSDD recordings drive simulated channels. On the third block of 300 clips at 5 dB with one 12-sample displacement, success requires every pair error to be at most two samples. Time covers in-process acquisition and fusion. Bytes count returned lags.

| Method | Success | Mean ms | Bytes | Rounds |
|---|---:|---:|---:|---:|
| Two directions, Gaussian | 0.0% | 3.27 | 80 | 1 |
| Fixed check and refit | 40.7% | 3.70 | 82 | 2 |
| **Selected check and refit** | **77.3%** | **3.72** | **82** | **2** |
| Checked common anchor | 70.3% | 4.26 | 98 | 2 |
| Three directions, robust fit | 85.0% | 5.30 | 120 | 1 |

The selected check gained 7.0 percentage points over the checked anchor, with a paired interval of 3.0 to 11.3 points. With opposite shifts in the same packet the advantage over a fixed check disappeared. [Full ablations](audits/audio/third/stats.csv) · [GCC-PHAT and denoising controls](audits/audio/README.md)

**A failure on listwise language models.** On 128 HotpotQA questions with short passages, Qwen2.5-0.5B-Instruct violated the fixed-score assumption in every case even with an optimal single deletion. Exact inference abstained. The sliding window found both titles on 22/128 questions at 708 tokens and 3.42 serial seconds, versus 14/128 at 881 tokens and 4.26 seconds for ordinary GBP. The paired interval includes zero. [Per-question diagnostic](audits/context/diagnostics.csv) · [Method](audits/context/README.md)

## Interpret the guarantees

For a prime power q ≥ 3, q² items, at most q items per call, and 1 ≤ t ≤ q arbitrary packet errors in total, two rounds suffice for exact recovery up to translation. The optimal worst-case costs are (t+1)q+t calls and (t+1)q²+2t item evaluations. This assumes a common latent score and counts new checks against the same fault budget. It does not imply better relevance or truthfulness.

* [Code for queries and estimators](audits/code/cover.py) and [finite checks](audits/tests/falsify.py)
* [Two indistinguishable worlds](audits/results/twins.csv) and [one packet beyond the guarantee](audits/results/overload.csv). Coordinated extra errors can cause silent failures.
* [Historical index](audits/archive/README.md) covers 126 entries from two repository snapshots and 66 later comparisons. These include reruns, shared evidence, diagnostics and failures.
* [Data sources and attribution](SOURCES.md). No original corpora, speech recordings, model weights or agent chat transcripts are included.
