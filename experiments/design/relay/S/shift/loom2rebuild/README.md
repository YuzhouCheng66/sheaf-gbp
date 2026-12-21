# Reconstructing the data for the rank-preview experiments

This directory contains public-source URLs, byte identities, the historical form split code and a portable replay of the retained score panels. Keep it beside the published **shift/src** directory. The release includes no answers, participant contact lists, model trajectories or traffic arrays. The helper defaults to no network activity. Only its **fetch** action retrieves public objects. There are no model calls and no cluster-specific dependencies.

## Reproduction on a separate compute host

Use a fresh work directory on a private filesystem with POSIX hard links and symbolic links. Run from the archive root containing **shift/**. The first command inspects only package metadata and syntax, with the Python standard library. A successful check reports 891 source objects and 145 locked input files. These are counts of files, including intermediate and derived inputs. No raw archive is needed for this check.

~~~sh
python3 -B shift/loom2rebuild/rebuild.py check
~~~

For a full rebuild, use a 64-bit little-endian Linux environment with Python 3.11. The versions below are suggested for portability. They are not a claim that a second end-to-end reproduction has been performed. Plan for several GB of disk space, at least 12 GB RAM for the largest form conversion, and one numerical thread per process. Do not enable Python optimization because the analysis uses assertions.

~~~sh
set -eu
umask 077
python3 -m pip install numpy==1.26.4 scipy==1.12.0 pandas==2.2.3 pyarrow==17.0.0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -B shift/loom2rebuild/rebuild.py fetch --work replay
python3 -B shift/loom2rebuild/rebuild.py build --work replay
python3 -B shift/loom2rebuild/rebuild.py verify --work replay
~~~

* **fetch** downloads each missing object in [inputs.csv](inputs.csv) to the indicated relative path in the new work directory, checking SHA-256 before installation. The 855 PromptEval files are fetched individually. The 24 agent archives are the largest combined download. For offline use, stage the exact objects at those paths and omit the fetch step. Files already present must match. An endpoint can move, rate-limit clients or replace a snapshot. In such cases use a permitted copy with the recorded digest. Do not silently substitute a later revision.
* **build** checks all selected source hashes, stages the historical reconstruction and validates the resulting files before installing them. It also copies the sibling experiment programs, the historical traffic loader, the form key and the original input manifests into the new work directory. It does not copy published scores or fits. The panel lookup table is installed only after its 120 files have been independently regenerated and verified. Each original experiment script expects the work directory as its current directory.
* **verify** checks the files needed by experiments against the sealed input hashes, including the new random partitions and the workplace trace. It does not need to read the original model trajectory objects again. Container bytes can vary by platform, serialization version, column type or sort order. A discrepancy fails verification even if array values might agree. Check the source hashes, Python and numerical library versions, then compare the regenerated types and shapes before making any replication claim.
* Add the same **--groups forms network** to all three actions for just the new questionnaire and trace experiments. Other groups are **probes** for both archived model studies and **mfeat** for the six-view source. The original cluster wrappers checked the six-view ZIP even if that job did not read it. The synthetic calculations require none of the downloads. The full input manifests are intentionally not shortened when a subset is built.
* The raw cache and generated response arrays in **replay/private/** belong on the authorized research host. Restrict access and omit that directory from distributed artifacts. No source program, function call or tool instruction contained in a recorded model trajectory is executed. The score parser extracts only the six required fields to memory. The replay scripts create local numerical summaries.

## Recompute the analyses

For the full reproduction below start with the newly built **replay/** directory. Existing outputs generally cause an error. The numbered invocations can be run as independent workers within a scheduler allocation. This serial version gives the same file naming and shard membership as the recorded runs. Complete each group before its summary. Runtime measurements and floating-point results can depend on the host.

~~~sh
set -eu
cd replay
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -B shift/src/loom2wire.py
python3 -B shift/src/loom2lemma.py
for i in 0 1 2 3 4 5 6 7
do
    python3 -B shift/src/loom2grid.py "$i" 8
    python3 -B shift/src/loom2price.py "$i" 8
    python3 -B shift/src/loom2extend.py "$i" 8
done
python3 -B shift/src/loom2stats.py
python3 -B shift/src/loom2summary.py
for i in 0 1 2 3 4 5 6 7 8 9 10 11
do
    python3 -B shift/src/loom2menu.py "$i" 12
done
python3 -B shift/src/loom2digest.py
for i in 0 1 2 3 4 5
do
    python3 -B shift/src/loom2robust.py "$i" 6
    python3 -B shift/src/loom2net.py "$i" 6
done
~~~

The two synthetic programs can also run from an empty directory containing **shift/src/loom2*.py** and an empty **results/shift/**. The price and robustness experiments need **forms**. The network experiment needs **forms network**. Grid, menu and extension need **forms probes**. The combined summary reads all eight price and extension shards. Build already ran the two data preparation programs for fresh forms and the office trace. Do not run them a second time in that directory.

## Data provenance and attribution

The hashes refer to the archived byte versions, independent of any later change to a source's terms. Follow the conditions of each upstream source for access and downstream use. No separate redistribution permission for third-party data is conveyed by this package.

| Group | Source and citation | Input construction and scope |
|---|---|---|
| forms | [Open-Source Psychometrics Project data and research-use statement](https://openpsychometrics.org/_rawdata/). IPIP-FFM, RIASEC and HEXACO archives. No blanket redistribution license is assumed. | The supplied key contains column names and scoring signs. The historical scripts reproduce the complete-record filters, train/test indices and half-form masks. The fresh step rejects full binary patterns reused from the historical blocks. Each of IPIP-FFM and RIASEC contributes 48 blocks of 512 training and 512 evaluation rows. IPIP-FFM also separates dates at 2017-10-04. These are records from previously studied archives. No participant identities are inferred. |
| probes | [PromptEval MMLU correctness](https://huggingface.co/datasets/PromptEval/PromptEval_MMLU_correctness), listed as MIT on the data card. Cite [Polo et al., Efficient multi-prompt evaluation of LLMs](https://arxiv.org/abs/2405.17202). | The file list pins revision **1639d5ea14c362f6964f260ae81bd903af760187**. For each sorted subject the generator seeded at 920461 plus its ordinal permutes 15 models, 100 templates and the examples, in order. Keep template positions 25 through 32 and 64 training examples. The remaining 10,394 examples across 57 subjects are held out. |
| probes | [Sierra leaderboard](https://taubench.com/), [documented submissions](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/web/leaderboard/public/submissions/README.md) and [Barres et al., τ²-Bench](https://arxiv.org/abs/2506.07982). The [software repository](https://github.com/sierra-research/tau2-bench) lists MIT. We make no blanket license claim for submitted trajectories. | The 24 source files are archived text submissions, distinct from the original paper's results. The three official splits are pinned at **9daa383b5fe51615248e320759c86a9e100ba5fa**. The extraction checks each numeric CSV against the historical digest, retains tasks complete across eight configurations and four trials, then matches the archive's lexicographic task order. Train/test counts for airline, retail and telecom are 27/20, 33/23 and 49/27. No banking panel entered the analysis. The 70 possible four-versus-four role assignments reuse the same task. |
| network | California PeMS traffic measurements from the [ASTGNN data snapshot](https://github.com/guoshnBJTU/ASTGNN/tree/9c2e19b98c4cedf1f35214d8789685b6381b3aad/data) and its [associated paper](https://ieeexplore.ieee.org/document/9346058). Upstream traffic data rights remain with their providers. | Four objects, the graph and array for each of PeMS04 and PeMS08. The loader uses 307 and 170 nodes respectively. The rank study uses traffic volume, the first 32 days for training, and all subsequent days for evaluation. Candidate and target sensors are fixed per seeded placement. These are repeated layouts on the same two networks. |
| network | [SocioPatterns, Contacts in a workplace, second deployment](https://sociopatterns.org/datasets/test/). The source identifies a Creative Commons public domain dedication and requests citation of M. Génois and A. Barrat, *EPJ Data Science* **7**, 11 (2018). | The 2015 workplace file has 78,249 contact rows across ten days. Only the timestamp column is read. From each day's first to last active 20-second bin, usable width is modeled as one plus the number of contact rows, capped at the target dimension. Transition counts respect day boundaries and divide days chronologically into halves. The trace is an independent proxy for varying availability. It is not a measurement of traffic-sensor or questionnaire network capacity. |
| mfeat | R. Duin, [Multiple Features](https://doi.org/10.24432/C5HC70), UCI Machine Learning Repository, 1998. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). | Pinned six-view digit description ZIP for the historical control and the shared input lock. The new rank replay does not infer networking costs from that earlier experiment. |

## Provenance of the implementation

The three included form preparation files are copies of the upstream experiment scripts. **historical/jobase.py** retains the traffic loading functions needed by the new analysis. **panels.py** is an independent compact replay of the retained score panels. It skips the earlier unused template blocks and unavailable banking analysis, while validating the archived bytes for every retained panel. The [reference directory](reference) contains identities, split metadata and aggregate counts only. Preserve its line endings and those of the scoring key.

The archive records the original runs. The portable helper was checked for internal manifest consistency and syntax without downloading or reprocessing the raw inputs. A clean rebuild is a separate computation.
