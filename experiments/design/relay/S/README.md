# Width and direction controls

Compare linear, neural and quantized projections using common source splits. The timing workloads and the image reconstruction metrics have separate units.

[Study index](../../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Recorded tables](results/shift/)

## Rerunning on separate compute resources

Follow [REPLAY.md](REPLAY.md) for image, nonlinear, radio, timing and solver experiments. For other panels start from [the input reconstruction instructions](shift/loom2rebuild/README.md). Use a new private directory **replay** with the required source groups. Include **mfeat** for the direction experiment and **probes** for the archive extension. The input builder copies the experiment modules. After the earlier commands in those instructions, these are the remaining calls for the respective groups on Linux. All analysis writes to fresh filenames. Scheduler submission is unnecessary. All commands below start in **replay**. They can be run one group at a time.

~~~sh
set -eu
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
# Theory only, without external data
python3 -B shift/src/loom2orient.py
python3 -B shift/src/loom2estimate.py
# mfeat
for i in 0 1 2 3 4 5
do
    python3 -B shift/src/loom2flag.py "$i" 6
    python3 -B shift/src/loom2joint.py "$i" 6
    python3 -B shift/src/loom2charge.py "$i" 6
    python3 -B shift/src/loom2receiver2.py "$i" 7
done
# probes, using the corrected seven-width prior for PromptEval
python3 -B shift/src/loom2lawfix.py 6
# network, after the office summary has been generated
for i in 0 1 2 3 4 5
do
    python3 -B shift/src/loom2attr.py "$i" 6
    python3 -B shift/src/loom2radius.py "$i" 6
done
~~~

For archival fidelity, **loom2receiver2.py 6 7** produces the superseded matched-law calculation only. Compare panel results to **loom2-lawfix6.csv**. Use attr and radius, validate2 and receiver2 with the above correction.

## Evidence map

CSV suffixes below refer to files under **results/shift/loom2-**. A trailing asterisk denotes all shards.

| Question | Evidence |
|---|---|
| Sharp width constant and finite programs | opticcert, decimal, integer*, axis*, finite*, walsh* |
| Table 1, all 64 widths and finite sample bounds | law*, conf*, digital |
| Table 2 and alternatives | break*, cost*, couple*, rotation*, covcheck*, imgstat*, extra*, deep* |
| Table 3 and all held-out digit pairs | flag*, receiver0 through receiver5, orient, estimate |
| Latency and cost | front*, times*, deadline*, timeout*, pay*, condition*, ipc* |
| Prior mismatch and variable capacity | trace, radio*, mix*, uplink |
| Relay simulation, synthetic and cross-view | wire, joint0 through joint5, cross0 through cross5, charge0 through charge5 |
| Questionnaire and initial archive comparisons | fresh, effect, overview, price*, extend*, interval, digest-related outputs |
| New simulated postprocessing of fixed probes | lawfix6 |
| Spatial transfer | attr*, radius*, net*, office |

**historical/** contains selected aggregate records from distinct previous studies cited in Appendix E. These are context and controls. The main replication procedure concerns the new study. No raw survey answers, original model trajectories, image archives, identifiers for participants or review conversations are included. Respect each data owner's terms. See the reconstruction instructions for data sources.
