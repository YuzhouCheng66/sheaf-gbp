# What is lost when messages are truncated?

Keep the data source fixed and change the receiver, available history or message width. The ledger breaks down where risk changes.

[Study index](../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Summary](summary.csv) · [Recorded tables](results/shift/)

[Stage commands](STAGES.md) list the original compiler flags and worker calls. Use separate scratch directories. Some tasks require upstream archives or earlier fitted arrays. No raw inputs or scheduler metadata are distributed.

## Trace the calculations

All paths below are relative to this archive. The current results/shift/iris-* files separate raw aggregate outputs by execution shard. Identifiers for earlier archived datasets are retained. No raw sequences, labeled samples, private caches, credentials or reviewer chats are included.

| Suffix | Scientific use |
|---|---|
| added, road | Recovered worker reports, fit metadata, private array digests and loss replay errors |
| timing, ledger, link | Three decision times, five costs on the same empirical law, centralized upper check |
| shifted, online, stream | Selection, conditional and realized scores, replay controls and CPU kernel timing |
| route | Dependent local routing across 6 to 96 workers |
| transfer, steps | SARCOS and JudgeFolio comparisons and nested retraining controls |
| extend | Order and sign checks for the longer-history controls |
| replicate, auditlaw | Dense normal equations and misspecified width laws |
| history, blocks | Exact integration over previous and current widths, shuffling, temporal sensitivity |
| blend, detail | Twelve history sequences, signed changes, weights, restart and per-width comparisons |
| powerget, power | Frozen ETTh1/2 study, both directions of cross-site transfer |
| jobs, manifests | 22 scheduler entries, 41 verified input and output manifests |

In summary.csv, pool totals are unweighted means within the stated group unless marked otherwise. Route metrics group PeMS04 and PeMS08 together. Prefix savings equal frozen loss minus alternative loss. For the history experiment, 'fixed' is the improvement possible without past information, 'history' is the extra value from one previous packet, 'dynamic' their sum, and 'applied' the held-out benefit of the training-only table. In the blend study 'saving' integrates over current width, 'real' uses the realized one, and 'second' scores the latter part of the designated scenario. In the operational stream 'real' is a loss. Compare only within a study. The switch and full shuffle are constructed tests.

## Replay from original sources

Make a fresh working tree for execution. Retain input hashes separately and move generated iris CSV and output manifest files out of that tree first. Scripts use exclusive creation and refuse an existing result. Create private/iris and logs. See [STAGES.md](STAGES.md) for the commands and [coding](../coding/) for upstream sources. Restore the corresponding public files under private/jo, private/lyre and private/branch. Restore the prepared JudgeFolio split arrays at private/jq/input and private/jq/truth, using the same 29 released tasks and 20 splits. SHA-256 values in transfer identify the prepared inputs. They are dependencies, not part of the download. Prepared array serialization can depend on software versions. Do not present a replay on different sources as byte-identical.

1. Read shift/IRIS*.md for the decision history and endpoint definitions. Use Python 3.11, NumPy, SciPy, CPU PyTorch, scikit-learn, NetworkX and a C++17 compiler. Initial recovery jobs are irisadded and irisroad. The original loss CSV dependencies and provenance are included. The jobs recover private origin-level reports, checking against archived loss vectors.
2. Run iristiming, irisonline, irisledger, irisstream, irislink, irishistory, irisblend and irisdetail after private array recovery. Regenerated hash manifests and timings will differ on another machine. Update only the derived file digests on a separate replay copy if necessary after independently checking the restored inputs.
3. irisroute uses PeMS directly. iristransfer, irissteps and irisextend use the robot and judgment archives. irisreplicate is synthetic and needs no private arrays. irispowerget retrieves the two public ETT CSVs. Compare with the saved checksums before irispower. The station-specific source and target splits, all model settings and signed outcomes are in the released files.
4. Do not replay the obsolete pilot scripts as scientific endpoints. The statuses below explain why they are retained.
