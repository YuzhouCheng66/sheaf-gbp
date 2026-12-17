# Historical evidence and comparison data

The appendix and these tables give the evidence available before the present study. Start with [the comparative register](data/families.csv) for the interventions and the units of evaluation. Use [the original 126 records](data/ledger.csv) for the two public repository snapshots. All later analyses are separate from the new experiments in the parent paper. A count of rows, conditions, scenarios or files never gives a count of independent replications.

## Layers and identifiers

| Layer | Provenance | Coverage | Important dependency |
|---|---|---|---|
| H001–H126 | Pinned repository history | 32 control entries, 20 synthetic 2D, nine HouseExpo, one scan, two building, 13 furnished 3D, 18 noisy 3D, one proposed world model, 30 HotpotQA | Archived results, diagnostics, incomplete plans and corrections |
| R01–R07 | Retrospective examples from H | Control, mapping, E7 and language history | Drawn from H, with E7 means rechecked from saved rows |
| S01–S15 | study, *When Do Restrictions Help Gaussian Belief Propagation?* | Equivalence, matching, coupling, coding, graph transfer, sensing, Multiple Features | Later packages reuse several of these settings and scores |
| G01–G13 | general, *Task-Specific Communication for Sheaf Gaussian Belief Propagation* | Actuation, global reconstruction, evidence transfer, diagnostic interventions | Reuses some earlier synthetic scenes and question corpora. Includes separate fresh panels |
| A01–A16 | atlas, *When Local Scores Disagree* | Factor checks, design enumeration, positioning, specialist fusion, ARC, Emotion | Same test images reused across assignments, repeated prompts within item |
| F01–F15 | field, *When Can Agents Stop Asking?* | Fixed and adaptive decisions, error propagation, evidence selection, calendars, serving | Same science items across model panels. New 640-item HotpotQA routing set differs from the 320-item shortlist set |

Each of the 66 comparative entries describes a family or a diagnostic. An entry may draw on multiple experimental cells. A family can recur across rows when the scientific question changes. For example S02 measures error under the specified noise law, S04 introduces wrong-channel transmission and S05 measures the running time of the implementation. The same mechanism is involved in all three. The richer underlying comparison tables include additional methods, calibration choices and negative results. NR means that the comparison did not provide the corresponding quantity here. A blank numeric field marks unavailable or inapplicable data. Neither convention imputes zero. Estimates in families.csv are deliberately rounded where the source was rounded.

## Files

All machine-readable outputs live under [data](data). They use UTF-8 with a CSV header. Read CSVs with a parser that supports quoted fields and embedded line breaks.

| File | How to use it |
|---|---|
| [families.csv](data/families.csv) | Quality, computational efficiency and cost by comparison. The intervention precedes the named controls. The evidence field points to the earlier package and the anchor is a verbatim lookup string in that source. [families.psv](families.psv) is the curated source. |
| [ledger.csv](data/ledger.csv) | Every H identifier has a family, original reading, outcome, limitation, source spans, evidence status and optional JSON key. Include deferred and invalid entries in coverage audits only. |
| [sources.csv](data/sources.csv) | Source code, project, immutable Git revision, relative path and file SHA-256. For example S178-200 denotes source S, lines 178 through 200. The unprefixed integers following a source letter identify line ranges. |
| [sections.csv](data/sections.csv) | 478 headings with contextual families and overlapping evidence IDs. Context alone does not establish a measured result. |
| [json_index.csv](data/json_index.csv) | All 1,398 indexed JSON object references, including 17 with role summary. Repeated blob IDs can denote identical contents. |
| [reuse.csv](data/reuse.csv) | Maps H entries from the study and general packages to the atlas copy by ID and domain. A blank changed-fields field means all non-link fields agree. |
| [p5.csv](data/p5.csv) | The 26 glyph rows of H005, including 17 failed episodes. Repeated contact events are counted within trajectories. |
| [e7_houses.csv](data/e7_houses.csv), [e7_paired.csv](data/e7_paired.csv), [e7.csv](data/e7.csv), [e7_rounding.csv](data/e7_rounding.csv) | Repeated house-level measurements, paired summaries, byte-accounting alternatives and rounded cavity checks. Lower numerical message fidelity can coexist with lower estimated traffic. |
| [tables.csv](data/tables.csv) | Source file, location and literal LaTeX table blocks for the listed earlier reports. Read as text. The header and multi-column rows preserve information that would be lost by splitting on ampersands. Captions and narrative results remain in their respective reports. An illustrative image grid is excluded. |
| [science.csv](data/science.csv) | All named main and secondary science QA policies available in the listed evaluation and development summaries. Accuracy is a fraction. Calls, tokens, waves and score bits are per question. The n field records subset size, which can differ from panel rows. Larger-role token counts use the frozen role mapping. |
| [active_minus.csv](data/active_minus.csv) | Paired differences in accuracy fraction and tokens for selective coded execution minus each main reference. Changed counts refer to per-question final predictions. |
| [stress.csv](data/stress.csv) | Strong single-source (force), softened (soft), cyclic (rotate), opposite-source (two) and nominal (clean) outcomes. Accuracy changes subtract ordinary coded fusion within the same world. Every question averages the four source positions before averaging across questions. Clean is reused. |
| [frontier.csv](data/frontier.csv) | Descriptive dominance by dataset and model panel, including every listed full-sample main and extension arm. A dominator has at least as many hits, no more tokens, calls or sequential waves and a strict improvement on at least one of these four coordinates. |
| [inputs.csv](data/inputs.csv) | Byte length and SHA-256 of the exact text inputs. No personal paths, model weights, prompts or credentials are required. |

## How to interpret the comparisons

**Repository audit.** The public control revision is 4a45c66f271cd759d0b825aeacc019c96ee1c520 and the research revision is e10baec6e5327a803651a3ade089793dd6f2c1a8. With the corresponding project available locally, inspect a pinned file or JSON object using the values from the two indices.

    git -C PROJECT show REVISION:RELATIVE_PATH
    git -C PROJECT cat-file blob GIT_BLOB_ID

The historical archive lacks some training runs, configurations, raw scores and checkpoints. Narrative results are preserved as reported. No fresh training was used in this retrospective. The E7 reanalysis covers 24 validation and 24 additional houses. Each house contributes four equally weighted training-seed and noise-draw combinations per sensing condition. Prior intervals resampled houses within three room strata, 20,000 draws. We check the paired means directly. The rounding audit uses all 64 possible integer cavity states at three couplings. Estimated entropy-based lengths in E7, dynamic packed bytes plus separately charged setup in S13, actual compressed message lengths in G06 and token counts in F02 have different units.

**Science QA.** Panel S uses Qwen2.5-Instruct 0.5B and 1.5B. L uses 1.5B and 7B. The main active policy is selective four-bit coded fusion and gbp is its eight-call reference. The order controls change ranking of requests or the bound. The policy named fixed changes retrieval focus. Q05 and Q15 refer to role size and apply only to the evaluation subset with both homogeneous controls. They encode smaller and larger roles even in L. In the extension, pair is two specialists with clipped revisions and rot is selective full-list rotation by the larger model. The suffix all denotes the complete policy for that scoring target. The extension reused stored calls after looking at development outcomes. Some raw, first-round and single-model policies recur under multiple labels because they are controls for different extensions. Identical outcomes or costs never imply an additional sample. Accuracy uses 800 QASC and 500 OpenBookQA rows in each evaluation panel, grouped into 774 and 498 normalized question groups. Paired percentile intervals are pointwise, based on 5,000 group resamples. In particular, an interval spanning zero cannot certify equal performance.

**Cost and time.** Logical tokens are unpadded input and output lengths. A call is charged even if a different policy reused it. Score bits account only for the identified fields. A wave is a set of actions with the same available history. The main data count distinct waves. The extension reports scheduled depth, including prerequisites of a requested revision. The dominance table pools access rules within a panel to ask whether an unconstrained alternative can win on the four observed coordinates. It confers no guarantees for permission-limited systems, model-specific prices, interval dominance, network performance or other hardware. The separate L40S studies use the same 64 distinct QASC rows and measure warmed service, excluding startup, queueing and network transfer. Their batch numbers are completion times for eight requests.

**Strong controls.** Standard competitors in the record include ordinary Gaussian factors with all design choices matched, tuned identity GBP, full and reduced tree solvers, task-aware decoders, Markov-chain coupling, conditional KL, trimming, absolute deviations, direct reading, rotation, voting, centralized retrieval and a deterministic scheduling tool. Some have access to more information or change the task target, as indicated in the register. This historical record cannot establish a benchmark-wide lead.

## Reproduce the index

The lightweight offline verifier uses Python 3.10 or later with the standard library and assertions enabled. It reads only the packaged tables and performs internal checks, including paired E7 means, checks on the archival indices and key science comparisons. It does not execute the previous simulators or language models.

    python3 -B archive/build.py

For complete extraction, use a separate copy with the four earlier source and supplement releases staged under a common path as study, general, atlas and field. The manifest [inputs.txt](inputs.txt) lists every required path relative to that location. The operating directory may be anywhere if the script path is adjusted. The following command rewrites only the data tables under this archive directory.

    python3 -B archive/build.py --root PRIOR_RELEASES

The builder reads the 126 records from atlas, compares the two earlier ledger copies, checks source anchors against the specified files and imports numeric summaries or literal table blocks. The code validates indices, row counts and selected arithmetic. The prose comparisons are editorial and require judgment about units, comparators and overlap. A source anchor proves that a passage can be located, not that the entire interpretation follows from one string. Repeating model scoring or obtaining a new sample requires the corresponding earlier package and original data.
