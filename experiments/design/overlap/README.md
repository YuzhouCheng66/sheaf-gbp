# Repairing a prediction from overlapping packets

Compare affine, history-based and graph corrections at a fixed packet budget. The chain experiments compare implementations on the same prepared equations.

[Study index](../README.md) · [Source](shift/src/) · [Protocols](shift/) · [Summary](summary.csv) · [Recorded tables](results/shift/)

[Stage commands](STAGES.md) list the original compiler flags and worker calls. Use separate scratch directories. Some tasks require upstream archives or earlier fitted arrays. No raw inputs or scheduler metadata are distributed.

The first natural-response script had a transposed draw array. Use jadenative.py for the corrected run. Its results are in native shards.

## Evidence map

All current result names below have prefix results/shift/jade-. A trailing digit on a CSV denotes an execution shard. Source is in shift/src. Internal analysis choices are recorded in shift/JADE*.md. The calendar plan listed the original panel last when describing countries. In the seed schedule it is panel zero.

| Output | Use |
|---|---|
| fetch | OPSD public release path, bytes and SHA-256 |
| trial, prior | Streaming controls using a one-packet supervised starting point |
| dual, teacher | Same correction on two-packet, affine, shrunk and adaptive starting rules |
| order | Randomized transition control, timing and learner bytes |
| mask, score | In-sample diagnostic, later-half application, variance-reduced estimates and controls |
| gram, analytic, witness, cycle | Three-overlap formulas, degenerate cases and sharp examples |
| path, micro | Prepared chain solves and small dense systems |
| elig, calendar, monthly | 44 eligible panel-months, first-half fitting and separate prefix scores |
| recheck, twocal, stress | 52 cases with matched alternatives, response perturbations and outlier diagnostics |
| native | EM, chosen tree, conditional transfer, soft penalties and prior counts across 988 archived fits |
| bp | Recorded-data block elimination, matched compiled Cholesky, batched nullspace reference |


### Definitions

A positive saving is a baseline loss minus a corrected loss. The fixed column in mask is the full-period loss. The fixed columns in native, recheck and stress are second-half losses. The three quantities are not interchangeable. The columns all and omit in mask are unpenalized retrospective gains. Columns complete and tree in that table are gains from first-half estimates. Conditional losses integrate over possible current widths. Realized losses instead score the sampled current width. The per-depth losses d1 to d3 are separate losses. The energy discrepancy field applies to preserving C++ methods. A placeholder zero on fixed controls is not an additional test. The primary driver jadebase.assess is only used with anchor equal to base. For other starting points use jadedual.py or jadeteacher.py. In teacher the method named base is the imitation baseline, and supervised denotes its static precursor.

Unit, domain and seed identify fits except primary rows without a seed column. The primary join uses domain and unit, which are unique in their subset. Each judge task averages twenty splits. The 44 calendar and eight extra comparisons share countries, temporal structure and calibration models. Do not interpret counts as independent Bernoulli trials. In summary.csv units describes the aggregation level for the indicated statistic. For timers the values are microseconds unless the column names specify otherwise.

### Rerun boundaries

For a fresh cluster rerun, use a clean working directory with the same source, prerequisite data paths and modules as in the corresponding PBS script. Outputs are created exclusively. The scripts assume the local layout of the original private project. Run the fetch step before the electricity steps. The source checks the [OPSD file](https://data.open-power-system-data.org/time_series/2020-10-06) against the saved SHA-256. Access to the original HARTH and HAR70+ archives, previous sensor caches, ETTh, robot and judgment files is necessary to recompute all raw-data runs. See the [truncation study](../truncation/) for input dependencies. No private raw records, local secrets or model conversations are included.

For the recorded-data solver, rows in bp are timed calls with identical prepared EM counts. The longer synthetic chain uses a unit prior on edge variables. The recorded comparison instead penalizes the induced correction. Mixing these objectives would invalidate a claim of numerical equivalence. The results are not a speed comparison against full neural training.
