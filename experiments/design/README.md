# From what to observe to what to communicate

[Main experiment guide](../MAINLINE.md) · [中文导览](../MAINLINE.zh-CN.md) · [Exact protection for two objectives](../safe_pairing/)

These 14 studies trace the engineering choices behind the main experiments. Each row names the intervention, its comparison and the first file to read. An observation can be a questionnaire answer, a model report or a sensor reading. The graph controls who can receive it. The encoder controls which parts survive. A solver can only act on the information that reaches it.

| Study and source | Controlled question | Start with |
|---|---|---|
| [Width and direction](relay/S/) | What does advance knowledge of a projection buy? Compare linear, learned, quantized and timed receivers. | [Reconstruction and timing](relay/S/REPLAY.md) |
| [Relay choice](relay/) | Does the best measurement change with the downstream budget? | [Method and output map](relay/README.md#evidence-map) |
| [One-bit feedback](feedback/) | Given the same sensing budget, does a task hint help more before sensing than after? | [Paired participant results](feedback/paired.csv) |
| [Linear trees](linear_tree/) | How much variance reduction is retained by one stream over multiple widths? | [Panel comparisons](linear_tree/summary.csv) |
| [Digital trees](digital_tree/) | Does the ordering survive quantization or a stronger learned baseline? | [Summary](digital_tree/summary.csv) |
| [Late budget](late_budget/) | How expensive is it to commit to an encoder before knowing the width? | [Summary](late_budget/summary.csv) |
| [Message coding](coding/) | Can a single design work at several widths? Test integer bounds and traffic data separately. | [Summary](coding/summary.csv) |
| [Truncation](truncation/) | Which losses remain after the receiver uses a better decoder or a recent packet? | [Summary](truncation/summary.csv) |
| [Overlapping packets](overlap/) | Is a correction identifiable? Compare block GBP with prepared direct systems. | [Summary](overlap/summary.csv) |
| [Judge panels](judges/) | Can a small sample of judges recover their panel mean? What changes for human targets? | [Summary](judges/summary.csv) |
| [Missing target](unlabelled/) | Which requests can be learned without observing the true target? | [Summary](unlabelled/summary.csv) |
| [Pair rewiring](rewiring/) | Can the policy move probability mass from a baseline toward better matches? | [Summary](rewiring/summary.csv) |
| [Incumbent protection](incumbent/) | What is lost by requiring protection relative to an incumbent? | [Summary](incumbent/summary.csv) |
| [Monotone updates](monotone/) | What happens under changing step sizes, graph supports and finite GBP iterations? | [Summary](monotone/summary.csv) and [GBP operator](monotone/shift/src/birchgbp.py) |

## Reading the evidence

* In [feedback](feedback/paired.csv), grouping by archive and computing one minus the ratio of mean early to mean late errors gives 8.96% on REALDISP and 5.77% on HuGaDB, each over nine held-out participants. The tests change when sensing the predicted body part is forbidden. The payload accounting includes a separate hint bit. Timing excludes a real wireless link.
* In [linear trees](linear_tree/summary.csv), retention is measured against a redesign for each width. A ratio near one can coexist with poor absolute accuracy. Check [digital-tree controls](digital_tree/README.md) before extrapolating to finite bits.
* In [monotone](monotone/summary.csv), filter `study=gbp` for 200 finite-iteration diagnostics. The correction includes global operations. Its operator timings do not estimate a network round trip. Pair rewiring means changing which reports are bought together. [Physical graph rewiring](../graph_rewiring/) changes which links carry messages.
* The same datasets, teachers and policies recur across studies. Rows can be tasks, directions, histories, fits, widths or shards. Compare within each protocol. Do not pool results as independent trials.

## How to replay

The linked directories contain the implementation under `shift/src/`, study notes in `shift/` and a README with prerequisites and field definitions. Use the original code prefixes to trace a worker to its output. For example `field` denotes feedback and `birch` denotes the monotone experiments. Numeric suffixes often denote workers. All training and simulations belong in separate scratch storage on a Linux compute node. The site-specific scheduler setup and private inputs are excluded.

The first eleven directories include measured tables under `results/shift/`. Some historical applications require separately acquired archives, cached predictions or fitted inputs. The last three retain summaries, input identities, protocol and replay code. Their large per-history tables are generated on demand. Keep sibling directories together for the portable runners. The aggregate scripts use assertions, so run without `-O`. Some controls follow earlier experiments on the same data. The notes record which comparisons were exploratory.

From this directory the following checks require Python 3.11+ only. The first checks archived image-study outputs. The second checks the input metadata without downloading the inputs. The third displays the pairing runner's options.

~~~sh
python3 -B relay/S/replay_vision.py --check
python3 -B relay/S/shift/loom2rebuild/rebuild.py check
python3 -B monotone/reproduce.py --help
~~~

For a complete repository file check and the other numerical checks use [the main guide](../MAINLINE.md#offline-checks).
