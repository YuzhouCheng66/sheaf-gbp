# Independent data source screen for the agent evaluation study

The chosen source is the [τ-bench text leaderboard](https://taubench.com/) and its [documented submission format](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/web/leaderboard/public/submissions/README.md). It supplies repeated **tool-use episodes with recorded rewards**, in contrast to different prompt formats for a multiple-choice exam. The [2025 paper](https://arxiv.org/abs/2506.07982) provides context for the benchmark. It is not the source of these more recent scores. Do not merge the older paper trajectories into this panel. [The authors warn about different task versions](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/results/final/README.md).

## Selection without inspecting predictions

We inspected public metadata on 2026-12-20. No project summary under output or relay/shift described a prior τ²-bench or LiveCodeBench replay when this screen began. This checks the workspace summaries only, not model pretraining or semantic overlap. The [source table](prism-tau.csv) follows manifest order. The [public manifest](https://sierra-tau-bench-public.s3.us-west-2.amazonaws.com/submissions/manifest.json) lists current text, legacy and voice submissions separately. From its text key `submissions`, use only folders containing `_sierra_` to obtain a common submitting organization. For each such folder, use the `trajectory_files` mapping in its `submission.json` under the [production storage location](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/.github/workflows/deploy-leaderboard.yml) and the relative path `trajectories/<filename>`. Metadata may expose aggregate leaderboard scores. No model was chosen according to those scores. The actual storage objects can change. Use the URLs and HTTP tags below to identify this snapshot and cryptographic hashes from the ingest job for content verification.

|Domain|Listed / HTTP available|Total available bytes|Official base train / test task counts|
|---|---:|---:|---:|
|[Airline](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains/airline/split_tasks.json)|8 / 8|175,913,922|30 / 20|
|[Retail](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains/retail/split_tasks.json)|8 / 8|324,818,480|74 / 40|
|[Telecom](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains/telecom/split_tasks.json)|8 / 8|410,241,917|74 / 40|
|[Banking knowledge](https://github.com/sierra-research/tau2-bench/tree/9daa383b5fe51615248e320759c86a9e100ba5fa/data/tau2/domains/banking_knowledge)|27 / 26|4,031,024,776|No matching split file in this revision|

For the first three domains the base train and test IDs are disjoint, and their union equals the base set. There are 278 expected base tasks. Coverage of actual trajectories and any exceptions have to be checked during ingestion. A missing S3 archive for Muse Spark was listed as available upstream but returned HTTP 404. A missing episode is not an unsuccessful episode.

## Interpretation

* The first 2,601 bytes of each accessible file identify four trials, a 200-step maximum and GPT-5.2 as the first LLM in the configuration. The [simulation schema](https://github.com/sierra-research/tau2-bench/blob/9daa383b5fe51615248e320759c86a9e100ba5fa/src/tau2/data_model/simulation.py) describes `simulations` with `task_id`, `trial`, `reward_info.reward`, `seed`, `agent_cost` and `user_cost`. Use the observed domain and verbatim task ID as the shared unit. Telecom uses long composite string IDs.
* The archived configurations include two reasoning settings of GPT-5.2 and two Gemini 3 and Claude 4.5 variants. Treat them as configurations, not independent model families. One Sonnet airline header displays a different date suffix from its retail and telecom counterparts. Git revisions vary across submissions. Some identify the revision as unknown. Configuration seeds include both 300 and 123. Trial indices alone do not establish matched random draws.
* Do not treat four trials or rotating target masks on one task as independent observations. Compare a task's losses under the same masks, accounting for repeated roles. Banking coverage can differ from other domains. Keep its estimates separate. A replay of measured rewards evaluates prediction, not improved agent behavior. Costs can be missing. Record agent and simulated-user charges separately, and measure coverage when adding them.

### HTTP object tags

The index starts at one on the first data row of the source table. Multipart ETags are opaque version checks and do not substitute for file hashes. The preflight involved HTTP HEAD and byte ranges only.

|Index|Bytes|ETag without quotes|
|---:|---:|---|
|1|19870992|490cf344a73fac09c128be1cf90ca134-3|
|2|39799893|75564924d8a968d189bca447b3d9aeb0-5|
|3|40951040|acc4f561c65d50739b4e2d2794351074-5|
|4|94536159|86b5869b238d910f5af2460896a67692-12|
|5|15733531|8496d2400dbbc4f40369cd3b0c39044a-2|
|6|34284046|3bed77c686d4e1c3109c685765ea402c-5|
|7|44482407|edbc0a11fcc4b229a36a2c461139d7b1-6|
|8|87574584|43bea269fadaac67628221e0a974ade1-11|
|9|13809245|84a7fd1e9c791821bc70894c1de924d2-2|
|10|31759718|0d2e431a3631d82e809bc1879ffbb484-4|
|11|36472404|f6315bf61e44eda45561f4c88e1f5d74-5|
|12|216304856|fbe24829827b6230d104ab6e56fc47b5-26|
|13|14016801|522518c2bf84e93992a7a4214fd20145-2|
|14|28763441|e1e319f93684f15419a3f427d2dd2cb0-4|
|15|34253938|60c9d1047aa3333128c3cc9ddd0f31db-5|
|16|41702675|fca828ce2038da185d7199d8ac88494f-5|
|17|17731279|c3a9222cee57fc2caf0270c81ce3698c-3|
|18|36448553|ad9ee26d63ffae0468791e5ff91dc9cc-5|
|19|56311944|8573c9c9799aee7bc9bc0821e7f314c2-7|
|20|31464697|95b1055fe6ef5288d2734a2bd663977e-4|
|21|30157029|55768582cf547879d8714f1437672684-4|
|22|44286566|6b3f711095ae02fefb65c0572243a839-6|
|23|71968908|992f0abd762d35f1a915aea65d979265-9|
|24|32483050|2e7a287ca74f8a7002ce5615cfcd5e0b-4|
|25|32180641|ab9891deec30e35cb736abc701db5584-4|
|26|52146190|bfa545f5852ac36bdaeabddfa3faf742-7|
|27|30811080|3c15fc568b7937bc84bc96ce24f8494d-4|
|28|87195703|3d9362e6ae27abb3e3f40ba1c084ee28-11|
|29|32414404|c5cedee9a20d84e3fa3eb923e5c2f88d-4|
|30|57330073|33fe995bff17cfe4ee1ac393b1ca299b-7|
|31|94990196|fe0fce06d084d2ee81397f0bbe710919-12|
|32|75808374|1811c0c984e9964f4d019422646abbd2-10|
|33|232042897|5ff17c044793e7472446e9bc9f1b3ffb-28|
|34|150425560|28a665b5832ce06be9bf7a54ae37a1f4-18|
|35|110444414|c25e003616280c600e18c2932cb1fc3d-14|
|36|202290255|aaf0e0f56ce58dea2874f395bb6b979a-25|
|37|144740985|c6ee18868bca3c61cb1f79b195476266-18|
|38|153867585|3555579eb1a04986ded3c0e0150c6952-19|
|39|94966662|015e8c8e3c553461858c91b3b75965fd-12|
|40|115942403|added8abb2cfa218695ede5ffb5ab3a9-14|
|41|100440038|80b05c060fb2079739bcf8d802505d0a-12|
|42|150287419|aa82aa9efa074bbc843aaa04ef697d5f-18|
|43|268570362|d17e07d32828f73c0eae030a4080f56f-33|
|44|172236267|67c853abfee9aade54b989a3fa2c3c44-21|
|45|—|HTTP 404|
|46|183430917|4ff635bb22aa14ceed5c5312abaa09f7-22|
|47|329570145|f5ef0b0aae2c2c671c1f0ef6a06e1779-40|
|48|209838313|80b4d586a2f0cd8da499a33d32a2a09e-26|
|49|255058890|480d601d489eb4504c9e11a4f7c6c4d4-31|
|50|242829847|b659e4c197e26bc71dcc6b3679f32b23-29|
|51|246971719|4c0b56a54c035c1f6080c394412bc80a-30|

## Separate fallback

[LiveCodeBench](https://arxiv.org/abs/2403.07974) offers a [commit-pinned leaderboard table](https://github.com/LiveCodeBench/LiveCodeBench.github.io/blob/f186ab5041d6b768733b8ae8145151c867942134/build/performances_generation.json) of 6,950,346 bytes. The header sample contains question_id, model, date, platform, difficulty and pass@1 in percent. A model's aggregate success rate is a fractional observation, not an archive of individual draws. This source would support a separate temporal prediction task. No full-panel coverage or performance claim is made here.
