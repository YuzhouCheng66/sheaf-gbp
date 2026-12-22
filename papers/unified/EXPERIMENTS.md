# Experimental record · Evidence and failure modes

[Paper](MANUSCRIPT.md) · [Proofs](SUPPLEMENT.md) · [Reproduction](../../experiments/gaussian_routes/README.md)

These study numbers are retained for comparison with the design documents. The main text reports the subset testing the five main theorems and the decision corollary.

Sections 5.8 and 5.10 test Corollary B2 and Theorem C, respectively. Section 5.9 estimates conditional frequencies on simulated geometric layouts. Sections 5.1 and 5.5 distinguish the effects of routing and coding on the same physical graphs. Sections 5.2–5.4, 5.6 and 5.7 ask which gains persist after accounting for precision, sampling, time and packet formats. Each follow-up specifies its own comparison. The studies share graphs and data.

### 5.1 Does a physical graph actually leave room for improvement?

The [physical-graph protocol](../../experiments/gaussian_routes/CYCLES.md) uses small instances where both optima can be independently certified. To compute $s(G,S)$, enumerate sets of extra vertices until the induced graph is connected. To compute $\beta$, enumerate every required directed cut, solve the relaxation, reconstruct rational primal and dual certificates and check feasibility and equality of their objectives with exact fraction arithmetic. The [certificates](../../experiments/gaussian_routes/cuts/cuts.json) cover 117 instances.

| Instance class | Count | Strict fractional gain | Tree and fractional reduction costs |
|---|---:|---:|---|
| One missing neighbor per leaf | 3 | 3 | $5$ vs $9/2$, $6$ vs $16/3$, $7$ vs $25/4$ |
| Same network with every site active | 3 | 0 | equal |
| One relay made universal | 3 | 0 | equal |
| Random connected graphs, 7–11 sites | 72 | 0 | equal |
| Rectangular grids, four active sites | 36 | 0 | equal |

The random generator grows a tree in random order and adds each missing link independently with probability .25. The grid study samples twelve four-site sets per shape. These finite cases give no population prevalence estimate. The relaxation certifies *absence* of a communication improvement in the 114 ties, including by mixing likelihood terms across frames. A strict gap concerns the extra cost of collecting precision. It is diluted by the vector traffic and by disseminating the solution.

### 5.2 Do fewer dimensions mean fewer bytes?

In the [Gaussian packet replay](../../experiments/gaussian_routes/moments/moments.json) all sites must recover latent moments. We generate independent standard normal information vectors, a unit prior and private precision increments $.25I+LL^\top/r$ with independent standard normal entries of $L$. We use 64 measured frames per setting and compare the optimal tree, the coded protocol of Corollary A3 and dense transmission on the same tree. We execute actual serialization and decode every message in a single process. The coded and tree protocols use the same tree for information vectors and broadcast. A packet combines both fields on a directed edge within a phase. We charge a 16-byte header including field lengths and scales.

| Relays $m$ | Latent $r$ | Scalars, tree / coded | Total bits, tree / coded | Busiest link in bits, tree / coded |
|---:|---:|---:|---:|---:|
| 3 | 2 | 57 / 56 | 5,184 / 5,504 | 896 / 832 |
| 3 | 3 | 102 / 99 | 8,064 / 8,256 | 1,408 / 1,216 |
| 3 | 6 | 303 / 293 | 20,928 / 20,672 | 3,712 / 3,072 |
| 4 | 2 | 74 / 72 | 6,784 / 7,680 | 896 / 768 |
| 4 | 3 | 132 / 128 | 10,496 / 11,264 | 1,408 / 1,152 |
| 4 | 6 | 390 / 376 | 27,008 / 27,136 | 3,712 / 2,816 |
| 7 | 2 | 125 / 123 | 11,584 / 13,248 | 896 / 768 |
| 7 | 3 | 222 / 217 | 17,792 / 21,952 | 1,408 / 1,088 |
| 7 | 6 | 651 / 634 | 45,248 / 48,640 | 3,712 / 2,624 |

All binary64 runs match direct inference within $7\times10^{-16}$ in maximum absolute error. The code lowers the scalar total in every row but the serialized bit total in just one. Peak link use, summing both directions, falls in every row. In fact every tree has at least one edge splitting the active sites, forcing $2(r+t)$ coordinates there by Section 3. This proves a peak-load separation under the same per-direction fixed header and scalar format. These particular implementations need not minimize peak load over long batches. The median of per-configuration serial CPU medians is 399 µs for tree and 533 µs for coded inference, including packet processing and all local solves. This is a computational cost, not measured network latency.

At 8, 12 and 16 bits, symmetric quantization with a transmitted scale for each field and nearest-even rounding gives no total byte wins for the coded implementation. Across these nine instances the medians of per-setting posterior mean RMSEs are .00379, .000264 and .0000149 for the tree and .00361, .000209 and .0000134 for coding. We report errors and costs jointly. Exact rank guarantees no dominance at a specific word length.

**An explicit batching threshold.** For the seven-site case at $r=3$, jointly packing $B$ frames in each binary64 message gives $816B+192$ bytes on the best tree and $792B+240$ for the code. The best tree uses all twelve directions once. The code uses fifteen directions. They tie at two frames, and coding saves bytes for $B>2$. This calculation assumes no additional fragmentation and a public schedule. It motivates the following test at a fixed byte limit.

### 5.3 Does the crossover affect predictions?

We fixed a [budget protocol](../../experiments/gaussian_routes/BATCH.md) before rerunning [SARCOS](https://gaussianprocess.org/gpml/data/). We remove 4,449 training inputs matching the official test set, reserve validation rows, standardize on the remaining training rows, and group each joint's position, velocity, acceleration and torque together. The task is reconstruction of these 28 coordinates under simulated observation noise. We assign physical links to the data. The dataset does not record a communication network.

We fit $U$ using the top three eigenvectors of the empirical covariance scaled by the square roots of .9 times their eigenvalues, with a diagonal residual chosen to give unit variance. Every station observes a unit-precision baseline report. A purchased observation adds precision $.25I+LL^\top/4$, using fresh independent Gaussian entries of $L$. Conditional on signal $x_i$ this adds an information vector of mean $\Delta_i x_i$ and covariance $\Delta_i$. The 35 choices of four eligible joints use the same underlying signals and potential observations. We assign the lowest-index eligible joint to the root and the other three to the leaves in index order. Remaining joints act as relays. The likelihood model and the protocol are public. The realized information and update matrices are private.

Set the block budget to the exact binary64 cost of activating all four eligible sites under the code. The tree may choose different subsets on different frames before observing their data. For each of the 16 subsets we compute the best tree price, giving the tree an optimistic twelve headers per block even if it switches topology. Dynamic programming over frame count and integer payload minimizes mean validation loss. On the test rows we evaluate expected error under a uniformly permuted schedule with these counts. A second, optimistic comparator fits the counts directly to test-average losses. It cannot select based on individual test items. This is a time-sharing test of the specified whole-site Gaussian policy class.

| Frames | Budget, bytes | Coded MSE | Validation-selected tree | Tree retuned on test averages | Mean purchases, tree |
|---:|---:|---:|---:|---:|---:|
| 1 | 1,032 | .318405 | .318405 | .318405 | 4.000 |
| 2 | 1,824 | .318405 | .318405 | .318405 | 4.000 |
| 4 | 3,408 | .318405 | .322268 | .322195 | 3.750 |
| 8 | 6,576 | .318405 | .322266 | .322200 | 3.750 |
| 32 | 25,584 | .318405 | .321917 | .321583 | 3.780 |
| 128 | 101,616 | .318405 | .322078 | .321665 | 3.768 |

At the primary block size of 32, the code improves reconstruction MSE by 1.09% relative to the validation-selected tree averaged across layouts on the [4,449 official test rows](../../experiments/gaussian_routes/batch/batch0.json). The direction holds in each of the 35 overlapping assignments. The [8,897-row file-order check](../../experiments/gaussian_routes/batch/batch1.json) gives .260597 vs .263307. The layouts reuse test rows and are not independent replicates. The cost threshold was chosen to probe the theorem. This experiment does not estimate the typical gain over real radio budgets.

We also [checked the first 32 test items independently](../../experiments/gaussian_routes/independent/independent.json) for all assignments and both splits. This second implementation conditions the joint 28-dimensional state directly, comparing the local mean and full covariance blocks with all-observation distributed inference. Maximum absolute discrepancy is below $2.3\times10^{-15}$ for binary64 and $1.1\times10^{-7}$ for the binary32 tree. The smallest local loading singular value exceeds .037 on each split.

The uncapped binary64 tree using all four readings has identical risk to numerical accuracy. More decisively, a binary32 tree can send all four readings for **13,248 bytes** per 32 frames. Across both splits its per-layout MSE differs from the fully informed binary64 value by less than $1.4\times10^{-10}$. The extra information is valuable only if the format or a posterior accuracy requirement actually makes the cheaper alternative infeasible. This result precludes an unconditional advantage at equal byte budgets when precision can be freely relaxed.

### 5.4 Computation and deployment

An earlier [eight-worker MPI study](EXTENSIONS.md#710-do-smaller-messages-finish-sooner-on-two-physical-hosts) measured two compute hosts and a different, unconstrained topology. Native Allreduce had the fastest communication in all 18 starting configurations. Sharing posterior inversion among workers produced most of the observed end-to-end acceleration. At $r=16$ and 512 frames, routing only active precision contributions reduced the median from 2,020 to 1,882 µs versus a separate dense reduction with the same balanced solves. At $r=4$ and 32 frames it increased the median from 63.7 to 82.6 µs. These figures are for active ranks 3 and 7. This control motivates distinguishing payload from latency. It does not measure a deployed cyclic code.

### 5.5 Which part of peak-load reduction requires coding?

The [peak experiment](../../experiments/gaussian_routes/PEAK.md) reuses the same graphs **after** seeing the fixed-tree results. We set $r=3,t=6$ and unit link capacities. For each graph we solve three minimax programs. Dense tree sharing spreads 18 units of spanning trees. Sparse tree sharing spreads 12 units of spanning trees and six units of Steiner trees independently. Coding uses Theorem A. The [351 certificates](../../experiments/gaussian_routes/peak/peak.json) include rational primal loads and dual prices. An [offline check](../../experiments/gaussian_routes/check_peak.py) prices all trees by enumerating relay subsets and computing minimum spanning trees at the proposed prices. For coding it also checks all cut constraints and the dual arc inequalities. It verifies exact equality of the primal peak and the dual value. Directly rounding numerical solutions to fractions failed on the first run. We solved the active systems over the rationals and checked every instance again.

| Reference | Coded peak strictly smaller | Median saving over all 117 | Largest |
|---|---:|---:|---:|
| Best single tree | 90 | 41.67% | 66.53% |
| Dense tree sharing | 75 | 10.49% | 33.33% |
| Sparse tree sharing | 6 | 0 | 3.03% |

A single tree has peak 18. For the seven-site example, successive peaks are $18,12,34/3,11$ including coding. The six strict gains over sparse sharing occur on the three missing-neighbor and three universal-relay graphs. Making one relay universal eliminates the *total* gap while a small *peak* gap survives. On the 36 grids, coding improves over dense sharing in all cases with median saving 14.22%, and ties sparse sharing in every case. Most peak improvement comes from spreading the work and omitting known information. The extra effect of coding is small on this set.

### 5.6 A cyclic posterior computation on two hosts

We [ran the seven-site construction](../../experiments/gaussian_routes/relay_mpi.py) with one MPI rank per site in [three](../../experiments/gaussian_routes/rc1/relay_mpi.json) [separate](../../experiments/gaussian_routes/rc2/relay_mpi.json) [allocations](../../experiments/gaussian_routes/rc3/relay_mpi.json). The root shares a host with either the leaves or the relays. We use $r\in\{3,6,16\}$ and $B\in\{1,64,512,2048\}$, three warm-ups and 25 paired repetitions per setting and allocation in randomized order. The synthetic batch is fixed within a setting. We time the slowest rank after a barrier, reporting the median across allocations of each within-allocation quantile. The restricted methods are a compressed tree, rotation among six trees, within-frame coding, and also across-frame coding when $t$ is odd and $B>1$. Rotation is one feasible schedule. It need not be the minimax tree mixture of Section 5.5.

A coded implementation has the smallest peak application bytes in all 24 configurations, the smallest total bytes in 22 and the smallest cross-host bytes in 11. With posterior solves included, a coded method has the fastest restricted median in five settings and the lowest restricted 95th percentile in six. Counting the within-frame variant alone, it beats the fixed tree on the posterior median in all three allocations in just three configurations. The unconstrained native MPI Allreduce wins **all 24** median and tail comparisons, both with and without the solves. The maximum observed errors relative to direct inference are below $1.6\times10^{-15}$ for means and $2.3\times10^{-16}$ for covariances.

| $r=16$, $B=2048$, root with leaves | Total bytes | Peak logical link bytes | Median including solve, ms |
|---|---:|---:|---:|
| Compressed tree | 27,656,384 | 4,980,768 | 23.77 |
| Rotating trees | 27,656,480 | 4,238,752 | 26.11 |
| Coded | 26,542,320 | 3,866,656 | 23.56 |
| Native collective | unobserved | unobserved | 19.91 |

Timing includes packing and reassembly with precompiled plans and ready local parameters. Logical links are enforced in application code. Physical switch traffic and transport headers are unobserved. Repetitions measure timing variability for a fixed batch. They do not support a general speedup claim.

### 5.7 Matching a fixed-point posterior exactly

A lower bit depth was decisive in study 5.3. Can coding save bytes **after** quantizing the inputs? In a [separate protocol](../../experiments/gaussian_routes/DIGITAL.md) each site quantizes once. Its vector and active precision coordinates are unsigned $b$-bit indices with known scales and offsets. Require the exact two sums on the full product alphabet. This makes the decoded posteriors identical across methods. It is stronger than a test-distribution accuracy requirement.

Let $q=2^b-1$. A tree cut with $k$ sites and $j$ active sites on the sending side has $(1+kq)^3(1+jq)^6$ possible partial sums. For $B$ frames, raise this to power $B$ and round its base-two logarithm up. This is both a lower bound on that directed transcript by simulation and an attainable fixed length by mixed-radix packing. Enumerating all 50 spanning trees gives an exact optimum with byte rounding and one 16-byte application header per used direction. The code uses the three two-coordinate combinations of Section 1 and packs the actual integer intervals including signed coefficients. It returns a full precision sum to a relay. A leaf can subtract its private index from the returned sum modulo $3q+1$ and recover the complementary sum without ambiguity.

| Source bits | Frames | Minimum tree bytes | Coded bytes |
|---:|---:|---:|---:|
| 8 | 32 | 3,911 | 3,947 |
| 12 | 32 | 5,548 | 5,537 |
| 16 | 1 | 416 | 462 |
| 16 | 8 | 1,941 | 1,962 |
| 16 | 32 | 7,180 | 7,121 |
| 16 | 128 | 28,129 | 27,746 |
| 24 | 32 | 10,444 | 10,289 |

[All 20 configurations](../../experiments/gaussian_routes/digital/digital.json) save payload bits. Ten save bytes with headers. All five single-frame cases lose on bytes. At the prespecified 16-bit, 32-frame point the saving is **59 bytes (0.82%)**. The reference CPU medians for nine serialization, routing, decoding and verification trials are 5.25 ms on the best tree and 4.90 ms for the code. These include Python big-integer arithmetic. The encoder checks extremal and random inputs and all endpoints. It need not minimize the additive constants in Lemma B1.

For SARCOS the ranges come from validation maxima. Both implementations serialize the first 32 items per layout and width and check every receiver. We evaluate the full test set using the identical integer sums directly. The 16-bit reconstruction MSE is .318408 versus .318405 before quantization. No posterior precision is invalid. The mean latent KL is .000734 at eight bits, .000248 at 16 and still .000248 at 24. Across the 35 layouts 540 vector entries and 160 incremental precision entries clip at the validation bounds. The worst 16-bit example has KL .477. Extra bits cannot recover an out-of-range source value. This fixed-range experiment is outside the no-clipping high-accuracy prediction of Corollary B2.

### 5.8 Does the error exponent predict a finite-budget crossover?

Our [score experiment](../../experiments/gaussian_routes/SCORE.md) uses the 15-site graph of Appendix A.5 with a bounded continuous signal law. It tests fidelity to a known posterior. At $r=7,t=28$, the predicted coefficients are $K=833$ for coding and $868$ for a single tree. The implied increases in $-\log_2 D$ per additional kilobit are $2.401$ and $2.304$ respectively. On a control graph connecting each leaf directly to the root, the active sites are connected. Both coefficients become 784. No extra gain over an optimal star is predicted there.

Quantize the independent vector and precision fields by uniform midpoints using a separate width for each field. Compare all $31^2$ choices of zero through 30 bits. The code uses a small integer basis on each four-coordinate group. It pays byte rounding and 16 bytes per used packet over 128 frames. An implementable tree sends complementary sums on the tree built from three covering relays. A second, optimistic reference gives the tree **free headers, fractional lengths, test-average tuning and the best possible cut bound** for each width pair. Both sides can time share across blocks. Designs and validation choices are fixed before test scoring. [Appendix C](SUPPLEMENT.md#c-posterior-risk-at-fixed-communication) derives the reference and the conditional expectation used for integration.

| Bits per frame | Code | Implementable tree | Optimistic tree | Star on control graph |
|---:|---:|---:|---:|---:|
| 10,000 | 1.801e−7 | 1.859e−7 | 1.563e−7 | 4.730e−8 |
| 12,000 | 5.453e−9 | 7.273e−9 | 5.421e−9 | 1.166e−9 |
| 14,000 | 2.211e−10 | 2.741e−10 | 2.405e−10 | 4.031e−11 |
| 16,000 | 8.171e−12 | 1.264e−11 | 1.082e−11 | 1.042e−12 |
| 18,000 | 2.630e−13 | 5.223e−13 | 4.089e−13 | 3.366e−14 |
| 20,000 | 1.069e−14 | 1.824e−14 | 1.600e−14 | 9.229e−16 |

Entries are [held-out expected latent KL in nats](../../experiments/gaussian_routes/score/score.json). At the prespecified 16,000 bits the code uses 21-bit vectors and can send 16-bit instead of 15-bit precision entries on 70.29% of blocks. The optimistic tree can do so on 45.96%. The code improves over that reference by 24.45% with blockwise reductions of 24.30–24.63% across ten independent test groups. Its absolute reduction is only about $2.64\times10^{-12}$ nats. At 10,000 and 12,000 bits it fails to beat this favorable bound. The endpoint slopes over the displayed range are 2.401 for coding, 2.328 for the implementable tree, 2.322 for the optimistic reference and 2.561 for the star. The star prediction is 2.551. Finite-grid steps need not give monotone relative improvements.

These comparisons isolate a mechanism. A small reduction in required communication can change the exponent of posterior error. The finite comparison concerns exact sums of the specified quantized sources. A tree allowed arbitrary lossy compression is subject to the asymptotic converse of Corollary B2, and need not satisfy this particular finite grid bound. The control changes the physical graph. Where such links are inexpensive, adding them and using a star is preferable in this experiment.

### 5.9 Random geometric layouts

We [specified a geometric follow-up](../../experiments/gaussian_routes/GEOMETRY.md) after the 117 examples and the 15-site mechanism test. We sample independent locations on a fine square grid. In the gateway family, ten relays connect to a wired gateway. A leaf can reach all relays inside the radius. Reject layouts only if a leaf is uncovered. In a second family all node pairs within the radius are linked, with ten nodes and five active sites. Reject disconnected layouts. The [archive](../../experiments/gaussian_routes/geom/geometry.json) contains the draw sequence identifiers, exact tree costs and primal and dual solutions. The [checker](../../experiments/gaussian_routes/check_geometry.py) regenerates every geometry from the seed, including rejected draws. Counts below refer to strict reductions of total leading cost relative to the optimal single tree. The first three rows use 300 accepted layouts per cell, the last uses 100.

| Active leaves | Lower radius | Middle radius | Higher radius | Accepted / drawn |
|---|---:|---:|---:|---:|
| 6 | 5 | 9 | 25 | 900 / 1,232 |
| 10 | 4 | 6 | 29 | 900 / 1,482 |
| 14 | 3 | 3 | 14 | 900 / 1,711 |
| Ordinary geometric graph | 0 | 0 | 0 | 300 / 859 |

Gateway radii are .30, .45 and .60. Ordinary radii are .35, .50 and .65. The highest conditional rate is $29/300$ at ten leaves and radius .60, with a 95% Wilson interval of 6.82–13.54%. For each $0/100$ cell the corresponding interval is 0–3.70%. These are descriptive per-cell intervals without correction for selecting the largest value. The $98/2700$ gateway tally weights the nine cells equally. It is not a prevalence estimate for field networks.

At $r=7$, compute the percentage reduction on each layout before averaging. On the gateway family, the optimum saves 15.25% over dense Gaussian aggregation, 7.04% over a tree sending the required fields by nearest relay, 0.218% over a greedy cover and 0.0468% over an optimal tree. The largest incremental saving over an optimal tree is 1.56%. The nearest-to-optimal-tree change alone saves 6.99%. The greedy rule selects the relay covering the most uncovered leaves, breaking ties by index. For the ordinary geometric graphs the corresponding mean reductions are 18.99% over dense and 0.567% over a breadth-first tree. All 300 tie the optimal tree. The ordinary-graph numbers refer to real-coordinate amortization. In these unit-cost examples an inexpensive route frequently accounts for almost the entire improvement.

### 5.10 Does the choice of budget change the preferred route?

In the [all-active replay](../../experiments/gaussian_routes/BANDWIDTH.md), every site contributes a new precision and a vector. Any fixed tree minimizes total real coordinates. Theorem C predicts an advantage from multiple routes at fixed per-link bandwidth. Use the same available graph for the first four methods, an $n$-cycle with next-nearest links. The single-tree method uses only a path, rotation uses the ring subgraph, and packed trees use all links. Each method can plan public mixtures of field widths under a long-run cap of 48 bits per directed link per frame. The packed equal-width control forces the two fields to use the same precision. All methods use the same source alphabets and complementary-sum arithmetic.

| SARCOS official test, 7 sites | Latent KL, nats | Reconstruction MSE | Total bytes / frame |
|---|---:|---:|---:|
| One fixed tree | .151706 | .272111 | 72 |
| Rotating ring paths | .051632 | .270741 | 84 |
| Packed, equal field widths | .000381 | .270059 | 168 |
| Packed, separate widths | .000334 | .270062 | 168 |
| Complete graph, rotating stars | .000320 | .270063 | 252 |
| Unquantized target | 0 | .270057 | — |

On this split the test-tuned single-tree reference agrees with the validation-selected one. The packed design uses 11 bits per information coordinate and eight or nine per precision coordinate. The fixed tree uses four or five and two, respectively. The mean squared deviation of local predictions from the unquantized means falls from .002033 to .00000489. The 99.78% drop in latent KL corresponds to a much smaller 0.75% reduction in reconstruction MSE. At the same bandwidth on six-view Multiple Features the two KL values are .201836 and .000115. On both datasets and two splits, packing gives lower KL than the test-tuned single-tree grid at all eight budgets from 24 through 96. The [saved grids](../../experiments/gaussian_routes/bw/bandwidth.json) share data and are not independent trials. Local reconstruction against observations need not improve monotonically with posterior fidelity.

**Equal-total control.** After seeing the per-link result we reran allocation on the saved grids with aggregate traffic as the only constraint. At 72 total bytes per frame, SARCOS KL is .151706 on the single tree and .190971 with packing. At 168 bytes it is .000331 and .000334. The direction also favors the single tree on the three other splits at both matched totals. The packetized packing can spend more on headers. Its advantage comes from using otherwise idle capacity on parallel links, with no claim of lower energy or faster physical networking. Ordinary vector GBP with the same schedule achieves exactly the same result. Details appear in [Appendix F](SUPPLEMENT.md#f-measured-signal-bandwidth-experiment).

### 5.11 Can a better tree or a shorter representation remove the reversal?

We [repriced the same grids](../../experiments/gaussian_routes/check_compact.py) after the study, encoding a partial sum for the actual number of terms on its side of the cut. We enumerated every available spanning tree, 1,183 at seven sites and 384 at six. Each tree has a leaf whose incoming sum has $n-1$ terms, so better tree selection can reduce total bytes without improving its peak. The best splits of smaller-side sizes are $(1,1,1,1,1,3)$ and $(1,1,1,1,2)$ respectively.

At 48 bits per direction on SARCOS, KL and bytes are .151706 and 57.10 for an optimal fixed tree, .014735 and 84.00 for rotating ring paths, .000344 and 162.11 for equal-width packing and .000327 and 162.11 for separate widths. Packing beats a test-tuned single-tree KL reference in all 32 peak comparisons both with and without time sharing of field widths. With time sharing, reconstruction MSE improves in 24 of 32. Matching total bytes favors a single tree in all eight KL comparisons. At 72 bytes the tree and packed scores are .030279 and .046921. These are sensitivity checks on the existing observations.

### 5.12 A marginal that differs across a bridge

[Before running the experiment](../../experiments/gaussian_routes/BRIDGE.md) we predicted when the two interventions of Theorem D would need each other. Use two latent states of dimension three, in regions of seven and six sites with nearest and next-nearest links on each ring. A single bridge connects the gateways. The prior diagonal blocks are $1.4I$ and the cross block has $s$ singular values of .8 in fixed random orthonormal bases. Each site independently draws a uniform information vector in $[-.25,.25]^3$ and a precision $.25I$ plus symmetric noise with independent upper entries uniform on $[-1/32,1/32]$. The target is each site's own regional posterior. On 5,376 synthetic frames the unquantized Schur computation agrees with direct joint inversion to $2.8\cdot10^{-16}$ in maximum absolute moment error.

At peak directed budget $F=54,63,\ldots,126$, fit the slope of $-\log_2$ site-averaged posterior KL against $F$. Compare a fixed path and packed regional trees, each with full or restricted cavity messages. Upward sums reserve three guard bits. Downward broadcasts carry the regional posterior parameters. Each regional coordinate uses the largest integral width allowed by its schedule. Each bridge coordinate uses $\min(42,\lfloor F/d\rfloor)$ bits for payload dimension $d$. We charge payload and omit headers.

| Rank | Path full | Path restricted | Packed full | Packed restricted | Predicted joint slope | Last five, joint |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | .2228 | .2228 | .2223 | .5181 | .5185 | .5118 |
| 2 | .2224 | .2224 | .2223 | .4095 | .4000 | .4009 |
| 3 | .2224 | .2224 | .2222 | .2222 | .2222 | .2219 |

Only the combined change improves the fitted exponent at ranks one and two. With packing the regional cost drops from 9 to $\max(27/7,15/4)$, while the bridge costs 2, 5 or 9. At rank three the two bridge implementations coincide. Equal exponents still allow different constants. At $F=90$ the full-rank path and packed KL are $7.98\cdot10^{-6}$ and $4.40\cdot10^{-7}$ using 2,160 and 4,824 total bits. These are [controlled slopes](../../experiments/gaussian_routes/check_bridge.py) for fixed quantizers. They do not compare against every possible source code at finite precision.

### 5.13 A measured prediction task with charged masks

The [design](../../experiments/gaussian_routes/FIELD_BRIDGE.md) fixes the official SARCOS test with duplicate kinematics excluded from training, 24 bits per directed link per frame, and standardized mean squared error across seven observed joint torques. No torque enters inference. At each joint we randomly omit one kinematic channel or none, uniformly over four modes. The first three and last four joints form complete groups with one gateway bridge. This is an assigned network and missingness pattern. Only the underlying observations and responses are measured.

Use regional probabilistic PCA of dimension three on training data, rotate by canonical correlation of the whitened scores, and retain the leading correlations capped at .95. Uncompressed validation MSE selects the bridge rank. Masks sent at two bits per site specify all covariance updates, so only the cavity mean needs quantization across the bridge. This discrete precision law violates the open-box assumption in Theorem D. It tests the routing and projection mechanism at finite rates. It cannot validate the continuous exponent.

The calibration ranges and each of three widths from zero to 16 were selected on validation data. We search all 4,913 width triples separately per routing rule, projection, objective and cap. Count byte rounding and a 16-byte header on every used packet over blocks of 120 frames. Fixed stars and rotating stars both collect at the same gateways. Rotation splits blocks among tree centers. Check all regional moments against joint inversion before quantization. The [auditor](../../experiments/gaussian_routes/check_field_bridge.py) independently reconstructs packet prices and validation selections from the [saved grids](../../experiments/gaussian_routes/field/field_bridge.json).

Official validation selects rank two, with training correlations .8260, .6547 and .0287. Exact test MSE for ranks zero, one, two and three is .50728, .45713, .45461 and .45554 respectively. With validation MSE selecting widths, the primary comparison is

| Regional routes | Bridge | Source, bridge, return bits | Directed peak | Aggregate bits | KL to own target | Torque MSE |
|---|---|---|---:|---:|---:|---:|
| Fixed | Full | 6, 4, 3 | 22.07 | 255.80 | .186499 | .477711 |
| Fixed | Projected | 6, 6, 3 | 22.07 | 255.80 | .182040 | .476825 |
| Rotation | Full | 9, 4, 7 | 23.47 | 394.53 | .013723 | .458016 |
| Rotation | Projected | 8, 6, 7 | 23.47 | 379.73 | .009649 | .456837 |

This last improvement over unprojected rotation is small. The bit cap and width search were matched, actual bits were not equalized. With KL-selected widths the last row instead gives .009216 KL and .456669 MSE using 398.53 bits. For the official split, MSE-selected projected rotation beats fixed full messages in torque MSE at four of six peak caps. It loses at both matched total caps, 240 and 360 bits per frame. These comparisons share observations.

**File-order stress test.** With zero allowed, validation selects independent regions. Among coupled fits it selects rank three. The latter is the prespecified coupled comparison. At 24 bits, validation MSE selects a zero-bit bridge mean on both routes, with test MSE .43190 fixed and .42210 rotating. KL selection instead gives .31288 and .30684. At rank three projection has no effect. We retain this failure of validation selection. The best test rank, known only retrospectively, is two.

### 5.14 Is a posterior necessary to predict torque?

Local ridge uses no communication and gives official MSE .63443. Centralized ridge with all the available features gives .31908. At 24 bits, the original raw-data exchange selects zero bits per continuous measurement and gives .72337. Its poor performance motivated a [post hoc distributed control](../../experiments/gaussian_routes/RIDGE.md).

A gateway now collects regional readings and sends just the contribution of its features to the other region's torque predictions. Each receiving joint gets a scalar correction and uses its own features at original precision. Use the same linear weights as centralized ridge. Optimize three widths over the same validation grid, header and peak budget. On the official split a fixed star with widths 7, 5, 7 obtains .32081 MSE at 22.13 peak and 188.13 total bits. On the stress split it gets .28253 at 21.07 peak and 198.13 total bits. The rotated plan ties in accuracy at higher total cost. This protocol does not supply the requested posterior.

Finally train a local ridge head on own kinematics, presence indicators and the region's uncompressed posterior mean. Freeze the rank and the KL-selected communication policy. On the official test split the unquantized head gives .37981. With communication it gives .40529 and .40416 on the two fixed designs, .38299 and .38154 on the two rotating designs. Full bridge precedes projection within each pair. The best of these still trails the output-specific regression. This failure cannot be explained by link quantization alone. [Archived comparisons](../../experiments/gaussian_routes/task/task_ridge.json) and [checks](../../experiments/gaussian_routes/check_task_ridge.py) preserve the validation choice and its dependence on the preceding experiment.

### 5.15 Private decisions after communication

**Task.** The [decision protocol](../../experiments/gaussian_routes/DECISIONS.md) follows study 5.14 on the same SARCOS examples, with identical kinematic masks, site assignment and split rules. After communication each site independently faces a query about its own region's vector of three or four measured torques. Choose uniformly among axes and normalized pairwise sums, a threshold of $-.5$ or $.5$ with equal probability, and a uniform cost as in Appendix J. Integrate the latter analytically and average over the entire menu, then sites. A row containing seven joints is one example. Report lower-is-better Brier score and realized utility, with no assumption that the model generates the measured data. This is a constructed decision problem on real labels. Finite-word probabilities plug the decoded mean into the covariance for an unquantized view. They omit quantization uncertainty.

**Model change.** Replace the earlier low-dimensional fit with a joint Gaussian over all 28 standardized training coordinates with covariance $.99\widehat\Sigma+.01I$. This allows full conditional dependence between kinematic readings. With the observation mask fixed, condition Gaussian factors by eliminating observed and nuisance coordinates. A remote reading with a dropped channel contributes nothing in that coordinate. The implementation pads missing observations with independent unit variables having zero cross covariance. A region's conditional prediction given all observed kinematics has mean $A X_R + B(X_S-G X_R)$ in the notation of Appendix J. The unquantized official test Brier is .07582 and torque MSE is .20613, versus .09573 and .31908 for ridge. The new fit already has a substantial advantage before compression. The communication comparison therefore uses controls within the same fit. Training also differs between these two predictors. The Gaussian sees all training kinematics. Ridge sees one synthetic availability mask per training row and additive indicators for the mask. Validation MSE selects its penalty (.1 and .000001 respectively), then validation Brier selects widths. A stronger regression comparator is algebraically identical to the Gaussian conditional mean. Given each observed subset $O$ of kinematics, fit multivariate ridge on those complete training columns with mean squared loss and penalty $.01/.99$. Its coefficients $\widehat\Sigma_{Y O}(\widehat\Sigma_{O O}+(.01/.99)I)^{-1}$ coincide exactly with the conditional coefficients above. It can use the same Schur residual covariance and send the same restricted corrections. This tie separates a change of model and training information from the effect of the communication policy. The finite menu of missingness patterns is outside the continuous-precision hypothesis of Theorem D.

**Messages.** In each region gather masks and quantized measurements at the gateway on either one fixed star or a rotation of stars. Keep that gateway's own readings unquantized. Exchange the masks across the bridge. Each gateway forms an outgoing linear view using the public model and the two masks. Send the quantized result, combine with side information on the receiving side, and broadcast the regional mean and the missing mask information needed for its covariance. The masks are charged even though the random seeds are available for reproduction. The restriction depends on the receiver's mask, never on its unknown feature values. A separate raw control forwards indices and masks directly, without the exchange preceding the view. The distributed ridge control sends remote partial predictions and broadcasts the full vector of regional torque means. It uses a fixed covariance of training residuals. Its output requirements and prices differ from study 5.14.

**Comparisons.** Full correction sends the unrotated $B X_S$. A canonical view sends up to $j$ coordinates of the conditional CCA restriction of Appendix J.1 in either direction, capped by the receiving dimension. Rank four retains the full conditional mean and changes the coordinate system. Ranks one through three may also change the covariance. Evaluate all candidate rank and width combinations by validation Brier. Charge block rounding and 16-byte headers for all phases, including mask exchange, in blocks of 120 frames. The [code](../../experiments/gaussian_routes/decisions.py), [complete validation grids](../../experiments/gaussian_routes/decisions/decisions.json) and [independent cost audit](../../experiments/gaussian_routes/check_decisions.py) specify all combinations.

| Official test at 24 peak bits | Rank | Peak | Total | Brier | Utility | MSE |
|---|---:|---:|---:|---:|---:|---:|
| Fixed, full correction | — | 21.07 | 236.27 | .123435 | .183713 | .39244 |
| Fixed, selected view | 3 | 22.13 | 239.27 | .116370 | .187245 | .35765 |
| Rotation, local region only | 0 | 20.27 | 334.47 | .102322 | .194269 | .35480 |
| Rotation, raw exchange | — | 21.47 | 232.93 | .181518 | .154671 | .84362 |
| Rotation, ridge | — | 22.13 | 385.53 | .096597 | .197131 | .32685 |
| Rotation, full correction | — | 21.47 | 371.33 | .088395 | .201232 | .25455 |
| Rotation, full canonical basis | 4 | 21.47 | 371.33 | .082919 | .203970 | .24336 |
| Rotation, selected view | 3 | 22.13 | 374.33 | .078788 | .206036 | .22400 |

Peak means bits per directed link per frame. Total is bits per frame. The selected view uses six, four and six bits per continuous source, bridge and broadcast coordinate. Fixed full messages can afford just two bits per broadcast coordinate. The raw control sends zero bits per continuous reading. On the official test the two-dimensional view would score .078564, but three dimensions won on validation. We report the latter. On the file-order split selection chooses two with widths six, six and six, scoring .082353 versus .085806 full and .093524 ridge under rotation. The selected view improves on the full correction on only three of six peak budgets on the official split and two of six on the stress split. It beats validation-selected ridge at all twelve. At 240 total bits the official rotating view scores .11027 versus .08377 on a fixed tree. The result favors a selective use of extra routes under tight peak caps. The following checks isolate the additional 3 aggregate bits in the selected policy at the primary cap.

### 5.16 Does fitting the restriction to decisions help?

The [mechanism check](../../experiments/gaussian_routes/MENU.md) uses the same samples after seeing the first study 5.15 scores. Keep the widths and ranks chosen for conditional canonical correlation (CCA). Use validation data to calibrate ranges separately. Compare five tangent updates from CCA (MM), an unweighted minimum trace view, one full-information tangent, and five updates from the latter. Each view uses the exact conditional covariance before quantization. See [implementation](../../experiments/gaussian_routes/menu.py), [results](../../experiments/gaussian_routes/menu/menu.json) and [checks](../../experiments/gaussian_routes/check_views.py).

**Fitted population.** A 32-point Gauss–Legendre integral evaluates Appendix J.2. At four pairs of explained variances, 500,000 independent Gaussian draws per pair give estimates within one Monte Carlo standard error of the integral. The computed loss never increases by more than $10^{-9}$ in any audited step and mask on either split. On official test masks, rank three suffices for all directions in the smaller region. In the four-target region the average model regret falls from $.00007044$ to $.00002169$. A single full-information tangent gets within $2\times10^{-12}$ of this final value. Most of this modeled benefit needs no iteration.

| View | Official, real | Official, quantized | File order, real | File order, quantized |
|---|---:|---:|---:|---:|
| CCA | .075940 | .078788 | .081082 | .082353 |
| Five updates from CCA | .075838 | .078821 | .080980 | .081909 |
| Minimum trace | .075837 | .078886 | .080987 | .081920 |
| Full-information tangent | .075838 | .078812 | .080972 | .081920 |
| Five updates from tangent | .075838 | .078821 | .080981 | .081910 |

**Measured outcomes.** Entries are test Brier scores, at rank three on the official split and two in file order. Real denotes unquantized communication. Quantized uses the primary 24-bit ceiling under rotating stars. On the official split the CCA advantage over sending the full unrotated correction is .009607, with a paired block sensitivity interval of [.008491, .010778]. Against the full rotated basis it shrinks to .004131 [.003562, .004722]. Five decision updates change CCA's Brier by +.000033 [−.000315, .000383] on the official split and −.000444 [−.000598, −.000303] in file order. The trace and one-step controls are close. The model guarantee does not order the measured finite-rate predictions.

Within each split take the per-row difference after averaging the complete menu over all receivers. Resample contiguous nonoverlapping 64-row blocks in file order, including the final partial block, with replacement 4,000 times. Reweight by actual row count and report percentiles 2.5 and 97.5. Use seed 287112. The intervals reflect that resampling choice, with no adjustment for multiple comparisons, model refitting or split overlap.

**Setup cost.** The 4,004 official validation rows have 3,581 distinct joint mask patterns. Timing uses all rows, with no cache. After computing the common conditional model and canonical eigensystems, forming rank-three validation policies took .022 s for CCA, .070 s for trace, .096 s for one tangent, and .336 s for five updates from CCA on one CPU in this run. This incremental timing includes common context construction. It excludes the fit, model construction, grid search and transport. There is no evidence here for a latency advantage from iterative optimization.

### 5.17 What survives identical packets?

[Matched allocation](../../experiments/gaussian_routes/MATCHED.md) follows these results. Keep rotating stars, six-bit source readings, six-bit broadcasts, identical masks, headers and slots. Give each bridge direction exactly twelve bits per frame for values. Every directed link now carries the same number of bits across all methods, with 22.133 peak and 374.333 total per frame.

**Control.** Send any nonempty subset of the coordinates of the original conditional correction $B X_S$. Reconstruct the remaining correction by Gaussian conditioning, given local information. For covariance $S=BCB^\top$ of the residual correction and subset $I$, the reconstruction matrix is $S_{:,I}S_{I,I}^\dagger$. Use a relative pseudoinverse threshold of $10^{-10}$. This is also a linear restriction. Compare it with all prefix lengths in the CCA and five-update bases, refitting the latter at each rank. Allow every positive integer allocation of the twelve bits among the included coordinates. The two regions choose separately by validation Brier. This minimizes the validation sum on the product grid. The two native searches have 91 and 455 choices. Each projected search has 67 and 232. The [program](../../experiments/gaussian_routes/matched.py) saves [all validation scores and selected test scores](../../experiments/gaussian_routes/matched/matched.json). The [audit](../../experiments/gaussian_routes/check_views.py) reconstructs each search grid.

| Split | Basis | Widths for three targets | Widths for four targets | Brier | Change from native, block interval |
|---|---|---|---|---:|---|
| Official | Native | 6,6 | 4,4,4 | .078736 | — |
| Official | CCA | 7,5 | 4,5,3 | .078547 | −.000189 [−.000548, .000138] |
| Official | Five updates | 7,5 | 5,4,3 | .078282 | −.000454 [−.000772, −.000156] |
| File order | Native | 7,5 | 5,7 | .081797 | — |
| File order | CCA | 4,5,3 | 6,6 | .082538 | +.000742 [.000457, .001025] |
| File order | Five updates | 6,6 | 7,5 | .081902 | +.000105 [−.000083, .000305] |

The native baseline already recovers the gap to the equal-width CCA policy of study 5.15. The small residual difference for decision weights reverses across the two overlapping splits. Thus this replay supports distributing messages across links under a peak cap, and choosing which coordinates to send. It gives no stable preference for a learned rotation over a tuned subset of ordinary coordinates. These are sensitivity checks on previously used labels.

### 5.18 Post-communication distributional forecasting

**Design.** [Before this replay](../../experiments/gaussian_routes/FORECAST.md) we froze the widths, masks, fitted model and selection rules from 5.15–5.17. We reused those labels, with no new holdout and no tuning to the energy score. The data are measured torque vectors. The request and network are simulated. Under the fitted model the receiving site can answer any quantile of any scalar projection of its regional torque vector. Appendix J.3 relates the integrated pinball loss to the energy score, with dimension factor applied within each region. Lower values are better for both. As an additional diagnostic we also report negative log predictive density, which was suggested after the design. These forecasts still ignore quantization uncertainty. The finite set of masks does not meet the hypothesis of Theorem B.

**Packet implementation.** We ran [seven MPI ranks](../../experiments/gaussian_routes/forecast.py) on two physical hosts. The two regions occupied different hosts in the primary placement. A [one-host run](../../experiments/gaussian_routes/wiretest.py) checked correctness without reporting time. Each rank receives the measurements of one joint and a shared model cache for all $4^7$ possible availability masks. Cache construction and fitting are outside the message loop. The [codec](../../experiments/gaussian_routes/forecast_wire.py) transmits integers using the actual block alphabets, including a 16-byte header for every point-to-point packet. In a rotating star, leaves deliver their observations to the hub first. A nongateway hub forwards the relevant subtree to the gateway, which decodes the block and keeps its own readings at original precision. The gateways exchange masks, then corrections. A returning message carries the quantized regional mean and all complementary masks. A receiving hub forwards to its leaves. The final partial block is padded from the same split and only the original rows are scored.

One initial run failed the comparison to the offline forecast. The raw tuple decoder assigned the last component to the middle coordinate when all three readings were present. We fixed decoding and repeated both splits. On the corrected one-host and separated two-host runs the largest absolute discrepancies in means and covariance entries are below $1.4\times10^{-15}$. The Brier scores agree with 5.15–5.17 to the specified tolerance. [Offline checks](../../experiments/gaussian_routes/check_forecast.py) also reconstruct all packet costs from the width choices for the [one-host](../../experiments/gaussian_routes/wiretest/wiretest.json) and [two-host](../../experiments/gaussian_routes/forecast/forecast.json) results.

| Policy | Official peak | Official total | Official energy | File-order energy | Official pinball | Official negative log density |
|---|---:|---:|---:|---:|---:|---:|
| Fixed full | 21.07 | 236.27 | .769577 | 1.083605 | .174630 | 4.2161 |
| Fixed selected | 22.13 | 239.27 | .727034 | 1.075470 | .164620 | 3.7045 |
| Rotating full | 21.47 | 371.33 | .593634 | .596161 | .134660 | 2.0432 |
| Rotating selected | 22.13 | 374.33 | .547194 | .575994 | .123686 | 1.5462 |
| Rotating, tuned native coordinates | 22.13 | 374.33 | .545679 | .573815 | .123325 | 1.5552 |
| Rotating, decision weighted | 22.13 | 374.33 | .544500 | .574397 | .123040 | 1.5382 |
| Unrestricted MPI Allgather | — | — | .526687 | .575319 | .119008 | 1.3718 |
| Unquantized mask-additive ridge | — | — | .659964 | .639050 | .149301 | 2.2344 |

The full MPI collective shares four binary64 words per site per frame, including a mode code. Its internal packet schedule and wire bytes are unknown. Empty traffic dictionaries for that collective denote unmetered transport. Ridge is an offline predictor. Peak is the maximum sum over packets on one directed logical link. Both costs are application bits per scheduled frame. To charge the padding to genuine examples multiply the prices by 4560/4449 on the official split or 9000/8897 in file order. Rotation improved official energy by 22.9% with full messages, at 57.2% higher aggregate traffic. Adding rank selection improved it by another 7.8% relative to rotating full. The finite-rate metric again gives little reason to prefer a learned basis over tuned native coordinates at equal payload. In file order the native forecast even beats the unrestricted model slightly. This is possible under misspecification and finite testing.

**What changed?** Under full corrections the official source, bridge and broadcast widths are (6,3,2) on the fixed route and (6,3,6) on the rotating route. With selection they are (6,4,2) and (6,4,6). Given the same widths, masks and model, changing hubs only forwards the same integers. The gateway computes the same conditional mean and covariance. Increasing broadcast precision to six bits on the fixed route would cost 37.07 peak, above the 24-bit cap. At (6,3,2) the rotating route would cost 20.27 peak and 299.33 total without any improvement in the forecasts. The fitted gain comes from broadcast precision made feasible by rotation. In file order fixed routes choose zero bits for each broadcast mean coordinate.

**Timing.** Here are the median and 95th percentile of the longest rank time per 120-frame call in milliseconds. A second placement mixes regions on each host. Both placements check packet sizes. Only the separated placement checks predictions. Each column uses one allocation, three warm-up blocks and three passes over 37 full blocks with randomized method order per block. The 111 observations reuse inputs. Ranks were unpinned. We include quantization, headers, transport, decoding and posterior construction. We exclude synchronization before the call, initial cache construction and distribution, fitting, reading the data and evaluating losses.

| Policy | Separated median | Separated p95 | Mixed median | Mixed p95 |
|---|---:|---:|---:|---:|
| Fixed full | 1.133 | 1.268 | 1.278 | 1.400 |
| Fixed selected | 1.086 | 1.233 | 1.165 | 1.316 |
| Rotating full | 1.358 | 1.501 | 1.471 | 1.647 |
| Rotating selected | 1.328 | 1.455 | 1.436 | 1.528 |
| Rotating, native | 1.294 | 1.445 | 1.409 | 1.527 |
| Rotating, weighted | 1.318 | 1.447 | 1.388 | 1.547 |
| Unrestricted MPI Allgather | .175 | .208 | .260 | .336 |

These are Python and MPI pipeline times. The fabric imposes no logical rate limits. The unrestricted collective is fastest under both placements. Rotation takes more time than a fixed route. A practical reason to rotate here is an enforced limit on peak application traffic.

**Numerics.** Compute the Gaussian energy score by applying
$$
\sqrt{z}=(2\sqrt\pi)^{-1}\int_0^\infty (1-e^{-tz}) t^{-3/2}dt
$$
to each squared norm. For covariance $V$ and mean offset $d$, the Laplace transform is $\det(I+2tV)^{-1/2}\exp[-t d^\top(I+2tV)^{-1}d]$. We use $t=(x/(1-x))^2$ and Gauss–Legendre quadrature. [Checks](../../experiments/gaussian_routes/energy.py) cover noncentral isotropic closed forms, an independent Gaussian simulation and randomly drawn quantile requests. With 32 versus 64 nodes the maximum absolute difference across the measured scores is below $2.3\times10^{-12}$.

### 5.19 Continuous instrument reliability on measured inputs

**Design and estimand.** In 5.13–5.18 the covariance update is determined by a finite mask. To vary all six local precision coordinates, we [specified](../../experiments/gaussian_routes/CONTINUOUS.md) a separate noise experiment using the PPCA fits, splits and canonical axes of 5.13. We reuse the measured kinematics and the corresponding held-out torques. All three input channels are present at every joint. Each joint draws its own private $3\times3$ noise covariance $R=.01I+.025GG^\top$ and adds a draw from $N(0,R)$ to its three standardized inputs. The entries of the $3\times3$ matrix $G$ are independent standard normals. The innovation used with $R$ and the matrix $G$ are drawn independently across joints and frames. No torque enters inference. The central posterior is that of the fitted Gaussian model with the extra noise variance included. Each comparison holds the model fixed within one of the three bridge ranks. The smallest singular values across the seven local loading matrices are .0340 and .0808 on the two fits. Thus Appendix I.1 applies to the latent task under repeated draws, conditional on the fitted model and the panel of input rows. This is a simulated sensor process, not a measurement of actual instrument uncertainty.

**Rates.** One gateway per region retains its local measurement. Send the three-vector and six distinct precision entries for each other site. Across the bridge send the cavity mean and covariance in either three dimensions or the $s$ visible dimensions. Return one regional posterior mean and covariance to all sites. Use separate 120-frame blocks and charge a 16-byte header per directed packet. With region size $n$, $m=1$ fixed tree or $m=n$ rotating stars and field width $b$, a regional packet costs $16+\lceil9b(120/m)/8\rceil$ bytes. A directed link is used once under a fixed tree or twice under rotation. Each bridge direction costs $16+\lceil120d(s)w/8\rceil$ bytes, replacing $s$ by three for full messages. For each leg take the largest feasible common field width up to 42 bits under each peak cap from 54 to 135 in increments of nine. We report calculated application bits per scheduled frame, as for 5.18. We do not time these subsequent numerical replays.

The high-rate reference slope of $-\log_2\mathrm{KL}$ against peak budget is $2/9$ on a fixed tree. Complete regional graphs of sizes three and four have packing strengths $3/2$ and $2$. Rotation reduces the regional coefficient from 9 to 6. If all nine fields remain on the bridge, the prescribed full-width protocol still has a nine-field bottleneck. At ranks one and two, reducing that message to two or five fields moves the bottleneck back to the region. The predicted joint slope is $1/3$. We fit the last six grid points without discarding failures. The theorem concerns optimal leading rates without a fixed width ceiling. The tested implementations need not attain them at these finite budgets.

**Original result and range ablation.** The [original code](../../experiments/gaussian_routes/continuous.py) uses twice the largest absolute validation value per field as the range. It reserves two guard bits for integer summation on the way to the gateway. A direct six-dimensional Gaussian solve and exact Schur updates agree to within $2\times10^{-15}$. The [first results](../../experiments/gaussian_routes/continuous/continuous.json) fail to reproduce the joint high-rate prediction. At rank two on the official split, the rotating restriction attains KL $.00001132$ at 90 bits but still incurs $.00001076$ at 135. The fitted slope is .00123. Eight transmitted values clipped at 90 bits. No eigenvalue repairs were needed on this original grid.

The [range ablation](../../experiments/gaussian_routes/TAILS.md) leaves the observations, model and bit widths fixed. The first diagnostic removes endpoint clipping at the original step size. This can exceed the codebook. Its rates are nominal only. At 135 bits the nominal index range is exceeded by one source vector entry and seven bridge vector entries on the rank-two rotating restriction. The fitted slope recovers to .34232. The second replay uses a feasible uniform code at eight times the validation maximum. No fields clip, and the slope is .34289. The corresponding file-order slopes are .02869 originally, .34247 without clipping and .34239 with the wider range. This supports clipping as the cause of the observed error floor. Increasing the range raises the step size. At 90 bits fixed full KL worsens from .00282 to .04664 on the official split. The initial widened-range run used different scales for encoding and integer accumulation, tripped a parity check and was discarded. The [corrected program](../../experiments/gaussian_routes/tails.py) uses a single calibration for both operations. See [all results](../../experiments/gaussian_routes/tails/tails.json) and [independent price and slope checks](../../experiments/gaussian_routes/check_continuous.py).

**Prediction baseline.** We trained a centralized ridge predictor on a separate perturbation of the training inputs, with unit penalty on the unnormalized sum of squares and constant regional residual covariance. It receives the noisy kinematic inputs without a communication cap. On the official split its torque MSE is .19442 and its energy score .52956. Even exact rank-two PPCA gives .41885 and .79847. In file order ridge gives .23375 and .58863 compared with .28228 and .69816 for the model. Better transmission can only recover the selected posterior. These comparisons do not identify true conditional torque laws.

### 5.20 Does posterior fidelity predict the sign on labels?

This [retrospective comparison](../../experiments/gaussian_routes/TRANSFER.md) uses the original operating point of 5.19, with the same fitted model on each side. In Appendix J.4 take $Q$ to be the uncompressed regional torque forecast. For every row and two predictions $P_1,P_2$ compute their squared embedding distance as
$$
\mathbb E\|X_1-X_2\|-\tfrac12\mathbb E\|X_1-X_1'\|-\tfrac12\mathbb E\|X_2-X_2'\|,
$$
using independent Gaussian draws in the formula. The [implementation](../../experiments/gaussian_routes/transfer.py) evaluates these expectations by quadrature with summed covariance. Compute observed paired differences separately. Every empirical score difference agrees with the original full-panel means. The correction contains sampling noise as well as any model error.

| Rank two, 90 peak bits | Predicted reduction | Observed reduction | Residual |
|---|---:|---:|---:|
| Official, rotate with full message | 244.09 | 142.40 | −101.69 |
| Official, then restrict | 1.64 | 1.91 | .27 |
| File order, rotate with full message | 168.01 | 226.59 | 58.58 |
| File order, then restrict | .78 | −.41 | −1.19 |

Units are $10^{-6}$ in energy score. Rotation improves the realized score in all six comparisons of full messages across the two overlapping splits and three ranks. Adding the restriction has four nontrivial comparisons, with three sign reversals. There is no sign claim for new observations.

The [stored summaries](../../experiments/gaussian_routes/transfer/transfer.json) include joint changes and the two full-rank identity controls. For 256 draws with replacement on the fixed panel, calculate the exact sampling standard deviations by summing over all possible single draws and dividing by 16. Among 16 nonidentical comparisons, sampling the residual proportional to the shared-noise upper bound reduces this standard deviation relative to both uniform residual and uniform raw sampling in all 16. Its median is .000370 versus .000409 for the raw difference. The median ratio of uniform to weighted 95% range radii is 3.20. The intervals remain too wide to certify these small effects. These are design comparisons conditional on known labels, without label collection or a claim of verified interval coverage under numerical quadrature. The [checker](../../experiments/gaussian_routes/check_transfer.py) verifies the rate match, paired identities and range formulas.

### 5.21 A finite code for unbounded readings

After the range failure we [fixed a matched comparison](../../experiments/gaussian_routes/COMPAND.md) of the compander in Appendix I.1 and uniform midpoint rounding. Both [use the full width](../../experiments/gaussian_routes/compand.py) for each non-gateway transmission. A rotating hub retains its own unquantized input, adds the other decoded non-gateway fields, and sends a newly quantized partial sum with the scale multiplied by the number of terms. The gateway adds its own private contribution. Return messages are forwarded unchanged. This differs from the guarded integer sums of 5.19. The uniform control here uses the same new aggregation scheme. The two codes have identical traffic in every comparison at fixed routing, bridge mode and budget. All results reuse the same panels. The change in code was motivated by test behavior, so its performance is exploratory.

For companding each field uses a scale of one quarter the largest absolute validation value, with a positive floor. The uniform control uses twice that maximum as its range, also floored. We made no attempt to optimize either. The implementation checks the magnitude and pointwise error inequalities on every companded value. There are no eigenvalue repairs in these grids. At full bridge rank both implementations of the Schur message coincide for each protocol. The [complete curves](../../experiments/gaussian_routes/compand/compand.json) retain all caps and both folds. [Offline verification](../../experiments/gaussian_routes/check_transfer.py) recomputes widths, charges, slopes and the full-rank control.

| Code and split | Rank | Fixed full | Fixed restricted | Rotating full | Rotating restricted |
|---|---:|---:|---:|---:|---:|
| Companding, official | 1 | .2216 | .2223 | .2221 | .3443 |
| Companding, official | 2 | .2218 | .2219 | .2226 | .3443 |
| Companding, official | 3 | .2215 | .2215 | .2228 | .2228 |
| Companding, file order | 1 | .2219 | .2217 | .2226 | .3433 |
| Companding, file order | 2 | .2215 | .2223 | .2229 | .3448 |
| Companding, file order | 3 | .2218 | .2218 | .2229 | .2229 |
| Uniform, official | 2 | .1125 | .1113 | .0231 | .0003 |
| Uniform, file order | 2 | .1897 | .1888 | .0940 | .0085 |

The slopes compare the same rank across a row. Ranks change the probabilistic model. Finite grid rounding affects the estimates. The rank-two operating point under companding is:

| Official at 90 bits | Bits per frame | Latent KL | Torque energy | Torque MSE |
|---|---:|---:|---:|---:|
| Fixed full | 984.80 | .00116126 | .799371 | .420422 |
| Fixed restricted | 992.80 | .00079346 | .799008 | .419858 |
| Rotating full | 1733.73 | .00010380 | .798842 | .419429 |
| Rotating restricted | 1741.73 | .000000376 | .798487 | .418880 |
| Uniform rotating restricted | 1741.73 | .000010884 | .798478 | .418859 |

Under rotation plus restriction, companding reduces the rank-two posterior KL relative to its matched uniform control by factors of 28.94 and 3.35 on the two splits. The corresponding torque energy scores are slightly worse on both splits. It can also lose on posterior fidelity at this budget. The official fixed full uniform protocol reaches .00036844, better than fixed full companding. The wider finite ranges of 5.19 also recover the predicted transition on these samples. The advantage of the compander in I.1 is its error bound without a finite support assumption.

**What does a higher slope buy?** As a retrospective price comparison use the first tested cap attaining each listed rank-two target. Entries are the directed cap and the aggregate bits per frame for the companding protocols on the official split. A dash means no tested cap sufficed.

| Latent KL target | Fixed full | Fixed restricted | Rotating full | Rotating restricted |
|---|---:|---:|---:|---:|
| $10^{-3}$ | 99 / 1093 | 90 / 993 | 81 / 1571 | 63 / 1223 |
| $10^{-4}$ | 108 / 1201 | 108 / 1213 | 99 / 1931 | 72 / 1388 |
| $10^{-5}$ | 126 / 1417 | 126 / 1423 | 108 / 2094 | 81 / 1577 |
| $10^{-6}$ | — | 135 / 1533 | 126 / 2454 | 90 / 1742 |

At the last target restricting the rotating protocol reduces both cap and total traffic by about 29%. In file order the corresponding change is from 126 / 2454 to 81 / 1577. A fixed route with the restriction still costs fewer total bits at the expense of a higher required cap. This describes our tested grid and the target posterior. It gives neither a minimum over arbitrary finite codes nor an improvement over vector GBP with the identical Schur interface.

### 5.22 Matching the range and the aggregation rule

After 5.21 we [specified](../../experiments/gaussian_routes/GRID.md) a stronger finite-range control. Hold fixed the 5.21 model, observations, aggregation, widths and headers. Multiply the uniform range including its floor by four. Neither the [wider code](../../experiments/gaussian_routes/grid.py) nor companding clips or requires a spectral repair. Both recover the same change in slope. The comparison uses previously inspected panels. At rank two with rotation and restriction, the 90-bit cap costs 1,741.73 aggregate bits per frame for either code. The earlier headline ratio of 28.94 compares against the narrower code which clips.

| Split and code | Latent KL in millionths | Torque energy | Torque MSE | Fitted slope |
|---|---:|---:|---:|---:|
| Official, wide uniform | 1.91925 | .798469 | .418848 | .34376 |
| Official, companding | .37610 | .798487 | .418880 | .34428 |
| File order, wide uniform | 3.56145 | .698157 | .282273 | .34336 |
| File order, companding | .22459 | .698183 | .282310 | .34485 |

The ratios of wide uniform to companding KL are 5.10 and 15.86. The energy and MSE favor the wider uniform control on both splits. With wide uniform coding and a KL target of $10^{-6}$, rotating full reaches the target at 126 / 2,454 peak / aggregate bits and rotating restricted at 99 / 1,941 on both splits. Neither fixed route reaches this tolerance on the tested grid. The comparison with narrower uniform coding shows the tradeoff between endpoint clipping and in-range resolution. No optimality among finite scalar codes follows.

**Why does the fitted slope exceed one third?** Write the response as $-\log_2 \mathrm{KL}=2b_{\min}+e$ where $b_{\min}$ is the smallest field width. On the retained caps $(90,99,108,117,126,135)$, the joint low-rank schedule uses minima $(14,16,17,19,20,22)$ including header and byte rounding. Regressing $2b_{\min}$ on the cap gives $12/35=1/3+1/105$. The residual slopes for the two official rows are .00090 and .00142. Regressing the original response on the minimum width gives 2.0052 and 2.0078. The remaining schedules have minima 9 through 14, giving the grid slope $2/9$. This is a finite-grid identity. No estimated limiting exponent is claimed. The [checker](../../experiments/gaussian_routes/check_grid.py) recomputes the decomposition for all 72 matched curves including the narrow control and the [new records](../../experiments/gaussian_routes/grid/grid.json).

### 5.23 Preserving a learned forecast on measured labels

**Task.** The sign changes in 5.20 motivate a different question. How well can we protect a fixed trained predictor against compression if any response is possible? We [fixed the comparisons](../../experiments/gaussian_routes/LOGSCORE.md) before fitting, reusing both previously examined SARCOS partitions. We now use all measured kinematics without simulated noise. A target joint is specified publicly in advance and every site forecasts its standardized torque. We repeat for all seven targets. Costs are for one target. Compare losses averaged equally across the seven experiments on 4,449 official or 8,897 file-order rows. The task, output distribution and exposures differ from 5.13–5.21.

**Learned likelihood factors.** Fit a scalar Gaussian in natural parameters $(H,J)$ with mean $H/J$ and variance $1/J$. Both fields are sums of private site contributions and public intercepts. For the three standardized inputs $x$ at a joint put $t=\tanh(x/3)$ componentwise. Its information field is linear in the three entries of $t$, their squares and three pairwise products. The precision field is a nonnegative linear combination of $(c,1-c)$ with $c=1/(1+x^2)$ componentwise. A public .05 prior precision plus a nonnegative fitted intercept keeps $J$ positive. The information intercept is unrestricted. Fit by L-BFGS-B on mean negative log likelihood plus $10^{-5}\|w\|^2/2$ with all fitted coefficients penalized. The objective is convex by the Gaussian log partition. The [implementation](../../experiments/gaussian_routes/logscore.py) checks optimizer termination. At a site, the terms involving the scalar torque $y$ are $h_i y-J_i y^2/2$. Thus the inference step is scalar GBP with learned evidence. No torque enters a packet. Compare centralized linear ridge and ridge with the same nine features per site, using unit penalty on summed squared error and a constant training residual variance. These reference fits have no communication limit.

| Predictor | Official NLL | Official MSE | File-order NLL | File-order MSE |
|---|---:|---:|---:|---:|
| Linear ridge | .26957 | .11709 | .43593 | .18655 |
| Expanded ridge | .06691 | .07686 | .59973 | .18458 |
| Uncompressed Gaussian | −.03931 | .06770 | .70499 | .19687 |

The learned predictor wins both metrics on the official split and loses both on the file-order split. NLL is a negative log density in nats and can be negative. This comparison also changes the training objective and variance model. It cannot attribute the predictive differences to message passing.

**Rate and outcome.** From the bounded features compute public per-site offsets and a common maximum span per field, with no calibration on test inputs. Use $2^b$ levels including endpoints for each field with $4\le b\le18$. Every site uses its own quantized contribution and the sums of the others. A directed tree sum contains up to six indices per field. Pad both fields to $w=\lceil\log_2(1+6(2^b-1))\rceil$ bits. In a block of 840 frames assign equal shares to one fixed star or all seven stars of a complete logical graph. Each tree sends 12 directed packets of $16+\lceil 2w(840/m)/8\rceil$ bytes for $m$ stars. The busiest direction carries one packet for the fixed star or two for all seven. The assigned schedule has no effect on the decoded sum at fixed $b$. Total payload is $24w$ bits per frame before headers on both schedules.

For the randomized scheme round independently to neighbors with the exact mean. All possible aggregate precisions are positive. Formula K2 makes the worst-label expected excess equal to Gaussian KL. For each row the precision index sum is its floor sum plus a sum of seven Bernoulli variables. Convolve their probabilities. Conditional on this index the information field is independent, with mean $H$ and variance $\sum_i f_i(1-f_i)\delta_h^2$ for local fractional parts $f_i$ and step $\delta_h$. Only the first two information moments enter either the NLL or predicted squared error. This evaluates the conditional expectations without Monte Carlo. Independently subtract the uncompressed NLL at the measured label. The maximum discrepancy from expected KL is below $2.2\times10^{-14}$ over all rows, widths and targets. This checks the implementation of the identity. A single stochastic report has no such guarantee.

For a deterministic report with mean $m$ and precision $P<J$ the worst-label excess at true mean $\mu=H/J$ is
$$
\tfrac12\log(J/P)+\frac{JP}{2(J-P)}(m-\mu)^2.
$$
This follows by maximizing (K1). The supremum is infinite if $P>J$ or if $P=J$ with incorrect mean. At $b=12$ nearest rounding has infinite supremum on 15,404 of 31,143 official target-rows. Its actual mean excess is only .0000571, below randomized rounding at .0000705. On the second split these become .0000780 and .0000738.

The protected deterministic baseline rounds information to nearest and precision downward at every site. If the resulting sums are $h_c,J_f$ and the precision step is $\delta_J$, return mean $h_c/(J_f+7\delta_J/2)$ and precision $J_f-\min(\delta_J,J_{\min}/2)$, using the public lower endpoint of the total precision. This has finite worst excess. A favorable but infeasible comparison allows a free exact mean and the largest precision on the aggregate grid no higher than $J$. It minimizes the formula over that output lattice, without enforcing how to obtain these values. It can beat the randomized code at finite widths. At $b=12$ it gives .0000323 and .0000343. It is not a bound for arbitrary real-valued decoders.

| Last six widths, slope per source bit | Official | File order |
|---|---:|---:|
| Nearest, nominal posterior KL | 2.0007 | 2.0011 |
| Protected deterministic, worst label | 1.0031 | 1.0015 |
| Oracle mean on precision grid, worst label | 1.0017 | .9993 |
| Randomized, worst label in expectation | 2.0002 | 2.0001 |

Both splits first reach .001 nats mean worst-label excess at 11 bits under randomization and 18 under the protected deterministic baseline. With rotating stars this changes peak / total bits from 12.30 / 516.8 to 8.30 / 348.8. The fixed randomized star uses 28.15 / 337.8. The .01 threshold needs 9 versus 15 bits. At .0001 the randomized scheme needs 12 and the protected baseline has no successful tested width. These are first grid hits with the specified packet format. The [archive](../../experiments/gaussian_routes/logscore/logscore.json) includes the lower widths and all targets. The [audit](../../experiments/gaussian_routes/check_logscore.py) also enumerates small rounding distributions and verifies integer packet capacities. We did not measure latency. The finite panels do not establish the continuous support assumption of the converse.

### 5.24 How much does a small label shift cost?

The [follow-up](../../experiments/gaussian_routes/SHIFT.md) asks whether the preceding behavior depends on allowing arbitrarily unlikely labels. No new data enter. The [program](../../experiments/gaussian_routes/shift.py) refits the same predictors. For a deterministic nearest-grid report write the log ratio at $Y=\mu+Z/\sqrt J$ as $k+a(Z^2-1)+w Z$ where $k$ is the nominal KL, $a=(P/J-1)/2$, and $w=P(\mu-m)/\sqrt J$. Exponential tilting by $t$ turns a standard normal into $N(twv,v)$ for $v=(1-2ta)^{-1}$. Choose $t>0$ by bisection to give KL $\rho$ relative to the standard normal, rescaling $(a,w)$ by their maximum absolute value for stability. For a nonconstant ratio the tilted KL increases strictly since its derivative is $t$ times the tilted variance. The change of measure inequality in K.2 holds with equality for this law. Thus this evaluates the worst conditional excess over all laws at that radius. A constant ratio needs no tilt. Residual errors in the radius are below $10^{-10}$. This calculation tests sensitivity of each forecast. It does not estimate a true shift radius from labels.

| Radius schedule | Expected high-rate exponent in $b$ | Official | File order |
|---|---:|---:|---:|
| $0$ | 2 | 2.0007 | 2.0011 |
| $2^{-2b}$ | 2 | 2.0007 | 2.0011 |
| $2^{-b}$ | 1.5 | 1.5365 | 1.5376 |
| $.01$ | 1 | 1.0051 | 1.0058 |
| $1$ | 1 | 1.0007 | 1.0014 |

The prediction uses $\delta^2+\delta\sqrt\rho$ with $\delta$ of order $2^{-b}$. These slopes use $b=13,\ldots,18$. A first-order contribution and a quadratic contribution can both matter. At $b=12$, on the official split, nominal KL favors nearest rounding (.0000354 versus .0000705). At $\rho=.01$ the nearest-grid excess rises to .0009722, whereas the expectation under unbiased rounding is unchanged for every label law. These are mean conditional risks. They need not equal a realized test score.

**A deterministic density outside the Gaussian family.** For a stronger unrestricted-label comparison retain exactly the nearest packets. Around each reconstructed sum form the information and precision intervals using seven half-steps on either side. Intersect the precision interval with the known lower bound. Take the extreme ratios to enclose the mean in an interval of width $w_0$ and call the precision interval $[L,U]$. The rectangular enlargement may include unattainable pairs. Over that rectangle use [Shtarkov's normalized maximum likelihood](https://3dvar.com/Grunwald2004A.pdf#page=43). If $f(y)$ is the largest rectangular Gaussian density at $y$, then $q=f/Z$ with $Z=\int f$ minimizes the worst-label log ratio for this family. Indeed any bound $r$ forces the decoder density to dominate $e^{-r}f$, hence $r\ge\log Z$.

At distance $s$ outside the mean interval, the maximizing mean is the nearest endpoint and the precision is $1/s^2$ clipped to $[L,U]$. Inside use the highest precision and mean $y$. Integrate the two Gaussian pieces and the intervening inverse-distance piece on each side to get
$$
Z=1+w_0\sqrt{U/(2\pi)}+\log(U/L)/\sqrt{2\pi e}.
$$
For the actual uncompressed posterior let $d$ be the distance of its mean to the nearer endpoint. Inside the interval the maximum log ratio to $f$ is $\tfrac12\log(J/U)$. On the nearer tail it suffices to check the middle piece at $s=(\sqrt{d^2+4/J}-d)/2$ clipped to $[1/\sqrt U,1/\sqrt L]$. Before this piece the log ratio is convex and after it nonincreasing. The opposite tail cannot be larger at equal $s$. Add $\log Z$ to obtain the rowwise worst excess. This evaluates the baseline on the actual posterior without charging it for the entire enlarged rectangle.

The normalized decoder's worst-excess slope is .9979 on both splits. At $b=12$ its worst excess, enclosing certificate and signed measured excess are .03068, .03091 and .00436 on the official split and .03165, .03189 and −.01460 in file order. The negative last entry indicates a label benefit from a more diffuse report in that split. The first width meeting .01 is 14 in both splits. The first width meeting .001 is 17 or 18, requiring a rotating peak of 11.73 or 12.30 bits and total 492.8 or 516.8. Neither meets .0001 on this grid. At .001, the randomized scheme spends 8.30 peak and 348.8 total bits. At the same width both schemes have exactly the same charges. The baseline is optimal for the enclosing rectangle, not for all encoders or all uses of a site's private input.

The [full curves](../../experiments/gaussian_routes/shift/shift.json) include the measured score differences. The [offline audit](../../experiments/gaussian_routes/check_shift.py) checks fit summaries and nominal KL against 5.23, risk ordering, the declared widths and the slope calculations. It integrates four example envelopes and checks the continuous maxima against direct dense grids. These summaries cannot certify performance on unseen rows.

### 5.25 Messages on a cycle with one shared bit

[Appendix L](SUPPLEMENT.md#l-when-a-cycle-beats-every-tree-in-total-traffic) predicts a total-bit advantage from the cycle when the protocol uses one of $M\ge2$ deterministic branches. The [integer replay](../../experiments/gaussian_routes/check_coin_cycle.py) checks coefficients, packet availability, carry widths and per-direction counts after symmetrization for $n=3,\ldots,30$ and $M=2,3,4,8$. It runs every seed on 6,784 integer input tuples, including all 4,096 assignments of two coarse and two fine bits to each of three sites at $M=2$. In every execution every receiver recovered the coarse sum. At each receiver averaging the reconstructions over the seeds gave the exact finely truncated sum.

Price **one scalar**, with $a$ coarse and $a$ fine bits, using the unsymmetrized schedule of L.2. For each traversal summing $k$ terms of width $w=a/M$ the packet payload is $\lceil\log_2(1+k(2^w-1))\rceil$. The tree comparator sends both the coarse sum and one selected fine sum, packed as one integer from an alphabet of size
$$
(1+k(2^a-1))(1+k(2^w-1)).
$$
Let $p(k)$ charge that integer on a directed edge with $k$ sources behind it. Minimize over all spanning trees of the complete graph by detaching one rooted subtree at a time. With the original $n$ fixed, $f(1)=0$ and
$$
f(s)=\min_{1\le k<s}\{f(k)+f(s-k)+p(k)+p(n-k)\}.
$$
Each new edge cuts off exactly $k$ sites. Conversely two such rooted components can be joined at their roots. This optimizes tree shape for this particular format. We charge either payload alone or 16 bytes of header per traversal plus byte rounding of its block of frames. The seed is shared. Packet sizes, counts and directions are independent of its value.

| Seven sites | Coarse bits | Cycle payload | Tree payload | Cycle, 120 frames | Tree, 120 frames |
|---|---:|---:|---:|---:|---:|
| $M=2$ | 16 | 341 | 324 | 44,888 | 40,416 |
| $M=2$ | 32 | 589 | 612 | 74,648 | 74,976 |
| $M=2$ | 64 | 1,085 | 1,188 | 134,168 | 144,096 |
| $M=4$ | 64 | 1,031 | 996 | 130,760 | 121,056 |

All entries are bits. Payload counts are per frame and the final two columns price the entire block. For $n=3,7,14$, $M=2,4$ and $a=8,16,32,64$, the cycle saves payload in 5 of 24 settings and saves block traffic in 4. It loses all 24 comparisons with headers charged on each frame. At seven sites, two branches and 32 bits it uses 4,712 bits for one frame versus 2,160 for the best tree. The measured payload slopes between 32 and 64 agree exactly with L.1 for all six graph and seed choices. These are equal-width comparisons. The two estimators have different finite error constants, so this test alone cannot establish a saving at matched risk.

### 5.26 Nonlinear prediction and finite random bits

**New measurements.** Use the [UCI Combined Cycle Power Plant dataset](https://doi.org/10.24432/C5002N) of Tüfekci and Kaya (2014, CC BY 4.0), worksheet 1 only. The [initial protocol](../../experiments/gaussian_routes/POWER.md) and [numerical follow-up](../../experiments/gaussian_routes/POWER_AUDIT.md) precede their respective runs. Each half supplies 4,784 test rows, using the opposite half for training after excluding 24 training rows with a matching four-input tuple in the test half. These are two views of one dataset. Standardize features and net hourly electrical energy output PE with training statistics. Assign ambient temperature and pressure to one site, exhaust vacuum and relative humidity to the other. Each site keeps its own exact fields and receives the other's information and precision. This is a designed vertical split with real labels.

Use the learner of 5.23, with two sites. Each uses the two bounded features $\tanh(x/3)$, both squares and their product for information and the two $1/(1+x^2)$ terms and their complements for precision. Add public output variance $\psi$ equal to a tenth of the training residual mean square with floor $10^{-5}$ after fitting. For aggregate fields $H,J$, the reference predictive mean is $\mu=H/J$ and its precision is $P=J/(1+\psi J)$. The full predictor gives negative log loss .03594 and .02518 nats and MSE .06271 and .06110. Linear ridge gives .10872 and .09496 nats. Ridge on the same expanded mean features improves on both at .03357 and .02108 nats and MSE .06260 and .06106. The point of this test is the nonlinear compression step.

**Evaluation.** For $b=5,\ldots,16$ each field uses its public endpoint grid of $2^b$ levels and step $\Delta_h$ or $\Delta_J$. For each of the two fields independently, round the exact probability of selecting the higher grid value to the nearest multiple of $2^{-k}$. Compare $k=b$, $k=2$, exact probabilities and deterministic nearest rounding. Enumerate all four pairs. With reconstructed sums $\hat H,\hat J$, keep the output information $\hat H/(1+\psi\hat J)$ and set precision $Q=\hat J/(1+\psi\hat J)-g$. The initial correction is $g=\Delta_J 2^{-k}+\Delta_h^2$, using zero for the first term at exact probabilities. Cap it at half the public minimum output precision. With the original correction the cap binds only at the first tested width in each sweep. Write $m$ for the reported mean, $K$ for conditional mean KL, $G=P-\mathbb E Q$ and $B=\mathbb E[Q(\mu-m)]$. At response $\mu+s$ the conditional expected excess is
$$
K+G/(2P)+Bs-Gs^2/2.
$$
When $G>0$ take $s=B/G$. When $G<0$ or $G=0$ with nonzero $B$ the supremum is infinite. Otherwise the excess is constant. This test distinguishes expected loss at the measured response from expected loss at an adversarial fixed response.

At **12 bits per field**, each direction costs 25.07 bits per frame with a 16-byte header per 120 frames. The two directional reports per row give 9,568 cases per split. An infinite entry means an unbounded quadratic on some cases. There is no divergence on a finite observed label.

| Scheme | Unbounded cases, splits 1 / 2 | Mean worst expected excess, splits 1 / 2 | Mean measured excess, splits 1 / 2 |
|---|---:|---:|---:|
| Nearest | 4,791 / 4,832 | infinite | 3.901 / 5.835 |
| Exact probabilities | 0 / 0 | 3.700 / 3.556 | 3.700 / 3.556 |
| 12 random bits, no correction | 4,741 / 4,751 | infinite | 3.699 / 3.555 |
| 12 random bits, corrected | 0 / 0 | 392.17 / 369.07 | 5.850 / 5.194 |
| Two random bits, corrected | 0 / 0 | 2,265.76 / 2,245.56 | 5.303 / 3.945 |
| 12 random bits, smaller correction | 0 / 0 | 16.04 / 15.31 | 3.767 / 3.607 |

Excesses in the table are in millionths of a nat. Finer probability rounding can leave the sign of the quadratic wrong despite a tiny change in measured performance. The original correction removes that failure but is conservative. In a **post hoc** comparison with unchanged packets, $g=(\Delta_J+\Delta_h\sqrt{P_{\min}})2^{-b}$, with the same cap and public output lower bound $P_{\min}$, reduces the worst excess by approximately 24-fold at this width. The original corrected 12-random-bit scheme has empirical single-draw 99th percentiles .00724 and .00707 nats and maxima .04161 and .06206. The means do not control one execution.

**Numerical check.** Direct subtraction in the [first run](../../experiments/gaussian_routes/power/power.json) yielded 3 and 5 apparent failures across all widths with exact probabilities, at odds with concavity. With $e_J=\hat J-J$ use the identity
$$
G=g+\frac{\psi\mathbb E[e_J^2/(1+\psi\hat J)]-\mathbb E e_J}{(1+\psi J)^2}
$$
and the exact two-point rounding drift. The [repeat](../../experiments/gaussian_routes/stable/stable.json) also expands $B$ using independence of the two fields. The direct and expanded coefficients agree within $1.8\cdot10^{-14}$ in absolute value. The sign discrepancy disappears. The two calculations leave every measured-label score unchanged. Offline checks include a rational audit of the identity.

**Rate check.** Fit negative base-two log mean worst excess against bits per field. Over the original 11–16 bit window the corrected $k=b$ slopes are 2.0003 and 2.0003. For two coins per field the slopes are .516 and .491. Over the additional 19–24 bit window these last slopes increase to .985 and .989, consistent with a first-order precision decrement. For the separate one-shared-bit tree scheme of L.2 send $a$ coarse bits plus one half of the next $a$ bits per field, doubling the reconstructed contribution of that half. Use the quadratic correction $(R_J+R_h^2)2^{-2a}$ for the public spans $R_J,R_h$, with the same cap. The initial even widths $a=4,6,8,10$ give slopes 1.138 and 1.142. Adding $12,14,16$ gives 1.350 and 1.349 over the final six points, near $4/3$ per transmitted field bit. This tests the tree construction with two sites. It does not test necessity of the rate on this finite data distribution, network latency or the cycle advantage. Full grid values, including KL, MSE, single-execution quantiles and caps, are in the two records.

### 5.27 When do cycle packets save bits at matched risk?

**Question and controls.** [Study plan](../../experiments/gaussian_routes/EQUAL_RISK.md) · [Computation](../../experiments/gaussian_routes/equal.py) · [All results](../../experiments/gaussian_routes/equal/equal.json) · [Repricing and algebra](../../experiments/gaussian_routes/check_equal.py). Refit the seven SARCOS models of 5.23. Optimizer summaries and spans match on both splits. Hold the field bounds, site order, model and one shared hidden bit fixed. Use the explicit two-branch tree and ring of L.2, with even coarse widths $a=6,8,\ldots,48$. At each receiver subtract its own contribution to the linear reconstruction and replace it by its exact value. Combine the two field alphabets in each packet, with distinct carry space and one header per traversal. Minimize tree traffic over shapes as in 5.25. A star realizes the cheapest edge division at every width on this grid. We also price a path. For each method report the cheapest tested setting meeting the same limit on mean worst-label expected excess, averaging equally over receivers, records and torque targets within each split. This is a comparison of attainable operating points on a reused panel. It gives neither a validation-selected deployment rule nor a finite-sample converse.

**Errors without subtracting two almost equal predictions.** For a field with public span $R$, divide the exact binary input by $R$ in rational arithmetic before extracting the first $2a$ digits. Let $\eta=R2^{-2a}$. After truncation add half a fine step for every remote information contribution and subtract one fine step in total for precision. If $\xi_i$ are the fractional residues in fine steps, the receiver's mean errors are therefore
$$
 e_h=\eta_h\left(3-\sum_{i\ne j}\xi_{h,i}\right),\qquad
 e_J=-\eta_J\left(1+\sum_{i\ne j}\xi_{J,i}\right).
$$
For a given receiver put its own pair of integer fields to zero when calculating the remote error. In one field denote the high and low halves of its $a$-bit fine words by $Y_i^+,Y_i^-$. Write $T=2^{a/2}$. For each half use the role-A correction $A_j^\pm$ in L.2. The two branch errors are exactly the mean error plus or minus
$$
\eta\left[T\left(2A_j^+-\sum_iY_i^+\right)
-\left(2A_j^--\sum_iY_i^-\right)\right].
$$
For the tree take $A_j^\pm=\sum_iY_i^\pm$. A separate centered version subtracts from this amplitude its known expectation for independent uniform digit words, leaving the two-branch mean unchanged. This removes a predictable part of the branch difference without sending extra data. We enumerate both branches. In 5.26's scalar formula use $P=J$, $G=-e_J$, $B=(H/J)e_J-e_h$. Compute KL with a series for $x-\log(1+x)$ near zero. High-width loss is computed from the errors in the parameters. It would be misleading to claim that a binary64 subtraction of measured losses resolved these values.

**Communication and randomness.** The integer replay also tests the separate uniform construction L.4 [on 1,720 inputs](../../experiments/gaussian_routes/check_uniform.py), with 9,840 seed executions. It includes odd and even seed counts, coarse widths not divisible by the number of choices, and 1,496 inputs with nonzero truncation bias. The implementation checks the schedule and carries for every seed, the signed cancellations for each pair of choices, and the bounds $5n\delta$ for individual errors and $n\delta^2$ for mean bias at unrestricted radius. These are arithmetic tests. The torque runs below use L.2, which has simpler packets at fixed $M=2$.

**Results.** In both splits the pooled winners at each grid price have the same width. We break cost ties by the program's fixed order. The centered scheme attains the minima shown. The table gives bits per frame including one header of 16 bytes per traversal per block. Each entry is the first achievable price on the tested grid, listed as ring / best tree. The last column changes the protocol class by permitting independent private rounding and uses the fixed star of 5.23. A dash means its shorter grid did not reach the target.

| Target $2^{-k}$, exponent $k$ | 1 frame | 120 frames | 840 frames | Private, 840 |
|---:|---:|---:|---:|---:|
| 4 | 4464 / 1920 | 460.1 / 366.8 | 431.7 / 355.8 | 265.8 |
| 8 | 4520 / 2016 | 524.1 / 438.8 | 495.7 / 427.8 | 313.8 |
| 12 | 4672 / 2064 | 586.1 / 510.8 | 557.7 / 499.8 | 361.8 |
| 16 | 4696 / 2160 | 648.1 / 582.8 | 619.7 / 571.8 | 409.8 |
| 20 | 4712 / 2208 | 710.1 / 654.8 | 681.7 / 643.8 | 457.8 |
| 24 | 4768 / 2304 | 772.1 / 726.8 | 743.7 / 715.8 | 505.8 |
| 32 | 4944 / 2448 | 896.1 / 870.8 | 867.7 / 859.8 | — |
| 40 | 5016 / 2592 | 1020.1 / 1014.8 | 991.7 / 1003.8 | — |
| 48 | 5192 / 2736 | 1144.1 / 1158.8 | 1115.7 / 1147.8 | — |
| 56 | 5264 / 2880 | 1268.1 / 1302.8 | 1239.7 / 1291.8 | — |
| 64 | 5440 / 3024 | 1392.1 / 1446.8 | 1363.7 / 1435.8 | — |
| 72 | 5512 / 3168 | 1516.1 / 1590.8 | 1487.7 / 1579.8 | — |

With 840 frames the ring first beats the best tree at $k=40$, winning five individual targets in each split there and all seven at $k=64,72$. Against the path alone it already wins at $k=32$ (867.7 versus 873.8). At $k=12$ on the official split, centered ring and tree both use $a=12$ yet have respective mean worst losses .000200 and .0000458 and measured excesses .000184 and .0000299. Thus the tree has room to reduce its width.

**A stronger comparison.** Without centering either algorithm, the ring wins one threshold earlier, at $k=32$ for 840 frames. A further **post hoc** control removes some of the width-grid advantage. Evaluate every pair of width and centering choices in each family and interpolate whole blocks on a fixed public schedule, independent of the inputs. Costs and risks both average over blocks of inputs drawn from the same empirical distribution. Take the lower convex envelope at the prescribed mean risk. At 840 frames and $k=40$ the ring now costs 7.69 and 6.54 bits more on the two splits. At $k=48$ it saves 12.30 and 13.40 bits. At 120 frames the first saving moves to $k=56$. The single-frame ring always loses on this grid. Independent rounding wins every comparison it reaches. The ring's eventual saving is consistent with the rate law but requires extremely small absolute losses here.

## Certificate checks for Appendix H

These computational checks concern the cost law itself and have no prediction labels. The [unequal-distance protocol](../../experiments/gaussian_routes/STRETCH.md) fixes the families, seed and expected equalities. The [solver](../../experiments/gaussian_routes/stretch.py) saves a feasible hyperstar mixture and matching partition dual, an ordered chain with the stronger anchor constraints, and the minimum tree cost. The [rational verifier](../../experiments/gaussian_routes/check_stretch.py) regenerates the labeled cases, verifies both sides of the relaxation and computes the tree cost independently by merging components. In the third row every member has an advantage of exactly one over the cheapest terminal tree. Counts treat permutations as distinct and may overlap across rows.

| Family | Assignments | Equal bounds from the original ordered search | Strict improvement over a tree | Both |
|---|---:|---:|---:|---:|
| Three relays, each distance 1 or 2 | 512 | 375 | 50 | 18 |
| Three relays, shortest common root arms | 128 | 128 | 2 | 2 |
| Three relays, lengths tied by remote terminal | 27 | 27 | 27 | 27 |
| Four relays, all distinct triples as neighborhoods | 128 | 15 | 3 | 0 |

“Strict improvement” compares the fractional attainable reduction price with the integral tree price. The third column counts equality certificates found by searching anchored chains. A failure to certify says nothing about the existence of a better code. [All 795 records](../../experiments/gaussian_routes/stretch/stretch.json) include the unsuccessful anchored bounds.

The first search constrained all anchors to be the first neighbor in a common row order. It predates the more general proof. After its incomplete coverage we specified [a homogeneous test](../../experiments/gaussian_routes/CONE.md) and a [four-relay extension](../../experiments/gaussian_routes/FOUR.md). The stronger calculation in H.2 covers the 137 missed binary assignments and all 113 misses on four relays simultaneously, including arbitrary positive port distances. A floating-point optimizer proposes weights. [Verification](../../experiments/gaussian_routes/check_cone.py) regenerates the entire cone by a second method and uses integer and rational arithmetic. The 104 and 132 objectives count symmetry classes of inequalities. Neither is a sample size for statistical inference. In the larger calculation, 22 certificates came from the original solver. The remaining 70 used a sparse dual search. An early attempt to round large supports independently failed. Solving the equations on those supports exactly resolved this issue.

The subsequent analytic proof in H.1 supersedes both enumerations for actual protocol costs. It uses recovery of group sums. The separate computations prove a stronger routing property on these two skeletons without these additional variables. We [checked the analytic schedule](../../experiments/gaussian_routes/check_schedule.py) on small integer grids. For degrees 2 through 6 we used horizons 6, 6, 4, 3 and 2 respectively, all sorted exit times ending at the horizon, every labeled integer price increment from zero to the horizon and ordinary budgets of one and two grid steps. Filter by every subset constraint in (H2) in grid units. For each remaining case independently test block membership, exclusion of the anchor, total marks and every prefix in (H7). Of [105,938 admissible inputs](../../experiments/gaussian_routes/schedule/counts.txt), 63,052 used no trimming, 11,698 used trimming, and 31,188 used the second construction. All passed. An additional four-neighbor check reproduces the obstruction with two pairs. It requires 20 half-units of coverage with at most 18 available. These tests check the construction on a finite grid. The proof supplies the extension to arbitrary admissible prices.
