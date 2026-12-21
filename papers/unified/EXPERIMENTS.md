# Experimental record · Evidence and failure modes

[Paper](MANUSCRIPT.md) · [Proofs](SUPPLEMENT.md) · [Reproduction](../../experiments/gaussian_routes/README.md)

These study numbers are retained for comparison with the design documents. The main text reports the subset testing the four theoretical predictions.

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
