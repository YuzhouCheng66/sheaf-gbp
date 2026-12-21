# Gaussian Belief Propagation under Communication Budgets

[Proofs](SUPPLEMENT.md) · [Experimental record](EXPERIMENTS.md) · [Reproduction](../../experiments/gaussian_routes/README.md)

## Abstract

When distributed sensors change both their readings and their reliabilities, what can the communication graph tell us about achievable posterior accuracy? For a shared Gaussian latent state we extract a graph sheaf from the transcript of any locally Lipschitz interactive protocol. Its restrictions certify an exact region of amortized link loads. When sites with fixed precision are nonadjacent, the same bidirected cut relaxation determines the high-accuracy posterior KL exponent even for arbitrary fixed-length digital messages. A fractional deletion argument recovers aggregate evidence at several resolutions without double counting. With separate bandwidths on symmetric links and all sites updating, the answer instead depends on fractional tree packing. For different posteriors in regions joined by bridges we identify when routing and low-rank Gaussian messages must change together. The bit laws also govern decision regret when a private threshold query is revealed only after communication. A controlled rank sweep reproduces the predicted transition. In a measured torque task the combination improves posterior fidelity and modestly improves prediction relative to a fixed tree, while a predictor tailored to torque alone uses fewer bits and predicts more accurately. With private decisions after communication, a tuned subset of ordinary coordinates recovers most of the gain from a learned projection.

## 1. Which Gaussian message should cross a bottleneck?

Two groups of sensors each estimate a three-dimensional state. A single link connects the groups. How much of one posterior must cross the link to update the other? If only one direction of each state couples to its neighbor, a mean and a variance suffice. Sending these two numbers instead of nine can leave the error exponent unchanged. The same can happen when one opens more routes within each group. We predict when doing both improves the exponent and when neither can help.

A need for the posterior can arise without ever requesting a distribution. A site might later receive any of several risk-sensitive queries. Section 3.4 gives a finite query set for which reliable decisions require the same communication to leading order.

This example separates three operations. Gaussian belief propagation (GBP) eliminates local factors. Rewiring chooses which available links carry the resulting statistics, without changing the probabilistic model. A restriction map specifies the part of a message visible across an interface. In our formulation of Sheaf GBP the maps can depend on the receiver, and signed intermediate packets are allowed. Ordinary vector GBP supplied with identical maps and schedules ties it. The contribution of the sheaf is a converse. Even when no restrictions or routes are prescribed, the transcript of a regular exact protocol forces an agreement problem whose smallest solution prices the communication.

**A seven-site example.** Four sites can change their precision. One of them, the root, talks to all three relays. Each other active site talks to a different pair of relays. No single relay reaches all three remote sites. A tree uses two relays in its precision reduction. Coding across two coordinates uses the equivalent of one and a half.

Write the nonroot precision contributions in two coordinates as $a,b,c$. One relay receives $a_1$ and $b_1-b_2$, the second receives $a_2$ and $c_2-c_1$, and the third receives $b_2$ and $c_1$. Each sends its sum to the root. Adding the third result to each of the first two recovers $a+b+c$. The root adds its own update and sends the answer down a tree. This costs nine scalars up and twelve down. Every single tree needs at least twenty-two. A full symmetric precision of latent dimension three contains three such pairs. Including information vectors gives 99 versus 102 scalars.

## 2. Statistical model and cost

Let $G=(V,E)$ be a connected undirected graph of $n\ge2$ sites. Conditional on $z\sim N(0,I_r)$, the local states $x_i\sim N(U_i z,H_i)$ are independent. The public matrices $H_i$ are positive definite and $U_i$ have full column rank $r$. At site $i$ the local log likelihood, up to a constant, is
$$
h_i^\top x_i-\tfrac12 x_i^\top(P_i+\Delta_i)x_i.
$$
The information vectors $h_i$ vary privately and freely. The baseline precisions $P_i\succ0$ are public. A nonempty public set $S$ of $k$ sites has independently varying private increments $\Delta_i$ from open subsets of the positive definite cone. Elsewhere $\Delta_i=0$. The task requires the posterior mean and **full local covariance** at each site, for every input. We also consider the equivalent aggregate task where each site asks for the two latent moments directly.

Protocols are deterministic. Messages are real vectors sent along physical edges point to point under a fixed finite public schedule. Each transmitted coordinate costs one, including repeated transmissions on the same link. Sites can interact, preprocess public information and compute arbitrarily using locally Lipschitz maps on neighborhoods of reachable states. No data-dependent timing signal is allowed. Write $C_B$ for the minimum total across $B$ frames on the same public model with independently variable inputs, allowing coding across frames. A tree protocol uses a single spanning tree of $G$ in both directions. Neither the unit prices nor the regularity assumption model arbitrary digital networks.

### 2.1 Gaussian elimination exposes two different communication tasks

Set $D_i=(H_i^{-1}+P_i+\Delta_i)^{-1}$, $A_i=D_iH_i^{-1}U_i$ and
$$
J_i=U_i^\top(H_i^{-1}-H_i^{-1}D_iH_i^{-1})U_i,\qquad b_i=A_i^\top h_i .
$$
The factor-to-latent message is proportional to $\exp(b_i^\top z-z^\top J_i z/2)$. Write $J_i^0$ for its public zero-update precision and $X_i=\mathrm{svec}(J_i-J_i^0)$, a vector of $t=r(r+1)/2$ symmetric coordinates. Thus $X_i=0$ off $S$. If $M$ and $\mu$ are the latent posterior covariance and mean, then
$$
M^{-1}=I_r+\sum_i J_i,\qquad M^{-1}\mu=\sum_i b_i.
$$
Conditional on $z$ and the observations, the local mean is $D_ih_i+A_i z$ and covariance $D_i$. Local posterior moments are consequently $D_ih_i+A_i\mu$ and $D_i+A_i M A_i^\top$. Since $A_i$ has full column rank, either output specification recovers
$$
Y=\left(\sum_{i\in V}b_i,\ \sum_{i\in S} X_i\right)
$$
using a smooth local inverse. Means alone need not suffice.

Conversely the private contributions contain independent open coordinate boxes. The differential of $J_i$ with respect to a precision perturbation $L$ is $A_i^\top L A_i$, onto the symmetric matrices. Choose a local section by an invertible minor. After choosing the precision, use a smooth right inverse of $A_i^\top$ to vary $b_i$ independently. A lower bound for summation on the product of these sections therefore applies to the Gaussian task. An algorithm for summation solves the task by the displayed formulas.

The communication problem below also makes sense for arbitrary block width $t\ge1$ whenever these sections and inverses exist. A directed coded packet can be a signed linear combination of natural parameters. Only the reassembled likelihood has to define a Gaussian. This generalization of the message interface is essential. Ordinary vector GBP supplied with the same linear encoding and routing has exactly the same cost.

## 3. How the communication budget determines the best protocol

### 3.1 Extracting restrictions from an arbitrary protocol

Let $s(G,S)$ be the smallest number of edges of a connected subgraph containing $S$. Replace each undirected edge by two possible arcs. Fix a root $o\in S$. Define
$$
\beta_t=\min_{x\in\mathbb Z_{\ge0}^{\overrightarrow E}}\ \sum_e x_e
\quad\text{subject to}\quad
\sum_{e\in\delta^-(U)}x_e\ge t
\quad(U\subseteq V\setminus\{o\},\ U\cap S\ne\varnothing).
$$
Here $\delta^-(U)$ denotes arcs entering $U$. Let $\beta$ be the optimum with nonnegative real capacities and right hand side one. With integral capacities, repeated copies of an arc are permitted. The fractional optimum is computable by a polynomial-size flow formulation, using a separate unit flow from the root to each other terminal subject to the *same* arc capacities. The flows do not add across terminals.

Give each vertex the stalk $\mathbb R^t$. On a physical link $uv$ choose zero or more scalar restrictions, each using the same functional $c^\top$ at both endpoints. They form a graph sheaf with coboundary rows $c^\top(z_u-z_v)$. Let $\rho_t$ be the least number of rows for which every global section, that is every vector of vertex potentials with zero coboundary, has a common value on $S$. Relay potentials need not agree. Stacking parallel rows gives an equivalent vector edge stalk.

Charge the sum of both directions on each physical link. Let $P_{\mathrm{ST}}$ be the convex hull of spanning tree incidence vectors, and let $P_{\mathrm{MC}}$ be the undirected projection of the fractional arc system at unit demand. The projection adds opposite capacities. Denote by $\mathcal L$ the closure of per-frame load budgets under which arbitrarily long batches can be served, with unused capacity permitted.

**Theorem A (link loads and sheaf dimension).** The exact region and every nonnegative link-price objective are
$$
\begin{aligned}
\mathcal L&=(2r+t)P_{\mathrm{ST}}+tP_{\mathrm{MC}}+\mathbb R_{\ge0}^{E},\\
\min_{\ell\in\mathcal L} w^\top\ell
&=(2r+t)\,\mathrm{MST}(w)+t\,\beta(w).
\end{aligned}
$$
Here $\mathrm{MST}(w)$ is the minimum spanning tree cost, and $\beta(w)$ is the fractional arc optimum at prices $w$. In one frame the weighted lower bound is $(2r+t)\mathrm{MST}(w)+\beta_t(w)$, where $\beta_t(w)$ uses integer capacities. These are bidirectional prices and loads. Direction-specific capacities or timing constraints may give different optima.

In particular,
$$
\begin{aligned}
C_{1,\mathrm{tree}}&=2(n-1)r+(n-1+s(G,S))t,\\
\rho_t&=\beta_t,\\
C_1&\ge 2(n-1)r+(n-1)t+\rho_t,\\
\lim_{B\to\infty} C_B/B&=2(n-1)r+(n-1+\beta)t.
\end{aligned}
$$
The one-frame lower bound is attained if an optimal integral arc system is acyclic. We make no claim of one-frame attainment for a cyclic arc system. In particular, a tree is optimal for unit-cost total traffic even against amortized coding exactly when $s(G,S)=\beta$. If $S$ is connected in the physical network, both equal $k-1$. For one active site each is zero. If $S$ is empty, the precision channel can be omitted entirely.

A protocol can mix vector and precision, change direction midway and distribute the solve among many nodes. Bounding each phase of a chosen algorithm would leave open whether a joint protocol can be cheaper. [Appendix A](SUPPLEMENT.md#a-from-an-interactive-protocol-to-a-sheaf) proves the following three steps.

1. **Extract independent transmissions.** Linearize at a common differentiability point of the composite messages. Causality survives even when local maps fail to be differentiable at their intermediate inputs. Restrict message rows to perturbations with zero total. Matroid union extracts $r+t$ spanning trees and a disjoint basis for the endpoint differences of these rows.
2. **Identify what the basis enforces.** Expanding the target sum in that basis produces restrictions acting on test potentials. A determinant expansion separates $r$ more spanning trees from constraints forcing the precision potentials to agree on $S$. A second determinant argument orients these constraints so that every terminal cut receives at least $t$ copies. Conversely a static linear multicast supplies exactly such constraints. A static certificate alone supplies no causal order.
3. **Attain the rate.** Reverse a linear multicast to collect the precision sums. Use ordinary trees for both vector passes and the precision broadcast. On a cyclic support, a layered graph and a bounded pipeline overhead give the amortized statement. A one-frame code suffices whenever the scalar dependencies of an optimal multicast are acyclic, including some cases with cycles in the physical graph.

### 3.2 The price of a posterior

We now consider arbitrary deterministic digital encoders. No continuity is required. For each target accuracy the schedule and all bit lengths are fixed publicly. Count each bit once per recipient. Take compact Gaussian input ranges containing a product of closed coordinate boxes from Section 2 with nonempty interiors.

Suppose the distribution of the contributions $(b_i,X_i)$ has compact support and a density bounded below by a positive constant on one product box of full dimension. For local predictions assume the local Gaussian inputs are fixed smooth functions of these coordinates on that box, as on the sections of Section 2. For example one can draw the contributions on those sections with a positive continuous density. For the latent-output version take the contributions themselves as the protocol inputs. We exclude auxiliary private side information about other sites.

Let $\mathsf{P}_i$ be the exact Gaussian posterior and $\widehat{\mathsf{P}}_i$ the reported Gaussian. Define
$$
D=\frac1n\sum_i \mathbb E\,\mathrm{KL}(\mathsf{P}_i\Vert\widehat{\mathsf{P}}_i).
$$
This is the expected excess negative log score for a draw from the target posterior. It measures fidelity to that posterior, even if the data model is misspecified. Assume compact valid Gaussian input ranges with uniformly positive definite conditional and posterior covariances.

The same graph quantity can govern the number of real coordinates in a long batch and the number of bits for one increasingly accurate posterior. Put $K_\beta=(2r+t)(n-1)+t\beta$. Call a site inactive if it has no private precision change. It still contributes a private information vector.

**Theorem B (sparse digital costs).** On every connected graph there is a causal protocol using at most $K_\beta a+O(1)$ bits, where $a=\log_2(1/\varepsilon)$ for uniform error $\varepsilon$ in the moments or $a=\tfrac12\log_2(1/D)$ for the expected score above. If no two inactive sites are adjacent, the minimum equals $K_\beta a+O(1)$. For the best fixed tree on any graph replace $\beta$ by $s(G,S)$. In the sharp class coding improves the leading total-bit cost exactly when the same integrality gap that governs real coordinates is strict.

[Appendix G](SUPPLEMENT.md#g-digital-communication-on-sparse-graphs) proves the upper bound using even mixing coefficients and sending the least significant bit first. For the converse, two-cut duplication alone misses costs already on an alternating six-cycle. We instead remove subsets of transcripts, recovering different group sums at different resolutions. The required weights come from a dual chain of partitions. Restoring the missing messages level by level bounds the entropy cost of every resolution without charging for the same information twice. This permits arbitrary relay degrees, direct active edges and no common root. [Appendix E](SUPPLEMENT.md#e-additional-digital-converses) also treats certain subdivisions with adjacent inactive sites. The formula also holds if every edge of a bipartite active-to-relay graph is replaced by its own two-terminal network with the same shortest distance, including networks with cycles. See [Appendix H](SUPPLEMENT.md#h-adjacent-relays) for this extension and exact certificates on 76 further graphs. We conjecture the coefficient $K_\beta$ on all connected graphs.

To interpret the coefficient, invert the rate formula. The smallest achievable expected score at $F$ bits is $\Theta(2^{-2F/K_\beta})$ on these graphs. At high accuracy a small difference in total communication can therefore become a large ratio of errors, even when both errors are negligible. For a fixed-width digital explanation of how this lower bound resists nonlinear encoding, [Appendix B](SUPPLEMENT.md#b-digital-inference-and-prediction) first isolates the duplicated information at each relay and passes to expected loss by conditioning on lattice remainders.

### 3.3 All sites active and bandwidth limited

Total cost and peak bandwidth can lead to opposite decisions. Suppose the two directions of every edge have separate equal capacities $b_e$ in bits. For a vertex partition $\mathcal P$, let $E(\mathcal P)$ be its crossing links and put
$$
\lambda=\min_{|\mathcal P|\ge2}
\frac{\sum_{e\in E(\mathcal P)} b_e}{|\mathcal P|-1}.
$$
This is the maximum fractional spanning tree packing. Write $d=r+t$. When $S=V$, a single spanning tree already minimizes total traffic. The next result describes the entire high-accuracy bottleneck problem in this case.

**Theorem C (all-active bandwidth).** Under the distributional assumptions of Theorem B, the least budget for the maximum ratio of directed bits to corresponding capacity for expected posterior KL at most $D$ is
$$
F_*(D)=\frac{d}{2\lambda}\log_2(1/D)+O(1).
$$
It holds on every connected graph with symmetric positive capacities. For a single fixed tree the same formula uses its smallest edge capacity instead of $\lambda$. Thus even when the total number of coordinates cannot improve, the error exponent at unit link capacities can increase by a factor of $n/2$ on a complete graph. This is a bandwidth budget with free local storage and no deadline.

[Appendix D](SUPPLEMENT.md#d-symmetric-bandwidth-and-the-all-active-case) derives the result using the same incident-transcript entropy argument as Theorem B applied after contracting a partition. It also treats exact finite-field All-Reduce in the synchronous model of [Zhou and Sun](https://arxiv.org/abs/2602.22482). In that setting the optimal symmetric-link rate in symbols per network use is exactly $\lambda$ (Proposition D1). For the unit bidirectional triangle this gives $3/2$, the lower endpoint of the interval in their Section 4. Passing from that problem to Gaussian loss requires the lattice conditioning, local inverses and expected-error control of Appendix B.

The direction of the traffic matters. For all-active inference on a one-way ring with arbitrary positive arc capacities $c_i$, replace $\lambda$ by
$$
\min\left\{\frac{\sum_i c_i}{2(n-1)},\
\min_{\varnothing\ne M\ \mathrm{matching}}\frac{\sum_{i\in M}c_i}{2|M|-1}\right\}.
$$
A matching contains no incident pair of arcs. At capacities $(1,2,1,2)$ the total and individual tests give one, but the opposite low-capacity arcs force $2/3$. Appendix D.2 proves this by accounting for information duplicated at the receiving ends of a matching.

### 3.4 Different posteriors in different regions

A shared latent sum is only one case. Consider a tree of regions. Each region $c$ has its own latent state $z_c$ of dimension $r_c$, a nonempty active set, its own connected physical graph $G_c$ with at least two sites, and private likelihood contributions as in Section 2. The joint Gaussian prior has a public positive definite precision. Its only off-diagonal blocks are $J^0_{cd}=B_{ce}B_{de}^\top$ along region edges $e=cd$, with both matrices of full column rank $s_e$. A single physical bridge joins the two corresponding active gateways on each such edge. Each site needs just its own region's marginal posterior, or its own local moments. Write $d(u)=u+u(u+1)/2$.

**Theorem D (regional inference).** The amortized real load region is the Cartesian product of the regions of Theorem A and the bridge intervals $[2d(s_e),\infty)$. When all sites are active, under the joint version of Theorem B, the minimum peak budget with symmetric directional capacities is
$$
F_*(D)=\tfrac12\log_2(1/D)
\max\left\{\max_c d(r_c)/\lambda_c,\ \max_e d(s_e)/b_e\right\}+O(1),
$$
where $\lambda_c$ uses only links inside $G_c$. Thus regional rewiring and a low-rank restriction can be complementary. Improving just one may leave the same bottleneck.

Let $(g,K)$ be the information vector and precision of the sending region after incorporating every neighboring branch except the recipient. Send
$$
m=B_{ce}^\top K^{-1}g,\qquad W=B_{ce}^\top K^{-1}B_{ce}.
$$
Schur elimination changes the recipient's natural parameters by $(-B_{de}m,-B_{de}WB_{de}^\top)$. This is a restriction to the subspace visible at the other end. The receiver can implement it with ordinary low-rank GBP.

One upward collection per region suffices. On the return pass a gateway subtracts its own saved contribution to recover the cavity needed for its child. Conversely, fixing all inputs outside a region lets each gateway simulate its entire exterior branch. For a bridge, fixing all but one sending likelihood leaves an open set of exactly $d(s_e)$ identifiable parameters. [Appendix I](SUPPLEMENT.md#i-regional-inference) proves simultaneous attainment and necessity.

**Do these bit costs require asking a site to reconstruct a posterior?** Suppose it takes one binary action after communication. Only then does it learn a private direction $a$, threshold $b$, and cost $c$. Acceptance earns $\mathbf 1\{a^\top Z>b\}-c$ for its latent or local state $Z$, declining earns zero. Choose coordinate axes and normalized pairwise sums, two thresholds $\pm b_0$ with $b_0>0$, and independent uniform cost on $[0,1]$. Conditional on the evidence, $Z$ follows the stipulated Gaussian posterior. The queries are independent of the evidence and state, with fixed positive mass on every direction and threshold pair independent of the accuracy target.

**Decision corollary.** In the expected-loss statements of Theorems B–D, replace KL by expected regret relative to the Bayes decision with all data. The leading bit coefficients are unchanged, even allowing arbitrary randomized final decisions.

For an event of probability $p$, any policy accepting on a fraction $u$ of costs has regret at least $(u-p)^2/2$. A cutoff at $u$ attains equality. The two probabilities along each direction determine its mean and variance, and polarization then recovers all covariances. On the stipulated compact sets both transformations are Lipschitz. Thus useful decisions alone force the lower bound. A single zero threshold would lose scale. [Appendix J](SUPPLEMENT.md#j-decisions-after-communication) proves the reduction and gives a conditional Gaussian projection for a receiver with side information.

**Designing a view for a finite budget.** For a receiver with local readings $X_R$, let $B$ map the remote innovation $X_S-E[X_S\mid X_R]$ to the posterior mean correction. Let $C$ be the innovation covariance and $V$ the full posterior covariance. Given these public model parameters, take the leading left singular vectors $U$ of $V^{-1/2}BC^{1/2}$ and send $U^\top V^{-1/2} B X_S$. The receiver subtracts its local prediction. This conditional canonical correlation view minimizes expected KL among real linear messages of the same rank. Each query's contribution to decision regret is instead an increasing concave function of its lost explained variance. Reweighting the directions by the current slopes and solving a weighted low-rank approximation can only decrease model regret. [Appendix J.2](SUPPLEMENT.md#j2-choosing-the-restriction-for-a-decision) derives the weights. Neither conclusion orders finite-word empirical scores.

## 4. Relationship to earlier results

The role of the sheaf is specific. Vertex potentials in the converse are test vectors for precision perturbations. They are not the physical state estimates. Equality of their restrictions detects which communication transcripts can identify all changes to the precision. The minimum restriction dimension certifies a lower bound on the actual inference task, and the orientation argument converts this geometric statement to a routing problem. This is stronger than relabeling an already chosen Gaussian factor as a sheaf. There is no separation from ordinary vector GBP implementing identical coded messages.

[Derivative communication bounds](https://publications.csail.mit.edu/lcs/pubs/pdf/MIT-LCS-TM-102.pdf) and [Gaussian fusion with private sensor information](https://www.mit.edu/~jnt/Papers/J053-94-luo-fusion.pdf) motivate linearization and the specification of a private-input model. [Distributed junction trees](https://ai.stanford.edu/~paskin/pubs/PaskinGuestrinMcFadden2005.pdf) already implement exact distributed inference. [Network coding sheaves](https://www2.math.upenn.edu/~jucurry/papers/sca.pdf#page=130) and [cellular sheaf agreement](https://jakobhansen.org/publications/spectralsheaves.pdf) are established constructions.

The relation between Steiner trees and the bidirected relaxation for [undirected multicast with coding](https://iqua.ece.toronto.edu/papers/zp-transit.pdf) is known. So are [minimum-cost coded multicast](https://sites.rutgers.edu/desmond-lun/wp-content/uploads/sites/884/2022/09/isita2004.pdf) and [linear network reversal for sum networks](https://arxiv.org/abs/0906.0695). [Network computation cut bounds](https://arxiv.org/abs/0912.2820) also relate function recovery to the underlying graph. These facts inform the **upper** bound. A multicast starts with a known value at one source. Here different sites hold different likelihoods, every site needs the resulting sum, and the protocol can mix its reduction, distribution and vector contributions. A converse for a single designated collecting root would not exclude this interaction. Appendices A.1–A.2 derive the necessary multicast cost from such a protocol. For homogeneous inputs, [Zhou and Sun](https://arxiv.org/pdf/2602.22482) use directional parallel capacities, exact finite-field sums and a computation rate. Their achievability program time shares reduction and broadcast trees. Our partition converse matches that program on symmetric networks. [Chen, Tu and Yang](https://arxiv.org/abs/2611.21190) determine the exact completion time for linear coding on a directed ring. Appendix D explains which parts of the converse extend to nonlinear finite-alphabet messages. The sparse Gaussian task has different source sets for its two fields. Theorem A counts their joint bidirectional loads, while Theorem C takes separate symmetric directional budgets in the all-active case.

[Blink](https://proceedings.mlsys.org/paper_files/paper/2020/hash/cd3a9a55f7f3723133fa4a13628cdf03-Abstract.html) packs spanning trees for distributed learning. [ForestColl, Section 5](https://www.usenix.org/system/files/nsdi26-zhao-liangyu.pdf) constructs high-throughput collectives, including schedules composed of reduce-scatter and all-gather. We take tree packing as an established routing method. Our all-active contribution is a converse for arbitrary interactive messages and its transfer to posterior risk. With sparse updates even the payloads required on different links change. The comparison in Theorem A permits independent optimal tree sharing for every field.

[Su and El Gamal](https://arxiv.org/abs/0901.4134) developed distributed lossy averaging with a network rate-distortion criterion. [Yang, Grover and Kar](https://arxiv.org/abs/1601.06224) analyze information dissipation in lossy linear computation on trees. Our digital model fixes the graph and dimension and takes the high-accuracy limit for a single posterior. The all-site output is invertible to two sums with different source sets. The extra cost on a relay graph is forced by the overlap between two cut transcripts, including when arbitrarily nonlinear compression is allowed. The exponent does not require an explicit Gaussian implementation by the competing protocols.

## 5. Predictions and controls

The [experimental record](EXPERIMENTS.md) retains the case definitions, unselected budgets, stronger controls and links to data. Application bytes, aggregate coordinates, directed load and measured time answer different questions. Link budgets below are long-run per-frame values on public schedules. Routing graphs were assigned in the signal replays.

### 5.1 Can coding beat even an optimal route?

In the opening example, 99 versus 102 real coordinates becomes 8,256 versus 8,064 bits at binary64 after headers in the one-frame replay. A 32-frame fixed-point implementation reverses this comparison, using 7,121 versus 7,180 bytes at 16-bit source precision. All five single-frame fixed-point cases lose to a tree. In a seven-worker implementation on two physical hosts, a coded design has the lowest peak logical-link bytes across all 24 comparisons. Native MPI Allreduce, free to ignore the logical graph, wins all latency comparisons. At dimension 16 and 2,048 frames, one measured placement takes 23.56 ms with coding, 23.77 ms on a compressed tree and 19.91 ms with the native collective.

Theorem A predicts where it is worth testing a code. Only three of 117 small graphs allow a strict reduction in total coordinates. At unit link budgets 90 improve in peak load over a fixed tree, but only six improve over unrestricted sharing of separate spanning and Steiner trees. Across 2,700 random gateway layouts the mean additional total saving over the best tree is .047%. A universal relay removes the opening example's coding advantage.

### 5.2 Does the sparse-update coefficient predict an accuracy gain?

The 15-site incidence graph of Appendix A.5 has a larger gap. At latent dimension seven Theorem B gives coefficients 833 and 868 for the code and the best tree. We compared quantized posterior recovery under a total budget, including 16-byte headers for the implementation. An optimistic tree reference also gets free headers and a favorable cut bound. At the prespecified 16,000 bits per frame, expected KL is $8.17\cdot10^{-12}$ with coding, $1.26\cdot10^{-11}$ with the implemented tree and $1.08\cdot10^{-11}$ with the optimistic reference. At 10,000 bits the optimistic tree wins. The high-rate improvement is real but small in absolute loss. The reference uses the specified quantized source sums. It does not optimize over all lossy protocols at finite rate.

### 5.3 What changes if the busiest link sets the budget?

For a rank-three fit to SARCOS with simulated observations, all sites update. Theorem C favors packing several trees on the cycle with nearest and next-nearest links. At 48 bits per direction on the official test split, posterior KL falls from .151706 to .000334, reconstruction MSE from .272111 to .270062. This costs 168 instead of 72 bytes per frame. Holding aggregate traffic to 72 bytes reverses the KL result, .151706 versus .190971. An independent pricing check enumerates all 1,183 available seven-site trees and all 384 six-site trees for Multiple Features. Encoding actual cut sizes still favors packing in all 32 peak comparisons and fixed trees in all eight aggregate comparisons with width mixing. These are correlated replays. The aggregate control and cut-size audit followed the peak experiment.

### 5.4 Do restrictions and rewiring need each other?

The [prospective test](../../experiments/gaussian_routes/BRIDGE.md) uses 5,376 synthetic likelihood frames in two regions of seven and six sites. Both states have dimension three. Bandwidth is symmetric and the bridge rank varies. We fit the slope of negative base-two log posterior KL against directed peak bits over nine budgets from 54 to 126, without headers. With a fixed path inside each region the coefficient is nine. With packing it is $27/7$ in one region and $15/4$ in the other. The bridge costs nine full coordinates, or two, five or nine after restriction. Theorem D predicts the slope by dividing two by the largest cost.

| Bridge rank | Fixed full | Fixed restricted | Packed full | Packed restricted | Predicted joint |
|---:|---:|---:|---:|---:|---:|
| 1 | .2228 | .2228 | .2223 | .5181 | .5185 |
| 2 | .2224 | .2224 | .2223 | .4095 | .4000 |
| 3 | .2224 | .2224 | .2222 | .2222 | .2222 |

The rank-two fit on the last five budgets is .4009. At full rank the implementations agree for a fixed route. Across routes the constant can still change. No latency prediction follows from this slope.

**Held-out torque.** In a [separate SARCOS test](../../experiments/gaussian_routes/FIELD_BRIDGE.md), all seven torques are withheld from inference. The two regions use probabilistic PCA coupled by canonical correlation. Random sensor modes omit at most one kinematic coordinate per joint. We charge mode masks, rounding and 16-byte headers. The finite mask set lets sites reconstruct precisions exactly, outside Theorem D's continuous model. On the official split validation selects rank two. At the prespecified 24-bit directional cap, choose three widths by validation torque MSE from 4,913 triples per policy.

| Prediction protocol | Peak bits | Total bits | Posterior KL | Torque MSE |
|---|---:|---:|---:|---:|
| Fixed stars, full bridge | 22.07 | 255.80 | .18650 | .47771 |
| Fixed stars, restricted | 22.07 | 255.80 | .18204 | .47683 |
| Rotating stars, full bridge | 23.47 | 394.53 | .01372 | .45802 |
| Rotating stars, restricted | 23.47 | 379.73 | .00965 | .45684 |
| Local ridge | 0 | 0 | — | .63443 |
| Distributed ridge, prediction only | 22.13 | 188.13 | — | .32081 |

Rotation explains most of the improvement within GBP. Adding projection to rotation reduces posterior KL by 29.7% and uses 3.8% fewer aggregate bits, with a 0.26% MSE reduction on this split. Width selection is part of the intervention. At the two matched aggregate caps, fixed full beats rotating restricted in MSE. On the file-order split validation prefers independent regions, or rank three if coupling is mandatory. The projection gain disappears.

We added output-specific distributed ridge after seeing that sending raw measurements failed under the primary cap. It sends cross-region partial predictions and a scalar correction to each joint. Centralized ridge obtains .31908. Even training a local supervised readout on the communicated GBP mean and local features only brings rotating restricted GBP to .38154, using KL-selected widths. The posterior requirement changes which designs are competitive.

### 5.5 What if the task is revealed after communication?

After the scalar result we specified a [different output](../../experiments/gaussian_routes/DECISIONS.md) using the same measured torques. Each joint faces a private threshold decision about its region after messages stop. Average over all axes and pairwise sums with thresholds $\pm.5$ and integrate the uniform cost. On measured labels the difference in utility equals minus half the difference in Brier score. The fitted Gaussian may be misspecified, so this score is distinct from the model regret of Section 3.4.

We now use a full joint Gaussian fit, changing both the task and the predictor. The unquantized test Brier scores are .07582 for this model and .09573 for mask-additive ridge. Fitting a separate ridge on the available columns for every mask reproduces the Gaussian conditional mean exactly at a suitable penalty. That model advantage cannot be credited to the restriction. We therefore hold the fitted Gaussian fixed in all remaining comparisons.

| Official test at 24 peak bits | Fixed stars | Rotating stars |
|---|---:|---:|
| Full correction | .123435 | .088395 |
| Validation-selected canonical view | .116370 | .078788 |

With rotation the full correction uses 371.33 aggregate bits and the selected view 374.33. A full-rank canonical change of basis alone reaches .082919. The rank-three view spends four bits per coordinate instead of three. By 36 peak bits the unrotated full message wins. Under a 240-bit aggregate cap the fixed view wins over rotation, .08377 versus .11027.

**Matching every packet.** Give both bridge directions exactly twelve bits for values. Allow every subset of the original correction coordinates with arbitrary positive integer widths summing to twelve and use conditional regression to recover the other coordinates. This control reaches .078736. Allowing unequal widths for the canonical and decision-weighted maps gives .078547 and .078282. In file order the native control wins, .081797 versus .082538 and .081902. These splits overlap. Despite a drop in fitted decision regret, the measured gain from rotating the basis is small and unstable. [Studies 5.15–5.17](EXPERIMENTS.md#515-private-decisions-after-communication) report the scoring rule, setup times, rank selection and paired block checks.

## 6. Limits

Choose the output before optimizing the routes. If the application needs one scalar, computing a posterior for every recipient can waste communication and fit the wrong prediction model. When the posterior itself matters, compare the pressure on regional links and on the receiving subspace. Which constraint binds predicts whether either intervention can change the high-accuracy exponent. A strict asymptotic inequality alone is insufficient reason to implement a code.

Our converses assume public fixed schedules, exact regular computation or fixed-length digital messages, and the observability conditions of Section 2. Means alone, private side information, singular input distributions and adaptive schedules can change the answer. An exact digital converse on arbitrary graphs with adjacent relays, the full directional capacity region, single-frame real scheduling on general cyclic supports and regional graphs with loops remain open. The [earlier studies](EXTENSIONS.md) consider narrower requests and non-Gaussian approximation errors separately.
