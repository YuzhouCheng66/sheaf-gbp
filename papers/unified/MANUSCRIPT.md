# Gaussian Belief Propagation under Communication Budgets

[Proofs](SUPPLEMENT.md) · [Experimental record](EXPERIMENTS.md) · [Reproduction](../../experiments/gaussian_routes/README.md)

## Abstract

When can rerouting Gaussian messages around a cycle reduce the total cost of a prediction? For a common latent state observed at every site, a tree is optimal to leading order both for deterministic protocols and for protocols with unlimited hidden randomness. With just one shared random bit a cycle strictly improves on every tree. We prove sharp costs for every fixed number of equally likely protocols under expected excess log loss against arbitrary outcomes chosen before randomization. Each execution must recover a coarse posterior, while the collection of possible executions determines a finer one. Opposite traversals reuse the coarse traffic to cancel errors across executions. More generally, the communication price depends on which likelihoods vary, which links carry them and which subspaces recipients observe. We derive these restrictions from regular interactive protocols and give digital converses for sparse precision changes, peak bandwidth and regional inference. Tests on torque and power data separate protection of a fixed forecast from accuracy on measured outcomes. Explicit packet accounting shows why short messages can erase the cycle advantage.

## 1. Which Gaussian message should cross a bottleneck?

Seven sites need a prediction. At each site the same Gaussian latent state receives a private likelihood. Suppose we can change the routes but must log at most one random bit to replay a prediction. Can adding one link save **total** traffic? If the links form a path and we close it into a ring, the answer depends on whether we use that bit.

| Leading total per Gaussian field on seven sites | Path | Ring |
|---|---:|---:|
| Deterministic | 24 | 24 |
| One shared bit | 18 | 15.5 |
| Unlimited hidden randomness | 12 | 12 |

The unit is $\tfrac12\log_2(1/D)$ bits for target excess log loss $D$ against outcomes fixed before randomization, under the full-dimensional compact model of Sections 2–3. The numbers describe minima over all fixed-schedule protocols, including ones that output non-Gaussian densities. The middle row cannot be obtained by interpolating two optimal tree algorithms. The ring lets two deterministic protocols carry complementary information whose unwanted terms cancel in expectation.

Three choices explain the rest of the paper. Gaussian belief propagation (GBP) eliminates local factors and identifies which statistics must travel. Rewiring chooses paths on the available links, without changing the probability model. In Sheaf GBP a restriction map specifies the part of a statistic visible across an interface. When two three-dimensional regions interact in one direction, a mean and a variance can replace nine Gaussian fields on their bridge. This can leave prediction error nearly unchanged until routes inside each region also change. Theorem D identifies the two bottlenecks.

Ordinary vector GBP supplied with identical maps and schedules ties this construction. The distinctive role of the sheaf is in the converse. Even if no restrictions or routes are prescribed, the transcript of a regular exact protocol forces an agreement problem whose minimum restriction dimension bounds the required communication. Theorems A–C price that information in real coordinates and in bits. Theorem E then asks how precisely to transmit it if the label law can change. Even a perfect protocol can transmit a poor forecast. Our reference is always the full-information predictor.

**What changes with sparse precision updates?** Four sites can change their precision. One of them, the root, talks to all three relays. Each other active site talks to a different pair of relays. No single relay reaches all three remote sites. A tree uses two relays in its precision reduction. Coding across two coordinates uses the equivalent of one and a half.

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

[Appendix G](SUPPLEMENT.md#g-digital-communication-on-sparse-graphs) proves the upper bound using even mixing coefficients and sending the least significant bit first. For the converse, two-cut duplication alone misses costs already on an alternating six-cycle. We instead remove subsets of transcripts, recovering different group sums at different resolutions. The required weights come from a dual chain of partitions. Restoring the missing messages level by level bounds the entropy cost of every resolution without charging for the same information twice. This permits arbitrary relay degrees, direct active edges and no common root. [Appendix E](SUPPLEMENT.md#e-additional-digital-converses) also treats certain subdivisions with adjacent inactive sites.

**Theorem B, continued (adjacent relays).** Start with any connected bipartite graph of active terminals and inactive relays. Replace every incidence by a connected two-port network with disjoint inactive interior sites. The same minimum $K_\beta a+O(1)$ holds on the physical graph if each relay has at most three neighbors in the starting graph. Higher degrees are also allowed at any relay incident to a globally shortest connection. Distances may differ, cycles are allowed and no common root is required.

[Appendix H](SUPPLEMENT.md#h-adjacent-relays) chooses a representative cut through each connection. A submodular inequality lets different relays omit different blocks of terminals when bounding information. At degree three at most one neighboring block can contain several terminals. As blocks split we change which one is omitted, charging the excess to the longer paths. A four-neighbor example defeats this schedule but yields to a decomposition at a cut vertex. For two skeletons a stronger calculation, which dispenses with the auxiliary variables representing group sums, produces a fractional multicast meeting both individual and total rank budgets. The cost theorem also composes at articulation sites and allows direct unit links between terminals after contracting their components. We conjecture $K_\beta$ on all connected graphs.

**Every connected graph.** Let $K_0=2(n-1)r+(n+k-2)t$ be the cost coefficient when active sites form a connected subgraph. Even with arbitrary adjacent relays, the minimum $R_*$ satisfies
$$
\left(K_0+\tfrac14(K_\beta-K_0)\right)a-O(1)
\le R_*\le K_\beta a+O(1).
$$
This bounds the extra cost of separating the active sites themselves. [Appendix H.5](SUPPLEMENT.md#h5-a-universal-lower-bound-on-the-excess-cost) separates fine partitions, where we can supply the relay traffic as side information, from coarse partitions, where distance layers force distinct recoverable cuts.

To interpret a sharp coefficient, invert the rate formula. The smallest achievable expected score at $F$ bits is $\Theta(2^{-2F/K_\beta})$ on these graphs. At high accuracy a small difference in total communication can therefore become a large ratio of errors, even when both errors are negligible. For a fixed-width digital explanation of how this lower bound resists nonlinear encoding, [Appendix B](SUPPLEMENT.md#b-digital-inference-and-prediction) first isolates the duplicated information at each relay and passes to expected loss by conditioning on lattice remainders.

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

The same bit costs apply when a site must answer an unknown quantile request on a uniformly random projection. The requested quantile level is uniform on $(0,1)$. Even a policy returning only a scalar under asymmetric absolute loss must pay for both moments. On central quantile levels, excess risk bounds squared error in the answer. Orthogonality in the level separates the projected mean from the standard deviation. For a distributional answer, the integrated loss is proportional to the standard multivariate energy score. [Appendix J.3](SUPPLEMENT.md#j3-quantile-requests-and-the-energy-score) proves both statements.

[Appendices J.1–J.2](SUPPLEMENT.md#j1-a-restriction-fitted-to-one-receiver) derive two linear restrictions given public covariance and receiver side information. Conditional canonical correlation minimizes expected KL among real linear views at fixed rank. A decision-weighted update decreases or preserves the model regret. Neither guarantee orders finite-word empirical scores.

### 3.5 The price of protecting a forecast against label shift

A small posterior KL need not improve a prediction on actual labels. Can the communication protocol itself limit the damage from compressing a fixed predictor? Let $p_i$ be its full-information Gaussian density and $q_i$ the reported density. At each input and site protect against any response fixed before the packet randomization. Our loss is
$$
R_\infty=\mathbb E_x\frac1n\sum_i
\sup_y\mathbb E_\omega\log\frac{p_i(y\mid x)}{q_i(y\mid x,\omega)}.
$$
The label can depend on all inputs. The seed $\omega$ is independent of inputs. The schedule and packet lengths are fixed. We can also restrict the adversary to conditional laws $Q$ within $\mathrm{KL}(Q\Vert p_i)\le\rho$, taking the supremum of the expected log ratio. At $\rho=0$ this recovers the original posterior KL.

**Theorem E (robust log loss).** In the compact models of B–D let $C$ be the graph price for uniform moment accuracy, so ordinary posterior KL costs $(C/2)\log_2(1/D)+O(1)$. For unrestricted labels the minimum cost for $R_\infty\le D$ is
$$
\begin{aligned}
\text{deterministic}\quad & C\log_2(1/D)+O(1),\\
\text{randomized}\quad & (C/2)\log_2(1/D)+O(1).
\end{aligned}
$$
This holds even allowing arbitrary positive report densities. On classes with only upper and lower graph prices use each bound separately. For $0\le\rho\le1$ the deterministic cost is
$$
 C\log_2\max\{D^{-1/2},\sqrt\rho/D\}+O(1),
$$
and the randomized cost is unchanged. Thus for $\rho\le D$ the leading costs coincide. For any fixed positive radius randomization halves the leading cost. If the adversary observes the report before choosing the label law, the deterministic cost applies to both.

The graph price can be $K_\beta$, $d/\lambda$, or the maximum of the regional and bridge terms in D. The result separates how much information must cross a cut from the precision needed in each field. A deterministic promise for all labels forces total variation error of order $D$. With hidden packet randomization the converse requires only order $\sqrt D$. Unbiased rounding cancels the first-order term in log loss. After nonlinear Gaussian elimination a small local decrease of precision controls the remaining bias even on unbounded labels. [Appendix K](SUPPLEMENT.md#k-protecting-log-loss-without-trusting-the-label-law) proves the estimates. The protection is in expectation over the packet coins. A single draw can incur a large loss, and even the uncompressed predictor can be inaccurate.

### 3.6 Why one random bit changes the best graph

**Finite-randomness form of Theorem E.** In the all-active compact common-state model let $a=\tfrac12\log_2(1/D)$ and $d=r+r(r+1)/2$. Allow a single hidden uniform choice among $M\ge2$ deterministic protocols, with a common public schedule, no other randomness and $M$ fixed. For $R_\infty\le D$ and $n\ge3$, the least **total** cost on a graph with a Hamiltonian cycle and on a tree is respectively
$$
\begin{aligned}
R_{\rm cycle}&=[2(n-1)+n/M]da+O(1),\\
R_{\rm tree}&=2(n-1)(1+1/M)da+O(1).
\end{aligned}
$$
Thus every finite $M\ge2$ saves $(n-2)da/M$ to leading order by closing a path. At $M=1$ the deterministic formula of Section 3.5 applies. With growing pre-shared randomness, $\log_2\log_2(1/D)+O(1)$ fair bits are necessary and sufficient to reach the unlimited-randomness price within bounded additive cost on any connected graph.

**Reason.** Consider the $M$ possible executions on the same input. Each must recover the common sums to error of order $\sqrt D$ on average. Yet the arithmetic average of the output densities dominates their geometric mean, hence dominates the target times the exponential of minus the conditional worst excess. Its mean total variation error is of order $D$. Across all executions together we must therefore recover the fine digits as well. Counting the common coarse information only once in the joint transcript, and accounting for the two endpoints of each packet, forces $[2(q-1)+q/M]da-O(1)$ bits across every partition into $q$ blocks. Singletons give the first bound. Two blocks at every tree edge give the second.

The cycle meets the first price by rotating digits through two opposite traversals and $M-2$ ordinary sums. One traversal introduces an unwanted prefix of coarse digits into each receiver's estimate of the fine sum. The opposite traversal cancels it **across choices**, without a second execution on the network. [Appendix L](SUPPLEMENT.md#l-when-a-cycle-beats-every-tree-in-total-traffic) gives the individual packets, the proof, and the change in refinement depth for intermediate shift radii. A Hamiltonian cycle suffices. We do not claim it is necessary.

## 4. Relationship to earlier results

The role of the sheaf is specific. Vertex potentials in the converse are test vectors for precision perturbations. They are not the physical state estimates. Equality of their restrictions detects which communication transcripts can identify all changes to the precision. The minimum restriction dimension certifies a lower bound on the actual inference task, and the orientation argument converts this geometric statement to a routing problem. This is stronger than relabeling an already chosen Gaussian factor as a sheaf. There is no separation from ordinary vector GBP implementing identical coded messages.

[Derivative communication bounds](https://publications.csail.mit.edu/lcs/pubs/pdf/MIT-LCS-TM-102.pdf) and [Gaussian fusion with private sensor information](https://www.mit.edu/~jnt/Papers/J053-94-luo-fusion.pdf) motivate linearization and the specification of a private-input model. [Distributed junction trees](https://ai.stanford.edu/~paskin/pubs/PaskinGuestrinMcFadden2005.pdf) already implement exact distributed inference. [Network coding sheaves](https://www2.math.upenn.edu/~jucurry/papers/sca.pdf#page=130) and [cellular sheaf agreement](https://jakobhansen.org/publications/spectralsheaves.pdf) are established constructions.

The relation between Steiner trees and the bidirected relaxation for [undirected multicast with coding](https://iqua.ece.toronto.edu/papers/zp-transit.pdf) is known. So are [minimum-cost coded multicast](https://sites.rutgers.edu/desmond-lun/wp-content/uploads/sites/884/2022/09/isita2004.pdf) and [linear network reversal for sum networks](https://arxiv.org/abs/0906.0695). [Network computation cut bounds](https://arxiv.org/abs/0912.2820) also relate function recovery to the underlying graph. These facts inform the **upper** bound. A multicast starts with a known value at one source. Here different sites hold different likelihoods, every site needs the resulting sum, and the protocol can mix its reduction, distribution and vector contributions. A converse for a single designated collecting root would not exclude this interaction. Appendices A.1–A.2 derive the necessary multicast cost from such a protocol. For homogeneous inputs, [Zhou and Sun](https://arxiv.org/pdf/2602.22482) use directional parallel capacities, exact finite-field sums and a computation rate. Their achievability program time shares reduction and broadcast trees. Our partition converse matches that program on symmetric networks. [Chen, Tu and Yang](https://arxiv.org/abs/2611.21190) determine the exact completion time for linear coding on a directed ring. Appendix D explains which parts of the converse extend to nonlinear finite-alphabet messages. The sparse Gaussian task has different source sets for its two fields. Theorem A counts their joint bidirectional loads, while Theorem C takes separate symmetric directional budgets in the all-active case.

[Blink](https://proceedings.mlsys.org/paper_files/paper/2020/hash/cd3a9a55f7f3723133fa4a13628cdf03-Abstract.html) packs spanning trees for distributed learning. [ForestColl, Section 5](https://www.usenix.org/system/files/nsdi26-zhao-liangyu.pdf) constructs high-throughput collectives, including schedules composed of reduce-scatter and all-gather. We take tree packing as an established routing method. Our all-active contribution is a converse for arbitrary interactive messages and its transfer to posterior risk. With sparse updates even the payloads required on different links change. The comparison in Theorem A permits independent optimal tree sharing for every field.

The certificate test uses [Yeung's framework for linear information inequalities](https://doi.org/10.1109/18.641556), symmetry reduction of the type used in [Tian's caching bounds](https://doi.org/10.3390/e20080603), and the [double description method](https://doi.org/10.1007/3-540-61576-8_77). What allows finite checks here is the reduction from arbitrary two-port networks to a single set of representative edge transcripts and then to a homogeneous price cone on the skeleton.

[Su and El Gamal](https://arxiv.org/abs/0901.4134) developed distributed lossy averaging with a network rate-distortion criterion. [Yang, Grover and Kar](https://arxiv.org/abs/1601.06224) analyze information dissipation in lossy linear computation on trees. Our digital model fixes the graph and dimension and takes the high-accuracy limit for a single posterior. The all-site output is invertible to two sums with different source sets. The extra cost on a relay graph is forced by the overlap between two cut transcripts, including when arbitrarily nonlinear compression is allowed. The exponent does not require an explicit Gaussian implementation by the competing protocols.

## 5. Predictions and controls

The [experimental record](EXPERIMENTS.md) retains the case definitions, unselected budgets, stronger controls and links to data. Application bytes, aggregate coordinates, directed load and measured time answer different questions. Link budgets below are long-run per-frame values on public schedules. Routing graphs were assigned in the signal replays.

### 5.1 Total traffic

In Section 1 the coded protocol uses 99 real coordinates and the best tree uses 102. With one binary64 frame the coded protocol spends more after headers, 8,256 versus 8,064 bits. With 32 frames and 16-bit fixed-point sources it spends fewer bytes, 7,121 versus 7,180. On seven MPI ranks across two hosts, coding minimizes the busiest logical link's traffic in 24 comparisons. Native Allreduce, free to ignore the logical graph, wins all latency comparisons.

Only three of 117 small graphs show a strict reduction in total coordinates. Among 2,700 geometric gateway layouts, the average additional saving over a tree is .047%. The larger 15-site example of Appendix A.5 gives coefficients 833 and 868 in Theorem B. At the specified 16,000 bits per frame, expected KL is $8.17\cdot10^{-12}$ versus $1.26\cdot10^{-11}$ for the implemented tree and $1.08\cdot10^{-11}$ for a tree reference with free headers and optimistic cut sizes. At 10,000 bits the optimistic tree wins. These finite-rate controls use specific source quantizers.

### 5.2 Peak traffic

Among the 117 graphs, 90 improve in peak load over a fixed tree. Only six improve over unrestricted sharing of separate spanning and Steiner trees. On a SARCOS replay with simulated observations and all sites active, Theorem C favors packing several trees. At 48 bits per direction on the cycle with nearest and next-nearest links, posterior KL falls from .151706 to .000334 while reconstruction MSE falls from .272111 to .270062. This costs 168 instead of 72 bytes per frame. At 72 total bytes the fixed tree wins, with KL .151706 against .190971. Repricing 1,183 available SARCOS trees and 384 Multiple Features trees for actual cut sizes still favors packing in all 32 peak comparisons and fixed trees in all eight aggregate comparisons with width mixing. These are correlated replays. The aggregate and cut-size controls followed the peak experiment.

### 5.3 Do restrictions and rewiring need each other?

The [prospective test](../../experiments/gaussian_routes/BRIDGE.md) uses 5,376 synthetic likelihood frames in two regions of seven and six sites. Both states have dimension three. Bandwidth is symmetric and the bridge rank varies. We fit the slope of negative base-two log posterior KL against directed peak bits over nine budgets from 54 to 126, without headers. With a fixed path inside each region the coefficient is nine. With packing it is $27/7$ in one region and $15/4$ in the other. The bridge costs nine full coordinates, or two, five or nine after restriction. Theorem D predicts the slope by dividing two by the largest cost.

| Bridge rank | Fixed full | Fixed restricted | Packed full | Packed restricted | Predicted joint |
|---:|---:|---:|---:|---:|---:|
| 1 | .2228 | .2228 | .2223 | .5181 | .5185 |
| 2 | .2224 | .2224 | .2223 | .4095 | .4000 |
| 3 | .2224 | .2224 | .2222 | .2222 | .2222 |

The rank-two fit on the last five budgets is .4009. At full rank the implementations agree for a fixed route. Across routes the constant can still change. No latency prediction follows from this slope.

**Instrument noise.** [Studies 5.19–5.21](EXPERIMENTS.md#519-continuous-instrument-reliability-on-measured-inputs) perturb actual SARCOS kinematics by simulated noise of continuously varying private covariance. The initial rank-two joint slope is .0012. Eight fields exceed the uniform code range at the 90-bit operating point. Removing clipping at unchanged resolution restores the slope but violates the rate cap. A wider range and a fixed-length compander both recover the predicted transition. [Appendix I.1](SUPPLEMENT.md#i1-fixed-length-messages-for-unbounded-sensor-readings) proves the block rate for unbounded information vectors with finite fourth moments.

With companding, the measured rank-two slopes for fixed full, fixed restricted, rotating full and rotating restricted messages are .222, .222, .223 and .344. To reach latent KL $10^{-6}$ on the official split, restricting the rotating protocol lowers the first successful peak cap from 126 to 90 bits and total traffic from 2,454 to 1,742 bits. Fixed restricted messages spend only 1,533 total bits at a higher peak of 135. These are grid comparisons. The last six caps give a slope of $12/35$ for twice the minimum integer width, accounting for most of the excess above $1/3$. At 90 bits on the rotating restricted route, companding reduces KL by factors of 5.10 and 15.86 against a [matched wide uniform grid](EXPERIMENTS.md#522-matching-the-range-and-the-aggregation-rule) without clipping. Torque energy and MSE worsen slightly on both splits. [Appendix J.4](SUPPLEMENT.md#j4-when-a-fidelity-gain-transfers-to-real-decisions) separates model gain and calibration error along the changed forecast. Three of four incremental restriction comparisons on the original noisy inputs have opposite predicted and observed signs.

**When prediction alone suffices.** We withheld seven SARCOS torques and fit two coupled probabilistic PCA models. At a 24-bit peak cap with masks and headers, moving from fixed stars and full messages to rotating stars and a rank-two restriction reduces official test MSE from .47771 to .45684. Rotation alone reaches .45802. Projection improves posterior KL by 29.7% under rotation but its MSE advantage disappears on a file-order split. At matched aggregate caps fixed full messages win. A distributed ridge predictor added after the first comparison scores .32081 at 188.13 total bits versus 379.73 for the combined policy. A supervised readout on the communicated mean and local features only reaches .38154 with KL-selected widths. [Studies 5.13–5.14](EXPERIMENTS.md#513-a-measured-prediction-task-with-charged-masks) explain the observation masks and validation grids.

### 5.4 What if the task is revealed after communication?

After the scalar result we changed the output and the model. Each joint now faces a private threshold decision about its region. We fit a full joint Gaussian on the same training coordinates. Separate ridge fits for each set of available measurements recover its conditional means exactly at a suitable penalty. We hold this model fixed across messages. The score is Brier loss on measured events, equivalent up to scale and offset to negative realized utility. Model regret need not equal this loss.

At a 24-bit peak cap, the official score falls from .123435 on a fixed star with full corrections to .088395 on rotating stars. A canonical rank-three view then reaches .078788, spending 374.33 versus 371.33 total bits. At 240 total bits the fixed route wins over rotation. With every packet matched, allowing each original coordinate its own width recovers most of the apparent projection benefit. The original subset, canonical and decision-weighted views score .078736, .078547 and .078282. In file order the original subset wins. [Studies 5.15–5.17](EXPERIMENTS.md#515-private-decisions-after-communication) report the model change, widths and paired checks.

**Post-communication forecasts.** [Study 5.18](EXPERIMENTS.md#518-post-communication-distributional-forecasting) replays the same widths with seven MPI ranks on two hosts. On the official split the multivariate energy score falls from .770 to .594 to .547 in the same comparison. Ordinary coordinates with tuned widths reach .546. Rotation allows six rather than two bits per broadcast coordinate. The fixed route would need 37.07 peak bits to match it. Holding widths fixed leaves all predictions unchanged. Rotation raises aggregate traffic from 236 to 371 bits per frame with full corrections and median time from 1.13 to 1.36 ms per 120 frames on separated hosts. Unrestricted Allgather wins at .527 and .18 ms. The physical network did not impose the logical bandwidth cap.

### 5.5 Protecting the prediction on a measured response

[Studies 5.23–5.24](EXPERIMENTS.md#523-preserving-a-learned-forecast-on-measured-labels) use all measured SARCOS kinematics, without artificial noise. A publicly chosen torque is the scalar Gaussian state of interest. Each joint computes learned information and precision fields. All seven sites obtain a forecast using integer GBP sums. We average seven target-specific experiments. The fitted full-precision negative log loss is −.0393 on the official test and .7050 in file order. Ridge with the same bounded mean features obtains .0669 and .5997. The predictor itself has no consistent advantage.

Theorem E instead predicts the cost of preserving that predictor. We evaluate random rounding by exact convolution over precision sums and the first two information moments. For every measured response its expected loss increase agrees with nominal KL to within $2.2\cdot10^{-14}$. Deterministic nearest rounding wins at 12 bits on the official measured labels, .000057 versus .000070 nats excess. Its excess against a conditional law within KL radius .01 is .000972. Random rounding still costs .000070. The .01 radius is a sensitivity test, not an estimate of the conditional label law.

| Slope of negative log-base-two excess per source bit | Official | File order |
|---|---:|---:|
| Nearest, nominal distribution | 2.001 | 2.001 |
| Nearest, radius $2^{-b}$ at width $b$ | 1.537 | 1.538 |
| Nearest, fixed radius .01 | 1.005 | 1.006 |
| Deterministic normalized maximum likelihood, worst label | .998 | .998 |
| Unbiased, worst label before rounding | 2.000 | 2.000 |

The deterministic density uses the same nearest packets and minimizes regret over a rectangle enclosing the possible uncompressed forecasts. With seven rotating stars the first tested peak budget achieving mean worst-label excess .001 is 11.73 bits in the official split and 12.30 in file order. Randomization uses 8.30 in both, reducing aggregate traffic from 493 or 517 to 349 bits per frame. A fixed randomized star needs 28.15 peak but only 338 aggregate bits. These are charged packet sizes. The comparisons reuse the two panels and fit the last six source widths. They do not test the continuous-input lower bound or show a reduction in measured latency.

### 5.6 Finite randomness and finite packets

[Study 5.25](EXPERIMENTS.md#525-messages-on-a-cycle-with-one-shared-bit) replays every random choice on 6,784 integer inputs. At seven sites and one shared bit the cycle construction uses 589 payload bits per scalar at 32 coarse bits, versus 612 for the best tree with the specified paired integer format. A 16-byte header per traversal changes the comparison to 4,712 versus 2,160 bits for one frame and 74,648 versus 74,976 for a block of 120. These are equal widths. The theory orders matched risk asymptotically, and the packet counts need not order risk at finite widths.

[Study 5.26](EXPERIMENTS.md#526-nonlinear-prediction-and-finite-random-bits) assigns measured inputs from the UCI Combined Cycle Power Plant data to two sites and predicts electrical output through a nonlinear Gaussian readout. At 12 bits per field, rounding each packet probability with 12 fair bits makes worst-label expected excess unbounded on 4,741 and 4,751 of 9,568 receiver cases in two splits. A small output precision decrease fixes every such case. The empirical decay slopes are 2.000 and 2.000 per field bit. A separate tree protocol with just one shared bit gives slopes 1.350 and 1.349 over its extended range, close to the predicted $4/3$. The original precision correction can worsen measured-label loss. Ridge on the expanded features predicts better than the full Gaussian model on both splits. This is a test of the sensitivity of compression on a second dataset.

## 6. Limits

Choose the output before optimizing the routes. If the application needs one scalar, computing a posterior for every recipient can waste communication and fit the wrong prediction model. When the posterior itself matters, compare the pressure on regional links and on the receiving subspace. Which constraint binds predicts whether either intervention can change the high-accuracy exponent. A strict asymptotic inequality alone is insufficient reason to implement a code.

Our converses assume public fixed schedules, exact regular computation or fixed-length digital messages, and the observability conditions of Section 2. Means alone, private side information, singular input distributions and adaptive schedules can change the answer. An exact digital converse on arbitrary graphs with adjacent relays, the full directional capacity region, single-frame real scheduling on general cyclic supports and regional graphs with loops remain open. Randomization protects expected excess log loss for a label chosen without seeing the realized report. It does not guarantee a small loss in every execution. The [earlier studies](EXTENSIONS.md) consider narrower requests and non-Gaussian approximation errors separately.
