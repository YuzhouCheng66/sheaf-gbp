# Gaussian Belief Propagation under Communication Budgets

**When do cycles improve posterior predictions?** · Research manuscript · [Technical supplement](SUPPLEMENT.md) · [Experiments](../../experiments/gaussian_routes/README.md)

## Abstract

When several sites need a posterior distribution, reducing total traffic and relieving the busiest communication link can lead to opposite designs. We study Gaussian belief propagation with a shared latent variable and privately changing sensor reliabilities. For interactive locally Lipschitz protocols we determine the full amortized region of bidirectional loads by extracting spanning trees and sheaf restrictions from the transcript. For arbitrary fixed-length digital messages we derive high-accuracy limits on expected posterior KL. All-active networks admit an exact bandwidth law on every connected graph with symmetric capacities. On networks without adjacent passive relays, the same bidirected cut relaxation determines real traffic and the digital error exponent. A chain of partitions controls how often precision information must cross overlapping cuts. A regional extension predicts when low-rank bridge messages and route changes must be used together to improve the exponent. On measured signals with simulated observations, distributing tree traffic lowers posterior KL at fixed link capacity but loses at matched total bytes. In 2,700 random gateway layouts the extra benefit of coding over an optimal tree averages just 0.047% in leading cost. The theory identifies when simple routing is sufficient and which budget a more elaborate code can improve.

## 1. What changes when a Gaussian message takes a different route?

When a Gaussian model is distributed across multiple sensors, every site may need the latest mean and covariance. A site can change its reading and its reliability. Both updates matter to a downstream predictor. The statistical model determines how to combine them. The physical network determines which combinations can reach the predictor before a communication budget runs out.

Two decisions that sound similar have different answers.

* **Should we spread Gaussian messages over several trees?** On a seven-site measured-signal replay, spreading traffic over a cycle and its next-nearest links lowers posterior KL from .152 to .000334 at the same 48-bit per-link budget. The method spends 168 instead of 72 total bytes per frame. Holding total bytes fixed reverses the ordering. When all sites change reliability, we derive the exact high-accuracy exponent for either constraint.
* **Can coding improve on optimally chosen trees?** Suppose four sites change reliability. Link one of them to three relays and each other active site to a different pair of relays. No relay alone can collect all three remote updates. A tree uses two. A linear code uses the equivalent of one and a half per precision coordinate.

Write the nonroot precision contributions in two coordinates as $a,b,c$. One relay receives $a_1$ and $b_1-b_2$, the second receives $a_2$ and $c_2-c_1$, and the third receives $b_2$ and $c_1$. Each sends its sum to the root. Adding the third result to each of the first two recovers $a+b+c$. The root adds its own update and sends the answer down a tree. This costs nine scalars up and twelve down. Every single tree needs at least twenty-two. A full symmetric precision of latent dimension three contains three such pairs. Including information vectors gives 99 versus 102 scalars.

Gaussian belief propagation (GBP) supplies the local elimination. Rewiring chooses the routes of the resulting sufficient statistics while preserving the statistical factors. A sheaf specifies which linear combinations agree across each link. The surprising direction is the converse. Even an interactive protocol that mixes statistics through nonlinear locally Lipschitz messages must contain a sheaf with enough restrictions. The digital converse then replaces differentiability with entropy and asks what a fixed number of bits can tell us about an entire posterior.

Two regions with different posteriors illustrate how these decisions interact. If a bridge sees only a rank-one projection of a three-dimensional latent state, sending two numbers on it can suffice. Regional routing must also keep up. Section 5.12 tests the transition as the bridge rank increases.

The distinctions matter in interpreting gains. Ordinary vector GBP using identical maps and schedules ties the proposed protocol. A change of route with no communication constraint leaves exact predictions unchanged. The [archived extensions](EXTENSIONS.md) discuss observation selection, alternative covariance requests and the effects of a Gaussian approximation to a nonlinear model.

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

## 3. A criterion for replacing a tree

Let $s(G,S)$ be the smallest number of edges of a connected subgraph containing $S$. Replace each undirected edge by two possible arcs. Fix a root $o\in S$. Define
$$
\beta_t=\min_{x\in\mathbb Z_{\ge0}^{\overrightarrow E}}\ \sum_e x_e
\quad\text{subject to}\quad
\sum_{e\in\delta^-(U)}x_e\ge t
\quad(U\subseteq V\setminus\{o\},\ U\cap S\ne\varnothing).
$$
Here $\delta^-(U)$ denotes arcs entering $U$. Let $\beta$ be the optimum with nonnegative real capacities and right hand side one. With integral capacities, repeated copies of an arc are permitted. The fractional optimum is computable by a polynomial-size flow formulation, using a separate unit flow from the root to each other terminal subject to the *same* arc capacities. The flows do not add across terminals.

Give each vertex the stalk $\mathbb R^t$. On a physical link $uv$ choose zero or more scalar restrictions, each using the same functional $c^\top$ at both endpoints. They form a graph sheaf with coboundary rows $c^\top(z_u-z_v)$. Let $\rho_t$ be the least number of rows for which every global section, that is every vector of vertex potentials with zero coboundary, has a common value on $S$. Relay potentials need not agree. Stacking parallel rows gives an equivalent vector edge stalk.

**Theorem 1 (exact and amortized communication).** For the model in Section 2,
$$
\begin{aligned}
C_{1,\mathrm{tree}}&=2(n-1)r+(n-1+s(G,S))t,\\
\rho_t&=\beta_t,\\
C_1&\ge 2(n-1)r+(n-1)t+\rho_t,\\
\lim_{B\to\infty} C_B/B&=2(n-1)r+(n-1+\beta)t.
\end{aligned}
$$
The one-frame lower bound is attained if an optimal integral arc system is acyclic. We make no claim of one-frame attainment for a cyclic arc system. In particular, a tree is optimal for unit-cost total traffic even against amortized coding exactly when $s(G,S)=\beta$. If $S$ is connected in the physical network, both equal $k-1$. For one active site each is zero. If $S$ is empty, the precision channel can be omitted entirely.

**Tree formula.** For either direction of an edge let $A$ be the component on the sending side. Fix the opposite inputs. The incoming transcript determines the partial sum on $A$, since the opposite side can simulate all its own actions given that transcript. The open sections give a continuous injection of dimension $r+t\mathbf1_{A\cap S\ne\varnothing}$ into the transcript. Invariance of domain gives this lower bound. Two-pass aggregation transmits exactly these coordinates, omitting cached public terms. Each edge contributes $2r+t$ and charges a second $t$ if both components contain updates. The latter edges form the terminal hull. A minimum Steiner tree extends to a spanning tree without enlarging this hull. The same reasoning multiplies the tree cost by $B$ for independent frames.

### 3.1 Why a converse is needed

A protocol can mix vector and precision, change direction midway and distribute the solve among many nodes. Bounding each phase of a chosen algorithm would leave open whether a joint protocol can be cheaper. [Appendix A](SUPPLEMENT.md#a-from-an-interactive-protocol-to-a-sheaf) proves the following three steps.

1. **Extract independent transmissions.** Linearize at a common differentiability point of the composite messages. Causality survives even when local maps fail to be differentiable at their intermediate inputs. Restrict message rows to perturbations with zero total. Matroid union extracts $r+t$ spanning trees and a disjoint basis for the endpoint differences of these rows.
2. **Identify what the basis enforces.** Expanding the target sum in that basis produces restrictions acting on test potentials. A determinant expansion separates $r$ more spanning trees from constraints forcing the precision potentials to agree on $S$. A second determinant argument orients these constraints so that every terminal cut receives at least $t$ copies. Conversely a static linear multicast supplies exactly such constraints. A static certificate alone supplies no causal order.
3. **Attain the rate.** Reverse a linear multicast to collect the precision sums. Use ordinary trees for both vector passes and the precision broadcast. On a cyclic support, a layered graph and a bounded pipeline overhead give the amortized statement. A one-frame code suffices whenever the scalar dependencies of an optimal multicast are acyclic, including some cases with cycles in the physical graph.

The proof works on the actual labeled copies of the protocol's transmissions. This gives an edge-by-edge result.

### 3.2 Link prices and peak load

The proof yields a stronger statement than a count of scalars. Charge the sum of both directions on each physical link. Let $P_{\mathrm{ST}}$ be the convex hull of spanning tree incidence vectors, and let $P_{\mathrm{MC}}$ be the undirected projection of the fractional arc system at unit demand. The projection adds opposite capacities. Denote by $\mathcal L$ the closure of per-frame load budgets under which arbitrarily long batches can be served, with unused capacity permitted.

**Theorem 2 (load region).** The exact region and every nonnegative link-price objective are
$$
\begin{aligned}
\mathcal L&=(2r+t)P_{\mathrm{ST}}+tP_{\mathrm{MC}}+\mathbb R_{\ge0}^{E},\\
\min_{\ell\in\mathcal L} w^\top\ell
&=(2r+t)\,\mathrm{MST}(w)+t\,\beta(w).
\end{aligned}
$$
Here $\mathrm{MST}(w)$ is the minimum spanning tree cost, and $\beta(w)$ is the fractional arc optimum at prices $w$. In one frame the weighted lower bound is $(2r+t)\mathrm{MST}(w)+\beta_t(w)$, where $\beta_t(w)$ uses integer capacities. These are bidirectional prices and loads. Direction-specific capacities or timing constraints may give different optima.

**Proof.** For any $B$ the packing and determinant arguments of Appendices A.1–A.2 extract $B(2r+t)$ spanning trees plus a directed cut certificate of demand $Bt$ from distinct actual scalar copies. Dividing by $B$ gives necessity link by link. For sufficiency take a rational feasible pair in the two polyhedra and clear a common denominator $Q$ in the tree weights and arc capacities. Partition the $Q(2r+t)$ trees into $Qr$ for vector collection to the root, $Qr$ for vector distribution and $Qt$ for precision distribution. Different coordinates and different phases may use different trees. Run the time-expanded transposed multicast of Appendix A.3 on the precision portion with demand $Qt$ per group. In $B$ frames padding the last group and flushing the pipeline add at most a constant number of scalar copies per link at fixed $Q$. Taking closures gives sufficiency for real points. Minimizing a linear form yields the weighted equality. $\square$

With positive link capacities $c_e$, the peak normalized load satisfies
$$
\min_{\ell\in\mathcal L}\max_e \ell_e/c_e
=\max_{w\ge0,\ c^\top w\le 1}
\{(2r+t)\,\mathrm{MST}(w)+t\beta(w)\}.
$$
This is linear programming duality applied to the inequalities $\ell_e\le \alpha c_e$. Tree columns can be priced by minimum spanning trees. The multicast polyhedron admits the polynomial flow formulation above. The formula measures a bandwidth requirement and does not include ordering delays. At unit prices Theorem 1 recovers total traffic. At nonuniform prices a single tree must jointly serve distribution and precision collection, so one cannot replace it automatically by independent minimizing trees.

**How much can coding add to routing?** A strong uncoded baseline splits the first $2r+t$ units over arbitrary spanning trees and the last $t$ over arbitrary Steiner trees connecting $S$. It need not pick the same tree for any two coordinates. Write $s(w)$ for the least Steiner cost. At prices $w$ this baseline has cost $A\,\mathrm{MST}(w)+t s(w)$, where $A=2r+t$. Let $\alpha_{\rm share}$ and $\alpha_{\rm code}$ be the two optimal peak loads. Then
$$
\sup_{c>0}\frac{\alpha_{\rm share}(c)}{\alpha_{\rm code}(c)}
=\sup_{w\ge0:\ \mathrm{MST}(w)>0}
\frac{A\,\mathrm{MST}(w)+t s(w)}{A\,\mathrm{MST}(w)+t\beta(w)}.
$$
The peak dual gives the upper bound pointwise. For the reverse direction choose a coded load $\ell$ minimizing cost at $w$ and take $c=\ell+\delta\mathbf1$. The coded peak is at most one, and the shared peak is at least its minimum weighted cost divided by $w^\top c$. Let $\delta\downarrow0$. Weights with zero spanning cost charge neither design. This adapts the [multicast comparison of Agarwal and Charikar](https://doi.org/10.1109/ITW.2004.1405308) to mixed Gaussian messages.

With any valid bidirected cut integrality bound $s(w)\le g\beta(w)$, the maximum fractional saving over this baseline, for total cost or peak, is at most
$$
\frac{t}{2r+2t}\left(1-\frac1g\right).
$$
Indeed $s(w)\le\mathrm{MST}(w)$. The [bound $g=1.9988$ of Byrka, Grandoni and Traub](https://arxiv.org/abs/2407.19905) already puts this below one quarter. This ceiling does not compare to a fixed tree with an overloaded edge. The count or bandwidth gain need not be large to change the *exponent* of a prediction error under a fixed bit budget.

For a heterogeneous example take the seven-site network in Section 1 with $r=3$. Give six links of any spanning tree capacity 15 each and the other three capacity 3 each, counting both directions together. Route the 12 spanning units on that tree and split the six precision coordinates into three coded pairs as in Section 1. Each of the nine links carries three coded scalars. The normalized peak is one, optimal since capacities sum to 99. Even unlimited sharing of uncoded Steiner trees needs peak at least $102/99$ by the total-cost bound.

### 3.3 Exactly solvable relay networks

Let a root and $p\ge1$ other active sites use $m$ inactive relays. The root is adjacent to every relay and each remaining active site $i$ has nonempty relay neighborhood $N(i)$. There are no further links. Put
$$
M_t=\min\left\{\sum_j d_j:\ d_j\in\mathbb Z_{\ge0},\quad \sum_{j\in N(i)}d_j\ge t\text{ for every nonroot active }i\right\}.
$$
**Corollary 3.** Here $\rho_t=\beta_t=pt+M_t$, and the one-frame communication minimum equals $2(n-1)r+(n-1+p)t+M_t$. The best tree replaces $M_t$ by $tM_1$.

To prove the lower bound, let $d_j$ be the rank of all edge functionals incident to relay $j$ in any admissible sheaf. The nonroot terminal restrictions must each span $\mathbb R^t$, as otherwise that terminal alone could vary. Thus these ranks are feasible. The section space has dimension exactly $t+\sum_j(t-d_j)$. All active potentials agree, and after subtracting this common value each relay may independently choose a vector annihilated by its incident forms. Rank-nullity now charges at least $pt+\sum_jd_j$ constraints. For attainment allocate $d_j$ distinct columns of a full-spark $t$-row matrix to relay $j$, for example Vandermonde columns with distinct real parameters. Each nonroot terminal selects a basis of $t$ neighboring columns and sends its expansion coefficients. Every relay sums matching coefficients and forwards its assigned sums to the root. The root reconstructs the total and broadcasts. Any connected terminal hull contains relays covering all leaves, hence at least $p+1+M_1$ vertices. Connecting each leaf to one chosen covering relay and every chosen relay to the root attains $p+M_1$ edges.

In the example with $p=m$ and exactly one different missing neighbor per leaf, $M_1=2$ and $M_t=t+\lceil t/(m-1)\rceil$. Summing all covering inequalities proves the lower bound. For each complete group of $m-1$ coordinates allocate one column to every relay. Standard basis vectors and the all-ones vector suffice. For $u>0$ residual coordinates allocate one column to each of $u+1$ different relays and use the same construction in dimension $u$. This avoids a large Vandermonde system. It gives a strict gain over every tree when $m\ge3$ and $t\ge2$. With a universal relay, all widths tie. This distinction is structural and can be checked before generating any observations.

**Computational contrast.** The demand-one integer problem is exactly Steiner tree. Reachability from the root gives a terminal tree, and a tree can be oriented outwards. Thus the family of integer problems includes an NP-hard case already here, by ordinary set cover. The fractional problem has the polynomial flow formulation of Section 3. The difference between the integer and fractional **cover terms** can be large. For even $m\ge4$ include one leaf per $m/2$-subset. A cover must use $m/2+1$ relays, but weight $2/m$ on each relay suffices fractionally and summing the inequalities proves optimality. This is a $\Theta(\log p)$ ratio for the cover term only. The common cost of connecting $p$ leaves prevents such a ratio for total traffic.

**An equal-capacity example.** Take [Skutella's Steiner instance](https://www.cs.dartmouth.edu/~deepc/PUBS/CDV-full.pdf#page=25). Index seven leaves and seven relays by nonzero vectors of $\mathbb F_2^3$, joining $i$ and $j$ when $i^\top j=1$ over that field. Link the root to every relay. The cover numbers are three and $7/4$. Any two relay vectors have a nonzero common orthogonal leaf, three independent vectors cover all leaves, and uniform weight $1/4$ attains the fractional counting bound. Each of the 35 links carries $1/4$ in the fractional multicast. With $A=2r+t$ the optimal coded and uncoded time-sharing peaks on unit-capacity links are
$$
(14A+35t/4)/35\quad\text{and}\quad(14A+10t)/35 .
$$
Total volume divided by 35 gives both lower bounds. For attainment symmetrize under invertible changes of basis with inverse transpose on the opposite side. This is transitive on root edges and separately on leaf edges. An optimal Steiner tree uses three root edges and seven leaf edges. The expected root degree of a spanning tree can be set anywhere from one to seven by mixing two trees, since the graph without the root is connected and every relay is adjacent to the root. Choose expectation $14/5$ in the coded case and $14/5-t/A$ for the uncoded case. The combined loads are then constant across both edge classes. Independent copies sharing only the root preserve both peak formulas.

For $r=15$ the coded peak is 90, strictly below the uncoded $660/7$. It can be attained in **one** inference. Send 30 groups of four precision coordinates using seven columns in general position as in Corollary 3, placing 30 scalars on every link. For the remaining 150 spanning trees, give each link 60 copies. The uniform spanning-tree mixture above crosses every partition into $q$ parts at least $q-1$ times in expectation. Multiplying by 150 gives at least $150(q-1)$ crossing copies. The same matroid union formula used in Appendix A.1 therefore packs 150 integral spanning trees. No claim of a new Steiner instance is needed.

### 3.4 The digital cost of inference

Let $\gamma$ be the fractional optimum of the cover in Section 3.3 with demand one. On these graphs $\beta=p+\gamma$ by applying Corollary 3 at integer multiples of a common denominator. We now consider arbitrary deterministic digital encoders. No continuity is required. For each target accuracy the schedule and all bit lengths are fixed publicly. Count each bit once per recipient. Take compact Gaussian input ranges containing a product of closed coordinate boxes from Section 2 with nonempty interiors.

**Theorem 4 (finite-alphabet inference).** On any relay graph of Section 3.3, the minimum total number of bits needed to recover both posterior moments at every site with uniform error $\varepsilon$ is
$$
K\log_2(1/\varepsilon)+O(1),\qquad
K=2(n-1)r+(n-1+p+\gamma)t .
$$
The best single tree replaces $\gamma$ by $M_1$. Even for one scalar precision the optimal digital coefficient uses the *fractional* value. For example with $m=3$ and $t=1$, the precision part of one locally Lipschitz real-coordinate protocol costs at least 11 scalars. A digital implementation has leading coefficient $10.5$ because it can split the digits of one number. These are different communication models.

**Key step.** Consider two cuts around a leaf. The first isolates the leaf, the second includes all its neighboring relays. Each boundary transcript must determine the same private precision, even though the relays have their own private vectors. Conditioning on the aggregate, we allocate the resulting duplicate information to nonnegative costs at individual relays. Every leaf sees at least one precision block of these costs across its neighbors. This is a fractional cover. The matching upper bound splits integer indices into digits and uses an integer version of the restriction code. See [Appendix B](SUPPLEMENT.md#b-digital-inference-and-prediction).

### 3.5 The price of predictive accuracy

For the same graph, the coefficient also governs expected log loss. Suppose the distribution of the contributions $(b_i,X_i)$ has compact support and a density bounded below by a positive constant on one product box of full dimension. For local predictions assume the local Gaussian inputs are fixed smooth functions of these coordinates on that box, as on the sections of Section 2. For example one can draw the contributions on those sections with a positive continuous density. For the latent-output version take the contributions themselves as the protocol inputs. We exclude auxiliary private side information about other sites.

Let $\mathsf{P}_i$ be the exact Gaussian posterior and $\widehat{\mathsf{P}}_i$ the reported Gaussian. Define
$$
D=\frac1n\sum_i \mathbb E\,\mathrm{KL}(\mathsf{P}_i\Vert\widehat{\mathsf{P}}_i).
$$
This is the expected excess negative log score for a draw from the target posterior. It measures fidelity to that posterior, even if the data model is misspecified. Assume compact valid Gaussian input ranges with uniformly positive definite conditional and posterior covariances.

**Corollary 5.** Let $D\downarrow0$. Write $K$ for the coefficient in Theorem 4. The minimum digital communication for loss at most $D$ is
$$
R(D)=\frac K2\log_2(1/D)+O(1).
$$
The same substitution holds for a single tree with $\gamma$ replaced by $M_1$. The tree coefficient is strictly larger exactly when $M_1>\gamma$. At budget $F$ bits the smallest achievable excess score is consequently $\Theta(2^{-2F/K})$. The result concerns the exponent at high accuracy. It need not order two implementations at moderate rates.

For the upper bound, uniformly accurate moments give quadratically small KL. For the lower bound, condition on coordinate remainders modulo $\sqrt D$. Under a uniform law on an interior box, fixing a cut transcript preserves conditional independence across the cut. Average accuracy then recovers the required lattice index up to bounded entropy. The overlap in the proof of Theorem 4 therefore survives with only an additive constant. [Appendix B](SUPPLEMENT.md#b-digital-inference-and-prediction) gives the details. In particular a common coefficient governs real-coordinate batching, individual digital messages and expected log loss on this family.

### 3.6 All sites active and bandwidth limited

Total cost and peak bandwidth can lead to opposite decisions. Suppose the two directions of every edge have separate equal capacities $b_e$ in bits. For a vertex partition $\mathcal P$, let $E(\mathcal P)$ be its crossing links and put
$$
\lambda=\min_{|\mathcal P|\ge2}
\frac{\sum_{e\in E(\mathcal P)} b_e}{|\mathcal P|-1}.
$$
This is the maximum fractional spanning tree packing. Write $d=r+t$. When $S=V$, a single spanning tree already minimizes total traffic. The next result describes the entire high-accuracy bottleneck problem in this case.

**Proposition 6 (sum capacity).** For deterministic zero-error summation of independent uniform length-$L$ finite-field vectors at all sites in $N$ synchronous uses, each partition into $q\ge2$ blocks requires at least $2(q-1)L$ crossing symbol slots, even under nonlinear interaction. Hence $L/N\le\lambda$ under symmetric capacities in symbols per use, with equality in the limit by tree packing.

**Theorem 7 (all-active bandwidth).** Under the distributional assumptions of Corollary 5, the least budget for the maximum ratio of directed bits to corresponding capacity for expected posterior KL at most $D$ is
$$
F_*(D)=\frac{d}{2\lambda}\log_2(1/D)+O(1).
$$
It holds on every connected graph with symmetric positive capacities. For a single fixed tree the same formula uses its smallest edge capacity instead of $\lambda$. Thus even when the total number of coordinates cannot improve, the error exponent at unit link capacities can increase by a factor of $n/2$ on a complete graph. This is a bandwidth budget with free local storage and no deadline.

[Appendix D](SUPPLEMENT.md#d-symmetric-bandwidth-and-the-all-active-case) derives the result using the same incident-transcript entropy argument as Theorem 4 applied after contracting a partition. It also treats exact finite-field All-Reduce in the synchronous model of [Zhou and Sun](https://arxiv.org/abs/2602.22482). In that setting the optimal symmetric-link rate in symbols per network use is exactly $\lambda$ (Proposition 6). For the unit bidirectional triangle this gives $3/2$, the lower endpoint of the interval in their Section 4. Passing from that problem to Gaussian loss requires the lattice conditioning, local inverses and expected-error control of Appendix B.

### 3.7 Sparse changes beyond a common root

The same graph quantity can govern the number of real coordinates in a long batch and the number of bits for one increasingly accurate posterior. Put $K_\beta=(2r+t)(n-1)+t\beta$. Call a site inactive if it has no private precision change. It still contributes a private information vector.

**Theorem 8 (sparse digital costs).** On every connected graph there is a causal protocol using at most $K_\beta a+O(1)$ bits, where $a=\log_2(1/\varepsilon)$ for Theorem 4 or $a=\tfrac12\log_2(1/D)$ for Corollary 5. If no two inactive sites are adjacent, the minimum equals $K_\beta a+O(1)$. The best fixed tree replaces $\beta$ by $s(G,S)$. Thus coding improves the leading total-bit cost exactly when the same integrality gap that governs real coordinates is strict.

[Appendix G](SUPPLEMENT.md#g-digital-communication-on-sparse-graphs) proves the upper bound using even mixing coefficients and sending the least significant bit first. For the converse, two-cut duplication alone misses costs already on an alternating six-cycle. We instead remove subsets of transcripts, recovering different group sums at different resolutions. The required weights come from a dual chain of partitions. Restoring the missing messages level by level bounds the entropy cost of every resolution without charging for the same information twice. This permits arbitrary relay degrees, direct active edges and no common root. [Appendix E](SUPPLEMENT.md#e-additional-digital-converses) also treats certain subdivisions with adjacent inactive sites. We conjecture the coefficient $K_\beta$ on all connected graphs.

### 3.8 Different posteriors in different regions

A shared latent sum is only one case. Consider a tree of regions. Each region $c$ has its own latent state $z_c$ of dimension $r_c$, its own connected physical graph $G_c$ with at least two sites, and private likelihood contributions as in Section 2. The joint Gaussian prior has a public positive definite precision. Its only off-diagonal blocks are $J^0_{cd}=B_{ce}B_{de}^\top$ along region edges $e=cd$, with both matrices of full column rank $s_e$. A single physical bridge joins the two corresponding active gateways on each such edge. Each site needs just its own region's marginal posterior, or its own local moments. Write $d(u)=u+u(u+1)/2$.

**Theorem 9 (regional inference).** The amortized real load region is the Cartesian product of the regions of Theorem 2 and the bridge intervals $[2d(s_e),\infty)$. When all sites are active, under the joint version of Corollary 5, the minimum peak budget with symmetric directional capacities is
$$
F_*(D)=\tfrac12\log_2(1/D)
\max\left\{\max_c d(r_c)/\lambda_c,\ \max_e d(s_e)/b_e\right\}+O(1),
$$
where $\lambda_c$ uses only links inside $G_c$. Thus regional rewiring and a low-rank restriction can be complementary. Improving just one may leave the same bottleneck.

**Proof.** Let $(g,K)$ be the information vector and precision of the sending region after incorporating every neighboring branch except the recipient. Send
$$
m=B_{ce}^\top K^{-1}g,\qquad W=B_{ce}^\top K^{-1}B_{ce}.
$$
Schur elimination changes the recipient's natural parameters by $(-B_{de}m,-B_{de}WB_{de}^\top)$. This is a restriction to the subspace visible at the other end. The receiver can implement it with ordinary low-rank GBP.

Root the region tree. Each upward pass collects the region's likelihoods to its parent gateway, adding incoming child contributions at their respective active gateways. At the root use any active collector. In the downward pass the collector includes the parent contribution and broadcasts the final regional parameters. Each child gateway subtracts its own stored child correction to obtain the cavity parameters needed for that child. There is one internal collection and one internal broadcast. Theorem 2 allows this choice of collector and the same loads, since $\beta(w)$ is independent of the active root by the agreement characterization. When all sites are active use the same packed trees for collection and broadcast. Each packed scalar uses a tree edge once in each direction. Quantize intermediate messages to accuracy proportional to $\sqrt D$. On a compact box all cavity inverses have a uniform spectral margin, so induction over the fixed tree bounds the total error by a constant times $\sqrt D$. Fixed scaling, finite sums and carries cost only bounded extra bits per edge.

For the converse, fix inputs outside any one region. Each exterior branch attaches only at one gateway, which can simulate the whole branch with the fixed inputs. It contributes a fixed Gaussian correction toward the region. The original local task recovers the same two regional sums after subtracting these constants. Theorem 2 therefore applies independently in every region. For average loss restrict to the product box and give exterior inputs as side information. Conditional averaging gives a fixed exterior choice with regional loss $O(D)$ under the uniform interior box. All inverse bounds hold uniformly on the box. Apply Theorem 7.

For a bridge direction fix all inputs except at one active source in the sending region. On the receiving side, the posterior at the gateway and known data determine the correction, hence $(m,W)$ by a left inverse. The derivative of $W$ in direction $L$ is $-B_{ce}^\top K^{-1}LK^{-1}B_{ce}$, onto symmetric matrices. Varying $g$ then controls $m$ independently. The one-way transcript determines these $d(s_e)$ coordinates because the entire receiving side can be simulated from it. A continuous injection on a section of this dimension per frame requires at least as many real coordinates. For average loss, change variables on a smaller box to $(m,W)$ and the remaining input coordinates by this full-rank minor. The density retains a positive lower bound on a product box. Fix the remaining coordinates by averaging. The incoming bits give an estimate with squared error $O(D)$ after the compact projection and smooth inverse in Appendix B. A uniform vector on this box has finite differential entropy, and the error has conditional entropy at most $\tfrac12 d(s_e)\log_2 D+O(1)$ by Gaussian maximum entropy. This gives the matching bit bound in each direction. $\square$

## 4. Relationship to earlier results

The role of the sheaf is specific. Vertex potentials in the converse are test vectors for precision perturbations. They are not the physical state estimates. Equality of their restrictions detects which communication transcripts can identify all changes to the precision. The minimum restriction dimension certifies a lower bound on the actual inference task, and the orientation argument converts this geometric statement to a routing problem. This is stronger than relabeling an already chosen Gaussian factor as a sheaf. There is no separation from ordinary vector GBP implementing identical coded messages.

[Derivative communication bounds](https://publications.csail.mit.edu/lcs/pubs/pdf/MIT-LCS-TM-102.pdf) and [Gaussian fusion with private sensor information](https://www.mit.edu/~jnt/Papers/J053-94-luo-fusion.pdf) motivate linearization and the specification of a private-input model. [Distributed junction trees](https://ai.stanford.edu/~paskin/pubs/PaskinGuestrinMcFadden2005.pdf) already implement exact distributed inference. [Network coding sheaves](https://www2.math.upenn.edu/~jucurry/papers/sca.pdf#page=130) and [cellular sheaf agreement](https://jakobhansen.org/publications/spectralsheaves.pdf) are established constructions.

The relation between Steiner trees and the bidirected relaxation for [undirected multicast with coding](https://iqua.ece.toronto.edu/papers/zp-transit.pdf) is known. So are [minimum-cost coded multicast](https://sites.rutgers.edu/desmond-lun/wp-content/uploads/sites/884/2022/09/isita2004.pdf) and [linear network reversal for sum networks](https://arxiv.org/abs/0906.0695). [Network computation cut bounds](https://arxiv.org/abs/0912.2820) also relate function recovery to the underlying graph. These facts inform the **upper** bound. A multicast starts with a known value at one source. Here different sites hold different likelihoods, every site needs the resulting sum, and the protocol can mix its reduction, distribution and vector contributions. A converse for a single designated collecting root would not exclude this interaction. Appendices A.1–A.2 derive the necessary multicast cost from such a protocol. For homogeneous inputs, [Zhou and Sun](https://arxiv.org/pdf/2602.22482) use directional parallel capacities, exact finite-field sums and a computation rate. Their achievability program time shares reduction and broadcast trees. Our partition converse matches that program on symmetric networks. [Chen, Tu and Yang](https://arxiv.org/abs/2611.21190) determine the exact completion time for linear coding on a directed ring. Appendix D explains which parts of the converse extend to nonlinear finite-alphabet messages. The sparse Gaussian task has different source sets for its two fields. Theorem 2 counts their joint bidirectional loads, while Theorem 7 takes separate symmetric directional budgets in the all-active case.

[Blink](https://proceedings.mlsys.org/paper_files/paper/2020/hash/cd3a9a55f7f3723133fa4a13628cdf03-Abstract.html) packs spanning trees for distributed learning. [ForestColl, Section 5](https://www.usenix.org/system/files/nsdi26-zhao-liangyu.pdf) constructs high-throughput collectives, including schedules composed of reduce-scatter and all-gather. We take tree packing as an established routing method. Our all-active contribution is a converse for arbitrary interactive messages and its transfer to posterior risk. With sparse updates even the payloads required on different links change. The comparison in Theorem 2 permits independent optimal tree sharing for every field.

[Su and El Gamal](https://arxiv.org/abs/0901.4134) developed distributed lossy averaging with a network rate-distortion criterion. [Yang, Grover and Kar](https://arxiv.org/abs/1601.06224) analyze information dissipation in lossy linear computation on trees. Our digital model fixes the graph and dimension and takes the high-accuracy limit for a single posterior. The all-site output is invertible to two sums with different source sets. The extra cost on a relay graph is forced by the overlap between two cut transcripts, including when arbitrarily nonlinear compression is allowed. The exponent does not require an explicit Gaussian implementation by the competing protocols.

## 5. Evidence and failure modes

Sections 5.8 and 5.10 test Corollary 5 and Theorem 7, respectively. Section 5.9 estimates conditional frequencies on simulated geometric layouts. Sections 5.1 and 5.5 distinguish the effects of routing and coding on the same physical graphs. Sections 5.2–5.4, 5.6 and 5.7 ask which gains persist after accounting for precision, sampling, time and packet formats. Each follow-up specifies its own comparison. The studies share graphs and data.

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

In the [Gaussian packet replay](../../experiments/gaussian_routes/moments/moments.json) all sites must recover latent moments. We generate independent standard normal information vectors, a unit prior and private precision increments $.25I+LL^\top/r$ with independent standard normal entries of $L$. We use 64 measured frames per setting and compare the optimal tree, the coded protocol of Corollary 3 and dense transmission on the same tree. We execute actual serialization and decode every message in a single process. The coded and tree protocols use the same tree for information vectors and broadcast. A packet combines both fields on a directed edge within a phase. We charge a 16-byte header including field lengths and scales.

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

The [peak experiment](../../experiments/gaussian_routes/PEAK.md) reuses the same graphs **after** seeing the fixed-tree results. We set $r=3,t=6$ and unit link capacities. For each graph we solve three minimax programs. Dense tree sharing spreads 18 units of spanning trees. Sparse tree sharing spreads 12 units of spanning trees and six units of Steiner trees independently. Coding uses Theorem 2. The [351 certificates](../../experiments/gaussian_routes/peak/peak.json) include rational primal loads and dual prices. An [offline check](../../experiments/gaussian_routes/check_peak.py) prices all trees by enumerating relay subsets and computing minimum spanning trees at the proposed prices. For coding it also checks all cut constraints and the dual arc inequalities. It verifies exact equality of the primal peak and the dual value. Directly rounding numerical solutions to fractions failed on the first run. We solved the active systems over the rationals and checked every instance again.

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

A lower bit depth was decisive in Section 5.3. Can coding save bytes **after** quantizing the inputs? In a [separate protocol](../../experiments/gaussian_routes/DIGITAL.md) each site quantizes once. Its vector and active precision coordinates are unsigned $b$-bit indices with known scales and offsets. Require the exact two sums on the full product alphabet. This makes the decoded posteriors identical across methods. It is stronger than a test-distribution accuracy requirement.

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

[All 20 configurations](../../experiments/gaussian_routes/digital/digital.json) save payload bits. Ten save bytes with headers. All five single-frame cases lose on bytes. At the prespecified 16-bit, 32-frame point the saving is **59 bytes (0.82%)**. The reference CPU medians for nine serialization, routing, decoding and verification trials are 5.25 ms on the best tree and 4.90 ms for the code. These include Python big-integer arithmetic. The encoder checks extremal and random inputs and all endpoints. It need not minimize the additive constants in Theorem 4.

For SARCOS the ranges come from validation maxima. Both implementations serialize the first 32 items per layout and width and check every receiver. We evaluate the full test set using the identical integer sums directly. The 16-bit reconstruction MSE is .318408 versus .318405 before quantization. No posterior precision is invalid. The mean latent KL is .000734 at eight bits, .000248 at 16 and still .000248 at 24. Across the 35 layouts 540 vector entries and 160 incremental precision entries clip at the validation bounds. The worst 16-bit example has KL .477. Extra bits cannot recover an out-of-range source value. This fixed-range experiment is outside the no-clipping high-accuracy prediction of Corollary 5.

### 5.8 Does the error exponent predict a finite-budget crossover?

Our [score experiment](../../experiments/gaussian_routes/SCORE.md) uses the 15-site graph of Section 3.3 with a bounded continuous signal law. It tests fidelity to a known posterior. At $r=7,t=28$, the predicted coefficients are $K=833$ for coding and $868$ for a single tree. The implied increases in $-\log_2 D$ per additional kilobit are $2.401$ and $2.304$ respectively. On a control graph connecting each leaf directly to the root, the active sites are connected. Both coefficients become 784. No extra gain over an optimal star is predicted there.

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

These comparisons isolate a mechanism. A small reduction in required communication can change the exponent of posterior error. The finite comparison concerns exact sums of the specified quantized sources. A tree allowed arbitrary lossy compression is subject to the asymptotic converse of Corollary 5, and need not satisfy this particular finite grid bound. The control changes the physical graph. Where such links are inexpensive, adding them and using a star is preferable in this experiment.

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

In the [all-active replay](../../experiments/gaussian_routes/BANDWIDTH.md), every site contributes a new precision and a vector. Any fixed tree minimizes total real coordinates. Theorem 7 predicts an advantage from multiple routes at fixed per-link bandwidth. Use the same available graph for the first four methods, an $n$-cycle with next-nearest links. The single-tree method uses only a path, rotation uses the ring subgraph, and packed trees use all links. Each method can plan public mixtures of field widths under a long-run cap of 48 bits per directed link per frame. The packed equal-width control forces the two fields to use the same precision. All methods use the same source alphabets and complementary-sum arithmetic.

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

[Before running the experiment](../../experiments/gaussian_routes/BRIDGE.md) we predicted when the two interventions of Theorem 9 would need each other. Use two latent states of dimension three, in regions of seven and six sites with nearest and next-nearest links on each ring. A single bridge connects the gateways. The prior diagonal blocks are $1.4I$ and the cross block has $s$ singular values of .8 in fixed random orthonormal bases. Each site independently draws a uniform information vector in $[-.25,.25]^3$ and a precision $.25I$ plus symmetric noise with independent upper entries uniform on $[-1/32,1/32]$. The target is each site's own regional posterior. On 5,376 synthetic frames the unquantized Schur computation agrees with direct joint inversion to $2.8\cdot10^{-16}$ in maximum absolute moment error.

At peak directed budget $F=54,63,\ldots,126$, fit the slope of $-\log_2$ site-averaged posterior KL against $F$. Compare a fixed path and packed regional trees, each with full or restricted cavity messages. Upward sums reserve three guard bits. Downward broadcasts carry the regional posterior parameters. Each regional coordinate uses the largest integral width allowed by its schedule. Each bridge coordinate uses $\min(42,\lfloor F/d\rfloor)$ bits for payload dimension $d$. We charge payload and omit headers.

| Rank | Path full | Path restricted | Packed full | Packed restricted | Predicted joint slope | Last five, joint |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | .2228 | .2228 | .2223 | .5181 | .5185 | .5118 |
| 2 | .2224 | .2224 | .2223 | .4095 | .4000 | .4009 |
| 3 | .2224 | .2224 | .2222 | .2222 | .2222 | .2219 |

Only the combined change improves the fitted exponent at ranks one and two. With packing the regional cost drops from 9 to $\max(27/7,15/4)$, while the bridge costs 2, 5 or 9. At rank three the two bridge implementations coincide. Equal exponents still allow different constants. At $F=90$ the full-rank path and packed KL are $7.98\cdot10^{-6}$ and $4.40\cdot10^{-7}$ using 2,160 and 4,824 total bits. These are [controlled slopes](../../experiments/gaussian_routes/check_bridge.py) for fixed quantizers. They do not compare against every possible source code at finite precision.

## 6. Conclusions and limits

A useful design sequence is to eliminate the Gaussian factors locally, price the independent information and precision channels, and check the graph before implementing a code. When the active sites are connected, a tree already minimizes total communication at unit prices. When the bottleneck is the busiest link, sharing trees can be enough. On a relay graph, an integer versus fractional cover gap warrants testing whether a better error exponent matters at the accuracy and packet sizes of interest. In our measured-signal study numerical precision and saturation had greater practical consequences than the choice of code.

The real-coordinate theorem concerns deterministic locally Lipschitz computations with a public schedule. The digital results use fixed lengths. The digital total-cost converse for sparse updates still requires graph structure, while the all-active bandwidth theorem requires symmetric capacities. The risk result requires full posterior recovery and a full-dimensional density on a box. Auxiliary side information, means alone, degenerate likelihood directions and adaptive scheduling can change the answer. Sharp digital costs on general graphs, exact single-frame scheduling of arbitrary optimal cyclic arc systems, and multi-region inference with loops between regions remain open. The experiments do not establish an advantage for unrestricted network hardware, approximate loopy Gaussian inference or general prediction accuracy.
