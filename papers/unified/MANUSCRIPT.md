# When Can Cycles Beat Trees in Gaussian Belief Propagation?

**Gaussian belief propagation under observation and communication budgets** · Research manuscript · [Technical supplement](SUPPLEMENT.md) · [Experiments](../../experiments/gaussian_routes/README.md)

## Abstract

A sensor can update both its reading and its reliability. If every site needs a posterior mean and covariance, how many numbers must move through the physical network? We derive the optimal tree cost and the optimal amortized cost with arbitrary interaction for a latent Gaussian model with private precision updates. We measure total real coordinates under fixed schedules and locally Lipschitz computation. Our converse converts a protocol into a graph sheaf whose global sections must be constant on the sites with private precision. The minimum total dimension of the required restrictions equals an integer directed cut problem. Its relaxation gives the exact amortized communication cost, attained by reversing a linear multicast and then distributing the result. A tree is optimal exactly when a Steiner tree matches the relaxation. On a family of relay graphs, the one-shot gap is the difference between ordinary and multiple set coverage. Tests separate savings in transmitted coordinates from numerical accuracy, packet overhead and time. A single tree often suffices. The theory predicts when a cyclic protocol is worth considering.

## 1. What changes when a Gaussian message takes a different route?

Consider seven sites. Four have changed their sensor precisions. One of these four, the root, is linked to three relays. Each of the other three active sites is linked to a different pair of relays. Everyone needs a posterior estimate and its uncertainty. No single relay can collect the three updates. Two suffice. Can traffic be reduced further?

Write the nonroot precision contributions in two coordinates as $a,b,c$. One relay receives $a_1$ and $b_1-b_2$, the second receives $a_2$ and $c_2-c_1$, and the third receives $b_2$ and $c_1$. Each sends their sum to the root. Adding the third result to each of the first two recovers $a+b+c$. The root adds its own update and sends the answer down a tree. This costs nine scalars up and twelve down. **Every single tree needs at least twenty-two.** For a full symmetric precision of latent dimension three the six coordinates form three such pairs. Including the information vectors gives 99 rather than 102 scalars.

Three operations explain the comparison. Gaussian belief propagation (GBP) eliminates local variables to give additive information vectors and precisions. The physical topology limits where those statistics can move. Linear restriction maps choose the combinations that move along each link. The surprising direction is the converse. Even a protocol that mixes statistics through nonlinear, locally Lipschitz messages must induce enough restrictions to enforce agreement at all active sites.

The result concerns a *communication* graph. Replacing different edges of a statistical Gaussian model would change its posterior. Here all exact methods agree on the target. The predictive effect arises when a budget excludes observations, when quantization loses information, or when a Gaussian approximation misses a nonlinear response. [Supplementary Sections 1–4 and 7](SUPPLEMENT.md) treat these distinctions, including selection of scalar probes and negative controls on measured signals.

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
The one-frame lower bound is attained if an optimal integral arc system is acyclic. We make no claim of one-frame attainment for a cyclic arc system. In particular, a tree is optimal even against amortized coding exactly when $s(G,S)=\beta$. If $S$ is connected in the physical network, both equal $k-1$. For one active site each is zero. If $S$ is empty, the precision channel can be omitted entirely.

**Tree formula.** For either direction of an edge let $A$ be the component on the sending side. Fix the opposite inputs. The incoming transcript determines the partial sum on $A$, since the opposite side can simulate all its own actions given that transcript. The open sections give a continuous injection of dimension $r+t\mathbf1_{A\cap S\ne\varnothing}$ into the transcript. Invariance of domain gives this lower bound. Two-pass aggregation transmits exactly these coordinates, omitting cached public terms. Each edge contributes $2r+t$ and charges a second $t$ if both components contain updates. The latter edges form the terminal hull. A minimum Steiner tree extends to a spanning tree without enlarging this hull. The same reasoning multiplies the tree cost by $B$ for independent frames.

### 3.1 Every protocol induces a sheaf

The following argument derives restrictions from an arbitrary protocol. In particular, no assumption of linear encoders, a designated fusion center, or a collect phase is built into the lower bound.

**Linearization.** Work in the free coordinates on the sections of Section 2. All composite messages are locally Lipschitz functions of those coordinates and, by Rademacher's theorem, simultaneously differentiable at some interior point. An individual processing map may fail to be differentiable at the corresponding intermediate state. If a displacement direction kills the differentials of the local input and all *earlier* received messages, their variation is $o(|h|)$ at step size $h$. Local Lipschitz continuity makes the current message change by $o(|h|)$ as well. Thus its differential row lies in the span of those earlier local rows. The same argument applies to the recovered output. Taking the corresponding linear combinations in schedule order gives a causal linear protocol with the same cost computing the sum $Y$ on the full tangent space.

**A dimension budget.** Let $T_i$ be the linear transcript incident to $i$. It determines the site's own input. Otherwise a change of that input preserving the incident transcript could be substituted into another run with the same incident transcript. By induction all other sites would see unchanged messages and give unchanged outputs despite a change in the sum. Thus $T_i$ also determines $Y$, and the global transcript determines all inputs. In linear terms, the global rows span the full input dual, so their restrictions span the dual of any subspace. If $b_i^{\rm in}$ coordinates enter site $i$, its outgoing rows are determined by them and the local input. Writing $V_i$ for the row space of $T_i$ restricted to $\ker Y$ gives
$$
b_i^{\rm in}\ge\mathrm{rank}(T_i)-r-t\mathbf1_{i\in S}
=r+t+\dim V_i-r-t\mathbf1_{i\in S}.
$$
On the pure-vector subspace $\{X=0,\sum b_i=0\}$ select $h=(n-1)r$ scalar message rows forming a basis of its dual. Inside $\ker Y$ let $K$ be their common kernel. Projection onto precision variables identifies $K$ with $\{\sum_{i\in S}X_i=0\}$. Indeed every such tuple can be completed uniquely by a zero-sum vector tuple annihilating the selected rows. Write $\pi$ for restriction of input functionals to $K$, and $H'_i$ for the restricted incident space. For each $i$, the kernel of $V_i\to H_i^\prime$ contains all the selected rows incident to $i$. They remain independent when restricted to the pure-vector subspace. Thus $\sum_i(\dim V_i-\dim H_i^\prime)\ge 2h$. Hence
$$
C_1\ \ge\ 2h+(n-k)t+\sum_i\dim H'_i
$$
when applied to an optimal protocol.

**Extracting edge restrictions.** Put $D=\bigoplus_i H'_i$ with inclusions $\iota_i$. For every scalar message row $f$ on $uv$, its two copies give a vector $(\iota_u-\iota_v)\pi f$ in the kernel of the addition map $D\to K^*$. Addition is onto by full transcript rank. Select a basis $d_q=(\iota_{u_q}-\iota_{v_q})w_q$ of the span of these difference vectors, $q=1,\ldots,\lambda$. Several selected rows may use the same physical edge. We have
$$
\sum_i\dim H'_i\ge (k-1)t+\lambda .
$$

For $i\in S$, let $E_i a$ denote the original input functional $a^\top X_i$. There exist vectors $c_q\in\mathbb R^t$ such that, for every $a$,
$$
\sum_{i\in S}\iota_i\pi(E_i a)=\sum_{q=1}^{\lambda} d_q\,c_q^\top a. \tag{1}
$$
To prove this, map the original input dual into $D/\mathrm{span}\{d_q\}$ by sending every local input row, including each information-vector coordinate, to the class of its restriction at its home vertex. This is a well-defined linear map because local input spaces form a direct sum and all local coordinates lie in the corresponding transcript spans. By induction a transmitted row has the class of its restriction at the sender, since it is computed from local and previously received rows. The difference relation gives it the same class at the receiver. Consequently any output row at a vertex is represented there as well. In particular the total $\sum_i E_i a$ vanishes on $K$ and its class is zero. Expanding in the basis proves (1), with coefficients linear in $a$.

Give each vertex a potential $z_v\in\mathbb R^t$. In the $v$ component of (1) substitute $a=z_v$, then sum these components in $K^*$. This yields
$$
\sum_{i\in S}\pi(E_i z_i)=\sum_q w_q c_q^\top(z_{u_q}-z_{v_q}).
$$
If the right side vanishes term by term, the left annihilates every zero-sum precision tuple. Taking opposite values at any two active sites proves $z_i=z_j$ for all $i,j\in S$. The rows $c_q$ therefore define an admissible sheaf. We have $\lambda\ge\rho_t$, which proves the communication lower bound.

### 3.2 Minimum sheaf size equals a directed cut program

**From agreement to cuts.** Form the matrix of an admissible sheaf's coboundary. Retain a maximal independent set of $\ell$ rows. Grounding the potential at $o$ preserves row rank because every constraint is invariant under a common translation. Write $D_0$ for the resulting full-row-rank matrix. Choose $\ell$ independent scalar columns. Some permutation term of the square minor is nonzero. Orient each selected row's edge toward the vertex of its matched column. Repeated rows on a link represent separate arc copies.

Let $U$ omit $o$ and meet $S$. Let $I$ be the rows internal to $U$ and $L$ the span of all columns outside $U$. In $\mathbb R^\ell$, the space $L$ vanishes on $I$. So does the image of the potential equal to $a\in\mathbb R^t$ on $U$ and zero elsewhere. The latter image has dimension $t$ modulo $L$. Otherwise a nonzero $a$ could be canceled by a choice of outside potentials, yielding a global section with zero at $o$ and nonzero value at another active site. Hence $\dim L+t\le \ell-|I|$. At least $|I|+t$ selected columns lie in $U$. Exactly $|I|$ are matched to internal rows, so at least $t$ arcs enter $U$. This same orientation works for all cuts. Thus $\beta_t\le\ell\le\rho_t$ for a minimum sheaf.

**From cuts to agreement.** Consider an integral arc system of cost $\beta_t$. We construct a static sheaf even if the arc system is cyclic. Discard arcs into the root, which are unnecessary. For a hypothetical root value $a\in\mathbb R^t$ associate one scalar $y_e$ with each arc copy. Let arcs out of the root carry linear forms of $a$. At every other vertex impose a linear mixing rule from incoming to outgoing arcs. Collect the equations as
$$
y=Fy+Pa .
$$
All local coefficients are free on the prescribed incidences. The polynomial $\det(I-F)$ is nonzero at $F=0$. Whenever it is nonzero write $c_e^\top$ for row $e$ of $(I-F)^{-1}P$.

For each terminal $i\ne o$ there are $t$ arc-disjoint paths from $o$ to $i$ by integral max flow. One may route a different input coordinate along each of those paths, with all other coefficients zero. Even if their union has cycles, the *dependence* of these chosen arc variables consists of disjoint chains. The solution is unique and the transfer to the $t$ final arcs has determinant one up to sign. Thus the corresponding determinant numerator is a nonzero polynomial. The product over terminals, multiplied by $\det(I-F)$, is a nonzero polynomial. Over the reals we can choose common coefficients making all these factors nonzero.

Use $c_e^\top$ at both ends of each arc. For any global section $(z_v)$, the common values $y_e=c_e^\top z_{\rm tail}=c_e^\top z_{\rm head}$ satisfy the same local equations with $a=z_o$. Uniqueness gives $y_e=c_e^\top z_o$. The incoming forms span at each required terminal, so $z_i=z_o$. This proves $\rho_t\le\beta_t$. It also proves that the minimum is independent of which active root was used. The static linear system here is a certificate of agreement. Solving simultaneous cyclic equations at zero communication cost would be an invalid protocol.

### 3.3 Causal attainment and the role of repeated inference

If the arc support is acyclic, evaluate the mixing operations in topological order. Each terminal can decode the root input. Transposing this linear computation gives the required reduction. Specifically initialize the adjoint of each decoded copy with that terminal's contribution, reverse the order of operations, and add the transpose of each local map applied to the accumulated adjoints of its outputs. Each arc sends one scalar back along its physical link. The forward input-output matrix stacks identity blocks, so its transpose sums the contributions. Add the root contribution and send the result on a spanning tree. This costs $\beta_t+(n-1)t$ for precision. All sites' information vectors can be summed and distributed separately for $2(n-1)r$ coordinates.

For the amortized converse apply Section 3.1 at widths $Br$ and $Bt$. Since $\beta_{Bt}\ge Bt\beta$, it gives the claimed lower rate. For the upper rate choose a rational optimal fractional solution, scale by a common denominator $D$, and obtain $D\beta$ arcs with terminal mincuts at least $D$. Use $L$ transmission steps on a layered graph, with one copy of each arc from layer $j$ to $j+1$ and free storage at every site. For a fixed terminal, pipeline the $D$ arc-disjoint simple paths starting at each of $L-n+1$ consecutive times. They can deliver at least $D(L-n+1)$ independent scalars to the final layer because each path has length at most $n-1$. Storage edges can carry the total dimension. The preceding acyclic construction gives a **single** linear multicast for all terminals, then its transpose sums their data. For $Bt$ coordinates take $L=\lceil Bt/D\rceil+n-1$ and pad unused coordinates with zeros. The precision reduction costs at most $LD\beta=Bt\beta+O(1)$ at fixed graph and widths. Broadcast and vector traffic are unchanged. This proves Theorem 1. The argument bounds volume, with no guarantee on delay, local numerical conditioning or memory.

### 3.4 Exactly solvable relay networks

Let a root and $p\ge1$ other active sites use $m$ inactive relays. The root is adjacent to every relay and each remaining active site $i$ has nonempty relay neighborhood $N(i)$. There are no further links. Put
$$
M_t=\min\left\{\sum_j d_j:\ d_j\in\mathbb Z_{\ge0},\quad \sum_{j\in N(i)}d_j\ge t\text{ for every nonroot active }i\right\}.
$$
**Corollary 2.** Here $\rho_t=\beta_t=pt+M_t$, and the one-frame communication minimum equals $2(n-1)r+(n-1+p)t+M_t$. The best tree replaces $M_t$ by $tM_1$.

To prove the lower bound, let $d_j$ be the rank of all edge functionals incident to relay $j$ in any admissible sheaf. The nonroot terminal restrictions must each span $\mathbb R^t$, as otherwise that terminal alone could vary. Thus these ranks are feasible. The section space has dimension exactly $t+\sum_j(t-d_j)$. All active potentials agree, and after subtracting this common value each relay may independently choose a vector annihilated by its incident forms. Rank-nullity now charges at least $pt+\sum_jd_j$ constraints. For attainment allocate $d_j$ distinct columns of a full-spark $t$-row matrix to relay $j$, for example Vandermonde columns with distinct real parameters. Each nonroot terminal selects a basis of $t$ neighboring columns and sends its expansion coefficients. Every relay sums matching coefficients and forwards its assigned sums to the root. The root reconstructs the total and broadcasts. Any connected terminal hull contains relays covering all leaves, hence at least $p+1+M_1$ vertices. Connecting each leaf to one chosen covering relay and every chosen relay to the root attains $p+M_1$ edges.

In the example with $p=m$ and exactly one different missing neighbor per leaf, $M_1=2$ and $M_t=t+\lceil t/(m-1)\rceil$. Summing all covering inequalities proves the lower bound. For each complete group of $m-1$ coordinates allocate one column to every relay. Standard basis vectors and the all-ones vector suffice. For $u>0$ residual coordinates allocate one column to each of $u+1$ different relays and use the same construction in dimension $u$. This avoids a large Vandermonde system. It gives a strict gain over every tree when $m\ge3$ and $t\ge2$. With a universal relay, all widths tie. This distinction is structural and can be checked before generating any observations.

## 4. Relationship to earlier results

The role of the sheaf is specific. Vertex potentials in the converse are test vectors for precision perturbations. They are not the physical state estimates. Equality of their restrictions detects which communication transcripts can identify all changes to the precision. The minimum restriction dimension certifies a lower bound on the actual inference task, and the orientation argument converts this geometric statement to a routing problem. This is stronger than relabeling an already chosen Gaussian factor as a sheaf. There is no separation from ordinary vector GBP implementing identical coded messages.

[Derivative communication bounds](https://publications.csail.mit.edu/lcs/pubs/pdf/MIT-LCS-TM-102.pdf) and [Gaussian fusion with private sensor information](https://www.mit.edu/~jnt/Papers/J053-94-luo-fusion.pdf) motivate linearization and the specification of a private-input model. [Distributed junction trees](https://ai.stanford.edu/~paskin/pubs/PaskinGuestrinMcFadden2005.pdf) already implement exact distributed inference. [Network coding sheaves](https://www2.math.upenn.edu/~jucurry/papers/sca.pdf#page=130) and [cellular sheaf agreement](https://jakobhansen.org/publications/spectralsheaves.pdf) are established constructions.

The relation between Steiner trees and the bidirected relaxation for [undirected multicast with coding](https://iqua.ece.toronto.edu/papers/zp-transit.pdf) is known. So are [minimum-cost coded multicast](https://sites.rutgers.edu/desmond-lun/wp-content/uploads/sites/884/2022/09/isita2004.pdf) and [linear network reversal for sum networks](https://arxiv.org/abs/0906.0695). These facts inform the **upper** bound. A multicast starts with a known value at one source. Here different sites hold different likelihoods, every site needs the resulting sum, and the protocol can mix its reduction, distribution and vector contributions. A converse for a single designated collecting root would not exclude this interaction. Sections 3.1–3.2 derive the necessary multicast cost from such a protocol. Results on [all-reduce computation rates](https://arxiv.org/abs/2602.22482) and [ring completion times](https://arxiv.org/abs/2611.21190) concern per-link capacity or time. Our objective is the sum of transmitted dimensions.


## 5. Evidence and failure modes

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

In the [Gaussian packet replay](../../experiments/gaussian_routes/moments/moments.json) all sites must recover latent moments. We generate independent standard normal information vectors, a unit prior and private precision increments $.25I+LL^\top/r$ with independent standard normal entries of $L$. We use 64 measured frames per setting and compare the optimal tree, the coded protocol of Corollary 2 and dense transmission on the same tree. We execute actual serialization and decode every message in a single process. The coded and tree protocols use the same tree for information vectors and broadcast. A packet combines both fields on a directed edge within a phase. We charge a 16-byte header including field lengths and scales.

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

All binary64 runs match direct inference within $7\times10^{-16}$ in maximum absolute error. The code lowers the scalar total in every row but the serialized bit total in just one. Peak link use, summing both directions, falls in every row. In fact every tree has at least one edge splitting the active sites, forcing $2(r+t)$ coordinates there by Section 3. This proves a peak-load separation under the same per-direction fixed header and scalar format. It does not characterize the best peak among cyclic codes. The median of per-configuration serial CPU medians is 399 µs for tree and 533 µs for coded inference, including packet processing and all local solves. This is a computational cost, not measured network latency.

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

An earlier [eight-worker MPI study](SUPPLEMENT.md#710-do-smaller-messages-finish-sooner-on-two-physical-hosts) measured two compute hosts and a different, unconstrained topology. Native Allreduce had the fastest communication in all 18 starting configurations. Sharing posterior inversion among workers produced most of the observed end-to-end acceleration. At $r=16$ and 512 frames, routing only active precision contributions reduced the median from 2,020 to 1,882 µs versus a separate dense reduction with the same balanced solves. At $r=4$ and 32 frames it increased the median from 63.7 to 82.6 µs. These figures are for active ranks 3 and 7. This control motivates distinguishing payload from latency. It does not measure a deployed cyclic code.

## 6. Conclusions and limits

For this model, the cost of propagating all posterior moments splits into an information-vector cost, a precision distribution cost and an additional term measured by restrictions enforcing agreement. Equality of the Steiner tree and directed relaxation costs certifies that a single tree suffices. A gap motivates testing coded traffic, first against a matched tree and then against simpler changes in numerical precision. The graph certificate can rule out a gain even before a simulation.

The result requires full local recovery of the latent moments, independent open precision variation, a fixed public schedule, equal link prices and local Lipschitz continuity. The statistical model permits exact elimination at each site. The argument does not convert arbitrary loopy inference into an exact sum. For general Gaussian blocks with one changing site the [supplement](SUPPLEMENT.md) obtains different charges for different requested moments. General multi-site block models, sharp digital costs with mixed private vectors and precisions, and exact one-frame attainment for arbitrary cyclic orientations remain open.
