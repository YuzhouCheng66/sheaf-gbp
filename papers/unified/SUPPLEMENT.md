# Technical supplement · Observation budgets and related Gaussian message models

**[Main manuscript](MANUSCRIPT.md)** · [Experiments](../../experiments/gaussian_routes/README.md) · [Foundations](../README.md)

This supplement uses independent section and theorem numbers. The main theorem treats full-block updates on an arbitrary physical graph. Sections 3–4 and 5.1.1 below address a different regime, one privately weighted scalar update per active site. Sections 7.1–7.10 report supporting experiments, including failure modes and the MPI controls. No result from the separate pairing study is used as evidence for this manuscript.

## Overview

Which sensor readings can a network afford if every site needs a posterior mean and full covariance? We study Gaussian belief propagation with private reliability updates and distinguish the statistical graph from the communication graph. For a shared latent model with one scalar update per selected site, the required precision coordinates are determined by a linear matroid of rank-one matrices. A two-pass tree with edge-specific restriction maps attains the minimum total traffic on a complete network even against arbitrary locally Lipschitz interactive protocols with cycles. The converse follows by removing vector-message directions from a linearized transcript and tracking dependencies in the remaining precision messages. This yields a joint sensing and routing approximation for small latent dimension. We give finite-bit bounds, characterize a separate single-update model for general Gaussian factors, and quantify the cost of balancing posterior solves. On measured signals with simulated noise a star often matches the optimum. On two compute hosts, moving precision updates to the workers performing the corresponding solves accelerates large batches relative to dense sharded collectives but slows small batches. Exact routing alone does not correct errors from a Gaussian approximation.

## 1. Which error can a route change?

Suppose a robot knows its local force and wants the uncertainty of the remaining torque. A sensor that receives only a mean can act on it but cannot determine whether the estimate is reliable. The sender must convey how its reliability changed, unless that change is already public or invisible to the requested statistic. The required message depends jointly on the measurement and the receiving site.

We use the following distinction throughout. For square-integrable data, let $m$ be the full conditional mean of a target $Y$. Let $g$ be its best affine predictor, $g_S$ the best affine predictor from the selected observations, and $g_M$ the best affine predictor from their linear messages. For a deployed affine readout $f$ of the messages, orthogonal projection onto these nested spaces gives

$$
\mathbb E\|Y-f\|^2 =
\|Y-m\|_{L^2}^2+\|m-g\|_{L^2}^2+\|g-g_S\|_{L^2}^2
+\|g_S-g_M\|_{L^2}^2+\|g_M-f\|_{L^2}^2 .
$$

The terms are irreducible noise, the nonlinear gap, the cost of incomplete observation, the loss in linear transmission and the readout error. Condition on a fixed precision profile when applying this equation to Gaussian observations. A moment-matched Gaussian law yields $g$ if its conditional mean is solved exactly. An arbitrary fitted Gaussian law may incur additional error. The displayed identity does not cover a precision-dependent nonlinear protocol under a single unconditional affine projection. The communication theorems below instead fix the target posterior and ask when it can be delivered exactly.

[The binary-tree analysis](../gbp_trees/src/main.tex) motivates this choice. For a positive binary Markov tree with noisy leaf reports, pair and triple tests can detect directions missing from the affine readout. In the weak-report star regime, $o(m^3)$ individual monomials can capture vanishing gain while one weighted aggregate has a nonzero limiting cubic gain. The [short-form model](../gbp_trees/extended/inventory.tex) compresses response groups into keyed and total counts. Both examples raise the question of which low-dimensional statistic another site can actually use. Neither implies that an exact Gaussian solve eliminates nonlinear error.

## 2. Gaussian inference with private local precision

There are $n\ge2$ sites. Given $z\sim N(0,I_r)$, the states $x_i\mid z\sim N(U_i z,H_i)$ are conditionally independent. The public $H_i$ are positive definite, and every $U_i$ has full column rank $r$. The baseline local likelihood has log density up to a constant $h_i^\top x_i-x_i^\top P_i x_i/2$. The positive definite $P_i$ are public and $h_i$ are arbitrary private vectors. A chosen site $i\in S$ receives one additional observation $y_i=a_i^\top x_i+\epsilon_i$, with conditionally independent Gaussian noise of precision $\alpha_i$. The precisions are private, varying over a product of open positive intervals. For information-gain calculations they are exogenous and independent of the states. The available directions, chosen set and communication tree are public before the observations arrive.

Every site must output its own posterior mean and full covariance block for every input. A protocol uses a finite public schedule on a tree, with continuous message maps of local inputs and previous messages. Count transmitted real coordinates on each directed link. Arbitrary local computation, public preprocessing and interaction are allowed. Counts exclude headers, setup and route discovery. A pilot telling other nodes private precisions would count as communication.

Set
$$
C_i=(H_i^{-1}+P_i)^{-1},\quad B_i=C_i H_i^{-1}U_i,\quad
v_i=B_i^\top a_i,\quad W_i=v_i v_i^\top,\quad
\beta_i=(\alpha_i^{-1}+a_i^\top C_i a_i)^{-1}.
$$
Only candidates with $v_i\ne0$ enter the design problem. Conditional on $z$ and baseline reports, the local state has mean $C_i h_i+B_i z$ and covariance $C_i$. Hence the extra observation contributes latent precision $\beta_i W_i$ and information vector $\beta_i v_i(y_i-a_i^\top C_i h_i)$. The baseline contributes $B_i^\top h_i$ and public precision $U_i^\top(H_i+P_i^{-1})^{-1}U_i$. Multiplication of these likelihoods and the prior gives the exact latent posterior. Each site's updated conditional matrix $\widetilde B_i$ still has full column rank because the new conditional covariance is positive definite.

## 3. Exact edge dimensions and the role of a sheaf

**Theorem 1 (means and full local covariances).** For each oriented edge, write $A$ for its source component after deleting the edge and $B$ for the opposite component. Define
$$
L_A=\mathrm{span}\{W_i:i\in A\cap S\},\qquad q(A)=\dim L_A.
$$
The minimum number of coordinates sent from $A$ into $B$ is $r+q(A)$. A single two-pass algorithm attains these minima on every edge.

This conclusion depends on the covariance request. With only means, the local left inverse in the following argument need not reveal the precision.

**Necessity.** Fix the inputs in $B$. At any site there, the posterior of $x_i$ has mean $\widetilde c_i+\widetilde B_i\mu$ and covariance $\widetilde C_i+\widetilde B_i G\widetilde B_i^\top$, with local coefficients known to that site. A left inverse recovers the latent posterior $(\mu,G)$. Subtracting the prior and all contributions in $B$ from $(G^{-1}\mu,G^{-1})$ identifies the entire information vector and precision contributed by $A$.

Select $q(A)$ independent matrices and vary their coefficients inside small intervals. The map $\alpha_i\mapsto\beta_i$ has positive derivative and a smooth local inverse. Independently vary a single $h_i$ in $A$ along a right inverse of $B_i^\top$. Where necessary set $y_i=a_i^\top C_i h_i$ to keep the extra information vector zero. This constructs a continuous section of an open set of dimension $r+q(A)$. All computations inside $B$, including any replies, can be simulated from its fixed inputs and its incoming transcript. Therefore the incoming transcript restricted to the section is continuous and injective. If it had fewer coordinates, padding it with zeros would contradict invariance of domain.

**Attainment.** Root the communication tree anywhere. For each directed edge, aggregate the source likelihood using its information vector and the coordinates of its precision increment in a public orthonormal basis of $L_A$. The baseline precision is cached. To send to a neighbor, a site adds its own contribution and all incoming contributions except that neighbor's. Incoming precision subspaces are contained in the outgoing one, so the required change of basis is fixed. A collect pass followed by a distribute pass computes every directed message. Each site adds the latent prior once and reads its own posterior.

**Restriction maps.** Let a local aggregate have ambient space $\mathbb R^r\oplus\mathrm{Sym}_r$. At an outgoing port with orthonormal basis matrix $Q_A$ in symmetric vector coordinates, restrict by $(b,K)\mapsto(b,Q_A^\top\mathrm{svec}(K))$. The reverse lift is exact on admissible increments. Separate the two directions as parallel edges, with possibly different stalks. Equivalently use a common directed edge stalk for the sender's outgoing aggregate and the receiver's incoming copy, with the sender restriction above and the identity on the copy. This is a graph sheaf description of the linear interface. Gaussian multiplication and marginalization still implement inference. A vector GBP implementation using identical restrictions sends identical packets. Any separation must specify the competing message constraints.

## 4. Joint design of observations, ports and routes

Let $q=q(S)$ denote the rank of the vectorized matrices for all selected sites. Write $\kappa(S)$ for the number of components of their linear matroid, with an independent singleton counted as one component and $\kappa(\varnothing)=0$. Two elements are in the same component if they are linked by a chain of minimal linear dependencies. Equivalently, split the columns into the finest blocks whose spans form a direct sum.

**Theorem 2 (minimum traffic).** If every link is available at unit cost, the best communication tree costs
$$
C_*(S)=2r(n-1)+(n-1)q+|S|-\kappa(S).
$$
The excess above the fixed mean cost is monotone submodular in the selected sites.

**Proof.** On an undirected edge the extra precision cost beyond $q$ is
$\lambda(A)=q(A)+q(A^c)-q$. It is the intersection dimension of the two spans and decomposes additively over the matroid components. A component crossing a cut contributes at least one, since zero intersection would give a finer direct sum. A tree connecting the sites of a component $D$ has at least $|D|-1$ edges on its connecting subtree. Each such edge splits $D$. Summing over components gives the lower bound even when the subtrees overlap. For equality, form a star on each component, connect the centers by an arbitrary tree and attach unused sites to centers. Every internal star edge isolates one non-coloop with intersection dimension one. All other intersections vanish. For no selected sites choose any tree.

Let $e$ be a candidate outside $S$. If $W_e$ adds a dimension, the marginal payment is $n-1$. Otherwise decompose $W_e$ along the direct sum of the current component spans. The new element merges exactly the $j$ components on which this vector has a nonzero projection in that decomposition. Indeed, expressing it in a basis assembled from component bases yields one fundamental circuit meeting precisely these components. Components outside this support retain a direct sum with the enlarged span. The marginal payment is $j$. Each old component stays inside some new component as the selected set grows. Each old nonzero projection can therefore contribute to at most one new component. The marginal cannot increase, including at transition from independence to dependence since $j\le |S|\le n-1$. This uses the single candidate per site hypothesis. Both possible payments are nonnegative. $\square$

An independent family gives the same traffic on every tree. More generally, the total routing-dependent term is bounded by $(n-1)q$. Repeated directions can be worth grouping. A generic dependence beyond ambient dimension does not on its own imply that every topology pays the same price.

**Theorem 3 (selection under two budgets).** Let $G_0$ be the baseline latent posterior covariance. With a value oracle and exact rank tests, for a cardinality budget $K$ and extra traffic budget $b$ there is a $(1-1/e)$ approximation for
$$
f(S)=\frac12\mathbb E_\alpha\log\det\left(I+
G_0^{1/2}\sum_{i\in S}\beta_i W_i G_0^{1/2}\right)
$$
over $|S|\le K$, $C_*(S)-2r(n-1)\le b$. Use the same exogenous distribution of potential reliabilities for every candidate set. This is conditional information about $z$ averaged over observed reliabilities. A finite fixed scenario average is another valid objective. No distribution-free approximation to an unknown expectation is implied.

**Proof.** At fixed precisions the determinant lemma gives marginal gain $\frac12\log(1+\beta_i v_i^\top G_S v_i)$, where the latent posterior covariance $G_S$ decreases in positive semidefinite order. Expectation preserves monotonicity and submodularity. Enumerate sets of linearly independent columns $D$ of size
$p\le \min(K,r(r+1)/2,\lfloor b/(n-1)\rfloor)$ and their partitions into $h$ nonempty blocks. Include the empty solution. For each partition, allow additional columns only inside a single block span. These spans form a direct sum and every resulting set has rank $p$ and at least $h$ components. Cap its size at
$L=\min(K,b-(n-1)p+h)$, taking integer budgets without loss. Skip $L<p$. Theorem 2 guarantees feasibility. From $D$ choose the largest marginal gain until size $L$ or exhaustion.

Take the iteration containing a basis of an optimal set and its true component partition. That iteration admits every remaining optimal element. For $L>p$ at least a fraction $1/(L-p)$ of the residual optimality gap can be earned at each greedy step, by submodularity. After $L-p$ steps the residual is at most $1/e$ of its initial value. When $L=p$ the basis already attains the optimum in this iteration. For modular gains greedy completion is exact. There are at most $\sum_p {n\choose p}\mathrm{Bell}(p)$ iterations, each requiring polynomially many oracle calls. This is practical only for small allowed rank. $\square$

**A four-site prediction.** For two identical unit information directions at the endpoints of a four-site path, extra traffic is $3+d_T(1,4)$. Two independent directions cost six regardless of route. When the only repeated pair lies at opposite ends, a budget of four admits at most one reading on this path. Reordering the same path to make the pair adjacent admits both. At budget six two orthogonal readings of equal strength beat a duplicate pair under an isotropic baseline. Exact design gains therefore need not persist at a larger budget.

**Full-block variant.** Give the nonempty set $S$ unrestricted positive definite local precision updates. Write $\tau(r)=r(r+1)/2$. At a site the derivative of the latent likelihood precision in a local perturbation $D$ is $\widetilde B_i^\top D\widetilde B_i$. Full column rank makes this onto all of $\mathrm{Sym}_r$. Theorem 1's argument now charges $\tau(r)$ on a directed edge exactly when its source side intersects $S$. Total traffic becomes
$$
2r(n-1)+\tau(r)\big(n-1+|E(T[S])|\big),
$$
where $T[S]$ is the minimal connecting subtree. An allowed unit-cost graph therefore gives an unweighted Steiner problem. Any connecting subtree can be extended to a spanning tree without adding edges to its terminal hull. If either one site or every site changes precision, the cost is constant across trees. Intermediate active sets allow strict savings.

## 5. Beyond one shared latent variable

We now fix an arbitrary public positive definite block precision $J_0$ and arbitrary private block information vectors $h_i$. A sheaf edge can contribute $\frac12\|R_{ie}x_i-R_{je}x_j\|_{\Lambda_e}^2$ to the negative log density. Local anchoring ensures a proper Gaussian. The statistical graph and the communication tree may differ. In particular a tree protocol must preserve interactions between distinct branches when the statistical graph has loops.

**Theorem 4 (one private update, any covariance requests).** Let $J=J_0+E\Delta E^\top$, where $E$ is public, supported at site $s$, and the private $\Delta$ ranges over an open subset of the positive definite cone. Every site needs its mean and specified $\mathrm{tr}(F_{ia}(J^{-1})_{ii})$ for public symmetric matrices $F_{ia}$. Root the tree at $s$. For a child subtree $B$ and its complement $A$ define
$$
C=J_0^{-1},\quad D_i=C_{i,:}E,\quad
r_e=\mathrm{rank}(J_{0,BA}),\quad q_B=\dim \mathrm{span}\{D_i^\top F_{ia}D_i:i\in B\}.
$$
Exactly $r_e$ real coordinates suffice and are necessary toward the root. Exactly $r_e+q_B$ suffice and are necessary away from it. Empty requests give $q_B=0$.

**Proof of the lower bound.** Write $J_{0,BA}=UV^\top$ with full column factors of width $r_e$. Fix $h_B=0$. Woodbury gives the covariance correction $D_i M D_i^\top$ to subtract from $C_{ii}$, where $M=(\Delta^{-1}+E^\top C E)^{-1}$. The image of the latter map is open since its inverse is smooth there. Choose a local affine right inverse for $q_B$ independent output functionals of $M$. Independently prescribe $u\in\mathbb R^{r_e}$, set $m_A=(V^\top)^\dagger u$, $m_B=-J_{BB}^{-1}Uu$ and choose $h_A=J_{AA}m_A+J_{AB}m_B$. This realizes the prescribed posterior and fixed $h_B$. The downlink must thus distinguish an open set of $r_e+q_B$ parameters as in Theorem 1. For the reverse direction fix $\Delta$ and $h_A=0$ and interchange the two sides for the means. Zero-rank cuts require no cross information.

**Attainment.** For any branch $B$ its interaction with $A$ factors through $U^\top x_B$. Toward the root, send the mean of that interface under the branch law with exterior cross terms removed and the principal precision retained. Its covariance is public since $s\notin B$. A site combines these Gaussian laws with its local likelihood and **all cross interactions**. To see sufficiency, an interaction between distinct branches lies in the column space of the first port and the row space of the second by their cut factorizations. The parent port restricted to a child likewise lies in that child's port span. Thus the local node and child ports form a sufficient block for Gaussian elimination. Unobserved orthogonal coordinates can be integrated out once. The root solves its block with its private update. Return the exterior posterior port mean to each child. The conditional interior mean is affine in that exterior port, so evaluating it at the received mean gives the unconditional posterior mean by iterated expectation. Repeat outward. This computation is exact clustered Gaussian message passing and can involve dense local solves.

For covariance requests, the root sends the inner products of $M$ with an orthonormal basis of the requested subspace of each child. A descendant's space is contained in its parent's space. A change of coordinates recovers all outgoing coefficients and all local answers. The additional dimensions therefore attain $q_B$ simultaneously. $\square$

**Corollary (reusable cavities).** Suppose the message from $A$ must be computed without inputs from $B$ and remain sufficient for every possible outside information vector. Put $Q=J_{0,AA}$ and $t_e=\mathrm{rank}(V^\top Q^{-1}E_A)=\mathrm{rank}(C_{B,:}E)$, by block inversion. Then that message needs $r_e+\tau(t_e)$ coordinates. Indeed it supplies the cavity mean $\eta=V^\top J_{AA}^{-1}h_A$ and covariance $M_A=V^\top J_{AA}^{-1}V$. Since the response on $B$ is
$$
(J_{BB}-U M_A U^\top)^{-1}(h_B-U\eta),
$$
every reusable message must distinguish both its slope and intercept. Full column rank of $U$ identifies $(\eta,M_A)$. The covariance change is supported on the range of $Z=V^\top Q^{-1}E_A$. Writing $Z=LR$ with $L$ full column rank and $R$ full row rank, the map $N\mapsto RNR^\top$ has a linear right inverse. Using the local Woodbury inverse as above produces an open section of dimension $\tau(t_e)$. The free $h_A$ gives the remaining $r_e$ coordinates. The same block elimination with this reduced precision payload attains the bound. A diagonal or discrete update family need not meet this dimension.

**Finite precision.** For fixed trees and compact parameter sets containing a neighborhood of the lower-bound sections, the exact dimension $k$ in each tight result yields a leading per-direction budget $k\log_2(1/\varepsilon)+O(1)$ for deterministic fixed-length messages and uniform absolute output error $\varepsilon$ as $\varepsilon\downarrow0$. Indeed on a smaller section the local output coordinates have a Lipschitz inverse, so a separated packing has order $\varepsilon^{-k}$ points. For reusable cavities use a finite affine basis of outside inputs to identify the response. Conversely all exact local maps above can be chosen smooth in a neighborhood of the compact reachable inputs, with fixed public bases and positive eigenvalue margins. Round transmitted coordinates on a bounded grid of spacing $c\varepsilon$. Propagating local Lipschitz bounds over a finite schedule bounds the output error by $\varepsilon$ for sufficiently small $c$ and $\varepsilon$. The constants can depend on depth and conditioning. This statement does not prescribe a particular bit depth for deployment.

## 5.1 Can a network with cycles beat a tree?

For the common latent model in Section 2, each site can recover the latent natural parameters from its local posterior and its private input. After subtracting known terms these parameters are $Y=\sum_i X_i$. Each private contribution $X_i$ contains a relatively open patch in an affine translate of a public linear space $L_i$. The information vector contributes $r$ coordinates. A scalar precision update adds its direction $W_i$, a full update adds $\mathrm{Sym}_r$, and a static site adds nothing else. The explicit sections in Sections 3–4 let the sites vary their patches independently.

**Theorem 5 (total traffic on any connected graph).** Put $d_i=\dim L_i$, $D=\sum_i d_i$, $d=\dim\sum_i L_i$ and $d_{-i}=\dim\sum_{j\ne i}L_j$. On compact input sets containing the product of small sections described above, every deterministic point-to-point protocol with public fixed message lengths and schedule that recovers all required local posterior parameters with uniform error $\varepsilon$ uses at least
$$
\max\{D+(n-2)d,\ \sum_i d_{-i}\}\log_2(1/\varepsilon)-O(1)
$$
bits in total. There is no restriction on routing or interactivity. Simultaneous recipients are charged separately. The constant may depend on the fixed model, graph size and conditioning. This bound concerns traffic rather than time or maximum edge load.

**Proof.** Work on a small closed product of local coordinate boxes. Pull each box back to the original Gaussian inputs by the local sections. The maps recovering $Y$ from each local answer and local inputs are uniformly Lipschitz in the answer on a neighborhood of the compact exact outputs. Indeed the updated conditional matrices have uniformly positive minimum singular values and the posterior covariances are uniformly positive definite there. Thus each site obtains $Y$ to error at most $L\varepsilon$ for a model-dependent $L$ and small enough $\varepsilon$.

Let sites independently sample uniform grids of spacing $c\varepsilon$ in orthonormal local coordinates, $c>2L$. Write $T$ for the whole transcript and $T_i$ for the sublist of messages incident to $i$. A fixed $T_i$ determines $X_i$. Otherwise, substitute the local input from a second realization with identical $T_i$ into the first realization. By induction through the public schedule all other sites keep their inputs and messages, and the substituted site sees precisely its second incident transcript. Another site therefore produces the same estimate of two sums more than $2L\varepsilon$ apart, a contradiction. Consequently $T$ determines all independent inputs and is itself determined by them. In bits,
$$
H(T)=\sum_i H(X_i)=D\log_2(1/\varepsilon)+O(1).
$$

Let $Z$ be the index of the mesh-$\varepsilon$ cell containing $Y$ in its $d$-dimensional affine hull. We have $H(Z\mid T)=0$ and $H(Z\mid T_i)=O(1)$ since $T_i$ determines the local input and hence an estimate within $L\varepsilon$. Crucially,
$$
H(Z)\ \ge\ d\log_2(1/\varepsilon)-O(1).
$$
Choose $d$ independent columns among all local bases. Conditional on every other grid coordinate, the remaining sum is an invertible affine image of $d$ independent uniform grid coordinates. A cell has only a bounded number of preimages, proving the inequality. Boundedness of the box gives the matching upper bound by counting the cells it meets.

Each message occurs in two incident transcripts. By the chain rule in schedule order, conditioning each transcript term on the entire earlier global transcript can only decrease it. Thus $\sum_i H(T_i\mid Z)\ge 2H(T\mid Z)$. If $b_i$ bits enter site $i$, its sent messages are determined from the received ones and $X_i$. Hence
$$
\begin{aligned}
\sum_i b_i
&\ge\sum_i H(T_i\mid X_i)=\sum_i H(T_i)-H(T)\\
&\ge nH(Z)+2H(T\mid Z)-H(T)-O(1)\\
&=H(T)+(n-2)H(Z)-O(1).
\end{aligned}
$$
Separately, with $X_i$ fixed, the same independent-column argument on the other sites gives $b_i\ge H(Z\mid X_i)-O(1)\ge d_{-i}\log_2(1/\varepsilon)-O(1)$. This proves both bounds. $\square$

**When tree routing is globally optimal.** For nonempty full-block updates the first coefficient is $2r(n-1)+(n+|S|-2)\tau(r)$. If the allowed subgraph induced by $S$ is connected, a tree can attain that coefficient. When it is disconnected the excess of the best tree above this lower bound is $\tau(r)$ times the minimum number of Steiner vertices. The main manuscript gives a sharper locally Lipschitz converse and an exact amortized formula for this case. The digital lower bound here uses different assumptions. For scalar probes on a complete network, the difference between the tree coefficient and the first lower bound is $q-\kappa(S)$. In particular, when each component has rank one the proposed tree is optimal to leading order even among interactive protocols with cycles. In the homogeneous case the first coefficient reduces to the familiar $2(n-1)d$ of [all-reduce](https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf). [Computation rate](https://arxiv.org/abs/2602.22482) with per-link bandwidth limits is a different objective.

**A ceiling on gains over a star.** Let $m$ count components with at least two selected columns. If $m>0$, choosing a star center in one of them pays exactly $m-1$ more than Theorem 2. In a star every cut isolates one site. Its intersection term is one precisely for a selected non-coloop at a leaf. For $m=0$ all trees tie. Since $m\le q$, the relative advantage over the best star is at most $(q-1)/[(n-1)(2r+q)]$ when $m>0$. This small difference matters at a hard budget only if the optimal selection is otherwise infeasible. In particular our theory cannot predict a large generic improvement over a freely placed star for a fixed set of scalar measurements.

### 5.1.1 Sharp optimality with locally Lipschitz messages

The rank-one observation case admits a stronger converse. It controls arbitrary feedback, including mixing the precision and information-vector coordinates. A cut-by-cut converse alone cannot be summed over a network with cycles.

**Theorem 5A.** Under the scalar assumptions of Theorem 1, suppose all local message and readout maps are locally Lipschitz on open neighborhoods of the states encountered. Let $F$ be the minimum number of edges of a forest in the allowed undirected network connecting every matroid component internally. Different components may use the same connected tree. The total number of transmitted real coordinates in any exact protocol with a public fixed schedule is at least
$$
2r(n-1)+(n-1)q+F \ \ge\ 2r(n-1)+(n-1)q+|S|-\kappa(S).
$$
Thus on a complete network the optimum in Theorem 2 holds even among locally Lipschitz protocols allowed to use cycles. The comparison class in Theorem 3 thus includes these protocols, with the topology and observation set fixed before the private data arrive. A sparse network need not attain the forest bound.

**Proof.** Restrict local inputs to the smooth product sections in Theorem 1. At every site, the posterior and the local input recover the sum of all private contributions by a smooth inverse. All composite messages as functions of the original section coordinates are locally Lipschitz. By Rademacher's theorem they are simultaneously Fréchet differentiable at some interior point. A local function itself could be nondifferentiable at the intermediate state. To justify the reduction, consider any direction annihilating the differentials of the local input and all previous received messages. Their variation under displacement $t$ in this direction is $o(|t|)$. By local Lipschitz continuity the outgoing message also changes by $o(|t|)$. Its differential row therefore belongs to the span of those previous local rows. The same holds for the recovered output. Replacing each operation in schedule order by such a linear combination constructs a linear point-to-point protocol with the same edge dimensions and schedule for the map
$$
Y:(a,t)\longmapsto \left(\sum_i a_i,\ \sum_{i\in S}t_i W_i\right),
\qquad a_i\in\mathbb R^r,\quad t\in\mathbb R^{|S|}.
$$
We prove the bound for this linear protocol. Set $d=r+q$, $d_i=r+\mathbf1_{i\in S}$ and let $b_i$ be the number of incoming scalars at $i$.

All crossing messages of a cut together determine the sum of inputs on either side. To prove the kernel statement, suppose a perturbation makes every crossing message zero. Replace the inputs on one side by zero. By induction through the schedule all crossing messages remain zero, the unchanged side sees its original messages, and the replaced side sees only zeros. The output on the replaced side is zero, forcing the sum on the unchanged side to vanish. Applied to singleton cuts, this also proves that the entire transcript has full input rank.

Let $R_i$ span the local coordinates and all incoming rows, so it contains the outgoing rows and all output rows. Let $V_i$ be its restriction to $\ker Y$. Since the annihilator of this kernel has dimension $d$ and lies in $R_i$,
$$
d_i+b_i\ge\dim R_i=d+\dim V_i.
$$
The pure-vector subspace $L=\{t=0,\ \sum_i a_i=0\}$ has dimension $h=(n-1)r$. Select $h$ individual message rows forming a basis when restricted to $L$. Let $K$ be their common kernel inside $\ker Y$, and let $V_i'$ denote the restriction of $V_i$ to $K$. Each selected row vanishes on $K$ and belongs to both endpoint spaces, and these rows are independent on $L$. Thus
$$
\sum_i\dim V_i\ge 2h+\sum_i\dim V'_i.
$$
Projection of $K$ onto the precision coordinates is an isomorphism onto $\ker [\mathrm{svec}(W_i)]_{i\in S}$. Indeed every precision dependency can be uniquely supplemented by a vector in $L$ to kill the selected rows. In particular $\dim K=|S|-q$.

Take the subgraph of links with some transmitted row nonzero on $K$. Every cut splitting a matroid component has a precision dependency with nonzero partial sum, by the nontrivial intersection of the two spans. Lift that dependency to $K$. If no link of this subgraph crosses the cut, the preceding cut argument forces this partial sum to vanish, a contradiction. Thus a spanning forest of the subgraph has at least $F$ edges. To see $F\ge |S|-\kappa(S)$, discard forest components containing no selected site. The remaining connected trees contain at least $|S|$ vertices and number at most $\kappa(S)$, since each matroid component stays together. The edge count is the vertex count minus the number of connected trees. For each forest edge choose one nonzero restricted message row. Its copies with opposite signs at the endpoints give a kernel vector of
$$
\bigoplus_i V'_i\longrightarrow K^*,\qquad (v_i)_i\mapsto\sum_i v_i .
$$
These vectors are independent by deleting leaves one at a time. The map is onto by full transcript rank. Hence $\sum_i\dim V'_i\ge |S|-q+F$. Summing the bounds on $b_i$ proves the claim. $\square$

**Sparse graphs with one dependency.** If the only nonsingleton component is a circuit, every cut splitting it costs exactly one extra coordinate. An optimal Steiner tree connecting the circuit, extended to a spanning tree, attains Theorem 5A on any connected graph. The same argument applies to one parallel class with the remaining columns independent of that class and one another. By contrast, a generic high-rank component can have cut intersections larger than one.

### 5.1.2 A sharper finite-bit converse

The preceding derivative proof does not apply to digital messages. In Theorem 5's scalar setting, however, the first coefficient can be increased by
$$
\sum_{D:\, |D|>1}(2q_D-|D|)_+,
$$
where $D$ ranges over matroid components and $q_D$ denotes their rank. The remaining gap to the optimal complete-network tree coefficient is at most $\sum_{D:\, |D|>1}\min(q_D-1,|D|-q_D-1)$. In particular the tree is optimal to leading order for any combination of independent singletons, parallel classes and circuits, even with arbitrary digital interaction.

**Proof.** Rescale each nonzero precision direction to unit norm and absorb its scale into the coefficient. Use independent grids in the information and scalar precision coordinates, and write $L_\varepsilon=\log_2(1/\varepsilon)$. Let $A$ be the union of nonsingleton components with $2q_D>|D|$. Write $t_A$ for their private scalar coefficients. Since $T_i$ determines $t_i$ for $i\in A$, conditional transcript covering gives
$$
\sum_i H(T_i\mid Z)\ge \sum_{i\in A}H(t_i\mid Z)+2H(T\mid Z,t_A)
=2H(T\mid Z)+\sum_{i\in A}H(t_i\mid Z)-2H(t_A\mid Z).
$$
Removing a single nonsingleton element preserves rank. Hence $H(Z\mid t_i)\ge dL_\varepsilon-O(1)$ by the independent-column argument, and $H(t_i\mid Z)\ge L_\varepsilon-O(1)$ by $H(Z)\le dL_\varepsilon+O(1)$. For any subset $A$ containing no coloop, put $\Delta_A=q(S)-q(S\setminus A)$. Fixing $t_A$ restricts the sum to a translate of $\mathbb R^r\oplus L_{S\setminus A}$ of dimension $d-\Delta_A$. A bounded patch of this affine plane meets at most $O(\varepsilon^{-(d-\Delta_A)})$ ambient grid cells, uniformly over the translate. Indeed cover the patch inside the plane by radius-$\varepsilon$ balls, each of which meets at most a fixed number of ambient cells. Hence $H(Z\mid t_A)\le (d-\Delta_A)L_\varepsilon+O(1)$. Combining this **upper** bound and the unconditional **lower** bound on $H(Z)$ from Theorem 5 gives
$$
H(t_A\mid Z)=H(t_A)+H(Z\mid t_A)-H(Z)\le (|A|-\Delta_A)L_\varepsilon+O(1).
$$
For the specified union of components $\Delta_A=\sum_{D\subseteq A}q_D$ by the direct sum decomposition. One can therefore use the larger improvement $\max_{A\text{ containing no coloop}}\{2(q(S)-q(S\setminus A))-|A|\}$. The stated component choice is a special case. Subtracting from the tree coefficient component by component gives the stated gap. $\square$

## 5.2 Nearly parallel measurements and finite bits

A small rotation can change algebraic rank. We therefore ask for the communication cost of a uniform accuracy target at finite resolution. Center each local natural contribution in a known box model $X_i=G_i u_i$ with $\|u_i\|_\infty\le 1$. For scalar updates the generator columns can be a scaled information-vector basis and the symmetric vectorization of $W_i$ scaled by half the allowed range of $\beta_i$. Public center terms cost nothing. Assume the whole product box is attainable, with the stable local inverses used in Theorem 5. Alternatively take reconstruction of the total natural parameter itself as the task. Write $p$ for the ambient dimension, $M$ for the total number of columns, $G_A$ for the concatenation on one side of a cut, and
$$
F_\varepsilon(A)=\tfrac12\log_2\det(I+\varepsilon^{-2}G_A G_A^\top).
$$

**Theorem 6 (a spectrum-dependent cost).** For recovery of the sum to Euclidean error at most $\varepsilon$, every directed cut of a tree needs at least $F_\varepsilon(A)-p/2$ bits from $A$. A single two-pass protocol uses at most
$$
F_\varepsilon(A)+p\left[2+\log_2\big(1+(n-1)\sqrt{pM}\big)\right]
$$
bits in that direction on every edge. The bounds hold uniformly in the singular values, including exactly zero. For local Gaussian outputs replace $\varepsilon$ by the corresponding constant multiple using the forward and inverse Lipschitz bounds on compact, well-conditioned sets.

**Proof.** Fix the opposite inputs. The possible sums contain a translate of the ellipsoid $G_A\mathbb B_2$. Project to the axes with singular values $\sigma_j>\varepsilon$. Each incoming transcript permits one reconstruction, so volume comparison with balls of radius $\varepsilon$ gives at least $\sum_j\log_2^+(\sigma_j/\varepsilon)$ bits, taking the contribution at zero to be zero. This differs from $F_\varepsilon(A)$ by at most $p/2$.

For the upper bound choose a full orthonormal left singular basis $U_A$ for each directed cut. The true coordinate on axis $j$ has absolute value bounded by $a_j=\|(U_A^\top G_A)_{j,:}\|_1\le\sqrt{M}\sigma_j$. Set $\delta=\varepsilon/((n-1)\sqrt p)$. Add decoded inputs in ambient coordinates and project onto the outgoing basis. Clamp to the true intervals and quantize each coordinate to the midpoint of one of $\max(1,\lceil a_j/\delta\rceil)$ equal cells. Clamping cannot enlarge the error from the true vector and the quantization adds at most $\sqrt p\,\delta$. Induction from the leaves bounds the error of any site's total by $(n-1)\sqrt p\,\delta$. Re-expansion before projection avoids any assumption that truncated singular bases are nested. Fixed binary codes use at most $\log_2^+(\sigma_j/\varepsilon)+2+\log_2(1+(n-1)\sqrt{pM})$ bits per axis. $\square$

The increment of $F_\varepsilon$ on adding a block is a log determinant with the inverse of the preceding positive definite sum, hence it is submodular. The undirected charge $w(A)=F_\varepsilon(A)+F_\varepsilon(A^c)$ differs by the constant $F_\varepsilon(V)$ from a normalized symmetric submodular cut function. On a complete network an exact minimum-sum tree for these proxy charges can be found from a [Gomory–Hu tree for symmetric submodular functions](https://www.sciencedirect.com/science/article/pii/S0890540119300951). To see this, match each of its edges to a distinct edge on the corresponding endpoint path in any competing tree. Such a matching exists by Hall's theorem because any subset of the first tree's edges is a forest and its connecting paths must contain at least that many edges. The matched cut separates the endpoints and costs at least the minimum cut realized by the first edge. Summing proves optimality for the proxy. Applying Theorem 6 on both trees yields an additive $O(np\log(npM))$ comparison with the best tree at fixed resolution. This is an additive guarantee for equal link costs, not a small relative error at low precision.

## 5.3 When Gaussian likelihoods meet a discrete prior

The same linear operations explain one way past the nonlinear gap in Section 1. Replace only the latent prior in Section 2 by a known distribution with finite support $\mathcal Z$ and positive masses there. As functions on $\mathcal Z$, some Gaussian log-likelihoods now coincide up to a constant. Define the linear restriction
$$
R(b,K)=[z\mapsto b^\top z-z^\top K z/2]\quad \text{in }\mathbb R^\mathcal Z/\mathrm{span}\{\mathbf 1\}.
$$
Let $\mathcal L_A=\mathbb R^r\oplus L_A$ denote the source-side space of private likelihood changes.

**Proposition 7 (support-dependent messages).** With local means and full covariances required, the exact directional cost in the continuous tree model is $\dim R(\mathcal L_A)$. The same tree procedure attains all these costs, now with a discrete final normalization.

**Proof.** At each cut aggregate in a public basis of $R(\mathcal L_A)$. Linearity and inclusion under adding sites permit the collect and distribute passes of Theorem 1. At a receiver, combining the public terms and evaluating the normalized weights on $\mathcal Z$ gives both latent moments. The conditional Gaussian formulas then give the local moments. Conversely the local moments recover the first and second latent moments by the full-column-rank argument. These determine expectations of every quadratic statistic on $\mathcal Z$. In a basis of the image modulo constants, the gradient of the log partition function is precisely the vector of the basis expectations. Its Hessian is the covariance of the basis functions. It is positive definite because every nonzero combination is nonconstant on a set of positive mass. Thus the gradient is injective, the familiar [minimal exponential family argument](https://people.eecs.berkeley.edu/~jordan/sail/readings/wainwright-jordan-fnt.pdf). Holding the receiving side fixed identifies the source's entire quotient statistic. Compose Theorem 1's section with a right inverse on the image and apply invariance of domain. $\square$

For the complete spin cube $\{-1,1\}^r$, each $z_j^2=1$ while the linear and distinct pair monomials are independent modulo constants by sign orthogonality. Delete the diagonals of the $W_i$ before computing precision ranks. Columns that vanish are omitted for communication, even if their measurements have useful linear terms. Theorems 2 and 5A apply to the remaining columns. Computing exact moments may require summing over $2^r$ states. The Gaussian log determinant in Theorem 3 is not the information gain for this prior. We do not apply the cube formula to arbitrary binary Markov trees with local observation models.

## 5.4 Which site should do the posterior solve?

A collection of workers can combine likelihoods cheaply yet invert the same matrix many times. We therefore study the cost of moving a posterior computation to a lightly loaded site. We distinguish a two-stage implementation from the unrestricted protocols above.

**Proposition 8 (load and communication).** Consider $B$ independent input frames with fixed public active sets $S_f$ of size $k_f\ge 2$ in the full-block variant. All likelihoods can vary independently across frames. Every site wants every latent posterior mean and covariance. For a complete network and public assignment, one owner per frame forms the latent posterior from its natural parameters. After this first stage, each site keeps its own original inputs and the solutions it owns. All other first-stage information is discarded. The second stage disseminates the solutions. Allow arbitrary continuous interaction within each stage, including coding across frames, on a fixed public schedule. Site $i$ may own at most $c_i$ frames, with nonnegative integer capacities summing to at least $B$.

Let $\nu$ be the largest number of frames that can be assigned to active owners within capacities. This is a capacitated bipartite matching with incidence $i\in S_f$. The minimum total traffic is
$$
\sum_f \left[2r(n-1)+(n+k_f-2)\tau(r)\right]+\tau(r)(B-\nu).
$$
For constant $S_f=S$ the excess term is $\tau(r)\max(0,B-\sum_{i\in S}c_i)$.

**Proof.** For site $i$, fix all other sites' inputs and its own inputs on frames it owns. The transcript of messages sent by $i$ in stage one must distinguish its contributions on every other frame. Otherwise the other workers can simulate identical views and obtain identical posterior parameters, which recover identical sums. The independent open sections and invariance of domain therefore charge $r+\tau(r)\mathbf1_{i\in S_f}$ per nonowned frame to this site's sent messages, even if these frames are encoded together. Conversely direct delivery to the owner attains the sum.

For stage two fix site $i$'s retained data. Every frame it does not own has some other active source, so both natural parameters of that frame can vary over an open set of dimension $r+\tau(r)$ independently across those frames. Site $i$ must distinguish them from the incoming transcript, which costs at least their total dimension. Sending each answer directly attains equality. This argument uses the reset between stages. Adding both stages gives the base cost plus $\tau(r)$ for each frame assigned to an inactive owner. A maximum active assignment leaves enough capacity to place the remaining frames at arbitrary sites. No unmatched frame can have an active neighbor with unused capacity. $\square$

The penalty requires at least two active sites per frame. For a sole active site and an external owner, the site's known private precision saves the extra return payload. With persistent temporary state, a nonowner could also keep an aggregated precision for the next stage. No load penalty is claimed for unrestricted distributed algorithms.

This formula refines the full-block case for a specific computational pipeline. It counts application coordinates. A collective implementation may use different physical routes, redistribute load, or save latency by sending more than this minimum.

## 6. Comparisons and limits

**Prior work.** [Data fusion with minimal communication](https://www.mit.edu/~jnt/Papers/J053-94-luo-fusion.pdf) already treats Gaussian observations with covariance known privately to a sensor. [Distributed algebraic computation](https://www.mit.edu/~jnt/Papers/J047-93-luo-algebr.pdf) studies communication bounds including matrix inversion under specific protocol assumptions. [Distributed junction trees](https://ai.stanford.edu/~paskin/pubs/PaskinGuestrinMcFadden2005.pdf) provide message-passing implementations. [Tree quasi-separable matrices](https://arxiv.org/abs/2402.13381) connect fixed matrix actions to off-diagonal block ranks. These are important precedents for the fixed-precision portion of the argument.

[Near-optimal sensor placements](https://www.cs.cornell.edu/info/people/kleinber/ipsn06-placement.pdf) studies informativeness and communication together. [Minimum cost data aggregation](https://authors.library.caltech.edu/records/8vtbw-cap69) connects inference at a fusion center with Steiner trees. [Optimum communication spanning trees](https://epubs.siam.org/doi/10.1137/0203015) addresses traffic-based tree design, and [submodular knapsack](https://arxiv.org/abs/1902.10172) covers broader cost models. Our specific question concerns an all-receiver posterior, private reliability and a traffic constraint induced by the dimension of exact messages. The claim to evaluate is the combined characterization and selection guarantee under these assumptions. We make no priority claim for Gaussian elimination, routing by itself, matrix rank tests, or log-determinant submodularity.

| Prior setting | What is held fixed here | Further question |
|---|---|---|
| [Luo and Tsitsiklis, two sensors and fusion center](https://www.mit.edu/~jnt/Papers/J053-94-luo-fusion.pdf) | Continuously varying private reliability | What is the minimum for *all* receivers with arbitrary feedback? |
| [Abelson, derivative communication bounds](https://publications.csail.mit.edu/lcs/pubs/pdf/MIT-LCS-TM-102.pdf) | Linearization as a lower-bound tool | How do dependencies among precision directions force a forest of residual messages? |
| [Bandwidth-optimal all-reduce](https://www.cs.fsu.edu/~xyuan/paper/09jpdc.pdf) and [sparse collectives](https://arxiv.org/abs/1802.08021) | Combining sums and exploiting zeros are established techniques | What exact cost is induced by a public family of overlapping private subspaces, and by balanced posterior assignments? |
| [Tree quasi-separable matrix actions](https://arxiv.org/abs/2402.13381) | Off-diagonal ranks for the fixed mean map | How does a changing covariance interact with a specified set of posterior requests? |
| [Sensor placement](https://www.cs.cornell.edu/info/people/kleinber/ipsn06-placement.pdf) | Submodular Gaussian information gain | Which observations can be purchased under the optimized two-way communication charge? |

**When will rewiring fail?** Fixed Gaussian factors give the same exact posterior on all communication trees. A change in MSE at equal precision and unlimited communication signals approximation, a different model, or a bug. A link limit instead changes which posterior can be provided with which observations. A calibrated observation is more useful if the recipient can also learn the corresponding change in precision. Depending on the application, preprocessing, transmission of the active set, topology changes, control packets, conditioning and congestion may offset savings. Total coordinates do not determine latency.

**General private updates.** For independent block updates $E_j\Delta_j E_j^\top$ at several sites, a useful test is available even outside the latent family. Across $A\to B$, let $\ell$ be the maximum rank over interior profiles of the Jacobian of the requested covariance functionals in $B$ with respect to precision changes in $A$. At $\Sigma=J^{-1}$ the Jacobian block for request $(i,a)$ and site $j$ is the functional with symmetric matrix $-E_j^\top\Sigma_{ji} F_{ia}\Sigma_{ij} E_j$. The directional cost lies between $r_e+\ell$ and $r_e+\tau(t_e)$, with $t_e$ computed using the concatenated update maps on the source side. For the lower bound fix the receiver-side inputs at a maximizing profile. An invertible minor and the inverse function theorem give a section of dimension $\ell$, and the same mean construction as in Theorem 4 adds $r_e$ independent coordinates. For the upper bound use the block-diagonal update in the Woodbury cavity construction, separately in both directions. These bounds need not coincide. In particular the lower bound for means alone does not justify charging for a full reusable covariance message.

## 7. Evidence

### 7.1 Can routing repair a nonlinear approximation?

[Binary tree replay](../../experiments/gaussian_routes/results/binary.json) uses 15 spins, uniform root, edge correlation 0.8, noisy Gaussian reports at all sites, two precision regimes at one internal node and 32,768 samples per regime. The actual spin covariance equals that of a tree of linear innovations with coefficient 0.8 and variance $1-0.8^2$. Adding diagonal observation precision gives the exact best affine estimator at each profile. The received Gaussian outputs agree across routes to numerical precision.

| Communication tree | Mean coordinates | Means and variances | Scalar-hops for both on a physical line |
|---|---:|---:|---:|
| Original tree | 28 | 42 | 189 |
| Same shape, permuted labels | 54 | 68 | 387 |
| Path in node order | 70 | 84 | 84 |
| Star centered at source | 28 | 42 | 276 |

On the root, mean-square gaps from exact discrete BP were $0.06341\pm0.00043$ and $0.07813\pm0.00052$ (Monte Carlo standard errors). Exact discrete BP uses 28 scalar messages on the original tree. Enumeration of the spin law and Gaussian moments gives population root MSE 0.461535 for the matched Gaussian estimate $g$ averaged over the two regimes. A local readout $g+\beta(g^3-\alpha g)$ with $\alpha=1.09239$, $\beta=-0.37921$ reduces this to 0.427227. This finite example tests the distinction underlying the earlier [tree experiments](../../experiments/gbp_trees/). The observation model here differs from the weak-report asymptotic theorem.

### 7.2 Does the best tree depend on what is requested?

Take three sites $s,c,l$ and separate matching channels of widths $4,3,4$ on $sc,sl,cl$. Each edge projects to its own coordinates. Use unit precision diagonal and matched cross terms $-1/2$. A private full precision increment at $s$ can couple its seven coordinates. A budget of two physical links allows three trees. The exact paired counts and the [measured packet lengths](../../experiments/gaussian_routes/results/triangle.json) coincide.

| Center | Means | Means + diagonal | Means + local covariance | Reusable cavities |
|---|---:|---:|---:|---:|
| c | 28 | 38 | 50 | 62 |
| s | 30 | 37 | 46 | 46 |
| l | 30 | 41 | 56 | 68 |

For example, when $s$ is a leaf, the combined $c,l$ request needs $\tau(4)+\tau(3)=16$ covariance coordinates across the first link. A reusable cavity carries $\tau(7)=28$, including 12 cross terms. If all three physical links are free, direct two-way mean exchange on the separated channels takes only 22 real coordinates. The result is a strict ordering reversal under a link constraint.

### 7.3 Do the counts matter on measured signals?

We use [Multiple Features](https://doi.org/10.24432/C5HC70) with three train-fitted scores per view and [SARCOS](https://gaussianprocess.org/gpml/data/) with four coordinates per joint including torque. We remove the 4,449 input matches to the official SARCOS test set before splitting off validation data. The task is reconstruction under simulated Gaussian noise, with precision one at each coordinate and a private local update $0.1I+LL^\top/d$ for an independent standard Gaussian $d$ by $d$ matrix $L$. No actual robot network is observed. [Data preparation](../../experiments/gaussian_routes/real_data.py) and the [protocol](../../experiments/gaussian_routes/PLAN.md) specify the inputs and controls.

With maximum degree three, the exact subset dynamic program charges an edge according to its child set using Theorem 4. On a complete candidate graph, each nonempty branch chooses one root and partitions the remaining vertices into at most two subbranches. At the global root at most three are permitted. For a fixed degree bound this takes $O(3^n+n2^n)$ arithmetic operations by memoizing subset-and-slot states. At site zero on the primary split, scores agree with exhaustive enumeration of 1,170 six-site and 14,070 seven-site trees at that cap.

| Fold 0, dense prior | Requested means + variances | Reusable | Uncached | Centralized traffic | MSE | Stale MSE |
|---|---:|---:|---:|---:|---:|---:|
| [Six views](../../experiments/gaussian_routes/results/mfeat0.json) | 60 | 72 | 180 | 63 | .344121 | .406750 |
| [Seven joints](../../experiments/gaussian_routes/results/sarcos0.json) | 106 | 132 | 380 | 108 | .298036 | .359462 |

In each case 64 rows per site are tested. A dense prior uses 90% sample covariance and 10% identity. Centralized traffic counts moving the local information vectors to the source and returning means and variances on a separately optimized tree. Ignoring precision updates while retaining information vectors changes the inference model. It accounts for the stale gap. It would be incorrect to credit this gap to rewiring. A mean-optimal tree can also minimize variance traffic here. Other mean-optimal trees use up to 66 and 116 coordinates for site zero. Reducing the fitted covariance to rank two plus diagonal makes every tree tie, with MSE increasing to .404430 and .389627.

Across eight splits, 100 configurations and 6,400 item runs including overlapping signals, the maximum absolute disagreement with the centralized Gaussian solution was $1.43\times10^{-14}$ or less. On 200 spot checks synchronous undamped block GBP on the original graph hit the 40-round cap 35 times. In a one-process simulation on a CPU, median site times for the dense prior were 526 and 609 microseconds (sum of median mean and variance times). Setup alone took 2.92 and 3.56 milliseconds. Dense inversion on resident data took 19 and 28 microseconds. These are implementation costs, excluding network latency.

### 7.4 When do multiple updates remove the tie?

In an [exploratory follow-up](../../experiments/gaussian_routes/MULTI.md) we keep the rank-two fit but change two or three local precision blocks. Require full local covariance. We enumerate all 81 and 117 spanning trees on artificial ring graphs with matching chords. For each active set of size two or three, use 12 held-out rows in the primary split. The comparator is the best single tree for the uniform mixture of these sets, using the same compression.

| Task | Active sets | Best fixed total | Adaptive total | Strict wins | Mean MSE | Maximum discrepancy at 12 bits |
|---|---:|---:|---:|---:|---:|---:|
| [Views](../../experiments/gaussian_routes/multisite/multi_mfeat0.json) | 35 | 1,486 | 1,414 | 16 | .367877 | .0082 |
| [Joints](../../experiments/gaussian_routes/multisite/multi_sarcos0.json) | 56 | 2,835 | 2,706 | 28 | .373514 | .013 |

Totals charge one solve per active set, giving savings of 4.85% and 4.55% over the best fixed compressed tree. For every-site updates all trees tie at 50 and 60 coordinates. The simulator uses uniform quantization over $[-32,32]$ and clips negative eigenvalues of rounded likelihood precision matrices. At eight bits maximum discrepancies reached approximately .16 and .19. Timing and per-fold results are included alongside the exact controls. Route signaling can erase the modest gains.

### 7.5 Can a different route change what is worth measuring?

The [selection audit](../../experiments/gaussian_routes/design/selection.json) evaluates all 272 sensor subsets of four specified systems at ranks two and three. An independent subset dynamic program agrees with Theorem 2 for every subset. Across two design scenarios per subset, all 544 routed posterior checks agree with dense joint inversion to within $5\times10^{-15}$. We check 1,176 diminishing-return inequalities on elementary squares of the subset lattice. The precision directions in the four-site example, in site order, are $(1,0),(0,1),(1,1),(1,0)$. Directions have matched effective information strengths under the specified two-scenario average. Each communication protocol must still accommodate continuous private precision variation.

With $K=2$ and four extra coordinates, the best original path gives 0.33044 nats and a reordered path gives 0.51986 nats. At budget six independent measurements give 0.66088 nats. In the independent-lift example all 64 subsets have equal charges on the path and the best tree. Across the complete grid of 647 cardinality and payload limits, partition greedy attains the enumerated optimum in these small cases. A greedy rule adding the largest feasible information increment falls short on 71 cases. Optimizing selection on the original path falls short on 167. The grids overlap and these deterministic counts do not estimate a win rate on new data. Exhaustive search with precomputed utility tables is faster on these tiny systems. The approximation theorem does not predict exactness or runtime dominance.

For a [signal-based check](../../experiments/gaussian_routes/design/ports.json) we fit the same two-factor prior as in Section 7.3, take baseline information $h_i=x_i+\xi_i$ with independent standard Gaussian noise, and add one noisy scalar at every site. Precisions are independent uniform on $[0.3,2]$. The first coordinate is a natural local probe. Alternatively solve $B_i^\top a_i=e_{i\bmod 2}$ for the minimum-norm row and normalize it. This creates two explicit direction classes. We enumerate all 1,296 and 16,807 labeled trees on each respective split. Each protocol uses 32 held-out rows per fold, with matched draws across routes.

| Fold 0 | Probe | Path | Single star | Component tree | MSE of all exact routes |
|---|---|---:|---:|---:|---:|
| Views | First coordinate | 44 | 40 | 40 | .35977 |
| Views | Two designed directions | 38 | 35 | 34 | .36822 |
| Joints | First coordinate | 54 | 48 | 48 | .34299 |
| Joints | Two designed directions | 46 | 42 | 41 | .35112 |

There are two distinct comparisons. At fixed measurements the component tree reaches the exact minimum with unchanged predictions. For a natural probe a single star already attains it. Changing the probes themselves creates extra compression but increases the error on both primary splits. The structured tree saves one more scalar than a star on these designed probes. The absolute benefit depends on the strength of a competing tree. Values are floating-point results using a relative rank tolerance of $10^{-10}$, and the exact theorem is sensitive to perturbations of collinear directions.

### 7.6 Endogenous observation sets at equal cost

The [joint design protocol](../../experiments/gaussian_routes/JOINT.md) was committed before this replay. In each system set $K=4$ and let the extra traffic budget be the minimum needed to acquire four readings. This deliberately probes a breakpoint. All policies maximize the same 256-scenario average of the latent information gain. Signals and simulated noise used for test error are fresh. All test rows enter a batched dense reference, with the distributed implementation and actual packet lengths independently checked on the first eight rows per plan. The paired standard errors below are row-level descriptive Monte Carlo summaries. In particular the joint signals need not be independent across rows.

| Split 0 | Extra budget | Selected count, path / joint | Nats, path / joint | MSE, path / joint | Paired difference SE |
|---|---:|---:|---:|---:|---:|
| [Views, natural](../../experiments/gaussian_routes/joint/joint_mfeat0.json) | 18 | 3 / 4 | .09901 / .10784 | .39152 / .38160 | .00138 |
| Views, designed | 12 | 3 / 4 | .13278 / .16915 | .39824 / .38978 | .00167 |
| [Joints, natural](../../experiments/gaussian_routes/joint/joint_sarcos0.json) | 21 | 3 / 4 | .10449 / .11624 | .39746 / .39316 | .00023 |
| Joints, designed | 9 | 2 / 4 | .05970 / .07971 | .40024 / .38934 | .00071 |

Both a fixed star centered at zero and a movable star match the joint optimum in **all four primary comparisons**. A path optimized at unchanged labeled degrees matches two. Over all 84 overlapping breakpoints ($K=2,\ldots,n$, both probe families, eight splits), the fixed path, best degree-preserving path, fixed star and best star fall short of the joint information optimum in 68, 30, 21 and 20 cases respectively. In 19 of the 20 best-star deficits, the joint policy improves realized MSE. The other goes in the opposite direction. Both incremental and partition greedy equal the joint information optimum on all 84 cases. The synthetic four-site [degree control](../../experiments/gaussian_routes/scale/degree.json) also checks two paths with the same degree at every labeled vertex. Placing the repeated pair at distance two instead of one raises its cost from four to five and removes the budget-four gain.

### 7.7 How much does the physical network matter?

On [32, 64 and 128-site grids](../../experiments/gaussian_routes/physical/physical.json), we synthesize full-rank loadings, dimensions $r=4,8$ with $r+2$ local coordinates, and full positive definite updates. For each grid size we sample six sets each of sizes two, four and eight and reuse these sets across ranks. This gives 108 sparse configurations and six additional all-active controls. Every receiver needs its full local moments. All packets are executed in a single-process simulator, using a warm-up and five timed frames. The largest absolute discrepancy from centralized latent inference is below $5\times10^{-15}$.

| Sites | Compress on fixed tree vs full | Reroute vs fixed compressed | Reroute vs best active-root BFS |
|---|---:|---:|---:|
| 32 | 27.26% | 2.38% | 0.62% |
| 64 | 30.14% | 3.44% | 0.67% |
| 128 | 32.68% | 1.17% | 0.76% |

Each entry averages per-configuration fractional savings in transmitted scalars. The fixed baseline chooses a minimum-diameter tree from a breadth-first search (BFS) family, breaking ties by expected span. The stronger adaptive baseline chooses the shortest terminal hull among cached BFS trees rooted at active sites. Compression saves 30.02% on average. Exact Steiner rerouting saves another 2.33% over fixed compression, and only 0.68% over adaptive BFS. The latter always ties with two active sites. All compressed trees tie with all sites active.

At 64 bits per scalar and a 128-bit header per directed packet, the incremental saving from rerouting falls to 2.08% over fixed compression. If a controller broadcasts a link bitmap with header once per active-set block, one-frame blocks **increase** total bits by 9.62% on average, whereas 128-frame blocks save 1.99%. These are accounting scenarios. A public active set also permits local recomputation without an explicit broadcast. Steiner trees add 2.70 idealized two-pass rounds on average. Median single-CPU solve times are 6.13 ms for Steiner, 6.25 ms for fixed compression and 0.312 ms for the vectorized centralized solution on resident data. At eight terminals the median route search itself costs 11.22 ms for Steiner and 0.157 ms for cached BFS selection.

### 7.8 Does exact rank predict the bit count?

Our [finite-resolution test](../../experiments/gaussian_routes/scale/spectral.json) uses five trees, two network sizes, four angular perturbations of two axis clusters, two tolerances and four encoders. We reconstruct the five-dimensional sum of natural parameters with 128 random draws and two corners per configuration. The generators use two vector coordinates bounded by one, a unit direction per site with coefficient in $[0,1]$, and public precision $I/8$ per site. Each transmitted axis of radius $a\le\delta$ is dropped. Otherwise we use $\lceil\log_2(1+a/\delta)\rceil$ bits on an endpoint grid, whose spacing is at most $2\delta$. This variant meets the same bounds as Theorem 6. The largest observed error divided by tolerance over the 320 settings is below 0.504.

At 64 sites, angular scale $10^{-3}$ and $\varepsilon=10^{-4}$, the interleaved and grouped paths share the same exact precision rank sum 372. Their SVD encoders use 13,877 and 12,473 payload bits respectively. Adding 32 bits per packet gives 17,909 and 16,505. Tight fixed coordinates on the grouped path use 13,033 payload bits. A star uses just 11,277 SVD bits. On a physical line in original order, the grouping instead increases payload bit-hops from 13,877 to 35,448. At tolerance .01 the grouped path costs 8,004 SVD bits both at zero perturbation and at scale $10^{-6}$, even though exact rank sums jump from 188 to 372. SVD loses to tight fixed coordinates in two settings. The tests compare chosen trees and encoders, without claiming optimal practical code lengths.

### 7.9 Can the same likelihoods improve both prediction and payload?

In the [spin replay](../../experiments/gaussian_routes/spin/spin.json) the latent prior is uniform on the three-spin cube, $x_i\mid z\sim N(z,I/2)$, $P_i=I/4$, and all eight sites privately observe one additional scalar at precision uniform on $[.25,2]$. Directions cycle over axes or mix two successive axes at odd sites. We use 2,048 independent draws in each regime with shared seeds. Each path protocol computes the first two latent moments at every receiver. Direct evaluation of the likelihood on the eight states gives an independent reference.

| Probes | Gaussian coordinates | Quotient coordinates | Bayes MSE per spin | Excess of matched Gaussian mean (SE) |
|---|---:|---:|---:|---:|
| Axes | 78 | 42 | .10450 | .12642 (.00175) |
| Mixture | 96 | 69 | .10632 | .12757 (.00180) |

The excess is the expected squared difference between the two posterior means, estimated by its sample average. The full messages followed by exact spin normalization and the compressed messages with the same decoder agree with the reference within $10^{-14}$. Thus using support in the readout accounts for the entire risk improvement. Restricting the messages accounts for the entire reduction in payload. No routing change is needed for either effect.

### 7.10 Do smaller messages finish sooner on two physical hosts?

We ran [three](../../experiments/gaussian_routes/mpi/mpi.json) [separate](../../experiments/gaussian_routes/mpi2/mpi.json) [allocations](../../experiments/gaussian_routes/mpi3/mpi.json) with eight single-thread MPI ranks, four on each of two compute hosts, using Open MPI 4.1.5. The [initial protocol](../../experiments/gaussian_routes/MPI.md) starts with packed Gaussian likelihoods for independent frames. Every rank requests the same latent mean and covariance. The synthetic instances have independent Gaussian vectors, a prior and public total baseline of $2I$ combined, and private positive definite precision updates at either one rank per host or all ranks. After warm-up we interleave methods in randomized order and measure maximum rank time in each of 31 trials. We summarize medians and 95th percentiles by their respective medians over allocations. The three runs reuse inputs. Launch, data acquisition, communicator setup and tree discovery are excluded. Message byte counts describe explicit application payloads. The MPI library's internal transport is unobserved.

In an illustrative large setting ($r=16$, 512 frames, active ranks 3 and 7), each four-rank host uses a star. The centers communicate by exchanging partial sums. Rewiring moves both centers from inactive to active sites.

| Protocol | Explicit bytes | Message median / p95, µs | With posterior median / p95, µs |
|---|---:|---:|---:|
| Full packets | 8,716,288 | 609 / 644 | 4,786 / 5,184 |
| Fixed compressed | 6,488,064 | 452 / 482 | 4,571 / 5,483 |
| Rewired compressed | 5,373,952 | 358 / 372 | 4,467 / 5,000 |
| Hierarchical collective | unobserved | 328 / 348 | 4,413 / 4,813 |
| MPI Allreduce | unobserved | 277 / 297 | 4,389 / 4,735 |

Native Allreduce has the fastest median message stage in all 18 settings. Moving the centers reduces the hull from three links to one here, yet the final inversion is repeated on every rank. This led us to test a different implementation.

**Sharing posterior solves.** In the [second protocol](../../experiments/gaussian_routes/SPLIT.md), a balanced dense method uses a reduction with scatter, solves each frame once on its assigned worker, and gathers the packed answers on every rank. A separate dense control uses distinct vector and precision reductions. For sparse updates we retain the same vector collective and scatter the precision from each active worker within its host. Across hosts, workers in corresponding positions reduce and split the two partial precision blocks. The completed answers follow the same gather as in the separate dense control. All timings include packing the answers and recovering full symmetric matrices. Packed and separated input arrays are prepared before timing.

| Rank, batch, active 3 and 7 | Replicated Allreduce | Balanced packed | Balanced separate | Active scatter | Active leaders solve |
|---|---:|---:|---:|---:|---:|
| 4, 32 | 68.6 | 58.2 | 61.1 | 67.3 | 76.8 |
| 4, 2,048 | 2,522 | 597 | 587 | 558 | 1,633 |
| 16, 512 | 5,863 | 1,991 | 1,915 | 1,789 | 4,138 |
| 16, 2,048 | 25,832 | 9,820 | 9,399 | 9,015 | 21,142 |

Entries are microseconds from the [first](../../experiments/gaussian_routes/split1/split.json), [second](../../experiments/gaussian_routes/split2/split.json) and [third](../../experiments/gaussian_routes/split3/split.json) allocations of this study. Splitting the solves explains most of the speedup over replicated Allreduce. The incremental contribution of the active scatter can be measured against the separate dense method. At rank 16, batch 512 it saves 6.58% here and 7.20% with leaders active. The 95th percentiles for the leaf case are 1,903 vs 2,140 µs. At rank 4, batch 32 it is slower in every allocation with either sparse layout. When all sites update, the active implementation falls back to the separate dense method. Remaining timing differences in those controls measure run variation. Using only active leaders to solve reduces balance and is often slower.

**Fixed solve capacity.** For the [third protocol](../../experiments/gaussian_routes/OWNER.md), we keep the separate dense baseline, run the active scatter again, and implement direct point-to-point precision delivery using each frame's assigned owner. With $c_i=B/8$ and two active sites, Proposition 8 gives $7B\tau(r)/4$ precision coordinates in the first stage in addition to vector communication. Sending every site's precision, including known zeros, directly to the owners costs $7B\tau(r)$. The measured precision counts match these numbers. This is a 75% reduction in this leg alone. The vector and answer collectives use library routines, so the full wire count is unknown.

| Rank, batch, active 3 and 7 | Packed | Separate | Active scatter | All direct | Active direct |
|---|---:|---:|---:|---:|---:|
| 4, 32 | 60.9 | 63.7 | 70.5 | 105.1 | 82.6 |
| 4, 2,048 | 632 | 607 | 592 | 694 | 606 |
| 16, 512 | 2,110 | 2,020 | 1,886 | 2,103 | 1,882 |
| 16, 2,048 | 11,055 | 10,565 | 10,101 | 10,418 | 9,836 |

The [three](../../experiments/gaussian_routes/owner1/owner.json) [raw](../../experiments/gaussian_routes/owner2/owner.json) [records](../../experiments/gaussian_routes/owner3/owner.json) include all settings. For both sparse layouts at rank 16 and batches 512 and 2,048, active direct improves on the separate dense median in each allocation. At batch 32 it loses in every sparse layout at either rank. All nine jobs check numerical equivalence with the posterior of independently gathered inputs to within $10^{-14}$. Hardware, collective implementation, buffer preparation and the client API matter. This benchmark cannot establish that sparse routing is faster in an arbitrary network or that posterior computation should use a tree.

## 8. Scope

An exact posterior is a useful fixed target for communication comparisons. It can be suboptimal for a nonlinear data-generating process. A low-dimensional port can be sufficient for one requested quantity and insufficient for another. A change of route may matter for one budget and leave the next budget unchanged. Our main results combine these choices for a shared latent model. They do not show that an arbitrary neural network, loopy solver or robot benefits from tree conversion. The strongest exact converse is for a common latent posterior with one scalar precision update per active site. The reset condition in the load result is a separate implementation assumption. General multi-site updates outside the common latent family, sharp finite-bit constants, physically measured radio traffic and large-scale adaptive selection remain open. The timings use synthetic Gaussian problems on two compute hosts. We have not established a latency improvement for repeated single requests or for live robot teams.
