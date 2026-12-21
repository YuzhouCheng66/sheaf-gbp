# Technical supplement · Proofs and experimental details

[Back to the paper](MANUSCRIPT.md) · [Code and archived results](../../experiments/gaussian_routes/README.md) · [Related models and earlier experiments](EXTENSIONS.md)

## A. From an interactive protocol to a sheaf

### A.1 Every protocol induces a sheaf

The following argument derives restrictions from an arbitrary protocol. In particular, no assumption of linear encoders, a designated fusion center, or a collect phase is built into the lower bound.

**Linearization.** Work in the free coordinates on the sections of Section 2. All composite messages are locally Lipschitz functions of those coordinates and, by Rademacher's theorem, simultaneously differentiable at some interior point. An individual processing map may fail to be differentiable at the corresponding intermediate state. If a displacement direction kills the differentials of the local input and all *earlier* received messages, their variation is $o(|h|)$ at step size $h$. Local Lipschitz continuity makes the current message change by $o(|h|)$ as well. Thus its differential row lies in the span of those earlier local rows. The same argument applies to the recovered output. Taking the corresponding linear combinations in schedule order gives a causal linear protocol with the same cost computing the sum $Y$ on the full tangent space.

**A packing lemma for transcripts.** Write $d=r+t$ and $I=nr+kt$. Regard the scalar transmissions as a multiset $\mathcal M$ of individually labeled edge copies. Their original directions still specify the protocol. Let $\pi$ restrict input functionals to $K=\ker Y$. At site $v$ let $H'_v$ be the span after restriction of local input rows and received rows. It includes every sent row. Set $D=\bigoplus_v H'_v$, with embeddings $\iota_v$. For each scalar transmission $e$ carrying row $f_e$ from $u$ to $v$ form its difference column
$$
g_e=(\iota_u-\iota_v)\pi f_e .
$$
Write $\Delta_A=\mathrm{span}\{g_e:e\in A\}$ and $\lambda_A=\dim\Delta_A$ for $A\subseteq\mathcal M$. Put $\Delta=\Delta_{\mathcal M}$, $\lambda=\dim\Delta$. The addition map $D\to K^*$ is onto since all input coordinate rows are represented. Its kernel contains $\Delta$, so $\dim D\ge I-d+\lambda$.

Let $c(A)$ count the connected components using just the copies in $A$ without orientations, including isolated vertices. We claim
$$
|\mathcal M\setminus A|\ \ge\ \lambda-\lambda_A+d(c(A)-1). \tag{1}
$$
For each component $C$ take a free vector space with one generator for each local input coordinate there and one for each transmission outside $A$ received there. Include messages outside $A$ even if their endpoints happen to be in the same component. There are $I+|\mathcal M\setminus A|$ generators in total. Each generator has two images:

- its actual functional on the original independent inputs, retaining the entire row,
- its class in $D/\Delta_A$, represented at its home vertex or receiving vertex after restriction by $\pi$.

By induction in schedule order, any row available at a site can be represented by a linear combination of generators in its component giving *both* images correctly. Inputs are immediate. For a received transmission outside $A$ use its generator. For one inside $A$, take the sender's representation. Its actual row is unchanged, and the two endpoint copies agree in the quotient. This proves surjectivity onto $D/\Delta_A$. At one site in each component represent all $d$ output rows. These representatives are independent within the component since their actual rows are the independent coordinates of $Y$. Their quotient images vanish because $\pi Y=0$. Different components use disjoint generators. Rank-nullity therefore gives
$$
I+|\mathcal M\setminus A|\ge\dim D-\lambda_A+c(A)d,
$$
proving (1).

Apply the [matroid union rank formula](https://mitocw.ups.edu.ec/courses/mathematics/18-997-topics-in-combinatorial-optimization-spring-2004/lecture-notes/co_lec13.pdf#page=4) to the column matroid of the $g_e$ and $d$ copies of the graphic matroid on $\mathcal M$. The maximum combined size of disjoint independent sets is
$$
\min_{A\subseteq\mathcal M}\{|\mathcal M\setminus A|+\lambda_A+d(n-c(A))\}.
$$
By (1) this is at least $\lambda+d(n-1)$, the maximum possible. Hence the actual transmission copies contain **$d$ disjoint spanning trees and, disjoint from those trees, a basis of the difference columns**. No tree assumption entered the protocol.

**Extracting restrictions from the basis.** Write that basis as $g_q=(\iota_{u_q}-\iota_{v_q})w_q$ for $q=1,\ldots,\lambda$. For $a=(a_b,a_X)\in\mathbb R^{r+t}$ let $E_i a$ denote the local functional $a_b^\top b_i+\mathbf1_{i\in S}a_X^\top X_i$, omitting the precision term at an inactive site. There are $c_q\in\mathbb R^{r+t}$ such that
$$
\sum_i\iota_i\pi(E_i a)=\sum_{q=1}^{\lambda}g_q\,c_q^\top a. \tag{2}
$$
Indeed, send every local coordinate of the original input dual to the class of its restricted copy at its home vertex in $D/\Delta$. This defines a linear map because those coordinates form a basis. By induction every transmitted row has the class of its restricted copy at both endpoints, using the difference relation. The output $\sum_i E_i a$ is represented at a receiving vertex and has zero restriction to $K$. Its class is therefore zero. Expansion in the chosen basis proves (2).

Substitute a different potential $z_i=(\xi_i,\eta_i)\in\mathbb R^r\oplus\mathbb R^t$ in each vertex component of (2), then add the resulting rows in $K^*$. This gives
$$
\sum_i\pi(E_i z_i)=\sum_q w_q\,c_q^\top(z_{u_q}-z_{v_q}).
$$
If the scalar differences all vanish, the left side annihilates every zero-sum tuple. Varying two opposite information vectors forces all vector potentials to agree. Varying two opposite precision inputs forces the precision potentials to agree on $S$.

**Separating the two types of information.** Write the constraint matrix as $[B_b\ B_X]$ in the two potential blocks. Their column spaces have trivial intersection. If $B_b u=B_X v$, the potentials $(u,-v)$ give a section, and constancy of $u$ implies $B_bu=0$. Thus a column basis of the full matrix can be assembled from the $r(n-1)$ vector columns left after grounding one vertex, together with a column basis of $B_X$. Take a nonzero full-rank minor using these columns. Laplace expansion along the two blocks has a nonzero term. We obtain disjoint row sets spanning the rows of the respective blocks. The selected precision rows still force agreement on $S$ when vector potentials are zero. They therefore realize a sheaf of size at least $\rho_t$.

Expand the selected vector minor again, this time along the $r$ coordinate groups. Each nonzero factor is a reduced graph incidence determinant with individual row scalings. Such a determinant is nonzero only on a spanning tree, since disconnected edges leave a free component potential. This extracts $r$ further spanning trees. Together with the first $d$ trees this gives $2r+t$ spanning trees and the precision restriction rows, all on distinct transmission copies. This decomposition certifies a lower bound. It does not assert that the original protocol actually transmits uncoded tree messages.

### A.2 Minimum sheaf size equals a directed cut program

**From agreement to cuts.** Form the matrix of an admissible sheaf's coboundary. Retain a maximal independent set of $\ell$ rows. Grounding the potential at $o$ preserves row rank because every constraint is invariant under a common translation. Write $D_0$ for the resulting full-row-rank matrix. Choose $\ell$ independent scalar columns. Some permutation term of the square minor is nonzero. Orient each selected row's edge toward the vertex of its matched column. Repeated rows on a link represent separate arc copies.

Let $U$ omit $o$ and meet $S$. Let $I$ be the rows internal to $U$ and $L$ the span of all columns outside $U$. In $\mathbb R^\ell$, the space $L$ vanishes on $I$. So does the image of the potential equal to $a\in\mathbb R^t$ on $U$ and zero elsewhere. The latter image has dimension $t$ modulo $L$. Otherwise a nonzero $a$ could be canceled by a choice of outside potentials, yielding a global section with zero at $o$ and nonzero value at another active site. Hence $\dim L+t\le \ell-|I|$. At least $|I|+t$ selected columns lie in $U$. Exactly $|I|$ are matched to internal rows, so at least $t$ arcs enter $U$. This same orientation works for all cuts. Thus $\beta_t\le\ell\le\rho_t$ for a minimum sheaf.

**From cuts to agreement.** Consider an integral arc system of cost $\beta_t$. We construct a static sheaf even if the arc system is cyclic. Discard arcs into the root, which are unnecessary. For a hypothetical root value $a\in\mathbb R^t$ associate one scalar $y_e$ with each arc copy. Let arcs out of the root carry linear forms of $a$. At every other vertex impose a linear mixing rule from incoming to outgoing arcs. Collect the equations as
$$
y=Fy+Pa .
$$
All local coefficients are free on the prescribed incidences. The polynomial $\det(I-F)$ is nonzero at $F=0$. Whenever it is nonzero write $c_e^\top$ for row $e$ of $(I-F)^{-1}P$.

For each terminal $i\ne o$ there are $t$ arc-disjoint paths from $o$ to $i$ by integral max flow. One may route a different input coordinate along each of those paths, with all other coefficients zero. Even if their union has cycles, the *dependence* of these chosen arc variables consists of disjoint chains. The solution is unique and the transfer to the $t$ final arcs has determinant one up to sign. Thus the corresponding determinant numerator is a nonzero polynomial. The product over terminals, multiplied by $\det(I-F)$, is a nonzero polynomial. Over the reals we can choose common coefficients making all these factors nonzero.

Use $c_e^\top$ at both ends of each arc. For any global section $(z_v)$, the common values $y_e=c_e^\top z_{\rm tail}=c_e^\top z_{\rm head}$ satisfy the same local equations with $a=z_o$. Uniqueness gives $y_e=c_e^\top z_o$. The incoming forms span at each required terminal, so $z_i=z_o$. This proves $\rho_t\le\beta_t$. It also proves that the minimum is independent of which active root was used. The static linear system here is a certificate of agreement. Solving simultaneous cyclic equations at zero communication cost would be an invalid protocol.

### A.3 Causal attainment and the role of repeated inference

If the arc support is acyclic, evaluate the mixing operations in topological order. Each terminal can decode the root input. Transposing this linear computation gives the required reduction. Specifically initialize the adjoint of each decoded copy with that terminal's contribution, reverse the order of operations, and add the transpose of each local map applied to the accumulated adjoints of its outputs. Each arc sends one scalar back along its physical link. The forward input-output matrix stacks identity blocks, so its transpose sums the contributions. Add the root contribution and send the result on a spanning tree. This costs $\beta_t+(n-1)t$ for precision. All sites' information vectors can be summed and distributed separately for $2(n-1)r$ coordinates.

For the amortized converse apply Appendix A.1 at widths $Br$ and $Bt$. Since $\beta_{Bt}\ge Bt\beta$, it gives the claimed lower rate. For the upper rate choose a rational optimal fractional solution, scale by a common denominator $D$, and obtain $D\beta$ arcs with terminal mincuts at least $D$. Use $L$ transmission steps on a layered graph, with one copy of each arc from layer $j$ to $j+1$ and free storage at every site. For a fixed terminal, pipeline the $D$ arc-disjoint simple paths starting at each of $L-n+1$ consecutive times. They can deliver at least $D(L-n+1)$ independent scalars to the final layer because each path has length at most $n-1$. Storage edges can carry the total dimension. The preceding acyclic construction gives a **single** linear multicast for all terminals, then its transpose sums their data. For $Bt$ coordinates take $L=\lceil Bt/D\rceil+n-1$ and pad unused coordinates with zeros. The precision reduction costs at most $LD\beta=Bt\beta+O(1)$ at fixed graph and widths. Broadcast and vector traffic are unchanged. This proves Theorem 1. These bounds give both the liminf and limsup independently of divisibility. The argument bounds volume, with no guarantee on delay, local numerical conditioning or memory. In one frame the acyclic sufficient condition can be relaxed to an optimal arc system admitting a linear multicast with an acyclic *dependency graph of the scalar transmissions*, even if a physical vertex is visited more than once. A static algebraic inverse alone need not give such an order.

## B. Digital inference and prediction

### B.1 Proof of Theorem 4

**Proof.** Write $A$ for the $p+1$ active sites, $R$ for the $m$ relays, $a=\log_2(1/\varepsilon)$ and $L=ta$. Use independent uniform grids of common spacing $c\varepsilon$ in the private vector and precision boxes. Let $Z$ be the exact pair of sums. By the smooth local inverses on a compact neighborhood, a sufficiently large fixed $c$ makes the sums uniquely roundable at all sites. Let $T$ be the full transcript, $T_i$ the sublist of packets incident to site $i$, $T_{ij}$ the sublist on link $ij$, and $Q_i$ the full local grid input. Each $T_i$ determines $Q_i$. Otherwise replace only that input by a different one with identical incident transcript. Induction on the schedule preserves every other site's view despite a change in the sum. Consequently $T_i$ also determines $Z$, and $T$ determines all inputs. Counting grid points, and conditioning on all but one independent summand for the lower bounds, gives
$$
H(T)=(nr+(p+1)t)a+O(1),\quad H(Z)=(r+t)a+O(1),\quad H(X_A\mid Z)=pL+O(1).
$$
Here $X_i$ is just the precision block. Each leaf has $H(X_i\mid Z)=L+O(1)$ since the independent root precision remains in the sum after conditioning on this leaf. All entropies are in bits. Sent packets are functions of the received packets and the local input. Summing the incoming bit bounds gives
$$
\mathrm{bits}\ge\sum_i H(T_i\mid Q_i)
=nH(Z)+\sum_i H(T_i\mid Z)-H(T).
$$

**An entropy certificate at each relay.** In this paragraph condition *all* entropies and mutual informations on $Z$, writing $\mathcal H$ and $\mathcal I$ for the resulting quantities. Give relays any fixed order. Let $Y_j=T_j$ at relay $j$, $E_{ij}=T_{ij}$ on an active-to-relay link in both directions and the empty string on a missing link. A subscript $<j$ collects all earlier relay columns. Put
$$
d_j=\mathcal I(Y_j;Y_{<j})+\sum_{i\in A}\mathcal H(E_{ij}\mid E_{i,<j})-\mathcal H(Y_j\mid Y_{<j}).
$$
These numbers are nonnegative by conditional subadditivity and $E_{i,<j}\subseteq Y_{<j}$. The row lists together contain every packet exactly once, as do the column lists. Thus the chain rule gives
$$
\sum_{j\in R}d_j=\sum_{v\in V}\mathcal H(T_v)-2\mathcal H(T).
$$

Fix a leaf $i$ and let $N=N(i)$. Write $B_i=(E_{uj}:u\ne i,j\in N)$ for the transcript across the boundary of $\{i\}\cup N$. This cut separates the leaf from the root and **only the leaf carries a private precision inside the cut**. Thus $B_i$ determines $X_i$. Indeed if two executions had the same boundary transcript, replacing all inputs inside the cut in one execution with those of the other would leave the outside view unchanged. The precision sum would change if $X_i$ changed. Vectors can also change in this argument, since recovery includes the precision. Both $T_i$ and $B_i$ therefore determine $X_i$, and $Y_N$ is the pair of those lists up to reordering. Consequently
$$
\sum_{j\in N}\mathcal H(Y_j\mid Y_{<j})\le\mathcal H(Y_N)
\le\mathcal H(B_i)+\mathcal H(T_i)-L+O(1).
$$
For $E_{-i,j}$ consisting of the column entries other than $i$, data processing bounds $\mathcal I(E_{-i,j};Y_{<j})$ by $\mathcal I(Y_j;Y_{<j})$. Conditional subadditivity then gives
$$
\mathcal H(B_i)\le\sum_{j\in N}\mathcal H(E_{-i,j})
\le\sum_{j\in N}\left[\mathcal I(Y_j;Y_{<j})+\sum_{u\ne i}\mathcal H(E_{uj}\mid E_{u,<j})\right].
$$
Substitute $\mathcal H(T_i)=\sum_{j\in N}\mathcal H(E_{ij}\mid E_{i,<j})$. The last two inequalities give $\sum_{j\in N(i)}d_j\ge L-O(1)$ simultaneously for all leaves. Choose a common constant $C_0$ so that every neighborhood sum is at least $L-C_0$. Dividing by $L-C_0$ for $L>C_0$ yields a fractional cover, so $\sum_j d_j\ge\gamma L-O(1)$. The bit bound becomes $H(T)+(n-2)H(Z)+\gamma L-O(1)$, as required. Neither a linear encoder nor a separation between information vector and precision packets was assumed.

For attainment quantize each bounded coordinate on a common grid fine enough that the final smooth posterior has error at most $\varepsilon$. Known offsets give nonnegative indices of size $O(1/\varepsilon)$. Write a rational optimal cover with common denominator $d$. Split each precision index into $d$ base-$D$ digits with $D=\lceil (K_0/\varepsilon)^{1/d}\rceil$ and sufficiently large fixed $K_0$. Run Section 3.3 on each such vector, using integer Vandermonde columns and $d\gamma$ relay columns in total. Multiply digit vectors by a common multiple of the absolute determinants of the chosen bases before expansion. The coefficients are integers of magnitude $O(D)$ at fixed graph size. So are the sums forwarded by relays. The root reconstructs the scaled digit sums, divides exactly and recombines by place value, allowing carries. The $pd+d\gamma$ transmissions per precision coordinate each cost $a/d+O(1)$ bits. Broadcast the integer sums and use an ordinary tree for the vectors at $a+O(1)$ bits per aggregate coordinate. Grid counting across each tree cut as in Section 3 gives the tree lower bound, attained by sending quantized sums. $\square$

### B.2 Proof of Corollary 5

**Proof.** A uniform moment error of order $\sqrt D$ gives KL of order $D$ by Taylor expansion on the compact positive definite domain. For the reverse implication, restrict to the box and replace its input distribution by the independent uniform law. The lower density bound increases expected loss by at most a fixed factor. Each site's sum estimate can be chosen with mean squared error $O(D)$. Indeed in a compact neighborhood of the exact moments, Gaussian KL controls squared Euclidean mean and squared Frobenius covariance error by uniform curvature. The local inverse of Section 2 is uniformly Lipschitz there. Outside the neighborhood KL is bounded away from zero by the Gaussian KL formula and compactness of the targets, so a bounded fallback estimate suffices. The KL formula is coercive in the predicted moments at uniformly nondegenerate bounded targets. One can choose a single compact enlarged range of output moments and project the recovered sum onto the known bounded range.

Put $\delta=\sqrt D$. Condition the analysis on the coordinate remainders $U$ of the inputs modulo $\delta$. Conditioned on $U$ the integer indices are independent uniform grids with sizes comparable to $1/\delta$ in every coordinate. Let $Z$ now denote the exact sums of these indices. All the entropy estimates in Theorem 4 continue to hold **conditional on $U$**, with $a=\log_2(1/\delta)$, provided the recovery steps lose only $O(1)$ bits. We verify those steps.

From the input $Q_i$ and incident transcript $T_i$, the squared error bound allows recovery of $Z$ up to integer noise of bounded second moment by rounding at scale $\delta$ after subtracting the known remainders. Compare the unconditional noise law with the fixed mass function proportional to $\exp(-\|e\|^2)$ on the integer lattice. The cross-entropy is bounded by a constant plus the expected squared norm. This also bounds conditional entropy averaged over remainders and transcripts. Hence $H(Z\mid T_i,Q_i,U)=O(1)$. Conversely $T_i$ and all other inputs allow simulation of another site's estimate, and after subtracting its known partial sum the same argument gives $H(Q_i\mid T_i,Q_{-i},U)=O(1)$, using indices for $Q_i$. For fixed $U$, the event of a specified $T_i$ is a rectangle across site $i$ and the remaining sites. Each side can check its own sent packets by simulating with the prescribed incoming packets. Independence on the box therefore gives
$$
H(Q_i\mid T_i,U)=H(Q_i\mid T_i,Q_{-i},U)=O(1).
$$
It follows that $H(Z\mid T_i,U)=O(1)$ and $H(Q_{\mathrm{all}}\mid T,U)=O(1)$. The constants are averaged over $U$ and transcripts, as required for conditional entropy. Also $H(T\mid U)=H(Q_{\mathrm{all}}\mid U)+O(1)$ by determinism. Apply the same rectangle argument to the cut $\{i\}\cup N(i)$. Its exterior can simulate the root output and subtract the exterior precision sum. Hence $H(X_i\mid B_i,U)=O(1)$, and conditioning further on $Z$ preserves this bound. In particular $I(T_i;B_i\mid Z,U)\ge H(X_i\mid Z,U)-H(X_i\mid B_i,Z,U)-H(X_i\mid T_i,Z,U)\ge L-O(1)$, the overlap used in the relay certificate. The proof of Theorem 4 now works up to additive constants. On a tree the receiving component can simulate an estimate using its own inputs and the transcript entering it. Subtracting its own partial sum and using the same bounded-entropy estimate forces the corresponding cut cost. Fixing all random seeds to an outcome with no larger average loss also gives the expected-loss converse for randomized computations with the same fixed bit budget. $\square$

## C. Posterior risk at fixed communication

### C.1 Integer code and cut reference

Use the seven relay columns indexed in the order $(1,3,5,7,2,4,6)$ on the binary incidence graph of Section 3.3. They are
$$
e_1,\ e_2,\ e_3,\ e_4,\ e_1+e_2+e_3,\ e_1+e_2+e_4,\ e_2+e_3+e_4.
$$
The four columns seen at each leaf have an integer inverse with entries in $\{0,\pm1\}$. The [verifier](../../experiments/gaussian_routes/check_score.py) multiplies all seven matrices and inverses exactly. Additions and subtractions suffice for each group. For indices in $[0,q]$ a row with coefficients $v$ has interval width $q\|v\|_1$. Independent leaf widths add at the relay. The root returns the full precision sums to relays. Leaves unwrap modulo $7q+1$. Information vectors travel on the tree obtained by connecting every relay to the root and attaching a leaf to its first neighbor in the ordered set $(1,2,4)$. A packet with alphabet size $H$ per frame costs $16+\lceil128\log_2(H)/8\rceil$ bytes for 128 independent frames when $H>1$. A constant packet costs zero. Packet lengths are calculated from integer products. The 15-site study checks the values and bounds of the integer transformations on random and extreme inputs at each width. Unlike the seven-site experiment it does not time a serializer.

For the tree benchmark let $f_s(u)=\log_2(1+s(2^u-1))$. A single coordinate with $s$ contributing sites has that many bits of possible sums. For a positive split of $k$ sources, the total over both directions is at least $u+f_{k-1}(u)$ by concavity. A one-sided split costs $f_k(u)$. Every spanning tree has 14 edges, at least ten of which split active sites. The two-direction cost cannot decrease when a one-sided split becomes positive on both sides. At vector width $b$ and precision width $u$, the lower bound in bits per frame is therefore
$$
98\{b+f_{14}(b)\}+28\{10(u+f_7(u))+4f_8(u)\}.
$$
On the control graph use seven splitting edges in place of ten. The bound is valid for one arbitrary tree on the full product alphabet by cut counting, including for mixed packets. It also holds for independent per-coordinate partial sums placed on separate trees with Cartesian product packing. It is not a lower bound for general cyclic coding.

Optimize the lower convex envelope of mean losses versus communication at each of the six stated budgets. This allows public block schedules and fractional mixtures independent of the observations. The optimistic reference can choose its mixture using the pooled test-average risk for each pair. Each feasible method selects using 4,096 separate validation draws. A supporting line through its two selected points is checked against every width pair. We report the identical fixed mixture on ten independent groups of 512 precision draws. Group ranges are descriptive. The envelope charges long-run average bits, with no hard maximum across individual blocks.

### C.2 Exact integration over the vector field

Each site contributes seven independent uniform information coordinates on $[-1,1]$. Each of the eight active sites adds $I/4$ plus a symmetric perturbation whose upper triangle is independent uniform on $[-1/32,1/32]$, all draws independent. The increments are positive definite since $7/32<1/4$, and the prior is $I$. These open contributions define valid Gaussian factors for the aggregate task of Section 2. At $b$ vector bits, write the summed vector as its midpoint quantization plus residual. The two terms are independent and centered, with covariances $v(1-4^{-b})I$ and $v4^{-b}I$ where $v=15/3$. Condition on the exact and quantized precisions $J,\hat J$, set $M=J^{-1},\hat M=\hat J^{-1}$ and define $a(A)=\mathrm{tr}(A^\top\hat J A)$. Twice the expected KL is
$$
\mathrm{tr}(\hat J M)-7-\log\det(\hat J M)
+v(1-4^{-b})a(\hat M-M)+v4^{-b}a(M).
$$
This follows from the Gaussian KL formula after taking the squared mean error expectation. For numerical stability the [implementation](../../experiments/gaussian_routes/score.py) evaluates the covariance term as a sum of $x-\log(1+x)$ over eigenvalues of $L^\top(\hat J-J)L$ for $M=LL^\top$, using a fourth-order expansion for $|x|<10^{-5}$. Direct trace and log determinant checks at four widths agree to absolute tolerance $3\times10^{-14}$. This tolerance alone cannot establish relative accuracy at the smallest losses. The stable expression avoids subtracting the leading constant and linear terms at those scales. The archive contains the integrated components and independent seeds, not raw input matrices.

## D. Symmetric bandwidth and the all-active case

Consider the zero-error finite-field model in [Zhou and Sun, Sections 2–4](https://arxiv.org/pdf/2602.22482). In a network use, node $i$ may send at most $b_{ij}$ field symbols along $i\to j$ as a deterministic function of its input and previous receptions, with unused slots padded. Each node has an independent uniform $L$-symbol vector. Every node must recover the sum, and the rate is $L/N$ over $N$ uses. The following partition converse includes arbitrary nonlinear interaction.

**Proposition 6.** For any partition $\mathcal P$ into $q\ge2$ blocks,
$$
L/N\le \frac{\sum_{i,j\text{ in distinct blocks}}b_{ij}}{2(q-1)} .
$$
For symmetric bandwidths $b_{ij}=b_{ji}=b_e$ the infimum over partitions is the capacity. In this case it equals the maximum fractional packing of spanning trees with undirected capacities $b_e$. For arbitrary directed networks one may also keep the one-way cut bound.

**Proof.** Contract the blocks and retain only communications across blocks. Fix all but one input in each block at zero. The original problem has zero error on the entire product alphabet, so the contracted protocol solves the sum for independent uniform inputs $W_a$ at the $q$ supernodes. All intra-block messages can be simulated. Let $Z$ be the sum of the $W_a$, $T$ the inter-block transcript, and $T_a$ its restriction to packets incident to block $a$. If two possibilities for $W_a$ yielded the same $T_a$, substituting only that block's input would keep all other blocks' views fixed and change their required sum. Thus $T_a$ determines $W_a$, then $Z$. In field-symbol units $H(T)=qL$, $H(Z)=L$ and $H(T\mid Z)=(q-1)L$. Each packet occurs in exactly two incident lists, so conditioning each term of each list on all preceding packets gives $\sum_a H(T_a\mid Z)\ge 2H(T\mid Z)$. The incoming packets and $W_a$ determine $T_a$. Therefore
$$
N\sum_{i,j\text{ in distinct blocks}} b_{ij}
\ge \sum_a H(T_a\mid W_a)=\sum_a H(T_a\mid Z)\ge 2(q-1)L.
$$
For symmetric links the [fractional spanning tree packing theorem](https://kentq.s3.us-east-1.amazonaws.com/raf25.pdf#page=385) gives the minimizing partition value. Route independent coordinates along the allocated trees, using each edge once towards the root and once away. To attain the packed rate, clear denominators with a period of $D$ uses. On each tree allocate fixed slots in each direction for each assigned stream in every period. Advance by one tree level per period with storage, first reducing and then broadcasting. Successive groups occupy different levels of the pipeline, respecting all directed capacities. Filling and draining cost only a bounded number of periods. $\square$

For unit bandwidths this yields $n/2$ on a complete graph, $n/(n-1)$ on a bidirectional cycle, and $2^{d-1}d/(2^d-1)$ on the $d$-dimensional hypercube. Each is edge transitive, so uniform symmetrization of a spanning tree attains the singleton partition bound. A directed cycle gives $n/[2(n-1)]$ by the same singleton bound and pipelining $n$ rotated paths of $n-1$ hops for reduction and $n-1$ further hops for distribution, using $2(n-1)$ slots per arc per period. These match the lower endpoints of the intervals in the cited preprint. For example Section 4 of the linked version gives an interval $[3/2,2]$ for the bidirectional unit triangle. The two-part cut gives two, while the three-part bound and tree packing give exactly $3/2$. This comparison refers to the stated model and version, without claiming priority over all subsequent work. We make no general asymmetric capacity claim.

On a unit directed ring there is also a delay constraint. For a node at directed distance $n-1$ from a given source, the first $n-2$ receptions cannot depend on that source. Fixing every other input, the remaining receptions must distinguish all its $L$ symbols. Combining with the singleton partition gives $N\ge\max\{L+n-2,\lceil2(n-1)L/n\rceil\}$. [Chen, Tu and Yang](https://arxiv.org/abs/2611.21190) give this bound and matching constructions for linear codes. Their upper construction applies here. Our converse covers nonlinear finite-alphabet messages in the same synchronous finite-field problem. This is distinct from an unrestricted real-valued alphabet.

### D.1 From exact symbols to Gaussian predictions

**Proof of Theorem 7.**

Let $S=V$, $d=r+t$ and $\lambda=\min_{\mathcal P}\sum_{e\text{ crossing }\mathcal P} b_e/(|\mathcal P|-1)$ with symmetric positive per-direction bit capacities $b_e$. Normalize time by the maximum ratio of directed load to capacity. For full-dimensional inputs and Gaussian targets as in Corollary 5, the optimal such budget for expected excess log loss $D$ is
$$
F_*(D)=\frac{d}{\lambda}\,\frac12\log_2(1/D)+O(1).
$$
For uniform moment error $\varepsilon$, replace the last factor by $\log_2(1/\varepsilon)$. This is a load budget, without a deadline for causally ordered transmissions.

For the lower bound take a partition into $q$ blocks, reveal the remainders in the conditioning of Appendix B and additionally condition on all but one representative index tuple per block. For the expected-loss version first restrict the law to the independent box. Do not fix low-probability inputs and assume the same error. Average over all this conditioning. The representative indices remain independent uniform grids. With $a=\frac12\log_2(1/D)$, each representative and their sum have entropy $da+O(1)$ separately. The exterior of each block can simulate an estimate of the sum and subtract the other terms. The rectangle argument yields recovery of its representative from its incident transcript up to $O(1)$ bits. The block itself can estimate the sum, so its incident transcript also recovers the total up to $O(1)$ bits. The proof of Proposition 6 now gives a crossing requirement $2(q-1)da-O(1)$ in bits, proving necessity. The uniform version uses the exact grids of Appendix B.

For sufficiency quantize the $d$ coordinates to $a+O(1)$ bits apiece. A sum over any subset fits in the same leading length since the graph is fixed. Split the binary expansion of each index into digit groups proportional to an optimal fractional tree packing normalized to mass one. Integer rounding and carries cost only $O(1)$ per group. For each group use two passes on its assigned tree, summing digits with sufficient headroom and distributing the result. Recombine locally by place value. The load per direction on link $e$ is at most $b_e da/\lambda+O(1)$. Smooth posterior inversion and the quadratic KL bound prove attainment. The proof needs no finite-field approximation to a Gaussian posterior.

If $S$ is connected but smaller than $V$, the unconditional entropy bound of Appendix B gives total leading coefficient $2(n-1)r+(n+k-2)t$, achieved by a spanning tree whose terminal hull uses $k-1$ edges. In this case digit packing is unnecessary for minimum total cost. The nonuniform peak objective remains different.

## E. Additional digital converses

Consider any graph with $k\ge2$ active sites. Theorem 4's bit-counting step, including the lattice version of Corollary 5, gives a baseline $[2(n-1)r+(n+k-2)t]a$ plus
$$
D_*=\sum_v H(T_v\mid Z)-2 H(T\mid Z),
$$
up to $O(1)$, with all entropies also conditioned on the remainders for the average-loss case. Here $a$ is $\log_2(1/\varepsilon)$ or $\frac12\log_2(1/D)$ and $L=ta$. This excess is nonnegative by the chain rule. Deleting a subset of packet variables from every list never increases it. Indeed conditioned on the kept list globally, each deleted packet occurs twice locally. Merging rows with disjoint packets also cannot increase it by subadditivity.

Suppose there is no edge between two inactive vertices. Partition the active sites into $g\ge2$ groups, keeping endpoints of every direct active edge together. Let $s_j$ be the number of groups adjacent to inactive vertex $j$ and $s=\max_j s_j$. Then
$$
D_*\ \ge\ (g-1)L/(s-1)-O(1).
$$
Connectivity implies $s\ge2$.

To prove it delete the active-to-active packets and combine active rows by group. Write $E_{ij}$ for the entire packet cell between group $i$ and relay $j$ in both directions, $Y_j$ for column $j$, and $Y$ for their joint list. In the rest of the proof suppress conditioning on the total and any lattice remainders. Sort columns by increasing $s_j$, breaking ties by increasing minimum adjacent group index. Use
$$
h_j=H(Y_j\mid Y_{<j}),\quad b_j=I(Y_j;Y_{<j}),\quad e_{ij}=H(E_{ij}\mid E_{i,<j}),\quad
d_j=b_j+\sum_i e_{ij}-h_j .
$$
As in Theorem 4, $d_j\ge0$ and their sum is at most $D_*$. In each column assign the distinct colors $1,\ldots,s_j$ to its incidences with adjacent groups (including zero-length cells), giving color $s_j$ to the smallest adjacent group. For $c=1,\ldots,s$, form $F_c$ by deleting cells of color $c$. Every $F_c$ determines the group precision sums $X$ up to bounded entropy. Assign each relay to the group whose incidence was deleted, or arbitrarily if none was deleted. All packet boundaries of the resulting groups are retained. Each such boundary recovers its group's precision sum by the substitution or rectangle argument of Appendix B. The deleted direct active edges are all internal. Since $H(X)=(g-1)L+O(1)$ and every cell occurs $s-1$ times, the chain rule conditional on $X$ gives
$$
(g-1)L \le \sum_{c=1}^s H(F_c)-(s-1)H(Y)+O(1).
$$

Expand each $H(F_c)$ by column. If $c>s_j$, all previous columns and the current column are retained in full and the term is $h_j$. If $c=s_j$, each row retained in the current column has retained its entire history. In fact a deleted cell of color $s_j$ in a previous column must have been its minimum row and that minimum cannot exceed the current one. Thus the term is at most the sum of the retained $e_{ij}$. For $c<s_j$ ignore the retained past, and use the entropy of the current subcolumn, at most $b_j$ plus the sum of the retained $e_{ij}$ by data processing. Summing these bounds and subtracting $(s-1)H(Y)$ yields at most
$$
\sum_j(s_j-1)d_j\le(s-1)D_*.
$$
This proves the bound. The allocation depends on the partition and cannot automatically be used for a different partition.

**Two sharp classes.** Use the connected components of the active subgraph as groups. If $g=1$, no excess is needed. If $g>1$ and $s=2$, each connecting relay can merge at most two components. A tree using $g-1$ such relays is obtained by choosing a spanning tree in the component adjacency graph. Its terminal hull has $k-1+g-1$ edges, meeting the bound. This includes the alternating six-cycle with $k=3$, where a local fractional cover alone would charge only $3/2$ extra instead of two.

If one active component touches every relay, the argument of Theorem 4 on the grouped rows gives the fractional cover $\gamma$ of the other components. For attainment choose one incidence for each adjacent component-relay pair. Within each nonroot component, expand *each* site's digit vector in the component's selected basis, then sum each coefficient along a spanning tree rooted at the endpoint of its own designated outgoing incidence. There are $d$ coefficients per precision index, costing $a+O(1)$ bits per internal tree edge even when they travel in opposite directions. Each relay forwards its combined coefficients to an adjacent site in the root component. There multiply by the corresponding integer columns and combine partial digit vectors with the root component's inputs on one internal spanning tree. The same per-edge bound holds, since only a fixed number of digit vectors with fixed coefficients is added. This pays $(k-g)t$ internally and $(g-1+\gamma)t$ externally in leading coefficients. Global precision broadcast and the two vector passes use spanning trees. For a single tree, contracting the components shows that any terminal hull needs at least $M_1$ relays, attained by the same construction with an integral cover. Thus $K=2(n-1)r+(n+k-2+\gamma)t$ and the tree coefficient replaces $\gamma$ by $M_1$.

### E.1 Chains of passive sites

The following bound applies also when inactive sites are adjacent. Work with the same conditional entropy convention as above. Give physical links a common order, treating each bidirectional transcript as one variable. Partition the links into color classes $C_j$. For every edge require that at least one endpoint has all its earlier incident edges in the same class as that edge. Write $p_j$ for the number of connected components containing terminals after deleting $C_j$. Then
$$
D_*\ge \left[\sum_j(p_j-1)-(k-1)\right]L-O(1).
$$
Indeed expand each local entropy in edge order. For each edge the selected endpoint term is at least the entropy of the variable given earlier variables of that color. The other endpoint contributes at least the entropy given the full preceding list. Consequently $D_*\ge \sum_j H(T_{C_j})-H(T)$. For the full precision inputs $X$ the conditional entropy $H(X)=(k-1)L+O(1)$. Each $T_{C_j}$ recovers the terminal sums in its $p_j$ components to bounded entropy by the same cut argument. Thus $I(T_{C_j};X)\ge(p_j-1)L-O(1)$. Since $\sum_j H(T_{C_j}\mid X)\ge H(T\mid X)$ the result follows. Private vector traffic has not been deleted.

Start with any connected terminal graph and replace each edge $e$ by its own path of length $\ell_e\ge1$, with inactive interior vertices. Order the terminals. Direct each path from its smaller to its larger terminal for purposes of this construction, and give its edges colors $\ell_e,\ldots,1$ in that order. Process paths by increasing initial terminal, completing each path in sequence. On all but the last edge, the arriving endpoint has no previous incidence. On the last edge, the arriving terminal has seen only color one since its outgoing paths have yet to be processed. On deleting color $j$, terminal connectivity is exactly that of the original edges of length less than $j$. Therefore $\sum_j(p_j-1)$ is the weight of the minimum spanning tree at lengths $\ell$, by Kruskal's algorithm. The minimum terminal hull has that many physical edges. The best tree attains the resulting sharp digital lower bound, even with arbitrary cycles in the unsubdivided graph.

For two active vertices on an arbitrary graph, use the distance layers from one of them. First delete the within-layer packets from the entropy calculation by the monotonicity argument above. Process the remaining edges in increasing order of layer, giving each layer cut its own color. On the retained edges the farther endpoint has seen only its own layer cut so far. The cut transcripts across the first $s$ layers, where $s$ is the terminal distance, all recover the precision of the source. The same entropy calculation with these actual layer boundaries gives $\sum_j(p_j-1)\ge s$ in the bound using the original graph's cuts. A shortest path extended to a tree is optimal.

## F. Measured-signal bandwidth experiment

The [implementation](../../experiments/gaussian_routes/bandwidth.py) uses the [data loader](../../experiments/gaussian_routes/real_data.py) and the rank-three fit of Section 5.3. On [Multiple Features](https://doi.org/10.24432/C5HC70), each of six views is reduced to three principal coordinates using training data. The two splits are a stratified split and held-out digits zero and one. SARCOS uses the official and file-order splits described in Section 5.3. Each site of dimension $a$ has the unit baseline, plus an independent precision $.25I+GG^\top/a$ and its Gaussian information observation. All random numbers use independent validation and test seeds. The exact reference uses the same Gaussian posterior, ignoring communication limits. Reconstruction uses all site coordinates including SARCOS torque. The physical graphs and observation noise are simulated.

For each transmitted source coordinate set a common symmetric range over sites by its largest absolute validation value. Clip before midpoint quantization, using zero for a constant zero-bit field. There are 17 widths per field, hence 289 pairs. Every site needs the same latent posterior. Keep full local factors for the local readout. No fitted or tested precision matrix needed the public unit eigenvalue floor. On the official SARCOS test 33 scalar entries clip, on the stratified Multiple Features test ten clip. We evaluate all budgets using the same grid, minimizing validation KL over the convex envelope as in Appendix C. The optimistic single-tree comparison uses pooled test losses for the same width choices. A cap means a long-run per-frame average on each directed link. It is not an instantaneous rate constraint.

Use $120n$ independent frame slots per block. A fixed tree assigns all slots to that tree. A ring rotates among its $n$ broken-cycle paths. The cycle with next-nearest links uses $2n$ trees obtained by rotating two base trees. The first has one nearest edge and $n-2$ next-nearest edges. The other reverses the counts. The complete graph rotates the $n$ stars. For each schedule all used links occur equally often in the trees. Hence the packing meets the singleton-partition bound on its respective subgraph. The tree masses at unit capacity are $1,n/(n-1),2n/(n-1),n/2$. A topology-aware tree collective supplied with the same schedules ties the proposed routing exactly.

For widths $b,p$ use a fixed alphabet of size
$$
H=[1+(n-1)(2^b-1)]^3[1+(n-1)(2^p-1)]^6
$$
per frame for every nonconstant directed partial sum. This accommodates all complementary subtrees. It is required in one direction at a leaf of every fixed tree for a common full product alphabet. We charge the same padded width on smaller cuts. Different quantizers and cut-specific packing can alter finite costs. If there are $m$ trees, each direction of each tree carries a separate packet costing $16+\lceil (120n/m)\log_2(H)/8\rceil$ bytes, with no packet for $H=1$. The [offline audit](../../experiments/gaussian_routes/check_bandwidth.py) checks spanning trees, equal loads, exact lengths and envelope optimality. The experiment verifies the integer passes on independent random tensors and extrema. Statistical risks use direct sums of the quantized indices. The study accounts for bytes without timing packet serialization. Block slots describe the schedule and need not be filled by distinct benchmark observations.

## G. Digital communication on sparse graphs

### G.1 Causal arithmetic on cycles

**A digital upper bound on any connected graph.** The fractional arc value is achievable to within a bounded additive number of bits even on directed supports containing cycles. Let $a=\log_2(1/\varepsilon)$. Scale the fractional arc optimum by a denominator $d$ to get $d\beta$ integer arc copies. Apply Appendix A's static linear multicast using integer parameters, requiring every local arc-to-arc mixing coefficient to be even. The product of the nonzero polynomials used there is nonzero at some point of this product of infinite grids, by the univariate root bound and induction. Thus $I-F$ has odd determinant, is invertible modulo every power of two and has rational inverse with odd denominators. Let $R_i$ be a rational terminal decoder of the transfer from the root to the incoming arc values. Pick a fixed nonnegative $s$ such that $2^s R_i$ has odd denominators for all terminals.

Quantize a precision coordinate at each source as an unsigned index of at most $a+O(1)$ bits. Split it into $d$ integer digits of width $w=\lceil a/d\rceil+O(1)$. Work modulo $2^m$ with $m=w+s+\lceil\log_2(k+1)\rceil$. Use transposed decoders scaled by $2^s$ to inject each terminal digit vector and transpose the arc mixing and source injection. For $S_i$ selecting the incoming arcs of site $i$, and $Q_i$ the digit vector at that site, compute
$$
u=F^\top u+\sum_{i\in S\setminus\{o\}}S_i^\top(2^sR_i)^\top Q_i,\qquad
P^\top u=2^s\sum_{i\in S\setminus\{o\}}Q_i .
$$
The matrix identity over the rationals gives $2^s$ times the digit sums at the root, also modulo $2^m$ since all denominators are odd. This residue determines the ordinary integer sums, including carries. Add the root's own contribution and combine by place value.

Like [network coding with delays](https://web.mit.edu/medard/www/page2/mpapers/networkcoding.pdf), the construction breaks the instantaneous dependence around a cycle. Here place value supplies the delay. For the transposed system each arc's least significant bit depends only on its local injection. Its next bit uses previously received bits only, because every mixing coefficient is even. Iterating determines exactly the solution modulo $2^m$. Each scalar arc transmits one bit at every one of $m$ steps. Thus reduction of a coordinate costs $d\beta m=\beta a+O(1)$ bits. Vector traffic and broadcast use trees. The result is a digital upper bound with coefficient $(2r+t)(n-1)+t\beta$, including on cyclic supports. It does not imply a causal single-frame real-coordinate code, and the additive constant depends on the graph.

For the expected KL target take $\varepsilon$ proportional to $\sqrt D$ on the compact input range as in Appendix B.

### G.2 From a terminal graph to the relay cost

Assume no two inactive vertices are adjacent. Let $A$ index the $g$ connected components of the induced graph on the $k$ active sites. For each relay $j$, let $N_j\subseteq A$ list the components it touches. For a partition $\pi$ of $A$, put $r_\pi(W)=|\{B\in\pi:B\cap W\ne\varnothing\}|-1$ for $W\ne\varnothing$. Define
$$
\xi=\min_{x\ge0}\left\{\sum_j x_j:\quad
\sum_j r_\pi(N_j)x_j\ge r_\pi(A)\quad\text{for every }\pi\right\}.
$$

**Cost identity.** At unit link prices $\beta=k-1+\xi$. We use [Chakrabarty, Könemann and Pritchard, Section 3](https://arxiv.org/pdf/0910.0281). Their Theorems 2–4 and the equivalences in that section identify the hypergraphic partition and directed component values. Orienting each component away from its selected entry in the rooted multicast convention gives the usual bidirected bound, and Theorem 5 supplies the reverse inequality on quasi-bipartite instances. Thus the partition value is the bidirected optimum here. The choice of active root is immaterial by Appendix A.2 at a common denominator. Before contracting anything, the hyperedges on the $k$ terminals are direct pairs of cost one, relay stars on any subset $C$ of at least two neighbors at cost $|C|$, and zero-cost singletons. Retain the cheaper representation if several exist. The constraints are the displayed rank inequalities on the raw terminals with these hyperedges. Subtract $|C|-1$ from each cost. The surcharge is zero on singletons and direct pairs, one elsewhere. The family is down-closed and the surcharge is nondecreasing under inclusion. Their Theorem 3 gives a surcharge optimum with $\sum_C (|C|-1)x_C=k-1$. Every feasible point has at least this rank by the singleton partition. Thus the original optimum is exactly $k-1$ plus the minimum surcharge.

Assigning $k$ units free to every direct pair satisfies all partitions splitting any such pair. The remaining partitions are precisely those of $A$. Each positive-cost star can be extended to all neighbors of its relay without decreasing its rank on any partition. A zero-surcharge full star has neighbors in just one component. This gives $\xi$. For a terminal tree the analogous surcharge is the smallest number of relays whose neighborhoods connect $A$, by counting vertices in a tree and taking a spanning tree on the chosen connected subgraph.

For the converse use Appendix E, keeping the original $k,n$ in the baseline. Delete direct packets and merge active rows by component. A relay incident to only one row can be assigned to that row and its internal packets dropped. Merge each duplicate or contained neighborhood into a maximal superset column, concatenating packets in each row. These operations cannot increase $D_*$ by deletion and subadditivity. Each group boundary used below lifts to a physical cut by keeping all members of a merged column together, including their private vectors. The cut therefore recovers the appropriate group precision sum up to bounded conditional entropy as in Appendix B. The same dominance preserves both $\xi$ and the minimum relay count. If $g=1$, the baseline is sharp. Below assume $g\ge2$.

### G.3 A finite certificate using one partition and singleton cuts

Fix a partition $\pi$ and use its column order from Appendix E. Compute $d_j$ on the original $g$ component rows. With $L=ta$ as in that appendix,
$$
\sum_{j:i\in N_j}d_j\ge L-O(1)\quad(i\in A),
\qquad \sum_j r_\pi(N_j)d_j\ge r_\pi(A)L-O(1).
$$
For each $i$ apply the two-cut proof of Appendix B to its row alone and then to this row together with all adjacent columns. Both cuts recover the same precision sum of conditional entropy $L+O(1)$, and the complement contains an active component. For the second inequality, coarsening rows according to $\pi$ decreases the sum of the $e_{ij}$ in each column by conditional subadditivity and conditioning on more history. Neither $h_j$ nor $b_j$ changes. Use the weighted inequality in Appendix E on those coarser rows. Thus a dual certificate combining all singleton cuts and **one** further partition can be applied to the same nonnegative $d_j$. Different choices of the further partition can require different allocations.

For $2\le g\le5$ this suffices in every case. The [enumeration](../../experiments/gaussian_routes/clutter.py) lists all connected families of incomparable subsets of size at least two. It adds masks in increasing integer order, excluding supersets of previously chosen masks. Proper subsets necessarily have smaller masks. Closing under all permutations identifies isomorphic cases. For each representative we store a feasible $x$ for every partition, a dual of equal value of the restricted form just proved, and the optimal tree surcharge from subset enumeration. The [exact checker](../../experiments/gaussian_routes/check_clutter.py) regenerates the families and verifies all certificates with rational arithmetic. No floating-point tolerance is needed in the proof.

| $g$ | Labeled | Up to permutation | Strictly cheaper than a tree, up to permutation |
|---:|---:|---:|---:|
| 2 | 1 | 1 | 0 |
| 3 | 5 | 3 | 0 |
| 4 | 84 | 14 | 2 |
| 5 | 6,348 | 157 | 24 |

In particular 19 classes at $g=5$ have a relay touching more than three components and no component adjacent to every relay. The enumeration is a separate check of a more restrictive certificate. The following proof handles all sizes.

### G.4 Fractional deletion on a chain of partitions

The dual for $\xi$ is
$$
\max_{y\ge0} \sum_\pi y_\pi r_\pi(A),\qquad
\sum_\pi y_\pi r_\pi(N_j)\le1\quad \text{for each relay }j .
$$
Strong duality equates its optimum to $\xi$.

**Uncrossing.** We include the partition argument for clarity, following the uncrossing approach of Chakrabarty, Könemann and Pritchard. There is an optimum supported on a chain under refinement. Choose among optima one maximizing lexicographically the total mass on partitions with each possible number of blocks, in decreasing order of block count. Ignore the one-block partition. The feasible region is bounded because the instance is connected. Suppose two incomparable partitions $\pi,\rho$ have positive weight. Form a bipartite graph on their blocks, with one edge per nonempty intersection. Write $\sigma$ for its edge partition of the terminals (common refinement), and $\eta$ for the partition given by connected components. Add the right vertices one at a time with their incident edges, after inserting all left vertices. Each time, group the left neighbors according to the connected components immediately before insertion. List all groups $D$ of size at least two, keeping repetitions. Let $m$ be their count and $\pi/D$ merge the left blocks in $D$. Then
$$
r_\sigma(W)+r_\eta(W)+\sum_D r_{\pi/D}(W)\le r_\rho(W)+(m+1)r_\pi(W)
$$
for every nonempty $W$, with equality for $W=A$. Indeed the cycle rank of the intersection graph is $\sum_D(|D|-1)$. Restrict the intersections to $W$ and discard empty ones. Every remaining vertex meets an edge, since each retained block contains an element of $W$ also in an opposite block. At insertion, old connected components can only split under restriction. The increase in cycle rank is at most the sum of $(|D\cap\pi(W)|-1)_+$ for that step, where $\pi(W)$ is the set of left blocks meeting $W$. The restricted component partition can refine the restriction of $\eta$, which only lowers the left side. Counting vertices, edges and components now gives the inequality. Replace a sufficiently small multiple of the right side by the left side in the dual. The objective is unchanged and constraints stay valid, but the common refinement strictly increases the lexicographic vector, a contradiction.

**Fractional deletion lemma.** The excess $D_*$ is at least the objective of any feasible chain times $L$, up to $O(1)$. Number the partitions $\pi_\ell$ from coarse to fine, write $y_\ell$ for their weights, and order the rows of $A$ so that each block at every level is an interval. Write $X_\ell$ for the group precision sums of $\pi_\ell$. The array $T$ consists of all row-column cells, including empty placeholders for adjacent pairs with no traffic. All entropies remain conditional on the totals and, where needed, the remainders.

* For each level take a special list $S_\ell$ of weight $y_\ell$. In each column delete every cell of the block containing the first neighboring row. The remaining list recovers $X_\ell$ up to bounded entropy by assigning the relay to that block.
* Take ordinary lists $O_u$ indexed by $0\le u<1$. In each column $j$, starting at zero, place intervals **from coarse to fine without gaps**. At each level $\ell$, give each neighboring block other than the first one an interval of length $y_\ell$, in any order within the level. During this interval delete the cells belonging to that block in column $j$. The end of this level in column $j$ is
$$
p_{j\ell}=\sum_{h\le\ell} y_h r_{\pi_h}(N_j)\le1
$$
by dual feasibility. Leave the column intact on any unused suffix. Write $M_\ell(u)$ for the cells deleted at level $\ell$ across all columns.

Each cell is retained for total weight one. At any level it is either absent from the special list or deleted once for that level's weight in the ordinary interval. We prove
$$
L\sum_\ell y_\ell r_{\pi_\ell}(A)-O(1)
\le \int_0^1 H(O_u)\,du +\sum_\ell y_\ell H(S_\ell)-H(T)
\le D_* .
$$
These integrals are finite weighted sums.

**Lower bound by restoring levels.** An ordinary list need not recover all fine sums. Starting at $O_u$, restore deleted cells from coarse to fine. Just before level $\ell$ the available list is $R_\ell(u)=T\setminus\bigcup_{h\ge\ell}M_h(u)$. Any remaining deletion in a column lies inside one block of $\pi_\ell$, since later levels refine it. The boundary argument gives $H(X_\ell\mid R_\ell(u))=O(1)$. Thus
$$
H(T\mid O_u)=\sum_\ell H(M_\ell(u)\mid R_\ell(u)).
$$
To bound the term at level $\ell$, fix a new order of columns by **decreasing** $p_{j\ell}$, with any fixed tie and within-column order. It depends on the level but never on $u$. A strict chain has at most $g-1$ nontrivial levels, so all bounded errors can be taken uniform. If a cell is being restored in column $j$, then $u<p_{j\ell}$. Every preceding column $k$ satisfies $u<p_{k\ell}$, so has no deletion from a finer level. The same holds in column $j$. Thus every earlier cell of $S_\ell$ is either available in $R_\ell(u)$ or already restored in this chain rule. Moreover $M_\ell(u)\subseteq S_\ell$. Conditioning once on $X_\ell$ at bounded cost gives
$$
H(M_\ell(u)\mid R_\ell(u))
\le O(1)+\sum_{e\in M_\ell(u)}H(E_e\mid X_\ell,(S_\ell)_{<e}).
$$
Each cell of $S_\ell$ belongs to $M_\ell(u)$ for exactly $y_\ell$ units of time. Integration gives $\int H(T\mid O_u)\,du\le\sum_\ell y_\ell H(S_\ell\mid X_\ell)+O(1)$. Subtract from the special entropies. This leaves $\sum_\ell y_\ell I(S_\ell;X_\ell)$ up to bounded terms. Each mutual information is $r_{\pi_\ell}(A)L+O(1)$, proving the lower bound.

**Upper bound by preserving histories.** Now order columns by increasing first neighboring row, for all lists at once. Use $e_{ij},b_j,h_j$ of Appendix E in this order. In a special list, each surviving cell retains its row's entire history. If a previous column had deleted that row, its first row and the current row would lie in the same block. The current column's first row lies between them and so belongs to that block as well, contradicting retention. A special list therefore costs at most the sum of its retained $e_{ij}$. In an ordinary list ignore the past in each column. Its retained subcolumn has entropy at most $b_j$ plus its retained $e_{ij}$ summed over rows, by data processing with respect to the full past. Integrating charges each $b_j$ once and each $e_{ij}$ once. Subtracting $H(T)=\sum_j h_j$ leaves $\sum_j d_j\le D_*$. The order in this argument is independent of the orders used for restoring levels.

Taking an optimal dual chain proves $D_*\ge \xi L-O(1)$. Adding the baseline gives $K_\beta a-O(1)$, matching G.1. No degree bound on a relay or common neighboring component was used. $\square$
