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
It follows that $H(Z\mid T_i,U)=O(1)$ and $H(Q_{\mathrm{all}}\mid T,U)=O(1)$. The constants are averaged over $U$ and transcripts, as required for conditional entropy. Also $H(T\mid U)=H(Q_{\mathrm{all}}\mid U)+O(1)$ by determinism. Apply the same rectangle argument to the cut $\{i\}\cup N(i)$. Its exterior can simulate the root output and subtract the exterior precision sum. Hence $H(X_i\mid B_i,U)=O(1)$, and conditioning further on $Z$ preserves this bound. In particular $I(T_i;B_i\mid Z,U)\ge H(X_i\mid Z,U)-O(1)$, the overlap used in the relay certificate. The proof of Theorem 4 now works up to additive constants. On a tree the receiving component can simulate an estimate using its own inputs and the transcript entering it. Subtracting its own partial sum and using the same bounded-entropy estimate forces the corresponding cut cost. Fixing all random seeds to an outcome with no larger average loss also gives the expected-loss converse for randomized computations with the same fixed bit budget. $\square$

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
