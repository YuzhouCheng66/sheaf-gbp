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

For the amortized converse apply Appendix A.1 at widths $Br$ and $Bt$. Since $\beta_{Bt}\ge Bt\beta$, it gives the claimed lower rate. For the upper rate choose a rational optimal fractional solution, scale by a common denominator $D$, and obtain $D\beta$ arcs with terminal mincuts at least $D$. Use $L$ transmission steps on a layered graph, with one copy of each arc from layer $j$ to $j+1$ and free storage at every site. For a fixed terminal, pipeline the $D$ arc-disjoint simple paths starting at each of $L-n+1$ consecutive times. They can deliver at least $D(L-n+1)$ independent scalars to the final layer because each path has length at most $n-1$. Storage edges can carry the total dimension. The preceding acyclic construction gives a **single** linear multicast for all terminals, then its transpose sums their data. For $Bt$ coordinates take $L=\lceil Bt/D\rceil+n-1$ and pad unused coordinates with zeros. The precision reduction costs at most $LD\beta=Bt\beta+O(1)$ at fixed graph and widths. Broadcast and vector traffic are unchanged. This proves the unit-cost part of Theorem A. These bounds give both the liminf and limsup independently of divisibility. The argument bounds volume, with no guarantee on delay, local numerical conditioning or memory. In one frame the acyclic sufficient condition can be relaxed to an optimal arc system admitting a linear multicast with an acyclic *dependency graph of the scalar transmissions*, even if a physical vertex is visited more than once. A static algebraic inverse alone need not give such an order.

### A.4 From scalar copies to the full load region

**Tree formula.** For either direction of an edge let $A$ be the component on the sending side. Fix the opposite inputs. The incoming transcript determines the partial sum on $A$, since the opposite side can simulate all its own actions given that transcript. The open sections give a continuous injection of dimension $r+t\mathbf1_{A\cap S\ne\varnothing}$ into the transcript. Invariance of domain gives this lower bound. Two-pass aggregation transmits exactly these coordinates, omitting cached public terms. Each edge contributes $2r+t$ and charges a second $t$ if both components contain updates. The latter edges form the terminal hull. A minimum Steiner tree extends to a spanning tree without enlarging this hull. The same reasoning multiplies the tree cost by $B$ for independent frames.

**Proof.** For any $B$ the packing and determinant arguments of Appendices A.1–A.2 extract $B(2r+t)$ spanning trees plus a directed cut certificate of demand $Bt$ from distinct actual scalar copies. Dividing by $B$ gives necessity link by link. For sufficiency take a rational feasible pair in the two polyhedra and clear a common denominator $Q$ in the tree weights and arc capacities. Partition the $Q(2r+t)$ trees into $Qr$ for vector collection to the root, $Qr$ for vector distribution and $Qt$ for precision distribution. Different coordinates and different phases may use different trees. Run the time-expanded transposed multicast of Appendix A.3 on the precision portion with demand $Qt$ per group. In $B$ frames padding the last group and flushing the pipeline add at most a constant number of scalar copies per link at fixed $Q$. Taking closures gives sufficiency for real points. Minimizing a linear form yields the weighted equality. $\square$

With positive link capacities $c_e$, the peak normalized load satisfies
$$
\min_{\ell\in\mathcal L}\max_e \ell_e/c_e
=\max_{w\ge0,\ c^\top w\le 1}
\{(2r+t)\,\mathrm{MST}(w)+t\beta(w)\}.
$$
This is linear programming duality applied to the inequalities $\ell_e\le \alpha c_e$. Tree columns can be priced by minimum spanning trees. The multicast polyhedron admits the polynomial flow formulation above. The formula measures a bandwidth requirement and does not include ordering delays. At unit prices Theorem A recovers total traffic. At nonuniform prices a single tree must jointly serve distribution and precision collection, so one cannot replace it automatically by independent minimizing trees.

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

### A.5 Exactly solvable relay networks

Let a root and $p\ge1$ other active sites use $m$ inactive relays. The root is adjacent to every relay and each remaining active site $i$ has nonempty relay neighborhood $N(i)$. There are no further links. Put
$$
M_t=\min\left\{\sum_j d_j:\ d_j\in\mathbb Z_{\ge0},\quad \sum_{j\in N(i)}d_j\ge t\text{ for every nonroot active }i\right\}.
$$
**Corollary A3.** Here $\rho_t=\beta_t=pt+M_t$, and the one-frame communication minimum equals $2(n-1)r+(n-1+p)t+M_t$. The best tree replaces $M_t$ by $tM_1$.

To prove the lower bound, let $d_j$ be the rank of all edge functionals incident to relay $j$ in any admissible sheaf. The nonroot terminal restrictions must each span $\mathbb R^t$, as otherwise that terminal alone could vary. Thus these ranks are feasible. The section space has dimension exactly $t+\sum_j(t-d_j)$. All active potentials agree, and after subtracting this common value each relay may independently choose a vector annihilated by its incident forms. Rank-nullity now charges at least $pt+\sum_jd_j$ constraints. For attainment allocate $d_j$ distinct columns of a full-spark $t$-row matrix to relay $j$, for example Vandermonde columns with distinct real parameters. Each nonroot terminal selects a basis of $t$ neighboring columns and sends its expansion coefficients. Every relay sums matching coefficients and forwards its assigned sums to the root. The root reconstructs the total and broadcasts. Any connected terminal hull contains relays covering all leaves, hence at least $p+1+M_1$ vertices. Connecting each leaf to one chosen covering relay and every chosen relay to the root attains $p+M_1$ edges.

In the example with $p=m$ and exactly one different missing neighbor per leaf, $M_1=2$ and $M_t=t+\lceil t/(m-1)\rceil$. Summing all covering inequalities proves the lower bound. For each complete group of $m-1$ coordinates allocate one column to every relay. Standard basis vectors and the all-ones vector suffice. For $u>0$ residual coordinates allocate one column to each of $u+1$ different relays and use the same construction in dimension $u$. This avoids a large Vandermonde system. It gives a strict gain over every tree when $m\ge3$ and $t\ge2$. With a universal relay, all widths tie. This distinction is structural and can be checked before generating any observations.

**Computational contrast.** The demand-one integer problem is exactly Steiner tree. Reachability from the root gives a terminal tree, and a tree can be oriented outwards. Thus the family of integer problems includes an NP-hard case already here, by ordinary set cover. The fractional problem has the polynomial flow formulation of Section 3. The difference between the integer and fractional **cover terms** can be large. For even $m\ge4$ include one leaf per $m/2$-subset. A cover must use $m/2+1$ relays, but weight $2/m$ on each relay suffices fractionally and summing the inequalities proves optimality. This is a $\Theta(\log p)$ ratio for the cover term only. The common cost of connecting $p$ leaves prevents such a ratio for total traffic.

**An equal-capacity example.** Take [Skutella's Steiner instance](https://www.cs.dartmouth.edu/~deepc/PUBS/CDV-full.pdf#page=25). Index seven leaves and seven relays by nonzero vectors of $\mathbb F_2^3$, joining $i$ and $j$ when $i^\top j=1$ over that field. Link the root to every relay. The cover numbers are three and $7/4$. Any two relay vectors have a nonzero common orthogonal leaf, three independent vectors cover all leaves, and uniform weight $1/4$ attains the fractional counting bound. Each of the 35 links carries $1/4$ in the fractional multicast. With $A=2r+t$ the optimal coded and uncoded time-sharing peaks on unit-capacity links are
$$
(14A+35t/4)/35\quad\text{and}\quad(14A+10t)/35 .
$$
Total volume divided by 35 gives both lower bounds. For attainment symmetrize under invertible changes of basis with inverse transpose on the opposite side. This is transitive on root edges and separately on leaf edges. An optimal Steiner tree uses three root edges and seven leaf edges. The expected root degree of a spanning tree can be set anywhere from one to seven by mixing two trees, since the graph without the root is connected and every relay is adjacent to the root. Choose expectation $14/5$ in the coded case and $14/5-t/A$ for the uncoded case. The combined loads are then constant across both edge classes. Independent copies sharing only the root preserve both peak formulas.

For $r=15$ the coded peak is 90, strictly below the uncoded $660/7$. It can be attained in **one** inference. Send 30 groups of four precision coordinates using seven columns in general position as in Corollary A3, placing 30 scalars on every link. For the remaining 150 spanning trees, give each link 60 copies. The uniform spanning-tree mixture above crosses every partition into $q$ parts at least $q-1$ times in expectation. Multiplying by 150 gives at least $150(q-1)$ crossing copies. The same matroid union formula used in Appendix A.1 therefore packs 150 integral spanning trees. No claim of a new Steiner instance is needed.

## B. Digital inference and prediction

Let $\gamma$ be the fractional optimum of the cover in Appendix A.5 with demand one. On these graphs $\beta=p+\gamma$ by applying Corollary A3 at integer multiples of a common denominator.

**Lemma B1 (finite-alphabet inference).** Under the digital assumptions of Section 3.2, on any relay graph of Appendix A.5, the minimum total number of bits needed to recover both posterior moments at every site with uniform error $\varepsilon$ is
$$
K\log_2(1/\varepsilon)+O(1),\qquad
K=2(n-1)r+(n-1+p+\gamma)t .
$$
The best single tree replaces $\gamma$ by $M_1$. Even for one scalar precision the optimal digital coefficient uses the *fractional* value. For example with $m=3$ and $t=1$, the precision part of one locally Lipschitz real-coordinate protocol costs at least 11 scalars. A digital implementation has leading coefficient $10.5$ because it can split the digits of one number. These are different communication models.

**Key step.** Consider two cuts around a leaf. The first isolates the leaf, the second includes all its neighboring relays. Each boundary transcript must determine the same private precision, even though the relays have their own private vectors. Conditioning on the aggregate, we allocate the resulting duplicate information to nonnegative costs at individual relays. Every leaf sees at least one precision block of these costs across its neighbors. This is a fractional cover. The matching upper bound splits integer indices into digits and uses an integer version of the restriction code.

**Corollary B2.** Under the distributional assumptions of Section 3.2 let $D\downarrow0$. Write $K$ for the coefficient in Lemma B1. The minimum digital communication for loss at most $D$ is
$$
R(D)=\frac K2\log_2(1/D)+O(1).
$$
The same substitution holds for a single tree with $\gamma$ replaced by $M_1$. The tree coefficient is strictly larger exactly when $M_1>\gamma$. At budget $F$ bits the smallest achievable excess score is consequently $\Theta(2^{-2F/K})$. The result concerns the exponent at high accuracy. It need not order two implementations at moderate rates.

For the upper bound, uniformly accurate moments give quadratically small KL. For the lower bound, condition on coordinate remainders modulo $\sqrt D$. Under a uniform law on an interior box, fixing a cut transcript preserves conditional independence across the cut. Average accuracy then recovers the required lattice index up to bounded entropy. The overlap in the proof of Lemma B1 therefore survives with only an additive constant. In particular a common coefficient governs real-coordinate batching, individual digital messages and expected log loss on this family.

### B.1 Entropy costs and duplicated information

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

For attainment quantize each bounded coordinate on a common grid fine enough that the final smooth posterior has error at most $\varepsilon$. Known offsets give nonnegative indices of size $O(1/\varepsilon)$. Write a rational optimal cover with common denominator $d$. Split each precision index into $d$ base-$D$ digits with $D=\lceil (K_0/\varepsilon)^{1/d}\rceil$ and sufficiently large fixed $K_0$. Run Appendix A.5 on each such vector, using integer Vandermonde columns and $d\gamma$ relay columns in total. Multiply digit vectors by a common multiple of the absolute determinants of the chosen bases before expansion. The coefficients are integers of magnitude $O(D)$ at fixed graph size. So are the sums forwarded by relays. The root reconstructs the scaled digit sums, divides exactly and recombines by place value, allowing carries. The $pd+d\gamma$ transmissions per precision coordinate each cost $a/d+O(1)$ bits. Broadcast the integer sums and use an ordinary tree for the vectors at $a+O(1)$ bits per aggregate coordinate. Grid counting across each tree cut as in Appendix A.4 gives the tree lower bound, attained by sending quantized sums. $\square$

### B.2 Expected log loss and lattice conditioning

**Proof.** A uniform moment error of order $\sqrt D$ gives KL of order $D$ by Taylor expansion on the compact positive definite domain. For the reverse implication, restrict to the box and replace its input distribution by the independent uniform law. The lower density bound increases expected loss by at most a fixed factor. Each site's sum estimate can be chosen with mean squared error $O(D)$. Indeed in a compact neighborhood of the exact moments, Gaussian KL controls squared Euclidean mean and squared Frobenius covariance error by uniform curvature. The local inverse of Section 2 is uniformly Lipschitz there. Outside the neighborhood KL is bounded away from zero by the Gaussian KL formula and compactness of the targets, so a bounded fallback estimate suffices. The KL formula is coercive in the predicted moments at uniformly nondegenerate bounded targets. One can choose a single compact enlarged range of output moments and project the recovered sum onto the known bounded range.

Put $\delta=\sqrt D$. Condition the analysis on the coordinate remainders $U$ of the inputs modulo $\delta$. Conditioned on $U$ the integer indices are independent uniform grids with sizes comparable to $1/\delta$ in every coordinate. Let $Z$ now denote the exact sums of these indices. All the entropy estimates in Lemma B1 continue to hold **conditional on $U$**, with $a=\log_2(1/\delta)$, provided the recovery steps lose only $O(1)$ bits. We verify those steps.

From the input $Q_i$ and incident transcript $T_i$, the squared error bound allows recovery of $Z$ up to integer noise of bounded second moment by rounding at scale $\delta$ after subtracting the known remainders. Compare the unconditional noise law with the fixed mass function proportional to $\exp(-\|e\|^2)$ on the integer lattice. The cross-entropy is bounded by a constant plus the expected squared norm. This also bounds conditional entropy averaged over remainders and transcripts. Hence $H(Z\mid T_i,Q_i,U)=O(1)$. Conversely $T_i$ and all other inputs allow simulation of another site's estimate, and after subtracting its known partial sum the same argument gives $H(Q_i\mid T_i,Q_{-i},U)=O(1)$, using indices for $Q_i$. For fixed $U$, the event of a specified $T_i$ is a rectangle across site $i$ and the remaining sites. Each side can check its own sent packets by simulating with the prescribed incoming packets. Independence on the box therefore gives
$$
H(Q_i\mid T_i,U)=H(Q_i\mid T_i,Q_{-i},U)=O(1).
$$
It follows that $H(Z\mid T_i,U)=O(1)$ and $H(Q_{\mathrm{all}}\mid T,U)=O(1)$. The constants are averaged over $U$ and transcripts, as required for conditional entropy. Also $H(T\mid U)=H(Q_{\mathrm{all}}\mid U)+O(1)$ by determinism. Apply the same rectangle argument to the cut $\{i\}\cup N(i)$. Its exterior can simulate the root output and subtract the exterior precision sum. Hence $H(X_i\mid B_i,U)=O(1)$, and conditioning further on $Z$ preserves this bound. In particular $I(T_i;B_i\mid Z,U)\ge H(X_i\mid Z,U)-H(X_i\mid B_i,Z,U)-H(X_i\mid T_i,Z,U)\ge L-O(1)$, the overlap used in the relay certificate. The proof of Lemma B1 now works up to additive constants. On a tree the receiving component can simulate an estimate using its own inputs and the transcript entering it. Subtracting its own partial sum and using the same bounded-entropy estimate forces the corresponding cut cost. Fixing all random seeds to an outcome with no larger average loss also gives the expected-loss converse for randomized computations with the same fixed bit budget. $\square$

## C. Posterior risk at fixed communication

### C.1 Integer code and cut reference

Use the seven relay columns indexed in the order $(1,3,5,7,2,4,6)$ on the binary incidence graph of Appendix A.5. They are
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

**Proposition D1.** For any partition $\mathcal P$ into $q\ge2$ blocks,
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

**Proof of Theorem C.**

Let $S=V$, $d=r+t$ and $\lambda=\min_{\mathcal P}\sum_{e\text{ crossing }\mathcal P} b_e/(|\mathcal P|-1)$ with symmetric positive per-direction bit capacities $b_e$. Normalize time by the maximum ratio of directed load to capacity. For full-dimensional inputs and Gaussian targets as in Corollary B2, the optimal such budget for expected excess log loss $D$ is
$$
F_*(D)=\frac{d}{\lambda}\,\frac12\log_2(1/D)+O(1).
$$
For uniform moment error $\varepsilon$, replace the last factor by $\log_2(1/\varepsilon)$. This is a load budget, without a deadline for causally ordered transmissions.

For the lower bound take a partition into $q$ blocks, reveal the remainders in the conditioning of Appendix B and additionally condition on all but one representative index tuple per block. For the expected-loss version first restrict the law to the independent box. Do not fix low-probability inputs and assume the same error. Average over all this conditioning. The representative indices remain independent uniform grids. With $a=\frac12\log_2(1/D)$, each representative and their sum have entropy $da+O(1)$ separately. The exterior of each block can simulate an estimate of the sum and subtract the other terms. The rectangle argument yields recovery of its representative from its incident transcript up to $O(1)$ bits. The block itself can estimate the sum, so its incident transcript also recovers the total up to $O(1)$ bits. The proof of Proposition D1 now gives a crossing requirement $2(q-1)da-O(1)$ in bits, proving necessity. The uniform version uses the exact grids of Appendix B.

For sufficiency quantize the $d$ coordinates to $a+O(1)$ bits apiece. A sum over any subset fits in the same leading length since the graph is fixed. Split the binary expansion of each index into digit groups proportional to an optimal fractional tree packing normalized to mass one. Integer rounding and carries cost only $O(1)$ per group. For each group use two passes on its assigned tree, summing digits with sufficient headroom and distributing the result. Recombine locally by place value. The load per direction on link $e$ is at most $b_e da/\lambda+O(1)$. Smooth posterior inversion and the quadratic KL bound prove attainment. The proof needs no finite-field approximation to a Gaussian posterior.

If $S$ is connected but smaller than $V$, the unconditional entropy bound of Appendix B gives total leading coefficient $2(n-1)r+(n+k-2)t$, achieved by a spanning tree whose terminal hull uses $k-1$ edges. In this case digit packing is unnecessary for minimum total cost. The nonuniform peak objective remains different.

### D.2 Unequal directional capacities

**Directional budgets.** Consider an all-active one-way ring of n vertices with $n\ge3$ and positive capacities $c_i$ on arcs $i\to i+1$, in integers for synchronous field uses and in real units for Gaussian bandwidth. The sharp rate for finite-field summation is
$$
\lambda_{\to}=\min\left(\frac{\sum_i c_i}{2(n-1)},\quad \min_{M}\frac{\sum_{i\in M}c_i}{2|M|-1}\right)
$$
where $M$ ranges over nonempty matchings of ring arcs. The formula of Theorem C then uses this rate in place of the symmetric packing value for the Gaussian posterior as well.

**Converse.** The total requirement follows from the singleton partition. Fix a matching $M$ of size $q$. Removing it leaves $q$ components, each with at least two vertices. Let C be the transcript on the removed arcs, B_i the list on matched arc i and X_i the input of its head. Given the total Z, C determines the q component sums U by the boundary argument. For $q=1$ the only component sum is $Z$. The q head inputs are jointly independent of U for independent uniform field data, and independent conditional on Z. Each head recovers $Z$ from its own input and $B_i$, so
$$
\delta_i=H(Z\mid B_i)\le I(X_i;B_i\mid Z)
$$
by independence of $X_i$ and $Z$. In field units $H(C\mid Z)\ge(q-1)L+\sum_i\delta_i$, since $I(X;C\mid Z,U)\ge\sum_i I(X_i;B_i\mid Z)$. Summing $H(B_i)=H(B_i\mid Z)+L-\delta_i$ proves the bound. For the digital Gaussian model use the conditioned lattice and write L for one site's leading entropy. Independence of the head vector and U is replaced by mutual information $O(1)$ since each component has an independent non-head summand of full dimension. All recovery entropies are bounded as in Appendix B. The same inequalities thus hold up to additive constants.

**Attainment.** For desired demand R, assign nonnegative root weights $z_i$ summing to R. A reduction path into a root followed by a broadcast path from that same root has combined load $2R-z_i-z_{i+1}$ on arc i after mixing. Feasibility is equivalent to the minimum weight of the nonnegative weights satisfying $z_i+z_{i+1}\ge 2R-c_i$ being at most R. Its dual maximizes $\sum_i(2R-c_i)y_i$ over $y_i\ge0$, $y_{i-1}+y_i\le1$. Extreme points are matchings plus the all-half point on an odd cycle. Indeed a zero entry leaves a bipartite path, and with all entries positive the only isolated solution requires all adjacent sums tight and odd length. The displayed bounds are exactly the resulting tests. Clear denominators and pipeline, or split fixed-width integers into digits in the Gaussian problem and round each root share with bounded overhead.

For capacities $(1,2,1,2)$ the total and individual-link tests give one, whereas the matching of opposite low-capacity arcs gives the exact rate $2/3$.

## E. Additional digital converses

Consider any graph with $k\ge2$ active sites. Lemma B1's bit-counting step, including the lattice version of Corollary B2, gives a baseline $[2(n-1)r+(n+k-2)t]a$ plus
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
As in Lemma B1, $d_j\ge0$ and their sum is at most $D_*$. In each column assign the distinct colors $1,\ldots,s_j$ to its incidences with adjacent groups (including zero-length cells), giving color $s_j$ to the smallest adjacent group. For $c=1,\ldots,s$, form $F_c$ by deleting cells of color $c$. Every $F_c$ determines the group precision sums $X$ up to bounded entropy. Assign each relay to the group whose incidence was deleted, or arbitrarily if none was deleted. All packet boundaries of the resulting groups are retained. Each such boundary recovers its group's precision sum by the substitution or rectangle argument of Appendix B. The deleted direct active edges are all internal. Since $H(X)=(g-1)L+O(1)$ and every cell occurs $s-1$ times, the chain rule conditional on $X$ gives
$$
(g-1)L \le \sum_{c=1}^s H(F_c)-(s-1)H(Y)+O(1).
$$

Expand each $H(F_c)$ by column. If $c>s_j$, all previous columns and the current column are retained in full and the term is $h_j$. If $c=s_j$, each row retained in the current column has retained its entire history. In fact a deleted cell of color $s_j$ in a previous column must have been its minimum row and that minimum cannot exceed the current one. Thus the term is at most the sum of the retained $e_{ij}$. For $c<s_j$ ignore the retained past, and use the entropy of the current subcolumn, at most $b_j$ plus the sum of the retained $e_{ij}$ by data processing. Summing these bounds and subtracting $(s-1)H(Y)$ yields at most
$$
\sum_j(s_j-1)d_j\le(s-1)D_*.
$$
This proves the bound. The allocation depends on the partition and cannot automatically be used for a different partition.

**Two sharp classes.** Use the connected components of the active subgraph as groups. If $g=1$, no excess is needed. If $g>1$ and $s=2$, each connecting relay can merge at most two components. A tree using $g-1$ such relays is obtained by choosing a spanning tree in the component adjacency graph. Its terminal hull has $k-1+g-1$ edges, meeting the bound. This includes the alternating six-cycle with $k=3$, where a local fractional cover alone would charge only $3/2$ extra instead of two.

If one active component touches every relay, the argument of Lemma B1 on the grouped rows gives the fractional cover $\gamma$ of the other components. For attainment choose one incidence for each adjacent component-relay pair. Within each nonroot component, expand *each* site's digit vector in the component's selected basis, then sum each coefficient along a spanning tree rooted at the endpoint of its own designated outgoing incidence. There are $d$ coefficients per precision index, costing $a+O(1)$ bits per internal tree edge even when they travel in opposite directions. Each relay forwards its combined coefficients to an adjacent site in the root component. There multiply by the corresponding integer columns and combine partial digit vectors with the root component's inputs on one internal spanning tree. The same per-edge bound holds, since only a fixed number of digit vectors with fixed coefficients is added. This pays $(k-g)t$ internally and $(g-1+\gamma)t$ externally in leading coefficients. Global precision broadcast and the two vector passes use spanning trees. For a single tree, contracting the components shows that any terminal hull needs at least $M_1$ relays, attained by the same construction with an integral cover. Thus $K=2(n-1)r+(n+k-2+\gamma)t$ and the tree coefficient replaces $\gamma$ by $M_1$.

### E.1 Chains of passive sites

The following bound applies also when inactive sites are adjacent. Work with the same conditional entropy convention as above. Give physical links a common order, treating each bidirectional transcript as one variable. Partition the links into color classes $C_j$. For every edge require that at least one endpoint has all its earlier incident edges in the same class as that edge. Write $p_j$ for the number of connected components containing terminals after deleting $C_j$. Then
$$
D_*\ge \left[\sum_j(p_j-1)-(k-1)\right]L-O(1).
$$
Indeed expand each local entropy in edge order. For each edge the selected endpoint term is at least the entropy of the variable given earlier variables of that color. The other endpoint contributes at least the entropy given the full preceding list. Consequently $D_*\ge \sum_j H(T_{C_j})-H(T)$. For the full precision inputs $X$ the conditional entropy $H(X)=(k-1)L+O(1)$. Each $T_{C_j}$ recovers the terminal sums in its $p_j$ components to bounded entropy by the same cut argument. Thus $I(T_{C_j};X)\ge(p_j-1)L-O(1)$. Since $\sum_j H(T_{C_j}\mid X)\ge H(T\mid X)$ the result follows. Private vector traffic has not been deleted.

Start with any connected terminal graph and replace each edge $e$ by its own path of length $\ell_e\ge1$, with inactive interior vertices. Order the terminals. Direct each path from its smaller to its larger terminal for purposes of this construction, and give its edges colors $\ell_e,\ldots,1$ in that order. Process paths by increasing initial terminal, completing each path in sequence. On all but the last edge, the arriving endpoint has no previous incidence. On the last edge, the arriving terminal has seen only color one since its outgoing paths have yet to be processed. On deleting color $j$, terminal connectivity is exactly that of the original edges of length less than $j$. Therefore $\sum_j(p_j-1)$ is the weight of the minimum spanning tree at lengths $\ell$, by Kruskal's algorithm. The minimum terminal hull has that many physical edges. The best tree attains the resulting sharp digital lower bound, even with arbitrary cycles in the unsubdivided graph.

For two active vertices on an arbitrary graph, use the distance layers from one of them. First delete the within-layer packets from the entropy calculation by the monotonicity argument above. Process the remaining edges in increasing order of layer, giving each layer cut its own color. On the retained edges the farther endpoint has seen only its own layer cut so far. The cut transcripts across the first $s$ layers, where $s$ is the terminal distance, all recover the precision of the source. The same entropy calculation with these actual layer boundaries gives $\sum_j(p_j-1)\ge s$ in the bound using the original graph's cuts. A shortest path extended to a tree is optimal.

## F. Measured-signal bandwidth experiment

The [implementation](../../experiments/gaussian_routes/bandwidth.py) uses the [data loader](../../experiments/gaussian_routes/real_data.py) and the rank-three fit of [study 5.3](EXPERIMENTS.md). On [Multiple Features](https://doi.org/10.24432/C5HC70), each of six views is reduced to three principal coordinates using training data. The two splits are a stratified split and held-out digits zero and one. SARCOS uses the official and file-order splits described in study 5.3. Each site of dimension $a$ has the unit baseline, plus an independent precision $.25I+GG^\top/a$ and its Gaussian information observation. All random numbers use independent validation and test seeds. The exact reference uses the same Gaussian posterior, ignoring communication limits. Reconstruction uses all site coordinates including SARCOS torque. The physical graphs and observation noise are simulated.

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

Here is a direct verification of the shrinking step for these costs. Among surcharge minimizers choose one minimizing total rank. The uncrossing inequality in G.4, applied to the raw hyperedges, implies that two tight partitions have a tight common refinement. Indeed, their weighted right side is exactly its required value, and every term of the left side must meet at least its requirement, with the requirements summing to that same value. The partition into one block is tight. Thus there is a finest tight partition. No positive hyperedge can contain two terminals in one block of it. Otherwise deleting one of these terminals from that hyperedge on a sufficiently small amount of its mass preserves every tight inequality, changes slack inequalities continuously, and cannot increase the surcharge. This would reduce total rank. Every positive hyperedge therefore contributes its full rank to the finest tight partition. Tightness bounds total rank above by $k-1$, proving equality.

Assigning $k$ units free to every direct pair satisfies all partitions splitting any such pair. The remaining partitions are precisely those of $A$. Each positive-cost star can be extended to all neighbors of its relay without decreasing its rank on any partition. A zero-surcharge full star has neighbors in just one component. This gives $\xi$. For a terminal tree the analogous surcharge is the smallest number of relays whose neighborhoods connect $A$, by counting vertices in a tree and taking a spanning tree on the chosen connected subgraph.

For the converse use Appendix E, keeping the original $k,n$ in the baseline. Delete direct packets and merge active rows by component. A relay incident to only one row can be assigned to that row and its internal packets dropped. Merge each duplicate or contained neighborhood into a maximal superset column, concatenating packets in each row. These operations cannot increase $D_*$ by deletion and subadditivity. Each group boundary used below lifts to a physical cut by keeping all members of a merged column together, including their private vectors. The cut therefore recovers the appropriate group precision sum up to bounded conditional entropy as in Appendix B. The same dominance preserves both $\xi$ and the minimum relay count. If $g=1$, the baseline is sharp. Below assume $g\ge2$.

### G.3 Checking small relay graphs

A restricted dual already suffices for [all 175 connected families of maximal relay neighborhoods on two through five active components](../../experiments/gaussian_routes/clut/clutter.json). The [independent checker](../../experiments/gaussian_routes/check_clutter.py) enumerates increasing bit masks, excluding supersets of earlier choices, and groups them by permutations. The numbers of labeled families are 1, 5, 84 and 6,348. Up to permutation they are 1, 3, 14 and 157, of which 0, 0, 2 and 24 improve strictly on trees. Each has matching rational primal and dual values. The dual uses singleton cuts and at most one other partition. For that partition's column order in Appendix E, merging component rows reduces the sum of conditional row increments in each column. The unmerged $d_j$ therefore satisfy the same partition inequality as well as every singleton inequality by Appendix B. The next argument removes the size and support restrictions.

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
* Take ordinary lists $O_u$ indexed by $0\le u<1$. In each column $j$, starting at zero, place half-open intervals $[u,v)$ **from coarse to fine without gaps**. At each level $\ell$, give each neighboring block other than the first one an interval of length $y_\ell$, in any order within the level. During this interval delete the cells belonging to that block in column $j$. The end of this level in column $j$ is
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

**A laminar inequality.** Let $h$ be a normalized monotone submodular function on the cells of an array $T$, with missing cells allowed. Write $R$ for the sum of all row and column ranks. Suppose $D$ takes from each column all cells in one chosen row block, or none. Suppose any two chosen blocks are disjoint or nested. Then
$$
h(D)+h(T\setminus D)+h(T)\le R .
$$
Start with one set per row and one per column. Adjoin the row singletons and the full set of rows to the hierarchy of blocks. Process blocks from the bottom up. At a singleton start with its row. At an internal block merge its children's sets by taking unions one at a time, saving every intersection. Then merge in the columns that chose this block, again saving intersections. The resulting set contains precisely the rows below the block and the entire columns assigned in its subtree. Merging children intersects only outside $D$, since a column from one child selects cells only in that child. Adding a column intersects exactly in its selected cells. At the root add the unassigned columns. Each cell starts twice and ends once in the final union, so the saved intersections partition $T$ into pieces each contained in $D$ or its complement. Submodularity at each merge and subadditivity on each side prove the inequality.

**Upper bound.** Write $D_u=T\setminus O_u$. The special lists are nested when each column fixes its own anchor neighbor. Take chain increments of entropy in order of entry into the special lists, breaking ties arbitrarily. These nonnegative modular weights equal the entropy on every special list and underestimate it on every set. Each cell occurs in the special lists for the same total weight as in $D_u$. Hence $\sum_\ell y_\ell H(S_\ell)\le\int H(D_u)\,du$. All column omissions in $D_u$ are blocks of a common hierarchy. The laminar inequality therefore gives the upper bound $R-2H(T)$ after subtracting $H(T)$, with $R$ the sum of row and column entropies. This is at most $D_*$ by the row and column accounting of Appendix E.

Taking an optimal dual chain proves $D_*\ge \xi L-O(1)$. Adding the baseline gives $K_\beta a-O(1)$, matching G.1. No degree bound on a relay or common neighboring component was used. $\square$

## H. Adjacent relays

**Removing nuisance entropy.** Work in units of L bits. Condition on Z and lattice remainders. Let X be all terminal precisions, H=k−1. On the ground set of physical transcript variables and auxiliary variables consisting of X and all relevant group sums, write f for normalized entropy. For links alone write g(A)=f(A|X). Choose modular z on the links by chain-rule increments of g in a fixed order. It has z(E)=g(E), z(A)≤g(A). Extend it by zero on auxiliaries and set
$$
h(A)=\min_{B\supseteq A}(f(B)-z(B)).
$$
Monotonicity follows by containment of feasible sets. Uncrossing minimizing supersets gives submodularity since $f-z$ is submodular. Also $f(B)\ge g(B\cap E)\ge z(B)$, so $h(\varnothing)=0$. For an auxiliary collection $W\subseteq B$, $f(B)-z(B)\ge f(W)+f(B\cap E\mid W)-f(B\cap E\mid X)\ge f(W)$. Taking $B=W$ shows that auxiliary ranks are preserved. A recovery relation at bounded entropy cost persists under h by adjoining the decoded variable to a minimizing superset and conditioning. Thus h(E)=H+O(1/L), h(A)≥p(A)−1−O(1/L) for p(A) active components after deleting A. Moreover $\sum_v h(\delta v)-2h(E)\le D_*/L$ by the modular cancellation and h(E)=f(E)−z(E) (adding auxiliaries to E can only increase f).

### H.1 Different distances and cyclic two-port networks

Start with a connected bipartite skeleton, with $k\ge2$ active terminals $A$ on one side and inactive relays on the other. Replace each incidence $p=ij$ by a connected two-port graph with private inactive internal vertices. Allow cycles. Write $b_p$ for the shortest port distance, $s=\min_p b_p$, and $z_p=b_p/s-1$. These $z_p$ are price increments, unrelated to the modular vector used above. Keep the physical vertex count in the baseline. Write $H=k-1$.

**A certificate for unequal distances.** Take a chain of partitions of $A$ with nonnegative weights $y_\ell$. Choose an anchor neighbor $f_j$ independently for each relay $j$. Define $v=\sum_\ell y_\ell r_{\pi_\ell}(A)$. Suppose for every nonempty $C\subseteq N_j$ we have
$$
\sum_\ell y_\ell r_{\pi_\ell}(C)\le
1+\sum_{i\in C\setminus\{f_j\}}z_{ij}. \tag{H1}
$$
Then Theorem B's digital lower bound holds with $s(H+v)$ in place of $\beta$. If this number equals $\beta$, the coefficient is sharp. It is always sharp at equal distances. **In particular the coefficient is sharp if each relay either has degree at most three or touches some terminal by a distance-$s$ gadget.** The terminals may all differ and the remaining distances are arbitrary. There is no bound on the number of adjacent relays within a gadget.

**Why this target?** The physical bidirected optimum equals that of the skeleton at prices $b_p$. Lift along shortest paths for one direction. Conversely layer each gadget by distance from its active end, capped at $b_p$. For each arc orientation average capacities across the $b_p$ successive layer boundaries. Each skeleton cut lifts by choosing one boundary independently in each crossing gadget and keeping every other gadget intact. Averaging these inequalities proves feasibility at no greater cost.

On the skeleton, the weighted partition equivalence in G.2 applies. The normalized cost of a star on $C$ of size at least two is $|C|+\sum_{i\in C}z_{ij}$. Subtract its rank $|C|-1$. The remaining charge is monotone under inclusion, with singletons free. The same shrinking proof gives $\beta/s=H+\max v$ under the full constraints
$$
\sum_\ell y_\ell r_{\pi_\ell}(C)\le 1+\sum_{i\in C}z_{ij}. \tag{H2}
$$
Uncrossing gives a chain for (H2). A shortest arm with $z_{f_j j}=0$ gives the same constraints in (H1) and (H2) for its column. We will also give a different construction that needs only (H2) for any column with at most one nonsingleton neighboring block at each level of the optimal chain.

**Proof.** Suppress $O(1/L)$ errors for this fixed graph and chain. Contract equal distance layers as above. Deleting internal links and taking unions cannot increase total incident rank. Among the consecutive link bundles on path $p$ choose one, $E_p$, of least $h$-rank. Call the array of these chosen cells $T$. All skeleton cuts lift, so $h(T)=H$ and group sums are recoverable as in G.4. Write $R$ for the sum of the ranks of the rows and columns of $T$. The original sum of incident ranks is at least
$$
R+\sum_p(b_p-1)h(E_p). \tag{H3}
$$
Indeed from both endpoints move each star's incidence one step at a time towards the chosen bundle. For outside cells $D$, current bundle $U$ and next bundle $V$, submodularity gives $h(D,U)+h(U,V)\ge h(D,V)+h(U)$. Each internal star along the path pays once, leaving at least $h(E_p)$.

Apply G.4 on $T$ with $h$ replacing normalized entropy. Chain rules, conditioning inequalities and recovery there require only monotonicity, submodularity and the auxiliary ranks. Use the anchor block of each column in place of the first neighboring block throughout G.4. Shorten each ordinary deletion interval for block $B$ other than the anchor block at level $\ell$ in column $j$ to a length $\tau_{\ell B}\in[0,y_\ell]$ depending on the column. Pack these lengths without gaps in the same order. We claim that their total can be at most one while
$$
\sum_{\ell,B\ni i}(y_\ell-\tau_{\ell B})\le z_{ij}
$$
for each neighbor $i$, summing only over the nonanchor neighboring blocks.

Fix the column. The dual of minimizing total length under these deficits and interval bounds has value
$$
\max_{p_i\ge0}\left\{
\sum_{\ell,B}y_\ell\min\left(1,\sum_{i\in B\cap N_j}p_i\right)
-\sum_{i\in N_j}z_{ij}p_i\right\}.
$$
Set $p_{f_j}=0$ and truncate all entries at one without loss. For this column choose a row order in which all blocks of the chain are intervals. Lay out segments of lengths $p_i$ consecutively in this order. Select the subset $C'$ of segments hit by $U+\mathbb Z$ for uniform $U\in[0,1)$, using half-open segments. The probability of selecting a row is $p_i$. The probability of hitting a block is the indicated minimum by contiguity. The number of nonanchor blocks hit at level $\ell$ equals $r_{\pi_\ell}(C'\cup\{f_j\})$. Taking expectations in (H1) bounds the dual by one. This proves the claim. Mark each such block on a subinterval of length $\tau_{\ell B}$ in its level, allowing overlaps among different blocks. Special lists are nested, so a given cell belongs to them on a suffix. Its unmarked special time is at most $z_e$, giving (H7) below.

**A schedule sufficient for the full dual.** Parametrize the given partition chain by $x\in[0,Y)$ from coarse to fine, with a level of length $y_\ell$ for each positive weight. At each $x$ each column independently anchors one of its neighboring blocks. The special list $S_x$ omits the anchor block in each column. Mark any number of nonanchor blocks in that column for ordinary deletion. Require the integral of the number marked to be at most one per column. Write $t_e$ for the time the block containing cell $e$ is marked. Require also
$$
|\{x<Y-t_e:e\in S_x\}|\le z_e . \tag{H7}
$$
All functions use finite subdivisions fixed independently of $L$. Time here indexes inequalities, not rounds of the protocol.

Subdivide at every switch in every column. For each column pack the marked blocks from coarse to fine without gaps in a separate unit interval, one interval per mark as long as its sublevel. In ordinary list $O_u$ delete the selected block for that column at $u$, if any. Put $D_u=T\setminus O_u$. The lower bound by restoration in G.4 gives
$$
H+v\le\int_0^1 h(O_u)\,du+\int_0^Y h(S_x)\,dx .
$$
Indeed, assign each relay to its own omitted block to recover the group sums at a special list. While restoring a sublevel, all later omissions in a column still belong to one current block. Order columns by decreasing cumulative endpoint through this sublevel. Whenever a cell is restored, every previous column has no finer omission. All restored cells belong to the current special list, and each special cell is restored for either zero time or the sublevel length. The conditional increments in G.4 are nonnegative. Repeated partitions create only finitely many bounded errors. This step uses the auxiliary sum variables of actual transcripts.

Let $T_x=\{e:x\ge Y-t_e\}$. The sets $T_x$ are nested even if the $S_x$ are not. By (H7), monotonicity and subadditivity,
$$
\int_0^Y h(S_x)\,dx\le \int_0^Y h(T_x)\,dx + Z',\qquad Z'=\sum_e z_e h(e).
$$
Take modular chain increments $a$ of $h$ in order of entry into $T_x$. Then $a(T_x)=h(T_x)$ and $a(F)\le h(F)$ for any set $F$. As each cell occurs for time $t_e$ on both sides,
$$
\int_0^Y h(T_x)\,dx=\int_0^1 a(D_u)\,du\le \int_0^1 h(D_u)\,du .
$$
By the laminar inequality of G.4, $h(D_u)+h(O_u)\le R-H$ because ordinary omissions come from the same partition hierarchy. Summing singleton ranks gives the alternative upper bound $\sum_e h(e)$. Combining gives
$$
R-2H+Z'\ge v,\qquad \sum_e h(e)-H+Z'\ge v .
$$
Add the first inequality to $s-1$ times the second. Since $(s-1)+sz_e=b_e-1$, the right side of (H3) is at least $H+s(H+v)$. This proves the claimed lower bound.

**Arbitrary prices on columns with at most one nonsingleton block at a time.** Restrict the chain to the neighbors of one relay. Suppose at each level at most one block has size greater than one. This includes every relay of degree at most three. Denote the continuing block by $B(x)=\{i:r_i>x\}$, with all other blocks singletons. If all remaining blocks become singletons, choose one member of the last continuing block to stay until $Y$. Use any one neighbor if they start as singletons. A nonsingleton block may persist to the end. The case $Y=0$ is immediate.

Omit the column index. Put
$$
P_i=(Y-z_i)_+,\quad R_0=\max_i\min(P_i,r_i),\quad
q_i=(P_i-r_i)_+,\qquad W=R_0+\sum_i q_i .
$$
We claim $W\le Y+1$. Take $C$ to consist of all positive-$q_i$ rows together with a maximizer for $R_0$. When $R_0=0<W$ choose a positive-$q_i$ maximizer. The case $W=0$ is trivial. Every chosen row has $P_i=Y-z_i>0$. The integral of the number of blocks meeting $C$ is $\sum_{i\in C}(Y-r_i)+\max_{i\in C} r_i$. Subtracting $\sum_{i\in C}z_i$ gives $W$. Indeed the maximum exit time of positive-$q_i$ rows is at most $R_0$, and a maximizing row with $r_i>R_0$ contributes $P_i-r_i=R_0-r_i$. Now apply (H2).

* If every $q_i\le Y-R_0$, anchor $B(x)$ up to $R_0$. Every positive-$q_i$ row is a singleton after that. Trim $(\sum_i q_i-(Y-R_0))_+$ from their demands in sequence, exhausting each before going to the next. Write $t_i$ for the amounts trimmed. Mark each such singleton on $[Y-t_i,Y)$. In the tail starting at $R_0$, give the single partially trimmed row, if any, the first $q_i-t_i$ units of anchor time. Then give each untrimmed singleton its demand. Fill unused time by anchoring the continuing block. No marked singleton is the anchor. For a partially trimmed row, $R_0+q_i-t_i\le Y-t_i$. For any positive-$q_i$ row its initial anchor interval has length $r_i$. Thus by $Y-t_i$ it has received at least $P_i-t_i$ anchor time. A zero-demand row already has enough from the initial interval. This is (H7). The total marked time is at most one.
* Otherwise choose $i$ with $q_i>Y-R_0$ and put $a=Y-q_i$. Then $r_i\le a<R_0$. Anchor $B(x)$ up to $a$ and singleton $i$ thereafter. Mark the continuing block on $[a,R_0)$ and each other row $j$ as a singleton on $[r_j,r_j+q_j)$. The total marked time is $W-Y\le1$. Row $i$ has no marks and is anchored for $r_i+Y-a=P_i$. Row $j\ne i$ is anchored for the first $\min(a,r_j)$ units and marked for $t_j=(\min(R_0,r_j)-a)_++q_j$. Their sum is $\min(R_0,r_j)+q_j\in[P_j,Y]$. Thus the initial anchor time ends no later than $Y-t_j$ and suffices for (H7).

The construction is per column and may be combined with fixed anchors on other columns. $\square$

**Direct active links.** We may also include any graph of unit links on the active sites. Contract its connected components, retaining the shortest price from each component to each relay. Apply the sufficient conditions to this reduced bipartite graph, which has $g$ active components in place of $k$ terminals. If its optimum is $\beta'$, then $\beta=k-g+\beta'$.

To see the identity, first collapse the two-port graphs to their distances by the layer argument. Subtract rank from cost with normalization one as in G.2. Direct pairs have zero surcharge. Their components may be contracted since every partition separating such a pair is covered at zero surcharge. In any relay star, retain a single cheapest incidence per component it meets. This preserves all remaining partition ranks and cannot increase the surcharge, since the cost of each discarded incidence is at least one. If the star meets just one component, discard it. Conversely each reduced star lifts at the same surcharge. The surcharge optima coincide, and the baseline rank changes from $k-1$ to $g-1$.

For the converse delete the direct packets in the excess term of Appendix E and merge rows within each component. Retain all parallel two-port networks between a component and a relay as a single such network with the shortest port distance. Layer from the contracted component, capping at this minimum even along longer branches. Vertices at or beyond this distance merge into the relay layer, and every layer boundary lifts to a physical cut. All group cuts lift by keeping each component intact. Condition on the $g$ component sums when removing nuisance entropy in H, in place of the individual precisions. These sums have conditional rank $g-1$ up to $O(1/L)$ in the normalization used there. Indeed, before conditioning on the grand total, each component sum has entropy $L+O(1)$ by conditioning on all but one summand for the lower bound and counting possible values for the upper bound. The component sums are independent given the remainders. The grand total removes $L+O(1)$, and information-vector totals are independent on the product box. Thus the required excess in units of $L$ is at least $\beta'-(g-1)=\beta-(k-1)$ up to bounded errors after rescaling, with the original $k,n$ in the baseline. If $g=1$, the baseline already suffices.

**Where the schedule fails.** Take four terminals, one relay touching all four at normalized prices $7/2$ and two more relays touching the pairs $12,34$, each at prices $1,3$. Multiply all prices by two and realize the resulting integer distances by paths. The chain with $12|34$ for length two and the singleton partition for length three attains $v=11$. For the central relay the left sides of (H2) are at most $5,8,11$ for subsets of sizes $2,3,4$. For each pair relay the left side is three. The full-set constraint at the central relay proves optimality.

In fact no optimal chain can satisfy (H7) under the stated marking rules. Remove trivial partitions, which add equally to the horizon and the initial anchor time of every row without changing (H7). Write $b,c\le3$ for the durations when the two pairs are split. At every level the number of blocks minus one is at most one plus the number of split pairs, so $Y\ge 11-b-c\ge5$. A pair split at the first level would stay split for all $Y$ units, contradicting its bound of three. Thus both pairs are initially intact, hence the first nontrivial partition is $12|34$ and all later ones refine it. Thus $Y+b+c=11$. In the central column each row needs anchor duration plus marked duration at least $Y-5/2$ by (H7). The four rows need $4Y-10$ in total. Anchors can cover at most $2Y-\min(b,c)$ row-time units, and marks at most two. The deficit is at least $2Y+\min(b,c)-12=10-2\max(b,c)-\min(b,c)\ge1$. This obstructs the sufficient schedule. The central star already has the optimal fractional cost, $3+11=14$ in normalized units. In fact H.3 below certifies the digital lower bound for these paths. Split at the central relay into one piece per pair. The relay is marked in both pieces. Regard each seven-edge path from it to another marked vertex as two paths of lengths three and four meeting at an inactive degree-two relay. Every relay in either resulting skeleton now has degree two, so H.1 applies separately.

A closely related example escapes both arguments. Add one relay on pair $13$ with both prices four before rescaling. This does not cut off the displayed dual chain. The upper bound and obstruction persist. Removing the central relay now leaves the path through $2,1,3,4$ and the pair relays, and deleting any other vertex also leaves the skeleton connected. Neither the marking construction on this skeleton nor the split at the central vertex proves the lower bound here. This says nothing about other possible proofs.

### H.2 A finite certificate for infinitely many lengths

**Proposition H.** On the four-terminal skeleton with relays at the triples $012,013,023$ and on the cube obtained by adding the triple $123$, every rank function in the relaxation below admits one fractional multicast meeting all the rank budgets (H6). Thus even the relaxation without auxiliary variables certifies the sharp coefficient $K_\beta$ after replacing the links by separate two-port networks of arbitrary positive port distances.

A search limited to a common row order can miss. The direct proof above already covers the digital cost for both skeletons. A stronger question asks whether the same inequality holds without the auxiliary variables for group sums. We give a computer-assisted proof. The same certification problem can be posed for any fixed skeleton. This reduces an unbounded family of lengths to finite inequalities, with no assurance that all of them will hold.

**General test.** The representative construction (H3) works for any skeleton by choosing one endpoint per gadget to start the layers. On the representative cells let $\mathcal P$ consist of normalized monotone submodular functions with $h(E)=H$ and $h(J)\ge p(J)-1$, where $p(J)$ counts components containing terminals upon deleting links $J$. These inequalities hold up to bounded errors by recovering the component sums at lifted boundaries. Write $R(h)=\sum_v h(\delta v)$ on the skeleton. The following test is sufficient:
$$
R(h)-H+\sum_e (b_e-1)h(e)\ \ge\ \beta(b)
\quad(h\in\mathcal P,\ b_e\ge1). \tag{H4}
$$
Here $\beta(b)$ denotes the bidirected optimum on the skeleton at prices $b$. The physical $\beta$ equals this value as in H.1. Let $w_U\ge0$ index terminal cuts omitting the root. For nonnegative $u,z_e$ impose $\sum_{U:\,a\in\delta^-(U)} w_U\le u+z_e$ on each orientation $a$ of edge $e$. It suffices on each extreme ray to prove
$$
u(R(h)-H)+\sum_e z_e h(e)\ge\sum_U w_U .
$$
Indeed the pointed polyhedral cone is generated by its extreme rays. Set $u=1$, $z=b-1$ and use bidirected linear programming duality. Rays with $u=0$ must be included. Conversely, given (H4) for all real $b\ge1$, rescale by $u$ for $u>0$ and pass to the limit for $u=0$. This equivalence is for the relaxation with continuous prices. There is no claim that an arbitrary $h\in\mathcal P$ corresponds to a protocol. In the application to fixed port distances, any finite dual decomposition uses fixed coefficients, preserving the $O(1/L)$ remainder.

**An equivalent routing test.** For a fixed $h$, (H4) over all real prices $b\ge1$ is equivalent to the existence of a fractional bidirected multicast with combined edge loads $x$ satisfying
$$
\mathbf1^\top x\le R(h)-H,\qquad x_e\le h(e)\quad(e\in E). \tag{H6}
$$
One direction follows by evaluating its price. For the other, consider the closed polyhedron of pairs $(\mathbf1^\top x,x)$ for $x\in P_{\rm MC}$ plus the nonnegative orthant. If the desired budget vector lies outside, a strictly separating linear functional has nonnegative coefficients $(u,z)$ when oriented to minimize on the polyhedron. For $u>0$ divide by $u$ to contradict (H4) at $b=\mathbf1+z/u$. For $u=0$ first add a sufficiently small positive weight on total load, which preserves strict separation since feasible total loads are nonnegative. Thus the test asks for one fractional route meeting all the rank budgets simultaneously. This is a sufficient test for integer distances. The exact equivalence concerns real prices and $h\in\mathcal P$. For transcript ranks with bounded recovery errors the inequalities for a fixed price incur $O(1/L)$ slack. The fractional solution need not reproduce the actual messages of a digital protocol.

**Closure of the routing condition.** Condition (H6) for every $h\in\mathcal P$ passes to connected subgraphs retaining all terminals. Extend a rank function by ignoring deleted edges. Deleting a fixed set from the larger graph can only leave fewer terminal components, and ignored edges have zero singleton budget. The resulting multicast therefore uses only the smaller graph. Isolated omitted relays do not matter.

It also passes to series and parallel extensions with inactive internal vertices. For parallel copies, group all copies as one cell and split its feasible load across the copies, using $h(\text{bundle})\le\sum_e h(e)$. For a series path choose a representative of minimum singleton rank as in (H3). The restricted function lies in the skeleton relaxation by lifting cuts. Route the representative load through each edge of the path. Each new edge has sufficient budget and (H3) pays for the extra copies in the total. In particular the same existence result holds for arbitrary series-parallel substitutions. The broader digital cost statement for arbitrary cyclic substitutions needs only (H3) at the skeleton level.

**Smaller test for bipartite skeletons.** Use the derivation of (H2) with normalization one, permissible for every $b_e\ge1$. For each maximal partition chain take the cone of nonnegative $(u,z,y)$ with
$$
\sum_\ell y_\ell r_{\pi_\ell}(C)\le u+\sum_{i\in C}z_{ij}
\qquad(j,\ C\subseteq N_j,\ |C|\ge2).
$$
For $v=\sum_\ell y_\ell r_{\pi_\ell}(A)$ it suffices to show
$$
u(R(h)-2H)+\sum_e z_e h(e)\ge v \tag{H5}
$$
on each ray. An optimal dual for (H2) can be supported on a chain extended by zero weights to a maximal chain. For $v=0$, (H5) follows by expanding the stars in a common edge order. Each global chain increment occurs at both ends and cannot increase on conditioning on more edges.

**The seven-site calculation.** Number the four terminals from zero. The three neighborhoods are 012, 013 and 023. There are 18 maximal chains. Each cone has 13 variables and twelve star inequalities in addition to nonnegativity. Starting from the coordinate rays, insert one inequality at a time. Retain all rays on the nonnegative side and intersect the boundary with each two-dimensional face whose two extreme rays have opposite signs. This is exhaustive since a new ray in the relative interior of an old face requires a drop to dimension one by adding a single equality. The common active equalities of a pair cut out their smallest common face. This face is two-dimensional precisely when no third ray lies on it. The [enumerator](../../experiments/gaussian_routes/cone.py) uses this criterion. The [independent verifier](../../experiments/gaussian_routes/check_cone.py) reverses the relay order, generates the chains by merges and checks that the common equations have rank eleven by integer elimination. The cones stay full dimensional since positive $u,z$ and sufficiently small positive $y$ allow strict feasibility. Both enumerations normalize to primitive integer rays.

Across chains there are 2,349 ray occurrences, yielding 490 distinct $(u,z,v)$ tuples after exact duplicate removal, 480 with positive $v$. Permutations of the nonroot sites and corresponding relays leave 104 positive cases, including 37 at $u=0$. For each tuple we saved a [rational certificate](../../experiments/gaussian_routes/cone/cone.json) for (H5). The allowed inequalities are monotonicity at the top, elementary two-element submodularity conditional on every subset of other cells, and the component lower bounds defining $\mathcal P$. With $h(\varnothing)=0$ and $h(E)=3$ substituted, the checker expands each nonnegative linear combination and verifies all 510 remaining coefficients and the constant in rational arithmetic. Every tuple passes.

**The cube.** Add neighborhood $123$. There are now 16 variables and 16 star inequalities besides nonnegativity. The [enumerator](../../experiments/gaussian_routes/four.py) and the independent rank test (rank 14) yield exactly the same primitive rays. Across 18 chains there are 8,574 ray occurrences and 2,263 projected tuples, 2,250 with positive $v$. All permutations of the four terminals now act. The projection retains only $(u,z,v)$, so the 132 positive classes, including 30 with $u=0$, can be reduced further. We remove 40 classes by [exact nonnegative combinations](../../experiments/gaussian_routes/price/price.json) of projected rays outside the class being removed. Each combination uses only remaining classes and zero-objective rays. Reading the removals backwards therefore recovers all classes without circularity.

For each of the 92 remaining classes the [archive](../../experiments/gaussian_routes/four/four.json) gives a nonnegative rational combination of the same three types of inequalities. The 183,246 multipliers were found numerically and reconstructed exactly, using [sparse integer elimination](../../experiments/gaussian_routes/exact_basis.py) on the proposed support when direct rational approximation failed. The independent checker regenerates the inequalities in the cube's edge order, then verifies all 4,094 nonconstant coefficients and the constant for each class. Hence (H5) holds on both skeletons. By (H4) and separation this proves Proposition H, even for ranks lacking the auxiliary group sums. $\square$

**An exact comparison.** Give root incidences distance two and each other terminal $i$ distance $l_i\ge2$ on both its incidences. Then $\beta=\sum_i l_i+3$ and the cheapest terminal tree costs $\sum_i l_i+4$. Half of each three-terminal star attains the former. For the converse subtract $l_i-2$ from the price on each incidence of nonroot terminal $i$. Each such terminal needs at least one unit of incoming capacity. The remaining bidirected cost is at least twice the unit-price value $9/2$. A tree needs at least two relays and hence costs at least twice five plus these same increments. Two root-attached stars trimmed to cover each nonroot once attain that value. The difference is one unit on the precision reduction. It need not yield an appreciable saving on the entire posterior.

### H.3 Joining certified graphs at a vertex

Suppose connected pieces with disjoint edge sets meet only at articulation vertices and the piece-articulation incidence graph is a tree. For a piece $B$, deleting its edges leaves one exterior component at each vertex of $B$, possibly just the vertex itself. Mark that vertex if its component contains an active site. Denote the marks by $S_B$. If the lattice transcript converse of this paper holds on every piece for its marked set, it holds on the entire graph. Assume the global active set is nonempty.

In fact $\beta(G,S)=\sum_B\beta(B,S_B)$. Root the whole graph at an active site. For each piece root its local problem at the vertex whose exterior component contains that site. Any local terminal cut lifts by including the corresponding entire exterior components. Conversely concatenate the local multicasts in tree order at their common vertices. This gives the reverse inequality, or equivalently one may concatenate a unit flow to each global terminal, with capacities shared across destinations. The value on a piece with only one mark is zero.

To lower-bound the bits on $B$, simulate each exterior component as a single site. In the independent box experiment of Appendix B reveal the remainders and all but one vector index tuple per component and one precision index tuple per marked component. These two tuples can be selected at different physical sites. The free tuples are independent uniform grids. Outside simulation is internal to the new site. At each new site the original output at its attachment vertex still permits estimation of the two global sums because the site knows that vertex's inputs. Subtract the revealed offsets. The incident transcript and cut arguments thus apply with the indicated free indices. Bounded recovery costs hold on average over the conditioning as in D.1. No claim about a particular low-probability exterior realization is needed. The one-mark case needs only $D_*\ge0$ and the baseline $(2r+t)(|V_B|-1)a-O(1)$ of Appendix B.

Apply this argument separately to each piece. An index may be free in more than one argument. The charged packet sets are disjoint and $\sum_B(|V_B|-1)=n-1$. Summation gives the global coefficient, attained by G.1. This result allows arbitrarily many copies of certified networks joined at marked terminals. If a joint vertex was originally inactive, its effective mark must be checked before applying a piece certificate.

### H.4 Fixed graph checks

**Certificate search.** With $h(\varnothing)=0$ minimize $\sum_v h(\delta v)-H$ over normalized monotone submodular link functions of total rank $H$ satisfying $h(A)\ge p(A)-1$. A dual of value $\beta$ proves the desired lower bound. Errors of order $1/L$ change a fixed certificate by $O(1/L)$. The [solver](../../experiments/gaussian_routes/entropy.py) uses elemental submodularity inequalities and monotonicity at the largest sets. A [rational audit](../../experiments/gaussian_routes/check_entropy.py) checks the coefficient of every subset in the weighted sum, as well as both directions of the bidirected optimum. We include every connected simple graph on five or six vertices with at most eight links, at least three active and two inactive vertices, no direct active edges, no inactive leaves and at least one relay-to-relay link, up to permutations preserving activity. All 75 classes give equality and no gain over a tree. Adding one relay link to the seven-site example of Section 1 also gives equality, now at $9/2$ versus a tree cost of five. The conjecture in Theorem B concerns actual protocols. We have no proof that the weaker submodular constraints alone suffice on all graphs. A gap in this relaxation would leave the possibility of stronger information inequalities. The numerical solver's first choice of dual basis on this last graph did not give an exact certificate. A second linear program searched for a sparser dual with the same objective. The accepted identities are exact.

### H.5 A universal lower bound on the excess cost

**Proposition H.5.** On every connected graph with at least one active site,
$$
D_*\ \ge\ \tfrac14\{\beta-(k-1)\}L-O(1).
$$
Consequently, writing $K_0=2(n-1)r+(n+k-2)t$, the leading digital cost in Theorem B is between $K_0+(K_\beta-K_0)/4$ and $K_\beta$, up to the bounded remainder in bits after multiplication by $a$. This comparison applies to the excess itself, even when it is small compared to the spanning cost.

For $k=1$ the multicast costs zero and the baseline follows from Appendix B. Take $k\ge2$ below.

**A component upper bound on the multicast.** Use the complete family of direct terminal pairs, stars on any subset of at least two terminal neighbors of one relay, and pairs joined by simple paths with inactive interiors. Here a direct pair requires a physical edge. This family connects the terminals, since a physical path between terminals splits into allowed pairs at its intermediate terminals. Price each component by its edge count. These hyperedges are downward closed after adding free singletons. Use the cheapest copy of a repeated set. The excess over rank is respectively zero, one or path length minus one. It is nonnegative and nondecreasing under inclusion. Here we need only the [hypergraphic equivalences](https://arxiv.org/pdf/0910.0281#page=12) in Section 3 and Appendix A of Chakrabarty, Könemann and Pritchard. These apply to the down-closed family with monotone costs. We do not need equality with the bidirected cut relaxation for general networks. By these equivalences and the shrinking argument of G.2 the minimum is $k-1+v$, where $v$ maximizes $\sum_\ell y_\ell r_{\pi_\ell}(S)$ over chains with nonnegative weights and $\sum_\ell y_\ell r_{\pi_\ell}(C)$ at most the excess of each component $C$. An optimal chain exists by the full uncrossing inequality of G.4. Its left side never exceeds its right side on any individual hyperedge, with equality on the terminal set, so the same perturbation works for arbitrary fixed surcharges. The extra merge terms in that inequality are essential at higher degrees. Every directed component can be implemented by orienting its edges away from the entry. Any physical terminal cut is entered by every such component with entry outside and some other terminal inside, counting capacities with multiplicity. Thus $\beta\le k-1+v$. The opposite inequality is not needed. The dual star constraints require checking only the full neighborhood of each relay by monotonicity. For a given pair the shortest allowed path gives the strongest pair constraint.

Direct terminal edges never split in this chain. Merge their connected components into $g$ rows after deleting direct packets, as in G.2, retaining the original $k,n$ in the baseline. If $g=1$ the claim follows. Otherwise put $H=g-1$. Apply the construction of H with the auxiliary component sums. Write $U$ for the set of relay-to-relay cells and $B_j$ for those incident to relay $j$. Put $u=h(U)$ and $b=\sum_j h(B_j)$. Denote the sums of the terminal and relay star ranks by $R_T,R_N$. Throughout suppress $O(1/L)$ errors for fixed graphs. With $D=R_T+R_N-2H$,
$$
D_*/L\ge D,\quad R_T\ge H,\quad R_N\ge b+H-u,\quad D\ge b-u\ge u .
$$
Indeed the boundary array of terminal-to-relay cells alone recovers all component sums by isolating the rows. In each relay star first expose its $B_j$ and then its boundary cells. Conditioning the latter on all of $U$ can only reduce their total contribution, which still covers joint conditional rank $H-u$. Every cell in $U$ appears twice in the $B_j$, giving $b\ge2u$.

**Fine levels.** Split off the last unit of the chain's length, or the whole chain if shorter. Call its objective $v_f$. Discard empty relay columns. On the terminal-to-relay array use the conditional rank $h(\cdot\mid U)$. Ordinary deletion is feasible because every star has surcharge at most one, and supplying all of $U$ preserves the boundary recovery arguments in G.4. Conditioning may lower a group-sum rank by at most $u$. The fine levels have total weight at most one. Conditioning over the entire chain would multiply the possible loss by its full length. Conditional row and column sums are at most $R_T$ and $R_N-b$, respectively. The conditional joint rank is $H-u$. Applying the laminar and restoration inequalities gives
$$
v_f\le R_T+R_N-b-2(H-u)+u=D-b+3u .
$$

**Coarse levels.** Their objective is $v_c=v-v_f$. In these levels any two terminals sharing a relay stay together. Otherwise their separation persists for more than one unit, violating the star constraint. Contract all terminal-to-relay incidences in the reduced graph. Mark the vertices resulting from terminals. Every mark belongs to a single block at each coarse level. On the marks let $d$ be the duration of coarse separation. It is a pseudoultrametric since separation persists to the end of the chain. It is bounded by graph distance on this contraction. In fact consecutive marks on a shortest path with $l$ links between them can be joined in the original graph by a path between some representatives of length at most $l+2$ with inactive interior. Indeed only relay links survive contraction, and a relay in a mark is adjacent to some original terminal there. Interior vertices between consecutive marks are bare relays. The pair constraint gives total separation at most $l+1$, hence coarse separation at most $l$. Use the triangle inequality along the path.

Assign each relay its contracted vertex's integer distance to the nearest mark. Order relays by decreasing distance, breaking ties arbitrarily. Let $P_j$ consist of the links in $B_j$ joining earlier relays. Then
$$
\sum_j h(P_j)\le b-u,
$$
since $h(B_j)-h(P_j)\ge h(B_j\mid\bigcup_{i<j}B_i)$ and the increments on the right sum to $u$. Color every internal link by the smaller distance of its endpoints. Let $C_l$ be color $l$. Each $C_l$ is the disjoint union of the $P_j$ at distance $l$.

Write $n(t)$ for the number of equivalence classes of marks under $d\le t$. Removing $C_l$ separates different classes for $t=2l$. A path from a mark in the remaining graph cannot go beyond distance $l$, nor take a step with both endpoints at distance $l$. Label its vertices by any nearest marks. Across a surviving step the two labels have graph distance at most $l+1+(l-1)=2l$, hence $d\le2l$. The strong triangle inequality preserves this same threshold over every step of the path. For $l=0$ all links incident to marks have been removed. The boundary recovery inequality now gives $h(C_l)\ge n(2l)-1$. Integrating the nested partitions from fine to coarse yields
$$
v_c=\int_0^\infty(n(t)-1)\,dt\le 2\sum_{l\ge0}(n(2l)-1)
\le 2\sum_j h(P_j)\le2(b-u).
$$
Finally $\beta-(k-1)\le v_f+v_c\le D+b+u\le4D$, since $u\le D$ and $b\le D+u$. All threshold ties have measure zero in the integral. The finitely many group sums and recovery relations used above depend only on the fixed graph and a chosen chain. Thus their bounded errors remain bounded after rescaling. This proves the bound without any restriction on adjacent relays. We make no claim of sharpness for the factor four. $\square$

## I. Regional inference

**Proof.** Let $(g,K)$ be the information vector and precision of the sending region after incorporating every neighboring branch except the recipient. Send
$$
m=B_{ce}^\top K^{-1}g,\qquad W=B_{ce}^\top K^{-1}B_{ce}.
$$
Schur elimination changes the recipient's natural parameters by $(-B_{de}m,-B_{de}WB_{de}^\top)$. This is a restriction to the subspace visible at the other end. The receiver can implement it with ordinary low-rank GBP.

Root the region tree. Each upward pass collects the region's likelihoods to its parent gateway, adding incoming child contributions at their respective active gateways. At the root use any active collector. In the downward pass the collector includes the parent contribution and broadcasts the final regional parameters. Each child gateway subtracts its own stored child correction to obtain the cavity parameters needed for that child. There is one internal collection and one internal broadcast. Theorem A allows this choice of collector and the same loads, since $\beta(w)$ is independent of the active root by the agreement characterization. When all sites are active use the same packed trees for collection and broadcast. Each packed scalar uses a tree edge once in each direction. Quantize intermediate messages to accuracy proportional to $\sqrt D$. On a compact box all cavity inverses have a uniform spectral margin, so induction over the fixed tree bounds the total error by a constant times $\sqrt D$. Fixed scaling, finite sums and carries cost only bounded extra bits per edge.

For the converse, fix inputs outside any one region. Each exterior branch attaches only at one gateway, which can simulate the whole branch with the fixed inputs. It contributes a fixed Gaussian correction toward the region. The original local task recovers the same two regional sums after subtracting these constants. Theorem A therefore applies independently in every region. For average loss restrict to the product box and give exterior inputs as side information. Conditional averaging gives a fixed exterior choice with regional loss $O(D)$ under the uniform interior box. All inverse bounds hold uniformly on the box. Apply Theorem C.

For a bridge direction fix all inputs except at one active source in the sending region. On the receiving side, the posterior at the gateway and known data determine the correction, hence $(m,W)$ by a left inverse. The derivative of $W$ in direction $L$ is $-B_{ce}^\top K^{-1}LK^{-1}B_{ce}$, onto symmetric matrices. Varying $g$ then controls $m$ independently. The one-way transcript determines these $d(s_e)$ coordinates because the entire receiving side can be simulated from it. A continuous injection on a section of this dimension per frame requires at least as many real coordinates. For average loss, change variables on a smaller box to $(m,W)$ and the remaining input coordinates by this full-rank minor. The density retains a positive lower bound on a product box. Fix the remaining coordinates by averaging. The incoming bits give an estimate with squared error $O(D)$ after the compact projection and smooth inverse in Appendix B. A uniform vector on this box has finite differential entropy, and the error has conditional entropy at most $\tfrac12 d(s_e)\log_2 D+O(1)$ by Gaussian maximum entropy. This gives the matching bit bound in each direction. $\square$

### I.1 Fixed-length messages for unbounded sensor readings

A uniform grid with fixed endpoints can leave an error floor. We give an expected-loss extension of Theorem D for **latent moments** when all sites are active and their private inputs are the likelihood contributions. Take the same fixed positive definite prior, with bounded positive semidefinite likelihood precision contributions. The information vectors need only have finite fourth moments. This uses a scalar [companding](https://arxiv.org/abs/0811.3617) construction within the network. Retain a density bounded below on a full-dimensional product box of contribution variables. For rational capacities take a fixed batch size $B$ clearing the denominators of optimal normalized regional tree mixtures, with a full product box for the batch. Use peak bits per frame and average KL per frame. Then the leading budget of Theorem D holds with its $O(1)$ remainder. In particular $B=120$ suffices on unit-capacity complete regions of sizes three and four, where the uniform star mixtures have denominators three and four. The public schedule assigns whole frames to trees, so no addition of digits in a nonlinear code is required.

**Lower bound.** Pass from the input law to the continuous uniform product box as in Appendix B. In each region condition on the coordinate remainders in all $B$ frames and average the recovery costs as in Theorem C. On each bridge change variables to $(m,W)$ separately in every frame on a smaller box, then apply the continuous entropy bound of Appendix I in dimension $B d(s_e)$. Conditioning on exterior inputs and averaging work as there. Divide the resulting bit bounds by $B$. The remainder is bounded as $D\to0$ at fixed $B$. If the box has probability $p^B$ the transfer of average loss alone can contribute order $B\log(1/p)$ to the per-frame remainder. This bound need not be informative at finite precision.

**Upper bound.** Fix a positive public scale $s$ on each field and use $b$ bits. Let $M=2^{b-1}$. Send the sign and
$$
j=\left\lfloor M|x|/(s+|x|)\right\rfloor,\qquad
\widehat x=\operatorname{sign}(x)\,s j/(M-j).
$$
The magnitude cannot increase. Subtracting the inverse images of $|x|/(s+|x|)$ and $j/M$ gives
$$
|x-\widehat x|\le (s+|x|)^2/(sM).
$$
In particular the code is uniformly accurate to $O(2^{-b})$ on bounded matrix fields.

Assign whole frames to the trees in their packing proportions. Use the passes in Appendix I with a new quantization of each partial sum at the next hop. Let $a$ be the minimum field width and $Z$ the sum of the input vector norms in the current frame. Scaling a public range by the known number of contributors to a partial sum is allowed. Each exact cavity precision is a Schur complement of a subtree principal block of the joint prior precision plus positive semidefinite likelihood updates. Minimizing the joint quadratic form over the eliminated variables preserves the prior lower spectral bound. The bounded diagonal block gives a uniform upper bound. The matrix fields do not depend on the vector fields. Induction over the finite computation gives $O(2^{-a})$ errors in these matrices, since inversion on a fixed neighborhood is uniformly Lipschitz for large $a$. For a definition valid at all widths, before inversion and at final decoding project positive definite arguments onto fixed spectral intervals inside $(0,\infty)$ containing their exact spectra in their interiors. These projections are eventually inactive. All transmitted vector norms before and after quantization are at most $C(1+Z)$ by linearity given the matrices and the nonincreasing magnitude property. A matrix error times a vector is $O(2^{-a}(1+Z))$. Quantization adds at most $O(2^{-a}(1+Z)^2)$ vector error per step. Induction gives the latter bound at every final mean. Gaussian KL is bounded by a constant times the sum of squared errors in mean and covariance on these covariance ranges, uniformly in the absolute mean. Thus expected loss is $O(2^{-2a})$. Taking $a=\tfrac12\log_2(1/D)+O(1)$ suffices. Using this width on every field gives the same leading loads as Theorem D. The quantile upper bound of J.3 also applies by its uniform density upper bound. Its converse uses only the same compact box.

**Connection to the replay.** For a fixed fitted region with invertible $3\times3$ local loading $W$, an instrument reading $x$ has local statistics
$$
J=W^\top(\sigma^2 I+R)^{-1} W,\qquad h=W^\top(\sigma^2 I+R)^{-1}x.
$$
Here $\sigma^2>0$ is the fitted isotropic variance and $R=.01 I+.025GG^\top$ is a private noise covariance with independent standard normal entries in a fresh $3\times3$ matrix $G$ at every site in every frame. All channels are present. The readings equal the original measured kinematics plus Gaussian noise of covariance $R$. The map from $(R,x)$ to $(J,h)$ has a smooth inverse on its image. The map from $G$ to $GG^\top$ has onto differential at any invertible $G$. Even fixing a panel of measured kinematic inputs, the independent simulated noises give a positive density on a product box. Precision is bounded, and the information vectors have finite fourth moments. Thus the repeated **noise experiment** has the specified support and moment properties when the fitted loadings have full rank. Neither a finite table of observations nor the unknown distribution of real torque labels is asserted to satisfy the Gaussian model.

## J. Decisions after communication

**From actions to posterior recovery.** Replace posterior reporting in Theorems B–D by the following loss. After communication a site privately draws a direction $a$ from the coordinate axes and normalized pairwise axis sums of its requested Gaussian vector $Z$, and a threshold $b=\pm b_0$ with $b_0>0$. Each pair has fixed positive probability. It also draws $c\sim\mathrm{Unif}[0,1]$ independently. All queries are independent of evidence and state. Accepting yields $\mathbf1\{a^\top Z>b\}-c$ and declining yields zero. Compare expected utility to the full posterior Bayes policy. For the expected-loss versions, **all leading bit coefficients of Theorems B–D hold unchanged for expected decision regret**, even when decisions need not be implemented through a Gaussian reconstruction.

Write $p=\Pr(a^\top Z>b\mid\text{evidence})$. For any policy let $q(c)\in[0,1]$ be its conditional probability of acceptance as a function of cost, and let $u=\int_0^1 q(c)\,dc$. Assume measurable policies. The public communication schedule is unchanged. Only the private final decision may randomize. Conditional regret equals
$$
\tfrac12(p-u)^2+\int_0^1 c q(c)\,dc-\tfrac12 u^2\ \ge\ \tfrac12(p-u)^2.
$$
The inequality follows by placing the acceptance mass at the lowest costs, attaining equality with the cutoff $u$. The receiver can define $u$ locally for every query with no communication. For each direction let $v_\pm=\Phi^{-1}(p_{a,\pm b_0})$. Then $\sigma_a=2b_0/(v_- -v_+)$ and $a^\top\mu=\sigma_a(v_-+v_+)/2$. The quantities $\sigma_a^2=a^\top\Sigma a$ identify the symmetric covariance by polarization. On the compact positive definite parameter set the inverse and forward map are Lipschitz since probabilities stay away from zero and one and the denominator stays positive. Use a measurable nearest-point projection of an arbitrary reported probability vector onto the compact attainable image first, increasing its distance to the true vector by at most a factor of two. Thus any policy with average regret $D$ yields moments with squared error $O(D)$ and Gaussian KL $O(D)$. Conversely the upper-bound protocols give uniformly accurate moments and hence cutoff policies of regret $O(D)$. Rescaling $D$ by a constant changes the rate by only $O(1)$. With two thresholds in every direction, identifiability on a full-dimensional box of mean and covariance pairs holds exactly when the $aa^\top$ span symmetric matrices. If not, an invisible covariance perturbation changes no answer. A single threshold at zero also leaves a common rescaling invisible. The expected score representation is classical [Schervish (1989)](https://www.jstor.org/stable/2241668). Our use of it transfers the interactive communication lower bound to policies that never report a distribution. The expectation over $c$ for a realized binary event $y$ is $uy-u^2/2$ under a threshold policy. Thus measuring the Brier score $(u-y)^2$ also measures average utility up to an additive term depending only on the observed labels and a fixed factor. Realized Brier scores are not Bayes regrets when the fitted model is misspecified.

### J.1 A restriction fitted to one receiver

For a Gaussian target $Y$, local observations $X_R$ and remote observations $X_S$, write
$$
C=\mathrm{Cov}(X_S\mid X_R),\quad
V=\mathrm{Cov}(Y\mid X_R,X_S),\quad
E[Y\mid X_R,X_S]=A X_R+B(X_S-GX_R),\quad GX_R=E[X_S\mid X_R].
$$
Use centered variables and fixed public positive definite joint covariance. If sensor availability is private, first exchange and charge the masks and then condition on them. This calculation is separate from the continuously varying private precision model in Section 2. For the leading left singular vectors $U_j$ of $V^{-1/2}BC^{1/2}$, send the linear restriction $U_j^\top V^{-1/2}B X_S$. Subtract its known local prediction at the receiver. Put $P_j=V^{1/2}U_jU_j^\top V^{-1/2}$. The posterior mean correction is $P_jB(X_S-GX_R)$ and the covariance is
$$
V_j=V+(I-P_j)BCB^\top(I-P_j)^\top .
$$
These formulas use independence of orthogonal Gaussian innovation components, including zero modes. The expected posterior KL relative to the full posterior in the direction full to reduced equals
$$
\tfrac12\log\det(V_jV^{-1})=\tfrac12\sum_{i>j}\log(1+\sigma_i^2).
$$
This is minimal among rank-at-most-$j$ linear views. Indeed conditioning on a linear observation of the whitened innovation leaves the orthogonal complement of its row space unobserved. The eigenvalues of the Gram matrix compressed to this complement dominate the trailing squared singular values by interlacing. Conditional mutual information equals the stated expected KL. Cholesky factors may replace symmetric roots with the corresponding inverse transforms. The view uses conditional canonical correlation. Related principles underlie [optimal Gaussian observation projection](https://www.sciencedirect.com/science/article/pii/S0167947318300501) and [the Gaussian information bottleneck](https://jmlr.org/papers/v6/chechik05a.html). This design uses standard Gaussian tools. The optimality statement is for one receiver, the population covariance, real linear views and expected full-to-reduced KL. It does not establish optimality of estimated maps under a test shift, multiple receivers sharing one map, finite words or a nonlinear encoder.

### J.2 Choosing the restriction for a decision

In the fixed, centered Gaussian model of J.1, put $M=BC^{1/2}$, using a factor with $C^{1/2}(C^{1/2})^\top=C$. A sender observing $X_S$ transmits $U^\top (C^{1/2})^{-1}X_S$ for $j\le\dim X_S$ orthonormal columns of $U$. Here the orthogonal projector acts on whitened remote observations, distinct from the target-space map $P_j$ of J.1. Its receiver removes the predictable local term. Write $P=UU^\top$. The covariance becomes $V+M(I-P)M^\top$. For query $i=(a,b)$ with $a_i\ne0$ and probability $w_i$ set $t_i=b/\tau_i$, $\tau_i^2=\operatorname{Var}(a^\top Y)$, $\rho_i^*=1-a^\top V a/\tau_i^2$, and $x_i(P)=\|(I-P)M^\top a\|^2/\tau_i^2$. Then the optimal expected regret with this message relative to full information is
$$
R(P)=\tfrac12\sum_i w_i \int_{\rho_i^*-x_i(P)}^{\rho_i^*}
\frac{\exp(-t_i^2/(1+s))}{2\pi\sqrt{1-s^2}}\,ds .
$$
Indeed the probabilities given $(X_R,X_S)$ and given $(X_R,U^\top(C^{1/2})^{-1}X_S)$ are nested conditional expectations. The excess is half the difference in their second moments. Each second moment is a joint exceedance probability for two independent draws conditional on the available information, marginalized over that information. They are jointly Gaussian of marginal variance $\tau_i^2$ and correlation one minus residual variance divided by $\tau_i^2$. The formula follows by [Plackett's identity](https://doi.org/10.1093/biomet/41.3-4.351). All correlations are nonnegative and less than one.

Write $\psi_i$ for the displayed integrand. It is increasing on that interval. The regret is therefore separable, increasing and concave in the vector of lost variances $x_i$. At any current view $P$, tangent majorization reduces to replacing $P$ by the rank-$j$ top eigenspace projector of
$$
M^\top\left(\sum_i \frac{w_i}{\tau_i^2}\psi_i(\rho_i^*-x_i(P))a_i a_i^\top\right)M.
$$
Every exact update weakly reduces population decision regret under this model, even with initialization at the KL-optimal view. This is a weighted [reduced-rank regression](https://www.sciencedirect.com/science/article/pii/0047259X75900421) step. The decision menu supplies its weights. The linearized problem has a global solution by the variational characterization of eigenvalues. No global optimality for the concave minimization, or monotonicity under quantization or model error, is assumed. Starting instead with the full-information tangent at $x=0$ gives a rank-$j$ solution within a factor $\max_i\psi_i(\rho_i^*)/\psi_i(0)$ of minimum possible expected regret among rank-$j$ linear views by bounding each integral between its endpoint slopes times its length. Subsequent updates preserve this factor. This bound can be loose when the full information almost determines a query. One may replace $\psi_i(0)$ by the larger slope at the local-only correlation $1-a_i^\top(V+MM^\top)a_i/\tau_i^2$. The guarantee concerns the value rather than convergence of the subspaces.

**Using the update.** For a positive definite weight matrix $Q$ from the inner sum, factor $Q=LL^\top$ and take the leading left singular vectors $W$ of $L^\top M$. Send $W^\top L^\top B X_S$. At the receiver subtract $W^\top L^\top B G X_R$ and multiply by $L^{-\top}W$. This is an equivalent row space on the positive singular modes and gives a convenient basis for the measured replay. It avoids transmitting a projection matrix. Both ends can calculate it from the masks, training fit and query distribution. The source and receiving gateway have restriction maps $x\mapsto W^\top L^\top Bx$ and $m\mapsto m$ into the same edge space. Agreement merely identifies the received coordinates with the sent ones. The statistical design of the first map and the routing of the other messages cause the measurable changes. Theorem A concerns the separate question of which constraints an exact protocol forces.

If $j<\operatorname{rank}(M)$ and the menu spans the target directions, the fixed-rank view leaves a nonzero error floor. Indeed some $x_i>0$ and every integrand is positive. Rank reduction can still help when the available words are short. The full-precision optimum in J.1 does not prescribe how to allocate a finite number of bits.

### J.3 Quantile requests and the energy score

There is also a version with a standard multivariate forecast score and no particular set of directions or thresholds. After communication draw a uniform unit direction $a$ in dimension $d$ and an independent uniform quantile level $\tau\in(0,1)$. Both are independent of the evidence and outcome. The site predicts a scalar $x$, incurring pinball loss $\rho_\tau(a^\top Y-x)$ where $\rho_\tau(e)=e(\tau-\mathbf1\{e<0\})$. Under the stipulated conditional Gaussian law with mean $\mu$ and covariance $\Sigma$ the Bayes answer is
$$
q(a,\tau)=a^\top\mu+\sigma(a)\Phi^{-1}(\tau),\qquad \sigma(a)=\sqrt{a^\top\Sigma a}.
$$

**Claim.** The decision corollary holds for expected excess pinball loss in this experiment, allowing arbitrary measurable randomized answers. It also holds for excess energy score with distributional answers of finite first moment.

**Proof.** The derivative of conditional pinball risk at $x$ is the conditional CDF of the projection minus $\tau$. Its second derivative is the density. For the lower bound restrict to $1/10\le\tau\le9/10$. All optimal answers lie in a fixed compact interval by the Gaussian parameter bounds. Clipping any answer to that interval only improves risk. Average private randomization by convexity. The projected densities have a uniform positive lower bound on this compact interval. Hence expected excess $D$ implies expected squared function error $O(D)$ over the restricted query domain. At each site take a measurable closest admissible Gaussian quantile function in this $L^2$ metric. Compactness ensures existence and the distance to the true quantile function at most doubles. This reconstruction is a local operation on the response rule with computation free.

The constant and $\Phi^{-1}(\tau)$ terms are orthogonal on this symmetric interval, each with positive squared integral. For two admissible Gaussians let $M$ be their covariance difference. Then
$$
\mathbb E_a(a^\top\Delta\mu)^2=\|\Delta\mu\|^2/d,\qquad
\mathbb E_a(a^\top M a)^2=\{2\|M\|_F^2+(\operatorname{tr} M)^2\}/[d(d+2)].
$$
The identities follow from rotation invariance, or normalization of a standard Gaussian direction. The difference of projected standard deviations is $a^\top M a$ divided by their sum, uniformly bounded above and away from zero in the denominator. Thus the local fit recovers both moments with expected square error $O(D)$ and hence the target to KL $O(D)$. Conversely the density has a uniform upper bound on the whole line. The full quantile integral uses $\int_0^1(\Phi^{-1}(\tau))^2d\tau=1$, giving the matching upper bound from squared moment accuracy.

For distributional answers $P$ let $X,X'$ be independent draws from $P$. Integrating the submitted quantiles over levels and directions gives
$$
\mathbb E_{a,\tau}\rho_\tau(a^\top y-q_P(a,\tau))
=\frac{c_d}{2}\left(\mathbb E\|X-y\|-\tfrac12\mathbb E\|X-X'\|\right),
\quad c_d=\frac{\Gamma(d/2)}{\sqrt\pi\Gamma((d+1)/2)} .
$$
Indeed the integral over levels is half the continuous ranked probability score for the projection. This is half its expected absolute distance to the label minus one quarter of its expected distance between two draws. The spherical average of $|a^\top w|$ is $c_d\|w\|$. The bracketed quantity is the [energy score in loss convention](https://sites.stat.washington.edu/~raftery/Research/PDF/Gneiting2007jasa.pdf). This gives the same leading cost even for non-Gaussian submitted distributions. $\square$

The conditional model in this argument is essential. Evaluating the same loss on measured torque labels under a fitted model tests forecast quality, without identifying its regret relative to the unknown true law.


### J.4 When a fidelity gain transfers to real decisions

A lower KL to the fitted posterior need not improve a forecast evaluated on measured labels. We use the classical connection between [energy distances](https://www.sciencedirect.com/science/article/pii/S0378375813000633) and [Hilbert space embeddings](https://arxiv.org/abs/1207.6076). Here is an exact comparison for the energy score. For a $d$-dimensional label define
$$
\phi_y(a,t)=c_d^{-1/2}(\mathbf 1\{a^\top y\le t\}-\mathbf 1\{0\le t\})
$$
in $L^2$ of uniform directions times Lebesgue measure on thresholds. By J.3, $\|\phi_y-\phi_z\|^2=\|y-z\|_2$. For a distribution with finite first moment let $p=\mathbb E_P\phi_Y$. Expanding the two squared distances in the definition of energy score gives $\mathrm{ES}(P,y)=\|p-\phi_y\|^2$. For multiple sites use the direct sum with site-average squared norm.

Compare frozen protocols $A,B$ and the uncompressed forecast $Q$, with embeddings $a,b,q$ depending only on information available before scoring. Put $w=a-b$, $\Delta=\mathbb E\|w\|^2$ and $C=\mathbb E\|\mathbb E[\phi_Y-q\mid w]\|^2$. Assume finite first moments averaged over inputs and labels. If $G$ is the expected energy score of $B$ minus that of $A$, and $G_Q=\mathbb E[\|b-q\|^2-\|a-q\|^2]$, then
$$
G=G_Q+2\mathbb E\langle w,\phi_Y-q\rangle,\qquad
|G-G_Q|\le2\sqrt{\Delta C}.
$$
This follows by subtraction, conditional expectation and Cauchy–Schwarz. The constant is sharp. With $B=Q$, $0\le\eta\le1$ and true conditional distribution $(1-\eta)Q+\eta A$ given the inputs, the conditional residual given $w$ is $\eta w$. Thus $G_Q>2\sqrt{\Delta C}$ suffices for an improvement. The calibration required is only along forecast changes. This condition refers to the model's energy gain. An order in latent KL alone gives no such sign. Equivalently, to reverse a nonzero predicted gain the root mean square calibration residual must be at least $|G_Q|/(2\sqrt{\Delta})$ for $\Delta>0$.

For the mixture example with $B=Q$, $G=(2\eta-1)\Delta$ and $C=\eta^2\Delta$. In a different example, fix $B=Q$ and a distinct true law with different embedding. As deterministic forecasts $A$ approach $Q$ in embedding norm, $\Delta$ tends to zero while $C$ stays fixed and positive. The bound is a sufficient sign test at a particular operating point. It does not transfer the bit laws to the true labels in a misspecified model. For the finite Brier menu the same algebra holds with the event indicators in place of $\phi_y$.

**Validation on a fixed panel.** Assume finite first moments for each forecast. For each of $N$ fixed rows with arbitrary fixed labels, compute $g_i$ under $Q_i$ and let $r_i$ be the observed paired score difference minus $g_i$. Let $u_i$ bound the expected Euclidean distance between coupled draws of $A_i,B_i$, averaged over sites. For Gaussian means and covariance factors $(m_A,L_A)$ and $(m_B,L_B)$ use factors of the same width satisfying $L_jL_j^\top=\Sigma_j$. The common-noise coupling gives the valid bound $\sqrt{\|m_A-m_B\|^2+\|L_A-L_B\|_F^2}$ per site. The forecast self-distance terms cancel from $r_i$. The difference in the two remaining expected distances to any fixed label has magnitude at most $u_i$ by the triangle inequality, and so does its model expectation. Hence $|r_i|\le2u_i$, even for unbounded labels.

Let $\bar u=N^{-1}\sum_i u_i$, including zero entries. If all $u_i=0$, the gain is zero. Otherwise draw $m$ independent row indices with replacement, with $p_i=u_i/\sum_j u_j$ and zero weights omitted. The mean of all $g_i$ plus the sample mean of $r_i/(Np_i)$ is unbiased for the panel's actual mean gain. Hoeffding's inequality gives two-sided error at most $2\bar u\sqrt{2\log(2/\delta)/m}$ with probability at least $1-\delta$. Among sampling laws this minimizes both the envelope $\max_{i:u_i>0}u_i/p_i$ and the worst-case second-moment bound proportional to $\sum_{i:u_i>0}u_i^2/p_i$, by averaging and Cauchy–Schwarz. Uniform draws replace $\bar u$ by $\max_i u_i$ in the range bound. The claim is conditional on the panel and the frozen comparison. It does not give an out-of-sample guarantee. This calculation is useful if labels are expensive and a model expectation is cheaper. With all labels available one can compute the panel average directly. The stated interval assumes exact arithmetic. If the model expectations have known absolute errors $e_i$, a conservative addition to its radius is the mean of the $e_i$ plus the largest $e_i/(Np_i)$ on the sampled support, setting the error to zero on pairs known to coincide.

## K. Protecting log loss without trusting the label law

Fix the compact input setting of Theorems B–D. At each site $p=p_i(\cdot\mid x)$ denotes the full-information target and $q=q_i(\cdot\mid x,\omega)$ a reported density. The seed $\omega$ comprises all public and private coins independent of inputs. Unless specified otherwise the label law does not observe the seed, transcript or report. The algorithms need only private coins. The public schedule and bit lengths are fixed for every realization. Allow arbitrary jointly measurable positive normalized densities for which the indicated expectations and suprema are well defined, with infinite risk permitted. An adversary chooses a distribution conditional on all inputs, separately for each site. For $0\le\rho\le1$ put
$$
r_\rho(x,i)=\sup_{Q:\mathrm{KL}(Q\Vert p)\le\rho}
\mathbb E_{Y\sim Q}\mathbb E_\omega \log\frac{p(Y)}{q(Y)}.
$$
For unrestricted labels take $r_\infty(x,i)=\sup_y\mathbb E_\omega\log[p(y)/q(y)]$. This also covers every fixed measured label. Let $R$ be the input average of the site average, or its supremum over inputs. For envelopes on arbitrary densities the pointwise convention uses the actual functions returned by the protocol. The Gaussian constructions below are continuous. Logs in scores are natural.

**Theorem E.** Write $C$ for the coefficient multiplying $\log_2(1/\varepsilon)$ for uniform moment error in B, C or D on a class with matching upper and lower bounds. Put
$$
u(D,\rho)=\min\{\sqrt D,D/\sqrt{\min(\rho,1)}\},\quad
u(D,0)=\sqrt D,\quad u(D,\infty)=D.
$$
The least cost for $R\le D$ is $C\log_2(1/u(D,\rho))+O(1)$ with deterministic messages and reports as $D\downarrow0$. With randomization hidden from the choice of the label law the least cost is $(C/2)\log_2(1/D)+O(1)$. The constants are uniform for $0<D\le1$ and $0\le\rho\le1$, with a separate bounded remainder for unrestricted labels. For targets above a fixed small cutoff use the protocol for the cutoff. If the adversary can condition on the actual report, replace $r_\rho$ by $\mathbb E_\omega\sup_{Q:\mathrm{KL}(Q\Vert p)\le\rho}\mathbb E_Q\log[p(Y)/q_\omega(Y)]$ and make the same change in order for fixed labels. The deterministic rate then applies. On general graphs in B, apply the two coefficients of its bracket separately to obtain lower and upper bounds. For finite radii greater than one the lower bound at one and upper bound for unrestricted labels give the same leading cost, uniformly. A public prediction head $N(Wm,WVW^\top+\Psi)$ in place of $N(m,V)$ is allowed if $W$ has full column rank, $\Psi$ is positive semidefinite and the output covariance remains uniformly positive definite. These conditions guarantee a smooth inverse on the image. For D the uniform-error interface follows by the exact grids of D.1 inside each region and the two-sided smooth section calculation of Appendix I at the bridges. The unbounded experiment in I.1 lies outside these assumptions.

### K.1 From prediction to estimation

For a deterministic report let $\ell=\log(p/q)$ and $v=\mathrm{TV}(p,q)$. The adversary can always use $p$, giving $\mathrm{KL}(p\Vert q)\ge2v^2$. For the unrestricted problem $q\ge e^{-r_\infty}p$ pointwise, so $v\le1-e^{-r_\infty}\le r_\infty$. For the intermediate case put $s=\operatorname{sign}(\ell)$ and tilt by
$$
dQ/dp=1+(\sqrt\rho/2)(s-\mathbb E_p s).
$$
The density is nonnegative and integrates to one. Its chi-square divergence is at most $\rho$, hence so is its KL. Therefore
$$
r_\rho\ge (1-\tfrac12\sqrt\rho\,\mathbb E_p s)\mathrm{KL}(p\Vert q)
+\tfrac12\sqrt\rho\,\mathbb E_p|\ell|
\ge\tfrac12\sqrt\rho\,v.
$$
On $\{p>q\}$ use $\log(p/q)\ge 1-q/p$ for the last inequality. Infinite KL already gives the lower bound. Taking averages gives mean $v=O(u(D,\rho))$. For hidden randomness we may exchange expectations against $p$ because $\int p(\log(q/p))_+\le\int q=1$. Integrating against $p$ gives mean squared TV at most $D/2$ after averaging over the coins. Fix a seed with at most this average. With an adversary seeing the report one can instead average the deterministic inequalities before fixing a seed. The measurable lower bounds in terms of TV suffice, so no maximizing response has to be selected. In the uniform-input version take the average over the independent box before fixing the seed. No choice of a single seed achieving uniform accuracy is assumed.

At each site evaluate the reported probabilities of the finite half-space events in Appendix J, with two fixed thresholds per direction and the coordinate and normalized pair-sum directions. Each probability differs from the target by at most $v$. The inverse there is uniformly Lipschitz on the compact family of target probabilities. Extend each coordinate of the inverse by a Lipschitz extension, or project onto the image before inversion. A public full-column-rank head is undone by a left inverse after subtracting $\Psi$ from the covariance. Thus we have mean first-power moment error $O(\delta)$, where $\delta=u(D,\rho)$ for the deterministic bound and $\delta=\sqrt D$ for hidden randomness. The operations to recover local sums can be extended from their compact domains in the same way. No computational restriction is imposed on the converse.

**Why a first moment suffices.** Restrict to the product box as in B.2. With lattice spacing $\delta$, rounding a recovered sum to integer indices incurs noise $E$ with $\mathbb E\|E\|=O(1)$. Comparison with mass proportional to $\exp(-\|e\|)$ gives
$$
H(E)\le\log_2\sum_{e\in\mathbb Z^d}\exp(-\|e\|)
     +(\log_2 e)\mathbb E\|E\|=O(1),
$$
where the logarithmic conversion factor uses Euler's number. The same argument covers incident and cut recovery, exterior simulation after revealing a group of inputs, and any fixed list of group sums. Always average over the remainders and revelations. The rectangle identities, conditioning, deletion and submodularity arguments use only these bounded entropy deficits. They therefore carry through B.2, D.1, E, G and H with $\log_2(1/\delta)$ in place of the former accuracy parameter. On a bridge in Appendix I use the same compact change of variables. The conditional differential entropy of the $d(s_e)$-dimensional recovery error is at most $d(s_e)\log_2\delta+O(1)$ by comparison with a product of Laplace densities of scale $\delta$. These are all the quantitative uses of squared recovery error in the lower bounds. Simply applying the KL converse at target $D^2$ would not follow from a first moment.

### K.2 A packet code for arbitrary labels

Use the fixed-point implementations of B, C or D at scalar resolution $\delta$. The inputs to each quantizer stay in a known compact neighborhood. Enlarge grids by a fixed margin so that both neighbors of a rounded value fit. Such an enlargement and the carry bits for fixed-size sums cost only $O(1)$ bits per field. In G.1 increase the digit width and hence $m$ by a fixed constant so that the enlarged indices and their sums still fit. Mirror the upper triangle for symmetric matrices. Work in the fixed coordinates of the public bridge factorizations. In B or C, quantize the source fields once, then sum their integer indices exactly. In D use the same integer routing of regional contributions, including corrections received at a gateway. Quantize the bridge statistics and the corrected parameters for distribution as needed. Each field goes through finitely many real rounding operations on this fixed tree of regions. The bit operations implementing any one sum add no further approximation. On digit-split routes recombine the integer before a nonlinear operation. Thus, for both subsequent choices of rounding, the budget is $C\log_2(1/\delta)+O(1)$.

Write the terminal forecast in natural form $(h,J)$ where $J$ is precision. Up to a universal constant the log partition is
$$
A(h,J)=\tfrac12 h^\top J^{-1}h-\tfrac12\log\det J.
$$
For errors $(e_h,e_J)$ in these fields the excess at $y$ equals
$$
-e_h^\top y+\tfrac12 y^\top e_Jy+
A(h+e_h,J+e_J)-A(h,J). \tag{K1}
$$
For deterministic nearest rounding all intermediate real errors are $O(\delta)$ by smoothness and uniform spectral margins. For unrestricted labels subtract $g\delta I$ from the final approximate precision before reporting, keeping the approximate information vector fixed. A sufficiently large fixed $g$ ensures $e_J\preceq-\delta I$ and the reported matrix stays positive definite for small $\delta$. Maximizing the first two terms of (K1) now costs at most $\|e_h\|^2/(2\delta)$. The log partition term is also $O(\delta)$.

This same corrected protocol works for all radii. For a radius at most one the correction is optional. At zero radius $Q=p$. At any finite radius the entropy inequality applied to $\|Z\|^2/4$ under a whitened standard normal gives finite second moments for the competing response law. Under $p$, (K1) has mean $O(\delta^2)$ by the KL expansion. Subtract that mean and whiten $Y$ to obtain $Z^\top MZ-\operatorname{tr}M+v^\top Z$, with $Z$ standard Gaussian and $\|M\|+\|v\|=O(\delta)$. Its log moment generating function is
$$
-\tfrac12\log\det(I-2tM)-t\operatorname{tr}M+
\tfrac12t^2v^\top(I-2tM)^{-1}v\le c_1t^2\delta^2
$$
for $|t|\le c_0/\delta$ with $c_0$ sufficiently small. Comparing $Q$ with the exponential tilt of $p$ bounds the increase in mean by $\rho/t+c_1 t\delta^2$ for positive $t$ in this range. Use $t=c_0\sqrt\rho/\delta$ when $\rho>0$. Hence the total is $O(\delta^2+\sqrt\rho\,\delta)$, uniformly in the radius. Use a sufficiently small multiple of $u(D,\rho)$ for $\delta$.

**Hidden randomization.** Round to adjacent grid points with probabilities chosen to preserve the conditional mean at every real quantization. The size of each error is at most $\delta$. The complete vector of rounding errors has zero mean, including at intermediate operations, by conditioning on the past. On a neighborhood of the exact computation the outputs $(h,J)$ and their log partition are smooth functions of this fixed-length error vector with uniformly bounded second derivatives. Here the variables in the smooth computation are the real partial sums with additive errors, not the individual transmitted digits. Taylor's formula gives bias $O(\delta^2)$ in all three outputs. Subtract $g\delta^2 I$ from the final precision, with $g$ large enough to ensure $\mathbb E e_J\preceq-\delta^2 I$. This changes the log partition by $O(\delta^2)$. Maximizing the expectation of (K1) over $y$ costs $O(\delta^2)$ because $\|\mathbb E e_h\|^2/(2\delta^2)=O(\delta^2)$. Use $\delta$ proportional to $\sqrt D$. Rounding the probabilities themselves to within $\delta$ only incurs $O(\delta^2)$ additional conditional bias, so even $O(\log(1/\delta))$ private fair coins at each rounding suffice with a suitable guard. No seed needs transmission.

If the final natural parameters are exact sums of unbiased rounded fields, no correction is needed. For every input and every fixed label,
$$
\mathbb E_\omega\log[p(y)/q_\omega(y)]
 =\mathbb E_\omega [A(\widehat h,\widehat J)-A(h,J)]
 =\mathbb E_\omega\mathrm{KL}(p\Vert q_\omega). \tag{K2}
$$
The first equality uses unbiasedness, the second integration against $p$. The coarsest grids must still guarantee positive definiteness. The exact identity assumes exact rounding probabilities. In study 5.23 the response itself is the shared scalar state with additive natural parameters. A nonlinear Schur step or readout need not preserve this identity. A particular draw can be much worse than its expectation. This proves Theorem E. $\square$

The log moment bound uses the [relative entropy variational inequality](https://web.stanford.edu/class/stats311/lecture-notes.pdf#page=106). The choice of whether a response can depend on the report is related to [different adversaries in online learning](https://icml.cc/2012/papers/749.pdf), here in one conditional prediction step. [Dithered scalar quantizers](https://ieeexplore.ieee.org/document/256489/) are another classical use of quantizer randomness. Our construction sends a randomized index and does not need to subtract a public perturbation at the decoder. The argument uses [stochastic quantization for distributed estimation](https://proceedings.mlr.press/v70/suresh17a.html), the loss decomposition underlying [Bregman ensemble averages](https://www.jmlr.org/papers/v24/23-0041.html) and [relative entropy sensitivity](https://arxiv.org/abs/1303.0326). The communication claim combines these tools with the converse for the particular graph and a local correction after nonlinear Gaussian inference. It concerns damage attributable to transmission. It provides no upper bound on the original predictor's error.

## L. When a cycle beats every tree in total traffic

In Theorem C, when every site is active a tree already minimizes total traffic. The unrestricted-label problem of E has this property at both extremes, deterministic computation and unlimited randomization. Between these extremes the topology matters even at equal total cost.

**Finite choice of protocols.** Fix the compact all-active common latent model and the unrestricted-label risk of K. Price all transmitted bits, including repeated use of the same edge. Only one common uniform seed in $\{1,\ldots,M\}$ is available, with no other randomness. It chooses a deterministic protocol. For instance, a system can require that all packet choices be exactly replayable from the inputs and one logged bit per prediction. Such a design has two deterministic branches. The external packet schedule is fixed across choices. The site observes the seed and returns its own density, and the label cannot react to the choice. This is a restriction on the size of the random ensemble, not an assumption that generating local random numbers is expensive. In particular a protocol using an independent coin per field at every site does not belong to the two-choice class.

**Finite-seed theorem.** Let $a=\frac12\log_2(1/D)$ and $d=r+r(r+1)/2$. For $M\ge2$, the minimum total numbers of bits on a Hamiltonian network with $n\ge3$ sites and on any tree, respectively, are
$$
\begin{aligned}
R_{\rm cycle}&=\left(2(n-1)+\frac nM\right)da+O(1),\\
R_{\rm tree}&=2(n-1)(1+1/M)da+O(1).
\end{aligned} \tag{L1}
$$
Both formulas hold for arbitrary positive output densities and the full-column-rank heads of K. On any graph, every partition into $q\ge2$ blocks requires at least $[2(q-1)+q/M]da-O(1)$ crossing bits. On a bidirectional cycle or a complete graph with unit capacity per direction, the minimum peak equals the leading total in the first line divided by $2|E|$, up to a bounded error. For $0<D\le1$ both remainders are bounded uniformly in $M$, including for $M=M(D)$. The elementary construction of L.2 treats fixed $M$. Section L.4 strengthens it by reusing a constant number of fields, and L.5 gives an exact interpolation between the two costs on graphs with a common articulation. The bounded remainders on the upper bounds follow first for sufficiently small $D$ and extend to $D\le1$ by using a fixed sufficiently accurate protocol above this threshold. The first line does not apply at $M=1$. There the deterministic cost is $4(n-1)da+O(1)$. When $M$ is a fixed power of two, one station may draw just those bits, use no other coins and distribute them along a tree at bounded extra cost, provided the label law does not observe the packets.

### L.1 Two resolutions required of the same inputs

For $a<1$ all claimed lower bounds follow by enlarging their bounded remainder since $0\le b\le a$. Otherwise use $l=\lfloor a\rfloor$ and $\delta=2^{-l}$. Condition as in Appendix B on the remainders of the independent box inputs at spacing $\delta^2$, after rescaling every coordinate by a common affine calibration across sites to fit inside $[0,1)$. Each site has integer input $W_i=(X_i,Y_i)$, where $X_i,Y_i$ are $l$-bit vectors of $d$ fields apiece, representing $\delta X_i+\delta^2Y_i$ up to the remainder. Write $X=(X_i)_i$, $W=(W_i)_i$ and $C=\sum_i X_i$. Count entropies in bits conditional on all remainders. Input independence and grid sizes give
$$
H(W)=2nda+O(1),\qquad H(X)=nda+O(1),\qquad H(C)=da+O(1).
$$
For the last identity condition on all but one vector for the lower bound and count possible sums for the upper bound.

Let $T_m$ be the transcript at seed $m$ and $T_{mi}$ its incident part at $i$. All seed choices are considered on the **same inputs**. When only one seed is used, averaging the excess against the target posterior gives mean squared TV of order $D$ averaged over seeds, inputs and sites. Thus each run can estimate the target to coarse resolution in the following sense. The seed-averaged absolute error of the recovered aggregate in both fields after the inversion in K.1 is $O(\delta)$. At the coarse integer scale the carry from all fine terms is bounded by a graph-dependent constant. An estimate of $C$ therefore has bounded mean absolute error in integer units. For fixed $M$ this holds separately at each seed. For growing $M$ write $v_m$ for mean TV at seed $m$ on the restricted experiment. Each single-seed $O(1)$ entropy error below means at most $c(1+v_m/\delta)$ by the discrete exponential comparison in K.1. These errors have bounded seed average since $M^{-1}\sum_m v_m=O(\delta)$ by the mean squared bound.

By simulating an exterior site and applying its local inverse, $T_{mi}$ and the other sites' inputs recover $X_i$ with bounded entropy loss. The rectangle property makes $W_i$ and $W_{-i}$ independent given $T_{mi}$ and the remainders. It follows that $H(X_i\mid T_{mi})=O(1)$. In the other direction the site can recover $C-X_i$ given $T_{mi}$ and $W_i$. The same conditional independence removes $W_i$ here because $C-X_i$ depends only on exterior inputs. Adding the two bounds gives
$$
H(C\mid T_{mi})=O(1),\qquad H(X\mid T_m)=O(1).
$$
No single transcript is required to recover the fine input of its own site.

In a hypothetical joint run let $\bar q$ denote the arithmetic average of the $M$ densities available to one site, with exact target $p$ and conditional worst excess $r_\infty$. The geometric average is pointwise at least $e^{-r_\infty}p$, so the same holds for $\bar q$. Consequently $\mathrm{TV}(p,\bar q)\le r_\infty$. Average error after inversion is now $O(\delta^2)$. Apply the rectangle argument to the concatenation of all deterministic runs to obtain $H(W\mid T_1,\ldots,T_M)=O(1)$. The joint runs are a device for the converse. Only one runs on the network.

Each local input and the incoming bits determine the incident transcript. By independence $\sum_i I(W_i;T_{mi})\le\sum_i I(W_i;T_m)\le H(T_m)$. Applying the conditional covering inequality to the two appearances of every packet gives
$$
\begin{aligned}
\mathrm{bits}_m
&\ge \sum_i H(T_{mi}\mid W_i)\\
&\ge \sum_i H(T_{mi}\mid C)+nH(C)-H(T_m)-O(1)\\
&\ge 2H(T_m\mid C)+nH(C)-H(T_m)-O(1)\\
&\ge H(T_m)+(n-2)da-O(1).
\end{aligned}
$$
The transcripts have common coarse content. Expanding each entropy by $X$, then using conditional subadditivity and joint fine recovery, gives
$$
\sum_m H(T_m)\ge(M-1)H(X)+H(T_1,\ldots,T_M)-O(M)
\ge (M+1)nda-O(M).
$$
Divide the sum of the previous bit bounds by $M$. This proves the first lower bound, with a remainder independent of $M$. For a partition, condition on all but one input per block, simulate internal packets and subtract the fixed offsets. Average over this extra conditioning as in D.1. The proof with $q$ blocks is identical. On a tree apply the two-block bound separately to every edge. This gives the second lower bound in (L1).

### L.2 A pair of opposite traversals

This simpler fixed-$M$ code is the one tested at finite widths. Section L.4 replaces it for uniform bounds. We first describe one pair of words $X_j,Y_j$ per site for one scalar. Use integer sums without modular wrap. All sites will know $C=\sum_jX_j$ in each role. They will compute different corrections whose sum over the two roles is $\sum_jY_j$.

* **Role A.** Run around $1,n,n-1,\ldots,2,1$. Site 1 starts with $X_1+Y_1$. Every other site adds only its $X_j$. Site 1 subtracts $Y_1$ and broadcasts $C$ over a spanning path. This uses $2n-1$ words.
* **Role B.** Run around $2,3,\ldots,n,1,2$. Site 2 starts with $X_2+Y_2$. Sites 3 through $n$ add both their words. Site 1 adds only $X_1$. Site 2 then holds $C+\sum_{k=2}^nY_k$. Along the path from 2 to $n$ each site removes its own $Y_j$ and passes the remainder to its successor. Site $n$ subtracts $Y_n$ and broadcasts $C$ over a spanning path. This uses $3n-3$ words.

At site 1 the corrections are $Y_1$ and the value received from $n$ in role B minus $(C-X_1)$. At $j\ge2$ the relevant receipts are
$$
A_j=X_1+\sum_{k>j}X_k+Y_1,\quad
B_j=\sum_{2\le k<j}(X_k+Y_k),\quad
B'_j=C+\sum_{k\ge j}Y_k.
$$
Use $B_2=0$ and the first returning packet at 2 for $B'_2$. The corrections are $A_j-(C-X_j)$ and $B_j+B'_j-C$. They use only data available in their respective roles. The unwanted prefix of coarse terms cancels on addition. The correction need not be nonnegative.

**One schedule.** Normalize each source coordinate using fixed offsets and scales, truncate to $2l$ fractional bits and take the high and low $l$ bits as $X_j,Y_j$. Divide each word into $M$ aligned equal chunks, padding by a bounded number of leading zeros. There are $M$ fixed slots, one of each role above and $M-2$ ordinary spanning-path sums of the coarse chunks alone. A cyclic permutation determined by the seed assigns chunks to slots. In every execution each chunk appears once. Across seeds each chunk takes each role once. No packet length or direction depends on the seed. Recombine the coarse results and the signed corrections using the chunks' ordinary place values. If the latter sum for a site in this execution is $F$, its estimate in normalized units is
$$
\delta C+ M\delta^2 F.
$$
The expectation equals the finely truncated sum. At each seed the error is $O_M(\delta)$ since each signed correction is a fixed linear combination of word chunks with bounded coefficients. The number of bits in any slot word is $l/M+O(1)$ including carries. The total word count is $(2n-1)+(3n-3)+(M-2)2(n-1)$. This yields the first coefficient in (L1).

On a tree send all coarse bits and one selected chunk of the fine word, on each directed edge of the two passes. Recombine with its place value and multiply the fine part by $M$ as before. This gives the second coefficient. The fixed-weight sum or a smooth final prediction head incurs only $O_M(\delta^2)$ mean bias by K.2. Apply its final precision decrease of order $\delta^2$ even for the direct sum because truncation can bias the estimate. Increase $l$ over $\lceil a\rceil$ by a fixed constant as needed. No nonlinear operation is required on an intermediate traversal.

For directed balance, further subdivide every pair of aligned chunks into equal slices and use all rotations and reversals of the cycle. Each directed traversal covers all directed cycle edges equally. On a complete graph use all permutations of the Hamiltonian ordering, so the same holds on the entire graph. One need not use all $n!$ permutations. The uniform directed count vector is in the convex hull of the permuted count vectors. By Carathéodory's theorem take at most $2|E|+1$ of them. Split each chunk in those proportions with bounded integer rounding and apply the same split to its matching word. The per-direction leading lengths are unchanged. The number of slices is constant only at fixed graph size. Rounding lengths and carry overheads can be large. The partition lower bound for singleton blocks proves optimality. This argument establishes sufficiency of a Hamiltonian cycle. It gives no converse requiring such a cycle. $\square$

### L.3 Conditional shift radii and seed length

**Other radii.** Let $b=\log_2(\sqrt D/u(D,\rho))$, so $0\le b\le a$. In (L1) the two leading costs for K's conditional shift problem become
$$
 d[2(n-1)a+n b/M],\qquad 2d(n-1)(a+b/M).
$$
For the partition lower bound substitute $q$ for $n$ in the first expression. Both remainders are uniform in $D$, $M$ and $\rho$ by the argument below and L.4. The previously stated peak results extend with the same substitution of $b$ for the refinement depth.

Indeed Jensen's inequality gives $\log(p/\bar q)\le \mathbb E_m\log(p/q_m)$ pointwise. The inequality also holds after integration against each admissible $Q$, since the negative part of a log ratio has expectation at most $\rho+\log 2$ by the entropy inequality and $\int p\max(1,q/p)\le2$. The deterministic bound of K.1 now forces mean TV $O(u)$ for $\bar q$ even at finite radius. Use $l$ coarse bits and $\lceil b\rceil$ fine bits, conditioning on the remainders at this new resolution. Coarse recovery is unchanged. Now $H(W)=nd(a+b)+O(1)$, so the lower bound on $\sum_m H(T_m)$ becomes $Mnda+ndb-O(M)$. The deterministic case $M=1$ instead costs $2(n-1)d(a+b)+O(1)$ by K. Section L.4 proves the matching upper bounds for all $M\ge2$.

The distinction between [common and private randomness](https://www.sciencedirect.com/science/article/pii/002001909190157D) is classical. [Ben Basat, Mitzenmacher and Vargaftik](https://arxiv.org/abs/2010.02331) study a single transmitted bit with limited common randomness under variance or mean squared error. We use randomized scalar quantization as a tool. [Correlated quantization](https://proceedings.mlr.press/v162/suresh22a.html) also exploits a shared draw. The question here is the joint high-accuracy communication cost across all cuts when each execution must transmit coarse information and the ensemble collectively determines finer information. The cancellation across opposite traversals accounts for the gap between the two coefficients of (L1).

### L.4 A uniform bound with a fixed number of packet fields

Two obstacles arise if the number of seed values grows. Sending $M$ separate fields can charge $M$ carry bits per link. Multiplying an arbitrary signed correction by $M$ can also make the error in a single execution too large. We first use the seed to round a coarse value. Only the residual error of this rounding rule needs the two traversals of L.2.

**Local decomposition.** The scalar step uses a shared threshold and selected binary digits in the spirit of the limited-randomness quantizers of Ben Basat, Mitzenmacher and Vargaftik. The network construction couples these choices across fields and sites. Let $\lambda$ be a fixed positive integer to be chosen later. Set
$$
l=\lceil a\rceil+\lambda,\qquad \delta=2^{-l},\qquad
h=\begin{cases}
\lceil b\rceil,&0\le\rho<1,\\
l,&1\le\rho\le\infty.
\end{cases}
$$
Then $0\le h\le l$. Treat one scalar at a time, using the same seed for every scalar and site. With the public affine normalization of L.1 write each $x_j\in[0,1)$ as
$$
x_j=\delta(X_j+r_j),\quad X_j=\lfloor x_j/\delta\rfloor,\qquad
Mr_j=k_j+t_j,\quad k_j=\lfloor Mr_j\rfloor,\quad 0\le t_j<1.
$$
The coarse word $X_j$ has $l$ bits. At seed $s$, site $j$ forms the single bit $I_j(s)=\mathbf 1\{s\le k_j\}$, whose mean is $k_j/M$.

Suppose $h>0$ and put $w=\lceil h/M\rceil$. Keep the first $Mw$ binary digits of $t_j$, with the terminating expansion for dyadic rationals. Call the resulting $M$ successive unsigned $w$-bit words $Y_{j,c}$, $1\le c\le M$. Thus
$$
\sum_{c=1}^M 2^{-cw}Y_{j,c} = 2^{-Mw}\lfloor 2^{Mw} t_j\rfloor =: \widetilde t_j.
$$
Only the selected words need to be evaluated. Trailing zeros may replace all digits after position $h$ without affecting the stated error bound.

**Using the same coarse word twice.** Denote by $s^+$ the successor of $s$ modulo $M$, with $M^+=1$. In execution $s$ run role A of L.2 on fine word $s$ and role B on fine word $s^+$. Each fine word $c$ occurs once in each role across the ensemble. For its two signed corrections to cancel the unwanted coarse prefix, both appearances of $c$ must use the same coarse word. Within one execution the two roles must use disjoint coarse words to avoid charging for the same bits twice.

Choose a public coloring $\chi$ of the cyclic list $1,\ldots,M$ with adjacent indices of different colors, using $p=2$ colors for even $M$ and $p=3$ for odd $M$. For even $M$ alternate two colors. For odd $M$ alternate them up to $M-1$ and give the final index the third color. Pad $X_j$ on the left to length $L=\max(l,pw)$. Since $p\le M$ and $h\le l$, we have $L\le l+2$. Take the $p$ lowest disjoint $w$-bit fields as coarse words $U_{j,1},\ldots,U_{j,p}$, leaving a high field of length $L-pw$. In either role for index $c$, use the pair $(U_{j,\chi(c)},Y_{j,c})$. In particular the rounding bit $I_j(s)$ is kept separate from these coarse words.

The integer identities in L.2 give site $i$ the sum of the relevant coarse word in each role. For each fixed $c$ the two corrections, evaluated on the same inputs in their respective executions, obey
$$
F^A_{i,c}+F^B_{i,c}=\sum_jY_{j,c},\qquad
|F^A_{i,c}|+|F^B_{i,c}|\le C_n 2^w.
$$
The signs are allowed because only the final assembled parameters define the forecast.

**Schedule and lengths.** Run the same two traversals in the same order for every seed. The data in their slots change with $s$, and each transmitted word is a nonnegative sum of at most $2n$ unsigned $w$-bit words. A public width $w+\lceil\log_2(2n)\rceil$ suffices. Separately sum and broadcast over a fixed tree the high field, the unique unused $w$-bit coarse field if $p=3$, and the bit $I_j(s)$. The unused field has a fixed slot whenever $p=3$. Its color is determined by the shared seed. The high field length, presence of the extra field and order of all these slots are identical across executions. Omit a zero-length high field. A field of length $v$ needs at most $v+\lceil\log_2 n\rceil$ bits for any partial sum. The ordinary fields can be concatenated with these public widths. This uses $L-2w+O_n(1)$ bits per directed tree transmission, including all carries and the rounding bit. The index $s$, the color and the index of the fine word need no packet headers.

Recombining the coarse sums at their original place values gives $C=\sum_j X_j$ exactly. The cost per scalar, including the two traversals, is
$$
\begin{aligned}
(5n-4)w+2(n-1)(L-2w)+O_n(1)
&=2(n-1)l+nw+O_n(1).
\end{aligned}
$$
The number of fields per execution is bounded independently of $M$.

**Accuracy at one seed and on average.** Site $i$ returns the following estimate of the normalized sum in execution $s$,
$$
\widehat S_i(s)=\delta\left[C+\sum_j I_j(s)
              +2^{-sw}F^A_{i,s}+2^{-s^+w}F^B_{i,s^+}\right].
$$
Each weighted correction is bounded by $C_n$ since the selected word index is at least one. Hence $|\widehat S_i(s)-\sum_jx_j|\le C'_n\delta$ for every input and seed. Averaging the two corrections over seeds pairs the two roles for each index $c$. Consequently
$$
\mathbb E_s\widehat S_i(s)=\delta\left[C+\frac1M\sum_j(k_j+\widetilde t_j)\right],\qquad
0\le \sum_j x_j-\mathbb E_s\widehat S_i(s)\le \frac{n\delta 2^{-h}}{M}.
$$
Both bounds have constants independent of $M$.

**Tree construction.** In both passes on a tree send integer sums of $X_j$, $I_j(s)$ and $Y_{j,s}$. Replace the two signed corrections in the last estimator by $2^{-sw}\sum_jY_{j,s}$. The same bounds hold, at cost $2(n-1)(l+w)+O_n(1)$ per scalar. If $h=0$ use the same tree for either graph, omit the fine field and set $\widetilde t_j=0$. Both estimates still hold. As $l=a+O(1)$ and $w=b/M+O(1)$, with $w=0$ when $h=0$, summing over the $d$ fields proves the claimed costs.

**Prediction risk.** Undo the public scaling and apply the smooth Gaussian readout. The per-seed error of the recovered aggregate is $O(\delta)$ and its bias is $O(\delta 2^{-h}/M)$. Taylor expansion on the fixed compact neighborhood bounds the natural-parameter bias by $O(\delta^2+\delta 2^{-h}/M)$. These statements require no independence between fields. When $\rho\ge1$, $h=l$ and this bias is $O(\delta^2)$. The final precision decrease $g\delta^2 I$ of K.2 with a sufficiently large fixed $g$ then bounds even the unrestricted-label excess by $O(\delta^2)$.

For $0\le\rho<1$, average (K1) over the seed. At $\rho=0$ the only law is $Q=p$. Its expectation under the target is $O(\delta^2)$ by the KL expansion. The centered quadratic and linear coefficients in whitened coordinates are $O(\delta^2+\delta 2^{-h}/M)$. The exponential-tilt bound of K.2 gives
$$
r_\rho\le C\left[\delta^2+\sqrt\rho\,(\delta^2+\delta 2^{-h}/M)\right].
$$
Here $\delta\le2^{-\lambda}\sqrt D$, $\delta 2^{-h}\le2^{-\lambda}u(D,\rho)$ and $\sqrt\rho\,u(D,\rho)\le D$. In both regimes one fixed $\lambda$ makes all reported precisions positive definite and the risk at most $D$, uniformly in $M$ and $\rho$.

**Directed peak.** On a cycle, fix all rotations and reversals of one routing template. On a complete graph use the following $P=2n(n-1)$ templates. Keep one vertex $\infty$ aside, and let $N=n-1$. List the other labels in the order $0,N-1,1,N-2,\ldots$, alternating the least and greatest unused integers. Close the path through $\infty$. Take all translations of the finite labels modulo $N$, both orientations and all cyclic shifts of each ordering. The absolute differences of consecutive finite labels before translation are $N-1,N-2,\ldots,1$. With reversal, each nonzero directed residue occurs twice. Translations therefore put each finite directed edge on two cycles before the cyclic shifts, including the residue $N/2$ for even $N$. Each directed edge at $\infty$ occurs twice as well. After cyclic shifts every specified traversal of neighboring positions in the template uses every directed link equally often. Choose all ordinary tree sums on a path in the same ordering. Divide every coarse field, fine field and ordinary sum field into $P$ equal slices, padding each field on the left by at most $P-1$ zero bits. Use template $j$ on slice $j$, with exactly the same slicing and ordering in both roles for each index $c$. Recombine by integer place values. Cancellation holds slice by slice. The reassembled signed correction is still bounded by a graph-dependent constant times $2^w$ because $P$ is fixed. Every directed link sees the same sum of template counts for each field. All extra carries and padding cost $O_G(1)$ independently of $M$. The margin $\lambda$ may depend on $P$, which is fixed by the graph. The singleton partition lower bound divided by the number of directed links proves optimality.

**Shared fair bits.** The partition lower bound and tree upper bound now imply that $M=\Omega(a)$ is necessary and sufficient to attain $2(n-1)da+O(1)$ for unrestricted labels on every fixed connected graph. For a uniform seed generated by pre-shared fair bits this gives $\log_2\log_2(1/D)+O(1)$ bits. Transmitting a growing seed would itself have to be priced.

### L.5 Blocks with one common articulation

**A bound for any connected graph.** Include bridges among the blocks, treating each as a block of two vertices. Let $m$ count blocks. For $M\ge2$, $0<D\le1$, the total cost is at least
$$
d[2(n-1)a+(n-1+m)b/M]-O(1).
$$
Indeed for each block $B$ partition the vertices by contracting the components left after deleting its edges. Each component meets $B$ in exactly one vertex, since an exterior path between distinct block vertices would be part of the same block. The partition has $|V(B)|$ parts and its crossing edges are exactly $E(B)$. These edge sets are disjoint. The block-cut tree gives $\sum_B(|V(B)|-1)=n-1$. Sum the partition converses of L.3. All remainders are uniform in $D,M,\rho$ for the fixed graph.

**An exact case.** Suppose the graph is the union of $m$ subgraphs meeting only at a common vertex $o$, with no other links between them. Each subgraph consists of a Hamiltonian graph on $k_j+1$ vertices or a single edge with $k_j=1$. Then $\sum_j k_j=n-1$ and the optimal total is
$$
d\left[2(n-1)a+(n-1+m)b/M\right]+O(1).
$$
For the lower bound, isolate the $k_j$ noncentral vertices of one subgraph as singletons and put all other vertices in the block containing $o$. The crossing links are exactly those of that subgraph. Sum the resulting $m$ disjoint partition bounds.

For the upper bound it suffices to implement the two roles for one pair of words $X_i,Y_i$ with $5k_j+1$ transmissions in subgraph $j$. Put $C=\sum_i X_i$ and $Z=C+\sum_iY_i$. Within each subgraph, order its $k_j$ noncentral vertices along the chosen cycle from $o$ back to $o$. For a single edge the second traversal in role B is a round trip on that edge. When $h=0$ the ordinary tree suffices without any of these corrections.

* In role A, add the $X_i$ along each ordered path ending at $o$, starting at its first noncentral vertex. Add $X_o$ once at $o$ and broadcast $C$ along the paths. This uses $2k_j$ words per subgraph.
* In role B, first use the same collection paths for $X_i+Y_i$. The center adds $X_o+Y_o$ once, obtaining $Z$. Starting from the intact $Z$ separately in each subgraph, send a word from $o$ around the cycle back to $o$, subtracting $Y_i$ at each noncentral vertex. Each returning value gives $o$ the corresponding subgraph's noncentral $Y$ sum by subtraction from $Z$. Subtract these sums and $Y_o$ from $Z$ to obtain $C$, then broadcast $C$. This uses $k_j+(k_j+1)+k_j=3k_j+1$ words.

For a noncentral vertex let $P$ be its set of predecessors among the noncentral vertices in its own path. Its role-A correction is the negative incoming prefix $-\sum_{i\in P}X_i$. Its role-B correction is the incoming collection prefix plus the incoming value on the second traversal minus $C$, namely
$$
\sum_{i\in P}(X_i+Y_i)+Z-\sum_{i\in P}Y_i-C.
$$
Empty prefixes are zero. The two corrections sum to $\sum_iY_i$. At $o$ use $0$ and $Z-C$. All word sizes and signed bounds obey the estimates above. Applying the same coloring and ordinary tree sums costs $2(n-1)l+(n-1+m)w+O_n(1)$ per scalar, as claimed. This argument uses a single common articulation, so it does not assert the formula for arbitrary arrangements of blocks.
