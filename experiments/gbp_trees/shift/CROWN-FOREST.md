# A structural count of both spectral bands

This is a candidate strengthening of the weak-observation result in [PRISM-SPECTRUM](PRISM-SPECTRUM.md). It gives the two multiplicities without constructing any high-order tensors. Its scope is a fixed finite binary Ising tree with finite fields, finite nonzero couplings and $m\geq 3$ leaves. Every leaf is measured through a binary symmetric channel with common reliability $0<\epsilon<1$. The outputs are all original spins, including the original leaves. If irrelevant unmeasured subtrees are present, first integrate them out and use the resulting fields on the connecting tree.

## The counting rule

Take the skeleton with $b$ branch vertices, each of degree at least three. An internal chain connects branches and a terminal chain connects a branch to a measured leaf through the original leaf. Count a chain as active if at least one of its interior spins has a nonzero Ising field. Include the original leaf among the interior spins of a terminal chain. Do not count fields at branches in this test. Let $q$ be the number of active chains.

Use true marginal means $\mu_u$, variances $V_u=1-\mu_u^2$, and standardized biases $t_u=\mu_u/\sqrt{V_u}$ at the branches. Write $\rho$ for the correlation between the ends of an internal chain. Construct a forest on the $b$ branches, initially with no edges and no marked vertices.

1. Skip every active chain.
2. An inactive terminal chain incident to $u$ marks $u$ if $\mu_u\ne 0$.
3. For an inactive internal chain $u,v$, test
   $$
   c_u=2\rho t_v-(1+\rho^2)t_u,\qquad
   c_v=2\rho t_u-(1+\rho^2)t_v.
   $$
   If both are nonzero, join $u,v$ in the forest. If just one is nonzero, mark its vertex. If both vanish, do nothing.

Let $a$ count the connected components with no marked vertex, including unmarked isolated vertices. Then the exact residual rank is $k=b+q$, the number of order-$\epsilon^2$ singular values is $p=b+q-a$, and the number of order-$\epsilon^3$ singular values is $a$. The corresponding squared errors have orders four and six. The tests use exact zeros. A nearly zero field or coefficient can lead to slow crossovers, so a numerical count needs a sensitivity analysis. With known Ising parameters the count takes linear arithmetic and storage in the tree size. A pair of tree message passes and chain compression supply all the required marginal quantities.

## Proof of the field test

Write the chain as $(x,s_1,\dots,s_\ell,y)$, with binary spins in $\{-1,+1\}$ and the two skeleton endpoints fixed. Empty chains have no active coefficients. Integrating out the rest of a nonempty chain leaves a conditional mean $\tanh(H_j+L_jx+R_jy)$ at $s_j$. Each effective coupling to an endpoint is nonzero because the edge transfer matrices, including positive diagonal field factors, are invertible and so is their product. For a positive binary table the effective log coupling is one quarter of the log cross-product ratio. The mixed coefficient of this conditional mean equals zero precisely when $H_j=0$. This follows by taking the difference in $x$ for each sign of $y$, whose denominator is $\cosh(2H_j+2R_jy)+\cosh(2L_j)$ and numerator is $2\sinh(2L_j)$.

For $\ell=1$, $H_1$ is the bare field. For $\ell\geq2$ retain two adjacent interior spins $s_j,s_{j+1}$ and eliminate the other interior spins. Their joint weight conditional on $x,y$ is proportional to
$$
\exp\{(a_j+Lx)s_j + (b_{j+1}+Ry)s_{j+1} + J s_js_{j+1}\}.
$$
Here $J$ is the untouched coupling of these two spins. Put $f_J(t)=\operatorname{atanh}(\tanh J\tanh t)$ and $F_J(t,u)=(f_J(t+u)+f_J(t-u))/2$. Summing over each of the two spins gives
$$
H_j=a_j+F_J(b_{j+1},R),\qquad
H_{j+1}=b_{j+1}+F_J(a_j,L).
$$
The function $f_J$ is odd and $|f'_J|\leq|\tanh J|<1$, so $|F_J(t,u)|\leq|\tanh J|\,|t|$. Consequently $H_j=H_{j+1}=0$ implies $a_j=b_{j+1}=0$. If all mixed coefficients vanish this holds at every adjacent pair. Starting with $a_1=h_1$, the left effective field obeys $a_{j+1}=h_{j+1}+F_J(a_j,L)$ wherever the next pair exists. Thus the bare fields $h_1,\ldots,h_{\ell-1}$ vanish. The final $b_\ell=h_\ell$ vanishes as well. Conversely a chain with all interior fields zero is equivariant under a simultaneous sign change of the endpoints and spins, forcing each mixed coefficient to vanish.

A terminal chain includes the last observation edge with coupling $\operatorname{atanh}\epsilon$ and no field shift. The same argument applies. This proves the field test for arbitrary lengths and for every $0<\epsilon<1$.

## Proof of the forest count

In the setting of [the two-band theorem](PRISM-SPECTRUM.md), the rank $p$ of the pair block is the differential rank of the distinct-leaf covariances with respect to all original fields at fixed original couplings. Those covariances determine, and are determined locally smoothly by, the branch-edge correlations $\rho_{uv}$ and terminal loadings $\lambda_i=\beta_i\sqrt{V_{u(i)}}$. Here $\beta_i$ is the conditional mean slope of the original leaf given its incident branch. Use unstandardized leaf covariances in the log-distance reconstruction. Signs remain fixed locally.

After integration, take the branch means, effective internal couplings $J_{uv}$ and terminal slopes as coordinates for this calculation. At fixed effective couplings, changing effective branch fields to means is locally invertible since the branch covariance matrix is positive definite. Terminal slopes are independent of the branch fields. Along variations of the original fields, all $b$ branch means can vary freely. In addition one scalar per active chain can vary freely, since its effective coupling or slope has a nonzero partial derivative along some interior field, and no other chain's coupling or slope depends on that field. This follows for internal chains by differentiating the endpoint log potential and for terminal chains by differentiating the conditional slope, as in the main proof. Equivalence of the latter derivative test to the mixed coefficient test uses the original leaf itself as one of the targets. The remaining effective couplings and slopes have vanishing differentials along these variations.

An internal correlation $\rho_{uv}$ depends only on $(\mu_u,\mu_v,J_{uv})$. Integrating the rest of a tree into local fields leaves $J_{uv}$ intact. At fixed means its derivative in $J_{uv}$ is strictly positive. Indeed the derivative of $E[Y_uY_v]$ at fixed means is the Schur complement for the product coordinate of the positive definite covariance of $(Y_u,Y_v,Y_uY_v)$. Dividing by $\sqrt{V_u V_v}$ proves the assertion. Similarly $\partial_{\beta_i}\lambda_i=\sqrt{V_{u(i)}}>0$. Thus each active chain provides exactly one pivot in the Jacobian. After eliminating those pivots, only the dependence of the inactive chains on the branch means remains.

Let $M$ be this remaining Jacobian with rows scaled by differentiating $\log|\rho|$ or $\log|\lambda|$. A terminal row at $u$ is $-\mu_u/V_u$ at its only possible column. For an interior row the two entries are
$$
M_{uv,u}=\frac{2\rho t_v-(1+\rho^2)t_u}{(1-\rho^2)\sqrt{V_u}},
\qquad
M_{uv,v}=\frac{2\rho t_u-(1+\rho^2)t_v}{(1-\rho^2)\sqrt{V_v}} .
$$
For verification write $C=\operatorname{Cov}(Y_u,Y_v)$ and let $h'_u,h'_v$ be the fields of the two-spin marginal. Since $\partial_{h'_u}C=-2\mu_u C$, one has $\partial_{h'_u}\log|\rho|=-\mu_u+\mu_v C/V_v$, and symmetrically at $v$. Multiplying this two-entry row by the inverse two-spin covariance gives the displayed formula.

Each two-entry nonzero row imposes a nonzero proportionality in $\ker M$. A one-entry row fixes the corresponding variable to zero. Since the graph of two-entry rows is a forest, every unmarked component has exactly one free scalar, and a marked component has none. Thus $\dim\ker M=a$ and $p=q+\operatorname{rank}M=b+q-a$. This last linear algebra step also follows from the matching criterion for matrices whose support graph is a forest. The argument above proves it directly.

## Checks and limits

* With global sign symmetry all chains are inactive and all branch means vanish. There are $b$ isolated unmarked vertices and $p=0$.
* With all chains active there are $b$ unmarked vertices and $p=q$. In particular a single star with active terminal chains has one slow direction.
* With all terminals active, all internal chains inactive and no zero derivative entry on an internal edge, the forest is connected and unmarked. Then $k-p=1$ for any number of branches.
* For generic nonzero means every inactive internal row has two nonzero entries. Special cancellations must still be tested. For example fixing $\rho$ with $0<|\rho|<1$ and $t_u=2\rho t_v/(1+\rho^2)$ makes exactly one entry vanish when $t_v\ne0$. Choosing sufficiently small nonzero $t_v$ makes the two-spin law strictly positive.
* This count describes the population spectrum for all original spins. Projecting to a single target can discard directions. A graph with cycles need not satisfy any of these counts.
