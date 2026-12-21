# Sharp bounds with indivisible scalar queries

The general forecast bound is attained by a finite, nonsingular Gaussian model even if **every** subset of \(B\) scalar sensors is admissible. In contrast, independent, equally noisy repetitions have a dimension-free loss bound. Both statements concern population explained squared error, measured relative to the best constant prediction. They put no multiplicative bound on prediction risks, clipped losses, or gains of estimated coefficients.

## 1. Arbitrary correlations and unrestricted subset selection

Let \(Y\) be a \(D\)-dimensional response. The collector chooses \(B\) scalar observations before seeing their outcomes, with at most one use of each sensor. A positive integer \(K\) is revealed before encoding. The encoder and decoder are affine with at most \(K\) intermediate scalars. The pair \((S,K)\), consisting of an advance signal and the eventual width, is independent of the entire vector of responses and measurements. The decision may depend on \(S\). Write \(F_T(k)\) for the best explained squared error at width \(k\) using set \(T\). Its increments are the ordered eigenvalues of the covariance of the best linear predictor of \(Y\) from \(T\). Define
\[
L=\max_T\mathbb E F_T(K)>0,\qquad
A_S=\mathbb E_S\max_T\mathbb E[F_T(K)\mid S].
\]
Put \(R=\min(K,B,D)\), let \(\mathcal J\) be its positive-probability support, \(d=\max\mathcal J\), \(p_d=\Pr(R=d)\), and \(b_j=\mathbb E\min(R,j)\).

**Theorem 1 (finite scalar attainment).** At fixed \(B,D,\mathcal L(S,K)\), the maximum of \(A_S/L\) over nonsingular joint Gaussian models with unrestricted selection from a finite list of scalar sensors equals
\[
\mathcal H(S;R)=\mathbb E_S\max_{j\in\mathcal J}
 \frac{\mathbb E[\min(R,j)\mid S]}{b_j}.
\]
A single model with \(B|\mathcal J|\) sensors and \(Y\sim N(0,I_D)\) attains this bound simultaneously for all signal channels with the same width marginal. Arbitrary mixing of sensors across blocks is allowed. The upper bound needs only second moments.

**Upper bound.** Any \(F_T\) saturates by width \(\min(B,D)\). On \(\mathcal J\cup\{0\}\), the linear interpolant of \(F_T\) has nonnegative decreasing slopes and vanishes at zero. It equals a nonnegative combination of the functions \(\min(\cdot,j)\), with coefficients equal to successive drops in slope, including the drop to zero beyond \(d\). Compare conditional and unconditional expectations term by term and then maximize over \(T\). This argument also applies when \(S\) reveals further details of \(K\) beyond its capped value.

**Construction.** Only the first \(d\) coordinates \(Y_0\) matter. Choose \(0<c<\min_j b_j\), put \(\lambda_j=c/b_j\), and order the blocks by increasing \(j\in\mathcal J\). The sequence \(\lambda_j\) is strictly decreasing because \(p_d>0\). For the first index \(u\) and successive indices \(\ell<j\) define \(d\)-vectors
\[
\theta_u=\sqrt{\lambda_u}Y_0+\sqrt{1-\lambda_u}\,\epsilon_u,\qquad
\theta_j=\sqrt{\lambda_j/\lambda_\ell}\,\theta_\ell+
            \sqrt{1-\lambda_j/\lambda_\ell}\,\epsilon_j.
\]
The innovations are independent standard Gaussians independent of \(Y\). Thus each level has identity covariance, has cross-covariance \(\sqrt{\lambda_j}I\) with the relevant targets, and is a noisy version of every earlier level.

For each \(j\) choose a real orthogonal \(B\times B\) matrix \([U_j\ N_j]\), with \(j\) columns in \(U_j\), such that every subset of \(m\) rows of \(N_j\) has rank \(\min(m,B-j)\). For \(j<B\), orthonormalize the columns of a Vandermonde matrix on \(B\) distinct real points with \(B-j\) columns, then complete the basis. For \(j=B\), \(N_j\) is empty. Offer the \(B\) scalar entries of
\[
X_j=U_j\theta_j[1{:}j]+M N_j z_j,
\]
where \(z_j\sim N(0,I_{B-j})\) are independent of each other and of all previous variables. All noises have finite scale for the choice of \(M\) below. The full joint covariance of \(Y\) and all sensors is positive definite. Indeed, conditional on the earlier levels, each block has an independent full-rank innovation in its first \(j\) rotated coordinates and independent noise in the remaining coordinates.

Taking the entire \(j\)-th block gives exactly \(j\) predictor eigenvalues equal to \(\lambda_j\) and zero thereafter. Its score is \(c\min(k,j)/b_j\) and its static value is \(c\). These pure choices attain the claimed numerator \(c\mathcal H(S;R)\). It remains to show that mixed sets cannot raise \(L\).

**Clean projections of a mixed set.** Suppose \(m_j\) rows are taken from each block, \(\sum_j m_j=B\). Orthogonally rotate the selected rows within each block by left singular vectors of the corresponding submatrix of \(N_j\). Exactly
\[
t_j=(m_j-B+j)_+
\]
rows annihilate the nuisance. They give orthonormal projections of \(\theta_j\), since the unrotated full rows of \([U_j\ N_j]\) are orthonormal. Call the collection of these rows \(C\).

If \(C\) is nonempty, let \(a\) be the smallest \(j\) with \(t_j>0\). Then
\[
\operatorname{rank}\operatorname{Cov}(\mathbb E[Y\mid C])
\le\sum_jt_j
\le t_a+\sum_{j>a}m_j
\le (m_a-B+a)+(B-m_a)=a.
\]
This budget inequality avoids any need for \(B\ge2d-1\). In a mixed set \(m_a<B\), so \(t_a<a\). If \(a^+\) denotes the next level, giving the decoder the \(t_a\) clean projections at \(a\) and all of \(\theta_{a^+}\) dominates the information in \(C\). Conditional on these variables the later observations can be generated with fresh independent innovations. If there is no next level, set \(\lambda_{a^+}=0\) and give only the projections. On the relevant \(d\)-space the more informative predictor has covariance
\[
\lambda_a P+\lambda_{a^+}(I-P),
\]
where \(P\) projects onto the observed \(t_a\) directions at level \(a\). This follows by rotating all levels into a common coordinate system adapted to \(P\). In the \(P\) coordinates the later observation is redundant. The remaining coordinates see only the next level. Conditional expectation and the total covariance identity imply Loewner domination of the clean predictor by this matrix.

Consequently the clean score is at most \(\lambda_a\min(k,a)\) at every width. At \(d\) its trace is bounded by \(t_a\lambda_a+(a-t_a)\lambda_{a^+}\), strictly below \(a\lambda_a\). If \(C\) is empty its score is zero. Every mixed set therefore has a **uniform positive static deficit** of at least
\[
\delta=\min\{c,\ p_d\min_{a\in\mathcal J}(\lambda_a-\lambda_{a^+})\}>0.
\]

**Finite noise suffices.** Let \(\sigma_*\) be the smallest positive singular value over the finitely many row submatrices of all \(N_j\), taking \(\sigma_*=1\) if there are no such singular values. Conditional on \(C\), the remaining rotated rows \(W\) have covariance at least \(M^2\sigma_*^2 I\). Their nuisance is independent of \(C,Y\) and of the signal part. Each signal row has unconditional variance at most one by orthogonality, hence conditional variance at most one by Gaussianity. Each column of \(\operatorname{Cov}(Y,W\mid C)\) has Euclidean norm at most one by Cauchy–Schwarz applied along any unit response direction. Adding \(W\) increases the predictor covariance by the positive semidefinite matrix
\[
\operatorname{Cov}(Y,W\mid C)\operatorname{Cov}(W\mid C)^{-1}
\operatorname{Cov}(W,Y\mid C),
\]
of trace at most \(B/(M^2\sigma_*^2)\). The increase in every top-\(k\) sum is at most this trace. Take \(M^2>B/(\sigma_*^2\delta)\). All mixed sets have static value strictly below \(c\), so \(L=c\). The upper bound now proves equality for every forecast channel. In the one-block case no mixed set exists. \(\square\)

**Corollary (minimum scalar budget).** For a perfect preview the maximizing index at \(R=r\) can be taken as \(j=r\), since \(b_j\) increases while \(b_j/j\) decreases. Thus the sharp ratio is \(\mathbb E[R/b_R]\). If the uncapped width has at least two distinct values with positive mass and finite maximum \(d_0\), the uncapped sharp ratio is attainable exactly when \(B,D\ge d_0\). Indeed for an independent copy \(K'\), the denominator in the expression \(k/b_k=1/\mathbb E\min(1,K'/k)\) increases weakly after capping both widths, and strictly at \(k=d_0\) when the cap is smaller than \(d_0\). This necessity applies to the uncapped perfect-preview bound. A signal carrying no useful information already attains ratio one for any positive budget.

The construction permits strong correlations and poorly conditioned covariance. It does not model the typical regime of independent noisy measurements. The following separate result quantifies that distinction.

## 2. Independent repeated queries with integer budgets

Let \(Y_i\) be independent \(N(0,1)\) coordinates, \(1\le i\le D\). Each query of coordinate \(i\) returns \(Y_i\) plus fresh independent \(N(0,v)\) noise, \(v>0\). Spend exactly \(B\in\mathbb N_+\) queries, with integer counts \(n_i\ge0\). The response eigenvalues are \(f(n_i)=n_i/(v+n_i)\). Hence \(F_n(k)\) is the sum of the largest \(k\) such entries. Write \(A=\mathbb E\max_n F_n(K)\) and \(L=\max_n\mathbb E F_n(K)\). We now vary the prior over all positive widths. It suffices to consider \(1\le K\le N=\min(D,B)\).

Extend \(f\) by **linear interpolation of its integer values** and let \(h\) be the inverse of this interpolation on \([0,1)\). Set
\[
e(0)=0,\qquad e(i)=i f(B/i),\qquad c_i=e(i)-e(i-1),\quad i=1,\ldots,N.
\]
Balancing counts among the \(i\) active coordinates attains \(e(i)\), the optimal width-\(i\) score. The expression uses the interpolant because the optimal counts are floors and ceilings of \(B/i\). The perspective of a concave function is concave. Equivalently, the slopes computed below show directly that \(c_i\) decrease weakly and are positive.

**Theorem 2 (exact integer minimax ratio).** The worst prior satisfies
\[
\inf_{\mathcal L(K)}\frac{L}{A}=\alpha_{B,D,v},
\qquad
\sum_{i=1}^{N}h(\alpha_{B,D,v} c_i)=B.
\]
There is a unique solution in \((0,1]\). Across all budgets, dimensions and positive noise variances,
\[
\inf_{B,D,v,\mathcal L(K)}\frac{L}{A}
=s^2=0.6948165380537965\ldots,\qquad s\operatorname{atanh}s=1.
\]
Every finite instance has ratio strictly greater than this constant. The reciprocal sharp supremum \(A/L\) is \(1.4392288398906454\ldots\).

**Exact finite value.** Existence and uniqueness follow from strict increase, continuity, \(c_1=f(B)\), and \(h(c_1)=B\). Put \(x_i=h(\alpha c_i)\). There is a random integer vector \(n\) with total \(B\), coordinate means \(x_i\), and \(n_i\in\{\lfloor x_i\rfloor,\lceil x_i\rceil\}\). For example, choose a common uniform \(U\in[0,1)\) and take differences of the consecutive rounded partial sums \(\lfloor U+\sum_{\ell\le i}x_\ell\rfloor\). Pad by zeros if necessary. By interpolation \(\mathbb E f(n_i)=\alpha c_i\). At each width the top \(k\) sum is at least the sum on the first \(k\) coordinates, so this prior-independent randomized plan guarantees at least \(\alpha e(k)\) in expectation. For each prior its average is no larger than the best deterministic static value. Hence \(L\ge\alpha A\).

For equality choose positive slopes \(g_i\in\partial h(\alpha c_i)\), using the same one-sided derivative at every knot. Convexity of \(h\) yields \(g_1\ge\cdots\ge g_N>0\). Define a prior by its tails \(w_i=\Pr(K\ge i)=g_i/g_1\), with \(w_{N+1}=0\). For any integer allocation sort counts in decreasing order. By the subgradient inequality,
\[
\sum_{i=1}^N g_i\{f(n_i)-\alpha c_i\}
\le\sum_{i=1}^N\{h(f(n_i))-h(\alpha c_i)\}=0.
\]
The equality uses that at most \(B\) coordinates can have positive integer counts. Dividing by \(g_1\) gives \(\mathbb E F_n(K)\le\alpha A\), attaining the lower bound. This argument allows a prior with zero mass at some intermediate widths.

**Dimension-free lower bound with lattice correction.** For \(0<\alpha<1\) write \(T(z)=vz/(1-z)\), the inverse of the smooth response. With \(t=T(z)\) and \(\{t\}\) its fractional part, inverting a single line segment gives
\[
h(z)=t+\frac{\{t\}(1-\{t\})}{v+t}\le t+z,
\]
since \(\{t\}(1-\{t\})\le t\). Define \(a(y)\) to be the derivative of \(y f(1/y)\) for \(0<y<1\) away from knots. On \(1/(n+1)<y<1/n\),
\[
a(y)=\frac{n(n+1)}{(v+n)(v+n+1)}.
\]
This is precisely the average of \(q(y)=(1+vy)^{-2}\) on that interval, as the two primitives agree at both endpoints. Also \(c_i\) is the average of \(a\) on \(((i-1)/B,i/B)\). The function \(z\mapsto T(\alpha z)+\alpha z\) is convex and nonnegative. Apply Jensen first to the budget cells, extend the domain to \([0,1]\), then apply Jensen to the reciprocal-integer cells. This gives
\[
\begin{aligned}
\frac1B\sum_{i=1}^N h(\alpha c_i)
&\le\int_0^1\{T(\alpha q(y))+\alpha q(y)\}\,dy\\
&<\int_0^\infty T(\alpha q(y))\,dy\\
&=\int_1^\infty\frac{\alpha}{u^2-\alpha}\,du
=\sqrt{\alpha}\operatorname{atanh}\sqrt{\alpha}.
\end{aligned}
\]
For the strict inequality, the omitted tail \(\int_1^\infty T(\alpha q(y))\,dy\) exceeds \(\int_1^\infty v\alpha q(y)\,dy=\alpha/(1+v)\), exactly the bound on the integrated lattice correction \(\int_0^1\alpha q(y)\,dy\). Taking \(\alpha=s^2\) shows that the finite root exceeds \(s^2\).

**Sharpness.** Let \(B=D=m^2\) and \(v=m\) with positive integer \(m\to\infty\). For every fixed \(x>0\), \(c_{\lceil mx\rceil}\to(1+x)^{-2}\). Indeed, on the associated budget cell \(my\to x\), so \(\lfloor1/y\rfloor/m\to1/x\) uniformly there, and the explicit formula for \(a(y)\) applies. Since \(h\ge T\),
\[
\frac{1}{m^2}\sum_{i=1}^{m^2}h(\alpha c_i)
\ \ge\int_0^m
\frac{\alpha c_{\lceil mx\rceil}}{1-\alpha c_{\lceil mx\rceil}}\,dx.
\]
Extend the integrand by zero past \(m\). Fatou's lemma bounds the limit inferior by \(\sqrt{\alpha}\operatorname{atanh}\sqrt{\alpha}\), matching the upper bound for each fixed \(\alpha\in(0,1)\). For every \(\alpha>s^2\) below one the normalized sum is eventually greater than one. Monotonicity and the strict finite lower bound force \(\alpha_{m^2,m^2,m}\to s^2\). The prior from the finite proof realizes this limit. \(\square\)

**Interpretation.** Under symmetric independent repetition, even an arbitrarily large range of possible widths cannot make a perfect preview worth more than \(30.51835\%\) of the early design's explained variance. With arbitrary correlations the loss can approach one as the width range grows. This comparison concerns classes of models. It does not attribute an empirical difference between two particular datasets to correlation alone.

**Scope.** The second result extends immediately if all response eigenvalues are a common positive multiple of \(n/(n+v)\) and no per-coordinate cap below \(B\) is present. A finite-pool model of the form \(a n/(b+c n)\) qualifies for \(a,b,c>0\) and enough slots. It does not cover arbitrary finite-pool caps, heterogeneous variances, correlated groups, or nonlinear decision losses. A general forecast can never exceed the perfect-preview value, so this lower bound on \(L/A\) remains valid if the denominator is replaced by \(A_S\).
