# Width information for arbitrary linear Gaussian probes

The sharp dimension-free ratio is \(1.43922883989\ldots\) even for heterogeneous covariance spectra. **At every fixed budget and dimension, the worst covariance can be taken isotropic.** This finite extremal statement uses a single crossing in the cost of protecting individual prefix increments. A separate block construction gives the exact worst width law for any specified spectrum.

## Setting

Let \(X\in\mathbb R^D\) have a known covariance \(\Sigma\) with positive eigenvalues \(\lambda_1\ge\cdots\ge\lambda_r>0\). Take \(B\ge1\) nonadaptive scalar measurements \(AX+\epsilon\), with every row of \(A\) of Euclidean norm one and \(\epsilon\) independent, centered, with covariance \(v I_B\), \(v>0\). For each realized positive integer width \(K\), an affine encoder sends \(K\) real numbers and an affine decoder estimates \(X\) in squared Euclidean loss. Width is independent of the data and noise. We compare the gain over a constant predictor when \(K\) is known before selecting \(A\) with the gain when only its law is known. Both sides learn \(K\) before encoding. Write \(A_{\rm early}\) and \(L\) for the two expected gains. The proofs use second moments. Gaussianity is sufficient and is unnecessary for affine policies.

Set \(N=\min(B,r)\), \(a_i=v/\lambda_i\), and
\[
q_i(h)=\frac1{a_i}-\frac1{a_i+h}=\frac{h}{a_i(a_i+h)}.
\]
Throughout the proof gains are divided by \(v\), which cancels in their ratio. The early score at each width is \(e(k)\), so \(A_{\rm early}/v=\mathbb E e(K)\).

## 1. Reduction to ordered energy allocation

One may take the eigenvectors of \(A^\top A\) along those of \(\Sigma\), with energies \(h_1\ge\cdots\ge h_N\ge0\) satisfying \(\sum h_i=B\). The same alignment maximizes the explained variance at every width for fixed probe singular values. For these designs
\[
F_h(k)=\sum_{i=1}^{\min(k,N)}q_i(h_i),
\qquad
L/v=\max_h\sum_{i=1}^N\Pr(K\ge i)q_i(h_i).
\]

Here are the details of the reduction. For positive definite \(\Sigma\), the error covariance of the unrestricted affine predictor is \((\Sigma^{-1}+A^\top A/v)^{-1}\). If the measurement information matrix has descending eigenvalues \(h_i\), the opposite-order sums in Lidskii's eigenvalue inequalities are majorized by the eigenvalues of \(\Sigma^{-1}+A^\top A/v\). Applying the convex function \(x\mapsto 1/x\) bounds the inverse trace below by \(\sum_i(\lambda_i^{-1}+h_i/v)^{-1}\), attained by the stated alignment.

For a width-\(k\) encoder project the \(B\) measurements onto an orthonormal basis of its row space, with basis matrix \(Q\) having at most \(k\) columns. This preserves every output available to that encoder. The projected noise covariance remains \(vI\), and the projected information matrix is \(A^\top QQ^\top A\preceq A^\top A\), with rank at most \(k\). Its ordered eigenvalues are bounded coordinatewise by \(h_i\). Apply the unrestricted trace bound to the projected system. Because \(q_i\) is increasing, the resulting upper bound is \(\sum_{i\le\min(k,N)}q_i(h_i)\). Aligned measurements attain it by projecting onto the first left singular directions. A singular \(\Sigma\) follows by continuity for each fixed encoder, or by dropping null directions and reallocating wasted energy to the leading mode.

Conversely, any nonnegative ordered energies summing to \(B\), padded by zeros to length \(B\), majorize \(B\) ones. The real Schur–Horn theorem gives a positive semidefinite \(AA^\top\) with this spectrum and all diagonal entries one. Its right singular vectors may be selected freely in constructing \(A\). Thus the required unit row norms are feasible, including at rank less than \(B\).

When constructing lower bounds it is safe to start with arbitrary nonnegative energies. Swapping an inverted pair \(h_i<h_j\) for \(i<j\) improves or preserves every prefix sum. For prefixes containing both this follows from \(q_i'(h)=1/(a_i+h)^2\ge q_j'(h)\). For a prefix containing only \(i\) it follows by monotonicity.

## 2. Early increments

For width \(k\le N\), the optimum uses \(h_i=(T-a_i)_+\) on \(i\le k\), with \(T\) chosen so these energies sum to \(B\). This follows from the displayed derivatives. Write
\[
S_i=B+\sum_{j=1}^i a_j,\quad S_0=B,\quad
U_i=S_{i-1}-(i-1)a_i=B-\sum_{j<i}(a_i-a_j).
\]
The sequence \(U_i\) is nonincreasing because \(U_{i+1}-U_i=-i(a_{i+1}-a_i)\). Let \(m\) be the last index at most \(N\) with \(U_i>0\). The first \(i\) coordinates are active at width \(i\le m\), since \(S_i/i>a_i\). Subsequent widths have the same optimal value as \(m\). Set \(e(0)=0\). For \(i=1,\ldots,m\),
\[
e(i)=\sum_{j\le i}\frac{1}{a_j}-\frac{i^2}{S_i},
\quad c_i=e(i)-e(i-1),
\quad
r_i=a_i c_i=\frac{U_i^2}{S_{i-1}S_i}
 =\frac{1}{(1+(i-1)t_i)(1+i t_i)},\quad t_i=\frac{a_i}{U_i}.
\]
The expression for \(c_i\) follows by bringing \(1/a_i-i^2/S_i+(i-1)^2/S_{i-1}\) to a common denominator. In particular \(0<r_i<1\), and \(t_i\) is nondecreasing.

## 3. Isotropy is extremal at fixed dimension

Define for \(0<\alpha<1\)
\[
f_i(t;\alpha)=
\frac{\alpha t}{(1+(i-1)t)(1+i t)-\alpha},\qquad
G_N(\alpha)=\sup_{t>0}\sum_{i=1}^{N} f_i(t;\alpha).
\]

**Theorem.** For \(N=1\) set \(\alpha_1=1\). For \(N\ge2\) there is a unique \(\alpha_N\in(0,1)\) with \(G_N(\alpha_N)=1\). The exact infimum of \(L/A_{\rm early}\) over all covariance spectra of rank \(r\) and all laws on positive widths is \(\alpha_N\), attained at equal positive eigenvalues. Moreover, for **each** covariance there is one deterministic design independent of the width law whose gain at **every** width is at least \(\alpha_N e(k)\) in normalized units.

**Proof of the guarantee.** Allocate enough energy to pay for fraction \(\alpha\) of each early increment separately. The required energies are
\[
x_i=q_i^{-1}(\alpha c_i)
=\frac{a_i\alpha r_i}{1-\alpha r_i}
=U_i f_i(t_i;\alpha),\qquad 1\le i\le m.
\]
Since \(U_i\le B\), the total divided by \(B\) is at most \(\sum_{i\le m} f_i(t_i;\alpha)\). The decisive simplification is that this last sum cannot exceed its largest value at a **common** \(t\). Indeed, the sign of \(\partial_t f_i\) is the sign of
\[
1-\alpha-i(i-1)t^2.
\]
The peaks \(b_i=\sqrt{(1-\alpha)/(i(i-1))}\) decrease in \(i\), with \(b_1=+\infty\). The arguments \(t_i\) increase weakly. Let \(j\) be the last index with \(t_j\le b_j\). If \(j=m\), take \(t=t_m\). Otherwise choose
\[
\max(t_j,b_{j+1})\ \le\ t\ \le\ \min(t_{j+1},b_j).
\]
The interval is nonempty by the ordering and the crossing. Then \(t_i\le t\le b_i\) for \(i\le j\), while \(t_i\ge t\ge b_i\) for \(i>j\). Hence \(f_i(t_i;\alpha)\le f_i(t;\alpha)\) term by term. Adding any missing indices through \(N\) only increases the bound. Consequently
\[
\sum_i x_i\le B G_N(\alpha).
\]
At \(\alpha=\alpha_N\), pad by zeros, sort the energies as in Section 1, and spend any remaining energy on the leading coordinate. This yields the simultaneous guarantee. For \(k>m\) use saturation of \(e(k)\). For \(N=1\) the same one-coordinate design is optimal for every width.

**Existence and sharpness.** Each sum in \(G_N\) extends continuously to the compactified \(t\)-interval \([0,\infty]\) with endpoint values \(0\) and \(\alpha\), uniformly on compact subintervals of \(0<\alpha<1\). The maximum is continuous and strictly increasing in \(\alpha\), since the maximizing \(t\) is positive and all positive summands increase. It tends to zero as \(\alpha\downarrow0\), for example by the bound \(f_i(t;\alpha)\le\alpha/(2i-1)\). As \(\alpha\uparrow1\) the first summand at a fixed positive \(t\) tends to one and the second stays positive. Thus the stated root exists for \(N\ge2\). At the root both endpoint values are below one, so a maximizing \(t_*\) lies strictly inside the interval.

Take all positive eigenvalues equal to \(v/(Bt_*)\), so \(a_i=a=Bt_*\), \(U_i=B\), and \(t_i=t_*\). Now \(x_i=B f_i(t_*;\alpha_N)\) sum exactly to \(B\) and decrease with \(i\). Every prefix attains equality. Choose the width law on \(1,\ldots,N\) with tails
\[
w_i=\Pr(K\ge i)=\frac{(a+x_i)^2}{(a+x_1)^2},\qquad w_{N+1}=0.
\]
These are nonincreasing with \(w_1=1\). The weighted derivatives \(w_i q_i'(x_i)\) are constant, so concavity makes \(x\) optimal among static plans. This proves \(L=\alpha_N A_{\rm early}\) and gives a finite extremizer. The extremal scale is chosen freely here. A fixed trace or a fixed noise-to-signal normalization may preclude that scale. \(\square\)

## 4. Sharp universal constant

Let \(s\in(0,1)\) solve \(s\operatorname{atanh}(s)=1\). Then
\[
\alpha_N>s^2=0.6948165380537965\ldots,\qquad
\lim_{N\to\infty}\alpha_N=s^2,\qquad
\sup \frac{A_{\rm early}}{L}=\frac{1}{s^2}=1.4392288398906454\ldots.
\]

For a common \(t>0\), the number \(r_i=1/[(1+(i-1)t)(1+i t)]\) is the average of \((1+y)^{-2}\) on \([(i-1)t,it]\). Jensen for the convex function \(z\mapsto\alpha z/(1-\alpha z)\) gives
\[
\sum_{i=1}^{N} f_i(t;\alpha)
\le \int_0^{Nt}\frac{\alpha}{(1+y)^2-\alpha}\,dy
< \sqrt{\alpha}\operatorname{atanh}\sqrt{\alpha}.
\]
At \(\alpha=s^2\), compactness and the endpoint values make the strict inequality uniform over \(t\) for fixed \(N\). Conversely choose \(t=N^{-1/2}\). The same sum bounds below the right-endpoint Riemann sum for the displayed decreasing integrand over \([0,\sqrt N]\). Its absolute error there is at most \(t\alpha/(1-\alpha)\), and the tail vanishes. Thus \(G_N(\alpha)\to\sqrt{\alpha}\operatorname{atanh}\sqrt{\alpha}\) for each \(0<\alpha<1\). Monotonicity in \(\alpha\) establishes the root limit. The finite worst priors and spectra in Section 3 attain the limiting sharpness along a sequence. A partial forecast cannot outperform a perfect preview, so it obeys the same universal bound.

## 5. Exact value and worst prior for a prescribed covariance

The preceding coordinate-by-coordinate construction suffices for the universal bound. A given heterogeneous spectrum can benefit from spending extra energy on early coordinates and using the resulting surplus to meet later prefix requirements. The following finite construction accounts for that possibility.

For \(0<\alpha\le1\), let \(H(\alpha)\) be the minimum energy needed to satisfy
\[
\sum_{i=1}^k q_i(h_i)\ge\alpha e(k),\qquad 1\le k\le m.
\]
Only \(m\) coordinates are needed, as the early optimum saturates there. Starting at \(\ell=1\), for each \(j\in[\ell,m]\) find the unique \(T_{\ell j}>a_\ell\) such that
\[
\sum_{i=\ell}^{j}(1/a_i-1/T_{\ell j})_+
=\alpha\big(e(j)-e(\ell-1)\big).
\]
The left side is continuous and strictly increasing for \(T>a_\ell\), with limiting value larger than the target since \(c_i<1/a_i\). Take the largest \(j\) maximizing \(T_{\ell j}\). On this entire block set \(T_i=T_{\ell j}\), \(h_i=(T_i-a_i)_+\). Repeat from \(j+1\) until reaching \(m\).

Every prefix meets its target, with equality at block ends. The levels decrease weakly across blocks. Indeed the current level meets every longer prefix starting at the same \(\ell\), and subtracting the exact contribution of its completed block leaves a feasible level for every prefix of the suffix. Thus \(h_i\) decrease weakly. Define \(w_i=T_i^2/T_1^2\) through \(m\), then zero. The resulting width prior has mass only at block ends. For \(h_i>0\) the derivative \(w_i q_i'(h_i)=1/T_1^2\), and for \(h_i=0\) the derivative is at most this value. Concavity implies that for any candidate energies \(z_i\ge0\),
\[
\sum_i w_i(q_i(z_i)-q_i(h_i))
\le T_1^{-2}\sum_i (z_i-h_i).
\]
The left side is nonnegative for any design meeting the prefix constraints, because the constructed plan is exact at every width receiving prior mass. This proves \(H(\alpha)=\sum_i h_i\).

Set \(H(0)=0\). The value is convex by mixing feasible energies and applying concavity of each prefix objective. It is finite on a neighborhood to the right of one since all \(a_i c_i<1\), and tends to zero at zero by the explicit separate-coordinate construction. It is strictly increasing on \((0,1]\) by the displayed inequality applied to a larger target fraction. Also \(H(1)\ge B\) by the first prefix. Therefore the root \(H(\alpha_\Sigma)=B\) exists and is unique. At that root the block allocation protects every width by fraction \(\alpha_\Sigma\), while the constructed prior makes its static value optimal and exact on its support. Consequently
\[
\inf_{\mathcal L(K)}L/A_{\rm early}=\alpha_\Sigma\ge\alpha_N.
\]
In particular this is a deterministic robust design and a matching worst prior, with no prior over widths needed for the design itself.

## Scope

Unit-norm probes may be arbitrary real linear combinations of the entire input. The guarantee depends on this freedom, on common independent noise variance, on reconstruction of the input itself, and on population affine squared error. Restricting probes to a dictionary or to local graph neighborhoods, using a separate target with noncommuting covariance structure, pricing finite bits, and fitting from data change the feasible problem. The bound does not extend to those settings by this proof. The constant is the reciprocal of \(s^2\), which is slightly **larger** than \(1.4392\) if read as an exact decimal upper bound.
