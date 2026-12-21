# Weak observations on a fixed binary tree

For each reliability ε, multiply each column of the conditional-mean residual matrix by the square root of the probability of the corresponding observed pattern. The residual is the exact conditional mean minus the moment-matched Gaussian conditional mean. The squared Frobenius norm then equals the population excess squared error. The numerical prediction under independent symmetric flips is that p nonzero singular values scale as ε² and the other k − p as ε³ for a fixed tree in the weak signal limit. The corresponding squared-loss contributions scale as ε⁴ and ε⁶.

See the [forest calculation](CROWN-FOREST.md) and [numerical checks](../results/shift/prism-stable.csv). This describes the test target. The asymptotic diagnostic alone gives no error guarantee at a fixed signal strength.
