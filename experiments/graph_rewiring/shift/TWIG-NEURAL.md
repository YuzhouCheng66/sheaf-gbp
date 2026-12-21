# Residual mean GraphSAGE diagnostic

Fit [the same network](src/twigneural.py) separately on the original, random,
FoSR and task-aware graphs. At a fixed size and seed, the variants share
initial weights and minibatch order. Each vertex receives one scalar (zero
outside the sources), two role indicators and four trainable coordinates
initialized independently from a normal distribution with standard deviation
0.1. These coordinates distinguish symmetric vertices on a fixed graph. The
experiment tests generalization to new signals on that graph.

A shared bias-free linear map embeds the seven features into 16 channels.
Let \(P\) average neighbor states without self-loops, with zero rows for
isolated vertices. Each layer has its own parameters and updates

\[
H_{\ell+1}=H_\ell+
\tanh\!\left(H_\ell U_\ell+(P H_\ell)V_\ell+b_\ell\right).
\]

Initialize \(U_\ell=-0.5I\), \(V_\ell\) as 1.5 times a random orthogonal
matrix and \(b_\ell=0\). A shared scalar affine readout predicts all targets
in the supplied order. Depths are 7, 9 and 11 for the 30-, 62- and 126-node
trees and 8 for the road graphs. Each layer communicates 16 scalars per
directed edge. Use single-threaded CPU FP32, dense batched products through
140 nodes and sparse matrix multiplication above that threshold.

Run 160 AdamW steps at learning rate 0.005 and weight decay 0.0001, clipping
the global gradient norm at 1. Minimize MSE across examples and targets.
Each of ten passes permutes the 512 paired training rows in batches of 32.
Score all 256 validation rows at step zero and every 20 steps through 160.
Restore the earliest checkpoint with minimum validation MSE before predicting
the 2,048 test rows in batches of 32. A nonfinite loss, gradient norm or
prediction raises an error.

For \(n\) vertices and depth \(L\), the trainable parameter count is
\(4n+129+528L\). Parameter storage counts four bytes per parameter, excluding
graph data, activations and optimizer state. Fit time includes initialization,
training, validation and checkpoint restoration. Test inference is timed
separately by the caller.
