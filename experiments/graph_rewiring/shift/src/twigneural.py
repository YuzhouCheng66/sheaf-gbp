"""Fixed-graph regression with residual mean GraphSAGE, in CPU float32."""

import math
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


WIDTH = 16
BATCH = 32
STEPS = 160


def _matrix(values, cols, name):
    a = np.ascontiguousarray(values, dtype=np.float32)
    if a.ndim != 2 or a.shape[1] != cols or not np.isfinite(a).all():
        raise ValueError(f"{name} must be a finite matrix with {cols} columns")
    return torch.from_numpy(a)


class _GraphSAGE(nn.Module):
    def __init__(self, A, S, T, depth):
        super().__init__()
        n = len(A)
        adj = _matrix(A, n, "A")
        if (not torch.equal(adj, adj.T) or adj.diagonal().any()
                or ((adj != 0) & (adj != 1)).any()):
            raise ValueError("Expected a binary undirected graph without self edges")
        s, t = (torch.from_numpy(np.array(ids, dtype=np.int64, copy=True)) for ids in (S, T))
        ids = torch.cat((s, t))
        if (ids.ndim != 1 or not len(s) or not len(t) or ids.min() < 0
                or ids.max() >= n or ids.unique().numel() != len(ids)):
            raise ValueError("Expected nonempty disjoint sets of valid source and target IDs")
        self.register_buffer("s", s, persistent=False)
        self.register_buffer("t", t, persistent=False)
        roles = adj.new_zeros((n, 2))
        roles[s, 0] = 1
        roles[t, 1] = 1
        self.register_buffer("roles", roles, persistent=False)
        p = adj / adj.sum(1, keepdim=True).clamp_min(1)
        self.register_buffer("p", p if n <= 140 else p.to_sparse().coalesce(),
                             persistent=False)

        self.embedding = nn.Parameter(0.1 * torch.randn(n, 4))
        self.encode = nn.Linear(7, WIDTH, bias=False)
        self.layers = nn.ModuleList(nn.Linear(2 * WIDTH, WIDTH) for _ in range(depth))
        self.read = nn.Linear(WIDTH, 1)
        # Initially retain half the self signal near zero and mix all neighbor
        # channels at equal gain. Both blocks are fully trainable thereafter.
        with torch.no_grad():
            for layer in self.layers:
                layer.weight[:, :WIDTH].copy_(-0.5 * torch.eye(WIDTH))
                nn.init.orthogonal_(layer.weight[:, WIDTH:], gain=1.5)
                nn.init.zeros_(layer.bias)

    def forward(self, x):
        b, n = len(x), len(self.roles)
        signal = x.new_zeros((b, n, 1))
        signal[:, self.s, 0] = x
        fixed = torch.cat((self.roles, self.embedding), dim=1)
        h = torch.cat((signal, fixed.expand(b, -1, -1)), dim=2)
        # In sparse mode keep nodes first, so one sparse product handles
        # all batch elements and channels without per-layer transposes.
        if self.p.is_sparse:
            h = h.transpose(0, 1).contiguous()
        h = self.encode(h)
        for layer in self.layers:
            if self.p.is_sparse:
                mean = torch.sparse.mm(self.p, h.flatten(1)).view_as(h)
            else:
                mean = self.p @ h
            h = h + torch.tanh(layer(torch.cat((h, mean), dim=2)))
        if self.p.is_sparse:
            h = h.transpose(0, 1)
        return self.read(h[:, self.t]).squeeze(-1)


@torch.inference_mode()
def _predict(net, x):
    if not len(x):
        return x.new_empty((0, len(net.t)))
    out = torch.cat([net(part) for part in x.split(BATCH)])
    if not torch.isfinite(out).all():
        raise FloatingPointError("Nonfinite GraphSAGE predictions")
    return out


def fit(A, S, T, X, Y, V, W, Z, seed, depth):
    """Return test predictions, fit metrics and a predictor for further source rows."""
    torch.set_num_threads(1)
    start = perf_counter()
    x, y = _matrix(X, len(S), "X"), _matrix(Y, len(T), "Y")
    v, w = _matrix(V, len(S), "V"), _matrix(W, len(T), "W")
    if not len(x) or len(x) != len(y) or not len(v) or len(v) != len(w):
        raise ValueError("Training and validation each need nonempty paired rows")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(seed))
        net = _GraphSAGE(A, S, T, depth).float()
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.0001)
    generator = torch.Generator().manual_seed(int(seed))
    epochs = math.ceil(STEPS * BATCH / len(x))
    order = torch.cat([torch.randperm(len(x), generator=generator) for _ in range(epochs)])
    batches = order[:STEPS * BATCH].view(STEPS, BATCH)
    best = math.inf
    for step in range(STEPS + 1):
        if step:
            idx = batches[step - 1]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(net(x[idx]), y[idx])
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite training loss at step {step}")
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
        if step % 20 == 0:
            net.eval()
            valid = F.mse_loss(_predict(net, v), w).item()
            if not math.isfinite(valid):
                raise FloatingPointError(f"Nonfinite validation loss at step {step}")
            if valid < best:
                best, best_step = valid, step
                checkpoint = {k: val.detach().clone() for k, val in net.state_dict().items()}
            net.train()

    net.load_state_dict(checkpoint)
    net.eval()
    params = sum(p.numel() for p in net.parameters())
    metrics = dict(params=params, fit_s=perf_counter() - start, best_step=best_step,
                   valid=best, bytes=4 * params, width=WIDTH)

    def forward(B):
        return _predict(net, _matrix(B, len(net.s), "B")).numpy()

    return forward(Z), metrics, forward
