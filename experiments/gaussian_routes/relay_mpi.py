"""Seven-process Gaussian posterior benchmark on a missing-matching network.

Request two separate hosts with four MPI slots per host, then launch seven
ranks. Set BLAS and OpenMP thread counts to one. Only rank 0 writes output:
    mpiexec -np 7 --hostfile "$PBS_NODEFILE" --bind-to none python3 -Bu relay_mpi.py

Logical roles are root 0, relays 1..3 and leaves 4..6. Only root and leaves
have precision increments. Every rank has a private natural vector and needs
the complete posterior. Every link joins a relay to the root or to a leaf
other than its own. Hardware placement is measured and recorded by role group.

Tree sends only active subtree precisions. Rotating uses the six optimal trees
in a balanced public cycle, coalescing frames for each directed edge and phase.
Coded sends a linear combination for each pair of precision coordinates.
Its precision columns at relays 1, 2, 3 are (1,0), (0,1), (1,1). The final
unpaired coordinate, if any, uses the first two relays. Coded_batch additionally
pairs across frame boundaries when that removes tails. Natural vectors and
broadcasts use the same fixed tree in both coded methods.

This measures application data, not MPI-internal bytes. MPI Allreduce is an
unrestricted collective reference, not a provable latency lower bound.
"""
from collections import Counter
import json
from pathlib import Path
import struct
from time import perf_counter_ns

from mpi4py import MPI
import numpy as np


WORLD = MPI.COMM_WORLD
SEED = 937113
REPEATS = 25
WARMUP = 3
HEADER = struct.Struct("!BBBBIII")  # src, dst, phase, bits, B, h entries, K entries
ROUTES = (6, 1, 5, 2, 3, 4)
FLOAT = np.dtype(np.float64)


def placements():
    """Do not assume a particular MPI rank order or persist host names."""
    names = WORLD.allgather(MPI.Get_processor_name())
    group = {}
    for rank, name in enumerate(names):
        group.setdefault(name, []).append(rank)
    if sorted(map(len, group.values())) != [3, 4]:
        raise RuntimeError("Run seven ranks across exactly two physical hosts (4 + 3)")
    small, big = sorted(group.values(), key=len)
    # maps[role] gives the MPI rank. The first placement puts every allowed
    # edge across hosts. The second keeps root-to-relay traffic on one host.
    return {
        "root_leaves": ([big[0]] + small + big[1:], [0, 1, 1, 1, 0, 0, 0]),
        "root_relays": (big + small, [0, 0, 0, 0, 1, 1, 1]),
    }


class Packet:
    """One persistent buffer per directed link and phase, including a real header."""
    def __init__(self, src, dst, phase, B, r, nh, nk, frames, sending, ranks):
        self.src, self.dst, self.phase = src, dst, phase
        self.peer = ranks[dst if sending else src]
        self.frames = frames
        self.sending = sending
        self.buf = np.empty(HEADER.size + FLOAT.itemsize * (nh + nk), dtype=np.uint8)
        self.fields = (src, dst, phase, 64, B, nh, nk)
        if sending:
            HEADER.pack_into(self.buf, 0, *self.fields)
        else:
            self.buf[:HEADER.size] = 0
        self.payload = self.buf[HEADER.size:].view(FLOAT)
        self.h = self.payload[:nh].reshape(-1, r)
        self.k = self.payload[nh:]

    def post(self):
        tag = 100 + self.phase
        if self.sending:
            return WORLD.Isend([self.buf, MPI.BYTE], dest=self.peer, tag=tag)
        return WORLD.Irecv([self.buf, MPI.BYTE], source=self.peer, tag=tag)

    def record(self):
        # Both endpoints read the actual buffer after the validation exchange.
        fields = HEADER.unpack_from(self.buf)
        if fields != self.fields:
            raise RuntimeError("incorrect or absent packet header")
        return (*fields, self.buf.nbytes)


def wait(packets):
    MPI.Request.Waitall([p.post() for p in packets])


def selector(indices, length):
    if len(indices) == length:
        return slice(None)
    return indices


class Plan:
    """Only this process's private vector and its incident buffers are stored."""
    def __init__(self, tag, r, B, x, ranks):
        self.role = role = ranks.index(WORLD.rank)
        self.coded = tag in ("coded", "coded_batch")
        self.r, self.B = r, B
        self.t = t = r * (r + 1) // 2
        self.x = x
        self.total = np.empty_like(x)
        self.h, self.k = self.split(x)
        self.out_h, self.out_k = self.split(self.total)
        self.io = {p: [] for p in range(1, 5)}
        self.slabs = 1 if tag == "coded_batch" else B
        self.pairs, odd = divmod(B * t // self.slabs, 2)
        self.main = main = self.slabs * self.pairs
        self.tail = tail = self.slabs * odd
        self.width = 2 * self.pairs
        # The fixed assignment is [1, 0, 1] in zero-based relay indices.
        # A bit mask chooses the clockwise or counterclockwise relay per leaf.
        # Excluding masks 0 and 7 gives all and only the two-hub assignments.
        mask = np.resize(np.array(ROUTES if tag == "rotating" else ROUTES[:1]), B)
        routes = np.column_stack([(i + 1 + ((mask >> i) & 1)) % 3 for i in range(3)])
        active = [np.flatnonzero((routes == j).any(axis=1)) for j in range(3)]
        if sum(map(len, active)) != 2 * B:
            raise ArithmeticError("each frame must use exactly two relay hubs")

        def link(src, dst, phase, nh, nk, frames=slice(None)):
            if role in (src, dst):
                p = Packet(src, dst, phase, B, r, nh, nk, frames, role == src, ranks)
                self.io[phase].append(p)
                return p
            return None

        for j in range(3):
            for i in range(3):
                if i == j:
                    continue
                frames = np.flatnonzero(routes[:, i] == j)
                count = len(frames)
                idx = selector(frames, B)
                # For a tail scalar, leaf 0 uses relay 1, leaves 1,2 use 0.
                nc = (main + (tail if j == int(i == 0) else 0)
                      if self.coded else count * t)
                if count or nc:
                    p = link(4 + i, 1 + j, 1, count * r, nc, idx)
                    if p is not None and not self.coded:
                        slots = np.searchsorted(active[j], frames)
                        p.slots = selector(slots, len(active[j]))
                if count:
                    link(1 + j, 4 + i, 4, count * r, count * t, idx)
            nc = (main + (tail if j < 2 else 0)
                  if self.coded else len(active[j]) * t)
            link(1 + j, 0, 2, B * r, nc, selector(active[j], B))
            link(0, 1 + j, 3, B * r, B * t)

        if role == 0:
            self.step = self.root
        elif role <= 3:
            self.step = self.relay
        else:
            self.step = self.leaf

    def split(self, values):
        return values[:self.B * self.r].reshape(self.B, self.r), values[self.B * self.r:].reshape(self.B, self.t)

    def encode(self, p):
        # Leaf 0 sends b-a to relay 1 and a to relay 2. Leaf 1 sends a-b
        # to relay 0 and b to relay 2. Leaf 2 sends a and b separately.
        i, j = self.role - 4, p.dst - 1
        X = self.k.reshape(self.slabs, -1)
        a, b = X[:, :self.width:2], X[:, 1:self.width:2]
        target = p.k[:self.main].reshape(self.slabs, self.pairs)
        if i == 2:
            target[:] = a if j == 0 else b
        elif j == 2:
            target[:] = a if i == 0 else b
        elif i == 0:
            np.subtract(b, a, out=target)
        else:
            np.subtract(a, b, out=target)
        if len(p.k) > self.main:
            p.k[self.main:] = X[:, -1]

    def leaf(self):
        # Prepost the replies. Keep all sends and receives alive to completion.
        replies = self.io[4]
        pending = [p.post() for p in replies]
        for p in self.io[1]:
            if len(p.h):
                p.h[:] = self.h[p.frames]
            if self.coded:
                self.encode(p)
            else:
                p.k.reshape(-1, self.t)[:] = self.k[p.frames]
            pending.append(p.post())
        MPI.Request.Waitall(pending)
        if len(replies) == 1:
            return replies[0].payload
        for p in replies:
            self.out_h[p.frames] = p.h
            self.out_k[p.frames] = p.k.reshape(-1, self.t)
        return self.total

    def relay(self):
        back = self.io[3][0]
        receive = back.post()
        # Non-hubs can have no incoming leaf data in a fixed tree.
        if self.io[1]:
            wait(self.io[1])
        up = self.io[2][0]
        up.h[:] = self.h
        up.k.fill(0.)
        for p in self.io[1]:
            if len(p.h):
                up.h[p.frames] += p.h
            if self.coded:
                up.k[:len(p.k)] += p.k
            else:
                up.k.reshape(-1, self.t)[p.slots] += p.k.reshape(-1, self.t)
        MPI.Request.Waitall([up.post(), receive])
        if self.io[4]:
            h, k = self.split(back.payload)
            for p in self.io[4]:
                if len(p.h) == self.B:
                    p.payload[:] = back.payload
                else:
                    p.h[:] = h[p.frames]
                    p.k.reshape(-1, self.t)[:] = k[p.frames]
            wait(self.io[4])
        return back.payload

    def root(self):
        wait(self.io[2])
        self.total[:] = self.x
        for p in self.io[2]:
            self.out_h += p.h
            if not self.coded:
                if len(p.k):
                    self.out_k[p.frames] += p.k.reshape(-1, self.t)
                continue
            # Synthesize only from packets received from the three relays.
            j = p.src - 1
            A = self.out_k.reshape(self.slabs, -1)
            coeff = p.k[:self.main].reshape(self.slabs, self.pairs)
            if j != 1:
                A[:, :self.width:2] += coeff
            if j != 0:
                A[:, 1:self.width:2] += coeff
            if len(p.k) > self.main:
                A[:, -1] += p.k[self.main:]
        for p in self.io[3]:
            p.payload[:] = self.total
        wait(self.io[3])
        return self.total

    def records(self):
        tx, rx = [], []
        for packets in self.io.values():
            for p in packets:
                (tx if p.sending else rx).append(p.record())
        return tx, rx


def traffic(plan, hosts):
    records = WORLD.allgather(plan.records())
    tx = sorted(a for sent, _ in records for a in sent)
    rx = sorted(a for _, received in records for a in received)
    if tx != rx:
        raise RuntimeError("packet logs at senders and receivers disagree")
    edge, arc, remote = Counter(), Counter(), Counter()
    phases = Counter()
    nh = nk = 0
    for src, dst, phase, width, B, h, k, size in tx:
        i, j = sorted((src, dst))
        if not (i == 0 and 1 <= j <= 3 or 1 <= i <= 3 < j <= 6 and j - 3 != i):
            raise RuntimeError("nonphysical route")
        if size != HEADER.size + FLOAT.itemsize * (h + k) or width != 64 or B != plan.B:
            raise RuntimeError("invalid byte count")
        edge[f"{i}-{j}"] += size
        arc[f"{src}->{dst}"] += size
        phases[phase] += size
        if hosts[src] != hosts[dst]:
            remote[f"{hosts[src]}->{hosts[dst]}"] += size
        nh += h
        nk += k
    expected_k = 11 * plan.B * plan.t
    if plan.coded:
        expected_k = 10 * plan.B * plan.t + plan.main + plan.tail
    if nh != 12 * plan.B * plan.r or nk != expected_k:
        raise ArithmeticError("traffic disagrees with predicted dimensions")
    return dict(packets=len(tx), natural_scalars=nh, precision_scalars=nk,
                payload_bytes=(nh + nk) * FLOAT.itemsize, header_bytes=len(tx) * HEADER.size,
                application_bytes=sum(edge.values()), physical_link_bytes=dict(edge),
                peak_bidirectional_link_bytes=max(edge.values()), peak_directed_link_bytes=max(arc.values()),
                interhost_bytes=sum(remote.values()), interhost_direction_bytes=dict(remote),
                phase_bytes=dict(phases), packet_trace=tx)


def statistics(arr):
    return dict(p50_us=float(np.median(arr)), p95_us=float(np.percentile(arr, 95)),
                trials_us=arr.tolist())


def run(r, B, layout, ranks, hosts):
    role = ranks.index(WORLD.rank)
    t = r * (r + 1) // 2
    seed = SEED + 100000 * r + 10 * B
    rng = np.random.default_rng(seed + role)
    h = rng.normal(size=(B, r))
    ii, jj = np.triu_indices(r)
    if role == 0 or role >= 4:
        G = rng.normal(size=(B, r, r))
        delta = .25 * np.eye(r) + (G @ G.swapaxes(1, 2)) / r
        k = delta[:, ii, jj]
        del G, delta
    else:
        k = np.zeros((B, t))
    x = np.concatenate((h.ravel(), k.ravel()))
    z = np.empty_like(x)
    diag = np.arange(r)

    def posterior(y):
        M = np.empty((B, r, r))
        M[:, ii, jj] = M[:, jj, ii] = y[B * r:].reshape(B, t)
        M[:, diag, diag] += 1.
        C = np.linalg.inv(M)
        return np.einsum("bij,bj->bi", C, y[:B * r].reshape(B, r)), C

    def collective():
        WORLD.Allreduce(x, z, op=MPI.SUM)
        return z

    tags = ["tree", "rotating", "coded"]
    if t % 2 and B > 1:
        tags.append("coded_batch")
    plans = {tag: Plan(tag, r, B, x, ranks) for tag in tags}
    methods = {tag: plan.step for tag, plan in plans.items()}
    methods["allreduce"] = collective
    keys = list(methods)
    # Independent validation only. No gathered input or summed reference is
    # available to the inference code. Release the reference before timing.
    supplied = WORLD.gather(x, root=0)
    truth = np.sum(supplied, axis=0) if WORLD.rank == 0 else np.empty_like(x)
    del supplied
    WORLD.Bcast(truth, root=0)
    ref_mean, ref_cov = posterior(truth)
    errors, counts = {}, {}
    for key, step in methods.items():
        result = step()
        mu, cov = posterior(result)
        local_error = np.array([np.max(np.abs(result - truth)),
                                np.max(np.abs(mu - ref_mean)), np.max(np.abs(cov - ref_cov))])
        worst = np.empty(3)
        WORLD.Allreduce(local_error, worst, op=MPI.MAX)
        if not np.isfinite(worst).all() or worst.max() > 1e-9:
            raise ArithmeticError(f"{key} failed reference check: {worst}")
        errors[key] = dict(zip(("aggregate", "mean", "covariance"), worst.tolist()))
        if key in plans:
            counts[key] = traffic(plans[key], hosts)
    del truth, ref_mean, ref_cov, result, mu, cov

    # The same role-local inputs and publicly compiled schedules are reused.
    # Suppress one-off library initialization before the paired timing design.
    for step in methods.values():
        for _ in range(WARMUP):
            posterior(step())
    order = np.random.default_rng(seed + 991)
    elapsed = np.empty((2, len(keys), REPEATS))
    for trial in range(REPEATS):
        for end in order.permutation(2):
            for idx in order.permutation(len(keys)):
                step = methods[keys[idx]]
                WORLD.Barrier()
                start = perf_counter_ns()
                values = step()
                if end:
                    posterior(values)
                elapsed[end, idx, trial] = (perf_counter_ns() - start) / 1000.
    maximum = np.empty_like(elapsed)
    WORLD.Reduce(elapsed, maximum, op=MPI.MAX, root=0)
    if WORLD.rank != 0:
        return None
    out = dict(rank=r, batch=B, layout=layout, seed=seed, traffic=counts, max_abs=errors)
    for end, field in enumerate(("messages", "posterior")):
        out[field] = {key: statistics(maximum[end, idx]) for idx, key in enumerate(keys)}
    return out


def main():
    maps = placements()
    runs = []
    for r in (3, 6, 16):
        for batch in (1, 64, 512, 2048):
            for label, (ranks, hosts) in maps.items():
                row = run(r, batch, label, ranks, hosts)
                if WORLD.rank == 0:
                    runs.append(row)
                    print(r, batch, label, max(max(e.values()) for e in row["max_abs"].values()),
                          flush=True)
    if WORLD.rank == 0:
        report = dict(seed=SEED, workers=WORLD.size, hosts=2, role_placements=maps,
            mpi=MPI.get_vendor(), numpy=np.__version__, repeats=REPEATS, warmup=WARMUP,
            metadata=dict(
                roles="0 root; 1,2,3 relays; 4,5,6 leaves. Placement arrays give rank and host-group by role",
                model="z prior I, independent h_i~N(0,I), root and leaves Delta=.25I+GG.T/r",
                request="all sites recover latent posterior mean and full covariance",
                inputs="packed local float64 natural vectors and row-major upper triangles available before timing",
                routing="fixed two-hub tree or balanced six-tree cycle, known schedules, four dependency phases",
                coding="coded pairs within each frame; optional coded_batch also pairs across frames",
                packet_trace=["src_role", "dst_role", "phase", "bits", "batch", "natural_count",
                              "precision_count", "application_bytes"],
                header="16 bytes !BBBBIII per MPI message, prefilled public metadata, included in sends",
                traffic="application bytes per all-frame batch on logical edges. No MPI or transport headers included",
                collective="native MPI Allreduce bypasses graph constraints. Internal traffic unknown",
                timing="max local elapsed across ranks after barrier, random paired method and scope order each trial",
                messages="includes nonblocking transfer, local coding, packing, reduction, forwarding and reassembly",
                posterior="same plus unpacking and every rank computing posterior mean and covariance",
                trials="runtime repetitions of a fixed synthetic batch. Validation and plan compilation untimed"),
            runs=runs)
        Path("relay_mpi.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
