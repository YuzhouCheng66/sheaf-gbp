"""Distributed full Gaussian posterior on the missing-matching relay graph.

Run on one thread with python3 -Bu relay_moments.py > relay_moments.json.
Root 0, relays 1..m, leaves m+1..2m. The root touches every relay. Each leaf
touches every relay except the one with its own index. Site i has private h_i.
Root and leaves also have independent private SPD increments. The posterior at
every site has precision I + sum Delta_i and natural vector sum h_i.

The tree methods use two active relay hubs. Every leaf attaches to one of those
hubs and every relay attaches to the root. At least two hubs are needed since
no relay can reach all leaves. The dense tree additionally sends zero precision
increments from the other relays. The coded method changes the leaf-to-root
precision path only. All methods broadcast the aggregate parameters down the
same tree. A packet carries both fields whenever the same directed edge and
phase are used. Receivers use the bytes on the wire, including the scale fields.

The real-coordinate model, finite-precision wire model, and Python timing are
different measurements. No network latency or physical deployment is modeled.
"""
from collections import Counter, defaultdict
import json
from math import ceil
import struct
from time import perf_counter_ns

import numpy as np


SEED = 91521
FRAMES = 64
METHODS = ("tree", "coded", "dense")
WIDTHS = (64, 8, 12, 16)
HEADER = struct.Struct("!BBBBHHff")  # src, dst, phase, width, nh, nk, two peaks
EMPTY = np.empty(0)


def precision_cost(m, t, method):
    if method == "coded":
        return (3 * m + 1) * t + ceil(t / (m - 1))
    return (3 * m + 2) * t if method == "tree" else 4 * m * t


def _quantize(v, limit):
    # A transmitted peak for each field keeps the natural and quadratic terms
    # at independent scales. Use the rounded float32 peak at both endpoints.
    if not len(v):
        return EMPTY, 0.
    peak = float(np.float32(np.max(np.abs(v))))
    if not peak:
        return np.zeros_like(v), 0.
    return np.clip(np.rint(v * (limit / peak)), -limit, limit), peak


def encode(src, dst, phase, width, h, k):
    if width == 64:
        ph = pk = 0.
        payload = np.concatenate((h, k)).astype(">f8").tobytes()
    else:
        limit = (1 << (width - 1)) - 1
        a, ph = _quantize(h, limit)
        b, pk = _quantize(k, limit)
        codes = np.concatenate((a, b)).astype(np.int32) + limit
        if width == 12:
            # Network bit order. At most four zero pad bits at packet end.
            fields = codes.astype(">u2").view(np.uint8).reshape(-1, 2)
            payload = np.packbits(np.unpackbits(fields, axis=1)[:, 4:]).tobytes()
        else:
            payload = codes.astype("u1" if width == 8 else ">u2").tobytes()
    return HEADER.pack(src, dst, phase, width, len(h), len(k), ph, pk) + payload


def decode(packet):
    src, dst, phase, width, nh, nk, ph, pk = HEADER.unpack_from(packet)
    count = nh + nk
    raw = memoryview(packet)[HEADER.size:]
    if len(raw) != (count * width + 7) // 8:
        raise ValueError("wire payload length mismatch")
    if width == 64:
        values = np.frombuffer(raw, ">f8").astype(float)
    else:
        limit = (1 << (width - 1)) - 1
        if width == 12:
            fields = np.unpackbits(np.frombuffer(raw, "u1"))[:12 * count].reshape(count, 12)
            full = np.zeros((count, 16), dtype=np.uint8)
            full[:, 4:] = fields
            codes = np.packbits(full, axis=1).view(">u2").ravel()
        else:
            codes = np.frombuffer(raw, "u1" if width == 8 else ">u2")
        values = codes.astype(float) - limit
        values[:nh] *= ph / limit
        values[nh:] *= pk / limit
    return (src, dst, phase, width), values[:nh], values[nh:]


class Wire:
    def __init__(self, m, width):
        self.m, self.width, self.trace = m, width, []

    def send(self, src, dst, phase, h, k):
        i, j = sorted((src, dst))
        m = self.m
        if not (i == 0 and 1 <= j <= m or
                1 <= i <= m < j <= 2 * m and i != j - m):
            raise ValueError("nonphysical delivery")
        packet = encode(src, dst, phase, self.width, h, k)
        address, h_recv, k_recv = decode(packet)
        if address != (src, dst, phase, self.width):
            raise ValueError("changed packet address")
        self.trace.append((phase, src, dst, len(h_recv), len(k_recv), len(packet)))
        return h_recv, k_recv


def codebook(m, t):
    """One relay coefficient per block, using public unit and all-ones columns.

    For a short block u, only relays 0..u are eligible in zero-based notation.
    A leaf missing a relay outside that range uses the first u columns. Public
    maps include the exact local change of basis and the relay's buffer slots.
    """
    blocks = []
    columns = [[] for _ in range(m)]
    for start in range(0, t, m - 1):
        u = min(t - start, m - 1)
        G = np.column_stack((np.eye(u), np.ones(u)))
        for relay in range(u + 1):
            col = np.zeros(t)
            col[start:start+u] = G[:, relay]
            columns[relay].append(col)
        blocks.append((start, u, G))
    synth = [np.column_stack(cols) if cols else np.empty((t, 0)) for cols in columns]
    encoders, slots = [], []
    for leaf in range(m):
        A = np.zeros((t, t))
        locations = defaultdict(list)
        for block_id, (start, u, G) in enumerate(blocks):
            usable = [j for j in range(u + 1) if j != leaf][:u]
            basis = G[:, usable]
            inverse = np.rint(np.linalg.inv(basis))
            if not np.array_equal(basis @ inverse, np.eye(u)):
                raise ArithmeticError("dependent coding columns")
            A[start:start+u, start:start+u] = inverse
            for offset, j in enumerate(usable):
                locations[j].append((start + offset, block_id))
        encoders.append(A)
        slots.append({j: tuple(np.array(pairs, dtype=int).T) for j, pairs in locations.items()})
    return encoders, slots, synth


class Plan:
    def __init__(self, m, r, method):
        self.m, self.r, self.method = m, r, method
        self.t = r * (r + 1) // 2
        self.tri = np.triu_indices(r)
        self.route = [1 - (i % 2) for i in range(m)]
        if method == "coded":
            self.enc, self.slots, self.synth = codebook(m, self.t)
            self.widths = [A.shape[1] for A in self.synth]
        else:
            self.widths = [self.t if method == "dense" or j < 2 else 0 for j in range(m)]

    def solve(self, h, delta, bits):
        m, r, tri = self.m, self.r, self.tri
        wire = Wire(m, bits)
        # Phase 1. Only a leaf reads its own h and precision. Each relay has
        # a local private natural vector but no private precision increment.
        relay_h = h[1:m+1].copy()
        relay_k = [np.zeros(w) for w in self.widths]
        for i, hub in enumerate(self.route):
            leaf = m + 1 + i
            upper = delta[i + 1][tri]
            if self.method != "coded":
                a, b = wire.send(leaf, hub + 1, 1, h[leaf], upper)
                relay_h[hub] += a
                relay_k[hub] += b
                continue
            coeffs = self.enc[i] @ upper
            for j in sorted(set(self.slots[i]) | {hub}):
                indices = self.slots[i].get(j)
                a, b = wire.send(leaf, j + 1, 1, h[leaf] if j == hub else EMPTY,
                                 coeffs[indices[0]] if indices is not None else EMPTY)
                if len(a):
                    relay_h[j] += a
                if indices is not None:
                    relay_k[j][indices[1]] += b

        # Phase 2. Public synthesis maps turn *received* sums into root terms.
        total_h, total_k = h[0].copy(), delta[0][tri].copy()
        for j in range(m):
            a, b = wire.send(j + 1, 0, 2, relay_h[j], relay_k[j])
            total_h += a
            if self.method == "coded":
                total_k += self.synth[j] @ b
            elif len(b):
                total_k += b

        # Phases 3 and 4. Broadcast the two aggregate parameters. Relays
        # forward their own decoded values, with the same packet format.
        received = [(total_h, total_k)]
        for j in range(m):
            received.append(wire.send(0, j + 1, 3, total_h, total_k))
        for i, hub in enumerate(self.route):
            received.append(wire.send(hub + 1, m + 1 + i, 4, *received[hub + 1]))

        # Each site computes its posterior independently. Quantization can
        # destroy PSD. Repair the aggregate increment, never a coded partial.
        means, covs, repairs = [], [], 0
        for info, values in received:
            K = np.empty((r, r))
            K[tri] = values
            K[tri[1], tri[0]] = values
            try:
                np.linalg.cholesky(K)
            except np.linalg.LinAlgError:
                w, V = np.linalg.eigh(K)
                K = (V * np.maximum(w, 0.)) @ V.T
                repairs += 1
            C = np.linalg.inv(K + np.eye(r))
            means.append(C @ info)
            covs.append(C)
        return np.stack(means), np.stack(covs), repairs, wire.trace


def account(trace, m, r, method, bits):
    t = r * (r + 1) // 2
    nh = sum(p[3] for p in trace)
    nk = sum(p[4] for p in trace)
    if nh != 4 * m * r or nk != precision_cost(m, t, method):
        raise ArithmeticError("precision or natural-vector transmission count mismatch")
    if len({(p, i, j) for p, i, j, *_ in trace}) != len(trace):
        raise ArithmeticError("same-phase fields should share a packet")
    hist, edge_words, edge_bytes = Counter(), Counter(), Counter()
    for phase, i, j, a, b, size in trace:
        key = f"{min(i,j)}-{max(i,j)}"
        edge_words[key] += a + b
        edge_bytes[key] += size
        hist[size] += 1
    total = 8 * sum(edge_bytes.values())
    payload = bits * (nh + nk)
    headers = 8 * HEADER.size * len(trace)
    return dict(natural_scalars=nh, precision_scalars=nk, scalars=nh + nk,
                packets=len(trace), packet_bytes_histogram=dict(sorted(hist.items())),
                payload_bits=payload, header_bits=headers, padding_bits=total - payload - headers,
                wire_bits=total, max_packet_bytes=max(hist),
                max_bidirectional_edge_scalars=max(edge_words.values()),
                max_bidirectional_edge_bits=8 * max(edge_bytes.values()),
                physical_edge_bytes=dict(edge_bytes), packet_trace=trace)


class Stats:
    def __init__(self):
        self.trace = None
        self.us, self.repairs = [], 0
        self.err = np.zeros((2, 4))

    def add(self, result, mu, C, elapsed):
        means, covs, repairs, trace = result
        if self.trace is not None and self.trace != trace:
            raise ArithmeticError("an observation changed the packet schedule")
        self.trace = trace
        self.us.append(elapsed)
        self.repairs += repairs
        for row, X, ref in zip(self.err, (means, covs), (mu, C)):
            diff = X - ref
            row[0] = max(row[0], np.max(np.abs(diff)))
            row[1] += np.sum(diff ** 2)
            row[2] += len(X) * np.sum(ref ** 2)
            row[3] += diff.size

    def report(self, m, r, method, bits):
        result = account(self.trace, m, r, method, bits)
        result.update(median_us=float(np.median(self.us)),
                      p95_us=float(np.percentile(self.us, 95)),
                      repaired_sites=self.repairs)
        for name, (peak, squared, energy, entries) in zip(("mean", "covariance"), self.err):
            if bits == 64 and peak > 1e-10:
                raise ArithmeticError(f"inexact float64 {name}: {peak}")
            result[name] = dict(max_abs=float(peak), rmse=float(np.sqrt(squared / entries)),
                                relative_l2=float(np.sqrt(squared / energy)))
        return result


def run(m, r, frames=FRAMES):
    seed = SEED + 100 * m + r
    rng = np.random.default_rng(seed)
    plans, compile_us = {}, {}
    for tag in METHODS:
        start = perf_counter_ns()
        plans[tag] = Plan(m, r, tag)
        compile_us[tag] = (perf_counter_ns() - start) / 1000.
    stats = {(tag, b): Stats() for b in WIDTHS for tag in METHODS}
    order = list(stats)
    for frame in range(frames + 1):
        h = rng.standard_normal((2 * m + 1, r))
        L = rng.standard_normal((m + 1, r, r))
        delta = .25 * np.eye(r) + (L @ L.transpose(0, 2, 1)) / r
        J = np.eye(r) + delta.sum(axis=0)
        mu = np.linalg.solve(J, h.sum(axis=0))
        C = np.linalg.inv(J)
        # Same frame for every method and width. Rotate to reduce order effects.
        shift = frame % len(order)
        for tag, bits in order[shift:] + order[:shift]:
            start = perf_counter_ns()
            result = plans[tag].solve(h, delta, bits)
            elapsed = (perf_counter_ns() - start) / 1000.
            if frame:
                stats[tag, bits].add(result, mu, C, elapsed)
    reports = []
    for bits in WIDTHS:
        row = dict(m=m, k=m + 1, n=2 * m + 1, r=r, t=r * (r + 1) // 2, seed=seed,
                   frames=frames, bits=bits, compile_us=compile_us)
        for tag in METHODS:
            row[tag] = stats[tag, bits].report(m, r, tag, bits)
        tree, coded = row["tree"], row["coded"]
        extra = coded["packets"] - tree["packets"]
        saved = (tree["wire_bits"] - tree["header_bits"]
                 - coded["wire_bits"] + coded["header_bits"])
        row["coded_vs_tree"] = dict(
            extra_packets=extra, padded_payload_saving_bits=saved,
            break_even_header_bits=saved / extra if extra > 0 else None,
            net_wire_saving_bits=tree["wire_bits"] - coded["wire_bits"])
        reports.append(row)
    return reports


if __name__ == "__main__":
    rows = [row for m in (3, 4, 7) for r in (2, 3, 6) for row in run(m, r)]
    print(json.dumps(dict(
        settings=dict(
            model="all sites request full latent mean and covariance under J=I+sum Delta, h=sum h_i",
            draws="independent N(0,I) natural vectors, active Delta=.25I+LL.T/r for iid standard normal L",
            nodes="0 root, 1..m relays, m+1..2m leaves. Only root and leaves change precision",
            tree="two active relay hubs, each zero-based leaf i chooses 1-(i mod 2)",
            phases=["leaves to relays", "relays to root", "root to relays", "relays to leaves"],
            packet_trace=["phase_1_based", "src", "dst", "natural_count", "precision_count", "bytes_including_header"],
            precision_order="unweighted row-major upper triangle",
            header_bytes=HEADER.size,
            header="network !BBBBHHff: endpoints, phase, bits, two field lengths and two float32 peaks, even for float64",
            payload="64-bit IEEE floats or 2^b-1 symmetric levels per field using transmitted max abs, nearest even, byte-padded packet",
            decoder="PSD projection only on a failed aggregate-increment Cholesky, then add I",
            error="against unquantized dense posterior. RMSE pools all sites, frames and entries. Relative L2 uses pooled reference energy",
            traffic="actual bytes and scalar counts per frame including 16-byte headers, both directions for physical edge loads",
            timing="single-process Python elapsed including packet packing, parsing, trace and all site solves, excluding network, oracle and scoring",
            warmup_frames=1, public_setup="known tree, coding maps and model. No topology signaling or retries charged"),
        runs=rows), indent=2, allow_nan=False))
