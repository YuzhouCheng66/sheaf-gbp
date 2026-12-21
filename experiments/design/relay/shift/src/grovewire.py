"""One-node, seven-process, float32 source/relay/client benchmark.

Run benchmark() from a single-threaded Linux process with single-thread BLAS.
No network listeners or remote endpoints. See channel/grovewire.md.
"""
from __future__ import annotations

import argparse
import csv
import math
import multiprocessing as mp
import operator
import socket
import sys
from time import perf_counter_ns

import numpy as np

_CLIENTS = 5
_READY = b'R'
_ACK = b'A'


def _matrix(x, name):
    z = np.ascontiguousarray(x, dtype=np.float32)
    if z.ndim != 2 or not np.isfinite(z).all():
        raise ValueError(f'{name} must be a finite real matrix')
    return z


def _expect(s, byte):
    msg = s.recv(1)
    if msg != byte:
        raise RuntimeError(f'Expected {byte!r} from worker, received {msg!r}')


def _recv(s, buf):
    view = memoryview(buf).cast('B')
    pos = 0
    while pos < len(view):
        n = s.recv_into(view[pos:])
        if n == 0:
            raise EOFError(f'Peer closed after {pos} of {len(view)} bytes')
        pos += n


def _send(s, buf):
    s.sendall(memoryview(buf).cast('B'))


def _isolate(sockets, keep):
    # All endpoints are created before fork. Closing the unused duplicates lets
    # a peer observe EOF even when other children are still alive.
    for s in sockets:
        if s not in keep:
            s.close()


def _client(all_sockets, channel, decoder, shared, frames, block, spans):
    _isolate(all_sockets, (channel,))
    with channel:
        width, targets = decoder.shape
        output = np.frombuffer(shared, dtype=np.float32).reshape(frames, targets)
        buf = np.empty((block, width), dtype=np.float32)
        # An empty branch requires no per-batch delivery. Its output is fixed.
        if width == 0:
            output.fill(0.)
        channel.sendall(_READY)
        if width == 0:
            return
        for start, end in spans:
            z = buf[:end - start]
            _recv(channel, z)
            np.matmul(z, decoder, out=output[start:end])
            channel.sendall(_ACK)


def _relay(all_sockets, upstream, branches, maps, block, spans):
    _isolate(all_sockets, (upstream, *branches))
    try:
        buf = np.empty((block, maps[0].shape[0]), dtype=np.float32)
        active = [(s, a, np.empty((block, a.shape[1]), dtype=np.float32))
                  for s, a in zip(branches, maps) if a.shape[1]]
        for s in branches:
            _expect(s, _READY)
        upstream.sendall(_READY)
        for start, end in spans:
            n = end - start
            _recv(upstream, buf[:n])
            # Send all branches before waiting. Decoders can run concurrently.
            for s, matrix, tmp in active:
                np.matmul(buf[:n], matrix, out=tmp[:n])
                _send(s, tmp[:n])
            for s, _, _ in active:
                _expect(s, _ACK)
            upstream.sendall(_ACK)
    finally:
        upstream.close()
        for s in branches:
            s.close()


def _trial(x, w, maps, heads, shared, spans, warmup, block, timeout, ctx):
    pairs = [socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
             for _ in range(_CLIENTS + 1)]
    sockets = tuple(s for pair in pairs for s in pair)
    source, upstream = pairs[0]
    tx = tuple(p[0] for p in pairs[1:])
    rx = tuple(p[1] for p in pairs[1:])
    wave = np.empty((block, w.shape[1]), dtype=np.float32)
    intervals = np.empty(len(spans) - warmup, dtype=np.int64)
    started = []
    try:
        for s in sockets:
            s.settimeout(timeout)
        children = [
            ctx.Process(target=_client, name=f'client-{i}',
                        args=(sockets, rx[i], heads[i], shared[i], len(x), block, spans))
            for i in range(_CLIENTS)
        ]
        children.append(ctx.Process(target=_relay, name='relay',
                                    args=(sockets, upstream, tx, maps, block, spans)))
        for child in children:
            child.start()
            started.append(child)
        _isolate(sockets, (source,))
        _expect(source, _READY)

        for j, (start, end) in enumerate(spans):
            n = end - start
            t = perf_counter_ns()
            if j == warmup:
                first = t
            np.matmul(x[start:end], w, out=wave[:n])
            _send(source, wave[:n])
            _expect(source, _ACK)
            finish = perf_counter_ns()
            if j >= warmup:
                intervals[j - warmup] = finish - t
        elapsed = finish - first

        for child in started:
            child.join(timeout)
            if child.exitcode != 0:
                raise RuntimeError(f'Worker {child.name} exited with {child.exitcode}')
        return intervals, elapsed
    finally:
        for s in sockets:
            s.close()
        for child in started:
            if child.is_alive():
                child.terminate()
        for child in started:
            child.join(2)
            if child.is_alive():
                child.kill()
                child.join()
            child.close()


def _validate(x, w, maps, heads, shared):
    # Reassociate the matrices and use float64. Shared outputs are used only
    # for this untimed comparison, never to convey input between pipeline stages.
    upstream = x.astype(np.float64) @ w.astype(np.float64)
    worst, sse, elements = 0., 0., 0
    for i, (a, c, raw) in enumerate(zip(maps, heads, shared)):
        expected = upstream @ (a.astype(np.float64) @ c.astype(np.float64))
        actual = np.frombuffer(raw, dtype=np.float32).reshape(expected.shape)
        delta = actual - expected
        peak = float(np.max(np.abs(expected)))
        error = float(np.max(np.abs(delta)))
        limit = 1.e-4 * max(1., peak)
        if not math.isfinite(error) or error > limit:
            raise ArithmeticError(f'Client {i} differs from dense reference: {error} > {limit}')
        worst = max(worst, error)
        sse += float(np.sum(delta * delta))
        elements += delta.size
    return worst, math.sqrt(sse / elements)


def benchmark(X, W, relay, clients, batch=1, warmup=16, timeout=30):
    """Return one flat CSV-ready dict. One caller, one relay, five clients.

    X is (frames,D), W is (D,k), relay[j] is (k,b_j), clients[j] is
    (b_j,t_j). All data and coefficients are converted to contiguous float32.
    warmup counts entire untimed batches of the first min(batch,frames) rows.
    timeout is a positive socket-operation / join limit in seconds.
    """
    if not sys.platform.startswith('linux'):
        raise RuntimeError('Use Linux with fork and Unix domain socket pairs')
    batch = operator.index(batch)
    warmup = operator.index(warmup)
    timeout = float(timeout)
    if batch < 1 or warmup < 0 or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('Expected positive batch and timeout and nonnegative warmup')
    x, w = _matrix(X, 'X'), _matrix(W, 'W')
    maps = tuple(_matrix(a, f'relay[{j}]') for j, a in enumerate(relay))
    heads = tuple(_matrix(c, f'clients[{j}]') for j, c in enumerate(clients))
    if len(maps) != _CLIENTS or len(heads) != _CLIENTS:
        raise ValueError('Exactly five relay maps and five decoders are required')
    frames, d = x.shape
    k = w.shape[1]
    if min(frames, d, k) < 1 or w.shape[0] != d:
        raise ValueError('Incompatible source shapes or empty input')
    for j, (a, c) in enumerate(zip(maps, heads)):
        if a.shape != (k, c.shape[0]) or c.shape[1] < 1:
            raise ValueError(f'Incompatible client shapes at {j}')
    widths = tuple(a.shape[1] for a in maps)
    active = sum(b > 0 for b in widths)
    block = min(batch, frames)
    timed = [(i, min(frames, i + block)) for i in range(0, frames, block)]
    spans = [(0, block)] * warmup + timed
    ctx = mp.get_context('fork')
    shared = [ctx.RawArray('f', frames * c.shape[1]) for c in heads]
    for raw in shared:
        np.frombuffer(raw, dtype=np.float32).fill(np.nan)
    times, elapsed = _trial(x, w, maps, heads, shared, spans, warmup, block, timeout, ctx)
    error, rms = _validate(x, w, maps, heads, shared)
    count = len(timed)
    up, down = 4 * frames * k, 4 * frames * sum(widths)
    ack = (active + 1) * count
    p50, p95 = np.percentile(times / 1000., (50, 95))
    # Timed application bytes. One full write per active link per batch.
    return dict(frames=frames, batch=batch, batches=count, warmup=warmup,
                k=k, widths=' '.join(map(str, widths)), active_clients=active,
                elapsed_ms=elapsed * 1.e-6, us_per_frame=elapsed / (1000. * frames),
                fps=frames * 1.e9 / elapsed, p50_us=float(p50), p95_us=float(p95),
                up_bytes=up, down_bytes=down, payload_bytes=up + down,
                ack_bytes=ack, wire_bytes=up + down + ack,
                payload_per_frame=(up + down) / frames,
                bytes_per_frame=(up + down + ack) / frames,
                max_abs_error=error, rms_error=rms)


def _demo():
    rng = np.random.default_rng(4281)

    def matrix(n, m):
        return rng.standard_normal((n, m), dtype=np.float32) / np.sqrt(np.float32(n))

    x = matrix(513, 64)
    w = matrix(64, 12)
    maps = tuple(matrix(12, b) for b in [1, 2, 4, 6, 8])
    heads = tuple(matrix(a.shape[1], 20 + j) for j, a in enumerate(maps))
    for batch in [1, 32]:
        row = benchmark(x, w, maps, heads, batch=batch)
        if row['payload_bytes'] != 513 * 4 * 33:
            raise AssertionError('Unexpected payload size')
        if row['ack_bytes'] != 6 * ((513 + batch - 1) // batch):
            raise AssertionError('Wrong acknowledgment size')
        if batch == 1:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--demo', action='store_true', help='run two small CPU trials')
    if parser.parse_args().demo:
        _demo()
    else:
        parser.print_help()
