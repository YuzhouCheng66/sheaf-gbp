"""Two probes, physical packet schedules and matched Gaussian factor checks.

Run from relay/ with python3 -Bu shift/src/loom2wire.py.  No input files.
"""
import csv
import os
import time
from collections import Counter, defaultdict
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
            "BLIS_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[key] = "1"

import numpy as np


OUT = Path("results/shift/loom2-wire.csv")
N = 32768
SEED = 21871693
BATCH = 64
SCENARIOS = ("equal", "hetero2", "threshold5", "weak9", "shared", "mixed")
PLACEMENTS = ("AA", "AB", "BB")
DOWN = ("directed", "common", "broadcast")
ROUTES = ("single", "independent", "shared_bridge", "shared_pruned",
          "wide_bridge", "one_more_round", "shared_more_round")
BACKENDS = ("sheaf", "ordinary", "direct")
clock = time.perf_counter_ns


def scenario(name):
    # Latents U, reports H U + noise, outputs L U.
    cov = np.eye(2)
    label = np.eye(2)
    noise = np.array([1., {"hetero2": 2., "threshold5": 5., "weak9": 9.}.get(name, 1.)])
    if name == "shared":
        label = np.ones((2, 2)) / np.sqrt(2.)
    if name == "mixed":
        cov[0, 1] = cov[1, 0] = .4
        noise = np.array([.7, 1.8])
        label = np.array([[1., .25], [-.35, 1.]])
        label /= np.sqrt(np.diag(label @ cov @ label.T))[:, None]
    return cov, noise, label


def observations(name, placement, draws):
    cov, noise, label = scenario(name)
    channels = {"AA": [0, 0], "AB": [0, 1], "BB": [1, 1]}[placement]
    idx = {"AA": [2, 3], "AB": [2, 4], "BB": [4, 5]}[placement]
    h = np.eye(2)[channels]
    latent = draws[:, :2] @ np.linalg.cholesky(cov).T
    v = noise[channels]
    x = latent[:, channels] + draws[:, idx] * np.sqrt(v)
    y = latent @ label.T
    return np.ascontiguousarray(x), y, (cov, h, v, label)


def graph(route):
    """Compile a causal schedule. Exactly one hop per slot, receiver fan-out last."""
    one = ("s", "a", "h", "r")
    other = ("s", "b", "h", "r")
    independent = ("s", "b", "g", "r")
    paths = {
        "single": [one], "independent": [one, independent],
        "shared_bridge": [one, other], "shared_pruned": [one, other],
        "wide_bridge": [one, other], "one_more_round": [one, one],
        "shared_more_round": [one, other],
    }[route]
    horizon = 4 if route in ("one_more_round", "shared_more_round") else 3
    caps = {(u, v): 1 for p in paths for u, v in zip(p, p[1:])}
    if route == "wide_bridge":
        caps["h", "r"] = 2
    # All channels are available at slot 0. Simultaneous requests are FIFO
    # with lower channel index breaking ties. A stale packet cannot be used.
    pos = [0] * len(paths)
    events = []
    waits = 0
    for t in range(1, horizon + 1):
        req = defaultdict(list)
        for j, (path, i) in enumerate(zip(paths, pos)):
            if i < len(path) - 1:
                req[path[i], path[i + 1]].append(j)
        for (u, v), candidates in req.items():
            take = tuple(candidates[:caps[u, v]])
            waits += len(candidates) - len(take)
            events.append((t, u, v, take))
            for j in take:
                pos[j] += 1
    received = tuple(j for j, i in enumerate(pos) if i == 3)
    k = len(received)
    # For this layered graph the cut entering r is usable only from slot 3.
    cut = sum(w for (u, v), w in caps.items() if v == "r")
    assert k == (horizon - 2) * cut and received == tuple(range(k))
    if route == "shared_pruned":
        # Known bottleneck: suppress the second branch before injecting.
        events = [(t, u, v, ch) for t, u, v, ch in events if ch[0] in received]
        waits = 0
    inject = len(paths) if route != "shared_pruned" else k
    return dict(events=events, k=k, inject=inject, caps=caps, horizon=horizon,
                offered=len(paths), cut=cut, waits=waits)


def spectrum(model):
    c, h, v, a = model
    xx = h @ c @ h.T + np.diag(v)
    yx = a @ c @ h.T
    yy = a @ c @ a.T
    # Independent SVD for the oracle risk. The encoder uses the eigenbasis
    # of the 2x2 explained covariance, with a public convention for ties.
    tw = np.linalg.solve(np.linalg.cholesky(xx), yx.T).T
    energies = np.linalg.svd(tw, compute_uv=False) ** 2
    gram = yx @ np.linalg.solve(xx, yx.T)
    val, rot = np.linalg.eigh(gram)
    rot = rot[:, ::-1].copy()
    if val[1] - val[0] < 1.e-12:
        rot = np.eye(2)
    for j in range(2):
        b = np.argmax(abs(rot[:, j]))
        if rot[b, j] < 0:
            rot[:, j] *= -1.
    assert np.allclose(rot.T @ gram @ rot, np.diag(energies), atol=1.e-12)
    return xx, yx, yy, energies, rot


def restrictions(rot, inject, k, downstream):
    r = 1 if downstream == "common" else k
    leaf = np.zeros((2, inject))
    leaf[:, :r] = rot[:, :r]
    return r, rot[:, :inject].T, leaf


def build(backend, model, rot, inject, k, downstream):
    """Precompute only fixed coefficients. Angular coordinates stay fixed."""
    c, h, v, label = model
    _, enc, leaf = restrictions(rot, inject, k, downstream)
    if backend == "direct":
        # Reduced-rank direct regression, with exactly the same route.
        xx = h @ c @ h.T + np.diag(v)
        b = np.linalg.solve(xx, h @ c @ label.T @ enc.T)
        return lambda x: x @ b, leaf[:, :k]
    nat = h.T / v
    q = np.linalg.inv(c) + nat @ h
    obs = enc @ label
    if backend == "sheaf":
        invq = np.linalg.inv(q)

        def push(x):
            # Add both observation-site natural vectors. No second prior.
            info = x[:, :1] * nat[:, 0] + x[:, 1:2] * nat[:, 1]
            return (info @ invq.T) @ obs.T

        return push, leaf[:, :k]
    assert backend == "ordinary"
    # Ordinary information-form Gaussian tree. The source-relay factor is
    # ||z-obs*u||^2 / (2*.4), and each leaf uses variance .7. The leaves
    # have no extra evidence, so their incoming cavity factors are flat.
    b = np.column_stack((-obs, np.eye(inject)))
    pair = b.T @ b / .4
    jzu = pair[2:, :2]
    gain = -np.linalg.solve(q + pair[:2, :2], jzu.T).T
    jz = pair[2:, 2:] + gain @ jzu.T
    invz = np.linalg.inv(jz)
    coef = []
    for vec in leaf:
        vpair = np.r_[-vec, 1.]
        pair = np.outer(vpair, vpair) / .7
        lz = pair[-1, :-1]
        gain_l = -np.linalg.solve(jz + pair[:-1, :-1], lz)
        jl = pair[-1, -1] + gain_l @ lz
        assert jl > 0
        coef.append(gain_l @ jz / jl)
    coef = np.array(coef)
    assert np.allclose(coef, leaf, atol=1.e-12)

    def canonical(x):
        # Precision messages are static. Only the corresponding mean
        # coordinates are transmitted; relay converts back with fixed jz.
        info = x @ nat.T
        return (info @ gain.T) @ invz.T

    return canonical, coef[:, :k]


def dense_check(model, rot, inject, k, downstream):
    # Uneliminated joint precision in (U,z,leaf), independent of packet code.
    c, h, v, label = model
    _, enc, leaf = restrictions(rot, inject, k, downstream)
    n = 4 + inject
    eye = np.eye(n)
    latent = eye[:2]
    relay = eye[2:-2]
    dest = eye[-2:]
    j = latent.T @ np.linalg.solve(c, latent)
    rhs = (h @ latent).T / v
    j += rhs @ h @ latent
    up = relay - enc @ label @ latent
    dl = dest - leaf @ relay
    j += up.T @ up / .4 + dl.T @ dl / .7
    return np.linalg.solve(j, rhs)[-2:]


def propagate(x, plan, downstream, engine, trace=None):
    """Send actual arrays, retain queues across slots and never use lost slots."""
    encode, decode = engine
    z0 = encode(x)
    active = {("s", j): z0[:, j] for j in range(plan["inject"])}
    arrived = {k: 0 for k in active}
    for t, u, v, channels in plan["events"]:
        # A vector on one wide link is one packet. Every outgoing edge
        # gets its own contiguous FP64 packet, also for scalar relays.
        packet = np.empty((len(x), len(channels)))
        for col, channel in enumerate(channels):
            assert arrived[u, channel] < t
            packet[:, col] = active[u, channel]
        for col, channel in enumerate(channels):
            active[v, channel] = packet[:, col]
            arrived[v, channel] = t
        if trace is not None:
            trace.append((t, u, v, packet.shape[1], packet.nbytes))
    k = plan["k"]
    assert sum(v == "r" for v, _ in active) == k
    z = np.column_stack([active["r", j] for j in range(k)])
    t_out = plan["horizon"] + 1
    out = np.empty((len(x), 2))
    if downstream == "broadcast":
        # Separate transport assumption: a native width-k multicast bus.
        packet = z.copy()
        if trace is not None:
            trace.append((t_out, "r", "bus", k, packet.nbytes))
        for j in range(2):
            out[:, j] = packet @ decode[j]
    else:
        for j in range(2):
            if downstream == "common":
                packet = z[:, 0].copy()
                out[:, j] = decode[j, 0] * packet
            else:
                packet = (z @ decode[j]).copy()
                out[:, j] = packet
            if trace is not None:
                trace.append((t_out, "r", str(j), 1, packet.nbytes))
    return out


def wire_stats(trace, plan, downstream):
    budget = dict(plan["caps"])
    if downstream == "broadcast":
        budget["r", "bus"] = plan["k"]
    else:
        budget["r", "0"] = budget["r", "1"] = 1
    per_slot, per_link = Counter(), Counter()
    pybytes = 0
    for t, u, v, m, size in trace:
        per_slot[t, u, v] += m
        per_link[u, v] += m
        assert per_slot[t, u, v] <= budget[u, v]
        assert size == N * m * 8
        pybytes += size
    assert max(t for t, u, v in per_slot) == plan["horizon"] + 1
    up = sum(cnt for (u, v), cnt in per_link.items() if u != "r")
    assert up == (3 * plan["k"] + 2 * (plan["inject"] - plan["k"]))
    total = sum(per_slot.values())
    return dict(
        simulated_rounds=plan["horizon"] + 1, cut_per_slot=plan["cut"],
        upstream_dim=plan["k"], logical_offers=plan["offered"],
        injected=plan["inject"], missed=plan["inject"] - plan["k"],
        contention_waits=plan["waits"], downstream_links=1 if downstream == "broadcast" else 2,
        directed_links=len(budget), peak_scalars_link_slot=max(per_slot.values()),
        peak_scalars_link_frame=max(per_link.values()), tx_events=len(trace),
        up_scalar_hops=up, down_scalar_hops=total - up, scalar_hops=total,
        delivered_leaf_scalars=2 * (plan["k"] if downstream == "broadcast" else 1),
        array_payload_bytes_per_frame=pybytes // N,
        estimated_unbatched_bytes_header16=total * 8 + 16 * len(trace),
        estimated_packed64_bytes_per_frame=total * 8 + 16 * len(trace) / BATCH,
        slot_trace="|".join(f"{t}:{u}>{v}x{m}" for t, u, v, m, _ in trace),
    )


def hot_time(x, plan, mode, engine):
    block = x[:BATCH]
    propagate(block, plan, mode, engine)
    times = []
    for _ in range(5):
        t = clock()
        for _ in range(8):
            propagate(block, plan, mode, engine)
        times.append((clock() - t) * .001 / (8 * BATCH))
    return float(np.median(times))


def interval(prefix, exact, values):
    mean = values.mean()
    se = values.std(ddof=1) / np.sqrt(len(values))
    return {prefix + "_exact": exact, prefix + "_mc": mean, prefix + "_se": se,
            prefix + "_lo": mean - 1.96 * se, prefix + "_hi": mean + 1.96 * se}


def run_case(name, placement, x, y, model, route, mode):
    ts = clock()
    plan = graph(route)
    graph_us = (clock() - ts) * .001
    ts = clock()
    xx, yx, yy, sv2, rot = spectrum(model)
    spectral_us = (clock() - ts) * .001
    k, inject = plan["k"], plan["inject"]
    r, _, _ = restrictions(rot, inject, k, mode)
    exact = (np.trace(yy) - sv2[:r].sum()) / 2.
    ref = dense_check(model, rot, inject, k, mode)
    closed = np.trace(yy - ref @ yx.T - yx @ ref.T + ref @ xx @ ref.T) / 2.
    assert abs(closed - exact) < 1.e-10
    if name == "equal":
        n = np.array([placement.count("A"), placement.count("B")])
        b = 1 - np.sort(n / (n + 1.))[::-1][:r].sum() / 2.
        assert abs(b - exact) < 1.e-10
    row = dict(scenario=name, placement=placement, route=route, downstream=mode,
               n_frames=N, seed=SEED, probes=2, var_A=scenario(name)[1][0],
               var_B=scenario(name)[1][1], latent_corr=model[0][0, 1],
               effective_limit=r, used_signal_rank=int(np.sum(sv2[:r] > 1.e-12)),
               top_energy=sv2[0], next_energy=sv2[1], dense_mse=closed,
               schedule_setup_us=graph_us, spectrum_setup_us=spectral_us,
               hot_batch=BATCH)
    first_trace = None
    oracle = x @ ref.T
    for backend in BACKENDS:
        ts = clock()
        engine = build(backend, model, rot, inject, k, mode)
        row[backend + "_setup_us"] = (clock() - ts) * .001
        trace = []
        pred = propagate(x, plan, mode, engine, trace)
        if first_trace is None:
            first_trace = trace
            row.update(wire_stats(trace, plan, mode))
        else:
            assert first_trace == trace
        f = propagate(np.eye(2), plan, mode, engine).T
        delta = np.max(abs(oracle - pred))
        assert delta < 1.e-10 and np.max(abs(ref - f)) < 1.e-10
        loss = np.mean((pred - y) ** 2, axis=1)
        row[backend + "_mc_mse"] = loss.mean()
        row[backend + "_max_abs_dense"] = delta
        row[backend + "_hot_us_per_frame"] = hot_time(x, plan, mode, engine)
        if backend == "sheaf":
            errors = loss
    row.update(interval("mse", exact, errors))
    return row, errors


def run(name, draws):
    results, hold = [], {}
    for placement in PLACEMENTS:
        x, y, model = observations(name, placement, draws)
        for route in ROUTES:
            for mode in DOWN:
                row, err = run_case(name, placement, x, y, model, route, mode)
                results.append(row)
                hold[placement, route, mode] = row["mse_exact"], err

    def contrast(route, mode):
        a, x = hold["AA", route, mode]
        b, y = hold["AB", route, mode]
        return a - b, x - y

    base_d, d0 = contrast("single", "directed")
    base_c, c0 = contrast("single", "common")
    for row in results:
        route = row["route"]
        mode = row["downstream"]
        if row["placement"] != "AB":
            continue
        d, dif = contrast(route, mode)
        row.update(interval("D", d, dif))
        if mode != "directed":
            continue
        com, dc = contrast(route, "common")
        interaction = (d - base_d) - (com - base_c)
        row.update(interval("I", interaction, (dif - d0) - (dc - c0)))
        if row["upstream_dim"] == 1 or name == "shared":
            assert abs(interaction) < 1.e-10
        elif name == "equal":
            assert abs(interaction - .25) < 1.e-10
        elif name in ("hetero2", "threshold5", "weak9"):
            assert abs(d - .5 * (1. / (1. + row["var_B"]) - 1. / 6.)) < 1.e-10
    return results


def main():
    draws = np.random.default_rng(SEED).standard_normal((N, 6))
    rows = []
    for name in SCENARIOS:
        results = run(name, draws)
        rows.extend(results)
        r = next(a for a in results if a["route"] == "independent"
                 and a["placement"] == "AB" and a["downstream"] == "directed")
        print(name, "D", r["D_exact"], "I", r["I_exact"], "MC", r["I_mc"],
              "CI", r["I_lo"], r["I_hi"], flush=True)
    assert len(rows) == len(SCENARIOS) * len(PLACEMENTS) * len(ROUTES) * len(DOWN)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)
    print("Saved", OUT, len(rows), flush=True)


if __name__ == "__main__":
    main()
