"""Exact prefix risks on a four-cycle. Run from the experiment root.

A=(12,34), B=(13,24). Each policy pays for just one uniformly selected
edge of its chosen matching. Given the past, the item is fresh. In this
model its single observed bit of disagreement is therefore Bernoulli with
the chosen edge's marginal mean. No independence within a row is assumed.

edgets draws independent Beta(1+s_e,1+f_e) scores and maximizes their
matching sum. A directed assignment gives the same choice almost surely:
the two orientations of the four-cycle average the two matching values.
pilot uses a horizon of eight, two independent incumbent draws, pooled
shrinkage of eight observations, then a fixed assignment (ties favor A).
"""
import csv
from collections import defaultdict
from fractions import Fraction as Q
from functools import lru_cache
from math import comb, factorial
from pathlib import Path

HALF = Q(1, 2)
ZERO = ((0, 0),) * 4
EDGES = ((0, 1), (2, 3), (0, 2), (1, 3))
HORIZON = 8
PILOT = 2


def edge_means(signed):
    # Null: equal mixture of singleton cuts 1 and 2. Replace |signed|
    # of that law by cut 13 (plus) or 12 (minus).
    delta = abs(signed)
    perturb = (1, 0, 1, 0) if signed > 0 else (1, 1, 0, 0)
    law = [((1, 0, 0, 0), (1-delta)/2),
           ((0, 1, 0, 0), (1-delta)/2), (perturb, delta)]
    mu = tuple(sum(p * (x[i]-x[j])**2 for x, p in law) for i, j in EDGES)
    assert (sum(mu[:2]) - sum(mu[2:]))/2 == signed
    return mu


@lru_cache(None)
def density(s, f, shift):
    # Coefficient of z^k in Beta(s+1,f+1) density evaluated at z+shift,
    # multiplied by k! for the simplex integration below.
    norm = factorial(s+f+1) // (factorial(s) * factorial(f))
    if shift:  # (1+z)^s (-z)^f
        return (0,)*f + tuple(norm * (-1)**f * comb(s, i) * factorial(f+i)
                              for i in range(s+1))
    return (0,)*s + tuple(norm * (-1)**i * comb(f, i) * factorial(s+i)
                          for i in range(f+1))


def simplex(params, shift):
    # Integral of prod z_i^k_i over z>=0, sum z_i <= h equals
    # h^(4+sum k_i) prod k_i! / (4+sum k_i)!.
    poly = [1]
    h = 2 if shift is None else 1
    for j, (s, f) in enumerate(params):
        coeff = density(s, f, j == shift)
        result = [0] * (len(poly)+len(coeff)-1)
        for k, a in enumerate(poly):
            for i, b in enumerate(coeff):
                result[k+i] += a*b
        poly = result
    return sum(Q(a * h**(4+k), factorial(4+k)) for k, a in enumerate(poly))


@lru_cache(None)
def cdf_at_two(params):
    # Extend the polynomial densities past one, then subtract the four
    # shifted caps. Two coordinates >1 cannot sum to <=2.
    p = simplex(params, None) - sum(simplex(params, j) for j in range(4))
    assert 0 < p < 1
    return p


def prob_a(state):
    # Reflect both A variables, so the winning event is sum <= 2.
    reflected = tuple((f, s) for s, f in state[:2]) + state[2:]
    return cdf_at_two(tuple(sorted(reflected)))


def ucb_four(state):
    # Both scale factors 1 and .25 give 0 < b_1(4)-b_2(4) < .5.
    # Untried bonuses dominate. At t=4, with one unseen on each side,
    # ties in empirical totals favor the smaller count (larger bonus).
    def key(pair):
        return (sum(s+f==0 for s,f in pair),
                sum(Q(s,s+f) for s,f in pair if s+f),
                -sum(s+f for s,f in pair))
    x,y=key(state[:2]),key(state[2:])
    return HALF if x==y else int(x>y)


def pilot_pick(state, fair=False):
    mean = Q(sum(s for s, f in state), PILOT)
    est = [(s + 8*mean)/(s+f+8) for s, f in state]
    if fair and sum(est[:2]) == sum(est[2:]):
        return HALF
    return int(sum(est[:2]) >= sum(est[2:]))


def prefixes(signed, method, horizon=HORIZON):
    mu = edge_means(signed)
    mass = {ZERO: Q(1)}
    count_a = Q(0)
    for t in range(1, horizon+1):
        nxt = defaultdict(Q)
        frozen = method.startswith('pilot') and t > PILOT
        assert sum(mass.values()) == 1
        for state, weight in mass.items():
            pa = prob_a(state) if method == "edgets" else (
                ucb_four(state) if method=='ucb4' else pilot_pick(state,method=='pilotfair') if frozen else HALF)
            count_a += weight * pa
            if t == horizon or frozen:
                continue
            for e, (s, f) in enumerate(state):
                p = weight * (pa if e < 2 else 1-pa) / 2
                for bit, chance in ((1, mu[e]), (0, 1-mu[e])):
                    if chance:
                        key = state[:e] + ((s+bit, f+1-bit),) + state[e+1:]
                        nxt[key] += p * chance
        # The expected reward gap A-B is signed. MSE has factor 1/4.
        excess_a = count_a - Q(t, 2)
        yield t, excess_a, signed * excess_a / 4
        if not frozen:
            mass = nxt


def main():
    assert prob_a(ZERO) == HALF
    assert prob_a(((1, 0),) + ZERO[1:]) == Q(37, 60)
    rows = []
    for signed in (Q(0), Q(1, 64), Q(-1, 64), Q(1, 1024), Q(-1, 1024)):
        law = "plus" if signed > 0 else "minus" if signed < 0 else "null"
        for method in ("edgets", "pilot", "pilotfair", "ucb4"):
            first = None
            for t, excess_a, gain in prefixes(signed, method, 4 if method=='ucb4' else HORIZON):
                if method == "edgets":
                    if t == 1:
                        assert excess_a == 0
                    if t == 2:
                        assert excess_a == Q(7, 60)*signed
                    if t == 3 and not signed:
                        assert excess_a == Q(-49, 57600)
                if gain < 0 and first is None:
                    first = t
                    print(method, law, abs(signed), "first loss", t,
                          "gain", gain, "E[N_A]-T/2", excess_a, flush=True)
                rows.append((t, law, float(abs(signed)), method, float(gain), str(gain)))
            if signed == Q(1, 1024) and method == "edgets":
                assert first == 3
    path = Path("results/shift/aspen-cert0.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("T", "law", "delta", "method", "gain", "exact"))
        writer.writerows(rows)


if __name__ == "__main__":
    main()
