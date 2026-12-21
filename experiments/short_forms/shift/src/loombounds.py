"""One-sided fourth-moment bounds for paired Brier differences.

Pure standard library.  No data access.  Kurtosis is ordinary (non-excess).
The sign convention is comparator loss minus proposed-method loss.
"""

import math
import operator


def _count(n, name):
    n = operator.index(n)
    if n < 2:
        raise ValueError(f"{name} must be at least 2")
    return n


def _finite(x, name, minimum=-math.inf):
    x = float(x)
    if not math.isfinite(x) or x < minimum:
        raise ValueError(f"{name} must be finite and at least {minimum}")
    return x


def _probability(p, name):
    p = float(p)
    if not 0.0 < p < 1.0:
        raise ValueError(f"{name} must be strictly between 0 and 1")
    return p


def _variance_fraction(pairs, K, error):
    """A conservative lower root of pairs*kl(a/K || 1/K)=log(1/error)."""
    target = -math.log(error) / pairs
    log_complement = math.log1p(-1.0 / K)
    if -log_complement <= target:
        # No positive fraction meets the chosen confidence level.
        return 0.0
    low, high = 0.0, 1.0
    for _ in range(80):
        a = (low + high) * 0.5
        x = a / K
        kl = x * math.log(a) + (1.0 - x) * (
            math.log1p(-x) - log_complement
        )
        if kl >= target:
            low = a
        else:
            high = a
    return low


def coefficient(n, error=0.025, kurt=5):
    """Coefficient c in mean - c * sample_SD (sample_SD uses ddof=1).

    The variance-tail and mean-tail parts each receive error/2.
    Returns +inf if these assumptions do not give a finite bound.
    """
    n = _count(n, "n")
    error = _probability(error, "error")
    kurt = _finite(kurt, "kurt", 1.0)
    a = _variance_fraction(n // 2, (kurt + 3.0) / 2.0, error / 2.0)
    if a <= 0.0:
        return math.inf
    return ((3.0 + (kurt - 3.0) / n) * 2.0 / error) ** 0.25 / math.sqrt(n * a)


def lower(delta, sr, sc, si, B, m, deltaB=.025, deltaM=.025, kurt=5):
    """Return (lower endpoint, cB, cm) for one common-mask crossed table.

    Rows are B independent fits. Columns are m independent evaluation people,
    shared by all fits. delta is the grand mean. sr and sc are the sample SDs
    of row and column means. si is the spectral norm of the doubly centered
    table divided by sqrt((B-1)*(m-1)). None of these inputs are standard errors.
    Requires the row-risk and conditional scalar-contrast kurtosis bounds.
    """
    delta = _finite(delta, "delta")
    sr = _finite(sr, "sr", 0.0)
    sc = _finite(sc, "sc", 0.0)
    si = _finite(si, "si", 0.0)
    deltaB = _probability(deltaB, "deltaB")
    deltaM = _probability(deltaM, "deltaM")
    if deltaB + deltaM >= 1.0:
        raise ValueError("deltaB + deltaM must be below 1")
    cB = coefficient(B, deltaB, kurt)
    cm = coefficient(m, deltaM, kurt)
    if not math.isfinite(cB) or not math.isfinite(cm):
        return -math.inf, cB, cm
    return delta - cB * sr - cm * (sc + cB * si), cB, cm


def within(scores):
    """Return (table mean, W) for one fixed stratum with R independent fits.

    The table has R rows and M shared independent evaluation columns, M a
    positive multiple of R. W integrates over random disjoint column splits.
    Do not use this function to turn repeated fits of the same data into
    independent rows.
    """
    rows = [tuple(_finite(x, "score") for x in row) for row in scores]
    R = _count(len(rows), "R")
    M = _count(len(rows[0]), "M")
    if M % R or any(len(row) != M for row in rows):
        raise ValueError("a rectangular R by M table with M divisible by R is required")
    means = [math.fsum(row) / M for row in rows]
    delta = math.fsum(means) / R
    row_variance = math.fsum((x - delta) ** 2 for x in means) / (R - 1)
    trace_cov = math.fsum(
        (x - mu) ** 2 for row, mu in zip(rows, means) for x in row
    ) / (M - 1)
    total_cov = math.fsum(
        math.fsum(x - mu for x, mu in zip(col, means)) ** 2
        for col in zip(*rows)
    ) / (M - 1)
    W = row_variance + ((R - 2) * trace_cov + total_cov / R) / (M * (R - 1))
    return delta, W


def stratified_lower(delta, wbar, G=64, R=4, error=.05, kurt=5, hetero=2):
    """Return (lower endpoint, c) with L=delta-c*sqrt(wbar).

    G independent fixed strata, each with R independent fits and shared
    evaluation people within that stratum. wbar is the average W from within().
    kurt bounds the ordinary kurtosis of a fit evaluated on M/R people.
    hetero bounds mean_g(var_g**2)/mean_g(var_g)**2.
    """
    delta = _finite(delta, "delta")
    wbar = _finite(wbar, "wbar", 0.0)
    G = _count(G, "G")
    R = _count(R, "R")
    error = _probability(error, "error")
    kurt = _finite(kurt, "kurt", 1.0)
    hetero = min(float(G), _finite(hetero, "hetero", 1.0))
    K = (kurt + 3.0) * hetero / 2.0
    a = _variance_fraction(G * (R // 2), K, error / 2.0)
    if a <= 0.0:
        return -math.inf, math.inf
    # When kurt < 3 the worst case uses the lower heterogeneity bound 1.
    moment = 3.0 + (kurt - 3.0) * (hetero if kurt >= 3.0 else 1.0) / (G * R)
    c = (moment * 2.0 / error) ** 0.25 / math.sqrt(G * R * a)
    return delta - c * math.sqrt(wbar), c
