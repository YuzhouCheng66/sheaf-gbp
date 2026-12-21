// C++17 edge learners for K(4,4,4). I contains the 48 unordered
// cross-family pairs in caller edge order. A permutation has 12 arcs,
// each with mass 1/12. Opposite arcs share an undirected observation.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <random>

namespace {
constexpr int n = 12, m = 48;
constexpr double inf = std::numeric_limits<double>::infinity();

struct Support {
    int id[n][n];
    bool build(const int* I) {
        for (auto& row : id) std::fill_n(row, n, -1);
        for (int e = 0; e < m; ++e) {
            const int i = I[2*e], j = I[2*e+1];
            if (i < 0 || i >= n || j < 0 || j >= n ||
                i/4 == j/4 || id[i][j] >= 0) return false;
            id[i][j] = id[j][i] = e;
        }
        return true;
    }
};

// Hungarian algorithm in shortest augmenting path form. Cost is -w[e].
// Missing arcs are skipped. On equal distances prefer a free column.
// A reverse scan with swap removal makes remaining ties reproducible.
// Mode 3 independently shuffles row/column orders to break label preferences
// without perturbing the objective. This need not draw uniformly from optima.
bool solve(const Support& graph, const double* w, const int* rows,
           const int* cols, double* prob, int* chosen) {
    int owner[n], mate[n];
    std::fill_n(owner, n, -1);
    std::fill_n(mate, n, -1);
    double u[n] = {}, v[n] = {};
    for (int k = 0; k < n; ++k) {
        const int root = rows[k];
        int open[n], from[n], length = n;
        double dist[n];
        for (int j = 0; j < n; ++j) {
            open[j] = cols[n-1-j];
            dist[j] = inf;
        }
        int row = root, end = -1;
        double base = 0.0;
        while (end < 0) {
            int pos = -1;
            double best = inf;
            for (int a = 0; a < length; ++a) {
                const int j = open[a], e = graph.id[row][j];
                if (e >= 0) {
                    const double d = base - w[e] - u[row] - v[j];
                    if (d < dist[j]) {
                        dist[j] = d;
                        from[j] = row;
                    }
                }
                if (dist[j] < best || (dist[j] == best && owner[j] < 0)) {
                    pos = a;
                    best = dist[j];
                }
            }
            if (pos < 0 || !std::isfinite(best)) return false;
            const int j = open[pos];
            // The suffix stores settled columns in reverse order.
            open[pos] = open[--length];
            open[length] = j;
            base = best;
            if (owner[j] < 0) end = j;
            else row = owner[j];
        }
        // Tighten the path while preserving existing matched equalities.
        u[root] += base;
        for (int a = length + 1; a < n; ++a) {
            const int j = open[a];
            const double step = base - dist[j];
            v[j] -= step;
            u[owner[j]] += step;
        }
        while (end >= 0) {
            const int i = from[end], old = mate[i];
            owner[end] = i;
            mate[i] = end;
            end = old;
        }
    }
    std::fill_n(prob, m, 0.0);
    for (int i = 0; i < n; ++i) {
        const int e = graph.id[i][mate[i]];
        chosen[i] = e;
        prob[e] += 1.0 / n;
    }
    return true;
}
}  // namespace

// Returns max_p w.p (the directed assignment sum divided by 12).
extern "C" double assigncheck(const double* weights, const int* I, double* prob) {
    Support graph;
    int order[n], chosen[n];
    std::iota(order, order+n, 0);
    if (!weights || !I || !prob || !graph.build(I) ||
        !solve(graph, weights, order, order, prob, chosen))
        return std::numeric_limits<double>::quiet_NaN();
    return std::inner_product(prob, prob+m, weights, 0.0);
}

// x[N,12], U[N,3], I[48,2], hist[N,48], edges[N]. Elapsed wall seconds
// include graph construction, index generation, solving and writing outputs.
// Modes 0/1 use raw fractional rewards with UCB1 bonus scales 1 and 1/4.
// Mode 2 draws independent Beta(1+s,1+f) scores via Gamma ratios. It uses
// the Python seed offset but C++ random draws are not NumPy bit replicas.
// Mode 3 uses the quarter bonus with independently shuffled orders each round.
// Negative returns indicate bad inputs, solve failure or invalid observations.
extern "C" double runassign(const double* x, int N, const int* I,
                            const double* U, int seed, int mode,
                            double* hist, int* edges) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    Support graph;
    if (!x || !I || !U || !hist || !edges || N < 0 || mode < 0 ||
        mode > 3 || !graph.build(I)) return -1.0;
    int rows[n], cols[n], chosen[n], count[m] = {};
    std::iota(rows, rows+n, 0);
    std::iota(cols, cols+n, 0);
    double sum[m] = {}, w[m];
    std::mt19937_64 rng(static_cast<std::uint64_t>(seed) + 84000000ULL);
    const double scale = mode == 0 ? 1.0 : 0.25;
    for (int t = 0; t < N; ++t) {
        if (mode == 2) {
            for (int e = 0; e < m; ++e) {
                const double z = std::gamma_distribution<double>(1.0+sum[e])(rng);
                const double y = std::gamma_distribution<double>(1.0+count[e]-sum[e])(rng);
                w[e] = z / (z+y);
            }
        } else {
            const double logterm = 2.0 * std::log(t+1.0);
            for (int e = 0; e < m; ++e) {
                w[e] = count[e] == 0 ? 1.e5 :
                    sum[e]/count[e] + scale*std::sqrt(logterm/count[e]);
            }
            if (mode == 3) {
                std::shuffle(rows, rows+n, rng);
                std::shuffle(cols, cols+n, rng);
            }
        }
        const std::size_t k = static_cast<std::size_t>(t);
        if (!solve(graph, w, rows, cols, hist+k*m, chosen)) return -2.0;
        const double draw = U[3*k];
        if (!(draw >= 0.0 && draw < 1.0)) return -3.0;
        const int e = chosen[static_cast<int>(n*draw)];
        edges[t] = e;
        // Only the two paid endpoints are accessed.
        const double diff = x[k*n+I[2*e]] - x[k*n+I[2*e+1]];
        const double r = diff*diff;
        if (!(r >= 0.0 && r <= 1.0)) return -3.0;
        ++count[e];
        if (mode == 2) {
            const double coin = U[3*k+1];
            if (!(coin >= 0.0 && coin < 1.0)) return -3.0;
            sum[e] += r > coin;
        } else {
            sum[e] += r;
        }
    }
    return std::chrono::duration<double>(Clock::now()-start).count();
}
