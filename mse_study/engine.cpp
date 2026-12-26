// Survey simulator for constrained Bradley-Terry pair allocation.
//
// One call simulates one replicate of one environment under many policies.
// Truth, eligible sets, potential responses and tie-breaking numbers depend
// only on (seed, replicate, tester, pair), so policies are matched blocks.
//
// Items are 0-based. N and W are symmetric counts and directed wins.
// Build: g++ -O3 -march=native -ffast-math -std=c++17 -shared -fPIC -o engine.so engine.cpp
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
using std::vector;

namespace {
constexpr int NM = 104, ME = 104;      // row stride (multiple of 8)
constexpr double EPS = 1e-11;
// Stage 1 joins separate components first and then breaks ties by: exposure, pair count (CONNECT);
// pair count, exposure (COUNT); chance (JOIN). EXPOSURE and RANDOM never look at components.
enum Stage1 { S1_CONNECT, S1_EXPOSURE, S1_RANDOM, S1_COUNT, S1_JOIN };
enum Rule { R_A, R_D, R_V, R_W, R_CONN, R_EXP, R_RANDOM };
enum Trigger { T_CONNECTED, T_EXP, T_TESTERS, T_A, T_V, T_D, T_CONN, T_W, T_NEVER };
enum Status { OK, DISCONNECTED, ALLOCATION, NUMERIC };

// ---------------------------------------------------------------- random numbers
inline uint64_t mix(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
inline double unit(uint64_t h) { return ((h >> 11) + 0.5) * 0x1.0p-53; }
struct Key {                           // counter-based stream
    uint64_t base;
    Key(uint64_t seed, uint64_t rep, uint64_t stream)
        : base(mix(mix(mix(seed) ^ rep) ^ (stream * 0xD6E8FEB86659FD93ull))) {}
    uint64_t raw(uint64_t a, uint64_t b = 0, uint64_t c = 0) const {
        return mix(mix(mix(base ^ a) + b) ^ (c * 0xA0761D6478BD642Full));
    }
    double u(uint64_t a, uint64_t b = 0, uint64_t c = 0) const { return unit(raw(a, b, c)); }
    double normal(uint64_t a, uint64_t b = 0) const {
        return std::sqrt(-2 * std::log(u(a, b, 1))) * std::cos(6.283185307179586 * u(a, b, 2));
    }
};
struct Rng {                           // sequential stream for one decision
    uint64_t s; bool first;            // first=true always takes the first tie (tests only)
    double u() { if (first) return 0.; s = mix(s); return unit(s); }
    int below(int n) { return std::min(n - 1, int(u() * n)); }
};

struct Env {
    int n, K, M; int lower, upper;     // 0 no limit, s>=1: limit relaxed by s-1 around the mean
    double mu, sigma, gamma; int dist; double span;   // span<=0: only centred
    const double* counts;                              // recommendation counts (dist=2)
    int64_t truth_rep;                                 // >=0: reuse one truth in every replicate
};
struct World {
    vector<double> beta; vector<vector<int>> sets; Key resp, tie;
    World(uint64_t s, uint64_t r) : resp(s, r, 4), tie(s, r, 5) {}
    bool first_ties = false;
};

bool make_truth(const Env& e, uint64_t seed, uint64_t rep, vector<double>& b) {
    Key k(seed, e.truth_rep >= 0 ? uint64_t(e.truth_rep) : rep, 1);
    b.resize(e.n);
    for (int i = 0; i < e.n; i++) {
        if (e.dist == 0) b[i] = k.normal(i);
        else if (e.dist == 1) b[i] = 2 * k.u(i) - 1;
        else {
            double noisy = e.counts[i] + .2 * k.normal(i), p = noisy / 100;
            if (!(p > 0 && p < 1)) p = (noisy + 1) / 102;
            if (!(p > 0 && p < 1)) return false;
            b[i] = std::log(p / (1 - p));
        }
    }
    double m = 0; for (double x : b) m += x; m /= e.n;
    auto [lo, hi] = std::minmax_element(b.begin(), b.end());
    double scale = e.span > 0 ? e.span / (*hi - *lo) : 1;
    for (double& x : b) x = (x - m) * scale;
    return true;
}
bool generate(const Env& e, uint64_t seed, uint64_t rep, World& w) {
    if (!make_truth(e, seed, rep, w.beta)) return false;
    Key kt(seed, rep, 2), ke(seed, rep, 3);
    w.sets.assign(e.K, {});
    for (int k = 0; k < e.K; k++) {
        double lt = e.mu + e.sigma * kt.normal(k);
        for (int i = 0; i < e.n; i++)
            if (ke.u(k, i) < -std::expm1(-std::exp(lt + e.gamma * w.beta[i]))) w.sets[k].push_back(i);
    }
    return true;
}
inline bool respond(const World& w, int k, int i, int j) {   // does i beat j (i<j)?
    return w.resp.u(k, i, j) < 1 / (1 + std::exp(w.beta[j] - w.beta[i]));
}

// ---------------------------------------------------------------- Firth fit
struct Model {
    int n; bool strict = false;                       // strict: refit every step to tight tolerance
    alignas(64) double N[NM * NM], W[NM * NM], S[NM * NM], wt[NM * NM];
    alignas(64) double beta[NM], grad[NM], wins[NM];
    double logdet = 0; int fits = 0;
    void init(int n_) { n = n_; std::memset(N, 0, sizeof N); std::memset(W, 0, sizeof W);
        std::memset(wins, 0, sizeof wins); std::memset(beta, 0, sizeof beta); fits = 0; }
    void add(int i, int j, bool win) {
        N[i * NM + j]++; N[j * NM + i]++;
        if (win) { W[i * NM + j]++; wins[i]++; } else { W[j * NM + i]++; wins[j]++; }
    }
    // Information at b, its pseudo-inverse S, weights wt and penalized score.
    bool eval(const double* b, bool want_det) {
        alignas(64) double e[NM]; double top = b[0];
        for (int i = 1; i < n; i++) top = std::max(top, b[i]);
        for (int i = 0; i < n; i++) e[i] = std::exp(b[i] - top);
        double tr = 0;
        for (int i = 0; i < n; i++) {
            double* a = S + i * NM; double* q = wt + i * NM; const double* c = N + i * NM;
            double d = 0, ei = e[i];
            for (int j = 0; j < n; j++) {
                double r = 1 / (ei + e[j]), v = ei * e[j] * r * r;
                q[j] = v; a[j] = -c[j] * v; d += c[j] * v;
            }
            a[i] = d; tr += d;
        }
        double c = tr / n, add = c / n;               // eigenvalue c along the constant vector
        if (!(c > 0) || !std::isfinite(c)) return false;
        for (int i = 0; i < n; i++) { for (int j = 0; j < n; j++) S[i * NM + j] += add; for (int j = n; j < NM; j++) S[i * NM + j] = 0; }
        double ld = 0;
        int len = (n + 7) & ~7;                       // in-place Gauss-Jordan (SPD), two pivots per pass
        for (int k = 0; k < n; k += 2) {
            double* r0 = S + k * NM; double p = r0[k];
            if (!(p > 1e-300)) return false;
            if (want_det) ld += std::log(p);
            r0[k] = 1; p = 1 / p; for (int j = 0; j < len; j++) r0[j] *= p;
            if (k + 1 == n) {
                for (int i = 0; i < k; i++) { double* ri = S + i * NM; double f = ri[k]; ri[k] = 0; for (int j = 0; j < len; j++) ri[j] -= f * r0[j]; }
                break;
            }
            double* r1 = r0 + NM; double f = r1[k]; r1[k] = 0; for (int j = 0; j < len; j++) r1[j] -= f * r0[j];
            p = r1[k + 1]; if (!(p > 1e-300)) return false;
            if (want_det) ld += std::log(p);
            r1[k + 1] = 1; p = 1 / p; for (int j = 0; j < len; j++) r1[j] *= p;
            f = r0[k + 1]; r0[k + 1] = 0; for (int j = 0; j < len; j++) r0[j] -= f * r1[j];
            for (int i = 0; i < n; i++) {
                if (i == k || i == k + 1) continue;
                double* __restrict ri = S + i * NM; double x = ri[k], y = ri[k + 1]; ri[k] = ri[k + 1] = 0;
                for (int j = 0; j < len; j++) ri[j] -= x * r0[j] + y * r1[j];
            }
        }
        double sub = 1 / (c * n);
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) S[i * NM + j] -= sub;
        logdet = ld - std::log(c) - std::log(double(n));   // reduced information determinant
        alignas(64) double diag[NM];
        for (int i = 0; i < n; i++) diag[i] = S[i * NM + i];
        for (int i = 0; i < n; i++) {
            const double *s = S + i * NM, *q = wt + i * NM, *c2 = N + i * NM;
            double g = 0, ei = e[i], di = diag[i];
            for (int j = 0; j < n; j++) {
                double p = ei / (ei + e[j]);
                g -= c2[j] * (p - (.5 - p) * q[j] * (di + diag[j] - 2 * s[j]));
            }
            grad[i] = g + wins[i];
        }
        return true;
    }
    double value(const double* b) const {             // penalized log-likelihood after eval
        double v = 0;
        for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) if (W[i * NM + j] > 0)
            v -= W[i * NM + j] * std::log1p(std::exp(b[j] - b[i]));
        return v + .5 * logdet;
    }
    double step(double* d) const {
        double m = 0;
        for (int i = 0; i < n; i++) {
            double x = 0; const double* s = S + i * NM;
            for (int j = 0; j < n; j++) x += s[j] * grad[j];
            d[i] = x; m = std::max(m, std::fabs(x));
        }
        return m;
    }
    // Fixed-point iteration b <- b + S*score with Anderson acceleration. Items with a single
    // comparison make the plain iteration oscillate, which the acceleration removes.
    struct Mixer {
        static constexpr int D = 5; int k = 0; alignas(64) double X[D][NM], F[D][NM];
        void next(const double* x, const double* f, double* out, int n) {   // f = step at x
            int s = k % D; std::memcpy(X[s], x, n * 8); std::memcpy(F[s], f, n * 8); k++;
            int m = std::min(k, D) - 1; double A[D][D + 1];
            for (int i = 0; i < n; i++) out[i] = x[i] + f[i];
            if (m < 1) return;
            int id[D], c = 0; for (int z = 0; z < m + 1; z++) if (z != s) id[c++] = z;
            for (int a = 0; a < m; a++) { for (int b = 0; b < m; b++) { double t = 0; for (int i = 0; i < n; i++) t += (f[i] - F[id[a]][i]) * (f[i] - F[id[b]][i]); A[a][b] = t; }
                double t = 0; for (int i = 0; i < n; i++) t += (f[i] - F[id[a]][i]) * f[i]; A[a][m] = t; }
            for (int a = 0; a < m; a++) A[a][a] *= 1 + 1e-10;
            for (int c2 = 0; c2 < m; c2++) { double p = A[c2][c2]; if (!(p > 1e-300)) return;
                for (int a = 0; a < m; a++) if (a != c2) { double r = A[a][c2] / p; for (int b = c2; b <= m; b++) A[a][b] -= r * A[c2][b]; } }
            for (int a = 0; a < m; a++) { double g = A[a][m] / A[a][a]; if (!std::isfinite(g)) return;
                for (int i = 0; i < n; i++) out[i] -= g * (x[i] + f[i] - X[id[a]][i] - F[id[a]][i]); }
        }
    };
    bool robust(double tol) {                         // accelerated Fisher scoring, never losing likelihood
        alignas(64) double d[NM], t[NM]; Mixer mx;
        if (!eval(beta, true)) { std::memset(beta, 0, sizeof beta); if (!eval(beta, true)) return false; }
        double v = value(beta);
        for (int it = 0; it < 300; it++) {
            double m = step(d); if (m < tol) return true;
            double slack = 1e-12 * (1 + std::fabs(v)); bool moved = false;
            mx.next(beta, d, t, n);
            for (int tries = 0; tries < 24; tries++) {
                if (eval(t, true)) { double nv = value(t); if (nv >= v - slack) { v = nv; moved = true; break; } }
                double h = std::ldexp(1., -tries); mx.k = 0;
                for (int i = 0; i < n; i++) t[i] = beta[i] + h * d[i];
            }
            if (!moved) { eval(beta, true); return step(d) < 1e-5; }
            std::memcpy(beta, t, sizeof t);
        }
        return step(d) < 1e-5;
    }
    bool fit(bool cold) {                             // design-time fit, S and wt left at the estimate
        fits++;
        if (cold || strict) return restart(strict ? 1e-11 : 1e-6);
        alignas(64) double d[NM], t[NM], start[NM]; std::memcpy(start, beta, sizeof start); Mixer mx; double last = 1e9;
        for (int it = 0; it < 15; it++) {
            if (!eval(beta, false)) break;
            double m = step(d); if (!(m < 2 * last)) break;
            if (m < 3e-4) { for (int i = 0; i < n; i++) beta[i] += d[i]; return true; }   // remaining error is of order m^2
            mx.next(beta, d, t, n); std::memcpy(beta, t, sizeof t); last = std::min(last, m);
        }
        std::memcpy(beta, start, sizeof start);
        return restart(1e-6);
    }
    bool restart(double tol) {                        // the maximiser is unique, so a cold start is always valid
        if (robust(tol)) return true;
        std::memset(beta, 0, sizeof beta); if (robust(tol)) return true;
        alignas(64) double d[NM], t[NM];              // last resort: plain damped steps
        for (int it = 0; it < 20000; it++) {
            if (!eval(beta, true)) return false;
            double v = value(beta), h = .5; if (step(d) < std::max(tol, 1e-7)) return true;
            for (; h > 1e-9; h *= .5) { for (int i = 0; i < n; i++) t[i] = beta[i] + h * d[i]; if (eval(t, true) && value(t) >= v - 1e-12 * (1 + std::fabs(v))) break; }
            std::memcpy(beta, t, sizeof t);
        }
        return eval(beta, true) && step(d) < 1e-3;
    }
    // First Fisher step for a single new response, using a rank-one update of S.
    void nudge(int i, int j, bool win) {
        double w = wt[i * NM + j], v = S[i * NM + i] + S[j * NM + j] - 2 * S[i * NM + j];
        double p = 1 / (1 + std::exp(beta[j] - beta[i])), c = 1 / (1 + w * v), h = w * v * c;
        double g = ((win ? 1 : 0) - p + (.5 - p) * h) * c;
        for (int k = 0; k < n; k++) beta[k] += g * (S[i * NM + k] - S[j * NM + k]);
    }
};

// ---------------------------------------------------------------- tester constraints
struct Tester {                                       // local ids 0..m-1 for the tester's items
    int m = 0, q = 0, L = 0, U = 0, r = 0;            // r: comparisons not yet fixed
    bool open = true, all = false;                    // open: no exposure limits
    uint8_t st[ME][ME];                               // 0 free, 1 asked, 2 in the current completion
    int16_t dH[ME], dW[ME];
    int unresolved = 0;
    struct Op { int nr = 0, na = 0; int8_t rem[4][2], add[4][2]; bool full = false; vector<std::pair<int, int>> plan; };

    void make(int m_, int M, int lower, int upper) {
        m = m_; int F = m * (m - 1) / 2; q = std::min(M, F); r = q;
        L = lower && m ? std::max(0, 2 * q / m - (lower - 1)) : 0;
        U = std::min(q, std::max(0, m - 1)); if (upper && m) U = std::min(U, (2 * q + m - 1) / m + (upper - 1));
        all = q == F; open = all || (L == 0 && U == std::min(q, std::max(0, m - 1)));
        for (int i = 0; i < m; i++) { std::memset(st[i], 0, m); dH[i] = dW[i] = 0; }
        if (!open) init();
    }
    void init() {                                     // Havel-Hakimi on a near-regular sequence
        int need[ME]; for (int i = 0; i < m; i++) need[i] = 2 * q / m + (i < (2 * q) % m);
        for (;;) {
            int a = -1; for (int i = 0; i < m; i++) if (need[i] > 0 && (a < 0 || need[i] > need[a])) a = i;
            if (a < 0) break;
            while (need[a] > 0) {
                int b = -1;
                for (int i = 0; i < m; i++) if (i != a && !st[a][i] && need[i] > 0 && (b < 0 || need[i] > need[b])) b = i;
                if (b < 0) { unresolved += 1000000; return; }
                set(a, b, 2); need[a]--; need[b]--;
            }
        }
    }
    void set(int a, int b, int s) {
        int old = st[a][b]; st[a][b] = st[b][a] = s;
        int d = (s != 0) - (old != 0); dW[a] += d; dW[b] += d;
    }
    // Lower limits still owed must fit into the comparisons left: 2(r-1) >= need after this pair.
    int shortage() const { if (open || !L) return 0; int need = 0; for (int a = 0; a < m; a++) need += std::max(0, L - dH[a]); return std::max(0, need - 2 * (r - 1)); }
    bool available(int a, int b) const { return a != b && st[a][b] != 1 && dH[a] < U && dH[b] < U; }
    static void rem(Op& o, int a, int b) { o.rem[o.nr][0] = a; o.rem[o.nr++][1] = b; }
    static void add(Op& o, int a, int b) { o.add[o.na][0] = a; o.add[o.na++][1] = b; }

    // Can the pair be asked next with the rest of the quota still completable?
    // A completion is kept at all times; a new one is found by alternating exchanges.
    bool feasible(int i, int j, Op& o) {
        o.nr = o.na = 0; o.full = false;
        if (!available(i, j)) return false;
        if (open || st[i][j] == 2) return true;
        if ((dH[i] < L) + (dH[j] < L) < shortage()) return false;
        bool ui = dW[i] < U, uj = dW[j] < U;
        for (int x = 0; x < m; x++) if (st[i][x] == 2)
            for (int y = 0; y < m; y++) if (st[j][y] == 2 && x != y && !st[x][y]) {
                rem(o, i, x); rem(o, j, y); add(o, x, y); return true; }
        if (uj) for (int x = 0; x < m; x++) if (st[i][x] == 2 && dW[x] > L) { rem(o, i, x); return true; }
        if (ui) for (int y = 0; y < m; y++) if (st[j][y] == 2 && dW[y] > L) { rem(o, j, y); return true; }
        if (ui && uj) for (int x = 0; x < m; x++) if (dW[x] > L && x != i && x != j)
            for (int y = x + 1; y < m; y++) if (st[x][y] == 2 && dW[y] > L && y != i && y != j) { rem(o, x, y); return true; }
        for (int s = 0; s < 2; s++) {
            int a = s ? j : i, b = s ? i : j;         // a and b keep their degrees, x+0, y-1, p+1
            for (int x = 0; x < m; x++) if (st[a][x] == 2)
                for (int y = 0; y < m; y++) if (st[b][y] == 2 && y != x && dW[y] > L)
                    for (int p = 0; p < m; p++) if (p != x && p != a && p != b && p != y && !st[x][p] && dW[p] < U) {
                        rem(o, a, x); rem(o, b, y); add(o, x, p); return true; }
            if (dW[a] < U) for (int y = 0; y < m; y++) if (st[b][y] == 2)   // y loses b, gains p; p drops t
                for (int p = 0; p < m; p++) if (p != y && p != a && p != b && !st[y][p])
                    for (int t = 0; t < m; t++) if (st[p][t] == 2 && t != y && t != b && t != a && dW[t] > L) {
                        rem(o, b, y); add(o, y, p); rem(o, p, t); return true; }
        }
        return search(i, j, o);
    }
    int budget;
    // Fill the remaining quota: the item owing most is matched to the others owing most
    // (Havel-Hakimi order), so a completion is found at once whenever little is blocked.
    bool dfs(int left, int* lo, int* hi, vector<std::pair<int, int>>& out, uint8_t (*ban)[ME]) {
        if (--budget < 0) return false;
        int need = 0, cap = 0, best = -1, worst = 0;
        for (int a = 0; a < m; a++) {
            int fr = 0; if (hi[a] > 0) for (int b = 0; b < m; b++) fr += b != a && !ban[a][b] && hi[b] > 0;
            if (fr < lo[a] || lo[a] > left) return false;
            need += std::max(0, lo[a]); cap += std::min({hi[a], fr, left});
            if (lo[a] > 0) { int key = lo[a] * 1000 - fr; if (best < 0 || key > worst) { worst = key; best = a; } }
        }
        if (left == 0) return need == 0;
        if (need > 2 * left || cap < 2 * left) return false;
        vector<std::pair<int, int>> undo; bool ok = false;
        auto attempt = [&](int a, int b) {
            ban[a][b] = ban[b][a] = 1; undo.push_back({a, b});
            lo[a]--; lo[b]--; hi[a]--; hi[b]--; out.push_back({a, b});
            if (dfs(left - 1, lo, hi, out, ban)) return true;
            lo[a]++; lo[b]++; hi[a]++; hi[b]++; out.pop_back(); return false;
        };
        if (best >= 0) {
            int order[ME], c = 0; for (int b = 0; b < m; b++) if (b != best && !ban[best][b] && hi[b] > 0) order[c++] = b;
            std::stable_sort(order, order + c, [&](int x, int y) { return lo[x] > lo[y] || (lo[x] == lo[y] && hi[x] > hi[y]); });
            for (int z = 0; z < c && !ok && budget > 0; z++) {
                if (need - 1 - (lo[order[z]] > 0) > 2 * (left - 1)) break;   // too many still owed
                ok = attempt(best, order[z]);
            }
        } else {
            int order[ME]; for (int a = 0; a < m; a++) order[a] = a;
            std::stable_sort(order, order + m, [&](int x, int y) { return hi[x] > hi[y]; });
            for (int x = 0; x < m && !ok && budget > 0; x++) for (int y = x + 1; y < m && !ok && budget > 0; y++) {
                int a = order[x], b = order[y]; if (!ban[a][b] && hi[a] > 0 && hi[b] > 0) ok = attempt(a, b); }
        }
        if (!ok) for (auto& e : undo) ban[e.first][e.second] = ban[e.second][e.first] = 0;
        return ok;
    }
    bool search(int i, int j, Op& o) {                // exhaustive when it finishes within budget
        int lo[ME], hi[ME]; static thread_local uint8_t ban[ME][ME];
        for (int a = 0; a < m; a++) {
            int d = dH[a] + (a == i || a == j); lo[a] = L - d; hi[a] = U - d;
            for (int b = 0; b < m; b++) ban[a][b] = st[a][b] == 1;
        }
        ban[i][j] = ban[j][i] = 1; budget = 3000; o.plan.clear();
        bool ok = dfs(r - 1, lo, hi, o.plan, ban);
        if (!ok && budget < 0) unresolved++;
        o.full = ok; return ok;
    }
    void adopt(const vector<std::pair<int, int>>& S) {   // S completes the quota within the limits
        if (open) return;
        for (int a = 0; a < m; a++) for (int b = a + 1; b < m; b++) if (st[a][b] == 2) set(a, b, 0);
        for (auto& e : S) set(e.first, e.second, 2);
    }
    void commit(int i, int j, const Op& o) {
        if (!open) {
            if (o.full) {
                for (int a = 0; a < m; a++) for (int b = a + 1; b < m; b++) if (st[a][b] == 2) set(a, b, 0);
                for (auto& e : o.plan) set(e.first, e.second, 2);
            } else {
                for (int x = 0; x < o.nr; x++) set(o.rem[x][0], o.rem[x][1], 0);
                for (int x = 0; x < o.na; x++) set(o.add[x][0], o.add[x][1], 2);
            }
        }
        set(i, j, 1); dH[i]++; dH[j]++; r--;
    }
    bool valid() const {
        int e = 0; for (int a = 0; a < m; a++) { int d = 0; for (int b = 0; b < m; b++) d += st[a][b] == 1;
            if (d != dH[a] || d < L || d > U) return false; e += d; }
        return e == 2 * q;
    }
};
using Pair = std::pair<int, int>;

// ---------------------------------------------------------------- design block on one tester's items
struct Block {                                        // S and S^2 restricted to E_k, fixed weights
    int m; alignas(64) double S[ME * ME], Q[ME * ME], w[ME * ME];
    void load(const Model& md, const vector<int>& E, bool squares) {
        m = E.size(); int n = md.n;
        for (int a = 0; a < m; a++) { const double *s = md.S + E[a] * NM, *t = md.wt + E[a] * NM;
            for (int b = 0; b < m; b++) { S[a * ME + b] = s[E[b]]; w[a * ME + b] = t[E[b]]; } }
        if (squares) for (int a = 0; a < m; a++) for (int b = a; b < m; b++) {
            const double *x = md.S + E[a] * NM, *y = md.S + E[b] * NM; double t = 0;
            for (int l = 0; l < n; l++) t += x[l] * y[l];
            Q[a * ME + b] = Q[b * ME + a] = t; }
    }
    void copy(const Block& o, bool squares) {
        m = o.m;
        for (int a = 0; a < m; a++) {
            std::memcpy(S + a * ME, o.S + a * ME, m * 8); std::memcpy(w + a * ME, o.w + a * ME, m * 8);
            if (squares) std::memcpy(Q + a * ME, o.Q + a * ME, m * 8); }
    }
    double v(int i, int j) const { return S[i * ME + i] + S[j * ME + j] - 2 * S[i * ME + j]; }
    double u2(int i, int j) const { return Q[i * ME + i] + Q[j * ME + j] - 2 * Q[i * ME + j]; }
    double score(int i, int j, int rule) const {
        double w0 = w[i * ME + j];
        if (rule == R_W) return w0;
        double x = v(i, j);
        if (rule == R_V) return x;
        if (rule == R_D) return w0 * x;
        return w0 * u2(i, j) / (1 + w0 * x);
    }
    void add(int i, int j, double sign, bool squares) {
        double w0 = sign * w[i * ME + j], x = v(i, j), c = w0 / (1 + w0 * x);
        alignas(64) double u[ME], g[ME];
        for (int a = 0; a < m; a++) u[a] = S[i * ME + a] - S[j * ME + a];
        if (squares) {
            double uu = u2(i, j);
            for (int a = 0; a < m; a++) g[a] = Q[i * ME + a] - Q[j * ME + a];
            for (int a = 0; a < m; a++) { double p = c * c * uu * u[a] - c * g[a], q = -c * u[a]; double* r = Q + a * ME;
                for (int b = 0; b < m; b++) r[b] += p * u[b] + q * g[b]; }
        }
        for (int a = 0; a < m; a++) { double p = c * u[a]; double* r = S + a * ME;
            for (int b = 0; b < m; b++) r[b] -= p * u[b]; }
    }
    // Joint gain of k signed changes: trace reduction (A) or log-determinant change (D).
    double gain(const Pair* e, const double* sg, int k, int rule) const {
        double B[4][8]; auto f = [&](const double* X, int a, int b) {
            return X[e[a].first * ME + e[b].first] - X[e[a].first * ME + e[b].second]
                 - X[e[a].second * ME + e[b].first] + X[e[a].second * ME + e[b].second]; };
        for (int a = 0; a < k; a++) for (int b = 0; b < k; b++) {
            double w0 = sg[a] * w[e[a].first * ME + e[a].second];
            B[a][b] = (a == b) + w0 * f(S, a, b);
            if (rule == R_A) B[a][k + b] = w0 * f(Q, a, b); }
        int cols = rule == R_A ? 2 * k : k; double det = 1;
        for (int c = 0; c < k; c++) {
            int p = c; for (int a = c + 1; a < k; a++) if (std::fabs(B[a][c]) > std::fabs(B[p][c])) p = a;
            if (p != c) { for (int b = 0; b < cols; b++) std::swap(B[p][b], B[c][b]); det = -det; }
            double pv = B[c][c]; if (std::fabs(pv) < 1e-12) return -1e300; det *= pv;
            for (int b = c; b < cols; b++) B[c][b] /= pv;
            for (int a = 0; a < k; a++) if (a != c) { double x = B[a][c]; for (int b = c; b < cols; b++) B[a][b] -= x * B[c][b]; }
        }
        if (rule == R_D) return det > 0 ? std::log(det) : -1e300;
        double t = 0; for (int a = 0; a < k; a++) t += B[a][k + a];
        return t;
    }
};

// ---------------------------------------------------------------- connectivity
struct Components {
    int id[NM], parts, n;
    void init(int n_) { n = parts = n_; for (int i = 0; i < n; i++) id[i] = i; }
    void join(int a, int b) { int x = id[a], y = id[b]; if (x == y) return; parts--;
        for (int i = 0; i < n; i++) if (id[i] == y) id[i] = x; }
};

// ---------------------------------------------------------------- lowest eigenpairs of the information
struct Low {                                          // leading eigenpairs of S by warm subspace iteration
    static constexpr int P = 10; int n = 0, p = 0; bool warm = false;
    double val[P]; alignas(64) double V[P][NM];
    void ortho() {
        for (int a = 0; a < p; a++) {
            for (int rep = 0; rep < 2; rep++) {
                double m = 0; for (int i = 0; i < n; i++) m += V[a][i]; m /= n;
                for (int i = 0; i < n; i++) V[a][i] -= m;
                for (int b = 0; b < a; b++) { double d = 0; for (int i = 0; i < n; i++) d += V[a][i] * V[b][i];
                    for (int i = 0; i < n; i++) V[a][i] -= d * V[b][i]; } }
            double s = 0; for (int i = 0; i < n; i++) s += V[a][i] * V[a][i]; s = 1 / std::sqrt(s);
            for (int i = 0; i < n; i++) V[a][i] *= s; }
    }
    void update(const double* S, int n_, int iters) {
        if (!warm || n != n_) { n = n_; p = std::min(P, n - 1);
            for (int a = 0; a < p; a++) for (int i = 0; i < n; i++) V[a][i] = unit(mix(a * 1000 + i)) - .5;
            ortho(); iters = 60; warm = true; }
        alignas(64) static thread_local double Z[P][NM];
        for (int it = 0; it < iters; it++) {
            for (int a = 0; a < p; a++) for (int i = 0; i < n; i++) { const double* s = S + i * NM; double t = 0;
                for (int j = 0; j < n; j++) t += s[j] * V[a][j]; Z[a][i] = t; }
            if (it + 1 < iters) { std::memcpy(V, Z, sizeof V); ortho(); continue; }
            double T[P][P], R[P][P];                  // Rayleigh-Ritz with Jacobi rotations
            for (int a = 0; a < p; a++) for (int b = 0; b < p; b++) { double t = 0;
                for (int i = 0; i < n; i++) t += V[a][i] * Z[b][i]; T[a][b] = t; R[a][b] = a == b; }
            for (int sweep = 0; sweep < 30; sweep++) { double off = 0;
                for (int a = 0; a < p; a++) for (int b = a + 1; b < p; b++) {
                    double h = .5 * (T[a][b] + T[b][a]); off += h * h; if (std::fabs(h) < 1e-300) continue;
                    double th = (T[b][b] - T[a][a]) / (2 * h), t = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::sqrt(th * th + 1));
                    double c = 1 / std::sqrt(t * t + 1), s = t * c;
                    for (int k = 0; k < p; k++) { double x = T[k][a], y = T[k][b]; T[k][a] = c * x - s * y; T[k][b] = s * x + c * y; }
                    for (int k = 0; k < p; k++) { double x = T[a][k], y = T[b][k]; T[a][k] = c * x - s * y; T[b][k] = s * x + c * y; }
                    for (int k = 0; k < p; k++) { double x = R[k][a], y = R[k][b]; R[k][a] = c * x - s * y; R[k][b] = s * x + c * y; } }
                if (off < 1e-26) break; }
            int ord[P]; for (int a = 0; a < p; a++) ord[a] = a;
            std::sort(ord, ord + p, [&](int a, int b) { return T[a][a] > T[b][b]; });
            for (int a = 0; a < p; a++) { val[a] = 1 / T[ord[a]][ord[a]];
                for (int i = 0; i < n; i++) { double t = 0; for (int b = 0; b < p; b++) t += R[b][ord[a]] * V[b][i]; Z[a][i] = t; } }
            std::memcpy(V, Z, sizeof V); }
    }
    double lambda2() const { return val[0]; }
    // Second-smallest eigenvalue after adding w z z'. The low modes are exact, the rest enter
    // the secular equation through a series built from z'Sz and z'S^2z.
    double raised(int i, int j, double w, double v, double sq) const {
        double s[P], t1 = v, t2 = sq;
        for (int a = 0; a < p; a++) { double d = V[a][i] - V[a][j]; s[a] = d * d; t1 -= s[a] / val[a]; t2 -= s[a] / (val[a] * val[a]); }
        t1 = std::max(0., t1); t2 = std::max(0., t2); if (p == n - 1) t1 = t2 = 0;
        double ratio = t1 > 0 ? std::min(t2 / t1, 1 / val[p - 1]) : 0;   // 1/lambda of the tail, one effective mode; the cap removes round-off
        double lo = val[0], hi = p > 1 ? val[1] : val[0] + 2 * w + 1;
        if (s[0] < 1e-18) return lo;
        hi = std::min(hi, lo + w * s[0] * (1 + 1e-9) + 1e-300);
        auto f = [&](double x) { double r = 1 + w * t1 / std::max(1e-9, 1 - ratio * x);
            for (int a = 0; a < p; a++) r += w * s[a] / (val[a] - x); return r; };
        for (int k = 0; k < 40 && hi - lo > 1e-12 * val[0]; k++) { double x = .5 * (lo + hi); if (f(x) < 0) lo = x; else hi = x; }
        return .5 * (lo + hi);
    }
};

// ---------------------------------------------------------------- one survey
struct Policy { int stage1, trigger; double theta; int rule, scope, batch; };   // scope 1: all remaining; batch 0: all
struct Result { double v[24]; };
enum Out { O_STATUS, O_MSE, O_SLOPE, O_MSEADJ, O_MAE, O_TOP, O_T, O_CONN, O_SWITCH, O_SWTEST, O_S2, O_FITS,
           O_FORCED, O_SEC, O_MINEXP, O_UNRES, O_SPREAD, O_EXCH, O_NOPAIR, O_FULL, O_TARGET };

struct Survey {
    const Env& e; const World& w; int exchange; bool strict_fit; bool probe;
    Model md; Components cc; Tester ts, tmp; Block bk, bw; Low low;
    vector<double>* path = nullptr;                   // transition metrics after each batch
    double* estimate = nullptr; vector<int>* log = nullptr;
    Survey(const Env& e_, const World& w_, int ex, bool sf) : e(e_), w(w_), exchange(ex), strict_fit(sf), probe(false) {}

    // Highest-scoring completable pair; exact ties broken uniformly.
    template <class F> bool pick(Tester& t, F score, Rng& g, Pair& out, Tester::Op& op) {
        static thread_local vector<double> val; static thread_local vector<Pair> pr; val.clear(); pr.clear();
        int owed = t.shortage();
        for (int a = 0; a < t.m; a++) if (t.dH[a] < t.U || t.open) for (int b = a + 1; b < t.m; b++)
            if (t.available(a, b) && (t.dH[a] < t.L) + (t.dH[b] < t.L) >= owed) { pr.push_back({a, b}); val.push_back(score(a, b)); }
        while (!pr.empty()) {
            double top = -1e301; for (double x : val) top = std::max(top, x);
            if (top <= -1e300) return false;
            int ties = 0; for (double x : val) ties += x >= top - EPS;
            int k = g.below(ties), at = 0; for (;; at++) if (val[at] >= top - EPS && k-- == 0) break;
            if (t.feasible(pr[at].first, pr[at].second, op)) { out = pr[at]; return true; }
            val[at] = -1e302;
        }
        return false;
    }
    // Same selection for A, D, v and w scores on a block, written for vectorisation.
    bool pick_block(Tester& t, const Block& b, int rule, Rng& g, Pair& out, Tester::Op& op) {
        alignas(64) static thread_local double val[ME * ME], cap[ME], dg[ME], qg[ME]; int m = t.m, owed = t.shortage(); double top = -1e301;
        alignas(64) static thread_local double idle[ME];
        for (int a = 0; a < m; a++) { cap[a] = (t.open || t.dH[a] < t.U) && (owed < 2 || t.dH[a] < t.L) ? 0 : -1e302; idle[a] = owed == 1 && t.dH[a] >= t.L ? -1e302 : 0; dg[a] = b.S[a * ME + a]; qg[a] = b.Q[a * ME + a]; }
        for (int a = 0; a < m; a++) {
            double* r = val + a * ME; const double *s = b.S + a * ME, *q = b.Q + a * ME, *w = b.w + a * ME; const uint8_t* st = t.st[a];
            double da = dg[a], qa = qg[a], ca = cap[a];
            if (rule == R_A) for (int j = a + 1; j < m; j++) { double w0 = w[j]; r[j] = w0 * (qa + qg[j] - 2 * q[j]) / (1 + w0 * (da + dg[j] - 2 * s[j])); }
            else if (rule == R_D) for (int j = a + 1; j < m; j++) r[j] = w[j] * (da + dg[j] - 2 * s[j]);
            else if (rule == R_V) for (int j = a + 1; j < m; j++) r[j] = da + dg[j] - 2 * s[j];
            else for (int j = a + 1; j < m; j++) r[j] = w[j];
            for (int j = a + 1; j < m; j++) r[j] = st[j] == 1 ? -1e302 : r[j] + ca + cap[j];
            if (idle[a] < 0) for (int j = a + 1; j < m; j++) r[j] += idle[j];
            for (int j = a + 1; j < m; j++) top = top > r[j] ? top : r[j];
        }
        for (;;) {
            if (top <= -1e300) return false;
            int ties = 0; for (int a = 0; a < m; a++) for (int j = a + 1; j < m; j++) ties += val[a * ME + j] >= top - EPS;
            int k = g.below(ties), x = 0, y = 0;
            for (int a = 0; a < m && k >= 0; a++) for (int j = a + 1; j < m; j++) if (val[a * ME + j] >= top - EPS && k-- == 0) { x = a; y = j; break; }
            if (t.feasible(x, y, op)) { out = {x, y}; return true; }
            val[x * ME + y] = -1e302; top = -1e301;
            for (int a = 0; a < m; a++) for (int j = a + 1; j < m; j++) top = top > val[a * ME + j] ? top : val[a * ME + j];
        }
    }
    template <class F> bool pick_key(Tester& t, F key, Rng& g, Pair& out, Tester::Op& op) {
        return pick(t, [&](int a, int b) { return -key(a, b); }, g, out, op);
    }

    // Greedy start, then exchanges of one or two pairs that keep every constraint.
    bool plan(const Tester& t0, const Block& b0, int size, int rule, Rng& g, vector<Pair>& S, int& tried, const vector<Pair>* pool) {
        bool sq = rule == R_A; S.clear();
        if (pool) {                                   // subset of a completable plan
            if (size == 1 || int(pool->size()) == size) {
                if (int(pool->size()) == size) { S = *pool; return true; }
                double top = -1e300; vector<double> val; for (auto& p : *pool) { val.push_back(b0.score(p.first, p.second, rule)); top = std::max(top, val.back()); }
                int ties = 0; for (double x : val) ties += x >= top - EPS;
                int k = g.below(ties); for (size_t a = 0; a < val.size(); a++) if (val[a] >= top - EPS && k-- == 0) { S.push_back((*pool)[a]); break; }
                return true;
            }
            bw.copy(b0, sq); vector<Pair> rest = *pool;
            for (int c = 0; c < size; c++) { int at = 0; double top = -1e300;
                for (size_t a = 0; a < rest.size(); a++) { double x = bw.score(rest[a].first, rest[a].second, rule); if (x > top + EPS) { top = x; at = a; } }
                bw.add(rest[at].first, rest[at].second, 1, sq); S.push_back(rest[at]); rest.erase(rest.begin() + at); }
            for (int s = 0; s < exchange && !rest.empty(); s++) { tried++;
                int k = (s % 3 == 0 || rest.size() < 2 || S.size() < 2) ? 1 : 2; int x[2], y[2]; Pair ch[4]; double sg[4];
                draw(g, S.size(), k, x); draw(g, rest.size(), k, y);
                for (int a = 0; a < k; a++) { ch[a] = S[x[a]]; sg[a] = -1; ch[k + a] = rest[y[a]]; sg[k + a] = 1; }
                if (bw.gain(ch, sg, 2 * k, rule) > EPS) for (int a = 0; a < k; a++) {
                    bw.add(rest[y[a]].first, rest[y[a]].second, 1, sq); bw.add(S[x[a]].first, S[x[a]].second, -1, sq); std::swap(S[x[a]], rest[y[a]]); } }
            return true;
        }
        tmp = t0; if (size == 1) {
            Pair p; Tester::Op op; if (!pick_block(tmp, b0, rule, g, p, op)) return false;
            S.push_back(p); note(tmp); return true; }
        bw.copy(b0, sq); Tester::Op op;
        for (int c = 0; c < size; c++) { Pair p;
            if (!pick_block(tmp, bw, rule, g, p, op)) return false;
            tmp.commit(p.first, p.second, op); bw.add(p.first, p.second, 1, sq); S.push_back(p); }
        note(tmp);
        if (t0.all && size == t0.r) return true;
        bool closes = size == t0.r;                   // S completes the quota: only degrees matter
        static thread_local uint8_t in[ME][ME]; int deg[ME], m = t0.m;
        for (int a = 0; a < m; a++) { for (int b = 0; b < m; b++) in[a][b] = t0.st[a][b] == 1; deg[a] = t0.dH[a]; }
        for (auto& p : S) { in[p.first][p.second] = in[p.second][p.first] = 2; deg[p.first]++; deg[p.second]++; }
        int lo = closes ? t0.L : 0;
        for (int s = 0; s < exchange; s++) { tried++;
            int k = (s % 3 == 0 || size < 2) ? 1 : 2, x[2]; draw(g, size, k, x); Pair nw[2]; bool ok = true;
            if (k == 2 && s % 3 == 1) {               // ab,cd -> ac,bd
                int a = S[x[0]].first, b = S[x[0]].second, c = S[x[1]].first, d = S[x[1]].second; if (g.u() < .5) std::swap(c, d);
                nw[0] = {std::min(a, c), std::max(a, c)}; nw[1] = {std::min(b, d), std::max(b, d)}; ok = a != c && b != d && !in[a][c] && !in[b][d] && nw[0] != nw[1];
            } else for (int a = 0; a < k && ok; a++) { ok = false;
                for (int tr = 0; tr < 8 && !ok; tr++) { int i = g.below(m), j = g.below(m); if (i == j || in[i][j]) continue;
                    nw[a] = {std::min(i, j), std::max(i, j)}; ok = !(a == 1 && nw[1] == nw[0]); } }
            if (!ok) continue;
            for (int a = 0; a < k; a++) { deg[S[x[a]].first]--; deg[S[x[a]].second]--; deg[nw[a].first]++; deg[nw[a].second]++; }
            auto fits = [&](const Pair& p) { return deg[p.first] <= t0.U && deg[p.second] <= t0.U && deg[p.first] >= lo && deg[p.second] >= lo; };
            for (int a = 0; a < k && ok; a++) ok = fits(nw[a]) && fits(S[x[a]]);
            if (ok) { Pair ch[4]; double sg[4]; for (int a = 0; a < k; a++) { ch[a] = S[x[a]]; sg[a] = -1; ch[k + a] = nw[a]; sg[k + a] = 1; }
                ok = bw.gain(ch, sg, 2 * k, rule) > EPS; }
            if (ok && !closes && !t0.open) {          // certify a completion of the exchanged batch
                Tester c = t0; for (int z = 0; z < size && ok; z++) { Pair p = S[z]; for (int a = 0; a < k; a++) if (x[a] == z) p = nw[a];
                    ok = c.feasible(p.first, p.second, op); if (ok) c.commit(p.first, p.second, op); } note(c); }
            if (ok) for (int a = 0; a < k; a++) { Pair o = S[x[a]]; bw.add(nw[a].first, nw[a].second, 1, sq); bw.add(o.first, o.second, -1, sq);
                in[o.first][o.second] = in[o.second][o.first] = 0; in[nw[a].first][nw[a].second] = in[nw[a].second][nw[a].first] = 2; S[x[a]] = nw[a]; }
            else for (int a = 0; a < k; a++) { deg[S[x[a]].first]++; deg[S[x[a]].second]++; deg[nw[a].first]--; deg[nw[a].second]--; }
        }
        return true;
    }
    int unresolved = 0; void note(Tester& t) { unresolved = std::max(unresolved, t.unresolved); }
    static void draw(Rng& g, int n, int k, int* x) { x[0] = g.below(n); if (k == 2) { x[1] = g.below(n - 1); if (x[1] >= x[0]) x[1]++; } }

    // stop_at_connection: Stage 1 only, for connectivity studies.
    void run(const Policy& p, Result& out, bool stop_at_connection) {
        auto tic = std::chrono::steady_clock::now(); double* o = out.v; std::fill(o, o + 24, NAN);
        int n = e.n, t = 0, s2 = 0, forced = 0, conn = -1, sw = -1, swk = -1, tried = 0, target = 0, nopair = 0, full = 0; unresolved = 0;
        md.init(n); md.strict = strict_fit; cc.init(n); low.warm = false;
        double expo[NM] = {0}; bool stage2 = false, model_rule = p.rule <= R_CONN, fitted = false; int status = OK;
        bool metric_trigger = p.trigger >= T_A && p.trigger <= T_W; bool want_path = path != nullptr;
        vector<double> prev; Rng g{0, w.first_ties}; Tester::Op op; vector<Pair> S, B;
        auto check = [&](int finished, bool answered) -> bool {   // returns false on numerical failure
            if (cc.parts > 1) return true;
            if (conn < 0) conn = t;
            double mn = expo[0]; for (int i = 1; i < n; i++) mn = std::min(mn, expo[i]);
            double met[8] = {double(t), double(finished), mn, NAN, NAN, NAN, NAN, NAN};
            if (answered && ((stage2 && model_rule) || (!stage2 && (metric_trigger || want_path)))) {
                if (!md.fit(!fitted)) return false; fitted = true;
                if (!stage2) {
                    double tr = 0, vm = 0; for (int i = 0; i < n; i++) tr += md.S[i * NM + i];
                    for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) vm = std::max(vm, md.S[i * NM + i] + md.S[j * NM + j] - 2 * md.S[i * NM + j]);
                    low.update(md.S, n, 4); double ld = 0; { Model& q = md; q.eval(q.beta, true); ld = q.logdet; }
                    met[3] = tr / n; met[4] = vm; met[5] = ld / (n - 1); met[6] = low.lambda2();
                    if (!prev.empty()) { double d = 0; for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) d = std::max(d, std::fabs(md.wt[i * NM + j] - prev[i * n + j])); met[7] = d; }
                    prev.resize(n * n); for (int i = 0; i < n; i++) for (int j = 0; j < n; j++) prev[i * n + j] = md.wt[i * NM + j];
                }
            }
            if (want_path) path->insert(path->end(), met, met + 8);
            if (stage2) return true;
            bool go = false; double th = p.theta;
            switch (p.trigger) {
                case T_CONNECTED: go = true; break;
                case T_EXP: go = mn >= th - EPS; break;
                case T_TESTERS: go = finished >= th - EPS; break;
                case T_A: go = met[3] <= th + EPS; break; case T_V: go = met[4] <= th + EPS; break;
                case T_D: go = met[5] >= th - EPS; break; case T_CONN: go = met[6] >= th - EPS; break;
                case T_W: go = met[7] <= th + EPS; break; default: break;
                case 100: go = t >= th; break;        // switch at a response count fixed in advance
            }
            if (go) { stage2 = true; sw = t; swk = finished;
                if (model_rule && !fitted) { if (!md.fit(true)) return false; fitted = true; } low.warm = false; }
            return true;
        };
        for (int k = 0; k < e.K && status == OK; k++) {
            const vector<int>& E = w.sets[k]; int m = E.size(); ts.unresolved = 0;
            ts.make(m, e.M, e.lower, e.upper); target += ts.q; nopair += ts.q == 0; full += ts.q > 0 && ts.all;
            if (ts.q == 0) { if (p.trigger == T_TESTERS || p.trigger == 100 || want_path) if (!check(k + 1, false)) status = NUMERIC; continue; }
            bool win = false; Pair last{0, 0};
            while (ts.r > 0 && status == OK) {
                int left = ts.r, size = p.batch == 0 ? left : std::min(p.batch, left); B.clear();
                g.s = w.tie.raw(k, ts.q - left);
                bool planned = stage2 && (p.rule == R_A || p.rule == R_D);
                if (planned) {
                    bk.load(md, E, p.rule == R_A); int horizon = p.scope ? left : size;
                    if (!plan(ts, bk, horizon, p.rule, g, S, tried, nullptr)) { status = ALLOCATION; break; }
                    if (horizon == left) ts.adopt(S);
                    if (horizon == size) B = S; else plan(ts, bk, size, p.rule, g, B, tried, &S);
                } else {
                    // One pair at a time with temporary exposure, graph and information.
                    Tester t2 = ts; double ex[ME]; double nn[ME][ME]; int lab[NM];
                    for (int a = 0; a < m; a++) { ex[a] = expo[E[a]]; lab[a] = cc.id[E[a]]; for (int b = 0; b < m; b++) nn[a][b] = md.N[E[a] * NM + E[b]]; }
                    int rule = stage2 ? p.rule : -1; static thread_local Model tm;
                    if (stage2 && rule <= R_CONN) { bk.load(md, E, false);
                        if (rule == R_CONN) { tm.n = n; std::memcpy(tm.S, md.S, sizeof md.S); std::memcpy(tm.wt, md.wt, sizeof md.wt); low.update(tm.S, n, 5); } }
                    for (int c = 0; c < size; c++) { Pair q; bool ok;
                        g.s = w.tie.raw(k, ts.q - left + c);
                        if (stage2 ? rule == R_RANDOM : p.stage1 == S1_RANDOM) ok = pick(t2, [&](int, int) { return 0.; }, g, q, op);
                        else if (!stage2) { bool cn = p.stage1 != S1_EXPOSURE, ct = p.stage1 == S1_COUNT, jn = p.stage1 == S1_JOIN;
                            ok = pick_key(t2, [&](int a, int b) { double x = ex[a] + ex[b], c = nn[a][b];
                                return (cn && lab[a] == lab[b] ? 1e12 : 0) + (jn ? 0 : ct ? c * 1e5 + x : x * 1e5 + c); }, g, q, op); }
                        else if (rule == R_EXP) ok = pick_key(t2, [&](int a, int b) { return ex[a] + ex[b]; }, g, q, op);
                        else if (rule == R_CONN) {
                            vector<double> ub(m * m);   // first-order value bounds the gain from above
                            for (int a = 0; a < m; a++) for (int b = a + 1; b < m; b++) { double d = low.V[0][E[a]] - low.V[0][E[b]]; ub[a * m + b] = bk.w[a * ME + b] * d * d; }
                            double l0 = low.lambda2(); double cur = -1;
                            vector<std::pair<double, int>> od; for (int a = 0; a < m; a++) for (int b = a + 1; b < m; b++) if (t2.available(a, b)) od.push_back({-ub[a * m + b], a * m + b});
                            std::sort(od.begin(), od.end()); vector<double> ex2(m * m, -1);
                            for (auto& z : od) { if (-z.first <= cur) break; int a = z.second / m, b = z.second % m; const double *x = tm.S + E[a] * NM, *y = tm.S + E[b] * NM;
                                double sq = 0; for (int l = 0; l < n; l++) sq += (x[l] - y[l]) * (x[l] - y[l]);
                                double v = low.raised(E[a], E[b], bk.w[a * ME + b], bk.v(a, b), sq) - l0; ex2[z.second] = v;
                                if (v > cur) { Tester::Op o2; if (t2.feasible(a, b, o2)) cur = v; } }
                            ok = pick(t2, [&](int a, int b) { return ex2[a * m + b]; }, g, q, op);
                        } else ok = pick_block(t2, bk, rule, g, q, op);
                        if (!ok) { status = ALLOCATION; break; }
                        t2.commit(q.first, q.second, op); B.push_back(q); if (c + 1 == size) break;
                        int a = q.first, b = q.second; ex[a]++; ex[b]++; nn[a][b]++; nn[b][a]++;
                        if (lab[a] != lab[b]) { int x = lab[b], y = lab[a]; for (int l = 0; l < m; l++) if (lab[l] == x) lab[l] = y; }
                        if (stage2 && rule == R_V) bk.add(a, b, 1, false);
                        if (stage2 && rule == R_CONN) { int i = E[a], j = E[b]; double w0 = tm.wt[i * NM + j], v = tm.S[i * NM + i] + tm.S[j * NM + j] - 2 * tm.S[i * NM + j], cf = w0 / (1 + w0 * v);
                            alignas(64) double u[NM]; for (int l = 0; l < n; l++) u[l] = tm.S[i * NM + l] - tm.S[j * NM + l];
                            for (int r = 0; r < n; r++) for (int l = 0; l < n; l++) tm.S[r * NM + l] -= cf * u[r] * u[l];
                            low.update(tm.S, n, 8);
                            for (int x = 0; x < m; x++) for (int y = 0; y < m; y++) bk.S[x * ME + y] = tm.S[E[x] * NM + E[y]]; }
                    }
                    note(t2);
                }
                if (status != OK) break;
                for (auto& q : B) {
                    if (!ts.feasible(q.first, q.second, op)) { status = ALLOCATION; break; }
                    if (probe) { int c = 0; Tester::Op o2; for (int a = 0; a < m && c < 2; a++) for (int b = a + 1; b < m && c < 2; b++) c += ts.feasible(a, b, o2); forced += c == 1; }
                    ts.commit(q.first, q.second, op);
                    int i = E[q.first], j = E[q.second]; win = respond(w, k, i, j); last = {i, j};
                    md.add(i, j, win); expo[i]++; expo[j]++; cc.join(i, j); t++; s2 += stage2;
                    if (log) { log->push_back(k); log->push_back(i); log->push_back(j); log->push_back(win); log->push_back(stage2); }
                }
                note(ts); if (status != OK) break;
                if (stop_at_connection && cc.parts == 1) { conn = t; goto done; }
                if (B.size() == 1 && fitted && stage2 && model_rule && !strict_fit) md.nudge(last.first, last.second, win);
                if (!check(k + (ts.r == 0), true)) status = NUMERIC;
            }
            if (status == OK && !ts.valid()) status = ALLOCATION;
        }
        if (status == OK && cc.parts > 1) status = DISCONNECTED;
        if (status == OK && !stop_at_connection) {
            if (!md.restart(strict_fit ? 1e-11 : 1e-9)) status = NUMERIC;
            else { double mb = 0; for (int i = 0; i < n; i++) mb += md.beta[i]; mb /= n; md.fits++;
                double se = 0, xy = 0, xx = 0, yy = 0; vector<double> h(n);
                for (int i = 0; i < n; i++) { h[i] = md.beta[i] - mb; double d = h[i] - w.beta[i]; se += d * d; xy += h[i] * w.beta[i]; xx += w.beta[i] * w.beta[i]; yy += h[i] * h[i]; }
                o[O_MSE] = se / n; o[O_SLOPE] = xy / xx; o[O_MSEADJ] = (xx - xy * xy / yy) / n; o[O_SPREAD] = std::sqrt(yy / n);
                double mae = 0; int K = std::min(10, std::max(1, n >= 30 ? 10 : 3)), hit = 0;
                for (int i = 0; i < n; i++) { double a = 1, b = 1; int oa = 0, ob = 0; for (int j = 0; j < n; j++) if (j != i) {
                    a += w.beta[j] > w.beta[i] ? 1 : w.beta[j] == w.beta[i] ? .5 : 0; b += h[j] > h[i] ? 1 : h[j] == h[i] ? .5 : 0;
                    oa += w.beta[j] > w.beta[i] || (w.beta[j] == w.beta[i] && j < i); ob += h[j] > h[i] || (h[j] == h[i] && j < i); }
                    mae += std::fabs(a - b); hit += oa < K && ob < K; }
                o[O_MAE] = mae / n; o[O_TOP] = double(hit) / K;
                if (estimate) std::copy(h.begin(), h.end(), estimate); }
        }
    done:
        o[O_STATUS] = stop_at_connection ? (cc.parts == 1 ? OK : status == OK ? DISCONNECTED : status) : status;
        o[O_T] = t; o[O_CONN] = conn; o[O_SWITCH] = sw; o[O_SWTEST] = swk; o[O_S2] = s2; o[O_FITS] = md.fits; o[O_FORCED] = forced;
        double mn = expo[0]; for (int i = 1; i < n; i++) mn = std::min(mn, expo[i]); o[O_MINEXP] = mn; o[O_UNRES] = unresolved; o[O_EXCH] = tried;
        o[O_NOPAIR] = nopair; o[O_FULL] = full; o[O_TARGET] = target;
        o[O_SEC] = std::chrono::duration<double>(std::chrono::steady_clock::now() - tic).count();
    }
};

Env unpack(const double* x, const double* counts) {
    return Env{int(x[0]), int(x[1]), int(x[2]), int(x[3]), int(x[4]), x[5], x[6], x[7], int(x[8]), x[9], counts, int64_t(x[10])};
}
}  // namespace

extern "C" {
int out_columns() { return 24; }

// env: n K M lower upper mu sigma gamma dist span truth_rep.  policies: 6 numbers each.
// mode: 1 stop at connection, 2 count forced choices, 4 first ties and strict fits (tests).
int simulate(const double* env, const double* counts, const double* pol, int np, uint64_t seed, uint64_t rep,
             int exchange, int mode, double* out, double* est) {
    Env e = unpack(env, counts); World w(seed, rep); if (!generate(e, seed, rep, w)) return 1;
    w.first_ties = mode & 4; auto s = new Survey(e, w, exchange, mode & 4); s->probe = mode & 2;
    vector<int> same(np, -1); vector<double> path;
    // Policies that share Stage 1 and batch size differ only in when they switch. Metric-based
    // triggers are evaluated once on the common Stage 1 path; equal switch times run once.
    struct Path { int s1, b; vector<double> v; }; vector<Path> paths; vector<Policy> ps(np); vector<double> when(np, NAN);
    for (int i = 0; i < np; i++) { const double* q = pol + 6 * i; ps[i] = Policy{int(q[0]), int(q[1]), q[2], int(q[3]), int(q[4]), int(q[5])}; }
    if (!(mode & 5)) for (int i = 0; i < np; i++) if (ps[i].trigger >= T_A && ps[i].trigger <= T_W) {
        Path* P = nullptr; for (auto& z : paths) if (z.s1 == ps[i].stage1 && z.b == ps[i].batch) P = &z;
        if (!P) { paths.push_back({ps[i].stage1, ps[i].batch, {}}); P = &paths.back(); Result r; s->path = &P->v;
            Policy pp{ps[i].stage1, T_NEVER, 0, R_RANDOM, 0, ps[i].batch}; s->run(pp, r, false); s->path = nullptr; } }
    for (auto& z : paths) for (int i = 0; i < np; i++) if (z.s1 == ps[i].stage1 && z.b == ps[i].batch && ps[i].trigger != T_CONNECTED && ps[i].trigger != T_NEVER) {
        double th = ps[i].theta; when[i] = 1e18;
        for (size_t a = 0; a + 8 <= z.v.size(); a += 8) { const double* m = &z.v[a]; bool go = false;
            switch (ps[i].trigger) { case T_EXP: go = m[2] >= th - EPS; break; case T_TESTERS: go = m[1] >= th - EPS; break;
                case T_A: go = m[3] <= th + EPS; break; case T_V: go = m[4] <= th + EPS; break; case T_D: go = m[5] >= th - EPS; break;
                case T_CONN: go = m[6] >= th - EPS; break; case T_W: go = m[7] <= th + EPS; break; }
            if (go) { when[i] = m[0]; break; } } }
    for (int i = 0; i < np; i++) { Policy p = ps[i]; if (std::isfinite(when[i])) { p.trigger = 100; p.theta = when[i]; }
        int dup = -1; for (int j = 0; j < i && dup < 0; j++) if (std::isfinite(when[i]) && when[j] == when[i] && ps[j].stage1 == ps[i].stage1 && ps[j].rule == ps[i].rule && ps[j].scope == ps[i].scope && ps[j].batch == ps[i].batch) dup = j;
        if (dup >= 0) { std::memcpy(out + 24 * i, out + 24 * dup, 24 * 8); if (est) std::memcpy(est + e.n * i, est + e.n * dup, e.n * 8); continue; }
        Result r; s->estimate = est ? est + e.n * i : nullptr; s->run(p, r, mode & 1); std::memcpy(out + 24 * i, r.v, 24 * 8); }
    delete s; return 0;
}
// Transition metrics along Stage 1: rows of t, finished testers, min exposure, A, v, D, lambda2, w change.
int stage1_path(const double* env, const double* counts, int s1, int batch, uint64_t seed, uint64_t rep, double* out, int cap) {
    Env e = unpack(env, counts); World w(seed, rep); if (!generate(e, seed, rep, w)) return -1;
    auto s = new Survey(e, w, 64, false); vector<double> v; s->path = &v; Result r; s->run(Policy{s1, T_NEVER, 0, R_RANDOM, 0, batch}, r, false);
    int k = std::min<int>(cap, v.size() / 8); std::memcpy(out, v.data(), k * 64); delete s; return k;
}
// World and decision log for comparison with the Python reference.
int world(const double* env, const double* counts, uint64_t seed, uint64_t rep, double* beta, uint8_t* sets, double* u) {
    Env e = unpack(env, counts); World w(seed, rep); if (!generate(e, seed, rep, w)) return 1;
    std::copy(w.beta.begin(), w.beta.end(), beta);
    for (int k = 0; k < e.K; k++) { for (int i : w.sets[k]) sets[k * e.n + i] = 1;
        if (u) for (int i = 0; i < e.n; i++) for (int j = i + 1; j < e.n; j++) u[(k * e.n + i) * e.n + j] = w.resp.u(k, i, j); }
    return 0;
}
int trace(const double* env, const double* counts, const double* q, uint64_t seed, uint64_t rep, int exchange, int mode, int* log, int cap, double* out) {
    Env e = unpack(env, counts); World w(seed, rep); if (!generate(e, seed, rep, w)) return -1; w.first_ties = mode & 4;
    auto s = new Survey(e, w, exchange, mode & 4); s->probe = mode & 2; vector<int> v; s->log = &v; Result r;
    s->run(Policy{int(q[0]), int(q[1]), q[2], int(q[3]), int(q[4]), int(q[5])}, r, mode & 1); std::memcpy(out, r.v, 24 * 8);
    int k = std::min<int>(cap, v.size()); std::copy(v.begin(), v.begin() + k, log); delete s; return v.size() / 5;
}
}
