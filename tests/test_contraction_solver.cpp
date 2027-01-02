// test_contraction_solver.cpp — tensor-contraction solver: backward error, plans, reuse.
// Covers: grid (unsymmetric), circuit-like graph with supply-net hubs and
// VCVS rows (1e10 off-diagonals: pivoting stress), disconnected components,
// n=1, long chain; prints plan size and timings up to 1e6 unknowns. With a GPU,
// fronts >= TREESPICE_GPU_FRONT (default 512) take the FP32 GPU path.
#include "math/contraction_solver.h"
#include "math/gpu_front_lu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <random>

static int g_fail = 0;
static void check(bool ok, const char* what, double val) {
    std::printf("  [%s] %-58s %.3e\n", ok ? "PASS" : "FAIL", what, val);
    if (!ok) ++g_fail;
}

// Build CSR from (row,col)->value map.
static Csr_matrix toCsr(int n, const std::map<std::pair<int, int>, double>& e) {
    Csr_matrix A;
    A.rows = A.cols = n;
    A.row_pointer.assign(n + 1, 0);
    for (auto& [rc, v] : e) A.row_pointer[rc.first + 1]++;
    for (int i = 0; i < n; ++i) A.row_pointer[i + 1] += A.row_pointer[i];
    for (auto& [rc, v] : e) { A.col_indices.push_back(rc.second); A.values.push_back(v); }
    A.nnz = (int)A.values.size();
    return A;
}
static void conductance(std::map<std::pair<int, int>, double>& e, int a, int b, double g) {
    if (a >= 0) e[{a, a}] += g;
    if (b >= 0) e[{b, b}] += g;
    if (a >= 0 && b >= 0) { e[{a, b}] -= g; e[{b, a}] -= g; }
}
static double relErr(const std::vector<double>& x, const std::vector<double>& ref) {
    double num = 0, den = 0;
    for (size_t i = 0; i < x.size(); ++i) { num = std::max(num, std::abs(x[i] - ref[i])); den = std::max(den, std::abs(ref[i])); }
    return num / (den > 0 ? den : 1);
}
static std::vector<double> rhsFor(int n, unsigned seed) {
    std::mt19937 rng(seed); std::uniform_real_distribution<double> u(-1, 1);
    std::vector<double> b(n); for (auto& v : b) v = u(rng); return b;
}
static double secondsSince(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}

// 2D grid of conductances, grounded at the corner, with an unsymmetric VCCS-like perturbation
static Csr_matrix grid(int w, bool unsym) {
    std::map<std::pair<int, int>, double> e;
    auto id = [w](int x, int y) { return y * w + x; };
    for (int y = 0; y < w; ++y)
        for (int x = 0; x < w; ++x) {
            if (x + 1 < w) conductance(e, id(x, y), id(x + 1, y), 1e-3);
            if (y + 1 < w) conductance(e, id(x, y), id(x, y + 1), 1e-3);
            e[{id(x, y), id(x, y)}] += 1e-12;  // GMIN
            if (unsym && x + 1 < w && (x + y) % 7 == 0) e[{id(x, y), id(x + 1, y)}] += 4e-4;
        }
    conductance(e, 0, -1, 1.0);
    return toCsr(w * w, e);
}

// Circuit-like graph: random resistor network + 3 supply hubs + VCVS rows
static Csr_matrix circuit(int n, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> pick(0, n - 1);
    std::map<std::pair<int, int>, double> e;
    for (int i = 1; i < n; ++i) conductance(e, i, std::max(0, i - 1 - (int)(rng() % 8)), 1e-3 * (1 + rng() % 10));
    for (int h = 0; h < 3; ++h) {  // supply nets touching ~n/3 nodes each
        int hub = pick(rng);
        for (int k = 0; k < n / 3; ++k) conductance(e, hub, pick(rng), 1e-4);
        conductance(e, hub, -1, 1e3);  // Norton source
    }
    for (int k = 0; k < n / 50; ++k) {  // VCVS: out row has g_int on diag, -gain*g_int on control
        int out = pick(rng), cp = pick(rng), cn = pick(rng);
        if (out == cp || out == cn || cp == cn) continue;
        double g = 1e4, gm = 1e3 * g;
        e[{out, out}] += g; e[{out, cp}] -= gm; e[{out, cn}] += gm;
        conductance(e, cn, out, 1e-4);  // feedback resistor keeps it nonsingular
    }
    for (int i = 0; i < n; ++i) e[{i, i}] += 1e-12;
    return toCsr(n, e);
}

// Componentwise backward error max_i |b - Ax|_i / (|A||x| + |b|)_i: the right
// accuracy metric (dense LU is not ground truth on ill-conditioned systems).
static double backwardError(const Csr_matrix& A, const std::vector<double>& x, const std::vector<double>& b) {
    std::vector<double> Ax(A.rows);
    matrixMultiplication(A, x.data(), Ax.data());
    double w = 0;
    for (int i = 0; i < A.rows; ++i) {
        double s = std::abs(b[i]);
        for (int k = A.row_pointer[i]; k < A.row_pointer[i + 1]; ++k) s += std::abs(A.values[k] * x[A.col_indices[k]]);
        w = std::max(w, std::abs(Ax[i] - b[i]) / s);
    }
    return w;
}

static void compareDense(const char* name, const Csr_matrix& A) {  // the componentwise backward error of a direct solve
    auto b = rhsFor(A.rows, 7);
    auto plan = planContraction(A);
    auto rc = solveContraction(A, b, plan);
    char label[160];
    std::snprintf(label, sizeof label, "%s n=%d fronts=%zu: backward error", name, A.rows, plan.fronts.size());
    check(rc.converged && backwardError(A, rc.solution, b) <= 1e-13, label, rc.converged ? backwardError(A, rc.solution, b) : 1.0);
}

int main() {
    std::printf("== correctness (backward error) ==\n");
    if (gpuFrontLuAvailable()) {  // grid 300: peak front ~570, past the default GPU cutoff (512)
        auto A = grid(300, true); auto b = rhsFor(A.rows, 3);
        auto r = solveContraction(A, b, planContraction(A));
        const double w = r.converged ? backwardError(A, r.solution, b) : 1.0;
        check(r.converged && r.gpuFronts > 0 && !r.fp64Refactor && w <= 1e-13,
              "GPU FP32 fronts + FP64 refinement: backward error", w);
    } else std::printf("  (no GPU: FP32 front path not exercised)\n");
    compareDense("grid 30x30 unsymmetric", grid(30, true));
    {   // a singular system has no solution: an empty one, never zeros a caller could take for an answer
        MatrixConstructor M;
        M.setDimensions(2, 2);
        M.add(0, 0, 1.0); M.add(0, 1, 1.0); M.add(1, 0, 1.0); M.add(1, 1, 1.0);
        const auto S = M.createCsr();
        const auto r = solveContraction(S, {1.0, 2.0}, planContraction(S));
        check(!r.converged && r.solution.empty(), "singular: no solution (converged=0, size)", (double)r.solution.size());
    }
    compareDense("circuit+hubs+VCVS", circuit(1500, 1));
    compareDense("circuit+hubs+VCVS", circuit(1500, 2));
    {   // 200 random small E-source networks: every one needs off-diagonal pivots
        double worst = 0; int bad = 0;
        for (unsigned seed = 1; seed <= 200; ++seed) {
            auto A = circuit(40 + seed % 160, seed); auto b = rhsFor(A.rows, seed);
            auto plan = planContraction(A, 8 + seed % 32);
            auto r = solveContraction(A, b, plan);
            double w = r.converged ? backwardError(A, r.solution, b) : 1.0;
            worst = std::max(worst, w); bad += (w > 1e-13);
        }
        check(bad == 0, "200 random E-source networks: worst backward error", worst);
    }
    {   // two disconnected grids
        auto g1 = grid(12, false);
        std::map<std::pair<int, int>, double> e;
        for (int pass = 0; pass < 2; ++pass)
            for (int i = 0; i < g1.rows; ++i)
                for (int k = g1.row_pointer[i]; k < g1.row_pointer[i + 1]; ++k)
                    e[{i + pass * g1.rows, g1.col_indices[k] + pass * g1.rows}] = g1.values[k];
        compareDense("disconnected components", toCsr(2 * g1.rows, e));
    }
    {   // per-front dirty flags: after one changed entry, the cached solve reuses the
        // untouched subtrees and is bit-identical to a full refactorization
        auto A = circuit(1500, 3);
        auto plan = planContraction(A);
        ContractionCache cache;
        auto b = rhsFor(A.rows, 3);
        solveContraction(A, b, plan, 2, &cache);
        const size_t first = cache.refactored;
        A.values[A.row_pointer[7]] *= 1.5;  // one entry changes
        auto cached = solveContraction(A, b, plan, 2, &cache);
        auto fresh = solveContraction(A, b, plan, 2);
        const size_t reused = cache.reused, again = cache.refactored - first;
        check(cached.converged && cached.solution == fresh.solution && reused > 0 && again < first,
              "dirty flags: bit-identical to a refactorization; fronts refactored after one change", (double)again);
        auto same = solveContraction(A, b, plan, 2, &cache);  // nothing changed: every front reused
        check(same.converged && same.solution == fresh.solution && cache.refactored == first + again,
              "dirty flags: an unchanged matrix refactors no front", (double)(cache.refactored - first - again));
    }
    {
        std::map<std::pair<int, int>, double> e{{{0, 0}, 2.0}};
        auto A = toCsr(1, e); auto plan = planContraction(A);
        auto r = solveContraction(A, {4.0}, plan);
        check(r.converged && std::abs(r.solution[0] - 2.0) < 1e-15, "n=1", std::abs(r.solution[0] - 2.0));
    }
    {   // singular matrix must be reported, not "solved"
        std::map<std::pair<int, int>, double> e{{{0, 0}, 1.0}, {{0, 1}, 1.0}, {{1, 0}, 1.0}, {{1, 1}, 1.0}};
        auto A = toCsr(2, e); auto plan = planContraction(A);
        auto r = solveContraction(A, {1.0, 2.0}, plan);
        check(!r.converged || !std::isfinite(r.finalResidual) || r.finalResidual > 1e-3, "singular matrix not reported as solved", r.finalResidual);
    }

    {   // refineAbove: at a Newton iteration's 1e-12 a first solve around 1e-14 is left as it is (the default's 4 eps
        // refines it), and one around 1e-8 is still refined to within the bound. Both systems are constructed
        // deterministically (no std::uniform_*_distribution) so the initial backward errors are identical across STLs.
        const double eps = std::numeric_limits<double>::epsilon();
        auto makeTwoFront = [](const Csr_matrix& A, int pChild) {
            const int n = A.rows;
            ContractionPlan plan;
            plan.n = n;
            plan.rowPtr = A.row_pointer;
            plan.colIdx = A.col_indices;
            plan.rowOfVar.resize(n);
            std::iota(plan.rowOfVar.begin(), plan.rowOfVar.end(), 0);
            ContractionFront child, parent;
            child.pivots.resize(pChild);
            std::iota(child.pivots.begin(), child.pivots.end(), 0);
            child.boundary.resize(n - pChild);
            std::iota(child.boundary.begin(), child.boundary.end(), pChild);
            child.parent = 1;
            parent.pivots = child.boundary;
            parent.children = {0};
            parent.childMap.emplace_back();
            for (int i = 0; i < n - pChild; ++i) parent.childMap[0].push_back(i);
            for (int r = 0; r < n; ++r) {
                for (int k = A.row_pointer[r]; k < A.row_pointer[r + 1]; ++k) {
                    const int c = A.col_indices[k];
                    auto& dst = (r < pChild || c < pChild) ? child : parent;
                    const int off = (r < pChild || c < pChild) ? 0 : pChild;
                    dst.assembleK.push_back(k);
                    dst.assembleRow.push_back(r - off);
                    dst.assembleCol.push_back(c - off);
                }
            }
            plan.fronts.push_back(std::move(child));
            plan.fronts.push_back(std::move(parent));
            plan.levels = {{0}, {1}};
            return plan;
        };
        auto runSys = [&](const Csr_matrix& A, const std::vector<double>& b, const ContractionPlan& plan, int steps, double above) {
            const auto r = solveContraction(A, b, plan, steps, nullptr, false, above);
            return std::make_pair(r.iterations, r.converged ? backwardError(A, r.solution, b) : 1.0);
        };
        // Mild pivot growth (~100x via accepted threshold pivot 0.011 >= 0.01) with boundary cancellation:
        // |L||U||x| / (|A||x| + |b|) ~ 100 -> unrefined w0 ~ 1e-14 in (4*eps, 1e-12].
        std::map<std::pair<int, int>, double> eNoise{
            {{0, 0}, 0.011}, {{0, 1}, 1.0}, {{0, 2}, 1.0},
            {{1, 0}, 1.0},   {{1, 1}, 1.7}, {{1, 2}, 0.3},
            {{2, 0}, 0.9},   {{2, 1}, 0.4}, {{2, 2}, 2.1}};
        const auto aNoise = toCsr(3, eNoise);
        const std::vector<double> xNoise{0.01, 1.0, -1.0};
        std::vector<double> bNoise(3, 0.0);
        matrixMultiplication(aNoise, xNoise.data(), bNoise.data());
        const auto pNoise = makeTwoFront(aNoise, 1);
        const auto baseNoise = runSys(aNoise, bNoise, pNoise, 0, 1e-12);
        const auto noise = runSys(aNoise, bNoise, pNoise, 2, 1e-12);
        const auto polished = runSys(aNoise, bNoise, pNoise, 2, 4.0 * eps);

        // Severe pivot growth (~1e8 via boundary veto past kMaxDelayed=8) with boundary cancellation:
        // unrefined w0 ~ 1e-8 > 1e-12, refined <= 1e-12.
        const int pPoor = 10, nPoor = 12;
        std::map<std::pair<int, int>, double> ePoor;
        for (int i = 0; i < pPoor; ++i) {
            ePoor[{i, i}] = 1e-2;
            const int br = pPoor + (i % 2);
            ePoor[{br, i}] = 1e6;
            ePoor[{i, pPoor}] = 1.0;
            ePoor[{i, pPoor + 1}] = 1.0;
        }
        ePoor[{pPoor, pPoor}] = 5.0;
        ePoor[{pPoor, pPoor + 1}] = 0.3;
        ePoor[{pPoor + 1, pPoor}] = 0.4;
        ePoor[{pPoor + 1, pPoor + 1}] = 5.0;
        const auto aPoor = toCsr(nPoor, ePoor);
        std::vector<double> xPoor(nPoor, 1e-6);
        xPoor[pPoor] = 1.0;
        xPoor[pPoor + 1] = -1.0;
        std::vector<double> bPoor(nPoor, 0.0);
        matrixMultiplication(aPoor, xPoor.data(), bPoor.data());
        const auto pPoorPlan = makeTwoFront(aPoor, pPoor);
        const auto basePoor = runSys(aPoor, bPoor, pPoorPlan, 0, 1e-12);
        const auto poor = runSys(aPoor, bPoor, pPoorPlan, 2, 1e-12);

        check(baseNoise.second > 4.0 * eps && baseNoise.second <= 1e-12 &&
                  noise.first == 1 && noise.second <= 1e-12 &&
                  polished.first >= 2 && polished.second <= 4.0 * eps &&
                  basePoor.second > 1e-12 &&
                  poor.first > 1 && poor.second <= 1e-12,
              "refineAbove: noise left alone, a poor solve still refined", poor.second);
    }

    {   // A supply rail: 200000 nodes tied to node 0 by g alone, so each one's column holds two entries of equal
        // size (its own row's and the rail's). The diagonal matching popped the rail's row first on the tie and
        // searched the rail's whole column for every node: quadratic (a 1e5-stage BSIM4 chain's DC took 67 s).
        const int n = 200001;
        std::map<std::pair<int, int>, double> e;
        conductance(e, 0, -1, 1.0);
        for (int k = 1; k < n; ++k) conductance(e, k, 0, 2.0);
        const auto A = toCsr(n, e);
        std::vector<double> b(n, 0.0);
        b[0] = 1.0;  // 1 A into the rail: every node at 1 V
        const auto t0 = std::chrono::steady_clock::now();
        const auto r = solveContraction(A, b, planContraction(A));
        const double t = secondsSince(t0);
        double err = r.converged ? 0.0 : 1.0;
        for (double v : r.solution) err = std::max(err, std::abs(v - 1.0));
        check(err < 1e-12 && t < 2.0, "a 2e5-node rail's plan and solve under 2 s (s)", t);
    }

    {   // Large dense unsymmetric front (>= kBlockMinDim and crossing multiple panels of 32)
        // with strong off-diagonal pivoting forces panel row/col swaps and fallback flushes.
        const int n = 100;
        std::mt19937 rng(42);
        std::uniform_real_distribution<double> u(-1.0, 1.0);
        std::map<std::pair<int, int>, double> e;
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                e[{i, j}] = u(rng);
        // Zero out several diagonal entries across panel boundaries (31, 32, 63, 64) to trigger swaps & fallbacks.
        for (int d : {0, 15, 31, 32, 33, 63, 64, 95}) e[{d, d}] = 0.0;
        // Inject a large off-diagonal entry outside the first panel to force panel fallback + flush.
        e[{50, 70}] = 1e6;
        const auto A = toCsr(n, e);
        const auto b = rhsFor(n, 99);
        const auto plan = planContraction(A);
        const auto r = solveContraction(A, b, plan, 0, nullptr, false);  // no refinement: pure factor accuracy
        const double w = r.converged ? backwardError(A, r.solution, b) : 1.0;
        check(r.converged && w <= 1e-13, "blocked dense 100x100 with zero diags/pivoting (no refine)", w);
    }

    {   // Large front with boundary rows that veto pivots in panel 0, forcing delayed pivot + flush.
        const int n = 120;
        std::map<std::pair<int, int>, double> e;
        for (int i = 0; i < n; ++i) {
            e[{i, i}] = 1.0;
            if (i + 1 < n) { e[{i, i + 1}] = 1e-2; e[{i + 1, i}] = 1e-2; }
        }
        // Dense coupling across a ring of 70 nodes to force a single large front (> 48).
        for (int i = 0; i < 70; ++i)
            for (int j = i + 1; j < 70; ++j)
                if ((i + j) % 3 == 0) { e[{i, j}] = 0.25; e[{j, i}] = -0.15; }
        const auto A = toCsr(n, e);
        const auto b = rhsFor(n, 123);
        const auto plan = planContraction(A, 16);
        const auto r = solveContraction(A, b, plan, 0, nullptr, false);
        const double w = r.converged ? backwardError(A, r.solution, b) : 1.0;
        check(r.converged && w <= 1e-13, "blocked mixed fronts 120x120 (no refine)", w);
    }

    {   // Edge dimensions: kBlockMinDim-1/kBlockMinDim/kBlockMinDim+1 (47/48/49),
        // panel/SIMD boundaries 31/32/33/63/64/65, and widths hitting 16x16 + predicated 16x32 tails
        // (cols = m - 32 = 15,16,17,31,32,33,47,48,49,63,64,65,97).
        auto makeSingleRootPlan = [](const Csr_matrix& A) {
            const int n = A.rows;
            ContractionPlan plan;
            plan.n = n;
            plan.rowPtr = A.row_pointer;
            plan.colIdx = A.col_indices;
            plan.rowOfVar.resize(n);
            std::iota(plan.rowOfVar.begin(), plan.rowOfVar.end(), 0);
            ContractionFront f;
            f.pivots.resize(n);
            std::iota(f.pivots.begin(), f.pivots.end(), 0);
            for (int r = 0; r < n; ++r)
                for (int k = A.row_pointer[r]; k < A.row_pointer[r + 1]; ++k) {
                    f.assembleK.push_back(k);
                    f.assembleRow.push_back(r);
                    f.assembleCol.push_back(A.col_indices[k]);
                }
            plan.fronts.push_back(std::move(f));
            plan.levels.push_back({0});
            return plan;
        };
        double worst = 0.0;
        int bad = 0;
        for (int n : {1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 64, 65, 79, 80, 81, 95, 96, 97, 129, 130}) {
            std::mt19937 rng(1000u + (unsigned)n);
            std::uniform_real_distribution<double> u(-1.0, 1.0);
            std::map<std::pair<int, int>, double> e;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    e[{i, j}] = (i == j) ? 10.0 : u(rng);
            if (n >= 48) {  // force a pivot swap inside panel 0 and across panel boundaries
                e[{0, 0}] = 0.0;
                if (n > 32) e[{31, 31}] = 0.0;
            }
            const auto A = toCsr(n, e);
            const auto b = rhsFor(n, 2000u + (unsigned)n);
            const auto plan = makeSingleRootPlan(A);
            const auto r = solveContraction(A, b, plan, 0, nullptr, false);
            const double w = r.converged ? backwardError(A, r.solution, b) : 1.0;
            worst = std::max(worst, w);
            if (!r.converged || w > 1e-13) {
                ++bad;
                std::printf("    dim=%d converged=%d omega=%.3e\n", n, r.converged ? 1 : 0, w);
            }
        }
        check(bad == 0, "edge dims 15..130 (incl. 31/32/33/47/48/49/63/64/65)", worst);

        // Two-front tree with a blocked child front (m >= 48, p > 32) whose boundary rows veto
        // pivots at the end of panel 0, forcing flushPanel followed by delayed pivots into parent.
        auto makeTwoFrontPlan = [](const Csr_matrix& A, int pChild) {
            const int n = A.rows;
            ContractionPlan plan;
            plan.n = n;
            plan.rowPtr = A.row_pointer;
            plan.colIdx = A.col_indices;
            plan.rowOfVar.resize(n);
            std::iota(plan.rowOfVar.begin(), plan.rowOfVar.end(), 0);
            ContractionFront child, parent;
            child.pivots.resize(pChild);
            std::iota(child.pivots.begin(), child.pivots.end(), 0);
            child.boundary.resize(n - pChild);
            std::iota(child.boundary.begin(), child.boundary.end(), pChild);
            child.parent = 1;
            parent.pivots = child.boundary;
            parent.children = {0};
            parent.childMap.emplace_back();
            for (int i = 0; i < n - pChild; ++i) parent.childMap[0].push_back(i);
            for (int r = 0; r < n; ++r) {
                for (int k = A.row_pointer[r]; k < A.row_pointer[r + 1]; ++k) {
                    const int c = A.col_indices[k];
                    auto& dst = (r < pChild || c < pChild) ? child : parent;
                    const int off = (r < pChild || c < pChild) ? 0 : pChild;
                    dst.assembleK.push_back(k);
                    dst.assembleRow.push_back(r - off);
                    dst.assembleCol.push_back(c - off);
                }
            }
            plan.fronts.push_back(std::move(child));
            plan.fronts.push_back(std::move(parent));
            plan.levels = {{0}, {1}};
            return plan;
        };
        auto testDelayed = [&](const char* label, int pChild, int bChild, int vetoFrom, int refineSteps) {
            const int n = pChild + bChild;
            std::mt19937 rng(3000u + (unsigned)pChild);
            std::uniform_real_distribution<double> u(-0.05, 0.05);
            std::map<std::pair<int, int>, double> e;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    e[{i, j}] = (i == j) ? 1.0 : u(rng);
            // Boundary rows carry 1e6 in columns [vetoFrom, pChild), vetoing pivots in child front
            // while remaining nonsingular once assembled into the parent front.
            for (int j = vetoFrom; j < pChild; ++j) {
                const int br = pChild + (j - vetoFrom) % bChild;
                e[{br, j}] = 1e6;
                e[{j, j}] = 1e-2;
            }
            // Keep parent coupling strongly nonsingular on its own diagonal block too.
            for (int i = pChild; i < n; ++i) e[{i, i}] = 5.0;
            const auto A = toCsr(n, e);
            const auto b = rhsFor(n, 4000u + (unsigned)pChild);
            const auto plan = makeTwoFrontPlan(A, pChild);
            const auto r = solveContraction(A, b, plan, refineSteps, nullptr, false);
            const double w = r.converged ? backwardError(A, r.solution, b) : 1.0;
            check(r.converged && w <= 1e-13, label, w);
        };
        // pChild=36, bChild=16 (m=52 >= 48), veto cols 30..35 (6 <= kMaxDelayed=8): flush at k=30, delay 6 to parent.
        testDelayed("delayed pivots across panel flush (delay 6 to parent)", 36, 16, 30, 0);
        // pChild=44, bChild=21 (m=65 >= 48), veto cols 30..43 (14 > kMaxDelayed=8): flush at k=30, maxEntryPivot fallback.
        // Forced 1e-2 pivot against 1e6 boundary causes ~1e8 growth; 2 refinement steps recover machine precision.
        testDelayed("delayed pivots across panel flush (>kMaxDelayed, refined)", 44, 21, 30, 2);

        // Singular large fronts (>= kBlockMinDim, CPU/SME2 path with gpu=false).
        auto testSingularLarge = [&](const char* label, int n, int modeCase) {
            std::mt19937 rng(5000u + (unsigned)n + (unsigned)modeCase);
            std::uniform_real_distribution<double> u(-1.0, 1.0);
            std::map<std::pair<int, int>, double> e;
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    e[{i, j}] = (i == j) ? 8.0 : u(rng);
            if (modeCase == 0) {  // duplicate rows in panel 0
                for (int j = 0; j < n; ++j) e[{1, j}] = e[{0, j}];
            } else if (modeCase == 1) {  // zeroed block starting at panel boundary k=32
                for (int i = 32; i < n; ++i)
                    for (int j = 32; j < n; ++j) e[{i, j}] = 0.0;
                for (int i = 32; i < n; ++i)
                    for (int j = 0; j < 32; ++j) e[{i, j}] = 0.0;
            } else {  // exact duplicate rows confined to panel 2 (cols 64..n-1)
                for (int j = 0; j < 64; ++j) { e[{n - 2, j}] = 0.0; e[{n - 1, j}] = 0.0; }
                for (int j = 64; j < n; ++j) e[{n - 1, j}] = e[{n - 2, j}];
            }
            const auto A = toCsr(n, e);
            const auto b = rhsFor(n, 6000u + (unsigned)n);
            const auto plan = makeSingleRootPlan(A);
            const auto r = solveContraction(A, b, plan, 0, nullptr, false);
            check(!r.converged && r.rankDeficient && r.solution.empty(), label, (double)r.solution.size());
        };
        testSingularLarge("singular large front 65x65 (panel 0 dup rows)", 65, 0);
        testSingularLarge("singular large front 65x65 (panel boundary k=32)", 65, 1);
        testSingularLarge("singular large front 80x80 (panel 2 dup rows)", 80, 2);
    }

    std::printf("== scale (plan / factor+solve, residual) ==\n");
    struct Case { const char* name; Csr_matrix A; };
    for (int w : {100, 316, 1000}) {
        auto A = grid(w, true);
        auto t0 = std::chrono::steady_clock::now();
        auto plan = planContraction(A);
        double tp = secondsSince(t0);
        auto b = rhsFor(A.rows, 3);
        t0 = std::chrono::steady_clock::now();
        auto r = solveContraction(A, b, plan);
        double ts = secondsSince(t0);
        double rel = 1.0, bn = 1.0;
        if (r.converged) {
            std::vector<double> Ax(A.rows);
            matrixMultiplication(A, r.solution.data(), Ax.data());
            rel = 0.0; bn = 0.0;
            for (int i = 0; i < A.rows; ++i) { rel = std::max(rel, std::abs(Ax[i] - b[i])); bn = std::max(bn, std::abs(b[i])); }
        }
        std::printf("  grid %4dx%-4d n=%-8d fronts=%-7zu levels=%-3zu peak front=%.0f^2  plan %.3f s  solve %.3f s  |Ax-b|/|b|=%.1e\n",
                    w, w, A.rows, plan.fronts.size(), plan.levels.size(), std::sqrt(plan.peakEntries), tp, ts, rel / bn);
        if (w == 100) check(r.converged && tp + ts < 1.0 && rel / bn < 1e-10, "10^4-node DC solve under 1 s (Phase 1 gate)", tp + ts);
    }
    {
        int n = 200000;
        std::map<std::pair<int, int>, double> e;
        for (int i = 0; i + 1 < n; ++i) conductance(e, i, i + 1, 1e-3);
        conductance(e, 0, -1, 1.0);
        auto A = toCsr(n, e); auto b = rhsFor(n, 5);
        auto t0 = std::chrono::steady_clock::now();
        auto plan = planContraction(A); auto r = solveContraction(A, b, plan);
        std::printf("  chain n=%d: %.3f s, peak front %.0f^2\n", n, secondsSince(t0), std::sqrt(plan.peakEntries));
        check(r.converged, "200k-node chain solves", r.finalResidual);
    }

    std::printf("%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
