#include "math/ei_integrator.h"

#include <algorithm>
#include <cmath>

namespace acutesim {

namespace {

std::vector<double> matMul(const std::vector<double>& A, const std::vector<double>& B, int n) {
    std::vector<double> C((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const double a = A[(size_t)i * n + k];
            if (a == 0.0) continue;
            for (int j = 0; j < n; ++j)
                C[(size_t)i * n + j] += a * B[(size_t)k * n + j];
        }
    return C;
}

bool solveMat(std::vector<double> A, std::vector<double> B, int n, std::vector<double>& X) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r)
            if (std::abs(A[(size_t)r * n + col]) > std::abs(A[(size_t)piv * n + col])) piv = r;
        if (!(std::abs(A[(size_t)piv * n + col]) > 1e-18)) return false;
        if (piv != col) {
            for (int j = 0; j < n; ++j) {
                std::swap(A[(size_t)col * n + j], A[(size_t)piv * n + j]);
                std::swap(B[(size_t)col * n + j], B[(size_t)piv * n + j]);
            }
        }
        const double diag = A[(size_t)col * n + col];
        for (int r = col + 1; r < n; ++r) {
            const double f = A[(size_t)r * n + col] / diag;
            for (int j = col; j < n; ++j) A[(size_t)r * n + j] -= f * A[(size_t)col * n + j];
            for (int j = 0; j < n; ++j) B[(size_t)r * n + j] -= f * B[(size_t)col * n + j];
        }
    }
    X.assign((size_t)n * n, 0.0);
    for (int i = n - 1; i >= 0; --i) {
        const double diag = A[(size_t)i * n + i];
        for (int j = 0; j < n; ++j) {
            double s = B[(size_t)i * n + j];
            for (int k = i + 1; k < n; ++k) s -= A[(size_t)i * n + k] * X[(size_t)k * n + j];
            X[(size_t)i * n + j] = s / diag;
        }
    }
    return true;
}

double infNorm(const std::vector<double>& A, int n) {
    double best = 0.0;
    for (int i = 0; i < n; ++i) {
        double row = 0.0;
        for (int j = 0; j < n; ++j) row += std::abs(A[(size_t)i * n + j]);
        best = std::max(best, row);
    }
    return best;
}

}  // namespace

bool denseMatrixExp(const std::vector<double>& A, int n, std::vector<double>& expA) {
    if (n <= 0 || A.size() != (size_t)n * n) return false;
    const double nrm = infNorm(A, n);
    int s = 0;
    if (nrm > 0.5) {
        s = std::max(0, static_cast<int>(std::ceil(std::log2(nrm / 0.5))));
        if (s > 40) return false;
    }
    const double scale = std::ldexp(1.0, -s);
    std::vector<double> As((size_t)n * n);
    for (size_t i = 0; i < As.size(); ++i) As[i] = A[i] * scale;

    // Padé(4,4): c = [1, 1/2, 3/28, 1/84, 1/1680]
    constexpr double c0 = 1.0, c1 = 0.5, c2 = 3.0 / 28.0, c3 = 1.0 / 84.0, c4 = 1.0 / 1680.0;
    const auto A2 = matMul(As, As, n);
    const auto A4 = matMul(A2, A2, n);
    std::vector<double> U((size_t)n * n, 0.0), V((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            const size_t idx = (size_t)i * n + j;
            const double id = (i == j) ? 1.0 : 0.0;
            U[idx] = c0 * id + c2 * A2[idx] + c4 * A4[idx];
            V[idx] = c1 * id + c3 * A2[idx];
        }
    }
    const auto AV = matMul(As, V, n);
    std::vector<double> N((size_t)n * n), D((size_t)n * n);
    for (size_t i = 0; i < N.size(); ++i) {
        N[i] = U[i] + AV[i];
        D[i] = U[i] - AV[i];
    }
    if (!solveMat(std::move(D), std::move(N), n, expA)) return false;
    for (int k = 0; k < s; ++k) expA = matMul(expA, expA, n);
    return true;
}

EiResult integrateExponentialConst(const std::vector<double>& J, int n,
                                   const std::vector<double>& x0,
                                   const std::vector<double>& uConst,
                                   double h, int steps) {
    EiResult res;
    if (n <= 0 || steps < 0 || !(h >= 0.0) || J.size() != (size_t)n * n ||
        (int)x0.size() != n || (int)uConst.size() != n)
        return res;
    // Augmented (n+1) x (n+1) matrix M = [[h*J, h*uConst], [0, 0]] avoids amplifying roundoff by ||u||.
    const int m = n + 1;
    std::vector<double> M((size_t)m * m, 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) M[(size_t)i * m + j] = h * J[(size_t)i * n + j];
        M[(size_t)i * m + n] = h * uConst[i];
    }
    std::vector<double> E;
    if (!denseMatrixExp(M, m, E)) return res;

    // Extract fixed input vector delta = h*phi1(h*J) * uConst directly from column n.
    std::vector<double> delta(n, 0.0);
    for (int i = 0; i < n; ++i) delta[i] = E[(size_t)i * m + n];
    res.states.reserve((size_t)steps + 1);
    res.states.push_back(x0);
    std::vector<double> cur = x0, next(n);
    for (int st = 0; st < steps; ++st) {
        for (int i = 0; i < n; ++i) {
            double s = delta[i];
            for (int j = 0; j < n; ++j) s += E[(size_t)i * m + j] * cur[j];
            next[i] = s;
        }
        cur.swap(next);
        res.states.push_back(cur);
    }
    res.ok = true;
    return res;
}

}  // namespace acutesim
