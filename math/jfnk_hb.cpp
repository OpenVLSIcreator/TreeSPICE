#include "math/jfnk_hb.h"

#include <algorithm>
#include <cmath>

namespace acutesim {

namespace {

double norm2(const std::vector<double>& v) {
    double s = 0.0;
    for (double a : v) s += a * a;
    return std::sqrt(s);
}

double dot(const std::vector<double>& a, const std::vector<double>& b) {
    double s = 0.0;
    for (size_t i = 0; i < a.size(); ++i) s += a[i] * b[i];
    return s;
}

// Re-orthonormalize recycled subspace C = J*U so cols of C remain orthonormal across Newton updates.
void refreshRecycle(const std::vector<std::vector<double>>& Uin,
                    std::vector<std::vector<double>>& U,
                    std::vector<std::vector<double>>& C,
                    const std::function<void(const std::vector<double>&, std::vector<double>&)>& applyJ,
                    int maxRec) {
    U.clear();
    C.clear();
    const int kMax = std::min((int)Uin.size(), maxRec);
    for (int k = 0; k < kMax; ++k) {
        std::vector<double> u = Uin[k];
        std::vector<double> c(u.size(), 0.0);
        applyJ(u, c);
        for (size_t j = 0; j < C.size(); ++j) {
            const double alpha = dot(C[j], c);
            for (size_t i = 0; i < c.size(); ++i) {
                c[i] -= alpha * C[j][i];
                u[i] -= alpha * U[j][i];
            }
        }
        const double cn = norm2(c);
        if (cn > 1e-12) {
            const double inv = 1.0 / cn;
            for (double& v : c) v *= inv;
            for (double& v : u) v *= inv;
            C.push_back(std::move(c));
            U.push_back(std::move(u));
        }
    }
}

}  // namespace

JfnkResult solveJfnk(const std::vector<double>& x0,
                     const ResidualFn& residual,
                     const JvpFn& jvp,
                     const PrecondFn& precond,
                     const JfnkOptions& opts) {
    JfnkResult res;
    const size_t n = x0.size();
    if (n == 0 || !residual) return res;

    res.x = x0;
    std::vector<double> f(n, 0.0), fTrial(n, 0.0), rhs(n, 0.0), dx(n, 0.0);
    std::vector<double> fp(n, 0.0), fm(n, 0.0), xp(n, 0.0), xm(n, 0.0);
    std::vector<std::vector<double>> recU, recC, nextU;

    auto evalJvp = [&](const std::vector<double>& x, const std::vector<double>& v, std::vector<double>& jv) {
        ++res.totalJvpCalls;
        if (jvp) {
            jvp(x, v, jv);
            return;
        }
        const double vn = norm2(v);
        if (!(vn > 0.0)) { jv.assign(n, 0.0); return; }
        const double xn = std::max(1.0, norm2(x));
        const double eps = 1e-6 * xn / vn;
        for (size_t i = 0; i < n; ++i) {
            xp[i] = x[i] + eps * v[i];
            xm[i] = x[i] - eps * v[i];
        }
        residual(xp, fp);
        residual(xm, fm);
        jv.resize(n);
        const double inv = 1.0 / (2.0 * eps);
        for (size_t i = 0; i < n; ++i) jv[i] = (fp[i] - fm[i]) * inv;
    };

    residual(res.x, f);
    double fn = norm2(f);
    res.residualNorm = fn;
    if (fn <= opts.newtonTol) {
        res.converged = true;
        return res;
    }

    for (int it = 0; it < opts.maxNewtonIters; ++it) {
        for (size_t i = 0; i < n; ++i) rhs[i] = -f[i];
        auto applyJ = [&](const std::vector<double>& v, std::vector<double>& jv) { evalJvp(res.x, v, jv); };

        // Apply recycled subspace deflation (GCRO-DR projection).
        dx.assign(n, 0.0);
        std::vector<double> r = rhs;
        if (!recU.empty() && opts.maxRecycle > 0) {
            nextU = recU;
            refreshRecycle(nextU, recU, recC, applyJ, opts.maxRecycle);
            for (size_t j = 0; j < recC.size(); ++j) {
                const double g = dot(recC[j], r);
                for (size_t i = 0; i < n; ++i) {
                    dx[i] += g * recU[j][i];
                    r[i] -= g * recC[j][i];
                }
            }
        }
        res.recycledVectors = (int)recU.size();

        // Deflated restarted right-preconditioned GMRES on (I - C C^T) J M^{-1} y = r.
        const double beta = norm2(r);
        if (beta > 0.0) {
            const int m = std::max(1, opts.gmresRestart);
            std::vector<std::vector<double>> V(m + 1, std::vector<double>(n, 0.0));
            std::vector<std::vector<double>> Z(m, std::vector<double>(n, 0.0));
            std::vector<std::vector<double>> H(m + 1, std::vector<double>(m, 0.0));
            std::vector<double> cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0);
            g[0] = beta;
            for (size_t i = 0; i < n; ++i) V[0][i] = r[i] / beta;

            std::vector<double> w(n, 0.0);
            int jDone = 0;
            for (int j = 0; j < m; ++j) {
                if (precond) precond(V[j], Z[j]);
                else Z[j] = V[j];
                applyJ(Z[j], w);
                // Deflate against recycled C.
                for (size_t q = 0; q < recC.size(); ++q) {
                    const double proj = dot(recC[q], w);
                    for (size_t i = 0; i < n; ++i) w[i] -= proj * recC[q][i];
                }
                for (int i = 0; i <= j; ++i) {
                    const double h = dot(V[i], w);
                    H[i][j] = h;
                    for (size_t k = 0; k < n; ++k) w[k] -= h * V[i][k];
                }
                const double hn = norm2(w);
                H[j + 1][j] = hn;
                jDone = j + 1;
                if (hn > 0.0) {
                    const double inv = 1.0 / hn;
                    for (size_t k = 0; k < n; ++k) V[j + 1][k] = w[k] * inv;
                }
                for (int i = 0; i < j; ++i) {
                    const double tmp = cs[i] * H[i][j] + sn[i] * H[i + 1][j];
                    H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j];
                    H[i][j] = tmp;
                }
                const double d = std::hypot(H[j][j], H[j + 1][j]);
                if (d > 0.0) {
                    cs[j] = H[j][j] / d;
                    sn[j] = H[j + 1][j] / d;
                    H[j][j] = d;
                    H[j + 1][j] = 0.0;
                    const double gj = cs[j] * g[j];
                    g[j + 1] = -sn[j] * g[j];
                    g[j] = gj;
                } else {
                    cs[j] = 1.0;
                    sn[j] = 0.0;
                }
                if (std::abs(g[j + 1]) <= opts.krylovRelTol * beta || !(hn > 0.0)) break;
            }
            std::vector<double> y(jDone, 0.0);
            for (int i = jDone - 1; i >= 0; --i) {
                double s = g[i];
                for (int k = i + 1; k < jDone; ++k) s -= H[i][k] * y[k];
                if (std::abs(H[i][i]) > 0.0) y[i] = s / H[i][i];
            }
            std::vector<double> step(n, 0.0);
            for (int j = 0; j < jDone; ++j)
                for (size_t i = 0; i < n; ++i) step[i] += y[j] * Z[j][i];
            // Account for deflation correction: dx_rec = -U * C^T * J * step.
            if (!recU.empty()) {
                std::vector<double> jstep(n, 0.0);
                applyJ(step, jstep);
                for (size_t q = 0; q < recC.size(); ++q) {
                    const double proj = dot(recC[q], jstep);
                    for (size_t i = 0; i < n; ++i) step[i] -= proj * recU[q][i];
                }
            }
            for (size_t i = 0; i < n; ++i) dx[i] += step[i];

            // Recycle leading preconditioned search directions for the next Newton step.
            if (opts.maxRecycle > 0 && jDone > 0) {
                const int keep = std::min(jDone, opts.maxRecycle);
                recU.clear();
                for (int j = 0; j < keep; ++j) recU.push_back(std::move(Z[j]));
                res.recycledVectors = (int)recU.size();
            }
        }

        // Backtracking Armijo line search.
        double alpha = 1.0;
        bool accepted = false;
        std::vector<double> xNew(n);
        const int maxLs = opts.useLineSearch ? 8 : 1;
        for (int ls = 0; ls < maxLs; ++ls) {
            for (size_t i = 0; i < n; ++i) xNew[i] = res.x[i] + alpha * dx[i];
            residual(xNew, fTrial);
            const double fnNew = norm2(fTrial);
            if (std::isfinite(fnNew) && (!opts.useLineSearch || fnNew < fn || fnNew <= opts.newtonTol)) {
                res.x.swap(xNew);
                f.swap(fTrial);
                fn = fnNew;
                accepted = true;
                break;
            }
            alpha *= 0.5;
        }
        res.newtonIters = it + 1;
        res.residualNorm = fn;
        if (fn <= opts.newtonTol) {
            res.converged = true;
            return res;
        }
        if (!accepted) break;
    }
    return res;
}

}  // namespace acutesim
