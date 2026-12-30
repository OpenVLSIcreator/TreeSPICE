#include "math/gmres_ir.h"

#include <algorithm>
#include <cmath>
#include <limits>

namespace acutesim {

namespace {

void csrMatvec(const Csr_matrix& A, const std::vector<double>& x, std::vector<double>& y) {
    const int n = A.rows;
    y.assign(n, 0.0);
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int p = A.row_pointer[i]; p < A.row_pointer[i + 1]; ++p)
            sum += A.values[p] * x[A.col_indices[p]];
        y[i] = sum;
    }
}

void csrMatvecF32(const Csr_matrix& A, const std::vector<float>& x, std::vector<float>& y) {
    const int n = A.rows;
    y.assign(n, 0.0f);
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        for (int p = A.row_pointer[i]; p < A.row_pointer[i + 1]; ++p)
            sum += A.values[p] * static_cast<double>(x[A.col_indices[p]]);
        y[i] = static_cast<float>(sum);
    }
}

double computeBackwardError(const Csr_matrix& A, const std::vector<double>& b,
                            const std::vector<double>& x, std::vector<double>& r) {
    const int n = A.rows;
    r.assign(n, 0.0);
    double omega = 0.0;
    for (int i = 0; i < n; ++i) {
        double sum = 0.0;
        double scale = std::abs(b[i]);
        for (int p = A.row_pointer[i]; p < A.row_pointer[i + 1]; ++p) {
            const double prod = A.values[p] * x[A.col_indices[p]];
            sum += prod;
            scale += std::abs(prod);
        }
        const double ri = b[i] - sum;
        r[i] = ri;
        if (!std::isfinite(ri)) return std::numeric_limits<double>::infinity();
        if (scale > 0.0) omega = std::max(omega, std::abs(ri) / scale);
        else if (ri != 0.0) return std::numeric_limits<double>::infinity();
    }
    return omega;
}

double norm2(const std::vector<double>& v) {
    double s = 0.0;
    for (double a : v) s += a * a;
    return std::sqrt(s);
}

template <class Scalar>
GmresIRResult runGmresCycle(const Csr_matrix& A,
                            const std::vector<double>& r0,
                            const std::function<void(const std::vector<double>&, std::vector<double>&)>& precond,
                            int m,
                            double relTol,
                            std::vector<double>& dxOut) {
    const int n = A.rows;
    GmresIRResult st;
    dxOut.assign(n, 0.0);
    const double betaD = norm2(r0);
    if (!(betaD > 0.0)) return st;

    std::vector<std::vector<Scalar>> V(m + 1, std::vector<Scalar>(n, Scalar(0)));
    std::vector<std::vector<Scalar>> Z(m, std::vector<Scalar>(n, Scalar(0)));
    std::vector<std::vector<double>> H(m + 1, std::vector<double>(m, 0.0));
    std::vector<double> cs(m, 0.0), sn(m, 0.0), g(m + 1, 0.0);
    g[0] = betaD;
    for (int i = 0; i < n; ++i) V[0][i] = static_cast<Scalar>(r0[i] / betaD);

    std::vector<double> tmpIn(n, 0.0), tmpOut(n, 0.0);
    std::vector<Scalar> w(n, Scalar(0));
    int jDone = 0;
    for (int j = 0; j < m; ++j) {
        for (int i = 0; i < n; ++i) tmpIn[i] = static_cast<double>(V[j][i]);
        precond(tmpIn, tmpOut);
        for (int i = 0; i < n; ++i) Z[j][i] = static_cast<Scalar>(tmpOut[i]);

        if constexpr (std::is_same_v<Scalar, float>) csrMatvecF32(A, Z[j], w);
        else csrMatvec(A, Z[j], w);

        // Modified Gram-Schmidt with full second reorthogonalization pass for FP32 robustness.
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i <= j; ++i) {
                double hij = 0.0;
                for (int k = 0; k < n; ++k) hij += static_cast<double>(w[k]) * static_cast<double>(V[i][k]);
                H[i][j] += hij;
                for (int k = 0; k < n; ++k) w[k] = static_cast<Scalar>(static_cast<double>(w[k]) - hij * static_cast<double>(V[i][k]));
            }
        }
        double wn2 = 0.0;
        for (int k = 0; k < n; ++k) wn2 += static_cast<double>(w[k]) * static_cast<double>(w[k]);
        const double hnext = std::sqrt(wn2);
        H[j + 1][j] = hnext;
        jDone = j + 1;
        if (hnext > 0.0) {
            const double inv = 1.0 / hnext;
            for (int k = 0; k < n; ++k) V[j + 1][k] = static_cast<Scalar>(static_cast<double>(w[k]) * inv);
        }

        // Apply previous Givens rotations.
        for (int i = 0; i < j; ++i) {
            const double tmp = cs[i] * H[i][j] + sn[i] * H[i + 1][j];
            H[i + 1][j] = -sn[i] * H[i][j] + cs[i] * H[i + 1][j];
            H[i][j] = tmp;
        }
        const double denom = std::hypot(H[j][j], H[j + 1][j]);
        if (denom > 0.0) {
            cs[j] = H[j][j] / denom;
            sn[j] = H[j + 1][j] / denom;
            H[j][j] = denom;
            H[j + 1][j] = 0.0;
            const double gj = cs[j] * g[j];
            g[j + 1] = -sn[j] * g[j];
            g[j] = gj;
        } else {
            cs[j] = 1.0;
            sn[j] = 0.0;
        }
        if (std::abs(g[j + 1]) <= relTol * betaD || !(hnext > 0.0)) break;
    }

    // Back-substitution H * y = g.
    std::vector<double> y(jDone, 0.0);
    for (int i = jDone - 1; i >= 0; --i) {
        double s = g[i];
        for (int k = i + 1; k < jDone; ++k) s -= H[i][k] * y[k];
        if (std::abs(H[i][i]) > 0.0) y[i] = s / H[i][i];
    }
    for (int j = 0; j < jDone; ++j)
        for (int i = 0; i < n; ++i) dxOut[i] += y[j] * static_cast<double>(Z[j][i]);

    st.totalKrylovIters = jDone;
    return st;
}

}  // namespace

RuizScaling equilibrateRuiz(const Csr_matrix& A, int maxIters, double tol) {
    const int n = A.rows;
    RuizScaling s;
    s.dr.assign(n, 1.0);
    s.dc.assign(A.cols, 1.0);
    std::vector<double> rowMax(n, 0.0), colMax(A.cols, 0.0);

    for (int it = 0; it < maxIters; ++it) {
        std::fill(rowMax.begin(), rowMax.end(), 0.0);
        std::fill(colMax.begin(), colMax.end(), 0.0);
        for (int i = 0; i < n; ++i) {
            for (int p = A.row_pointer[i]; p < A.row_pointer[i + 1]; ++p) {
                const int j = A.col_indices[p];
                const double v = std::abs(s.dr[i] * A.values[p] * s.dc[j]);
                if (v > rowMax[i]) rowMax[i] = v;
                if (v > colMax[j]) colMax[j] = v;
            }
        }
        double maxDev = 0.0;
        for (int i = 0; i < n; ++i) {
            if (rowMax[i] > 0.0) {
                maxDev = std::max(maxDev, std::abs(1.0 - rowMax[i]));
                s.dr[i] /= std::sqrt(rowMax[i]);
            }
        }
        for (int j = 0; j < A.cols; ++j) {
            if (colMax[j] > 0.0) {
                maxDev = std::max(maxDev, std::abs(1.0 - colMax[j]));
                s.dc[j] /= std::sqrt(colMax[j]);
            }
        }
        s.iterations = it + 1;
        if (maxDev <= tol) break;
    }
    return s;
}

Csr_matrix applyRuiz(const Csr_matrix& A, const RuizScaling& s) {
    Csr_matrix B = A;
    for (int i = 0; i < A.rows; ++i) {
        for (int p = A.row_pointer[i]; p < A.row_pointer[i + 1]; ++p)
            B.values[p] = s.dr[i] * A.values[p] * s.dc[A.col_indices[p]];
    }
    return B;
}

std::function<void(const std::vector<double>&, std::vector<double>&)> makeJacobiPrecond(const Csr_matrix& A) {
    std::vector<double> invDiag(A.rows, 1.0);
    for (int i = 0; i < A.rows; ++i) {
        for (int p = A.row_pointer[i]; p < A.row_pointer[i + 1]; ++p) {
            if (A.col_indices[p] == i && std::abs(A.values[p]) > 0.0) {
                invDiag[i] = 1.0 / A.values[p];
                break;
            }
        }
    }
    return [invDiag = std::move(invDiag)](const std::vector<double>& r, std::vector<double>& z) {
        z.resize(r.size());
        for (size_t i = 0; i < r.size(); ++i) z[i] = r[i] * invDiag[i];
    };
}

GmresIRResult solveGmresIR(const Csr_matrix& A,
                           const std::vector<double>& b,
                           const std::function<void(const std::vector<double>&, std::vector<double>&)>& precond,
                           const GmresIROptions& opts) {
    GmresIRResult res;
    const int n = A.rows;
    if (n == 0 || (int)b.size() != n || A.cols != n || !precond) return res;

    RuizScaling scale;
    Csr_matrix Aeq;
    std::vector<double> beq;
    const Csr_matrix* Ap = &A;
    const std::vector<double>* bp = &b;
    if (opts.useEquilibration) {
        scale = equilibrateRuiz(A);
        Aeq = applyRuiz(A, scale);
        beq.resize(n);
        for (int i = 0; i < n; ++i) beq[i] = scale.dr[i] * b[i];
        Ap = &Aeq;
        bp = &beq;
    }

    std::vector<double> xeq(n, 0.0), r(n, 0.0), dx(n, 0.0);
    const double bnorm = std::max(norm2(*bp), 1e-300);
    double prevOmega = std::numeric_limits<double>::infinity();
    int badCount = 0;

    for (int outer = 0; outer < opts.maxOuter; ++outer) {
        const double omega = computeBackwardError(*Ap, *bp, xeq, r);
        res.backwardError = omega;
        res.relResidual = norm2(r) / bnorm;
        if (omega <= opts.tolBackward) {
            res.converged = true;
            break;
        }
        if (res.totalKrylovIters >= opts.maxTotalKrylov) break;
        const int budget = std::min(opts.restart, opts.maxTotalKrylov - res.totalKrylovIters);
        const GmresIRResult cyc = opts.useFp32Krylov
                                      ? runGmresCycle<float>(*Ap, r, precond, budget, opts.krylovRelTol, dx)
                                      : runGmresCycle<double>(*Ap, r, precond, budget, opts.krylovRelTol, dx);
        res.outerIters = outer + 1;
        res.totalKrylovIters += cyc.totalKrylovIters;
        for (int i = 0; i < n; ++i) xeq[i] += dx[i];
        const double newOmega = computeBackwardError(*Ap, *bp, xeq, r);
        res.backwardError = newOmega;
        res.relResidual = norm2(r) / bnorm;
        if (newOmega <= opts.tolBackward) {
            res.converged = true;
            break;
        }
        if (newOmega >= 0.9 * prevOmega) {
            if (++badCount >= 3) {
                res.stagnated = true;
                break;
            }
        } else {
            badCount = 0;
        }
        prevOmega = newOmega;
    }

    res.x.resize(n);
    if (opts.useEquilibration) {
        for (int i = 0; i < n; ++i) res.x[i] = scale.dc[i] * xeq[i];
    } else {
        res.x = std::move(xeq);
    }
    return res;
}

}  // namespace acutesim
