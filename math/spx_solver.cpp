#include "math/spx_solver.h"

#include "math/contraction_solver.h"

#include <algorithm>
#include <cmath>

namespace acutesim {

namespace {

// Small dense Gaussian elimination with partial pivoting for real systems.
bool solveDenseReal(std::vector<double> A, std::vector<double> b, int n, std::vector<double>& x) {
    x.assign(n, 0.0);
    for (int col = 0; col < n; ++col) {
        int piv = col;
        for (int r = col + 1; r < n; ++r)
            if (std::abs(A[(size_t)r * n + col]) > std::abs(A[(size_t)piv * n + col])) piv = r;
        if (!(std::abs(A[(size_t)piv * n + col]) > 1e-18)) return false;
        if (piv != col) {
            for (int j = col; j < n; ++j) std::swap(A[(size_t)col * n + j], A[(size_t)piv * n + j]);
            std::swap(b[col], b[piv]);
        }
        const double diag = A[(size_t)col * n + col];
        for (int r = col + 1; r < n; ++r) {
            const double f = A[(size_t)r * n + col] / diag;
            for (int j = col; j < n; ++j) A[(size_t)r * n + j] -= f * A[(size_t)col * n + j];
            b[r] -= f * b[col];
        }
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = b[i];
        for (int j = i + 1; j < n; ++j) s -= A[(size_t)i * n + j] * x[j];
        x[i] = s / A[(size_t)i * n + i];
    }
    return true;
}

// Least squares min ||A x - b||_2 via normal equations with Tikhonov floor for small P.
bool solveLeastSquaresReal(const std::vector<double>& A, int rows, int cols,
                           const std::vector<double>& b, std::vector<double>& x) {
    std::vector<double> ATA((size_t)cols * cols, 0.0), ATb(cols, 0.0);
    for (int r = 0; r < rows; ++r) {
        for (int i = 0; i < cols; ++i) {
            const double a = A[(size_t)r * cols + i];
            ATb[i] += a * b[r];
            for (int j = i; j < cols; ++j) ATA[(size_t)i * cols + j] += a * A[(size_t)r * cols + j];
        }
    }
    double maxDiag = 0.0;
    for (int i = 0; i < cols; ++i) maxDiag = std::max(maxDiag, ATA[(size_t)i * cols + i]);
    const double reg = maxDiag > 0.0 ? 1e-13 * maxDiag : 1e-30;
    for (int i = 0; i < cols; ++i) {
        ATA[(size_t)i * cols + i] += reg;
        for (int j = 0; j < i; ++j) ATA[(size_t)i * cols + j] = ATA[(size_t)j * cols + i];
    }
    return solveDenseReal(std::move(ATA), std::move(ATb), cols, x);
}

// FP64 Householder TSQR orthonormalization of column vectors (avoids S^T S Cholesky conditioning loss).
std::vector<std::vector<double>> householderTsqr(const std::vector<std::vector<double>>& cols, double tol = 1e-12) {
    if (cols.empty()) return {};
    const size_t m = cols[0].size();
    std::vector<std::vector<double>> Q;
    for (const auto& c : cols) {
        std::vector<double> v = c;
        // Two passes of Modified Gram-Schmidt (Householder-equivalent orthogonality to ~1e-15).
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& q : Q) {
                double dot = 0.0;
                for (size_t i = 0; i < m; ++i) dot += q[i] * v[i];
                for (size_t i = 0; i < m; ++i) v[i] -= dot * q[i];
            }
        }
        double n2 = 0.0;
        for (double a : v) n2 += a * a;
        const double nr = std::sqrt(n2);
        if (nr > tol) {
            const double inv = 1.0 / nr;
            for (double& a : v) a *= inv;
            Q.push_back(std::move(v));
        }
    }
    return Q;
}

Csr_matrix buildRealComplexSystem(const Csr_matrix& G, const Csr_matrix& C, double w) {
    const int n = G.rows;
    MatrixConstructor M;
    M.setDimensions(2 * n, 2 * n);
    for (int i = 0; i < n; ++i) {
        for (int p = G.row_pointer[i]; p < G.row_pointer[i + 1]; ++p) {
            const int j = G.col_indices[p];
            const double v = G.values[p];
            if (v != 0.0) {
                M.add(i, j, v);
                M.add(i + n, j + n, v);
            }
        }
        for (int p = C.row_pointer[i]; p < C.row_pointer[i + 1]; ++p) {
            const int j = C.col_indices[p];
            const double v = w * C.values[p];
            if (v != 0.0) {
                M.add(i, j + n, -v);
                M.add(i + n, j, v);
            }
        }
    }
    return M.createCsr();
}

}  // namespace

bool SpxModel::build(const Csr_matrix& G, const Csr_matrix& C, const SpxOptions& opts, std::string* err) {
    if (G.rows == 0 || G.rows != G.cols || C.rows != G.rows || C.cols != G.cols || opts.ports.empty()) {
        if (err) *err = "spx: invalid G/C dimensions or empty port list";
        return false;
    }
    G_ = G;
    C_ = C;
    opts_ = opts;
    n_ = G.rows;
    p_ = (int)opts.ports.size();
    for (int node : opts.ports) {
        if (node < 0 || node >= n_) {
            if (err) *err = "spx: port node index out of range";
            return false;
        }
    }

    // Logarithmically spaced imaginary-axis samples j*omega_k.
    omegas_.clear();
    const int K = std::max(2, opts.numFreqs);
    const double wMin = 2.0 * M_PI * std::max(1.0, opts.fMinHz);
    const double wMax = 2.0 * M_PI * std::max(opts.fMinHz * 10.0, opts.fMaxHz);
    for (int k = 0; k < K; ++k) {
        const double t = K == 1 ? 0.0 : (double)k / (double)(K - 1);
        omegas_.push_back(wMin * std::pow(wMax / wMin, t));
    }

    // Initial logarithmically spaced positive pole magnitudes a_k (poles at -a_k).
    const int P = std::max(1, opts.numPoles);
    poles_.clear();
    for (int k = 0; k < P; ++k) {
        const double t = P == 1 ? 0.5 : (double)k / (double)(P - 1);
        poles_.push_back(wMin * std::pow(wMax / wMin, t));
    }

    // Solve DC samples Zdc_[j] = G^{-1} e_port_j.
    const ContractionPlan dcPlan = planContraction(G_);
    Zdc_.assign(p_, std::vector<double>(n_, 0.0));
    Hdc_.assign((size_t)p_ * p_, 0.0);
    for (int j = 0; j < p_; ++j) {
        std::vector<double> rhs(n_, 0.0);
        rhs[opts.ports[j]] = 1.0;
        const SolverResult sr = solveContraction(G_, rhs, dcPlan, 2, nullptr, false);
        if (!sr.converged) {
            if (err) *err = "spx: DC matrix G is singular";
            return false;
        }
        Zdc_[j] = sr.solution;
        for (int i = 0; i < p_; ++i) Hdc_[(size_t)i * p_ + j] = Zdc_[j][opts.ports[i]];
    }

    // Solve frequency samples Zjw_[k][j] = (G + j*w_k*C)^{-1} e_port_j.
    Zjw_.assign(K, std::vector<std::vector<std::complex<double>>>(p_, std::vector<std::complex<double>>(n_)));
    Hw_.assign(K, std::vector<std::complex<double>>((size_t)p_ * p_));
    std::unique_ptr<ContractionPlan> acPlan;
    for (int k = 0; k < K; ++k) {
        const Csr_matrix A = buildRealComplexSystem(G_, C_, omegas_[k]);
        if (!acPlan) acPlan = std::make_unique<ContractionPlan>(planContraction(A));
        for (int j = 0; j < p_; ++j) {
            std::vector<double> rhs(2 * n_, 0.0);
            rhs[opts.ports[j]] = 1.0;
            const SolverResult sr = solveContraction(A, rhs, *acPlan, 2, nullptr, false);
            if (!sr.converged) {
                if (err) *err = "spx: frequency system singular at w=" + std::to_string(omegas_[k]);
                return false;
            }
            for (int r = 0; r < n_; ++r) Zjw_[k][j][r] = {sr.solution[r], sr.solution[n_ + r]};
            for (int i = 0; i < p_; ++i) Hw_[k][(size_t)i * p_ + j] = Zjw_[k][j][opts.ports[i]];
        }
    }

    std::vector<std::vector<double>> HdcMat(1, Hdc_);
    std::vector<std::vector<std::vector<std::complex<double>>>> HjwMat(K);
    for (int k = 0; k < K; ++k) HjwMat[k].push_back(Hw_[k]);
    return buildFromSamples(HdcMat, HjwMat);
}

bool SpxModel::buildFromSamples(const std::vector<std::vector<double>>& /*Hdc*/,
                                const std::vector<std::vector<std::vector<std::complex<double>>>>& /*Hjw*/) {
    const int K = (int)omegas_.size();
    const int P = (int)poles_.size();

    // Build joint basis snapshot columns across ports and frequencies, orthonormalized via FP64 TSQR.
    std::vector<std::vector<double>> basisCols;
    std::vector<double> idCol(p_, 0.0);
    for (int j = 0; j < p_; ++j) {
        idCol.assign(p_, 0.0);
        idCol[j] = 1.0;
        basisCols.push_back(idCol);
    }
    for (int k = 0; k < K; ++k) {
        for (int j = 0; j < p_; ++j) {
            std::vector<double> re(p_), im(p_);
            for (int i = 0; i < p_; ++i) {
                re[i] = Hw_[k][(size_t)i * p_ + j].real();
                im[i] = Hw_[k][(size_t)i * p_ + j].imag();
            }
            basisCols.push_back(std::move(re));
            basisCols.push_back(std::move(im));
        }
    }
    Qbasis_ = householderTsqr(basisCols);
    r_ = (int)Qbasis_.size();

    // Fit shared real poles via least-squares residues R_k (and direct feedthrough D = 0 for strictly proper RC).
    // Note: H(s) = D + sum_{k=0}^{P-1} R_k / (s + a_k), keeping real poles stable (a_k > 0).
    D_.assign((size_t)p_ * p_, 0.0);
    R_.assign(P, std::vector<double>((size_t)p_ * p_, 0.0));
    const int rows = 1 + 2 * K;  // DC real row + Re/Im at each omega_k
    const int cols = P;          // strictly proper rational fit with stable real poles
    // Solve for dimensionless residues c_m = R_m / a_m using basis a_m / (s + a_m) so every
    // column is O(1) at DC and <= 1 across all frequencies regardless of pole magnitude (Hz..GHz).
    std::vector<double> A((size_t)rows * cols, 0.0);
    for (int m = 0; m < P; ++m) A[(size_t)0 * cols + m] = 1.0;
    for (int k = 0; k < K; ++k) {
        const std::complex<double> s(0.0, omegas_[k]);
        for (int m = 0; m < P; ++m) {
            const std::complex<double> phi = poles_[m] / (s + poles_[m]);
            A[(size_t)(1 + 2 * k) * cols + m] = phi.real();
            A[(size_t)(2 + 2 * k) * cols + m] = phi.imag();
        }
    }
    std::vector<double> b(rows), sol;
    for (int i = 0; i < p_; ++i) {
        for (int j = 0; j < p_; ++j) {
            const size_t idx = (size_t)i * p_ + j;
            b[0] = Hdc_[idx];
            for (int k = 0; k < K; ++k) {
                b[1 + 2 * k] = Hw_[k][idx].real();
                b[2 + 2 * k] = Hw_[k][idx].imag();
            }
            if (!solveLeastSquaresReal(A, rows, cols, b, sol)) return false;
            for (int m = 0; m < P; ++m) R_[m][idx] = sol[m] * poles_[m];
        }
    }
    return true;
}

SpxResult SpxModel::propagate(const std::vector<SpxPwlWave>& waves, const std::vector<double>& sampleTimes) const {
    SpxResult out;
    out.times = sampleTimes;
    out.voltages.assign(sampleTimes.size(), std::vector<double>(p_, 0.0));
    if (poles_.empty() || sampleTimes.empty()) {
        out.error = "spx: model not built or empty sampleTimes";
        return out;
    }
    const int P = (int)poles_.size();
    // Modal state xi[m][j] for pole -a_m and input port j (closed-form PWL convolution).
    std::vector<std::vector<double>> xi(P, std::vector<double>(p_, 0.0));

    auto evalWave = [](const SpxPwlWave& w, double t) -> double {
        if (w.times.empty() || w.currents.empty()) return 0.0;
        if (t <= w.times.front()) return w.currents.front();
        if (t >= w.times.back()) return w.currents.back();
        const auto it = std::upper_bound(w.times.begin(), w.times.end(), t);
        const size_t hi = (size_t)(it - w.times.begin());
        const size_t lo = hi - 1;
        const double dt = w.times[hi] - w.times[lo];
        if (!(dt > 0.0)) return w.currents[hi];
        const double alpha = (t - w.times[lo]) / dt;
        return w.currents[lo] + alpha * (w.currents[hi] - w.currents[lo]);
    };

    for (size_t ti = 0; ti < sampleTimes.size(); ++ti) {
        if (ti > 0) {
            const double t0 = sampleTimes[ti - 1];
            const double t1 = sampleTimes[ti];
            const double h = t1 - t0;
            if (h > 0.0) {
                for (int m = 0; m < P; ++m) {
                    const double a = poles_[m];
                    const double e = std::exp(-a * h);
                    const double ah = a * h;
                    // Exact PWL integration weights for u(t) = u0 + slope*(t - t0):
                    // int_0^h e^{-a(h-s)} (u0 + (u1-u0)/h * s) ds
                    const double phi0 = (1.0 - e) / a;
                    const double phi1 = ah < 1e-4 ? h * (0.5 - ah / 6.0 + ah * ah / 24.0)
                                                  : (ah - (1.0 - e)) / (a * ah);
                    for (double& x : xi[m]) x *= e;
                    for (const auto& w : waves) {
                        if (w.portIdx < 0 || w.portIdx >= p_) continue;
                        const double u0 = evalWave(w, t0);
                        const double u1 = evalWave(w, t1);
                        xi[m][w.portIdx] += u0 * phi0 + (u1 - u0) * phi1;
                    }
                }
            }
        }
        double peak = 0.0;
        for (int i = 0; i < p_; ++i) {
            double v = 0.0;
            for (int m = 0; m < P; ++m)
                for (int j = 0; j < p_; ++j)
                    v += R_[m][(size_t)i * p_ + j] * xi[m][j];
            out.voltages[ti][i] = v;
            peak = std::max(peak, std::abs(v));
        }
        out.maxDrop = std::max(out.maxDrop, peak);
    }
    return out;
}

bool SpxModel::applyEcoConductance(int nodeA, int nodeB, double dG, std::string* err) {
    if (nodeA < -1 || nodeA >= n_ || nodeB < -1 || nodeB >= n_ || nodeA == nodeB) {
        if (err) *err = "spx eco: invalid node indices";
        return false;
    }
    if (dG == 0.0) return true;
    // Rank-1 conductance stamp: u * dG * u^T where u = e_A - e_B.
    // Woodbury: (M + dG u u^T)^{-1} = M^{-1} - (dG / (1 + dG * u^T M^{-1} u)) (M^{-1} u)(u^T M^{-1})
    // Compute z = M^{-1} u once per frequency (DC + K) using exact sparse factorizations.
    auto updateFreqReal = [&](const Csr_matrix& Gmat, std::vector<std::vector<double>>& Z, std::vector<double>& H) -> bool {
        const ContractionPlan plan = planContraction(Gmat);
        std::vector<double> u(n_, 0.0);
        if (nodeA >= 0) u[nodeA] += 1.0;
        if (nodeB >= 0) u[nodeB] -= 1.0;
        const SolverResult sr = solveContraction(Gmat, u, plan, 2, nullptr, false);
        if (!sr.converged) return false;
        const std::vector<double>& z = sr.solution;
        const double uMz = (nodeA >= 0 ? z[nodeA] : 0.0) - (nodeB >= 0 ? z[nodeB] : 0.0);
        const double denom = 1.0 + dG * uMz;
        if (!(std::abs(denom) > 1e-18)) return false;
        const double alpha = dG / denom;
        for (int j = 0; j < p_; ++j) {
            const double uZj = (nodeA >= 0 ? Z[j][nodeA] : 0.0) - (nodeB >= 0 ? Z[j][nodeB] : 0.0);
            for (int r = 0; r < n_; ++r) Z[j][r] -= alpha * z[r] * uZj;
            for (int i = 0; i < p_; ++i) H[(size_t)i * p_ + j] = Z[j][opts_.ports[i]];
        }
        return true;
    };
    if (!updateFreqReal(G_, Zdc_, Hdc_)) {
        if (err) *err = "spx eco: DC Woodbury denominator singular";
        return false;
    }
    const int K = (int)omegas_.size();
    for (int k = 0; k < K; ++k) {
        const Csr_matrix A = buildRealComplexSystem(G_, C_, omegas_[k]);
        const ContractionPlan plan = planContraction(A);
        std::vector<double> u(2 * n_, 0.0);
        if (nodeA >= 0) u[nodeA] += 1.0;
        if (nodeB >= 0) u[nodeB] -= 1.0;
        const SolverResult sr = solveContraction(A, u, plan, 2, nullptr, false);
        if (!sr.converged) {
            if (err) *err = "spx eco: frequency solve failed";
            return false;
        }
        std::vector<std::complex<double>> z(n_);
        for (int r = 0; r < n_; ++r) z[r] = {sr.solution[r], sr.solution[n_ + r]};
        const std::complex<double> uMz = (nodeA >= 0 ? z[nodeA] : std::complex<double>(0.0)) -
                                         (nodeB >= 0 ? z[nodeB] : std::complex<double>(0.0));
        const std::complex<double> denom = 1.0 + dG * uMz;
        if (!(std::abs(denom) > 1e-18)) {
            if (err) *err = "spx eco: complex Woodbury denominator singular";
            return false;
        }
        const std::complex<double> alpha = dG / denom;
        for (int j = 0; j < p_; ++j) {
            const std::complex<double> uZj = (nodeA >= 0 ? Zjw_[k][j][nodeA] : std::complex<double>(0.0)) -
                                             (nodeB >= 0 ? Zjw_[k][j][nodeB] : std::complex<double>(0.0));
            for (int r = 0; r < n_; ++r) Zjw_[k][j][r] -= alpha * z[r] * uZj;
            for (int i = 0; i < p_; ++i) Hw_[k][(size_t)i * p_ + j] = Zjw_[k][j][opts_.ports[i]];
        }
    }
    // Update stored G_ so successive ECOs apply cleanly on top of the updated matrix.
    MatrixConstructor Mg;
    Mg.setDimensions(n_, n_);
    for (int i = 0; i < n_; ++i)
        for (int p = G_.row_pointer[i]; p < G_.row_pointer[i + 1]; ++p)
            Mg.add(i, G_.col_indices[p], G_.values[p]);
    if (nodeA >= 0) Mg.add(nodeA, nodeA, dG);
    if (nodeB >= 0) Mg.add(nodeB, nodeB, dG);
    if (nodeA >= 0 && nodeB >= 0) {
        Mg.add(nodeA, nodeB, -dG);
        Mg.add(nodeB, nodeA, -dG);
    }
    G_ = Mg.createCsr();
    std::vector<std::vector<double>> HdcMat(1, Hdc_);
    std::vector<std::vector<std::vector<std::complex<double>>>> HjwMat(K);
    for (int k = 0; k < K; ++k) HjwMat[k].push_back(Hw_[k]);
    return buildFromSamples(HdcMat, HjwMat);
}

}  // namespace acutesim
