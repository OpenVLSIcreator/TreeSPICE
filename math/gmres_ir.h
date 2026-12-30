#pragma once
// Two-sided Ruiz equilibration + restarted mixed-precision GMRES-IR (Amestoy et al. SIMAX 2024,
// arXiv:2509.09139, HAL tel-03975935v2).
// Outer residuals and solution updates run in IEEE FP64; inner Krylov Arnoldi/Givens
// runs in FP32 (when useFp32Krylov is true) or FP64, preconditioned by caller-provided M^{-1}.

#include "math/linalg.h"

#include <functional>
#include <vector>

namespace acutesim {

struct RuizScaling {
    std::vector<double> dr;  // row scales (applied left: D_r A D_c)
    std::vector<double> dc;  // col scales (applied right: D_r A D_c)
    int iterations = 0;
};

// Computes two-sided infinity-norm Ruiz equilibration so rows/columns of D_r * A * D_c
// approach unit infinity norm (zero rows/cols keep scale 1.0).
RuizScaling equilibrateRuiz(const Csr_matrix& A, int maxIters = 8, double tol = 1e-3);

// Returns a new CSR matrix holding B = D_r * A * D_c (preserving sparsity pattern).
Csr_matrix applyRuiz(const Csr_matrix& A, const RuizScaling& s);

struct GmresIROptions {
    int restart = 30;
    int maxOuter = 20;
    int maxTotalKrylov = 300;
    double tolBackward = 1e-12;  // componentwise omega = max_i |r_i| / (|A||x| + |b|)_i
    double krylovRelTol = 1e-4;  // inner GMRES target relative residual
    bool useEquilibration = true;
    bool useFp32Krylov = true;
};

struct GmresIRResult {
    std::vector<double> x;
    double backwardError = 0.0;
    double relResidual = 0.0;
    int outerIters = 0;
    int totalKrylovIters = 0;
    bool converged = false;
    bool stagnated = false;
};

// Solves A * x = b using two-sided Ruiz equilibration + mixed-precision restarted GMRES-IR.
// precond maps a residual vector r (in the equilibrated coordinates if useEquilibration is true)
// to z ≈ A_eq^{-1} * r.
GmresIRResult solveGmresIR(const Csr_matrix& A,
                           const std::vector<double>& b,
                           const std::function<void(const std::vector<double>&, std::vector<double>&)>& precond,
                           const GmresIROptions& opts = {});

// Convenience Jacobi (diagonal inverse) preconditioner for scaled systems.
std::function<void(const std::vector<double>&, std::vector<double>&)> makeJacobiPrecond(const Csr_matrix& A);

}  // namespace acutesim
