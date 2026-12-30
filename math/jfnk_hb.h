#pragma once
// Matrix-free AD-JFNK Newton-Krylov solver with Krylov subspace recycling
// (arXiv:2605.13378 AD-JFNK, SAND-2024-00538J large-scale HB Krylov recycling).
// Requires zero assembled Jacobian storage: caller provides residual F(x) and optional
// exact directional derivative JVP(x, v) = J(x)*v (falls back to centered FD if omitted).

#include <functional>
#include <vector>

namespace acutesim {

struct JfnkOptions {
    int maxNewtonIters = 30;
    int gmresRestart = 25;
    int maxRecycle = 6;       // recycled deflation vectors carried across Newton steps
    double newtonTol = 1e-10;
    double krylovRelTol = 1e-4;
    bool useLineSearch = true;
};

struct JfnkResult {
    std::vector<double> x;
    double residualNorm = 0.0;
    int newtonIters = 0;
    int totalJvpCalls = 0;
    int recycledVectors = 0;
    bool converged = false;
};

using ResidualFn = std::function<void(const std::vector<double>& x, std::vector<double>& f)>;
using JvpFn = std::function<void(const std::vector<double>& x, const std::vector<double>& v, std::vector<double>& jv)>;
using PrecondFn = std::function<void(const std::vector<double>& r, std::vector<double>& z)>;

JfnkResult solveJfnk(const std::vector<double>& x0,
                     const ResidualFn& residual,
                     const JvpFn& jvp = {},
                     const PrecondFn& precond = {},
                     const JfnkOptions& opts = {});

}  // namespace acutesim
