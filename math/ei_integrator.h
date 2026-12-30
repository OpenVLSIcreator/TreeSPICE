#pragma once
// Regularized Exponential Integration (EI) step for stiff linear ODEs dx/dt = J*x + u(t)
// (arXiv:2509.16219 EI-BJ/AS foundation).
// Uses scaling-and-squaring Padé(4,4) matrix exponential exp(h*J) and exact phi1(h*J) = (exp(h*J) - I) J^{-1}
// via augmented block matrix exponential [[h*J, h*I], [0, 0]].

#include <vector>

namespace acutesim {

struct EiResult {
    std::vector<std::vector<double>> states;  // [stepIdx][n]
    bool ok = false;
};

// Computes dense matrix exponential exp(A) for small-to-medium n using scaling and squaring + Padé(4,4).
bool denseMatrixExp(const std::vector<double>& A, int n, std::vector<double>& expA);

// Integrates dx/dt = J * x + uConst over steps uniform steps of size h from x0 using exact EI phi1 action.
EiResult integrateExponentialConst(const std::vector<double>& J, int n,
                                   const std::vector<double>& x0,
                                   const std::vector<double>& uConst,
                                   double h, int steps);

}  // namespace acutesim
