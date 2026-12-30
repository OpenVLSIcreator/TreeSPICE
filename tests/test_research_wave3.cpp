#include "math/dual_vec.h"
#include "math/jfnk_hb.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;
static void check(bool ok, const char* msg) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", msg);
    if (!ok) ++g_fail;
}

int main() {
    // 1. DualVec<double, 3>: single-pass value + 3 partial derivatives of diode-like expression.
    {
        using D3 = acutesim::DualVec<double, 3>;
        const D3 vd = D3::variable(0.7, 0);
        const D3 vt = D3::variable(0.02585, 1);
        const D3 is = D3::variable(1e-14, 2);
        const D3 id = is * (acutesim::exp(vd / vt) - 1.0);
        const double h = 1e-7;
        auto f = [](double v, double t, double s) { return s * (std::exp(v / t) - 1.0); };
        const double g0 = (f(0.7 + h, 0.02585, 1e-14) - f(0.7 - h, 0.02585, 1e-14)) / (2 * h);
        const double g1 = (f(0.7, 0.02585 + 1e-9, 1e-14) - f(0.7, 0.02585 - 1e-9, 1e-14)) / 2e-9;
        const double g2 = (f(0.7, 0.02585, 1e-14 + 1e-20) - f(0.7, 0.02585, 1e-14 - 1e-20)) / 2e-20;
        check(std::abs(id.val - f(0.7, 0.02585, 1e-14)) < 1e-15 &&
                  std::abs(id.grad[0] - g0) / std::abs(g0) < 1e-6 &&
                  std::abs(id.grad[1] - g1) / std::abs(g1) < 1e-6 &&
                  std::abs(id.grad[2] - g2) / std::abs(g2) < 1e-6,
              "DualVec<double,3> matches centered FD across all 3 partial derivatives in 1 exp() call");
    }

    // 2. Matrix-free AD-JFNK with Krylov recycling on coupled nonlinear diode-resistor network (2 nodes).
    {
        constexpr double Is = 1e-14, Vt = 0.02585, R = 100.0, Vs = 1.0;
        auto resFn = [&](const std::vector<double>& x, std::vector<double>& f) {
            f.resize(2);
            f[0] = (x[0] - Vs) / R + Is * (std::exp(x[0] / Vt) - 1.0) + (x[0] - x[1]) / (2.0 * R);
            f[1] = (x[1] - x[0]) / (2.0 * R) + Is * (std::exp(x[1] / Vt) - 1.0);
        };
        auto jvpFn = [&](const std::vector<double>& x, const std::vector<double>& v, std::vector<double>& jv) {
            using D1 = acutesim::DualVec<double, 1>;
            D1 x0(x[0], 0, v[0]), x1(x[1], 0, v[1]);
            D1 f0 = (x0 - Vs) * (1.0 / R) + Is * (acutesim::exp(x0 * (1.0 / Vt)) - 1.0) + (x0 - x1) * (1.0 / (2.0 * R));
            D1 f1 = (x1 - x0) * (1.0 / (2.0 * R)) + Is * (acutesim::exp(x1 * (1.0 / Vt)) - 1.0);
            jv = {f0.grad[0], f1.grad[0]};
        };
        acutesim::JfnkOptions opts;
        opts.newtonTol = 1e-12;
        opts.maxRecycle = 4;
        const auto sol = acutesim::solveJfnk({0.65, 0.55}, resFn, jvpFn, {}, opts);
        std::printf("    AD-JFNK: iters=%d jvps=%d recycled=%d ||f||=%.2e x=(%.6f, %.6f)\n",
                    sol.newtonIters, sol.totalJvpCalls, sol.recycledVectors, sol.residualNorm, sol.x[0], sol.x[1]);
        check(sol.converged && sol.residualNorm <= 1e-12 && sol.x[0] > 0.6 && sol.x[1] > 0.5,
              "AD-JFNK with Krylov recycling solves coupled diode circuit to <=1e-12");

        // Verify FD fallback (no explicit JVP) converges identically.
        const auto solFd = acutesim::solveJfnk({0.65, 0.55}, resFn, {}, {}, opts);
        check(solFd.converged && std::abs(solFd.x[0] - sol.x[0]) < 1e-10 && std::abs(solFd.x[1] - sol.x[1]) < 1e-10,
              "JFNK centered-FD fallback matches AD-JFNK solution");
    }

    std::printf("\n%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
