#include "math/contraction_solver.h"
#include "math/ei_integrator.h"
#include "math/gmid.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

static int g_fail = 0;
static void check(bool ok, const char* msg) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", msg);
    if (!ok) ++g_fail;
}

int main() {
    // 1. Gm/ID sizing LUT (MOS-AK 2024): square-law device Id = 0.5*kp*(W/L)*(Vgs-Vth)^2.
    {
        acutesim::GmidTable tab;
        const double Wref = 10e-6, Lref = 1e-6, kp = 200e-6, vth = 0.4, lam = 0.05, cox = 1e-2;
        tab.setGeometry(Wref, Lref);
        for (int k = 1; k <= 20; ++k) {
            const double vgs = vth + 0.05 * k;
            const double vov = vgs - vth;
            const double id = 0.5 * kp * (Wref / Lref) * vov * vov;
            const double gm = kp * (Wref / Lref) * vov;
            const double gds = lam * id;
            const double cgg = cox * Wref * Lref;
            tab.addSample(vgs, id, gm, gds, cgg);
        }
        tab.finalize();
        // Target gm/Id = 10 V^-1 => vov = 0.2 V => Vgs = 0.6 V, Jd = 0.5*200u*(1/1u)*0.04 = 4 A/m.
        const auto sz = tab.sizeForTarget(10.0, 200e-6);  // W = 200u / 4 = 50 um
        std::printf("    Gm/ID W=%.2f um (analytic 50.00 um), Vgs=%.3f V\n", sz.widthM * 1e6, sz.vgs);
        check(sz.valid && std::abs(sz.widthM - 50e-6) < 1e-7 && std::abs(sz.vgs - 0.6) < 1e-3,
              "Gm/ID inverse lookup recovers exact W=50um and Vgs=0.6V");
        const auto szGm = tab.sizeForGm(10.0, 2e-3);  // Id = 2m / 10 = 200u => W = 50 um
        check(szGm.valid && std::abs(szGm.widthM - 50e-6) < 1e-7,
              "Gm/ID sizeForGm matches sizeForTarget");
        check(!tab.sizeForTarget(1000.0, 1e-3).valid, "Gm/ID out-of-range fails closed");
    }

    // 2. Regularized Exponential Integration (arXiv:2509.16219) on stiff 2-mode system.
    {
        // Fast mode -1e7, slow mode -1e3, step h=1e-4 => fast mode decays to ~0, slow mode follows exact exp(-t/1ms).
        const std::vector<double> J = {-1e7, 0.0, 0.0, -1e3};
        const std::vector<double> x0 = {1.0, 2.0};
        const std::vector<double> u = {1e7, 3e3};  // steady state x* = [1.0, 3.0]
        const auto r = acutesim::integrateExponentialConst(J, 2, x0, u, 1e-4, 10);
        const double tEnd = 1e-3;
        const double ref0 = 1.0;  // 1 + (1-1)*exp(-1e4)
        const double ref1 = 3.0 + (2.0 - 3.0) * std::exp(-1e3 * tEnd);
        if (r.ok && r.states.size() == 11)
            std::printf("    EI x=[%.12f, %.12f] ref=[%.12f, %.12f] err=(%.2e, %.2e)\n",
                        r.states.back()[0], r.states.back()[1], ref0, ref1,
                        std::abs(r.states.back()[0] - ref0), std::abs(r.states.back()[1] - ref1));
        check(r.ok && r.states.size() == 11 &&
                  std::abs(r.states.back()[0] - ref0) < 1e-11 &&
                  std::abs(r.states.back()[1] - ref1) < 1e-11,
              "EI Padé(4,4) integrates stiff 1e4x ratio system to <1e-11");
    }

    // 3. TREESPICE_SOLVER=gmres_ir live contraction-solver integration check.
    {
#ifdef _WIN32
        _putenv_s("TREESPICE_SOLVER", "gmres_ir");
#else
        setenv("TREESPICE_SOLVER", "gmres_ir", 1);
#endif
        const int n = 25;
        MatrixConstructor mc;
        mc.setDimensions(n, n);
        std::vector<double> b(n, 1.0);
        for (int i = 0; i < n; ++i) {
            mc.add(i, i, 4.0 + 0.1 * i);
            if (i > 0) mc.add(i, i - 1, -1.0);
            if (i + 1 < n) mc.add(i, i + 1, -1.0);
        }
        const Csr_matrix A = mc.createCsr();
        const ContractionPlan plan = planContraction(A);
        const SolverResult sr = solveContraction(A, b, plan, 2, nullptr, false);
        check(sr.converged && sr.finalResidual < 1e-12,
              "solveContraction with TREESPICE_SOLVER=gmres_ir converges (<1e-12)");
    }

    std::printf("\n%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
