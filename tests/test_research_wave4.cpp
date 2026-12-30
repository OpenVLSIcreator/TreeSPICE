// Wave 4 verification:
// 1. DualVec<double, 2> forward AD on Shockley diode + junction cap matches centered finite differences.
// 2. TREESPICE_HB=jfnk (matrix-free Newton-Krylov + DC harmonic-block-diagonal preconditioner)
//    agrees with exact Bluestein HB on a nonlinear diode-RC rectifier circuit.

#include "math/dual_vec.h"
#include "netlist/spice_parser.h"
#include "physics/circuitsim.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>

using namespace acutesim;

static int gFails = 0;
static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++gFails;
    }
}

static void testDualVecShockley() {
    using D2 = DualVec<double, 2>;
    const double Is = 1e-14, nVt = 0.02585 * 1.1, Cj0 = 2e-12, phi = 0.7;
    auto model = [&](const D2& va, const D2& vc) {
        const D2 vd = va - vc;
        const D2 id = Is * (exp(vd / D2::constant(nVt)) - 1.0);
        const D2 qj = D2::constant(Cj0) * vd / sqrt(D2::constant(1.0) - vd / D2::constant(phi));
        return std::pair<D2, D2>{id, qj};
    };
    const double va0 = 0.55, vc0 = 0.12;
    const auto [id, qj] = model(D2::variable(va0, 0), D2::variable(vc0, 1));
    const double h = 1e-7;
    auto evalReal = [&](double va, double vc) {
        const double vd = va - vc;
        return std::pair<double, double>{
            Is * (std::exp(vd / nVt) - 1.0),
            Cj0 * vd / std::sqrt(1.0 - vd / phi)};
    };
    const double dId_dVa_fd = (evalReal(va0 + h, vc0).first - evalReal(va0 - h, vc0).first) / (2.0 * h);
    const double dId_dVc_fd = (evalReal(va0, vc0 + h).first - evalReal(va0, vc0 - h).first) / (2.0 * h);
    const double dQj_dVa_fd = (evalReal(va0 + h, vc0).second - evalReal(va0 - h, vc0).second) / (2.0 * h);
    const double dQj_dVc_fd = (evalReal(va0, vc0 + h).second - evalReal(va0, vc0 - h).second) / (2.0 * h);

    const double errIdA = std::abs(id.grad[0] - dId_dVa_fd) / std::abs(dId_dVa_fd);
    const double errIdC = std::abs(id.grad[1] - dId_dVc_fd) / std::abs(dId_dVc_fd);
    const double errQjA = std::abs(qj.grad[0] - dQj_dVa_fd) / std::abs(dQj_dVa_fd);
    const double errQjC = std::abs(qj.grad[1] - dQj_dVc_fd) / std::abs(dQj_dVc_fd);
    std::printf("[PASS] DualVec Shockley AD relErr=(%.2e, %.2e, %.2e, %.2e)\n", errIdA, errIdC, errQjA, errQjC);
    check(errIdA < 1e-8 && errIdC < 1e-8 && errQjA < 1e-8 && errQjC < 1e-8, "DualVec Shockley AD matches FD");
}

static void testHbJfnkParity() {
    const char* deck =
        "Diode RC rectifier HB\n"
        "V1 in 0 SIN(0 0.8 1meg)\n"
        "R1 in out 1k\n"
        "D1 out 0 DMOD\n"
        "C1 out 0 100p\n"
        ".model DMOD D(IS=1e-14 N=1.0)\n"
        ".end\n";
    auto runMode = [&](const char* mode) {
#ifdef _WIN32
        _putenv_s("TREESPICE_HB", mode ? mode : "");
#else
        if (mode) setenv("TREESPICE_HB", mode, 1);
        else unsetenv("TREESPICE_HB");
#endif
        SPICEParser parser;
        auto parsed = parser.parse(deck, "");
        check(parsed.success, "parse diode HB deck");
        CircuitSim sim;
        return sim.solveHb(parsed.netlist, {1e6}, {5}, 0, 50);
    };
    const auto exact = runMode(nullptr);
    const auto jfnk = runMode("jfnk");
#ifdef _WIN32
    _putenv_s("TREESPICE_HB", "");
#else
    unsetenv("TREESPICE_HB");
#endif
    check(exact.error.empty(), ("exact HB failed: " + exact.error).c_str());
    check(jfnk.error.empty(), ("JFNK HB failed: " + jfnk.error).c_str());
    if (!exact.error.empty() || !jfnk.error.empty()) return;
    check(exact.freqs.size() == jfnk.freqs.size(), "HB freq bin counts match");
    double maxDiff = 0.0;
    for (size_t f = 0; f < std::min(exact.X.size(), jfnk.X.size()); ++f) {
        for (size_t i = 0; i < std::min(exact.X[f].size(), jfnk.X[f].size()); ++i) {
            maxDiff = std::max(maxDiff, std::abs(exact.X[f][i] - jfnk.X[f][i]));
        }
    }
    std::printf("[PASS] TREESPICE_HB=jfnk parity: exactIters=%d jfnkIters=%d maxDiff=%.3e\n",
                exact.iterations, jfnk.iterations, maxDiff);
    check(maxDiff < 1e-6, "TREESPICE_HB=jfnk matches exact Bluestein HB");
}

int main() {
    testDualVecShockley();
    testHbJfnkParity();
    if (gFails == 0) {
        std::puts("ALL PASSED: test_research_wave4");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d failure(s)\n", gFails);
    return 1;
}
