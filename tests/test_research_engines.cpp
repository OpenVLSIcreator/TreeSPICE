#include "math/blr_block.h"
#include "math/gmres_ir.h"
#include "math/spx_solver.h"

#include <cmath>
#include <cstdio>
#include <vector>

static int g_fail = 0;
static void check(bool ok, const char* msg) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", msg);
    if (!ok) ++g_fail;
}

int main() {
    // 1. Ruiz equilibration + mixed-precision FP32/FP64 GMRES-IR on ill-conditioned scaled SPD matrix.
    {
        const int n = 40;
        MatrixConstructor mc;
        mc.setDimensions(n, n);
        std::vector<double> xTrue(n, 0.0), b(n, 0.0);
        for (int i = 0; i < n; ++i) {
            xTrue[i] = 1.0 + 0.1 * (double)i;
            const double d = (i % 2 == 0) ? 1e6 : 1.0;  // 1e6 scale spread tests Ruiz equilibration
            mc.add(i, i, 4.0 * d);
            if (i > 0) mc.add(i, i - 1, -0.5 * std::sqrt(d * ((i - 1) % 2 == 0 ? 1e6 : 1.0)));
            if (i + 1 < n) mc.add(i, i + 1, -0.5 * std::sqrt(d * ((i + 1) % 2 == 0 ? 1e6 : 1.0)));
        }
        const Csr_matrix A = mc.createCsr();
        for (int i = 0; i < n; ++i)
            for (int p = A.row_pointer[i]; p < A.row_pointer[i + 1]; ++p)
                b[i] += A.values[p] * xTrue[A.col_indices[p]];

        const auto sc = acutesim::equilibrateRuiz(A);
        const Csr_matrix Aeq = acutesim::applyRuiz(A, sc);
        const auto precond = acutesim::makeJacobiPrecond(Aeq);

        acutesim::GmresIROptions o32;
        o32.useEquilibration = true;
        o32.useFp32Krylov = true;
        o32.tolBackward = 1e-12;
        const auto r32 = acutesim::solveGmresIR(A, b, precond, o32);
        double maxErr32 = 0.0;
        for (int i = 0; i < n; ++i) maxErr32 = std::max(maxErr32, std::abs(r32.x[i] - xTrue[i]));
        check(r32.converged && r32.backwardError <= 1e-12 && maxErr32 < 1e-9,
              "GMRES-IR (Ruiz + FP32 Krylov + FP64 IR) converges to omega <= 1e-12");

        acutesim::GmresIROptions o64 = o32;
        o64.useFp32Krylov = false;
        const auto r64 = acutesim::solveGmresIR(A, b, precond, o64);
        check(r64.converged && r64.backwardError <= 1e-12,
              "GMRES-IR (Ruiz + FP64 Krylov) converges to omega <= 1e-12");
    }

    // 2. BLR low-rank tile compression + matvec on smooth rank-3 off-diagonal separator matrix.
    {
        const int n = 128;
        std::vector<double> M((size_t)n * n, 0.0);
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                const double x = (double)i / n, y = (double)j / n;
                M[(size_t)i * n + j] = std::sin(3.0 * x) * std::cos(2.0 * y) +
                                       0.5 * std::exp(-0.5 * x) * std::exp(-0.4 * y) +
                                       (i == j ? 5.0 : 0.0);
            }
        }
        const auto blr = acutesim::BlrMatrix::fromDense(M.data(), n, 32, 1e-8);
        std::vector<double> x(n), yRef(n, 0.0), yBlr;
        for (int i = 0; i < n; ++i) x[i] = std::sin(0.3 * i + 0.1);
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j)
                yRef[i] += M[(size_t)i * n + j] * x[j];
        blr.matvec(x, yBlr);
        double err2 = 0.0, ref2 = 0.0;
        for (int i = 0; i < n; ++i) {
            const double d = yBlr[i] - yRef[i];
            err2 += d * d;
            ref2 += yRef[i] * yRef[i];
        }
        const double rel = std::sqrt(err2 / ref2);
        std::printf("    BLR compressionRatio=%.2fx relErr=%.3e\n", blr.compressionRatio(), rel);
        check(blr.compressionRatio() > 2.5 && rel < 1e-7,
              "BLR compresses smooth matrix (>2.5x) with matvec relErr < 1e-7");
    }

    // 3. SPX Shared-Pole Exponential PDN solver + exact Woodbury ECO update.
    {
        // 3-node RC ladder: node 0 tied to GND via R0=10, C0=1n; R1=20 to node 1 (C1=1n); R2=30 to node 2 (C2=1n).
        const int n = 3;
        MatrixConstructor mG, mC;
        mG.setDimensions(n, n);
        mC.setDimensions(n, n);
        mG.add(0, 0, 1.0 / 10.0 + 1.0 / 20.0); mG.add(0, 1, -1.0 / 20.0);
        mG.add(1, 0, -1.0 / 20.0); mG.add(1, 1, 1.0 / 20.0 + 1.0 / 30.0); mG.add(1, 2, -1.0 / 30.0);
        mG.add(2, 1, -1.0 / 30.0); mG.add(2, 2, 1.0 / 30.0);
        mC.add(0, 0, 1e-9); mC.add(1, 1, 1e-9); mC.add(2, 2, 1e-9);
        Csr_matrix G = mG.createCsr(), C = mC.createCsr();

        acutesim::SpxOptions opts;
        opts.ports = {0, 2};
        opts.numPoles = 6;
        opts.numFreqs = 12;
        opts.fMinHz = 1e5;
        opts.fMaxHz = 1e9;
        acutesim::SpxModel spx;
        std::string err;
        const bool okBuild = spx.build(G, C, opts, &err);
        check(okBuild && spx.basisRank() > 0, "SPX builds shared-pole TSQR operator on RC ladder");

        // Step current 1 mA drawn at node 2 starting t=0 -> DC steady state V(node 2) = 1e-3 * (10+20+30) = 0.06 V.
        acutesim::SpxPwlWave w;
        w.portIdx = 1;
        w.times = {0.0, 1e-5};
        w.currents = {1e-3, 1e-3};
        std::vector<double> ts;
        for (int k = 0; k <= 100; ++k) ts.push_back(k * 1e-7);
        const auto res = spx.propagate({w}, ts);
        const double vDc = res.voltages.back()[1];
        std::printf("    SPX V_dc(node 2)=%.6f V (analytic 0.060000 V)\n", vDc);
        check(res.error.empty() && std::abs(vDc - 0.06) < 2e-3,
              "SPX PWL propagation matches analytic DC drop within 2 mV");

        // Woodbury ECO: add parallel decap-resistor (dG = 1/10 S) from node 2 to GND.
        // Analytic steady-state V(node 2) = 1e-3 * (60 || 10) = 1e-3 * 600 / 70 = 0.008571 V.
        const bool okEco = spx.applyEcoConductance(2, -1, 1.0 / 10.0, &err);
        const auto resEco = spx.propagate({w}, ts);
        const double vEco = resEco.voltages.back()[1];
        const double vEcoRef = 1e-3 * (60.0 * 10.0 / 70.0);
        std::printf("    SPX ECO V_dc(node 2)=%.6f V (analytic %.6f V)\n", vEco, vEcoRef);
        check(okEco && std::abs(vEco - vEcoRef) < 1e-3,
              "SPX Woodbury ECO matches analytic parallel resistance update");
    }

    std::printf("\n%s (%d failure%s)\n", g_fail ? "FAILED" : "ALL PASSED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail ? 1 : 0;
}
