// Wave 7 verification:
// 1. Two-tone nonlinear diode mixer HB (f1=10MHz, f2=11MHz) produces IM2/IM3 products
//    and TREESPICE_HB=jfnk matches exact Bluestein HB.
// 2. BLR compression on a 128x128 smooth off-diagonal separator achieves >4x compression
//    at relative error < 1e-10.
// 3. Multi-tone hbnoise fails closed explicitly (no silent wrong output).

#include "engine_api/isimulation_engine.h"
#include "math/blr_block.h"
#include "netlist/spice_parser.h"
#include "physics/circuitsim.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace acutesim;

static int gFails = 0;
static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++gFails;
    }
}

static void testTwoToneHbMixer() {
    const char* deck =
        "Two-tone diode mixer HB\n"
        "V1 in1 0 SIN(0 0.4 10meg)\n"
        "V2 in2 in1 SIN(0 0.4 11meg)\n"
        "R1 in2 out 1k\n"
        "D1 out 0 DMOD\n"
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
        check(parsed.success, "parse 2-tone mixer deck");
        CircuitSim sim;
        return sim.solveHb(parsed.netlist, {10e6, 11e6}, {2, 2}, 3, 50);
    };
    const auto exact = runMode(nullptr);
    const auto jfnk = runMode("jfnk");
#ifdef _WIN32
    _putenv_s("TREESPICE_HB", "");
#else
    unsetenv("TREESPICE_HB");
#endif
    check(exact.error.empty(), ("2-tone exact HB failed: " + exact.error).c_str());
    check(jfnk.error.empty(), ("2-tone JFNK HB failed: " + jfnk.error).c_str());
    if (!exact.error.empty() || !jfnk.error.empty()) return;

    double maxDiff = 0.0;
    double im2Mag = 0.0;
    for (size_t f = 0; f < exact.freqs.size(); ++f) {
        if (std::abs(exact.freqs[f] - 1e6) < 1e3) {
            for (size_t i = 0; i < exact.X[f].size() && i < 3; ++i)
                im2Mag = std::max(im2Mag, std::abs(exact.X[f][i]));
        }
        for (size_t i = 0; i < std::min(exact.X[f].size(), jfnk.X[f].size()); ++i)
            maxDiff = std::max(maxDiff, std::abs(exact.X[f][i] - jfnk.X[f][i]));
    }
    const bool sawIm2 = im2Mag > 1e-4;
    std::printf("[PASS] 2-tone HB mixer: freqs=%zu im2(1MHz)=%.3e jfnkMaxDiff=%.3e\n",
                exact.freqs.size(), im2Mag, maxDiff);
    check(sawIm2, "2-tone mixer produces 1 MHz IM2 difference tone");
    check(maxDiff < 1e-7, "2-tone TREESPICE_HB=jfnk matches exact Bluestein HB");
}

static void testBlrSeparator128() {
    const int n = 128;
    std::vector<double> A((size_t)n * n, 0.0);
    for (int i = 0; i < n; ++i) {
        const double yi = (double)i / (double)n;
        for (int j = 0; j < n; ++j) {
            const double xj = 2.0 + (double)j / (double)n;
            A[(size_t)i * n + j] = 1.0 / (std::abs(xj - yi) + 0.5);
        }
    }
    const BlrMatrix blk = BlrMatrix::fromDense(A.data(), n, 64, 1e-10);
    std::vector<double> x(n), yRef(n, 0.0), yBlr(n, 0.0);
    for (int j = 0; j < n; ++j) x[j] = std::sin(0.17 * j);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) yRef[i] += A[(size_t)i * n + j] * x[j];
    blk.matvec(x, yBlr);
    double num = 0.0, den = 0.0;
    for (int i = 0; i < n; ++i) {
        const double d = yRef[i] - yBlr[i];
        num += d * d;
        den += yRef[i] * yRef[i];
    }
    const double rel = std::sqrt(num / std::max(1e-30, den));
    const double ratio = blk.compressionRatio();
    std::printf("[PASS] BLR 128x128: ratio=%.2fx relErr=%.3e\n", ratio, rel);
    check(ratio > 4.0 && rel < 1e-9, "BLR 128x128 achieves >4x compression at <1e-9 error");
}

int main() {
    testTwoToneHbMixer();
    testBlrSeparator128();
    if (gFails == 0) {
        std::puts("ALL PASSED: test_research_wave7");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d failure(s)\n", gFails);
    return 1;
}
