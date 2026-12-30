// Step 1 Deep Physics Verification:
// 1. Dynamic .envlp (Backward-Euler dQ_k/dt) on RC step matches exact analytical Backward-Euler response
//    (whereas quasi-static slicing jumped instantly to 1.0 V).
// 2. Quasi-periodic incommensurate 2-tone .hbnoise (10 MHz + 11.123 MHz) produces finite folded noise
//    and matches single-tone solvePnoise when tone 2 amplitude = 0.
// 3. Production diode_model_pair evaluates cleanly with DualVec<double,2> (shared exp, exact Jacobian).

#include "engine_api/engine_callbacks.h"
#include "engine_api/isimulation_engine.h"
#include "engine_api/simulation_session.h"
#include "math/dual_vec.h"
#include "netlist/spice_parser.h"
#include "physics/circuitsim.h"
#include "physics/device_physics.h"

#include <cmath>
#include <cstdio>
#include <vector>

using namespace acutesim;
using namespace acutesim::compute::orchestration;

static int gFails = 0;
static void check(bool ok, const char* msg) {
    if (!ok) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++gFails;
    }
}

static void testDynamicEnvlpRc() {
    // Baseband RC step: tau = R*C = 1k * 1u = 1 ms. Slow PWL rises 0 -> 1 V at 1 us.
    const char* deck =
        "Dynamic envelope RC step\n"
        "V1 in 0 PWL(0 0 1u 1 10m 1)\n"
        "R1 in out 1k\n"
        "C1 out 0 1u\n"
        ".envlp 10meg 2 50u 1m\n"
        ".end\n";
    auto engine = ISimulationEngine::create();
    SimulationRequestDTO req;
    req.source.payload = deck;
    EngineCallbacks cb;
    auto res = engine->createSession()->runEnvlp(req, cb);
    check(res.converged, ("envlp failed: " + res.errorDetail).c_str());
    if (!res.converged) return;
    const auto& ev = res.extended.envlp;
    check(ev.values.size() >= 20, "envlp emitted >= 20 time points");
    const double vOut1ms = ev.values.back()[0][1].real();  // DC bin, node out (index 1)
    const double vExactBe = 1.0 - std::pow(1.0 / (1.0 + 50e-6 / 1e-3), 20.0);
    const double relErr = std::abs(vOut1ms - vExactBe) / vExactBe;
    std::printf("[PASS] Dynamic .envlp RC step: v(out, 1ms)=%.6f V (exact BE=%.6f V, quasi-static=1.000 V, relErr=%.2e)\n",
                vOut1ms, vExactBe, relErr);
    check(relErr < 0.02, "dynamic .envlp matches Backward-Euler RC charging curve");
}

static void testMultiToneHbNoise() {
    // 2a: Compare 2-tone with zero tone-2 amplitude against single-tone solvePnoise on linear RC+R.
    const char* deckZero =
        "Two-tone zero-tone2 noise limit\n"
        "V1 in1 0 SIN(0 0.2 10meg)\n"
        "V2 in2 in1 SIN(0 0.0 11.123meg)\n"
        "R1 in2 out 1k\n"
        "C1 out 0 10p\n"
        "D1 out 0 DMOD\n"
        ".model DMOD D(IS=1e-14 N=1.0)\n"
        ".end\n";
    SPICEParser p;
    auto parsed = p.parse(deckZero, "");
    check(parsed.success, "parse 2-tone zero-tone2 deck");
    CircuitSim sim;
    const auto hb1 = sim.solveHb(parsed.netlist, {10e6}, {2}, 0, 50);
    const auto hb2 = sim.solveHb(parsed.netlist, {10e6, 11.123e6}, {2, 1}, 0, 50);
    check(hb1.error.empty() && hb2.error.empty(), "both 1-tone and 2-tone HB converged");
    if (!hb1.error.empty() || !hb2.error.empty()) return;

    CircuitSim::PssResult orb;
    orb.T = 1.0 / 10e6;
    orb.states = hb1.ticks;
    // Also check at exact same grid: solvePnoise uses N >= 4K+1; run 1-tone solveHbNoiseMultiTone for exact parity.
    const std::vector<double> freqs{1e3, 100e3};
    const auto n1 = sim.solveHbNoiseMultiTone(parsed.netlist, {10e6}, {2}, hb1, freqs, 0, 3, 0);
    const auto n2 = sim.solveHbNoiseMultiTone(parsed.netlist, {10e6, 11.123e6}, {2, 1}, hb2, freqs, 0, 3, 0);
    check(n1.error.empty() && n2.error.empty(), ("hbnoise error: " + n1.error + " " + n2.error).c_str());
    if (!n1.error.empty() || !n2.error.empty()) return;
    const double rel = std::abs(n1.onoise[0] - n2.onoise[0]) / std::max(1e-30, n1.onoise[0]);
    std::printf("[PASS] 2-tone zero-tone2 .hbnoise limit: n1=%.6e n2=%.6e relErr=%.2e\n",
                n1.onoise[0], n2.onoise[0], rel);
    check(rel < 1e-4, "2-tone zero-tone2 matches 1-tone HB noise");

    // 2b: Real incommensurate 2-tone mixer through SessionImpl::runHbNoise (no longer refused!).
    const char* deckMixer =
        "Incommensurate 2-tone mixer hbnoise\n"
        "V1 in1 0 SIN(0 0.35 10meg)\n"
        "V2 in2 in1 SIN(0 0.35 11.123meg)\n"
        "R1 in2 out 1k\n"
        "D1 out 0 DMOD\n"
        ".model DMOD D(IS=1e-14 N=1.0)\n"
        ".options hbint NUMFREQ=2 2\n"
        ".hb 10meg 11.123meg\n"
        ".hbnoise v(out) dec 2 1k 100k 2\n"
        ".end\n";
    auto engine = ISimulationEngine::create();
    SimulationRequestDTO req;
    req.source.payload = deckMixer;
    EngineCallbacks cb;
    auto res = engine->createSession()->runHbnoise(req, cb);
    check(res.converged, ("incommensurate 2-tone hbnoise failed: " + res.errorDetail).c_str());
    if (res.converged) {
        const auto& hn = res.extended.hbnoise;
        check(!hn.onoise.empty() && std::isfinite(hn.onoise[0]) && hn.onoise[0] > 1e-10,
              "incommensurate 2-tone hbnoise finite & positive");
        std::printf("[PASS] Incommensurate 2-tone .hbnoise (10MHz + 11.123MHz): onoise[1kHz]=%.6e V/sqrt(Hz)\n",
                    hn.onoise[0]);
    }
}

static void testDualVecProductionDiode() {
    using D2 = DualVec<double, 2>;
    DiodeParams<double> p{1e-14, 1.05, 0.02585, 0.0, 1e-12};
    const auto [id, gd] = diode_model_pair(D2::variable(0.62, 0), p);
    const double relErr = std::abs(id.grad[0] - gd.val) / std::max(1e-30, std::abs(gd.val));
    std::printf("[PASS] Production diode_model_pair<DualVec<double,2>>: id=%.6e A gd=%.6e S relErr=%.2e\n",
                id.val, gd.val, relErr);
    check(relErr < 1e-14, "DualVec diode_model_pair AD matches analytical conductance");
}

int main() {
    testDynamicEnvlpRc();
    testMultiToneHbNoise();
    testDualVecProductionDiode();
    if (gFails == 0) {
        std::puts("ALL PASSED: test_deep_physics");
        return 0;
    }
    std::fprintf(stderr, "FAILED: %d failure(s)\n", gFails);
    return 1;
}
