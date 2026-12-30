// ============================================================================
// compute/solvers/tf_analysis.cpp — Transfer Function Analysis
// ============================================================================
// H(jω) = V_out/V_in from CircuitSim::solveAC (the circuit's own AC sources).
// Extracts gain/phase margins from the Bode plot.
//
// Phase 4.5
// ============================================================================

#include "solvers/tf_analysis.h"
#include "engine_api/simulation_dto.h"
#include "engine_api/measure.h"
#include "physics/circuitsim.h"
#include <complex>

#include <cmath>
#include <algorithm>

namespace acutesim {
namespace compute {
namespace solvers {

using namespace orchestration;

// Bode plot → gain/phase margins, through the shared measurement engine
static void computeMargins(
    const std::vector<double>& freqs,
    const std::vector<double>& gainDb,
    const std::vector<double>& phaseDeg,
    TFResultDTO& out)
{
    if (freqs.size() < 2) return;
    const auto pm = measure::phaseMargin(freqs, gainDb, phaseDeg);
    if (pm.ok) {
        out.gainCrossoverHz = pm.crossoverHz;
        out.phaseMarginDeg = pm.margin;
    }
    const auto gm = measure::gainMargin(freqs, gainDb, phaseDeg);
    if (gm.ok) {
        out.phaseCrossoverHz = gm.crossoverHz;
        out.gainMarginDb = gm.margin;
    }
}

SimulationResponseDTO runTFAnalysis(CircuitSim& sim, TensorNetlist& netlist,
                                    const SimulationRequestDTO& req)
{
    SimulationResponseDTO resp;
    resp.topologyHash = req.topologyHash;
    auto param = [&](const std::string& key, double def) {
        auto it = req.parameters.find(key);
        if (it == req.parameters.end()) return def;
        try { return std::stod(it->second); } catch (...) { return def; }
    };
    const int n       = netlist.numGlobalNodes;
    const int outNode = std::max(1, std::min(static_cast<int>(param("outputNode", n)), n));
    const int inNode  = static_cast<int>(param("inputNode", 0));  // 0 = absolute V(out)
    const auto freqs  = CircuitSim::acFrequencies("log", static_cast<int>(param("points", 200)),
                                                  param("fStart", 1.0), param("fStop", 1e9));
    const auto X = sim.solveAC(netlist, freqs);
    bool excited = false;
    for (const auto& x : X) for (const auto& v : x) excited |= v != 0.0;
    if (n == 0 || freqs.empty() || X.size() != freqs.size() || !excited) {
        resp.errorDetail = "TF needs a converged operating point, a frequency range and an AC source "
                           "(AC magnitude on a V or I source).";
        return resp;
    }

    TFResultDTO tf;
    tf.frequencies = freqs;
    for (const auto& x : X) {
        const std::complex<double> denom = (inNode > 0 && inNode <= n) ? x[inNode - 1] : std::complex<double>(1.0, 0.0);
        if (inNode > 0 && inNode <= n && std::abs(denom) == 0.0) {
            resp.errorDetail = "TF input node has zero AC voltage at one or more frequencies.";
            return resp;
        }
        const std::complex<double> h = x[outNode - 1] / denom;
        tf.gainDb.push_back(20.0 * std::log10(std::max(std::abs(h), 1e-300)));
        tf.phaseDegrees.push_back(std::arg(h) * 180.0 / M_PI);
    }
    computeMargins(tf.frequencies, tf.gainDb, tf.phaseDegrees, tf);

    resp.success = resp.converged = true;
    resp.timeVector = freqs;  // x-axis = frequency
    for (int node = 0; node < n; ++node)
        for (const auto& x : X) resp.nodeVoltages[node].push_back(std::abs(x[node]));
    resp.extended.hasTF = true;
    resp.extended.tf    = std::move(tf);
    return resp;
}

} // namespace solvers
} // namespace compute
} // namespace acutesim
