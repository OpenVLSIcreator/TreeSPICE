// ============================================================================
// compute/solvers/fourier_analysis.cpp — Fourier / THD Analysis
// ============================================================================
// Post-processes a transient waveform to extract harmonic content via DFT.
// Computes Total Harmonic Distortion (THD%) as defined by IEC 61000-3-2.
//
// Self-registers into AnalysisRegistry at static-init time.
// Phase 4.5
// ============================================================================

#include "solvers/fourier_analysis.h"
#include "engine_api/simulation_dto.h"

#include <cmath>
#include <algorithm>
#include <numeric>
#include <complex>

namespace acutesim {
namespace compute {
namespace solvers {

using namespace orchestration;
using Complex = std::complex<double>;

// Non-uniform trapezoidal-rule DFT at a single frequency, normalized by the
// window's integral (handles adaptive transient steps and Hann coherent gain).
static Complex weightedDFT(const std::vector<double>& timeVector,
                           const std::vector<double>& windowed,
                           const std::vector<double>& weights,
                           double wSum,
                           double freqHz)
{
    const double t0 = timeVector.front();
    const double twoPiF = 2.0 * M_PI * freqHz;
    double re = 0.0, im = 0.0;
    const size_t N = windowed.size();
    for (size_t i = 0; i < N; ++i) {
        const double theta = twoPiF * (timeVector[i] - t0);
        const double vw = windowed[i] * weights[i];
        re += vw * std::cos(theta);
        im -= vw * std::sin(theta);
    }
    return Complex(re / wSum, im / wSum);
}

SimulationResponseDTO runFourierAnalysis(
    const TensorNetlist& /*netlist*/,
    const std::vector<double>& timeVector,
    const std::vector<double>& waveform,
    const SimulationRequestDTO& req)
{
    SimulationResponseDTO resp;
    resp.topologyHash = req.topologyHash;

    const size_t N = waveform.size();
    if (N < 4 || timeVector.size() != N) {
        resp.success      = false;
        resp.errorDetail  = "Fourier analysis: insufficient transient data (need >= 4 matching time/waveform samples)";
        return resp;
    }

    const double t0 = timeVector.front();
    const double T  = timeVector.back() - t0;
    if (!(T > 0.0) || !std::isfinite(T)) {
        resp.success      = false;
        resp.errorDetail  = "Fourier analysis: invalid non-positive time span";
        return resp;
    }

    // Extract parameters
    auto getParam = [&](const std::string& key, double def) -> double {
        auto it = req.parameters.find(key);
        if (it == req.parameters.end()) return def;
        try { return std::stod(it->second); } catch (...) { return def; }
    };
    auto getParamInt = [&](const std::string& key, int def) -> int {
        auto it = req.parameters.find(key);
        if (it == req.parameters.end()) return def;
        try { return std::stoi(it->second); } catch (...) { return def; }
    };

    double fundamentalFrequencyHz = getParam("fundamental", 1e3);
    int    harmonicCount = getParamInt("harmonics", 9);
    harmonicCount = std::max(1, std::min(harmonicCount, 20));

    FourierResultDTO fourier;
    fourier.fundamentalFrequencyHz = fundamentalFrequencyHz;

    const double toDB  = 20.0 / std::log(10.0);
    const double toDeg = 180.0 / M_PI;

    // Trapezoidal quadrature weights paired with a time-domain Hann window.
    std::vector<double> alpha(N);
    alpha[0] = 0.5 * std::max(0.0, timeVector[1] - timeVector[0]);
    for (size_t i = 1; i + 1 < N; ++i) {
        const double dl = std::max(0.0, timeVector[i] - timeVector[i - 1]);
        const double dr = std::max(0.0, timeVector[i + 1] - timeVector[i]);
        alpha[i] = 0.5 * (dl + dr);
    }
    alpha[N - 1] = 0.5 * std::max(0.0, timeVector[N - 1] - timeVector[N - 2]);

    std::vector<double> weights(N);
    double wSum = 0.0;
    double weightedMeanNum = 0.0;
    for (size_t i = 0; i < N; ++i) {
        const double w = 0.5 * (1.0 - std::cos(2.0 * M_PI * (timeVector[i] - t0) / T));
        weights[i] = w * alpha[i];
        wSum += weights[i];
        weightedMeanNum += waveform[i] * weights[i];
    }
    if (!(wSum > 0.0) || !std::isfinite(wSum)) {
        resp.success      = false;
        resp.errorDetail  = "Fourier analysis: degenerate time grid (zero window integral)";
        return resp;
    }

    // DC component removal using the window/time-weighted mean
    const double mean = weightedMeanNum / wSum;
    std::vector<double> sig(N);
    for (size_t i = 0; i < N; ++i) sig[i] = waveform[i] - mean;

    // Compute harmonic magnitudes via window-normalized non-uniform DFT
    double mag_fund = 0.0;
    double harm_power_sum = 0.0;

    for (int h = 1; h <= harmonicCount; ++h) {
        double freq = h * fundamentalFrequencyHz;
        Complex c   = weightedDFT(timeVector, sig, weights, wSum, freq);
        // One-sided peak amplitude: wSum already divides out the Hann coherent gain (~0.5).
        double mag  = std::abs(c) * 2.0;

        fourier.harmonicMagDb.push_back(
            toDB * std::log(std::max(mag, 1e-300)));
        fourier.harmonicPhaseDeg.push_back(std::arg(c) * toDeg);

        if (h == 1) {
            mag_fund = mag;
        } else {
            harm_power_sum += mag * mag;
        }
    }

    // THD% = sqrt(sum of harmonic^2) / fundamental * 100
    fourier.thdPercent = (mag_fund > 1e-30)
        ? (std::sqrt(harm_power_sum) / mag_fund * 100.0)
        : 0.0;

    resp.success              = true;
    resp.extended.hasFourier  = true;
    resp.extended.fourier     = std::move(fourier);

    return resp;
}

} // namespace solvers

} // namespace compute
} // namespace acutesim
