#pragma once
// SPX: Shared-Pole Exponential Operators for linear RC/RLC PDN dynamic IR drop and incremental ECO
// (Huang & Chen, arXiv:2612.29878).
// Implements real-pole shared Vector Fitting over DC + K imaginary-axis samples, FP64 Householder
// TSQR orthonormal state basis, closed-form PWL exponential propagation (zero time-step error),
// and exact Woodbury incremental conductance ECO updates.

#include "math/linalg.h"

#include <complex>
#include <string>
#include <vector>

namespace acutesim {

struct SpxPwlWave {
    int portIdx = 0;               // index into SpxOptions::ports
    std::vector<double> times;     // strictly non-decreasing breakpoints [s]
    std::vector<double> currents;  // current drawn from node (A) at each breakpoint
};

struct SpxOptions {
    std::vector<int> ports;        // 0-based node indices monitored/excited
    int numPoles = 6;              // shared real negative poles (paper uses 14-19 for full-chip RC)
    int vfIters = 10;              // Vector Fitting pole relocation iterations
    int numFreqs = 12;             // imaginary-axis samples j*omega_k (plus DC)
    double fMinHz = 1e6;
    double fMaxHz = 1e10;
};

struct SpxResult {
    std::vector<double> times;
    std::vector<std::vector<double>> voltages;  // [timeIdx][portIdx]
    double maxDrop = 0.0;
    std::string error;
};

class SpxModel {
public:
    // Builds a shared-pole exponential operator for G * v + C * dv/dt = B * i(t).
    bool build(const Csr_matrix& G, const Csr_matrix& C, const SpxOptions& opts, std::string* err = nullptr);

    // Evaluates closed-form PWL response at sampleTimes (zero time-discretization error).
    SpxResult propagate(const std::vector<SpxPwlWave>& waves, const std::vector<double>& sampleTimes) const;

    // Exact incremental ECO update: adds conductance dG between nodeA and nodeB (either may be -1 for GND)
    // via Woodbury identity across the shared poles without rebuilding from scratch.
    bool applyEcoConductance(int nodeA, int nodeB, double dG, std::string* err = nullptr);

    const std::vector<double>& poles() const { return poles_; }  // positive magnitudes a_p (poles at -a_p)
    int basisRank() const { return r_; }

private:
    bool buildFromSamples(const std::vector<std::vector<double>>& Hdc,
                          const std::vector<std::vector<std::vector<std::complex<double>>>>& Hjw);

    Csr_matrix G_, C_;
    SpxOptions opts_;
    std::vector<double> omegas_;
    std::vector<double> poles_;  // positive values a_p: pole s_p = -a_p
    int n_ = 0, p_ = 0, r_ = 0;
    // Joint state matrices reduced on port set: V(s) ≈ D + sum_k R_k / (s + a_k)
    std::vector<double> D_;                          // p x p direct feedthrough
    std::vector<std::vector<double>> R_;             // [k][i*p + j] residue matrix at pole -a_k
    std::vector<std::vector<double>> Qbasis_;        // orthonormal TSQR basis columns
    // Cached Woodbury-updated transfer matrices H(s_k) = (G + s_k C)^{-1} B on ports (p x p each)
    std::vector<std::vector<std::complex<double>>> Hw_;
    std::vector<double> Hdc_;
    // Full-node columns at each frequency sample (used for exact Woodbury port updates)
    std::vector<std::vector<double>> Zdc_;           // [port][node]
    std::vector<std::vector<std::vector<std::complex<double>>>> Zjw_;  // [freq][port][node]
};

}  // namespace acutesim
