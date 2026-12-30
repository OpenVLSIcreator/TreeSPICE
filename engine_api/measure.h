// Shared measurement engine: pure waveform, AC/RF/spectrum, and family/MC statistics functions
// callable from in-deck .meas (attachMeasures), CLI post-processing, and GUI calculators.
// .meas / .measure (ngspice chapter 11.4): TRIG/TARG, FIND/DERIV AT|WHEN, WHEN, AVG|RMS|MIN|MAX|PP|INTEG|MAX_AT|MIN_AT
// with FROM/TO, and PARAM over earlier measures, over a finished tran, dc or ac response.
#pragma once
#include "simulation_dto.h"

#include <complex>
#include <iosfwd>
#include <optional>
#include <string>
#include <vector>

#ifndef ENGINE_API
  #define ENGINE_API
#endif

namespace acutesim {

namespace measure {

// Result of a scalar measurement. Fail-closed: ok is false and error explains why on invalid input.
struct ScalarMeasure {
    bool        ok = false;
    double      value = 0.0;
    double      at = 0.0;     // auxiliary x coordinate (crossing time, extreme location, crossover Hz, etc.)
    std::string error;
};

// Crossing direction for threshold lookups.
enum class EdgeDir : int {
    Rise  = 0,
    Fall  = 1,
    Cross = 2
};

// Parameters for locating a single threshold crossing on (x, y).
struct CrossSpec {
    double                threshold = 0.0;
    EdgeDir               dir = EdgeDir::Cross;
    int                   occurrence = 1;     // 1-based; ignored when last == true
    bool                  last = false;
    std::optional<double> td = std::nullopt;  // if set, ignore crossings with x < *td
};

// Result of derivative over an entire waveform.
struct WaveformResult {
    bool                ok = false;
    std::vector<double> x;
    std::vector<double> y;
    std::string         error;
};

// Result of bandwidth extraction from a dB magnitude response vs frequency (Hz).
struct BandwidthResult {
    bool        ok = false;
    double      lowHz = 0.0;        // lower -dropDb cutoff (NaN for lowpass)
    double      highHz = 0.0;       // upper -dropDb cutoff (NaN for highpass)
    double      bandwidthHz = 0.0;  // highHz - lowHz (bandpass), highHz (lowpass), NaN (highpass)
    double      centerHz = 0.0;     // sqrt(lowHz * highHz) for bandpass, else peakHz
    double      peakHz = 0.0;
    double      peakDb = 0.0;
    std::string error;
};

// Result of loop-stability margin extraction (phase margin in degrees, gain margin in dB).
struct MarginResult {
    bool        ok = false;
    double      margin = 0.0;
    double      crossoverHz = 0.0;
    std::string error;
};

// Periodic window function for FFT-based spectral metrics.
enum class WindowType : int {
    Rect = 0,
    Hann = 1,
    BlackmanHarris = 2
};

// Result of uniform-resampled FFT spectral analysis (THD, SNR, SINAD, ENOB).
struct SpectrumResult {
    bool                ok = false;
    double              sampleRateHz = 0.0;
    double              fundamentalHz = 0.0;
    double              fundamentalAmp = 0.0;  // peak amplitude of fundamental tone
    double              dc = 0.0;
    double              thdRatio = 0.0;        // sqrt(sum_{h=2..H} P_h / P_1)
    double              thdPercent = 0.0;      // thdRatio * 100
    double              thdDb = 0.0;           // 20 * log10(thdRatio)
    double              snrDb = 0.0;           // 10 * log10(P_1 / P_noise)
    double              sinadDb = 0.0;         // 10 * log10(P_1 / (P_noise + P_harm))
    double              enob = 0.0;            // (sinadDb - 1.76091259) / 6.02059991
    std::vector<double> harmonicAmps;          // [0] = fundamental (h=1), [1] = h=2, ...
    std::vector<double> frequencies;           // one-sided bin frequencies [0..N/2]
    std::vector<double> magnitudes;            // one-sided peak-amplitude spectrum
    std::string         error;
};

// ── Waveform metrics (support ascending and descending monotonic x) ─────────────────────────────
// Window bounds from/to are clamped to [min(x), max(x)]. On descending x, reversed from>to is swapped.
// On ascending x, from>to fails closed. For avg/rms/integ on descending x, integration runs in ascending x.
ENGINE_API ScalarMeasure min(const std::vector<double>& x, const std::vector<double>& y,
                             std::optional<double> from = std::nullopt,
                             std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure max(const std::vector<double>& x, const std::vector<double>& y,
                             std::optional<double> from = std::nullopt,
                             std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure minAt(const std::vector<double>& x, const std::vector<double>& y,
                               std::optional<double> from = std::nullopt,
                               std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure maxAt(const std::vector<double>& x, const std::vector<double>& y,
                               std::optional<double> from = std::nullopt,
                               std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure pp(const std::vector<double>& x, const std::vector<double>& y,
                            std::optional<double> from = std::nullopt,
                            std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure avg(const std::vector<double>& x, const std::vector<double>& y,
                             std::optional<double> from = std::nullopt,
                             std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure mean(const std::vector<double>& x, const std::vector<double>& y,
                              std::optional<double> from = std::nullopt,
                              std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure rms(const std::vector<double>& x, const std::vector<double>& y,
                             std::optional<double> from = std::nullopt,
                             std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure integ(const std::vector<double>& x, const std::vector<double>& y,
                               std::optional<double> from = std::nullopt,
                               std::optional<double> to = std::nullopt);

// Linear interpolation and segment slope at x = atX.
ENGINE_API ScalarMeasure valueAt(const std::vector<double>& x, const std::vector<double>& y, double atX);
ENGINE_API ScalarMeasure derivAt(const std::vector<double>& x, const std::vector<double>& y, double atX);
// Derivative waveform dy/dx (3-point non-uniform Lagrange formula at interior samples, exact for quadratics).
ENGINE_API WaveformResult deriv(const std::vector<double>& x, const std::vector<double>& y);

// Threshold crossing lookup (in sample order) and full crossing list.
ENGINE_API ScalarMeasure cross(const std::vector<double>& x, const std::vector<double>& y, const CrossSpec& spec);
ENGINE_API std::vector<double> crosses(const std::vector<double>& x, const std::vector<double>& y,
                                       double threshold, EdgeDir dir = EdgeDir::Cross,
                                       std::optional<double> td = std::nullopt);

// Propagation delay: targ crossing x minus trig crossing x (at = trig crossing x).
ENGINE_API ScalarMeasure delay(const std::vector<double>& x1, const std::vector<double>& y1, const CrossSpec& trig,
                               const std::vector<double>& x2, const std::vector<double>& y2, const CrossSpec& targ);

// Transition time between lowFrac and highFrac of [yLow, yHigh] (defaults to window [min, max]).
ENGINE_API ScalarMeasure riseTime(const std::vector<double>& x, const std::vector<double>& y,
                                  double lowFrac = 0.1, double highFrac = 0.9,
                                  std::optional<double> from = std::nullopt,
                                  std::optional<double> to = std::nullopt,
                                  std::optional<double> yLow = std::nullopt,
                                  std::optional<double> yHigh = std::nullopt,
                                  int occurrence = 1);
ENGINE_API ScalarMeasure fallTime(const std::vector<double>& x, const std::vector<double>& y,
                                  double lowFrac = 0.1, double highFrac = 0.9,
                                  std::optional<double> from = std::nullopt,
                                  std::optional<double> to = std::nullopt,
                                  std::optional<double> yLow = std::nullopt,
                                  std::optional<double> yHigh = std::nullopt,
                                  int occurrence = 1);
// Slew rate dV/dt between lowFrac and highFrac (positive for rising, negative for falling).
ENGINE_API ScalarMeasure slewRate(const std::vector<double>& x, const std::vector<double>& y,
                                  bool rising = true, double lowFrac = 0.1, double highFrac = 0.9,
                                  std::optional<double> from = std::nullopt,
                                  std::optional<double> to = std::nullopt,
                                  std::optional<double> yLow = std::nullopt,
                                  std::optional<double> yHigh = std::nullopt,
                                  int occurrence = 1);

// Periodic signal metrics. dutyCycle returns fraction in [0, 1].
ENGINE_API ScalarMeasure period(const std::vector<double>& x, const std::vector<double>& y,
                                std::optional<double> threshold = std::nullopt,
                                EdgeDir dir = EdgeDir::Rise, int occurrence = 1,
                                std::optional<double> from = std::nullopt,
                                std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure frequency(const std::vector<double>& x, const std::vector<double>& y,
                                   std::optional<double> threshold = std::nullopt,
                                   EdgeDir dir = EdgeDir::Rise, int occurrence = 1,
                                   std::optional<double> from = std::nullopt,
                                   std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure dutyCycle(const std::vector<double>& x, const std::vector<double>& y,
                                   std::optional<double> threshold = std::nullopt,
                                   int occurrence = 1,
                                   std::optional<double> from = std::nullopt,
                                   std::optional<double> to = std::nullopt);

// Step-response metrics. overshoot/undershoot return % of |finalVal - initialVal| (>= 0).
ENGINE_API ScalarMeasure overshoot(const std::vector<double>& x, const std::vector<double>& y,
                                   double initialVal, double finalVal,
                                   std::optional<double> from = std::nullopt,
                                   std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure undershoot(const std::vector<double>& x, const std::vector<double>& y,
                                    double initialVal, double finalVal,
                                    std::optional<double> from = std::nullopt,
                                    std::optional<double> to = std::nullopt);
// Elapsed time from startX (default: window start) until y remains within ±tolFrac*|refStep| (default |finalVal|).
ENGINE_API ScalarMeasure settlingTime(const std::vector<double>& x, const std::vector<double>& y,
                                      double finalVal, double tolFrac = 0.02,
                                      std::optional<double> startX = std::nullopt,
                                      std::optional<double> endX = std::nullopt,
                                      std::optional<double> refStep = std::nullopt);

// ── AC / RF / frequency metrics ─────────────────────────────────────────────────────────────────
ENGINE_API std::vector<double> unwrapPhaseDeg(const std::vector<double>& phaseDeg);
ENGINE_API BandwidthResult bandwidth(const std::vector<double>& freqs,
                                     const std::vector<double>& magDb,
                                     double dropDb = 3.0);
ENGINE_API MarginResult phaseMargin(const std::vector<double>& freqs,
                                    const std::vector<double>& magDb,
                                    const std::vector<double>& phaseDeg);
ENGINE_API MarginResult phaseMargin(const std::vector<double>& freqs,
                                    const std::vector<std::complex<double>>& loopGain);
ENGINE_API MarginResult gainMargin(const std::vector<double>& freqs,
                                   const std::vector<double>& magDb,
                                   const std::vector<double>& phaseDeg);
ENGINE_API MarginResult gainMargin(const std::vector<double>& freqs,
                                   const std::vector<std::complex<double>>& loopGain);

// Uniform-resampled radix-2 FFT spectral analysis over [from, to) (periodic endpoint excluded).
// fftSize == 0 selects a power of 2 automatically (>= max(64, n), capped at 1<<18).
// fundamentalHz <= 0 auto-detects the strongest non-DC bin.
ENGINE_API SpectrumResult analyzeSpectrum(const std::vector<double>& x, const std::vector<double>& y,
                                          double fundamentalHz = 0.0, int numHarmonics = 9,
                                          WindowType window = WindowType::Hann, size_t fftSize = 0,
                                          std::optional<double> from = std::nullopt,
                                          std::optional<double> to = std::nullopt);
// Convenience scalar wrappers around analyzeSpectrum (thd returns %, snr/sinad return dB, enob returns bits).
ENGINE_API ScalarMeasure thd(const std::vector<double>& x, const std::vector<double>& y,
                             double fundamentalHz = 0.0, int numHarmonics = 9,
                             WindowType window = WindowType::Hann, size_t fftSize = 0,
                             std::optional<double> from = std::nullopt,
                             std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure snr(const std::vector<double>& x, const std::vector<double>& y,
                             double fundamentalHz = 0.0, int numHarmonics = 9,
                             WindowType window = WindowType::Hann, size_t fftSize = 0,
                             std::optional<double> from = std::nullopt,
                             std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure sinad(const std::vector<double>& x, const std::vector<double>& y,
                               double fundamentalHz = 0.0, int numHarmonics = 9,
                               WindowType window = WindowType::Hann, size_t fftSize = 0,
                               std::optional<double> from = std::nullopt,
                               std::optional<double> to = std::nullopt);
ENGINE_API ScalarMeasure enob(const std::vector<double>& x, const std::vector<double>& y,
                              double fundamentalHz = 0.0, int numHarmonics = 9,
                              WindowType window = WindowType::Hann, size_t fftSize = 0,
                              std::optional<double> from = std::nullopt,
                              std::optional<double> to = std::nullopt);

// ── Family / Monte Carlo aggregation helpers ────────────────────────────────────────────────────
ENGINE_API ScalarMeasure familyMin(const std::vector<double>& values);
ENGINE_API ScalarMeasure familyMax(const std::vector<double>& values);
ENGINE_API ScalarMeasure familyMean(const std::vector<double>& values);
ENGINE_API ScalarMeasure familyStd(const std::vector<double>& values, bool sample = true);
// Linear-interpolated percentile with p in [0, 100] (p=50 is median).
ENGINE_API ScalarMeasure familyPercentile(const std::vector<double>& values, double p);

}  // namespace measure

// Evaluate the response's netlist .meas cards (kind 'm') that apply to its analysis into r.measures: one set per
// part of a nested .dc / .temp / .step run (MeasureResultDTO::step is the part's index, as splitByOuter orders them).
ENGINE_API void attachMeasures(compute::orchestration::SimulationResponseDTO& r);

// ngspice's text for the measures of one part: "name = value" lines, or the failure message.
ENGINE_API void writeMeasures(std::ostream& os, const compute::orchestration::SimulationResponseDTO& r, int step);

}  // namespace acutesim
