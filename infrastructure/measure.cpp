// Shared measurement engine and .meas evaluation (see engine_api/measure.h).
// Every vector is linear between its points, as ngspice reads it.
#include "engine_api/measure.h"
#include "engine_api/output.h"
#include "netlist/numparam.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <map>
#include <ostream>
#include <stdexcept>
#include <vector>

namespace acutesim {
using compute::orchestration::MeasureResultDTO;
using compute::orchestration::SimulationResponseDTO;

namespace {

constexpr double kPi = 3.14159265358979323846;
const char* const kOut = "out of interval";
constexpr double kFloorDb = -300.0;
constexpr double kMaxFftSize = 262144.0;  // 1 << 18
constexpr size_t kMaxAutoFftSize = 1u << 18;

measure::ScalarMeasure failScalar(const std::string& msg) {
    measure::ScalarMeasure m;
    m.ok = false;
    m.error = msg;
    return m;
}

measure::ScalarMeasure okScalar(double value, double at = 0.0) {
    if (!std::isfinite(value) || !std::isfinite(at)) return failScalar("non-finite result");
    measure::ScalarMeasure m;
    m.ok = true;
    m.value = value;
    m.at = at;
    return m;
}

// Validate x/y sizes and check x finiteness & monotonicity.
bool checkAxis(const std::vector<double>& x, const std::vector<double>& y,
               bool& descending, std::string& err) {
    if (x.size() != y.size()) { err = "x and y sizes differ"; return false; }
    if (x.size() < 2) { err = kOut; return false; }
    bool asc = true, desc = true;
    if (!std::isfinite(x[0])) { err = "non-finite x value"; return false; }
    for (size_t k = 1; k < x.size(); ++k) {
        if (!std::isfinite(x[k])) { err = "non-finite x value"; return false; }
        if (x[k] < x[k - 1]) asc = false;
        if (x[k] > x[k - 1]) desc = false;
    }
    if (!asc && !desc) { err = "non-monotonic sweep axis"; return false; }
    descending = !asc && desc;
    return true;
}

bool checkAllFinite(const std::vector<double>& v, const char* label, std::string& err) {
    for (double val : v) {
        if (!std::isfinite(val)) {
            err = std::string("non-finite ") + label + " value";
            return false;
        }
    }
    return true;
}

bool checkFreqAxis(const std::vector<double>& freqs, std::string& err) {
    if (freqs.size() < 2) { err = "need at least 2 frequency points"; return false; }
    if (!std::isfinite(freqs[0]) || freqs[0] < 0.0) { err = "frequencies must be finite and non-negative"; return false; }
    for (size_t k = 1; k < freqs.size(); ++k) {
        if (!std::isfinite(freqs[k]) || freqs[k] <= freqs[k - 1]) {
            err = "frequencies must be strictly increasing and finite";
            return false;
        }
    }
    return true;
}

// Resolve [from, to] clamped to the axis range. On descending x, reversed from > to is swapped.
bool resolveWindow(const std::vector<double>& x, bool descending,
                   std::optional<double> fromOpt, std::optional<double> toOpt,
                   double& lo, double& hi, std::string& err) {
    const double xMin = descending ? x.back() : x.front();
    const double xMax = descending ? x.front() : x.back();
    if (fromOpt && !std::isfinite(*fromOpt)) { err = kOut; return false; }
    if (toOpt && !std::isfinite(*toOpt)) { err = kOut; return false; }
    double f = fromOpt.value_or(xMin);
    double t = toOpt.value_or(xMax);
    if (descending && f > t) std::swap(f, t);
    lo = std::max(f, xMin);
    hi = std::min(t, xMax);
    if (!(lo <= hi)) { err = kOut; return false; }
    return true;
}

// Build ascending (rx, ry) view for algorithms that integrate/scan left-to-right.
void toAscending(const std::vector<double>& x, const std::vector<double>& y, bool descending,
                 std::vector<double>& rx, std::vector<double>& ry) {
    if (!descending) { rx = x; ry = y; return; }
    rx.assign(x.rbegin(), x.rend());
    ry.assign(y.rbegin(), y.rend());
}

// Locate a segment [i-1, i] containing t (works on ascending or descending segments).
bool findSegment(const std::vector<double>& x, double t, size_t& i) {
    if (!std::isfinite(t)) return false;
    for (i = 1; i < x.size(); ++i) {
        if ((x[i - 1] <= t && t <= x[i]) || (x[i] <= t && t <= x[i - 1])) return true;
    }
    return false;
}

double interpSegment(const std::vector<double>& x, const std::vector<double>& y, size_t i, double t) {
    const double dx = x[i] - x[i - 1];
    if (dx == 0.0) return y[i];
    return y[i - 1] + (t - x[i - 1]) * (y[i] - y[i - 1]) / dx;
}

// Interpolate frequency at fraction t in [0, 1] (log-frequency when both endpoints are positive).
double interpFreq(double f0, double f1, double t) {
    if (f0 > 0.0 && f1 > 0.0) {
        return f0 * std::pow(f1 / f0, t);
    }
    return f0 + t * (f1 - f0);
}

// Wrap angle in degrees into (-180, 180].
double wrapDeg(double deg) {
    double r = std::remainder(deg, 360.0);
    if (r <= -180.0) r += 360.0;
    return r;
}

// Locate the n-th (or last) threshold crossing in sample order, returning the segment index i and x position.
bool crossWithIndex(const std::vector<double>& x, const std::vector<double>& y,
                    const measure::CrossSpec& spec, size_t& segIdx, double& xCross, std::string& err) {
    if (x.size() != y.size()) { err = "x and y sizes differ"; return false; }
    if (x.size() < 2) { err = kOut; return false; }
    if (!std::isfinite(spec.threshold)) { err = "non-finite threshold"; return false; }
    if (spec.td && !std::isfinite(*spec.td)) { err = "non-finite td"; return false; }
    if (!spec.last && spec.occurrence < 1) { err = "occurrence must be >= 1"; return false; }
    for (size_t k = 0; k < x.size(); ++k) {
        if (!std::isfinite(x[k]) || !std::isfinite(y[k])) {
            err = "non-finite waveform value";
            return false;
        }
    }

    int count = 0;
    bool found = false;
    for (size_t k = 1; k < x.size(); ++k) {
        const double d0 = y[k - 1] - spec.threshold;
        const double d1 = y[k] - spec.threshold;
        const bool rise = (d0 < 0.0 && d1 >= 0.0);
        const bool fall = (d0 > 0.0 && d1 <= 0.0);
        if (!((spec.dir != measure::EdgeDir::Fall && rise) ||
              (spec.dir != measure::EdgeDir::Rise && fall))) continue;
        const double dd = d1 - d0;
        if (dd == 0.0) continue;
        const double tk = x[k - 1] + (0.0 - d0) * (x[k] - x[k - 1]) / dd;
        if (!std::isfinite(tk)) continue;
        if (spec.td && tk < *spec.td) continue;
        found = true;
        segIdx = k;
        xCross = tk;
        if (!spec.last && ++count >= spec.occurrence) return true;
    }
    if (found && spec.last) return true;
    err = kOut;
    return false;
}

// Slice an ascending waveform (rx, ry) to the closed window [lo, hi], linearly interpolating endpoints.
bool sliceAscending(const std::vector<double>& rx, const std::vector<double>& ry,
                    double lo, double hi,
                    std::vector<double>& sx, std::vector<double>& sy, std::string& err) {
    if (!(lo <= hi)) { err = kOut; return false; }
    size_t iLo = 0, iHi = 0;
    if (!findSegment(rx, lo, iLo) || !findSegment(rx, hi, iHi)) { err = kOut; return false; }
    sx.clear();
    sy.clear();
    const double yLo = interpSegment(rx, ry, iLo, lo);
    if (!std::isfinite(yLo)) { err = "non-finite y value"; return false; }
    sx.push_back(lo);
    sy.push_back(yLo);
    for (size_t k = iLo; k < rx.size() && rx[k] < hi; ++k) {
        if (rx[k] <= sx.back()) continue;
        if (!std::isfinite(ry[k])) { err = "non-finite y value"; return false; }
        sx.push_back(rx[k]);
        sy.push_back(ry[k]);
    }
    if (hi > sx.back() || sx.size() == 1) {
        const double yHi = interpSegment(rx, ry, iHi, hi);
        if (!std::isfinite(yHi)) { err = "non-finite y value"; return false; }
        sx.push_back(hi);
        sy.push_back(yHi);
    }
    return sx.size() >= 2;
}

// Compute transition edge (tStart, tEnd) between lowFrac and highFrac of [yLo, yHi].
measure::ScalarMeasure transitionEdge(const std::vector<double>& x, const std::vector<double>& y,
                                      bool rising, double lowFrac, double highFrac,
                                      std::optional<double> from, std::optional<double> to,
                                      std::optional<double> yLowOpt, std::optional<double> yHighOpt,
                                      int occurrence, double& outDeltaV) {
    bool descending = false;
    std::string err;
    if (!checkAxis(x, y, descending, err)) return failScalar(err);
    if (!std::isfinite(lowFrac) || !std::isfinite(highFrac) || !(0.0 < lowFrac && lowFrac < highFrac && highFrac < 1.0))
        return failScalar("fractions must satisfy 0 < lowFrac < highFrac < 1");
    if (occurrence < 1) return failScalar("occurrence must be >= 1");

    double lo = 0.0, hi = 0.0;
    if (!resolveWindow(x, descending, from, to, lo, hi, err)) return failScalar(err);
    if (!(lo < hi)) return failScalar(kOut);

    std::vector<double> rx, ry, sx, sy;
    toAscending(x, y, descending, rx, ry);
    if (!sliceAscending(rx, ry, lo, hi, sx, sy, err)) return failScalar(err);

    double yLo = 0.0, yHi = 0.0;
    if (yLowOpt && yHighOpt) {
        if (!std::isfinite(*yLowOpt) || !std::isfinite(*yHighOpt)) return failScalar("non-finite level bounds");
        yLo = *yLowOpt;
        yHi = *yHighOpt;
    } else {
        auto mm = std::minmax_element(sy.begin(), sy.end());
        yLo = yLowOpt.value_or(*mm.first);
        yHi = yHighOpt.value_or(*mm.second);
        if (!std::isfinite(yLo) || !std::isfinite(yHi)) return failScalar("non-finite level bounds");
    }
    if (!(yHi > yLo)) return failScalar("yHigh must exceed yLow");

    const double vLow  = yLo + lowFrac * (yHi - yLo);
    const double vHigh = yLo + highFrac * (yHi - yLo);
    const double vStart = rising ? vLow : vHigh;
    const double vEnd   = rising ? vHigh : vLow;
    outDeltaV = vEnd - vStart;

    // Track state so a runt excursion that drops back across vStart before reaching vEnd resets the edge.
    bool armed = false;
    double tStart = 0.0;
    int count = 0;

    for (size_t k = 1; k < sx.size(); ++k) {
        const double x0 = sx[k - 1], x1 = sx[k];
        const double y0 = sy[k - 1], y1 = sy[k];
        const double dy = y1 - y0;
        if (dy == 0.0) continue;

        auto crossT = [&](double thr) { return x0 + (thr - y0) * (x1 - x0) / dy; };

        if (rising) {
            // Check crossing of vStart (rising arms, falling resets if earlier than vEnd).
            if (y0 < vStart && y1 >= vStart) {
                tStart = crossT(vStart);
                armed = true;
            }
            if (armed && y0 > vStart && y1 <= vStart) {
                armed = false;
            }
            if (armed && y0 < vEnd && y1 >= vEnd) {
                const double tEnd = crossT(vEnd);
                armed = false;
                if (tEnd > tStart && ++count == occurrence) {
                    return okScalar(tEnd - tStart, tStart);
                }
            }
        } else {
            if (y0 > vStart && y1 <= vStart) {
                tStart = crossT(vStart);
                armed = true;
            }
            if (armed && y0 < vStart && y1 >= vStart) {
                armed = false;
            }
            if (armed && y0 > vEnd && y1 <= vEnd) {
                const double tEnd = crossT(vEnd);
                armed = false;
                if (tEnd > tStart && ++count == occurrence) {
                    return okScalar(tEnd - tStart, tStart);
                }
            }
        }
    }
    return failScalar(kOut);
}

// Extract (magDb, phaseDeg) from complex open-loop transfer function.
bool complexToBode(const std::vector<std::complex<double>>& h,
                   std::vector<double>& magDb, std::vector<double>& phaseDeg, std::string& err) {
    magDb.resize(h.size());
    phaseDeg.resize(h.size());
    for (size_t k = 0; k < h.size(); ++k) {
        if (!std::isfinite(h[k].real()) || !std::isfinite(h[k].imag())) {
            err = "non-finite complex loop gain";
            return false;
        }
        const double mag = std::abs(h[k]);
        magDb[k] = mag > 0.0 ? 20.0 * std::log10(mag) : kFloorDb;
        phaseDeg[k] = std::arg(h[k]) * (180.0 / kPi);
    }
    return true;
}

// Deterministic radix-2 Cooley-Tukey FFT (power-of-2 length).
void radix2Fft(std::vector<std::complex<double>>& a) {
    const size_t n = a.size();
    for (size_t i = 1, j = 0; i < n; ++i) {
        size_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(a[i], a[j]);
    }
    for (size_t len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * kPi / static_cast<double>(len);
        const std::complex<double> wlen(std::cos(ang), std::sin(ang));
        for (size_t i = 0; i < n; i += len) {
            std::complex<double> wk(1.0, 0.0);
            for (size_t j = 0; j < len / 2; ++j) {
                const std::complex<double> u = a[i + j];
                const std::complex<double> v = a[i + j + len / 2] * wk;
                a[i + j] = u + v;
                a[i + j + len / 2] = u - v;
                wk *= wlen;
            }
        }
    }
}

bool isPow2(size_t n) { return n >= 8 && (n & (n - 1)) == 0; }

size_t nextPow2(size_t n) {
    size_t p = 64;
    while (p < n && p < kMaxAutoFftSize) p <<= 1;
    return p;
}

// Fold a frequency >= 0 into the Nyquist interval [0, fs/2].
double foldFreq(double f, double fs) {
    double r = std::fmod(std::abs(f), fs);
    if (r > 0.5 * fs) r = fs - r;
    return r;
}

}  // namespace

// ════════════════════════════════════════════════════════════════════════════
// Public measurement library: acutesim::measure
// ════════════════════════════════════════════════════════════════════════════
namespace measure {

ScalarMeasure min(const std::vector<double>& x, const std::vector<double>& y,
                  std::optional<double> from, std::optional<double> to) {
    bool descending = false;
    std::string err;
    if (!checkAxis(x, y, descending, err)) return failScalar(err);
    double lo = 0.0, hi = 0.0;
    if (!resolveWindow(x, descending, from, to, lo, hi, err)) return failScalar(err);

    size_t best = 0;
    bool any = false;
    for (size_t k = 0; k < x.size(); ++k) {
        if (x[k] < lo || x[k] > hi) continue;
        if (!std::isfinite(y[k])) return failScalar("non-finite y value");
        if (!any || y[k] < y[best]) best = k;
        any = true;
    }
    if (!any) return failScalar(kOut);
    return okScalar(y[best], x[best]);
}

ScalarMeasure max(const std::vector<double>& x, const std::vector<double>& y,
                  std::optional<double> from, std::optional<double> to) {
    bool descending = false;
    std::string err;
    if (!checkAxis(x, y, descending, err)) return failScalar(err);
    double lo = 0.0, hi = 0.0;
    if (!resolveWindow(x, descending, from, to, lo, hi, err)) return failScalar(err);

    size_t best = 0;
    bool any = false;
    for (size_t k = 0; k < x.size(); ++k) {
        if (x[k] < lo || x[k] > hi) continue;
        if (!std::isfinite(y[k])) return failScalar("non-finite y value");
        if (!any || y[k] > y[best]) best = k;
        any = true;
    }
    if (!any) return failScalar(kOut);
    return okScalar(y[best], x[best]);
}

ScalarMeasure minAt(const std::vector<double>& x, const std::vector<double>& y,
                    std::optional<double> from, std::optional<double> to) {
    const ScalarMeasure m = min(x, y, from, to);
    if (!m.ok) return m;
    return okScalar(m.at, m.value);
}

ScalarMeasure maxAt(const std::vector<double>& x, const std::vector<double>& y,
                    std::optional<double> from, std::optional<double> to) {
    const ScalarMeasure m = max(x, y, from, to);
    if (!m.ok) return m;
    return okScalar(m.at, m.value);
}

ScalarMeasure pp(const std::vector<double>& x, const std::vector<double>& y,
                 std::optional<double> from, std::optional<double> to) {
    const ScalarMeasure lo = min(x, y, from, to);
    if (!lo.ok) return lo;
    const ScalarMeasure hi = max(x, y, from, to);
    if (!hi.ok) return hi;
    return okScalar(hi.value - lo.value);
}

namespace {
ScalarMeasure integrateInternal(const std::vector<double>& x, const std::vector<double>& y,
                                std::optional<double> from, std::optional<double> to,
                                int mode) {  // 0 = integ, 1 = avg, 2 = rms
    bool descending = false;
    std::string err;
    if (!checkAxis(x, y, descending, err)) return failScalar(err);
    double lo = 0.0, hi = 0.0;
    if (!resolveWindow(x, descending, from, to, lo, hi, err)) return failScalar(err);
    if (!(lo < hi)) return failScalar(kOut);

    std::vector<double> rx, ry;
    toAscending(x, y, descending, rx, ry);

    size_t i = 0;
    if (!findSegment(rx, lo, i)) return failScalar(kOut);
    double py = interpSegment(rx, ry, i, lo);
    if (!std::isfinite(py)) return failScalar("non-finite y value");

    const bool sq = (mode == 2);
    double acc = 0.0;
    double px = lo;
    // Bounded by k < rx.size() so rounding at the last point can never read out of bounds.
    // For rms, integrate the piecewise-linear interpolant squared exactly: dx*(y0^2 + y0*y1 + y1^2)/3.
    for (size_t k = i; k < rx.size() && px < hi; ++k) {
        if (rx[k] <= px) continue;
        const double nx = std::min(rx[k], hi);
        const double ny = (nx == rx[k]) ? ry[k] : interpSegment(rx, ry, k, nx);
        if (!std::isfinite(ny)) return failScalar("non-finite y value");
        const double dx = nx - px;
        acc += sq ? (py * py + py * ny + ny * ny) * (dx / 3.0) : 0.5 * (py + ny) * dx;
        px = nx;
        py = ny;
    }
    if (mode == 0) return okScalar(acc);
    const double span = hi - lo;
    if (!(span > 0.0)) return failScalar(kOut);
    if (mode == 1) return okScalar(acc / span);
    const double meanSq = acc / span;
    if (!std::isfinite(meanSq) || meanSq < 0.0) return failScalar("invalid rms integral");
    return okScalar(std::sqrt(meanSq));
}
}  // namespace

ScalarMeasure integ(const std::vector<double>& x, const std::vector<double>& y,
                    std::optional<double> from, std::optional<double> to) {
    return integrateInternal(x, y, from, to, 0);
}

ScalarMeasure avg(const std::vector<double>& x, const std::vector<double>& y,
                  std::optional<double> from, std::optional<double> to) {
    return integrateInternal(x, y, from, to, 1);
}

ScalarMeasure mean(const std::vector<double>& x, const std::vector<double>& y,
                   std::optional<double> from, std::optional<double> to) {
    return integrateInternal(x, y, from, to, 1);
}

ScalarMeasure rms(const std::vector<double>& x, const std::vector<double>& y,
                  std::optional<double> from, std::optional<double> to) {
    return integrateInternal(x, y, from, to, 2);
}

ScalarMeasure valueAt(const std::vector<double>& x, const std::vector<double>& y, double atX) {
    bool descending = false;
    std::string err;
    if (!checkAxis(x, y, descending, err)) return failScalar(err);
    size_t i = 0;
    if (!findSegment(x, atX, i)) return failScalar(kOut);
    if (!std::isfinite(y[i - 1]) || !std::isfinite(y[i])) return failScalar("non-finite y value");
    return okScalar(interpSegment(x, y, i, atX), atX);
}

ScalarMeasure derivAt(const std::vector<double>& x, const std::vector<double>& y, double atX) {
    bool descending = false;
    std::string err;
    if (!checkAxis(x, y, descending, err)) return failScalar(err);
    size_t i = 0;
    if (!findSegment(x, atX, i)) return failScalar(kOut);
    const double dx = x[i] - x[i - 1];
    if (dx == 0.0) return failScalar("zero step in derivative");
    if (!std::isfinite(y[i - 1]) || !std::isfinite(y[i])) return failScalar("non-finite y value");
    return okScalar((y[i] - y[i - 1]) / dx, atX);
}

WaveformResult deriv(const std::vector<double>& x, const std::vector<double>& y) {
    WaveformResult out;
    bool descending = false;
    if (!checkAxis(x, y, descending, out.error)) return out;
    if (!checkAllFinite(y, "y", out.error)) return out;
    const size_t n = x.size();
    for (size_t k = 1; k < n; ++k) {
        if (x[k] == x[k - 1]) {
            out.error = "duplicate x values in derivative";
            return out;
        }
    }
    out.x = x;
    out.y.resize(n);
    if (n == 2) {
        const double s = (y[1] - y[0]) / (x[1] - x[0]);
        out.y[0] = out.y[1] = s;
    } else {
        // 3-point Lagrange derivative on non-uniform grid (exact for quadratics).
        auto lag3 = [&](size_t a, size_t b, size_t c, double xp) {
            const double xa = x[a], xb = x[b], xc = x[c];
            const double la = (2.0 * xp - xb - xc) / ((xa - xb) * (xa - xc));
            const double lb = (2.0 * xp - xa - xc) / ((xb - xa) * (xb - xc));
            const double lc = (2.0 * xp - xa - xb) / ((xc - xa) * (xc - xb));
            return la * y[a] + lb * y[b] + lc * y[c];
        };
        out.y[0] = lag3(0, 1, 2, x[0]);
        for (size_t k = 1; k + 1 < n; ++k) out.y[k] = lag3(k - 1, k, k + 1, x[k]);
        out.y[n - 1] = lag3(n - 3, n - 2, n - 1, x[n - 1]);
    }
    if (!checkAllFinite(out.y, "derivative", out.error)) {
        out.x.clear();
        out.y.clear();
        return out;
    }
    out.ok = true;
    return out;
}

ScalarMeasure cross(const std::vector<double>& x, const std::vector<double>& y, const CrossSpec& spec) {
    size_t seg = 0;
    double tx = 0.0;
    std::string err;
    if (!crossWithIndex(x, y, spec, seg, tx, err)) return failScalar(err);
    return okScalar(tx, spec.threshold);
}

std::vector<double> crosses(const std::vector<double>& x, const std::vector<double>& y,
                            double threshold, EdgeDir dir, std::optional<double> td) {
    std::vector<double> out;
    if (x.size() != y.size() || x.size() < 2 || !std::isfinite(threshold)) return out;
    if (td && !std::isfinite(*td)) return out;
    for (size_t k = 0; k < x.size(); ++k) {
        if (!std::isfinite(x[k]) || !std::isfinite(y[k])) return {};
    }
    for (size_t k = 1; k < x.size(); ++k) {
        const double d0 = y[k - 1] - threshold;
        const double d1 = y[k] - threshold;
        const bool rise = (d0 < 0.0 && d1 >= 0.0);
        const bool fall = (d0 > 0.0 && d1 <= 0.0);
        if (!((dir != EdgeDir::Fall && rise) || (dir != EdgeDir::Rise && fall))) continue;
        const double dd = d1 - d0;
        if (dd == 0.0) continue;
        const double tk = x[k - 1] + (0.0 - d0) * (x[k] - x[k - 1]) / dd;
        if (!std::isfinite(tk)) continue;
        if (td && tk < *td) continue;
        out.push_back(tk);
    }
    return out;
}

ScalarMeasure delay(const std::vector<double>& x1, const std::vector<double>& y1, const CrossSpec& trig,
                    const std::vector<double>& x2, const std::vector<double>& y2, const CrossSpec& targ) {
    const ScalarMeasure c1 = cross(x1, y1, trig);
    if (!c1.ok) return failScalar("trig: " + c1.error);
    const ScalarMeasure c2 = cross(x2, y2, targ);
    if (!c2.ok) return failScalar("targ: " + c2.error);
    return okScalar(c2.value - c1.value, c1.value);
}

ScalarMeasure riseTime(const std::vector<double>& x, const std::vector<double>& y,
                       double lowFrac, double highFrac,
                       std::optional<double> from, std::optional<double> to,
                       std::optional<double> yLow, std::optional<double> yHigh,
                       int occurrence) {
    double dv = 0.0;
    return transitionEdge(x, y, true, lowFrac, highFrac, from, to, yLow, yHigh, occurrence, dv);
}

ScalarMeasure fallTime(const std::vector<double>& x, const std::vector<double>& y,
                       double lowFrac, double highFrac,
                       std::optional<double> from, std::optional<double> to,
                       std::optional<double> yLow, std::optional<double> yHigh,
                       int occurrence) {
    double dv = 0.0;
    return transitionEdge(x, y, false, lowFrac, highFrac, from, to, yLow, yHigh, occurrence, dv);
}

ScalarMeasure slewRate(const std::vector<double>& x, const std::vector<double>& y,
                       bool rising, double lowFrac, double highFrac,
                       std::optional<double> from, std::optional<double> to,
                       std::optional<double> yLow, std::optional<double> yHigh,
                       int occurrence) {
    double dv = 0.0;
    const ScalarMeasure tr = transitionEdge(x, y, rising, lowFrac, highFrac, from, to, yLow, yHigh, occurrence, dv);
    if (!tr.ok) return tr;
    if (!(tr.value > 0.0)) return failScalar("zero transition time");
    return okScalar(dv / tr.value, tr.at);
}

ScalarMeasure period(const std::vector<double>& x, const std::vector<double>& y,
                     std::optional<double> threshold, EdgeDir dir, int occurrence,
                     std::optional<double> from, std::optional<double> to) {
    if (dir == EdgeDir::Cross) return failScalar("period requires Rise or Fall edge direction");
    if (occurrence < 1) return failScalar("occurrence must be >= 1");
    bool descending = false;
    std::string err;
    if (!checkAxis(x, y, descending, err)) return failScalar(err);
    double lo = 0.0, hi = 0.0;
    if (!resolveWindow(x, descending, from, to, lo, hi, err)) return failScalar(err);
    if (!(lo < hi)) return failScalar(kOut);

    std::vector<double> rx, ry, sx, sy;
    toAscending(x, y, descending, rx, ry);
    if (!sliceAscending(rx, ry, lo, hi, sx, sy, err)) return failScalar(err);

    double thr = 0.0;
    if (threshold) {
        if (!std::isfinite(*threshold)) return failScalar("non-finite threshold");
        thr = *threshold;
    } else {
        auto mm = std::minmax_element(sy.begin(), sy.end());
        thr = 0.5 * (*mm.first + *mm.second);
    }

    const auto hits = crosses(sx, sy, thr, dir);
    if (hits.size() < static_cast<size_t>(occurrence) + 1) return failScalar("fewer than two crossings for period");
    const double t0 = hits[static_cast<size_t>(occurrence) - 1];
    const double t1 = hits[static_cast<size_t>(occurrence)];
    if (!(t1 > t0)) return failScalar("non-positive period");
    return okScalar(t1 - t0, t0);
}

ScalarMeasure frequency(const std::vector<double>& x, const std::vector<double>& y,
                        std::optional<double> threshold, EdgeDir dir, int occurrence,
                        std::optional<double> from, std::optional<double> to) {
    const ScalarMeasure p = period(x, y, threshold, dir, occurrence, from, to);
    if (!p.ok) return p;
    if (!(p.value > 0.0)) return failScalar("non-positive period");
    return okScalar(1.0 / p.value, p.at);
}

ScalarMeasure dutyCycle(const std::vector<double>& x, const std::vector<double>& y,
                        std::optional<double> threshold, int occurrence,
                        std::optional<double> from, std::optional<double> to) {
    if (occurrence < 1) return failScalar("occurrence must be >= 1");
    bool descending = false;
    std::string err;
    if (!checkAxis(x, y, descending, err)) return failScalar(err);
    double lo = 0.0, hi = 0.0;
    if (!resolveWindow(x, descending, from, to, lo, hi, err)) return failScalar(err);
    if (!(lo < hi)) return failScalar(kOut);

    std::vector<double> rx, ry, sx, sy;
    toAscending(x, y, descending, rx, ry);
    if (!sliceAscending(rx, ry, lo, hi, sx, sy, err)) return failScalar(err);

    double thr = 0.0;
    if (threshold) {
        if (!std::isfinite(*threshold)) return failScalar("non-finite threshold");
        thr = *threshold;
    } else {
        auto mm = std::minmax_element(sy.begin(), sy.end());
        thr = 0.5 * (*mm.first + *mm.second);
    }

    const auto rises = crosses(sx, sy, thr, EdgeDir::Rise);
    const auto falls = crosses(sx, sy, thr, EdgeDir::Fall);
    int found = 0;
    size_t fi = 0;
    for (size_t ri = 0; ri + 1 < rises.size(); ++ri) {
        const double tR1 = rises[ri];
        const double tR2 = rises[ri + 1];
        while (fi < falls.size() && falls[fi] <= tR1) ++fi;
        if (fi >= falls.size() || falls[fi] >= tR2) continue;
        if (++found == occurrence) {
            return okScalar((falls[fi] - tR1) / (tR2 - tR1), tR1);
        }
    }
    return failScalar("no complete cycle found for duty cycle");
}

ScalarMeasure overshoot(const std::vector<double>& x, const std::vector<double>& y,
                        double initialVal, double finalVal,
                        std::optional<double> from, std::optional<double> to) {
    if (!std::isfinite(initialVal) || !std::isfinite(finalVal)) return failScalar("non-finite step levels");
    const double step = finalVal - initialVal;
    if (step == 0.0) return failScalar("zero step amplitude");
    const ScalarMeasure ext = step > 0.0 ? max(x, y, from, to) : min(x, y, from, to);
    if (!ext.ok) return ext;
    const double pct = std::max(0.0, (ext.value - finalVal) / step) * 100.0;
    return okScalar(pct, ext.at);
}

ScalarMeasure undershoot(const std::vector<double>& x, const std::vector<double>& y,
                         double initialVal, double finalVal,
                         std::optional<double> from, std::optional<double> to) {
    if (!std::isfinite(initialVal) || !std::isfinite(finalVal)) return failScalar("non-finite step levels");
    const double step = finalVal - initialVal;
    if (step == 0.0) return failScalar("zero step amplitude");
    const ScalarMeasure ext = step > 0.0 ? min(x, y, from, to) : max(x, y, from, to);
    if (!ext.ok) return ext;
    const double pct = std::max(0.0, (initialVal - ext.value) / step) * 100.0;
    return okScalar(pct, ext.at);
}

ScalarMeasure settlingTime(const std::vector<double>& x, const std::vector<double>& y,
                           double finalVal, double tolFrac,
                           std::optional<double> startX, std::optional<double> endX,
                           std::optional<double> refStep) {
    bool descending = false;
    std::string err;
    if (!checkAxis(x, y, descending, err)) return failScalar(err);
    if (!std::isfinite(finalVal) || !std::isfinite(tolFrac) || tolFrac < 0.0)
        return failScalar("invalid settling parameters");
    const double ref = refStep.value_or(finalVal);
    if (!std::isfinite(ref)) return failScalar("non-finite reference step");
    const double band = tolFrac * std::abs(ref);
    if (!(band > 0.0)) return failScalar("tolerance band must be positive");

    double lo = 0.0, hi = 0.0;
    if (!resolveWindow(x, descending, startX, endX, lo, hi, err)) return failScalar(err);
    if (!(lo < hi)) return failScalar(kOut);

    std::vector<double> rx, ry, sx, sy;
    toAscending(x, y, descending, rx, ry);
    if (!sliceAscending(rx, ry, lo, hi, sx, sy, err)) return failScalar(err);

    const double upper = finalVal + band;
    const double lower = finalVal - band;
    if (sy.back() > upper || sy.back() < lower) {
        return failScalar("signal never settles within tolerance band");
    }

    for (size_t k = sx.size() - 1; k >= 1; --k) {
        const double yPrev = sy[k - 1];
        const double yCurr = sy[k];
        if (yPrev > upper) {
            const double tCross = sx[k - 1] + (upper - yPrev) * (sx[k] - sx[k - 1]) / (yCurr - yPrev);
            return okScalar(tCross - lo, tCross);
        }
        if (yPrev < lower) {
            const double tCross = sx[k - 1] + (lower - yPrev) * (sx[k] - sx[k - 1]) / (yCurr - yPrev);
            return okScalar(tCross - lo, tCross);
        }
    }
    return okScalar(0.0, lo);
}

// ── AC / RF / frequency metrics ─────────────────────────────────────────────────────────────────

std::vector<double> unwrapPhaseDeg(const std::vector<double>& phaseDeg) {
    std::vector<double> out(phaseDeg.size());
    if (phaseDeg.empty()) return out;
    out[0] = phaseDeg[0];
    for (size_t k = 1; k < phaseDeg.size(); ++k) {
        double delta = phaseDeg[k] - phaseDeg[k - 1];
        delta -= 360.0 * std::round(delta / 360.0);
        out[k] = out[k - 1] + delta;
    }
    return out;
}

BandwidthResult bandwidth(const std::vector<double>& freqs,
                          const std::vector<double>& magDb,
                          double dropDb) {
    BandwidthResult out;
    out.lowHz = std::numeric_limits<double>::quiet_NaN();
    out.highHz = std::numeric_limits<double>::quiet_NaN();
    out.bandwidthHz = std::numeric_limits<double>::quiet_NaN();
    if (freqs.size() != magDb.size()) { out.error = "freqs and magDb sizes differ"; return out; }
    if (!checkFreqAxis(freqs, out.error)) return out;
    if (!checkAllFinite(magDb, "magDb", out.error)) return out;
    if (!std::isfinite(dropDb) || !(dropDb > 0.0)) { out.error = "dropDb must be positive and finite"; return out; }

    size_t peakIdx = 0;
    for (size_t k = 1; k < magDb.size(); ++k) {
        if (magDb[k] > magDb[peakIdx]) peakIdx = k;
    }
    out.peakHz = freqs[peakIdx];
    out.peakDb = magDb[peakIdx];
    const double target = out.peakDb - dropDb;

    bool hasLow = false, hasHigh = false;
    for (size_t k = peakIdx; k >= 1; --k) {
        const double y0 = magDb[k - 1], y1 = magDb[k];
        if (y0 <= target && y1 >= target && y1 > y0) {
            const double t = (target - y0) / (y1 - y0);
            out.lowHz = interpFreq(freqs[k - 1], freqs[k], t);
            hasLow = true;
            break;
        }
    }
    for (size_t k = peakIdx + 1; k < freqs.size(); ++k) {
        const double y0 = magDb[k - 1], y1 = magDb[k];
        if (y0 >= target && y1 <= target && y0 > y1) {
            const double t = (target - y0) / (y1 - y0);
            out.highHz = interpFreq(freqs[k - 1], freqs[k], t);
            hasHigh = true;
            break;
        }
    }
    if (!hasLow && !hasHigh) {
        out.error = "response never drops by specified dB";
        return out;
    }
    if (hasLow && hasHigh) {
        out.bandwidthHz = out.highHz - out.lowHz;
        out.centerHz = std::sqrt(out.lowHz * out.highHz);
    } else if (hasHigh) {
        out.bandwidthHz = out.highHz;
        out.centerHz = out.peakHz;
    } else {
        out.bandwidthHz = std::numeric_limits<double>::quiet_NaN();
        out.centerHz = out.peakHz;
    }
    out.ok = true;
    return out;
}

MarginResult phaseMargin(const std::vector<double>& freqs,
                         const std::vector<double>& magDb,
                         const std::vector<double>& phaseDeg) {
    MarginResult out;
    if (freqs.size() != magDb.size() || freqs.size() != phaseDeg.size()) {
        out.error = "input vector sizes differ";
        return out;
    }
    if (!checkFreqAxis(freqs, out.error)) return out;
    if (!checkAllFinite(magDb, "magDb", out.error)) return out;
    if (!checkAllFinite(phaseDeg, "phaseDeg", out.error)) return out;

    const std::vector<double> uw = unwrapPhaseDeg(phaseDeg);

    auto evalAt = [&](size_t k) {
        const double g0 = magDb[k - 1], g1 = magDb[k];
        const double t = (0.0 - g0) / (g1 - g0);
        out.crossoverHz = interpFreq(freqs[k - 1], freqs[k], t);
        const double ph = uw[k - 1] + t * (uw[k] - uw[k - 1]);
        out.margin = wrapDeg(180.0 + ph);
        out.ok = std::isfinite(out.margin) && std::isfinite(out.crossoverHz);
        if (!out.ok) out.error = "non-finite phase margin";
    };

    // Prefer a falling 0 dB gain crossover; fall back to any 0 dB crossing if none falls.
    for (size_t k = 1; k < freqs.size(); ++k) {
        if (magDb[k - 1] >= 0.0 && magDb[k] < 0.0) { evalAt(k); return out; }
    }
    for (size_t k = 1; k < freqs.size(); ++k) {
        if (magDb[k - 1] < 0.0 && magDb[k] >= 0.0) { evalAt(k); return out; }
    }
    out.error = "no gain crossover (0 dB)";
    return out;
}

MarginResult phaseMargin(const std::vector<double>& freqs,
                         const std::vector<std::complex<double>>& loopGain) {
    MarginResult out;
    if (freqs.size() != loopGain.size()) { out.error = "input vector sizes differ"; return out; }
    std::vector<double> magDb, phaseDeg;
    if (!complexToBode(loopGain, magDb, phaseDeg, out.error)) return out;
    return phaseMargin(freqs, magDb, phaseDeg);
}

MarginResult gainMargin(const std::vector<double>& freqs,
                        const std::vector<double>& magDb,
                        const std::vector<double>& phaseDeg) {
    MarginResult out;
    if (freqs.size() != magDb.size() || freqs.size() != phaseDeg.size()) {
        out.error = "input vector sizes differ";
        return out;
    }
    if (!checkFreqAxis(freqs, out.error)) return out;
    if (!checkAllFinite(magDb, "magDb", out.error)) return out;
    if (!checkAllFinite(phaseDeg, "phaseDeg", out.error)) return out;

    const std::vector<double> uw = unwrapPhaseDeg(phaseDeg);

    // Search unwrapped phase for crossings of any odd multiple of 180 deg: 180 + 360*m.
    for (size_t k = 1; k < freqs.size(); ++k) {
        const double u0 = uw[k - 1], u1 = uw[k];
        if (u0 == u1) continue;
        const bool falling = u1 < u0;
        const double uLo = falling ? u1 : u0;
        const double uHi = falling ? u0 : u1;
        const double mStart = std::ceil((uLo - 180.0) / 360.0);
        const double mEnd = std::floor((uHi - 180.0) / 360.0);
        if (mStart > mEnd) continue;

        double target = 0.0;
        bool hit = false;
        if (falling) {
            // Pick the first odd multiple encountered while descending from u0 down to u1.
            for (double m = mEnd; m >= mStart; m -= 1.0) {
                const double cand = 180.0 + 360.0 * m;
                if (u0 > cand && u1 <= cand) { target = cand; hit = true; break; }
            }
        } else {
            for (double m = mStart; m <= mEnd; m += 1.0) {
                const double cand = 180.0 + 360.0 * m;
                if (u0 < cand && u1 >= cand) { target = cand; hit = true; break; }
            }
        }
        if (!hit) continue;

        const double t = (target - u0) / (u1 - u0);
        out.crossoverHz = interpFreq(freqs[k - 1], freqs[k], t);
        const double gDb = magDb[k - 1] + t * (magDb[k] - magDb[k - 1]);
        out.margin = -gDb;
        out.ok = std::isfinite(out.margin) && std::isfinite(out.crossoverHz);
        if (!out.ok) out.error = "non-finite gain margin";
        return out;
    }
    out.error = "no phase crossover (-180 deg)";
    return out;
}

MarginResult gainMargin(const std::vector<double>& freqs,
                        const std::vector<std::complex<double>>& loopGain) {
    MarginResult out;
    if (freqs.size() != loopGain.size()) { out.error = "input vector sizes differ"; return out; }
    std::vector<double> magDb, phaseDeg;
    if (!complexToBode(loopGain, magDb, phaseDeg, out.error)) return out;
    return gainMargin(freqs, magDb, phaseDeg);
}

// ── FFT spectrum metrics ────────────────────────────────────────────────────────────────────────

SpectrumResult analyzeSpectrum(const std::vector<double>& x, const std::vector<double>& y,
                               double fundamentalHz, int numHarmonics,
                               WindowType window, size_t fftSize,
                               std::optional<double> from, std::optional<double> to) {
    SpectrumResult out;
    bool descending = false;
    if (!checkAxis(x, y, descending, out.error)) return out;
    if (!checkAllFinite(y, "y", out.error)) return out;
    if (!std::isfinite(fundamentalHz) || fundamentalHz < 0.0) {
        out.error = "fundamentalHz must be finite and non-negative";
        return out;
    }
    if (numHarmonics < 1) { out.error = "numHarmonics must be >= 1"; return out; }

    double lo = 0.0, hi = 0.0;
    if (!resolveWindow(x, descending, from, to, lo, hi, out.error)) return out;
    const double span = hi - lo;
    if (!(span > 0.0)) { out.error = kOut; return out; }

    const size_t n = (fftSize == 0) ? nextPow2(x.size()) : fftSize;
    if (!isPow2(n) || static_cast<double>(n) > kMaxFftSize) {
        out.error = "fftSize must be a power of 2 in [8, 262144]";
        return out;
    }

    std::vector<double> rx, ry;
    toAscending(x, y, descending, rx, ry);

    // Uniform resample over [lo, hi) with endpoint excluded (exact for coherent periodic signals).
    const double dt = span / static_cast<double>(n);
    out.sampleRateHz = static_cast<double>(n) / span;
    std::vector<double> s(n);
    size_t seg = 1;
    double meanSum = 0.0;
    for (size_t k = 0; k < n; ++k) {
        const double tk = lo + static_cast<double>(k) * dt;
        while (seg + 1 < rx.size() && rx[seg] < tk) ++seg;
        s[k] = interpSegment(rx, ry, seg, tk);
        if (!std::isfinite(s[k])) { out.error = "non-finite resampled value"; return out; }
        meanSum += s[k];
    }
    out.dc = meanSum / static_cast<double>(n);

    // Window weights and main-lobe half-width in bins.
    std::vector<double> w(n);
    double wSum = 0.0, wSqSum = 0.0;
    size_t lobe = 0;
    switch (window) {
        case WindowType::Rect:
            lobe = 0;
            for (size_t k = 0; k < n; ++k) w[k] = 1.0;
            break;
        case WindowType::Hann:
            lobe = 2;
            for (size_t k = 0; k < n; ++k) {
                w[k] = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(k) / static_cast<double>(n)));
            }
            break;
        case WindowType::BlackmanHarris:
            lobe = 3;
            for (size_t k = 0; k < n; ++k) {
                const double ph = 2.0 * kPi * static_cast<double>(k) / static_cast<double>(n);
                w[k] = 0.35875 - 0.48829 * std::cos(ph) + 0.14128 * std::cos(2.0 * ph) - 0.01168 * std::cos(3.0 * ph);
            }
            break;
        default:
            out.error = "unknown window type";
            return out;
    }

    std::vector<std::complex<double>> buf(n);
    for (size_t k = 0; k < n; ++k) {
        buf[k] = {(s[k] - out.dc) * w[k], 0.0};
        wSum += w[k];
        wSqSum += w[k] * w[k];
    }
    radix2Fft(buf);

    const size_t half = n / 2;
    const double df = out.sampleRateHz / static_cast<double>(n);
    const double cgScale = 1.0 / wSum;
    out.frequencies.resize(half + 1);
    out.magnitudes.resize(half + 1);
    for (size_t k = 0; k <= half; ++k) {
        out.frequencies[k] = static_cast<double>(k) * df;
        const double factor = (k == 0 || k == half) ? 1.0 : 2.0;
        out.magnitudes[k] = std::abs(buf[k]) * factor * cgScale;
    }

    // One-sided bin power (Nyquist carries half the weight of an interior bin).
    auto binPower = [&](size_t k) {
        const double p = std::norm(buf[k]);
        return (k == 0 || k == half) ? 0.5 * p : p;
    };

    // Determine fundamental bin.
    size_t k1 = 0;
    if (fundamentalHz <= 0.0) {
        const size_t start = std::min(lobe + 1, half);
        double bestP = -1.0;
        for (size_t k = start; k < half; ++k) {
            const double p = binPower(k);
            if (p > bestP) { bestP = p; k1 = k; }
        }
        if (k1 == 0 || bestP <= 0.0) { out.error = "no AC signal found in spectrum"; return out; }
        out.fundamentalHz = static_cast<double>(k1) * df;
    } else {
        if (fundamentalHz >= 0.5 * out.sampleRateHz) {
            out.error = "fundamentalHz must be below Nyquist (sampleRate / 2)";
            return out;
        }
        k1 = static_cast<size_t>(std::llround(fundamentalHz / df));
        if (k1 == 0 || k1 >= half) { out.error = "fundamentalHz outside resolvable FFT bins"; return out; }
        out.fundamentalHz = fundamentalHz;
    }

    // Track bin classification: 0 = noise, 1 = DC, 2 = fundamental, 3 = harmonic.
    std::vector<uint8_t> cls(half + 1, 0);
    const size_t dcMax = std::min({lobe, half, k1 > 0 ? k1 - 1 : size_t(0)});
    for (size_t k = 0; k <= dcMax; ++k) cls[k] = 1;

    auto lobeRange = [&](size_t center, size_t& bLo, size_t& bHi) {
        bLo = (center > lobe + 1) ? center - lobe : 1;
        bHi = std::min(half, center + lobe);
    };

    // Fundamental power & peak amplitude from Parseval scaling over the main lobe.
    double pFund = 0.0;
    size_t fLo = 1, fHi = 1;
    lobeRange(k1, fLo, fHi);
    for (size_t k = fLo; k <= fHi; ++k) {
        if (cls[k] == 0) {
            pFund += binPower(k);
            cls[k] = 2;
        }
    }
    if (!(pFund > 0.0)) { out.error = "zero fundamental power"; return out; }
    out.fundamentalAmp = 2.0 * std::sqrt(pFund / (static_cast<double>(n) * wSqSum));

    // Harmonic amplitudes and power (aliasing folded into [0, fs/2]).
    out.harmonicAmps.assign(static_cast<size_t>(numHarmonics), 0.0);
    out.harmonicAmps[0] = out.fundamentalAmp;
    double pHarm = 0.0;
    for (int h = 2; h <= numHarmonics; ++h) {
        const double fh = foldFreq(static_cast<double>(h) * out.fundamentalHz, out.sampleRateHz);
        const size_t kh = static_cast<size_t>(std::llround(fh / df));
        size_t hLo = 1, hHi = 1;
        lobeRange(kh, hLo, hHi);
        double phBin = 0.0;
        for (size_t k = hLo; k <= hHi; ++k) {
            if (cls[k] == 0) {
                const double p = binPower(k);
                pHarm += p;
                phBin += p;
                cls[k] = 3;
            }
        }
        out.harmonicAmps[static_cast<size_t>(h - 1)] = 2.0 * std::sqrt(phBin / (static_cast<double>(n) * wSqSum));
    }

    double pNoiseRaw = 0.0;
    size_t keptNoiseBins = 0;
    const size_t totalAcBins = (half > lobe + 1) ? (half - lobe - 1) : 0;
    for (size_t k = lobe + 1; k <= half; ++k) {
        if (cls[k] == 0) {
            pNoiseRaw += binPower(k);
            ++keptNoiseBins;
        }
    }
    // Compensate slightly for excluded signal/harmonic bins assuming flat noise density.
    const double pNoise = (keptNoiseBins > 0)
                              ? pNoiseRaw * (static_cast<double>(totalAcBins) / static_cast<double>(keptNoiseBins))
                              : 0.0;
    const double pFloor = 1e-30 * pFund;  // cap ratios near 300 dB so ideal noiseless sines stay finite

    out.thdRatio = std::sqrt(pHarm / pFund);
    out.thdPercent = out.thdRatio * 100.0;
    out.thdDb = (pHarm > pFloor) ? 10.0 * std::log10(pHarm / pFund) : kFloorDb;
    out.snrDb = 10.0 * std::log10(pFund / std::max(pNoise, pFloor));
    out.sinadDb = 10.0 * std::log10(pFund / std::max(pNoise + pHarm, pFloor));
    out.enob = (out.sinadDb - 1.7609125905568124) / 6.020599913279624;
    out.ok = true;
    return out;
}

ScalarMeasure thd(const std::vector<double>& x, const std::vector<double>& y,
                  double fundamentalHz, int numHarmonics, WindowType window, size_t fftSize,
                  std::optional<double> from, std::optional<double> to) {
    const SpectrumResult s = analyzeSpectrum(x, y, fundamentalHz, numHarmonics, window, fftSize, from, to);
    if (!s.ok) return failScalar(s.error);
    return okScalar(s.thdPercent, s.fundamentalHz);
}

ScalarMeasure snr(const std::vector<double>& x, const std::vector<double>& y,
                  double fundamentalHz, int numHarmonics, WindowType window, size_t fftSize,
                  std::optional<double> from, std::optional<double> to) {
    const SpectrumResult s = analyzeSpectrum(x, y, fundamentalHz, numHarmonics, window, fftSize, from, to);
    if (!s.ok) return failScalar(s.error);
    return okScalar(s.snrDb, s.fundamentalHz);
}

ScalarMeasure sinad(const std::vector<double>& x, const std::vector<double>& y,
                    double fundamentalHz, int numHarmonics, WindowType window, size_t fftSize,
                    std::optional<double> from, std::optional<double> to) {
    const SpectrumResult s = analyzeSpectrum(x, y, fundamentalHz, numHarmonics, window, fftSize, from, to);
    if (!s.ok) return failScalar(s.error);
    return okScalar(s.sinadDb, s.fundamentalHz);
}

ScalarMeasure enob(const std::vector<double>& x, const std::vector<double>& y,
                   double fundamentalHz, int numHarmonics, WindowType window, size_t fftSize,
                   std::optional<double> from, std::optional<double> to) {
    const SpectrumResult s = analyzeSpectrum(x, y, fundamentalHz, numHarmonics, window, fftSize, from, to);
    if (!s.ok) return failScalar(s.error);
    return okScalar(s.enob, s.fundamentalHz);
}

// ── Family / Monte Carlo aggregation helpers ────────────────────────────────────────────────────

ScalarMeasure familyMin(const std::vector<double>& values) {
    if (values.empty()) return failScalar("empty value set");
    std::string err;
    if (!checkAllFinite(values, "sample", err)) return failScalar(err);
    size_t best = 0;
    for (size_t k = 1; k < values.size(); ++k) if (values[k] < values[best]) best = k;
    return okScalar(values[best], static_cast<double>(best));
}

ScalarMeasure familyMax(const std::vector<double>& values) {
    if (values.empty()) return failScalar("empty value set");
    std::string err;
    if (!checkAllFinite(values, "sample", err)) return failScalar(err);
    size_t best = 0;
    for (size_t k = 1; k < values.size(); ++k) if (values[k] > values[best]) best = k;
    return okScalar(values[best], static_cast<double>(best));
}

ScalarMeasure familyMean(const std::vector<double>& values) {
    if (values.empty()) return failScalar("empty value set");
    std::string err;
    if (!checkAllFinite(values, "sample", err)) return failScalar(err);
    // Welford running mean avoids catastrophic loss of precision on large offsets.
    double mu = 0.0;
    for (size_t k = 0; k < values.size(); ++k) {
        mu += (values[k] - mu) / static_cast<double>(k + 1);
    }
    return okScalar(mu);
}

ScalarMeasure familyStd(const std::vector<double>& values, bool sample) {
    if (values.empty()) return failScalar("empty value set");
    if (sample && values.size() < 2) return failScalar("sample std requires at least 2 values");
    std::string err;
    if (!checkAllFinite(values, "sample", err)) return failScalar(err);
    // Welford one-pass variance.
    double mu = 0.0, m2 = 0.0;
    for (size_t k = 0; k < values.size(); ++k) {
        const double delta = values[k] - mu;
        mu += delta / static_cast<double>(k + 1);
        const double delta2 = values[k] - mu;
        m2 += delta * delta2;
    }
    const double denom = static_cast<double>(sample ? values.size() - 1 : values.size());
    const double var = std::max(0.0, m2 / denom);
    return okScalar(std::sqrt(var));
}

ScalarMeasure familyPercentile(const std::vector<double>& values, double p) {
    if (values.empty()) return failScalar("empty value set");
    if (!std::isfinite(p) || p < 0.0 || p > 100.0) return failScalar("percentile must be in [0, 100]");
    std::string err;
    if (!checkAllFinite(values, "sample", err)) return failScalar(err);
    std::vector<double> sorted = values;
    std::sort(sorted.begin(), sorted.end());
    if (sorted.size() == 1) return okScalar(sorted[0]);
    const double pos = (p / 100.0) * static_cast<double>(sorted.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(sorted.size() - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    return okScalar(sorted[lo] + frac * (sorted[hi] - sorted[lo]));
}

}  // namespace measure

// ════════════════════════════════════════════════════════════════════════════
// .meas card parser & evaluator (delegates to acutesim::measure)
// ════════════════════════════════════════════════════════════════════════════
namespace {

struct Fail : std::runtime_error { using std::runtime_error::runtime_error; };

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
std::string fmt(const char* f, double a, double b = 0.0) {
    char buf[128];
    std::snprintf(buf, sizeof buf, f, a, b);
    return buf;
}
bool number(const std::string& s, double& v) {
    try {
        v = numparam::eval(s, [](const std::string&, double&) { return false; });
        return std::isfinite(v);
    } catch (const std::exception&) { return false; }
}
double need(const std::string& s) {
    double v;
    if (!number(s, v)) throw Fail("'" + s + "' is not a number");
    return v;
}
std::string strip(std::string e) {
    if (e.size() >= 2) {
        const char a = e.front(), b = e.back();
        if ((a == '\'' && b == '\'') || (a == '"' && b == '"') || (a == '{' && b == '}')) {
            e = e.substr(1, e.size() - 2);
        }
    }
    return e;
}

// One measurement window of a vector: TRIG, TARG, WHEN or FIND ... WHEN: a level crossing.
struct Cross {
    std::string lhs, rhs;  // lhs = rhs; rhs a number or an expression
    measure::CrossSpec spec;
    bool given = false;
};

struct Part {
    const SimulationResponseDTO& r;
    std::vector<double> x;
    std::map<std::string, std::vector<double>> cache;

    explicit Part(const SimulationResponseDTO& resp) : r(resp) {
        for (const auto& p : r.waveformPoints) x.push_back(p.timeS);
    }

    const std::vector<double>& vec(const std::string& e) {
        auto it = cache.find(e);
        if (it != cache.end()) return it->second;
        std::vector<double> v;
        const OutputTable t = selectOutputs(r, {e});
        if (t.columns.empty()) throw Fail("empty output selection for '" + e + "'");
        for (const auto& c : t.columns[0].values) v.push_back(c.real());  // .ac: the real part, as ngspice
        if (v.size() != x.size()) throw Fail("vector size mismatch for '" + e + "'");
        return cache.emplace(e, std::move(v)).first->second;
    }
    std::vector<double> diff(const Cross& c) {  // lhs - rhs at every point
        std::vector<double> d = vec(c.lhs);
        double lv;
        if (number(c.rhs, lv)) {
            for (auto& v : d) v -= lv;
        } else {
            const auto& o = vec(c.rhs);
            for (size_t i = 0; i < d.size(); ++i) d[i] -= o[i];
        }
        return d;
    }
    bool cross(const Cross& c, size_t& i, double& t) {
        const auto d = diff(c);
        measure::CrossSpec s = c.spec;
        s.threshold = 0.0;
        std::string err;
        return crossWithIndex(x, d, s, i, t, err);
    }
    double at(const std::vector<double>& y, size_t i, double t) const {
        if (i == 0 || i >= x.size() || i >= y.size()) throw Fail(kOut);
        const double v = interpSegment(x, y, i, t);
        if (!std::isfinite(v)) throw Fail("non-finite value");
        return v;
    }
    bool segment(double t, size_t& i) const { return findSegment(x, t, i); }
};

// key=value options of a measure (val, td, rise, fall, cross, at, from, to) from tokens[from..to)
struct Opts {
    std::map<std::string, std::string> kv;
    std::string expr;  // the first token that is not key=value
    Opts(const std::vector<std::string>& t, size_t from, size_t to) {
        for (size_t i = from; i < to; ++i) {
            const size_t eq = t[i].find('=');
            const std::string key = lower(t[i].substr(0, eq));
            static const char* keys[] = {"val", "td", "rise", "fall", "cross", "at", "from", "to"};
            if (eq != std::string::npos && std::find(std::begin(keys), std::end(keys), key) != std::end(keys)) {
                kv[key] = t[i].substr(eq + 1);
            } else if (expr.empty()) {
                expr = t[i];
            } else {
                throw Fail("bad syntax near '" + t[i] + "'");
            }
        }
    }
    bool has(const char* k) const { return kv.count(k) != 0; }
    std::optional<double> optNum(const char* k) const {
        if (!has(k)) return std::nullopt;
        return need(kv.at(k));
    }
    void edge(Cross& c) const {
        c.spec.td = optNum("td");
        for (const char* k : {"rise", "fall", "cross"}) {
            if (!has(k)) continue;
            c.spec.dir = k[0] == 'r' ? measure::EdgeDir::Rise
                       : k[0] == 'f' ? measure::EdgeDir::Fall
                                     : measure::EdgeDir::Cross;
            c.given = true;
            c.spec.last = lower(kv.at(k)) == "last";
            if (c.spec.last) {
                c.spec.occurrence = 1;
            } else {
                const double nv = need(kv.at(k));
                if (nv > 1e9) throw Fail(std::string(k) + " count out of range");
                c.spec.occurrence = std::max(1, static_cast<int>(nv));
            }
        }
    }
};

// "lhs=rhs" at the first '=' outside parentheses
Cross condition(const std::string& tok, const Opts& o) {
    Cross c;
    int depth = 0;
    for (size_t i = 0; i < tok.size(); ++i) {
        depth += (tok[i] == '(') - (tok[i] == ')');
        if (depth < 0) throw Fail("unbalanced parentheses near '" + tok + "'");
        if (tok[i] == '=' && depth == 0) { c.lhs = tok.substr(0, i); c.rhs = tok.substr(i + 1); break; }
    }
    if (c.lhs.empty() || c.rhs.empty()) throw Fail("bad syntax. equal sign missing ?");
    o.edge(c);
    return c;
}

double crossTime(Part& p, const Cross& c, const char* where) {
    size_t i = 0;
    double t = 0.0;
    if (!p.cross(c, i, t)) throw Fail(std::string(where) + " : " + kOut);
    return t;
}

MeasureResultDTO run(Part& p, const std::vector<std::string>& t, const std::map<std::string, double>& done) {
    MeasureResultDTO m;
    m.name = lower(t[0]);
    const std::string kind = lower(t[1].substr(0, t[1].find('=')));
    auto why = [&](const char* label, const std::string& what) { throw Fail(std::string(label) + " : " + what); };
    if (kind == "param") {
        const size_t eq = t[1].find('=');
        const std::string e = strip((eq != std::string::npos && eq + 1 < t[1].size()) ? t[1].substr(eq + 1)
                                    : (t.size() > 2 ? t[2] : ""));
        if (e.empty()) throw Fail("bad syntax. missing parameter expression");
        m.value = numparam::eval(e, [&](const std::string& n, double& v) {
            const auto it = done.find(lower(n));
            if (it == done.end()) return false;
            v = it->second;
            return true;
        });
        if (!std::isfinite(m.value)) throw Fail("non-finite param result");
        m.ok = true;
        return m;
    }
    if (kind == "trig") {
        size_t targ = 2;
        while (targ < t.size() && lower(t[targ]) != "targ") ++targ;
        if (targ == t.size()) why("trig(TARG)", "TARG is missing");
        double ts[2];
        for (int k = 0; k < 2; ++k) {
            const char* label = k ? "trig(TARG)" : "trig(TRIG)";
            const Opts o(t, k ? targ + 1 : 2, k ? t.size() : targ);
            if (o.has("at")) {
                ts[k] = need(o.kv.at("at"));
                size_t seg = 0;
                if (!p.segment(ts[k], seg)) why(label, kOut);
                continue;
            }
            if (!o.has("val")) why(label, "at, rise, fall or cross must be given");
            Cross c;
            c.lhs = o.expr;
            c.rhs = o.kv.at("val");
            o.edge(c);
            if (!c.given) why(label, "at, rise, fall or cross must be given");
            ts[k] = crossTime(p, c, label);
        }
        m.value = ts[1] - ts[0];
        if (!std::isfinite(m.value)) why("trig(TARG)", "non-finite result");
        m.extra = " targ=" + fmt("%13.5e", ts[1]) + " trig=" + fmt("%13.5e", ts[0]);
        m.ok = true;
        return m;
    }
    if (kind == "when" || kind == "find" || kind == "deriv") {
        const bool plain = kind == "when";
        size_t w = 2 + !plain;  // index of AT= / WHEN / the condition
        if (t.size() <= w) throw Fail("bad syntax");
        const std::string expr = plain ? "" : t[2];
        const char* label = plain ? "when(WHEN)" : kind == "find" ? "find(AT)" : "deriv(AT)";
        size_t i = 0;
        double at = 0.0;
        if (!plain && lower(t[w]).rfind("at=", 0) == 0) {
            at = need(t[w].substr(3));
            if (!p.segment(at, i)) why(label, kOut);
        } else {
            if (!plain) { if (lower(t[w]) != "when") throw Fail("bad syntax. at or when expected"); ++w; }
            if (t.size() <= w) throw Fail("bad syntax");
            const Opts o(t, w + 1, t.size());
            if (!o.expr.empty()) throw Fail("bad syntax near '" + o.expr + "'");
            Cross c = condition(t[w], o);
            if (!c.given) { c.spec.dir = measure::EdgeDir::Cross; c.spec.occurrence = 1; }
            if (!p.cross(c, i, at)) why(label, kOut);
        }
        if (plain) {
            m.value = at;
        } else if (kind == "find") {
            m.value = p.at(p.vec(expr), i, at);
        } else {
            const auto& y = p.vec(expr);
            if (i == 0 || i >= p.x.size() || i >= y.size()) why(label, kOut);
            const double dx = p.x[i] - p.x[i - 1];
            if (dx == 0.0) why(label, "zero step in derivative");
            m.value = (y[i] - y[i - 1]) / dx;
        }
        if (!std::isfinite(m.value)) why(label, "non-finite result");
        m.ok = true;
        return m;
    }
    // AVG RMS MIN MAX PP INTEG MAX_AT MIN_AT expr [FROM= TO=]
    static const char* stats[] = {"avg", "rms", "min", "max", "pp", "integ", "max_at", "min_at"};
    if (std::find(std::begin(stats), std::end(stats), kind) == std::end(stats)) {
        throw Fail("unknown measurement '" + kind + "'");
    }
    const Opts o(t, 2, t.size());
    if (o.expr.empty()) throw Fail("bad syntax. equal sign missing ?");
    const auto& y = p.vec(o.expr);
    const std::optional<double> fromOpt = o.optNum("from");
    const std::optional<double> toOpt = o.optNum("to");
    const std::string label = kind + "(FROM/TO)";

    bool descending = false;
    std::string err;
    if (!checkAxis(p.x, y, descending, err)) why(label.c_str(), err);
    double from = 0.0, to = 0.0;
    if (!resolveWindow(p.x, descending, fromOpt, toOpt, from, to, err)) why(label.c_str(), err);

    measure::ScalarMeasure res;
    if (kind == "avg")         res = measure::avg(p.x, y, from, to);
    else if (kind == "rms")    res = measure::rms(p.x, y, from, to);
    else if (kind == "integ")  res = measure::integ(p.x, y, from, to);
    else if (kind == "min")    res = measure::min(p.x, y, from, to);
    else if (kind == "max")    res = measure::max(p.x, y, from, to);
    else if (kind == "pp")     res = measure::pp(p.x, y, from, to);
    else if (kind == "max_at") res = measure::maxAt(p.x, y, from, to);
    else                       res = measure::minAt(p.x, y, from, to);

    if (!res.ok) why(label.c_str(), res.error);
    m.value = res.value;
    if (kind == "avg" || kind == "rms" || kind == "integ" || kind == "pp") {
        m.extra = " from=" + fmt("%13.5e", from) + " to=" + fmt("%13.5e", to);
    } else if (kind == "min" || kind == "max") {
        m.extra = " at=" + fmt("%13.5e", res.at);
    } else {
        m.extra = " with=" + fmt("%13.5e", res.at);
    }
    m.ok = true;
    return m;
}

}  // namespace

void attachMeasures(SimulationResponseDTO& r) {
    const std::string an = analysisName(r);
    std::vector<const compute::orchestration::OutputRequestDTO*> cards;
    r.measures.clear();
    for (const auto& q : r.outputRequests) {
        if (q.kind != 'm') continue;
        if (q.analysis == an) {
            cards.push_back(&q);
        } else if (q.analysis != "tran" && q.analysis != "dc" && q.analysis != "ac") {  // ngspice reports it and goes on
            MeasureResultDTO m;
            m.name = q.specs.empty() ? std::string() : lower(q.specs[0]);
            m.error = "Error: unrecognized analysis type '" + q.analysis + "' for the following .meas statement: " + m.name + "\n";
            r.measures.push_back(std::move(m));
        }
    }
    if (cards.empty() && r.measures.empty()) return;
    int step = 0;
    for (const auto& sub : splitByOuter(r)) {
        Part part(sub);
        std::map<std::string, double> done;
        for (const auto* q : cards) {
            std::vector<std::string> t;  // "val = 0.5" -> "val=0.5"
            for (const auto& w : q->specs) {
                if (w.empty()) continue;
                if (!t.empty() && (w[0] == '=' || t.back().back() == '=')) t.back() += w;
                else t.push_back(w);
            }
            MeasureResultDTO m;
            m.name = t.empty() ? std::string() : lower(t[0]);
            try {
                if (t.size() < 2 || part.x.size() < 2) throw Fail(kOut);
                m = run(part, t, done);
                done[m.name] = m.value;
            } catch (const std::exception& e) {
                std::string echo = ".meas " + an;
                for (const auto& w : t) echo += " " + lower(w);
                m.ok = false;
                const std::string what = e.what();
                m.error = what.find(" : ") != std::string::npos
                              ? "Error: measure  " + m.name + "  " + what + "\n " + echo + " failed!\n"
                              : "Error: measure  " + m.name + " failed:\n\t" + what + "\n " + echo + " failed!\n";
            }
            m.step = step;
            r.measures.push_back(std::move(m));
        }
        ++step;
    }
}

void writeMeasures(std::ostream& os, const SimulationResponseDTO& r, int step) {
    bool header = false;
    for (const auto& m : r.measures) {
        if (m.step != step) continue;
        if (!header) {
            const std::string an = analysisName(r);
            os << "  Measurements for " << (an == "tran" ? "Transient" : an == "ac" ? "AC" : "DC") << " Analysis\n\n";
            header = true;
        }
        if (!m.ok) { os << m.error << "\n"; continue; }
        char b[64];
        std::snprintf(b, sizeof b, "%-20s=%14.5e", m.name.c_str(), m.value);
        os << b << m.extra << "\n";
    }
    if (header) os << "\n";
}

}  // namespace acutesim
