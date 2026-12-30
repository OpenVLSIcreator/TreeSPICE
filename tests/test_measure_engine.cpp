// test_measure_engine.cpp — unit tests for acutesim::measure and attachMeasures/writeMeasures.
// Every bug fix and public metric is verified against analytic / hand-derived ground truth.
#include "engine_api/measure.h"

#include <cmath>
#include <complex>
#include <cstdio>
#include <limits>
#include <sstream>
#include <vector>

namespace m = acutesim::measure;
using acutesim::compute::orchestration::AnalysisTypeDTO;
using acutesim::compute::orchestration::OutputRequestDTO;
using acutesim::compute::orchestration::SimulationResponseDTO;
using acutesim::compute::orchestration::WaveformDataPoint;

static constexpr double kPi = 3.14159265358979323846;
static int g_fail = 0;

static void check(bool ok, const char* what, double got, double want) {
    std::printf("  [%s] %-56s got=% .6e  want=% .6e\n", ok ? "PASS" : "FAIL", what, got, want);
    if (!ok) ++g_fail;
}

static void checkNear(const char* what, double got, double want, double absTol, double relTol = 1e-6) {
    const bool ok = std::isfinite(got) && std::abs(got - want) <= absTol + relTol * std::abs(want);
    check(ok, what, got, want);
}

static void checkBool(const char* what, bool ok) {
    std::printf("  [%s] %s\n", ok ? "PASS" : "FAIL", what);
    if (!ok) ++g_fail;
}

static SimulationResponseDTO makeDcResp(const std::vector<double>& xs, const std::vector<double>& ys,
                                        const std::vector<OutputRequestDTO>& reqs) {
    SimulationResponseDTO r;
    r.analysisType = AnalysisTypeDTO::DC;
    r.scaleName = "v-sweep";
    r.nodeNames = {"out"};
    r.converged = true;
    r.success = true;
    r.outputRequests = reqs;
    for (size_t k = 0; k < xs.size(); ++k) {
        WaveformDataPoint p;
        p.timeS = xs[k];
        p.nodeVoltages = {ys[k]};
        r.waveformPoints.push_back(p);
    }
    return r;
}

static void testBugFixes() {
    std::printf("=== Bug fixes & fail-closed guards ===\n");

    // 1. Descending DC sweep: V1 sweeps 5 -> 0, v(out) = v(in)
    std::vector<double> dx = {5.0, 4.0, 3.0, 2.0, 1.0, 0.0};
    std::vector<double> dy = {5.0, 4.0, 3.0, 2.0, 1.0, 0.0};
    std::vector<OutputRequestDTO> reqs = {
        {'m', "dc", {"m_avg", "AVG", "v(out)"}},
        {'m', "dc", {"m_rms", "RMS", "v(out)"}},
        {'m', "dc", {"m_int", "INTEG", "v(out)"}},
        {'m', "dc", {"m_min", "MIN", "v(out)"}},
        {'m', "dc", {"m_max", "MAX", "v(out)"}},
        {'m', "dc", {"m_pp",  "PP",  "v(out)"}},
        {'m', "dc", {"m_maxat", "MAX_AT", "v(out)"}},
        {'m', "dc", {"m_minat", "MIN_AT", "v(out)"}},
        {'m', "dc", {"m_ft_desc", "AVG", "v(out)", "FROM=4", "TO=1"}},
        {'m', "dc", {"m_ft_asc",  "AVG", "v(out)", "FROM=1", "TO=4"}},
        {'m', "dc", {"m_int_ft",  "INTEG", "v(out)", "FROM=4", "TO=1"}},
        {'m', "dc", {"m_find",    "FIND", "v(out)", "AT=2.5"}},
        {'m', "dc", {"m_deriv",   "DERIV", "v(out)", "AT=2.5"}},
        {'m', "dc", {"m_when",    "WHEN", "v(out)=2.5", "FALL=1"}},
        {'m', "dc", {"m_param",   "PARAM", "'m_avg*2'"}},
        {'m', "dc", {"m_bad_ft",  "AVG", "v(out)", "FROM=6", "TO=8"}},
        {'m', "dc", {"m_bad_at",  "TRIG", "AT=9", "TARG", "v(out)", "VAL=2.5", "FALL=1"}},
        {'m', "dc", {"m_empty"}},
    };
    auto r = makeDcResp(dx, dy, reqs);
    acutesim::attachMeasures(r);

    auto byName = [&](const std::string& n) -> const acutesim::compute::orchestration::MeasureResultDTO* {
        for (const auto& res : r.measures) if (res.name == n) return &res;
        return nullptr;
    };
    checkBool("desc dc m_avg ok", byName("m_avg") && byName("m_avg")->ok);
    checkNear("desc dc m_avg = 2.5", byName("m_avg")->value, 2.5, 1e-12);
    checkNear("desc dc m_rms = sqrt(25/3)", byName("m_rms")->value, std::sqrt(25.0 / 3.0), 1e-12);
    checkNear("desc dc m_int = 12.5", byName("m_int")->value, 12.5, 1e-12);
    checkNear("desc dc m_min = 0", byName("m_min")->value, 0.0, 1e-12);
    checkNear("desc dc m_max = 5", byName("m_max")->value, 5.0, 1e-12);
    checkNear("desc dc m_pp = 5", byName("m_pp")->value, 5.0, 1e-12);
    checkNear("desc dc m_maxat = 5", byName("m_maxat")->value, 5.0, 1e-12);
    checkNear("desc dc m_minat = 0", byName("m_minat")->value, 0.0, 1e-12);
    checkNear("desc dc FROM=4 TO=1 avg = 2.5", byName("m_ft_desc")->value, 2.5, 1e-12);
    checkNear("desc dc FROM=1 TO=4 avg = 2.5", byName("m_ft_asc")->value, 2.5, 1e-12);
    checkNear("desc dc FROM=4 TO=1 integ = 7.5", byName("m_int_ft")->value, 7.5, 1e-12);
    checkNear("desc dc FIND AT=2.5 = 2.5", byName("m_find")->value, 2.5, 1e-12);
    checkNear("desc dc DERIV AT=2.5 = 1.0", byName("m_deriv")->value, 1.0, 1e-12);
    checkNear("desc dc WHEN=2.5 FALL=1 = 2.5", byName("m_when")->value, 2.5, 1e-12);
    checkBool("param without '=' ok", byName("m_param") && byName("m_param")->ok);
    checkNear("param without '=' value = 5.0", byName("m_param")->value, 5.0, 1e-12);
    checkBool("desc dc out-of-range FROM/TO fails", byName("m_bad_ft") && !byName("m_bad_ft")->ok);
    checkBool("trig AT out of range fails", byName("m_bad_at") && !byName("m_bad_at")->ok);
    checkBool("empty spec fails safely", byName("m_empty") && !byName("m_empty")->ok);

    // 2. Negative DC sweep WHEN without explicit TD=
    std::vector<double> nx = {-5.0, -2.0, 0.0, 3.0, 5.0};
    auto rNeg = makeDcResp(nx, nx, {{'m', "dc", {"w_neg", "WHEN", "v(out)=-3.0", "RISE=1"}}});
    acutesim::attachMeasures(rNeg);
    checkBool("neg dc WHEN without TD ok", !rNeg.measures.empty() && rNeg.measures[0].ok);
    checkNear("neg dc WHEN=-3.0 = -3.0", rNeg.measures[0].value, -3.0, 1e-12);

    // 3. avg/rms/integ bounds guard with exact last-point boundary & duplicate x & NaN
    std::vector<double> ux = {0.0, 0.1, 0.2, 0.3, 0.3, 1.0};
    std::vector<double> uy = {0.0, 0.1, 0.2, 0.3, 0.3, 1.0};
    auto rAvg = m::avg(ux, uy, 0.0, 1.0);
    auto rRms = m::rms(ux, uy, 0.0, 1.0);
    auto rInt = m::integ(ux, uy, 0.0, 1.0);
    checkNear("avg with dup x = 0.5", rAvg.value, 0.5, 1e-12);
    checkNear("rms with dup x = 1/sqrt(3)", rRms.value, 1.0 / std::sqrt(3.0), 1e-12);
    checkNear("integ with dup x = 0.5", rInt.value, 0.5, 1e-12);
    checkBool("derivAt on dup x fails closed", !m::derivAt({0.3, 0.3}, {0.0, 1.0}, 0.3).ok);
    checkBool("deriv on dup x fails closed", !m::deriv(ux, uy).ok);

    // 4. Ascending FROM > TO fails closed; NaN fails closed; non-monotonic fails closed
    checkBool("asc FROM > TO fails", !m::avg({0, 1, 2}, {0, 1, 2}, 1.5, 0.5).ok);
    checkBool("NaN y fails in avg", !m::avg({0, 1, 2}, {0, std::numeric_limits<double>::quiet_NaN(), 2}).ok);
    checkBool("NaN y fails in min", !m::min({0, 1, 2}, {std::numeric_limits<double>::quiet_NaN(), 1, 2}).ok);
    checkBool("non-monotonic x fails", !m::avg({0, 2, 1}, {0, 1, 2}).ok);
    checkBool("size mismatch fails", !m::pp({0, 1}, {0}).ok);
    checkBool("single point fails", !m::rms({0}, {1}).ok);

    // 5. writeMeasures formats cleanly
    std::ostringstream oss;
    acutesim::writeMeasures(oss, r, 0);
    checkBool("writeMeasures emits header and values",
              oss.str().find("Measurements for DC Analysis") != std::string::npos &&
              oss.str().find("m_avg") != std::string::npos);

    // 6. Unrecognized analysis with empty specs doesn't crash
    SimulationResponseDTO rBadAn;
    rBadAn.analysisType = AnalysisTypeDTO::DC;
    rBadAn.outputRequests = {{'m', "bogus", {}}};
    acutesim::attachMeasures(rBadAn);
    checkBool("unrecognized analysis empty specs fails closed",
              rBadAn.measures.size() == 1 && !rBadAn.measures[0].ok);

    // 7. PARAM='1/0' fails closed (non-finite)
    auto rInf = makeDcResp({0, 1}, {0, 1}, {{'m', "dc", {"p_inf", "PARAM='1/0'"}}});
    acutesim::attachMeasures(rInf);
    checkBool("PARAM non-finite fails closed", !rInf.measures.empty() && !rInf.measures[0].ok);
}

static void testWaveformMetrics() {
    std::printf("=== Waveform metrics ===\n");

    // 1. Quadratic y = x^2 on non-uniform grid: deriv exact everywhere!
    std::vector<double> qx = {0.0, 0.2, 0.7, 1.3, 2.0, 3.1};
    std::vector<double> qy;
    for (double v : qx) qy.push_back(v * v);
    auto d = m::deriv(qx, qy);
    checkBool("deriv(x^2) non-uniform ok", d.ok && d.y.size() == qx.size());
    double maxErr = 0.0;
    for (size_t k = 0; k < qx.size(); ++k) maxErr = std::max(maxErr, std::abs(d.y[k] - 2.0 * qx[k]));
    checkNear("deriv(x^2) non-uniform max err = 0", maxErr, 0.0, 1e-12);

    // 2. Trapezoidal pulse train: 0->1V in 1us, high 3us, 1->0V in 2us, period 10us (3 cycles)
    std::vector<double> px, py;
    for (int c = 0; c < 3; ++c) {
        const double t0 = c * 10e-6;
        px.push_back(t0 + 0.0);    py.push_back(0.0);
        px.push_back(t0 + 1e-6);   py.push_back(1.0);
        px.push_back(t0 + 4e-6);   py.push_back(1.0);
        px.push_back(t0 + 6e-6);   py.push_back(0.0);
    }
    px.push_back(30e-6); py.push_back(0.0);

    auto tr = m::riseTime(px, py);          // 10%-90% of 1us = 0.8us
    auto tf = m::fallTime(px, py);          // 90%-10% of 2us = 1.6us
    auto srR = m::slewRate(px, py, true);   // +1e6 V/s
    auto srF = m::slewRate(px, py, false);  // -5e5 V/s
    auto per = m::period(px, py);           // 10us
    auto frq = m::frequency(px, py);        // 100kHz
    auto dc  = m::dutyCycle(px, py);        // rise at 0.5us, fall at 5.0us -> 4.5us / 10us = 0.45
    checkNear("riseTime 10-90% = 0.8us", tr.value, 0.8e-6, 1e-15);
    checkNear("fallTime 90-10% = 1.6us", tf.value, 1.6e-6, 1e-15);
    checkNear("slewRate rising = +1e6 V/s", srR.value, 1e6, 1e-3);
    checkNear("slewRate falling = -5e5 V/s", srF.value, -5e5, 1e-3);
    checkNear("period = 10us", per.value, 10e-6, 1e-15);
    checkNear("frequency = 100kHz", frq.value, 1e5, 1e-6);
    checkNear("dutyCycle = 0.45", dc.value, 0.45, 1e-12);

    // 3. Delay between two waveforms (shifted by 1.25us)
    std::vector<double> px2;
    for (double t : px) px2.push_back(t + 1.25e-6);
    m::CrossSpec trigSpec{0.5, m::EdgeDir::Rise, 1, false, std::nullopt};
    auto dly = m::delay(px, py, trigSpec, px2, py, trigSpec);
    checkNear("delay = 1.25us", dly.value, 1.25e-6, 1e-15);
    checkBool("crosses count = 6", m::crosses(px, py, 0.5, m::EdgeDir::Cross).size() == 6);
    checkBool("period with EdgeDir::Cross fails", !m::period(px, py, 0.5, m::EdgeDir::Cross).ok);

    // 4. Parametric 20-80% rise time = 0.6us
    auto tr2080 = m::riseTime(px, py, 0.2, 0.8);
    checkNear("riseTime 20-80% = 0.6us", tr2080.value, 0.6e-6, 1e-15);

    // 5. Step response overshoot/undershoot (rising and falling)
    std::vector<double> sx = {0.0, 1.0, 2.0, 3.0, 4.0};
    std::vector<double> syRise = {0.0, -0.05, 1.20, 0.98, 1.0};
    checkNear("rising overshoot = 20%", m::overshoot(sx, syRise, 0.0, 1.0).value, 20.0, 1e-12);
    checkNear("rising undershoot = 5%", m::undershoot(sx, syRise, 0.0, 1.0).value, 5.0, 1e-12);

    std::vector<double> syFall = {2.0, 2.1, -0.3, 0.05, 0.0};  // step = -2.0
    checkNear("falling overshoot = 15%", m::overshoot(sx, syFall, 2.0, 0.0).value, 15.0, 1e-12);
    checkNear("falling undershoot = 5%", m::undershoot(sx, syFall, 2.0, 0.0).value, 5.0, 1e-12);
    checkBool("zero step overshoot fails", !m::overshoot(sx, syRise, 1.0, 1.0).ok);

    // 6. Settling time: y(t) = 1 - exp(-t/tau), tau = 1ms, 2% band -> -tau * ln(0.02)
    std::vector<double> ex, ey;
    const double tau = 1e-3;
    for (int k = 0; k <= 10000; ++k) {
        const double t = k * 1e-6;  // 0..10ms
        ex.push_back(t);
        ey.push_back(1.0 - std::exp(-t / tau));
    }
    auto st = m::settlingTime(ex, ey, 1.0, 0.02, 0.0);
    checkNear("settlingTime 2% exp = -tau*ln(0.02)", st.value, -tau * std::log(0.02), 1e-6, 1e-5);
    checkBool("settlingTime never settles fails", !m::settlingTime(ex, ey, 1.0, 1e-6, 0.0).ok);
    checkBool("settlingTime zero band fails", !m::settlingTime(ex, ey, 0.0, 0.02, 0.0).ok);
    auto stRef = m::settlingTime(ex, ey, 1.0, 0.05, 0.0, std::nullopt, 2.0);  // band = 0.1 -> -ln(0.1) * tau
    checkNear("settlingTime with refStep=2.0", stRef.value, -tau * std::log(0.1), 1e-6, 1e-5);

    // 7. mean/avg/rms/min/max/pp/valueAt/minAt/maxAt on sine wave over exact 1 period
    std::vector<double> tx, ty;
    const int ns = 4096;
    for (int k = 0; k <= ns; ++k) {
        const double t = static_cast<double>(k) / ns;
        tx.push_back(t);
        ty.push_back(3.0 * std::sin(2.0 * kPi * t));
    }
    checkNear("sine mean = 0", m::mean(tx, ty).value, 0.0, 1e-12);
    checkNear("sine rms = 3/sqrt(2)", m::rms(tx, ty).value, 3.0 / std::sqrt(2.0), 1e-5);
    checkNear("sine pp = 6", m::pp(tx, ty).value, 6.0, 1e-5);
    checkNear("sine maxAt = 0.25", m::maxAt(tx, ty).value, 0.25, 1e-4);
    checkNear("sine minAt = 0.75", m::minAt(tx, ty).value, 0.75, 1e-4);
    checkNear("sine valueAt(0.25) = 3.0", m::valueAt(tx, ty, 0.25).value, 3.0, 1e-5);
}

static void testAcAndMarginMetrics() {
    std::printf("=== AC / RF / margin metrics ===\n");

    // 1. 1st-order RC lowpass fc = 1 kHz: H(f) = 1 / (1 + j f/fc)
    const double fc = 1000.0;
    std::vector<double> fLp, dbLp;
    for (int k = 0; k <= 400; ++k) {
        const double f = std::pow(10.0, 1.0 + 4.0 * k / 400.0);  // 10 Hz .. 100 kHz
        fLp.push_back(f);
        const std::complex<double> h = 1.0 / std::complex<double>(1.0, f / fc);
        dbLp.push_back(20.0 * std::log10(std::abs(h)));
    }
    auto bwLp = m::bandwidth(fLp, dbLp, 3.0);
    checkBool("lowpass bw ok", bwLp.ok);
    checkBool("lowpass lowHz is NaN", std::isnan(bwLp.lowHz));
    checkNear("lowpass highHz = 1000 Hz", bwLp.highHz, fc, 1.0, 2e-3);
    checkNear("lowpass bandwidthHz = 1000 Hz", bwLp.bandwidthHz, fc, 1.0, 2e-3);

    // 2. Bandpass RLC: H(s) = (s / (Q*w0)) / (1 + s/(Q*w0) + (s/w0)^2), f0 = 1 kHz, Q = 5 -> BW = 200 Hz
    const double f0 = 1000.0, Q = 5.0;
    std::vector<double> fBp, dbBp;
    for (int k = 0; k <= 600; ++k) {
        const double f = std::pow(10.0, 2.0 + 2.0 * k / 600.0);  // 100 Hz .. 10 kHz
        const double r = f / f0;
        const std::complex<double> num(0.0, r / Q);
        const std::complex<double> den(1.0 - r * r, r / Q);
        fBp.push_back(f);
        dbBp.push_back(20.0 * std::log10(std::abs(num / den)));
    }
    auto bwBp = m::bandwidth(fBp, dbBp, 20.0 * std::log10(std::sqrt(2.0)));
    checkBool("bandpass bw ok", bwBp.ok);
    checkNear("bandpass BW = 200 Hz", bwBp.bandwidthHz, f0 / Q, 0.5, 2e-3);
    checkNear("bandpass center = 1000 Hz", bwBp.centerHz, f0, 0.5, 2e-3);

    // 3. Flat response fails bandwidth closed
    checkBool("flat response bandwidth fails", !m::bandwidth({1, 10, 100}, {0, 0, 0}).ok);

    // 4. Phase wrapping around ±180°: phase goes -170 -> +170 (actually -190!)
    // At gain crossover (midway), true phase is -180° -> PM = 0°.
    std::vector<double> fWrap = {100.0, 1000.0};
    std::vector<double> gWrap = {+5.0, -5.0};
    std::vector<double> pWrap = {-170.0, +170.0};
    auto pmW = m::phaseMargin(fWrap, gWrap, pWrap);
    checkBool("wrapped PM ok", pmW.ok);
    checkNear("wrapped PM (-170 -> +170) = 0 deg", pmW.margin, 0.0, 1e-12);
    checkNear("wrapped PM crossover = sqrt(1e5)", pmW.crossoverHz, std::sqrt(100.0 * 1000.0), 1e-9);

    auto gmW = m::gainMargin(fWrap, {+6.0, +2.0}, pWrap);
    checkBool("wrapped GM ok", gmW.ok);
    checkNear("wrapped GM (-170 -> +170) = -4 dB", gmW.margin, -4.0, 1e-12);

    // Slightly unstable wrapped: phase -179 -> +177 (= -183), 0 dB at t=0.5 -> phase = -181 -> PM = -1 deg
    auto pmUnst = m::phaseMargin({10.0, 100.0}, {1.0, -1.0}, {-179.0, +177.0});
    checkNear("wrapped unstable PM = -1 deg", pmUnst.margin, -1.0, 1e-12);

    // 5. Analytic 3-pole loop gain: L(s) = A0 / (1 + s/w1)^3, A0 = 4, w1 = 2*pi*100
    // Phase hits -180 deg at w = sqrt(3)*w1, where |L| = A0 / (1 + 3)^(3/2) = 4 / 8 = 0.5 -> GM = +6.0206 dB.
    // Unity gain at |1 + j w/w1|^3 = 4 -> (w/w1)^2 = 4^(2/3) - 1, phase = -3 * atan(w/w1).
    const double A0 = 4.0, f1 = 100.0;
    std::vector<double> f3;
    std::vector<std::complex<double>> L3;
    for (int k = 0; k <= 800; ++k) {
        const double f = std::pow(10.0, 1.0 + 3.0 * k / 800.0);  // 10 Hz .. 10 kHz
        const std::complex<double> d(1.0, f / f1);
        f3.push_back(f);
        L3.push_back(A0 / (d * d * d));
    }
    const double gmWant = -20.0 * std::log10(0.5);
    const double fcWant = f1 * std::sqrt(std::pow(A0, 2.0 / 3.0) - 1.0);
    const double pmWant = 180.0 - 3.0 * std::atan(fcWant / f1) * (180.0 / kPi);
    auto gm3 = m::gainMargin(f3, L3);
    auto pm3 = m::phaseMargin(f3, L3);
    checkNear("3-pole GM = +6.0206 dB", gm3.margin, gmWant, 1e-2, 1e-3);
    checkNear("3-pole f_pc = sqrt(3)*100 Hz", gm3.crossoverHz, std::sqrt(3.0) * f1, 0.5, 2e-3);
    checkNear("3-pole PM analytic", pm3.margin, pmWant, 0.1, 1e-3);
    checkNear("3-pole f_gc analytic", pm3.crossoverHz, fcWant, 0.5, 2e-3);

    // 6. Single-pole has no phase crossover -> gainMargin fails closed
    std::vector<std::complex<double>> L1;
    for (double f : f3) L1.push_back(10.0 / std::complex<double>(1.0, f / 100.0));
    checkBool("1-pole gainMargin fails closed", !m::gainMargin(f3, L1).ok);
    checkNear("1-pole PM analytic", m::phaseMargin(f3, L1).margin,
              180.0 - std::atan(std::sqrt(99.0)) * 180.0 / kPi, 0.2);
}

static void testSpectrumMetrics() {
    std::printf("=== Spectrum / FFT metrics ===\n");

    // 1. Pure coherent sine: 8 cycles in T=8ms (f=1 kHz), N=1024
    const size_t N = 1024;
    const double T = 8e-3, f0 = 1000.0;
    std::vector<double> tx(N + 1), ty(N + 1);
    for (size_t k = 0; k <= N; ++k) {
        const double t = T * static_cast<double>(k) / static_cast<double>(N);
        tx[k] = t;
        ty[k] = 0.5 + 2.0 * std::sin(2.0 * kPi * f0 * t);  // DC=0.5, amp=2.0
    }
    auto spPure = m::analyzeSpectrum(tx, ty, f0, 9, m::WindowType::Rect, N);
    checkBool("pure sine spectrum ok", spPure.ok);
    checkNear("pure sine dc = 0.5", spPure.dc, 0.5, 1e-12);
    checkNear("pure sine fundAmp = 2.0", spPure.fundamentalAmp, 2.0, 1e-12);
    checkNear("pure sine THD% ~ 0", spPure.thdPercent, 0.0, 1e-10);
    checkBool("pure sine SNR > 200 dB", spPure.snrDb > 200.0);

    // 2. Known harmonic distortion: A1=1.0, A2=0.03, A3=0.04 -> THD = 5%, THD_dB = -26.0206 dB
    std::vector<double> td(N + 1);
    for (size_t k = 0; k <= N; ++k) {
        const double t = T * static_cast<double>(k) / static_cast<double>(N);
        td[k] = 1.0 * std::sin(2.0 * kPi * f0 * t)
              + 0.03 * std::sin(2.0 * kPi * 2.0 * f0 * t)
              + 0.04 * std::sin(2.0 * kPi * 3.0 * f0 * t);
    }
    auto spDist = m::analyzeSpectrum(tx, td, f0, 9, m::WindowType::Hann, N);
    checkBool("distorted sine Hann ok", spDist.ok);
    checkNear("distorted fundAmp = 1.0", spDist.fundamentalAmp, 1.0, 1e-5);
    checkNear("distorted h2 = 0.03", spDist.harmonicAmps[1], 0.03, 1e-4);
    checkNear("distorted h3 = 0.04", spDist.harmonicAmps[2], 0.04, 1e-4);
    checkNear("distorted THD% = 5.0%", spDist.thdPercent, 5.0, 1e-3);
    checkNear("distorted THD dB = -26.0206", spDist.thdDb, 20.0 * std::log10(0.05), 1e-2);
    checkNear("thd() wrapper = 5.0%", m::thd(tx, td, f0, 9, m::WindowType::Hann, N).value, 5.0, 1e-3);
    checkNear("sinad() ~ +26.02 dB", m::sinad(tx, td, f0, 9, m::WindowType::Hann, N).value, 26.0206, 0.05);

    // 3. Non-coherent tone with Blackman-Harris window (8.37 cycles)
    const double Tnc = 8.37e-3;
    std::vector<double> tnc(2049), ync(2049);
    for (size_t k = 0; k <= 2048; ++k) {
        const double t = Tnc * static_cast<double>(k) / 2048.0;
        tnc[k] = t;
        ync[k] = std::sin(2.0 * kPi * f0 * t) + 0.01 * std::sin(2.0 * kPi * 3.0 * f0 * t);
    }
    auto spBh = m::analyzeSpectrum(tnc, ync, f0, 7, m::WindowType::BlackmanHarris, 2048);
    checkBool("non-coherent BH ok", spBh.ok);
    checkNear("non-coherent BH THD% ~ 1.0%", spBh.thdPercent, 1.0, 0.05);

    // 4. Ideal 10-bit quantized sine -> ENOB ~ 10.0 bits, SINAD ~ 61.96 dB
    const size_t Nq = 4096;
    const double cyclesQ = 127.0;  // prime relative to 4096 for uniform quantization error spread
    std::vector<double> xq(Nq + 1), yq(Nq + 1);
    const double levels = 512.0;  // 10-bit signed [-512, 511] over [-1, 1]
    for (size_t k = 0; k <= Nq; ++k) {
        const double t = static_cast<double>(k) / static_cast<double>(Nq);
        const double v = 0.999 * std::sin(2.0 * kPi * cyclesQ * t);
        xq[k] = t;
        yq[k] = std::round(v * levels) / levels;
    }
    auto spQ = m::analyzeSpectrum(xq, yq, cyclesQ, 9, m::WindowType::Rect, Nq);
    checkNear("10-bit quantized ENOB ~ 10.0", spQ.enob, 10.0, 0.25);
    checkNear("10-bit quantized SINAD ~ 61.96 dB", spQ.sinadDb, 61.96, 1.5);
    checkNear("enob() wrapper matches", m::enob(xq, yq, cyclesQ, 9, m::WindowType::Rect, Nq).value, spQ.enob, 1e-12);
    checkNear("snr() wrapper matches", m::snr(xq, yq, cyclesQ, 9, m::WindowType::Rect, Nq).value, spQ.snrDb, 1e-12);

    // 5. Invalid FFT size fails closed
    checkBool("non-pow2 fftSize fails closed", !m::analyzeSpectrum(tx, ty, f0, 5, m::WindowType::Hann, 1000).ok);
    checkBool("fundamental >= Nyquist fails closed", !m::analyzeSpectrum(tx, ty, 1e9, 5, m::WindowType::Hann, N).ok);
}

static void testFamilyStats() {
    std::printf("=== Family / MC stats ===\n");

    const std::vector<double> v = {2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0};  // mean=5, popVar=4 (std=2), sampleVar=32/7
    checkNear("familyMin = 2", m::familyMin(v).value, 2.0, 1e-12);
    checkNear("familyMax = 9", m::familyMax(v).value, 9.0, 1e-12);
    checkNear("familyMean = 5", m::familyMean(v).value, 5.0, 1e-12);
    checkNear("familyStd(pop) = 2", m::familyStd(v, false).value, 2.0, 1e-12);
    checkNear("familyStd(sample) = sqrt(32/7)", m::familyStd(v, true).value, std::sqrt(32.0 / 7.0), 1e-12);
    checkNear("familyPercentile(0) = 2", m::familyPercentile(v, 0.0).value, 2.0, 1e-12);
    checkNear("familyPercentile(50) = 4.5", m::familyPercentile(v, 50.0).value, 4.5, 1e-12);
    checkNear("familyPercentile(100) = 9", m::familyPercentile(v, 100.0).value, 9.0, 1e-12);
    checkNear("familyPercentile(25) = 4.0", m::familyPercentile(v, 25.0).value, 4.0, 1e-12);

    // Welford stability on huge offset
    const std::vector<double> big = {1e9 + 1.0, 1e9 + 2.0, 1e9 + 3.0};
    checkNear("familyMean huge offset", m::familyMean(big).value, 1e9 + 2.0, 1e-6);
    checkNear("familyStd huge offset = 1.0", m::familyStd(big, true).value, 1.0, 1e-9);

    // Fail-closed checks
    checkBool("familyMin empty fails", !m::familyMin({}).ok);
    checkBool("familyStd sample n=1 fails", !m::familyStd({42.0}, true).ok);
    checkNear("familyStd pop n=1 = 0", m::familyStd({42.0}, false).value, 0.0, 1e-12);
    checkBool("familyPercentile > 100 fails", !m::familyPercentile(v, 101.0).ok);
    checkBool("familyMean NaN fails", !m::familyMean({1.0, std::numeric_limits<double>::quiet_NaN()}).ok);
}

int main() {
    testBugFixes();
    testWaveformMetrics();
    testAcAndMarginMetrics();
    testSpectrumMetrics();
    testFamilyStats();
    std::printf("\n%s (%d failure%s)\n", g_fail == 0 ? "ALL PASSED" : "FAILED", g_fail, g_fail == 1 ? "" : "s");
    return g_fail == 0 ? 0 : 1;
}
