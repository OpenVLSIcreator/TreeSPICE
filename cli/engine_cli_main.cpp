// treespice: ngspice-style batch simulator.
//   treespice [-b] [-o log] [-r out.raw] [--ascii] [--cpu] [analysis override] netlist.cir
//   treespice --help
// Runs the netlist's .op/.dc/.ac/.tran/.noise cards in file order, prints the .print tables
// (or the operating point), and writes an ngspice raw file with -r. Exit 0 when every analysis
// converged, 1 on a failure, 2 on a usage error.
#include "netlist/spice_parser.h"
#include "engine_api/isimulation_engine.h"
#include "engine_api/simulation_session.h"
#include "engine_api/simulation_dto.h"
#include "engine_api/engine_callbacks.h"
#include "engine_api/measure.h"
#include "engine_api/output.h"
#include "math/ei_integrator.h"
#include "math/gmid.h"
#include "math/spx_solver.h"
#include "netlist/numparam.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <limits>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace acutesim;
using namespace acutesim::compute::orchestration;

namespace {

const char* kUsage =
    "usage: treespice [options] [netlist]   (no netlist: read it from stdin)\n"
    "  -b               batch mode (the default; accepted for ngspice scripts)\n"
    "  -o FILE          write the log (everything printed to stdout) to FILE\n"
    "  -r FILE          write an ngspice raw file with every vector (or the .save/.probe ones)\n"
    "  --ascii          ascii raw file (default: binary)\n"
    "  --csv FILE       write RFC 4180 CSV waveform output to FILE\n"
    "  --vcd FILE       write IEEE 1364 VCD waveform output to FILE (GTKWave, Surfer, NovyWave)\n"
    "  --vcd-threshold V  with --vcd, also emit 1-bit wire signals (>= V -> 1, < V -> 0)\n"
    "  --diag           print structured convergence-ladder diagnostics (also printed to stderr on failure)\n"
    "  --pdn-spx FILE   solve linear RC PDN deck via SPX shared-pole exponential operator + optional ECO\n"
    "  --gmid-lut FILE  size MOSFET width from a Gm/ID lookup deck (vgs, id, gm, gds, cgg samples)\n"
    "  --ei-sim FILE    integrate stiff linear ODE dx/dt = J*x + u via Padé(4,4) Exponential Integration\n"
    "  --cpu            double-precision CPU solve (default: mixed precision, GPU when available)\n"
    "  --op | --tran STEP STOP | --ac dec|oct|lin N FSTART FSTOP | --dc SRC START STOP STEP\n"
    "                   run this analysis instead of the netlist's cards (numbers take SI suffixes: 10u, 1meg)\n"
    "  --draws          name each random number the netlist draws, one a line in order, and stop (.options draws=FILE gives their values)\n"
    "  -h, --help       this text\n"
    "  -v, --version    print the version\n"
    "Output: .print tran|ac|dc|op expr... prints a table; expr is v(a), v(a,b)*2, i(v1), vdb(out),\n"
    "db(), mag(), ph(), real(), imag(). Without .print the operating point lists every node.\n";

struct Analysis {
    std::string kind;  // op, dc, ac, tran, noise, pz, sens, tf, xf, ...
    SimulationRequestDTO req;
    std::string deck;  // this run's netlist text (the base deck or an .alter overlay)
    int alter = 0;     // 0: base deck, k: k-th .alter block
    size_t deckAnalyses = 1;  // analyses in this deck (for output file names)
};

[[noreturn]] void usageError(const std::string& why) {
    std::cerr << "treespice: " << why << "\n" << kUsage;
    std::exit(2);
}

double number(const std::string& s) {
    try { return numparam::eval(s, [](const std::string&, double&) { return false; }); }
    catch (const std::exception&) { usageError("'" + s + "' is not a number"); }
}

std::string lowerStr(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

std::string stripInlineComment(const std::string& s) {
    size_t cut = s.find(';');
    const size_t sl = s.find("//");
    if (sl != std::string::npos && (cut == std::string::npos || sl < cut)) cut = sl;
    return cut == std::string::npos ? s : s.substr(0, cut);
}

// Evaluate a constant .if/.elseif condition; returns false when unable to evaluate (e.g. references a .param).
bool tryEvalConstCond(const std::string& expr, bool& out) {
    const std::string cleaned = stripInlineComment(expr);
    try {
        out = numparam::eval(cleaned, [](const std::string&, double&) { return false; }) != 0.0;
        return true;
    } catch (...) {
        return false;
    }
}

struct IfFrame {
    bool parentActive = true;
    bool branchTaken = false;
    bool active = true;
    bool unknown = false;
};

// Advance .if/.elseif/.else/.endif state for `kw` (lower-case first token of `line`).
// Returns true if `line` is a conditional directive itself.
bool stepIfState(std::vector<IfFrame>& stack, const std::string& kw, const std::string& rest) {
    const bool parentActive = stack.empty() || stack.back().active;
    if (kw == ".if") {
        IfFrame f;
        f.parentActive = parentActive;
        if (!parentActive) {
            f.active = false;
        } else {
            bool cond = false;
            if (tryEvalConstCond(rest, cond)) {
                f.active = cond;
                f.branchTaken = cond;
            } else {
                f.active = true;
                f.unknown = true;
            }
        }
        stack.push_back(f);
        return true;
    }
    if (kw == ".elseif" && !stack.empty()) {
        auto& f = stack.back();
        if (f.parentActive && !f.unknown) {
            if (f.branchTaken) f.active = false;
            else {
                bool cond = false;
                if (tryEvalConstCond(rest, cond)) {
                    f.active = cond;
                    f.branchTaken = cond;
                } else {
                    f.active = true;
                    f.unknown = true;
                }
            }
        }
        return true;
    }
    if (kw == ".else" && !stack.empty()) {
        auto& f = stack.back();
        if (f.parentActive && !f.unknown) {
            f.active = !f.branchTaken;
            f.branchTaken = true;
        }
        return true;
    }
    if (kw == ".endif" && !stack.empty()) {
        stack.pop_back();
        return true;
    }
    return false;
}

// The netlist's active cards (lines that start with a dot; title line excluded), skipping constant-false .if 0 blocks and stopping at active .end.
std::vector<std::string> activeCards(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream in(text);
    std::string line;
    std::getline(in, line);  // skip title line
    std::vector<IfFrame> stack;
    while (std::getline(in, line)) {
        if (const size_t at = line.find_first_not_of(" \t\r\v\f"); at == std::string::npos || line[at] != '.') continue;
        std::istringstream ls(line);
        std::string kw;
        ls >> kw;
        kw = lowerStr(kw);
        std::string rest;
        std::getline(ls, rest);
        if (stepIfState(stack, kw, rest)) continue;
        if (!stack.empty() && !stack.back().active) continue;
        if (kw == ".end") break;
        lines.push_back(line);
    }
    return lines;
}

// The analysis cards of the netlist (title line excluded), in file order, ignoring .if 0 and lines after .end.
std::vector<std::string> analysisCards(const std::string& text) {
    std::vector<std::string> kinds;
    for (const auto& line : activeCards(text)) {
        std::istringstream ls(line);
        std::string kw;
        ls >> kw;
        kw = lowerStr(kw);
        if (kw == ".op" || kw == ".dc" || kw == ".ac" || kw == ".tran" || kw == ".noise" || kw == ".pz" || kw == ".sens" || kw == ".tf" || kw == ".xf" ||
            kw == ".stb" || kw == ".sp" || kw == ".pss" || kw == ".pac" || kw == ".pnoise" || kw == ".hb" ||
            kw == ".disto" || kw == ".hbnoise" || kw == ".dcmatch" || kw == ".envlp")
            kinds.push_back(kw.substr(1));
    }
    return kinds;
}

// True if any active line requests subsetting, printing, measuring, Fourier, .step, or .options savecurrents (disables raw-only streaming).
bool hasKeepCard(const std::string& text) {
    for (const auto& line : activeCards(text)) {
        std::istringstream ls(stripInlineComment(line));
        std::string kw;
        ls >> kw;
        kw = lowerStr(kw);
        if (kw == ".save" || kw == ".probe" || kw == ".print" || kw == ".meas" || kw == ".measure" || kw == ".four" || kw == ".step")
            return true;
        if (kw == ".options" || kw == ".option" || kw == ".opt") {
            std::string opt;
            while (ls >> opt) {
                if (lowerStr(opt).find("savecurrents") != std::string::npos) return true;
            }
        }
    }
    return false;
}

std::string derivedPath(const std::string& base, const std::string& suffix) {
    if (suffix.empty()) return base;
    const size_t slash = base.find_last_of("/\\");
    const size_t dot = base.find_last_of('.');
    if (dot != std::string::npos && (slash == std::string::npos || dot > slash)) {
        return base.substr(0, dot) + "_" + suffix + base.substr(dot);
    }
    return base + "_" + suffix;
}

std::string plotSlug(const std::string& name, std::set<std::string>& used) {
    std::string s;
    for (unsigned char c : name) {
        if (std::isalnum(c)) s.push_back(static_cast<char>(std::tolower(c)));
        else if (!s.empty() && s.back() != '_') s.push_back('_');
    }
    while (!s.empty() && s.back() == '_') s.pop_back();
    if (s.empty()) s = "plot";
    std::string unique = s;
    for (int k = 2; used.count(unique); ++k) unique = s + "_" + std::to_string(k);
    used.insert(unique);
    return unique;
}

void writeCsvTables(const std::string& path, const std::vector<OutputTable>& tables, std::ostream& out, const std::string& anKind) {
    std::set<std::string> slugs;
    for (size_t k = 0; k < tables.size(); ++k) {
        const std::string dest = k == 0 ? path : derivedPath(path, plotSlug(tables[k].plotName, slugs));
        std::ofstream f(dest);
        if (!f) throw std::runtime_error("cannot write " + dest);
        writeCsv(f, tables[k]);
        if (k > 0) out << "." << anKind << ": wrote " << dest << "\n";
    }
}

OutputTable withOuterColumns(const SimulationResponseDTO& r, const std::vector<std::string>& saves) {
    OutputTable t = selectOutputs(r, saves);
    if (!r.outerNames.empty() && !r.waveformPoints.empty() && !r.waveformPoints[0].outer.empty()) {
        std::vector<OutputTable::Column> outerCols;
        outerCols.reserve(r.outerNames.size());
        for (size_t i = 0; i < r.outerNames.size(); ++i) {
            OutputTable::Column col{r.outerNames[i], "notype", {}, false};
            col.values.reserve(r.waveformPoints.size());
            for (const auto& p : r.waveformPoints) col.values.push_back(i < p.outer.size() ? p.outer[i] : 0.0);
            outerCols.push_back(std::move(col));
        }
        t.columns.insert(t.columns.begin(), outerCols.begin(), outerCols.end());
    }
    return t;
}

std::string title(const std::string& text) { return text.substr(0, text.find('\n')); }

void printOp(std::ostream& os, const SimulationResponseDTO& r) {
    if (r.waveformPoints.empty()) return;
    char b[160];
    const auto& p = r.waveformPoints.front();
    os << "\tNode                                  Voltage\n\t----                                  -------\n";
    for (size_t i = 0; i < p.nodeVoltages.size(); ++i)
        if (!r.nodeNames[i].empty()) { std::snprintf(b, sizeof b, "\t%-30s%16.6e\n", r.nodeNames[i].c_str(), p.nodeVoltages[i]); os << b; }
    if (r.branchNames.empty()) return;
    os << "\n\tSource\tCurrent\n\t------\t-------\n\n";
    for (size_t i = 0; i < r.branchNames.size() && i < p.branchCurrents.size(); ++i) {
        std::snprintf(b, sizeof b, "\ti(%s)%*s%16.6e\n", r.branchNames[i].c_str(),
                      std::max(1, 26 - static_cast<int>(r.branchNames[i].size())), "", p.branchCurrents[i]);
        os << b;
    }
}

void printNoise(std::ostream& os, const SimulationResponseDTO& r) {
    char b[160];
    const auto& nz = r.extended.noise;
    os << "Index   frequency       onoise_spectrum inoise_spectrum\n";
    for (size_t k = 0; k < nz.frequencies.size(); ++k) {
        std::snprintf(b, sizeof b, "%zu\t%.6e\t%.6e\t%.6e\n", k, nz.frequencies[k], nz.onoise[k], nz.inoise[k]);
        os << b;
    }
    std::snprintf(b, sizeof b, "onoise_total = %.6e\ninoise_total = %.6e\n", nz.onoiseTotal, nz.inoiseTotal);
    os << b;
}

// ngspice's pz table: pole(k) = re,im then zero(k) = re,im
void printPZ(std::ostream& os, const SimulationResponseDTO& r) {
    char b[160];
    const auto& pz = r.extended.pz;
    for (size_t k = 0; k < pz.poleRe.size(); ++k) { std::snprintf(b, sizeof b, "pole(%zu) = %.5e,%.6e\n", k + 1, pz.poleRe[k], pz.poleIm[k]); os << b; }
    for (size_t k = 0; k < pz.zeroRe.size(); ++k) { std::snprintf(b, sizeof b, "zero(%zu) = %.5e,%.6e\n", k + 1, pz.zeroRe[k], pz.zeroIm[k]); os << b; }
}

// ngspice lists "name = value" per parameter; elements left out say so (a missing line is never a zero)
void printSens(std::ostream& os, const SimulationResponseDTO& r) {
    char b[160];
    const auto& sn = r.extended.sens;
    const size_t nf = sn.frequencies.size();
    if (nf == 0)
        for (size_t k = 0; k < sn.names.size(); ++k) { std::snprintf(b, sizeof b, "%s = %.6e\n", sn.names[k].c_str(), sn.values[k]); os << b; }
    for (size_t k = 0; nf && k < sn.names.size(); ++k) {  // .sens ... ac: ngspice's table per vector
        os << "Index   frequency       " << sn.names[k] << "\n";
        for (size_t f = 0; f < nf; ++f) {
            std::snprintf(b, sizeof b, "%zu\t%.6e\t%.6e,\t%.6e\n", f, sn.frequencies[f], sn.values[k * nf + f], sn.imag[k * nf + f]);
            os << b;
        }
    }
    for (const auto& u : sn.unsupported) os << "sensitivity not computed (not supported yet): " << u << "\n";
}

// ngspice's "Transfer function information:" block
void printTF(std::ostream& os, const SimulationResponseDTO& r) {
    char b[160];
    const auto& tf = r.extended.dcTf;
    os << "Transfer function information:\n";
    for (size_t k = 0; k < tf.names.size(); ++k) { std::snprintf(b, sizeof b, "%s = %.6e\n", tf.names[k].c_str(), tf.values[k]); os << b; }
}

// The raw plots ngspice 47 writes for .noise (spectral densities, then the integrated totals), .tf and .sens
// (one point; .sens ... ac: complex over frequency), its names and types
std::vector<OutputTable> noiseTables(const SimulationResponseDTO& r, const std::string& text) {
    const auto& nz = r.extended.noise;
    // the input-referred density is a current's when the .noise card's input source is an I source
    bool currentIn = false;
    for (const auto& line : activeCards(text)) {
        const std::string low = lowerStr(line);
        const size_t a = low.find_first_not_of(" \t");
        if (a == std::string::npos || low.compare(a, 6, ".noise") != 0) continue;
        if (a + 6 < low.size() && !std::isspace(static_cast<unsigned char>(low[a + 6]))) continue;
        const size_t close = low.find(')', a), src = low.find_first_not_of(" \t,", close == std::string::npos ? a : close + 1);
        currentIn = src != std::string::npos && low[src] == 'i';
    }
    OutputTable d;
    d.plotName = "Noise Spectral Density Curves";
    d.scaleName = "frequency";
    d.scale = nz.frequencies;
    OutputTable::Column on{"onoise_spectrum", "voltage-density", {}}, in{"inoise_spectrum", currentIn ? "current-density" : "voltage-density", {}};
    for (size_t k = 0; k < nz.frequencies.size(); ++k) { on.values.push_back(nz.onoise[k]); in.values.push_back(nz.inoise[k]); }
    d.columns = {on, in};
    OutputTable t;
    t.plotName = "Integrated Noise";
    t.columns = {{"v(onoise_total)", "voltage", {nz.onoiseTotal}},
                 {currentIn ? "i(inoise_total)" : "v(inoise_total)", currentIn ? "current" : "voltage", {nz.inoiseTotal}}};
    return {d, t};
}

// .stb: one plot, the loop gain over frequency (as Spectre's stb writes loopGain)
OutputTable stbTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "Stability Analysis";
    t.scaleName = "frequency";
    t.complexData = true;
    t.scale = r.extended.stb.frequencies;
    t.columns = {{"loopgain", "notype", r.extended.stb.loopGain, true}};
    return t;
}

// .sp: one plot under ngspice's vector names, S_i_j (port i observed, port j driven), Y and Z, and its noise figures
OutputTable spTable(const SimulationResponseDTO& r) {
    const auto& p = r.extended.sp;
    OutputTable t;
    t.plotName = "SP Analysis";
    t.scaleName = "frequency";
    t.complexData = true;
    t.scale = p.frequencies;
    const auto column = [&](const std::string& name, const char* type, const std::function<std::complex<double>(size_t)>& of) {
        std::vector<std::complex<double>> v;
        for (size_t k = 0; k < p.frequencies.size(); ++k) v.push_back(of(k));
        t.columns.push_back({name, type, v, true});
    };
    for (const auto& [letter, m] : {std::pair{"s", &p.s}, {"y", &p.y}, {"z", &p.z}})
        for (int i = 0; i < p.ports; ++i)
            for (int j = 0; j < p.ports; ++j)
                column(std::string(letter) + "_" + std::to_string(i + 1) + "_" + std::to_string(j + 1), *letter == 's' ? "s-param" : *letter == 'y' ? "admittance" : "impedance", [&, at = (size_t)(i * p.ports + j), m = m](size_t k) { return (*m)[k][at]; });
    if (!p.nf.empty()) {
        column("nf", "decibel", [&](size_t k) { return p.nf[k]; });
        column("sopt", "notype", [&](size_t k) { return p.sopt[k]; });
        column("nfmin", "decibel", [&](size_t k) { return p.nfmin[k]; });
        column("rn", "impedance", [&](size_t k) { return p.rn[k]; });
    }
    return t;
}

// .pss: two plots, as Spectre's pss writes its time and frequency domains. "Periodic Steady State": every vector over
// the period's ticks t0 .. t0 + T; "PSS Harmonics": each vector's harmonics 0 .. harms at k fund, the peak phasors of
// v(t) = Re sum V_k exp(j k w (t - t0)) (V_0 the mean) from the ticks' DFT
std::vector<OutputTable> pssTables(const SimulationResponseDTO& r) {
    SimulationResponseDTO td = r;
    td.analysisType = AnalysisTypeDTO::TRANSIENT;  // selectOutputs' every node and branch over time
    OutputTable t = selectOutputs(td, {});
    t.plotName = "Periodic Steady State";
    OutputTable f;
    f.plotName = "PSS Harmonics";
    f.scaleName = "frequency";
    f.complexData = true;
    const auto& p = r.extended.pss;
    const size_t n = t.scale.size() - 1;  // the last tick is the first one again
    for (int k = 0; k <= p.harmonics; ++k) f.scale.push_back(k * p.fundamental);
    for (const auto& c : t.columns) {
        OutputTable::Column h{c.name, c.type, {}, true};
        for (int k = 0; k <= p.harmonics; ++k) {
            std::complex<double> s = 0;
            for (size_t m = 0; m < n; ++m) s += c.values[m] * std::polar(1.0, -2 * M_PI * k * (double)m / (double)n);
            h.values.push_back(s * ((k == 0 ? 1.0 : 2.0) / (double)n));
        }
        f.columns.push_back(std::move(h));
    }
    return {t, f};
}

// .pac: one plot per sideband m, "PAC Sideband m": every node and branch at f + m fund over the small signal's f.
// .pnoise: "Periodic Noise", onoise_spectrum over f
std::vector<OutputTable> periodicTables(const SimulationResponseDTO& r) {
    std::vector<OutputTable> out;
    if (r.analysisType == AnalysisTypeDTO::PERIODIC_NOISE) {
        OutputTable t;
        t.plotName = "Periodic Noise";
        t.scaleName = "frequency";
        t.scale = r.extended.pnoise.frequencies;
        OutputTable::Column on{"onoise_spectrum", "voltage-density", {}};
        for (double v : r.extended.pnoise.onoise) on.values.push_back(v);
        t.columns = {on};
        return {t};
    }
    const auto& p = r.extended.pac;
    for (int m = -p.sidebands; m <= p.sidebands; ++m) {
        OutputTable t;
        t.plotName = "PAC Sideband " + std::to_string(m);
        t.scaleName = "frequency";
        t.complexData = true;
        t.scale = p.frequencies;
        const auto& v = p.values[m + p.sidebands];
        auto column = [&](const std::string& name, const char* type, size_t c) {
            OutputTable::Column col{name, type, {}, true};
            for (const auto& atF : v) col.values.push_back(c < atF.size() ? atF[c] : 0.0);
            t.columns.push_back(std::move(col));
        };
        for (size_t i = 0; i < r.nodeNames.size(); ++i) if (!r.nodeNames[i].empty()) column("v(" + r.nodeNames[i] + ")", "voltage", i);
        for (size_t i = 0; i < r.branchNames.size(); ++i) column("i(" + r.branchNames[i] + ")", "current", r.nodeNames.size() + i);
        out.push_back(std::move(t));
    }
    return out;
}

// .hb: "HB Spectrum", every node and branch as its peak phasors over the one-sided spectrum (the mean at 0), and with
// one tone "HB Time", the period they sum to at the 2 numfreq + 1 ticks (the last the first again)
std::vector<OutputTable> hbTables(const SimulationResponseDTO& r) {
    std::vector<OutputTable> out;
    OutputTable f;
    f.plotName = "HB Spectrum";
    f.scaleName = "frequency";
    f.complexData = true;
    f.scale = r.extended.hb.frequencies;
    auto column = [&](const std::string& name, const char* type, size_t c) {
        OutputTable::Column col{name, type, {}, true};
        for (const auto& x : r.extended.hb.values) col.values.push_back(c < x.size() ? x[c] : 0.0);
        f.columns.push_back(std::move(col));
    };
    for (size_t i = 0; i < r.nodeNames.size(); ++i) if (!r.nodeNames[i].empty()) column("v(" + r.nodeNames[i] + ")", "voltage", i);
    for (size_t i = 0; i < r.branchNames.size(); ++i) column("i(" + r.branchNames[i] + ")", "current", r.nodeNames.size() + i);
    out.push_back(std::move(f));
    if (!r.waveformPoints.empty()) {
        SimulationResponseDTO td = r;
        td.analysisType = AnalysisTypeDTO::TRANSIENT;
        OutputTable t = selectOutputs(td, {});
        t.plotName = "HB Time";
        out.push_back(std::move(t));
    }
    return out;
}

// The margins, as Spectre's stb log states them: the phase margin at |T| = 1 wrapped to (-180, 180] deg,
// and the gain margin where the unwrapped phase first crosses an odd multiple of 180 deg (-180 deg mod 360),
// each linearly interpolated between the bracketing points; "none" where it never crosses.
std::string stbMargins(const SimulationResponseDTO& r) {
    const auto& f = r.extended.stb.frequencies;
    const auto& T = r.extended.stb.loopGain;
    const auto pm = acutesim::measure::phaseMargin(f, T);
    const auto gm = acutesim::measure::gainMargin(f, T);
    std::ostringstream o;
    o.precision(6);
    if (pm.ok) o << "Phase margin = " << pm.margin << " deg at " << pm.crossoverHz << " Hz\n";
    else o << "Phase margin: none (|loop gain| never crosses 1)\n";
    if (gm.ok) o << "Gain margin = " << gm.margin << " dB at " << gm.crossoverHz << " Hz\n";
    else o << "Gain margin: none (the phase never crosses -180 deg)\n";
    return o.str();
}

// .pz: one point, each pole and zero a complex vector in rad/s under the names of the plot ngspice writes from its control section (its -r has none)
OutputTable pzTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "Pole-Zero Analysis";
    t.complexData = true;
    const auto& pz = r.extended.pz;
    for (size_t k = 0; k < pz.poleRe.size(); ++k) t.columns.push_back({"v(pole(" + std::to_string(k + 1) + "))", "voltage", {{pz.poleRe[k], pz.poleIm[k]}}, true});
    for (size_t k = 0; k < pz.zeroRe.size(); ++k) t.columns.push_back({"v(zero(" + std::to_string(k + 1) + "))", "voltage", {{pz.zeroRe[k], pz.zeroIm[k]}}, true});
    return t;
}

// .xf: one plot, each source's transfer function v(out[,ref])/v(src) or /i(src) over frequency
OutputTable xfTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "XF Analysis";
    t.scaleName = "frequency";
    t.complexData = true;
    const auto& x = r.extended.xf;
    t.scale = x.frequencies;
    for (size_t s = 0; s < x.sources.size(); ++s) {
        const std::string& src = x.sources[s];
        const std::string ratio = x.output + "/" + ((src[0] == 'v' || src[0] == 'i') ? src.substr(0, 1) + "(" + src + ")" : src);
        t.columns.push_back({ratio, "notype", s < x.values.size() ? x.values[s] : std::vector<std::complex<double>>{}, true});
    }
    return t;
}

OutputTable distoTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "Distortion Analysis";
    t.scaleName = "frequency";
    t.complexData = true;
    const auto& d = r.extended.disto;
    t.scale = d.frequencies;
    const size_t nn = r.nodeNames.size();
    auto addHarm = [&](const std::string& tag, const std::vector<std::vector<std::complex<double>>>& rows) {
        for (size_t i = 0; i < nn; ++i) {
            std::vector<std::complex<double>> col;
            col.reserve(rows.size());
            for (const auto& row : rows) col.push_back(i < row.size() ? row[i] : std::complex<double>{});
            t.columns.push_back({tag + "(v(" + r.nodeNames[i] + "))", "voltage", std::move(col), true});
        }
    };
    addHarm("hd2", d.hd2);
    addHarm("hd3", d.hd3);
    if (d.f2OverF1 > 0.0) {
        addHarm("im2_sum", d.im2Sum);
        addHarm("im2_diff", d.im2Diff);
        addHarm("im3", d.im3);
    }
    return t;
}

OutputTable hbnoiseTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "HB Noise";
    t.scaleName = "frequency";
    const auto& p = r.extended.hbnoise;
    t.scale = p.frequencies;
    OutputTable::Column on{"onoise_spectrum", "voltage", {}, false};
    for (double v : p.onoise) on.values.push_back(v);
    t.columns.push_back(std::move(on));
    return t;
}

OutputTable dcmatchTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "DC Mismatch";
    t.scaleName = "index";
    const auto& dm = r.extended.dcmatch;
    for (size_t i = 0; i < dm.names.size(); ++i) t.scale.push_back(static_cast<double>(i));
    auto addReal = [&](const std::string& name, const std::string& unit, const std::vector<double>& vals) {
        OutputTable::Column c{name, unit, {}, false};
        c.values.reserve(vals.size());
        for (double v : vals) c.values.push_back(v);
        t.columns.push_back(std::move(c));
    };
    addReal("sigma_contrib", "voltage", dm.contributions);
    addReal("variance_pct", "notype", dm.variancePercent);
    addReal("sensitivity", "notype", dm.sensitivities);
    return t;
}

OutputTable envlpTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "Envelope Analysis";
    t.scaleName = "time";
    t.complexData = true;
    const auto& ev = r.extended.envlp;
    t.scale = ev.times;
    const size_t nn = r.nodeNames.size();
    for (size_t fi = 0; fi < ev.frequencies.size(); ++fi) {
        for (size_t i = 0; i < nn; ++i) {
            std::vector<std::complex<double>> col;
            col.reserve(ev.values.size());
            for (const auto& mat : ev.values)
                col.push_back((fi < mat.size() && i < mat[fi].size()) ? mat[fi][i] : std::complex<double>{});
            t.columns.push_back({"h" + std::to_string(fi) + "(v(" + r.nodeNames[i] + "))", "voltage", std::move(col), true});
        }
    }
    return t;
}

OutputTable tfTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "Transfer Function";
    const auto& tf = r.extended.dcTf;
    // ngspice's names and order: Transfer_function, <src>#Input_impedance, output_impedance_at_V(...)
    auto rank = [](const std::string& n) { return n.rfind("transfer", 0) == 0 ? 0 : n.find("#input") != std::string::npos ? 1 : 2; };
    std::vector<size_t> order(tf.names.size());
    for (size_t k = 0; k < order.size(); ++k) order[k] = k;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return rank(tf.names[a]) < rank(tf.names[b]); });
    for (size_t k : order) {
        std::string n = tf.names[k];
        if (n.rfind("transfer", 0) == 0) n[0] = 'T';
        else if (const size_t p = n.find("#input"); p != std::string::npos) n[p + 1] = 'I';
        else if (const size_t q = n.find("_at_v("); q != std::string::npos) n[q + 4] = 'V';
        t.columns.push_back({"v(" + n + ")", "voltage", {tf.values[k]}});
    }
    return t;
}

OutputTable sensTable(const SimulationResponseDTO& r) {
    OutputTable t;
    t.plotName = "Sensitivity Analysis";
    const auto& sn = r.extended.sens;
    const size_t nf = sn.frequencies.size();
    t.complexData = nf > 0;
    if (nf) { t.scaleName = "frequency"; t.scale = sn.frequencies; }
    for (size_t k = 0; k < sn.names.size(); ++k) {
        OutputTable::Column c{"v(" + sn.names[k] + ")", "voltage", {}, nf > 0};
        if (nf == 0) c.values.push_back(sn.values[k]);
        for (size_t f = 0; f < nf; ++f) c.values.push_back({sn.values[k * nf + f], sn.imag[k * nf + f]});
        t.columns.push_back(c);
    }
    return t;
}

}  // namespace

static int runPdnSpxDeck(const std::string& path, std::ostream& out) {
    std::ifstream f(path);
    if (!f) { std::cerr << "treespice: cannot open SPX deck " << path << "\n"; return 1; }
    int n = 0;
    struct Edge { int a, b; double v; };
    std::vector<Edge> gEdges, cEdges, ecoEdges;
    SpxOptions opts;
    std::vector<SpxPwlWave> waves;
    std::vector<double> times;
    std::string line;
    int lineNo = 0;
    while (std::getline(f, line)) {
        ++lineNo;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream ls(line);
        std::string kw;
        if (!(ls >> kw)) continue;
        kw = lowerStr(kw);
        if (kw == "nodes") {
            if (!(ls >> n) || n <= 0) { std::cerr << "treespice: invalid nodes at line " << lineNo << "\n"; return 1; }
        } else if (kw == "g" || kw == "c" || kw == "eco") {
            Edge e{};
            if (!(ls >> e.a >> e.b >> e.v)) { std::cerr << "treespice: invalid edge at line " << lineNo << "\n"; return 1; }
            if (kw == "g") gEdges.push_back(e);
            else if (kw == "c") cEdges.push_back(e);
            else ecoEdges.push_back(e);
        } else if (kw == "port") {
            int p = -1;
            if (!(ls >> p) || p < 0) { std::cerr << "treespice: invalid port at line " << lineNo << "\n"; return 1; }
            opts.ports.push_back(p);
        } else if (kw == "poles") { ls >> opts.numPoles; }
        else if (kw == "freqs") { ls >> opts.numFreqs; }
        else if (kw == "fmin") { ls >> opts.fMinHz; }
        else if (kw == "fmax") { ls >> opts.fMaxHz; }
        else if (kw == "pwl") {
            SpxPwlWave w;
            if (!(ls >> w.portIdx)) { std::cerr << "treespice: invalid pwl at line " << lineNo << "\n"; return 1; }
            double t = 0.0, cur = 0.0;
            while (ls >> t >> cur) { w.times.push_back(t); w.currents.push_back(cur); }
            if (w.times.empty()) { std::cerr << "treespice: empty pwl at line " << lineNo << "\n"; return 1; }
            waves.push_back(std::move(w));
        } else if (kw == "times") {
            double t = 0.0;
            while (ls >> t) times.push_back(t);
        } else {
            std::cerr << "treespice: unknown SPX directive '" << kw << "' at line " << lineNo << "\n";
            return 1;
        }
    }
    if (n <= 0 || opts.ports.empty() || times.empty()) {
        std::cerr << "treespice: SPX deck requires nodes, port, and times\n";
        return 1;
    }
    MatrixConstructor mg, mc;
    mg.setDimensions(n, n);
    mc.setDimensions(n, n);
    auto stamp = [&](MatrixConstructor& mcOut, const Edge& e) {
        if (e.a >= n || e.b >= n || e.a < -1 || e.b < -1) return false;
        if (e.a >= 0) mcOut.add(e.a, e.a, e.v);
        if (e.b >= 0) mcOut.add(e.b, e.b, e.v);
        if (e.a >= 0 && e.b >= 0) { mcOut.add(e.a, e.b, -e.v); mcOut.add(e.b, e.a, -e.v); }
        return true;
    };
    for (const auto& e : gEdges) if (!stamp(mg, e)) { std::cerr << "treespice: G edge out of range\n"; return 1; }
    for (const auto& e : cEdges) if (!stamp(mc, e)) { std::cerr << "treespice: C edge out of range\n"; return 1; }
    SpxModel model;
    std::string err;
    if (!model.build(mg.createCsr(), mc.createCsr(), opts, &err)) {
        std::cerr << "treespice: SPX build failed: " << err << "\n";
        return 1;
    }
    for (const auto& e : ecoEdges) {
        if (!model.applyEcoConductance(e.a, e.b, e.v, &err)) {
            std::cerr << "treespice: SPX ECO failed: " << err << "\n";
            return 1;
        }
    }
    const SpxResult res = model.propagate(waves, times);
    if (!res.error.empty()) { std::cerr << "treespice: SPX propagate failed: " << res.error << "\n"; return 1; }
    out << "# maxDrop=" << res.maxDrop << " poles=" << model.poles().size() << " rank=" << model.basisRank() << "\n";
    out << "time";
    for (size_t p = 0; p < opts.ports.size(); ++p) out << ",v_n" << opts.ports[p];
    out << "\n";
    for (size_t i = 0; i < res.times.size(); ++i) {
        out << res.times[i];
        for (double v : res.voltages[i]) out << "," << v;
        out << "\n";
    }
    return 0;
}

static int runGmidDeck(const std::string& path, std::ostream& out) {
    std::ifstream f(path);
    if (!f) { std::cerr << "treespice: cannot open Gm/ID deck " << path << "\n"; return 1; }
    GmidTable lut;
    double wRef = 1e-6, lRef = 1e-6, targetGmid = 0.0, targetId = 0.0, targetGm = 0.0;
    bool useGm = false;
    std::string line;
    int lineNo = 0;
    while (std::getline(f, line)) {
        ++lineNo;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream ls(line);
        std::string kw;
        if (!(ls >> kw)) continue;
        kw = lowerStr(kw);
        if (kw == "w") ls >> wRef;
        else if (kw == "l") ls >> lRef;
        else if (kw == "target_gmid") ls >> targetGmid;
        else if (kw == "target_id") { ls >> targetId; useGm = false; }
        else if (kw == "target_gm") { ls >> targetGm; useGm = true; }
        else if (kw == "sample") {
            double vgs = 0, id = 0, gm = 0, gds = 0, cgg = 0;
            if (!(ls >> vgs >> id >> gm >> gds >> cgg)) {
                std::cerr << "treespice: invalid Gm/ID sample at line " << lineNo << "\n";
                return 1;
            }
            lut.addSample(vgs, id, gm, gds, cgg);
        } else {
            std::cerr << "treespice: unknown Gm/ID directive '" << kw << "' at line " << lineNo << "\n";
            return 1;
        }
    }
    lut.setGeometry(wRef, lRef);
    lut.finalize();
    const GmidSizeResult r = useGm ? lut.sizeForGm(targetGmid, targetGm) : lut.sizeForTarget(targetGmid, targetId);
    if (!r.valid) { std::cerr << "treespice: Gm/ID sizing failed: " << r.error << "\n"; return 1; }
    out << "width_m,length_m,vgs,gmid,av0,ft_hz,vstar\n"
        << r.widthM << "," << r.lengthM << "," << r.vgs << "," << r.gmid << ","
        << r.av0 << "," << r.ftHz << "," << r.vstar << "\n";
    return 0;
}

static int runEiDeck(const std::string& path, std::ostream& out) {
    std::ifstream f(path);
    if (!f) { std::cerr << "treespice: cannot open EI deck " << path << "\n"; return 1; }
    int n = 0, steps = 0;
    double h = 0.0;
    std::vector<double> J, x0, u;
    std::string line;
    int lineNo = 0;
    while (std::getline(f, line)) {
        ++lineNo;
        const size_t hash = line.find('#');
        if (hash != std::string::npos) line.resize(hash);
        std::istringstream ls(line);
        std::string kw;
        if (!(ls >> kw)) continue;
        kw = lowerStr(kw);
        if (kw == "n") {
            if (!(ls >> n) || n <= 0) { std::cerr << "treespice: invalid n at line " << lineNo << "\n"; return 1; }
            J.assign((size_t)n * n, 0.0);
            x0.assign((size_t)n, 0.0);
            u.assign((size_t)n, 0.0);
        } else if (kw == "j") {
            int r = -1, c = -1; double v = 0.0;
            if (!(ls >> r >> c >> v) || r < 0 || r >= n || c < 0 || c >= n) {
                std::cerr << "treespice: invalid j entry at line " << lineNo << "\n";
                return 1;
            }
            J[(size_t)r * n + c] = v;
        } else if (kw == "x0") {
            for (int i = 0; i < n; ++i) ls >> x0[i];
        } else if (kw == "u") {
            for (int i = 0; i < n; ++i) ls >> u[i];
        } else if (kw == "h") { ls >> h; }
        else if (kw == "steps") { ls >> steps; }
        else {
            std::cerr << "treespice: unknown EI directive '" << kw << "' at line " << lineNo << "\n";
            return 1;
        }
    }
    if (n <= 0 || !(h > 0.0) || steps <= 0) {
        std::cerr << "treespice: EI deck requires n > 0, h > 0, steps > 0\n";
        return 1;
    }
    const EiResult res = integrateExponentialConst(J, n, x0, u, h, steps);
    if (!res.ok) { std::cerr << "treespice: EI Padé(4,4) integration failed\n"; return 1; }
    out << "time";
    for (int i = 0; i < n; ++i) out << ",x" << i;
    out << "\n";
    for (size_t s = 0; s < res.states.size(); ++s) {
        out << (s * h);
        for (double v : res.states[s]) out << "," << v;
        out << "\n";
    }
    return 0;
}

int main(int argc, char** argv) {
    std::string netlistPath, logPath, rawPath, csvPath, vcdPath, spxPath, gmidPath, eiPath;
    bool ascii = false, cpu = false, draws = false, diag = false;
    double vcdThreshold = std::numeric_limits<double>::quiet_NaN();
    std::vector<Analysis> overrides;
    auto engine = ISimulationEngine::create();
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](int n) {  // the n arguments after option `a`
            if (i + n >= argc) usageError(a + " needs " + std::to_string(n) + " argument(s)");
            std::vector<std::string> v(argv + i + 1, argv + i + 1 + n);
            i += n;
            return v;
        };
        if (a == "-h" || a == "--help") { std::cout << kUsage; return 0; }
        else if (a == "-v" || a == "--version") { std::cout << engine->capabilities().engineVersionString << "\n"; return 0; }
        else if (a == "-b") {}
        else if (a == "-o") logPath = next(1)[0];
        else if (a == "-r") rawPath = next(1)[0];
        else if (a == "--csv") csvPath = next(1)[0];
        else if (a == "--vcd") vcdPath = next(1)[0];
        else if (a == "--vcd-threshold") vcdThreshold = number(next(1)[0]);
        else if (a == "--diag") diag = true;
        else if (a == "--pdn-spx") spxPath = next(1)[0];
        else if (a == "--gmid-lut") gmidPath = next(1)[0];
        else if (a == "--ei-sim") eiPath = next(1)[0];
        else if (a == "--ascii") ascii = true;
        else if (a == "--cpu") cpu = true;
        else if (a == "--draws") draws = true;
        else if (a == "--op") overrides.push_back({"op", {}});
        else if (a == "--tran") {
            const auto v = next(2);
            Analysis an{"tran", {}};
            an.req.transient.stepSizeS = number(v[0]);
            an.req.transient.stopTimeS = number(v[1]);
            if (!(an.req.transient.stepSizeS > 0 && an.req.transient.stopTimeS > 0)) usageError("--tran needs STEP > 0 and STOP > 0");
            overrides.push_back(std::move(an));
        } else if (a == "--ac") {
            const auto v = next(4);
            Analysis an{"ac", {}};
            an.req.ac = {v[0], static_cast<int>(number(v[1])), number(v[2]), number(v[3])};
            if (an.req.ac.points <= 0) usageError("--ac needs N >= 1");
            overrides.push_back(std::move(an));
        } else if (a == "--dc") {
            const auto v = next(4);
            Analysis an{"dc", {}};
            an.req.dc = {v[0], number(v[1]), number(v[2]), number(v[3])};
            overrides.push_back(std::move(an));
        } else if (a.size() > 1 && a[0] == '-') usageError("unknown option " + a);
        else if (netlistPath.empty()) netlistPath = a;
        else usageError("more than one netlist: " + netlistPath + ", " + a);
    }

    if (!spxPath.empty() || !gmidPath.empty() || !eiPath.empty()) {
        std::ofstream logFile;
        if (!logPath.empty()) {
            logFile.open(logPath);
            if (!logFile) { std::cerr << "treespice: cannot write " << logPath << "\n"; return 1; }
        }
        std::ostream& modeOut = logPath.empty() ? std::cout : logFile;
        if (!spxPath.empty()) return runPdnSpxDeck(spxPath, modeOut);
        if (!gmidPath.empty()) return runGmidDeck(gmidPath, modeOut);
        return runEiDeck(eiPath, modeOut);
    }
    std::ostringstream src;
    if (netlistPath.empty()) src << std::cin.rdbuf();
    else {
        std::ifstream f(netlistPath);
        if (!f) { std::cerr << "treespice: cannot open " << netlistPath << "\n"; return 1; }
        src << f.rdbuf();
    }
    const std::string text = src.str();
    std::ofstream logFile;
    if (!logPath.empty()) {
        logFile.open(logPath);
        if (!logFile) { std::cerr << "treespice: cannot write " << logPath << "\n"; return 1; }
    }
    std::ostream& out = logPath.empty() ? std::cout : logFile;
    if (draws) {
        std::vector<std::string> names;
        acutesim::SPICEParser parser;
        parser.setDrawNames(&names);
        const auto parsed = parser.parse(text, netlistPath.find('/') == std::string::npos ? "" : netlistPath.substr(0, netlistPath.rfind('/')));
        if (!parsed.success) { std::cerr << "treespice: " << parsed.errorMessage << "\n"; return 1; }
        for (const auto& n : names) out << n << "\n";
        return 0;
    }
    std::vector<char> rawBuffer(1 << 20);  // (in a browser each write to a file is a call to another thread)
    std::ofstream rawFile;
    rawFile.rdbuf()->pubsetbuf(rawBuffer.data(), (std::streamsize)rawBuffer.size());
    if (!rawPath.empty()) {
        rawFile.open(rawPath, std::ios::binary);
        if (!rawFile) { std::cerr << "treespice: cannot write " << rawPath << "\n"; return 1; }
    }

    const auto decks = acutesim::SPICEParser::splitAlter(text);  // {text} when there is no .alter
    std::vector<Analysis> todo;
    for (size_t v = 0; v < decks.size(); ++v) {
        const std::string& deck = decks[v];
        std::vector<Analysis> one = overrides;
        if (one.empty()) {
            for (const auto& k : analysisCards(deck)) one.push_back({k, {}});
            if (one.empty()) one.push_back({"op", {}});  // ngspice would do nothing; an .op is the useful default
        }
        const size_t deckAnalyses = one.size();
        for (auto& an : one) {
            an.deck = deck;
            an.alter = static_cast<int>(v);
            an.deckAnalyses = deckAnalyses;
            todo.push_back(std::move(an));
        }
    }
    engine->setPrecisionMode(cpu ? PrecisionMode::Native_F64 : PrecisionMode::Mixed);

    out << engine->capabilities().engineVersionString << "\nCircuit: " << title(text) << "\n\n";
    int status = 0;
    for (auto& an : todo) {
        const bool hasKeep = hasKeepCard(an.deck);
        an.req.source.payload = an.deck;
        an.req.dc.none = (an.kind == "op");  // beside a .dc (or with --op), still compute the operating point
        const size_t sep = netlistPath.find_last_of("/\\");
        an.req.source.baseDir = sep == std::string::npos ? "" : netlistPath.substr(0, sep);
        if (an.kind == "tran" && overrides.empty()) an.req.transient.stepSizeS = an.req.transient.stopTimeS = 0;  // the .tran card
        auto session = engine->createSession();
        EngineCallbacks cb;
        // -r of a .tran with every vector (no .save/.probe/.options savecurrents, nothing printed or measured from the points): the steps
        // stream to the raw file as they are accepted instead of staying in memory, as ngspice's batch mode writes it
        const bool stream = an.kind == "tran" && !rawPath.empty() && csvPath.empty() && vcdPath.empty() && !hasKeep;
        const std::string rowsPath = rawPath + ".rows";
        struct TempFileGuard {
            std::string path;
            bool active = false;
            ~TempFileGuard() { if (active && !path.empty()) std::remove(path.c_str()); }
        } rowsGuard{rowsPath, false};  // declared before streams so they close before unlinking
        std::ofstream rows;
        size_t streamed = 0, width = 0;
        std::function<void(const WaveformDataPoint&, unsigned long long)> sink;
        if (stream) {
            rowsGuard.active = true;
            rows.open(rowsPath, std::ios::binary);
            if (!rows) { std::cerr << "treespice: cannot write " << rowsPath << "\n"; return 1; }
            an.req.transient.keepPoints = false;
            sink = [&](const WaveformDataPoint& p, unsigned long long) {
                width = 1 + p.nodeVoltages.size() + p.branchCurrents.size();
                rows.write(reinterpret_cast<const char*>(&p.timeS), sizeof(double));
                rows.write(reinterpret_cast<const char*>(p.nodeVoltages.data()), (std::streamsize)(p.nodeVoltages.size() * sizeof(double)));
                rows.write(reinterpret_cast<const char*>(p.branchCurrents.data()), (std::streamsize)(p.branchCurrents.size() * sizeof(double)));
                ++streamed;
            };
        }
        const auto t0 = std::chrono::steady_clock::now();
        SimulationResponseDTO r = an.kind == "tran" ? session->runTransient(an.req, cb, sink)
                                : an.kind == "ac"   ? session->runAC(an.req, cb)
                                : an.kind == "noise" ? session->runNoise(an.req, cb)
                                : an.kind == "sens" ? session->runSens(an.req, cb)
                                : an.kind == "tf"   ? session->runTF(an.req, cb)
                                : an.kind == "xf"   ? session->runXF(an.req, cb)
                                : an.kind == "disto" ? session->runDisto(an.req, cb)
                                : an.kind == "hbnoise" ? session->runHbnoise(an.req, cb)
                                : an.kind == "dcmatch" ? session->runDcMatch(an.req, cb)
                                : an.kind == "envlp" ? session->runEnvlp(an.req, cb)
                                : an.kind == "stb"  ? session->runStb(an.req, cb)
                                : an.kind == "sp"   ? session->runSp(an.req, cb)
                                : an.kind == "pss"  ? session->runPss(an.req, cb)
                                : an.kind == "pac"  ? session->runPac(an.req, cb)
                                : an.kind == "pnoise" ? session->runPnoise(an.req, cb)
                                : an.kind == "hb"   ? session->runHb(an.req, cb)
                                : an.kind == "pz"   ? session->runPoleZero(an.req, cb)
                                                    : session->runDC(an.req, cb);
        const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (stream) rows.close();
        if (!r.converged) {
            std::cerr << "treespice: ." << an.kind << " failed: " << r.errorDetail << "\n"
                      << formatDiagnostics(r, an.kind);
            status = 1;
            continue;
        }
        std::string suffix;
        if (an.alter > 0) suffix = "alter" + std::to_string(an.alter);
        if (an.deckAnalyses > 1) { if (!suffix.empty()) suffix += "_"; suffix += an.kind; }
        const bool multipleRuns = todo.size() > 1 || decks.size() > 1;
        const std::string anCsvPath = csvPath.empty() ? "" : (suffix.empty() ? csvPath : derivedPath(csvPath, suffix));
        const std::string anVcdPath = vcdPath.empty() ? "" : (suffix.empty() ? vcdPath : derivedPath(vcdPath, suffix));
        auto emitVcd = [&](const OutputTable& t, const std::string& dest) {
            if (t.complexData) {
                throw std::runtime_error("VCD output does not support complex frequency-domain data (use -r or --csv)");
            }
            if (!t.scaleName.empty() && t.scaleName != "time") {
                std::cerr << "treespice: note: ." << an.kind << " scale '" << t.scaleName
                          << "' is not time; writing VCD sample indices at 1s ticks\n";
            }
            VcdOptions vopts;
            vopts.threshold = vcdThreshold;
            vopts.version = "treespice " + engine->capabilities().engineVersionString;
            std::vector<VcdDigitalEvent> devents;
            devents.reserve(r.digitalEvents.size());
            for (const auto& e : r.digitalEvents) devents.push_back({e.t, e.node, e.value});
            std::ofstream vf(dest);
            if (!vf) throw std::runtime_error("cannot write " + dest);
            writeVcd(vf, t, r.digitalNodes, devents, vopts);
        };
        try {
            if (stream) {  // the streamed rows as writeRaw(selectOutputs(r, {})) would write them: named nodes, then branches
                OutputTable t;
                t.plotName = "Transient Analysis";
                t.scaleName = "time";
                std::vector<size_t> cols;
                for (size_t i = 0; i < r.nodeNames.size(); ++i)
                    if (!r.nodeNames[i].empty()) { t.columns.push_back({"v(" + r.nodeNames[i] + ")", "voltage", {}, false}); cols.push_back(1 + i); }
                for (size_t i = 0; i < r.branchNames.size(); ++i) {
                    t.columns.push_back({"i(" + r.branchNames[i] + ")", "current", {}, false});
                    cols.push_back(1 + r.nodeNames.size() + i);
                }
                writeRawHeader(rawFile, t, streamed, title(text), ascii);
                if (streamed > 0 && width > 0) {
                    std::ifstream in(rowsPath, std::ios::binary);
                    std::vector<double> buf(width);
                    std::vector<std::complex<double>> row;
                    for (size_t k = 0; k < streamed && in.read(reinterpret_cast<char*>(buf.data()), (std::streamsize)(width * sizeof(double))); ++k) {
                        row.assign(1, buf[0]);
                        for (size_t c : cols) row.push_back(c < width ? buf[c] : 0.0);
                        writeRawRow(rawFile, k, row, false, ascii);
                    }
                }
                out << ".tran: " << streamed << " points streamed to " << rawPath << "\n";
            } else if (an.kind == "stb") {
                out << stbMargins(r);
                const OutputTable t = stbTable(r);
                if (!rawPath.empty()) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, {t}, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(t, anVcdPath);
            } else if (an.kind == "sp") {
                out << ".sp: " << r.extended.sp.ports << (r.extended.sp.ports == 1 ? " port, " : " ports, ") << r.extended.sp.frequencies.size() << " frequencies\n";
                const OutputTable t = spTable(r);
                if (!rawPath.empty()) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, {t}, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(t, anVcdPath);
            } else if (an.kind == "pss") {
                const auto& p = r.extended.pss;
                out << "PSS converged in " << p.iterations << " Newton iterations (x(T) - x(0) at " << p.residual
                    << " of its tolerance); fundamental = " << p.fundamental << " Hz, the period from t = " << p.t0 << " s\n";
                const auto tables = pssTables(r);
                if (!rawPath.empty())
                    for (const auto& t : tables) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, tables, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(tables[0], anVcdPath);
            } else if (an.kind == "hb") {
                const auto& h = r.extended.hb;
                out << "HB converged in " << h.iterations << " Newton iterations; " << h.frequencies.size() << " frequencies from 0 to "
                    << h.frequencies.back() << " Hz\n";
                const auto tables = hbTables(r);
                if (!rawPath.empty())
                    for (const auto& t : tables) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, tables, out, an.kind);
                if (!anVcdPath.empty()) {
                    if (tables.size() > 1) emitVcd(tables[1], anVcdPath);
                    else throw std::runtime_error("VCD output of multi-tone .hb requires a time-domain table");
                }
            } else if (an.kind == "pac" || an.kind == "pnoise") {
                const double f0 = an.kind == "pac" ? r.extended.pac.fundamental : r.extended.pnoise.fundamental;
                out << "." << an.kind << " about the PSS at fundamental = " << f0 << " Hz\n";
                const auto tables = periodicTables(r);
                if (!rawPath.empty())
                    for (const auto& t : tables) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, tables, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(tables[0], anVcdPath);
            } else if (an.kind == "tf") {
                const OutputTable t = tfTable(r);
                if (!rawPath.empty()) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, {t}, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(t, anVcdPath);
                printTF(out, r);
            } else if (an.kind == "xf") {
                const auto& x = r.extended.xf;
                out << ".xf: " << x.sources.size() << (x.sources.size() == 1 ? " source, " : " sources, ")
                    << x.frequencies.size() << " frequencies to " << x.output << "\n";
                const OutputTable t = xfTable(r);
                if (!rawPath.empty()) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, {t}, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(t, anVcdPath);
            } else if (an.kind == "disto") {
                const auto& d = r.extended.disto;
                out << ".disto: " << d.frequencies.size() << " frequencies"
                    << (d.f2OverF1 > 0.0 ? (" (f2/f1=" + std::to_string(d.f2OverF1) + ")") : "") << "\n";
                const OutputTable t = distoTable(r);
                if (!rawPath.empty()) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, {t}, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(t, anVcdPath);
            } else if (an.kind == "hbnoise") {
                const auto& p = r.extended.hbnoise;
                out << ".hbnoise about HB fundamental = " << p.fundamental << " Hz (" << p.frequencies.size() << " pts)\n";
                const OutputTable t = hbnoiseTable(r);
                if (!rawPath.empty()) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, {t}, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(t, anVcdPath);
            } else if (an.kind == "dcmatch") {
                const auto& dm = r.extended.dcmatch;
                out << ".dcmatch " << dm.output << ": sigma_total = " << dm.totalSigma
                    << " (relative sigma=" << dm.sigmaFraction << ", " << dm.names.size() << " contributors)\n";
                for (size_t i = 0; i < std::min<size_t>(10, dm.names.size()); ++i)
                    out << "  " << dm.names[i] << ": sigma=" << dm.contributions[i] << " (" << dm.variancePercent[i] << "%)\n";
                const OutputTable t = dcmatchTable(r);
                if (!rawPath.empty()) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, {t}, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(t, anVcdPath);
            } else if (an.kind == "envlp") {
                const auto& ev = r.extended.envlp;
                out << ".envlp: carrier = " << ev.carrierHz << " Hz, " << ev.harmonics << " harmonics, "
                    << ev.times.size() << " envelope steps\n";
                const OutputTable t = envlpTable(r);
                if (!rawPath.empty()) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, {t}, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(t, anVcdPath);
            } else if (an.kind == "sens") {
                const OutputTable t = sensTable(r);
                if (!rawPath.empty()) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, {t}, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(t, anVcdPath);
                printSens(out, r);
            } else if (an.kind == "pz") {
                const OutputTable t = pzTable(r);
                if (!rawPath.empty()) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, {t}, out, an.kind);
                if (!anVcdPath.empty()) throw std::runtime_error("VCD output of .pz is not supported yet");
                printPZ(out, r);
            } else if (an.kind == "noise") {
                const auto tables = noiseTables(r, text);
                if (!rawPath.empty())
                    for (const auto& t : tables) writeRaw(rawFile, t, title(text), ascii);
                if (!anCsvPath.empty()) writeCsvTables(anCsvPath, tables, out, an.kind);
                if (!anVcdPath.empty()) emitVcd(tables[0], anVcdPath);
                printNoise(out, r);
            } else {
                const auto prints = requestedSpecs(r, 'p');
                const auto saves = requestedSpecs(r, 's');
                if (!rawPath.empty() && !r.stepped) writeRaw(rawFile, selectOutputs(r, saves), title(text), ascii);  // ngspice: one plot, the inner sweep repeating
                if (!rawPath.empty()) writeDeviceTables(rawFile, r, title(text), ascii);
                if (!anCsvPath.empty()) {
                    writeCsvTables(anCsvPath, {withOuterColumns(r, saves)}, out, an.kind);
                    if (multipleRuns) out << "." << an.kind << ": wrote " << anCsvPath << "\n";
                }
                const auto parts = splitByOuter(r);
                if (!anVcdPath.empty()) {
                    if (r.stepped && parts.size() > 1) {
                        for (size_t k = 0; k < parts.size(); ++k) {
                            const std::string dest = k == 0 ? anVcdPath : derivedPath(anVcdPath, "step" + std::to_string(k));
                            emitVcd(selectOutputs(parts[k], saves), dest);
                            if (k > 0) out << "." << an.kind << ": wrote " << dest << "\n";
                        }
                    } else {
                        emitVcd(selectOutputs(r, saves), anVcdPath);
                    }
                    if (multipleRuns) out << "." << an.kind << ": wrote " << anVcdPath << "\n";
                }
                int step = 0;
                for (const auto& part : parts) {  // a nested .dc / .temp / .step list: one table per outer value
                    if (!rawPath.empty() && r.stepped) writeRaw(rawFile, selectOutputs(part, saves), title(text), ascii);  // one plot per step
                    if (!part.waveformPoints.empty() && !part.waveformPoints[0].outer.empty()) {
                        out << "Sweep:";
                        for (size_t i = 0; i < r.outerNames.size(); ++i) out << " " << r.outerNames[i] << "=" << part.waveformPoints[0].outer[i];
                        out << "\n";
                    }
                    if (!prints.empty()) writeTable(out, selectOutputs(part, prints), title(text));
                    else if (part.scaleName.empty()) {
                        printOp(out, part);
                        if (rawPath.empty()) printDeviceTables(out, r);
                    }
                    else if (rawPath.empty() && anCsvPath.empty() && anVcdPath.empty() && r.measures.empty())
                        out << "." << an.kind << ": " << part.waveformPoints.size() << " points; add a .print card or -r/--csv/--vcd FILE to see them\n";
                    writeMeasures(out, r, step++);
                }
            }
        } catch (const std::exception& e) {
            std::cerr << "treespice: ." << an.kind << " output: " << e.what() << "\n";
            status = 1;
        }
        if (diag) out << formatDiagnostics(r, an.kind);
        out << "." << an.kind << " analysis time (seconds) = " << secs << (r.backend.empty() ? "" : ", backend: " + r.backend) << "\n\n";
    }
    return status;
}
