// Output selection and formatting (see engine_api/output.h).
#include "engine_api/output.h"
#include "netlist/numparam.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <ctime>
#include <functional>
#include <map>
#include <ostream>
#include <regex>
#include <set>
#include <sstream>
#include <stdexcept>

namespace acutesim {
using compute::orchestration::AnalysisTypeDTO;
using compute::orchestration::SimulationResponseDTO;
using cplx = std::complex<double>;

namespace {

std::string lower(std::string s) {
    for (auto& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
std::string squeeze(std::string s) {
    s.erase(std::remove_if(s.begin(), s.end(), [](unsigned char c) { return std::isspace(c); }), s.end());
    return s;
}

// A raw file's type for a device's value, by what its first letter means in every model's list (ngspice's types)
const char* deviceType(const std::string& v) {
    switch (v[0]) {
        case 'v': return "voltage";
        case 'i': return "current";
        case 'g': return "admittance";
        case 'c': return v == "current" ? "current" : "capacitance";
        case 'q': return "charge";
        default: return "notype";
    }
}

// One expression, evaluated at every point of the response.
class Selector {
public:
    explicit Selector(const SimulationResponseDTO& r) : r_(r), ac_(r.analysisType == AnalysisTypeDTO::AC) {
        for (size_t i = 0; i < r.nodeNames.size(); ++i) if (!r.nodeNames[i].empty()) node_.emplace(r.nodeNames[i], i);
        for (size_t i = 0; i < r.branchNames.size(); ++i) branch_.emplace(r.branchNames[i], i);
        for (size_t i = 0; i < r.deviceNames.size(); ++i) device_.emplace(r.deviceNames[i], i);
    }

    OutputTable::Column column(const std::string& spec) const {
        OutputTable::Column c;
        c.name = lower(squeeze(spec));
        static const std::regex wrapPrefix(R"(^(db|mag|ph|phase|real|imag|vdb|vm|vp|vr|vi|idb|im|ip|ir|ii)\()");
        std::smatch m;
        std::string fn, inner = c.name;
        if (std::regex_search(c.name, m, wrapPrefix) && m.position() == 0) {
            // Only unwrap when the matching ')' closes at the very end (avoids greedy match on mag(v(1))+mag(v(2))).
            const size_t openEnd = static_cast<size_t>(m.length());
            int depth = 1;
            size_t pos = openEnd;
            while (pos < c.name.size() && depth > 0) {
                if (c.name[pos] == '(') ++depth;
                else if (c.name[pos] == ')') --depth;
                if (depth > 0) ++pos;
            }
            if (depth == 0 && pos == c.name.size() - 1) {
                fn = m[1];
                inner = c.name.substr(openEnd, pos - openEnd);
                if (fn[0] == 'v' || fn == "idb" || fn == "im" || fn == "ip" || fn == "ir" || fn == "ii") {  // vdb(out) = db(v(out))
                    inner = (fn[0] == 'v' ? "v(" : "i(") + inner + ")";
                    fn = fn == "vdb" || fn == "idb" ? "db" : fn == "vm" || fn == "im" ? "mag" : fn == "vp" || fn == "ip" ? "ph"
                       : fn == "vr" || fn == "ir" ? "real" : "imag";
                }
            }
        }
        const numparam::Expr e = numparam::parse(inner, [](const std::string&, double&) { return false; });
        std::vector<std::function<cplx(size_t)>> refs;
        for (const auto& s : e.refs) refs.push_back(ref(s));
        c.isComplex = ac_ && fn.empty();
        c.type = fn.empty() && e.n[e.root].op == numparam::Expr::Ref ? (e.refs[0].kind == 'I' ? "current" : e.refs[0].kind == 'D' ? deviceType(e.refs[0].b) : "voltage") : "notype";
        for (size_t k = 0; k < r_.waveformPoints.size(); ++k) {
            const cplx v = ac_ ? complexEval(e, refs, k, e.root) : cplx(realEval(e, refs, k), 0.0);
            c.values.push_back(apply(fn, v));
        }
        return c;
    }

private:
    const SimulationResponseDTO& r_;
    bool ac_;
    std::map<std::string, size_t> node_, branch_, device_;

    static cplx apply(const std::string& fn, cplx v) {
        if (fn.empty()) return v;
        if (fn == "db") return 20.0 * std::log10(std::abs(v));
        if (fn == "mag") return std::abs(v);
        if (fn == "ph" || fn == "phase") return std::arg(v);  // radians, as ngspice
        if (fn == "real") return v.real();
        return v.imag();
    }

    std::function<cplx(size_t)> ref(const numparam::Expr::Sym& s) const {
        auto at = [this](size_t k, size_t i, bool branchPart) {
            const auto& p = r_.waveformPoints[k];
            const auto& re = branchPart ? p.branchCurrents : p.nodeVoltages;
            const auto& im = branchPart ? p.branchCurrentsImag : p.nodeVoltagesImag;
            return cplx(i < re.size() ? re[i] : 0.0, i < im.size() ? im[i] : 0.0);
        };
        if (s.kind == 'D') {
            const auto it = device_.find("@" + s.a + "[" + s.b + "]");
            if (it == device_.end()) throw std::runtime_error("@" + s.a + "[" + s.b + "]: not among this analysis' device values");
            return [this, i = it->second](size_t k) { const auto& d = r_.waveformPoints[k].deviceValues; return cplx(i < d.size() ? d[i] : NAN, 0.0); };
        }
        if (s.kind == 'I') {
            const auto it = branch_.find(lower(s.a));
            if (it == branch_.end())
                throw std::runtime_error("i(" + lower(s.a) + "): only the current of a V, L, E, H or B voltage source is available "
                                         "(device terminal currents are not supported yet)");
            return [=](size_t k) { return at(k, it->second, true); };
        }
        auto node = [this](const std::string& n) -> long {  // -1: ground
            const std::string l = lower(n);
            if (l.empty() || l == "0" || l == "gnd") return -1;
            const auto it = node_.find(l);
            if (it == node_.end()) throw std::runtime_error("v(" + l + "): unknown node");
            return static_cast<long>(it->second);
        };
        const long a = node(s.a), b = node(s.b);
        return [=](size_t k) { return (a < 0 ? cplx() : at(k, a, false)) - (b < 0 ? cplx() : at(k, b, false)); };
    }

    struct Env {
        static constexpr bool strict = false;
        double t;
        const std::vector<double>& vals;
        double time() const { return t; }
        Dual<double> ref(int k) const { return Dual<double>(vals[k]); }
    };
    double realEval(const numparam::Expr& e, const std::vector<std::function<cplx(size_t)>>& refs, size_t k) const {
        std::vector<double> vals;
        for (const auto& f : refs) vals.push_back(f(k).real());
        Env env{r_.waveformPoints[k].timeS, vals};
        return numparam::Evaluator<Env>{e, env}(e.root).val;
    }

    // ponytail: .ac expressions are + - * / over constants and v()/i() only; functions of a complex
    // value (abs, exp, ...) are an error rather than a guess.
    cplx complexEval(const numparam::Expr& e, const std::vector<std::function<cplx(size_t)>>& refs, size_t k, int i) const {
        const auto& n = e.n[i];
        auto a = [&](size_t j) { return complexEval(e, refs, k, n.a[j]); };
        switch (n.op) {
            case numparam::Expr::Const: return n.c;
            case numparam::Expr::Ref: return refs[static_cast<size_t>(n.c)](k);
            case numparam::Expr::Neg: return -a(0);
            case numparam::Expr::Add: return a(0) + a(1);
            case numparam::Expr::Sub: return a(0) - a(1);
            case numparam::Expr::Mul: return a(0) * a(1);
            case numparam::Expr::Div: return a(0) / a(1);
            default: throw std::runtime_error("only + - * / over v() and i() are supported on .ac vectors");
        }
    }
};

void value(std::ostream& os, cplx v, bool complex_) {
    char b[80];
    if (complex_) std::snprintf(b, sizeof b, "%.15e,%.15e", v.real(), v.imag());
    else std::snprintf(b, sizeof b, "%.15e", v.real());
    os << b;
}

size_t tablePoints(const OutputTable& t) {
    if (!t.scaleName.empty()) return t.scale.size();
    return t.columns.empty() ? 0 : t.columns[0].values.size();
}

std::string formatDate(const std::optional<std::string>& date) {
    if (date.has_value()) return *date;
    char buf[64];
    const std::time_t now = std::time(nullptr);
    std::tm tmBuf{};
#if defined(_WIN32)
    localtime_s(&tmBuf, &now);
#else
    localtime_r(&now, &tmBuf);
#endif
    std::strftime(buf, sizeof buf, "%a %b %d %H:%M:%S  %Y", &tmBuf);
    return buf;
}

void writeCsvField(std::ostream& os, const std::string& s) {
    const bool needsQuote = s.find_first_of(",\"\r\n") != std::string::npos;
    if (!needsQuote) { os << s; return; }
    os << '"';
    for (char c : s) {
        if (c == '"') os << "\"\"";
        else os << c;
    }
    os << '"';
}

void writeCsvDouble(std::ostream& os, double v) {
    char b[48];
    if (v == 0.0) v = 0.0;  // normalize -0.0
    std::snprintf(b, sizeof b, "%.17g", v);
    os << b;
}

std::string vcdId(size_t idx) {
    // Bijective base-94 over printable ASCII '!' (33) .. '~' (126).
    std::string id;
    for (;;) {
        id.push_back(static_cast<char>('!' + (idx % 94)));
        if (idx < 94) break;
        idx = idx / 94 - 1;
    }
    return id;
}

std::string sanitizeVcdName(const std::string& raw, std::set<std::string>& used) {
    std::string s;
    s.reserve(raw.size() + 4);
    for (unsigned char c : raw) {
        if (std::isalnum(c) || c == '_' || c == '$') s.push_back(static_cast<char>(c));
        else if (!s.empty() && s.back() != '_') s.push_back('_');
    }
    while (!s.empty() && s.back() == '_') s.pop_back();
    if (s.empty() || std::isdigit(static_cast<unsigned char>(s[0]))) s = "n_" + s;
    std::string unique = s;
    for (int k = 2; used.count(unique); ++k) unique = s + "_" + std::to_string(k);
    used.insert(unique);
    return unique;
}

char vcdLogicChar(const std::string& s) {
    if (s.size() >= 2 && (s[1] == 'z' || s[1] == 'Z')) return 'z';
    if (s.empty()) return 'x';
    if (s[0] == '0') return '0';
    if (s[0] == '1') return '1';
    if (s[0] == 'z' || s[0] == 'Z') return 'z';
    return 'x';
}

char thresholdBit(double v, double thresh) {
    if (std::isnan(v)) return 'x';
    return v >= thresh ? '1' : '0';
}

bool sameReal(double a, double b) {
    if (std::isnan(a) && std::isnan(b)) return true;
    return a == b;
}

void writeVcdReal(std::ostream& os, double v, const std::string& id) {
    if (v == 0.0) v = 0.0;  // normalize -0.0
    char b[64];
    std::snprintf(b, sizeof b, "r%.16g ", v);
    os << b << id << "\n";
}

struct VcdTimescale {
    const char* text;
    double sec;
};

VcdTimescale chooseTimescale(double minDt, double maxT) {
    static constexpr std::array<VcdTimescale, 6> kUnits = {{
        {"1s", 1.0}, {"1ms", 1e-3}, {"1us", 1e-6}, {"1ns", 1e-9}, {"1ps", 1e-12}, {"1fs", 1e-15}
    }};
    if (!(minDt > 0.0) || !std::isfinite(minDt)) return kUnits[3];  // default 1ns
    size_t chosen = 0;
    for (size_t i = 0; i < kUnits.size(); ++i) {
        if (std::isfinite(maxT) && maxT / kUnits[i].sec > 1e15) break;
        chosen = i;
        if (minDt / kUnits[i].sec >= 100.0) break;
    }
    return kUnits[chosen];
}

uint64_t toTick(double t, double unitSec) {
    if (!std::isfinite(t) || t <= 0.0) return 0;
    const double scaled = t / unitSec;
    if (scaled >= static_cast<double>(std::numeric_limits<uint64_t>::max() / 2)) {
        return std::numeric_limits<uint64_t>::max() / 2;
    }
    return static_cast<uint64_t>(std::llround(scaled));
}

}  // namespace

std::string analysisName(const SimulationResponseDTO& r) {
    if (r.analysisType == AnalysisTypeDTO::TRANSIENT) return "tran";
    if (r.analysisType == AnalysisTypeDTO::AC) return "ac";
    return r.scaleName.empty() ? "op" : "dc";
}

OutputTable selectOutputs(const SimulationResponseDTO& r, const std::vector<std::string>& specs) {
    OutputTable t;
    const std::string an = analysisName(r);
    t.plotName = an == "tran" ? "Transient Analysis" : an == "ac" ? "AC Analysis" : an == "dc" ? "DC transfer characteristic"
                                                                                               : "Operating Point";
    t.scaleName = r.scaleName;
    t.complexData = an == "ac";
    for (const auto& p : r.waveformPoints) t.scale.push_back(p.timeS);
    // device values as they were asked for; @m1 alone is every value of m1
    std::vector<std::string> list, devices;
    bool all = specs.empty();
    for (const auto& s : specs) {
        const std::string l = lower(squeeze(s));
        all = all || l == "all";
        if (l[0] != '@') { list.push_back(s); continue; }
        size_t found = devices.size();
        if (l.find('[') == std::string::npos)
            for (const auto& n : r.deviceNames) if (n.rfind(l + "[", 0) == 0) devices.push_back(n);
        if (devices.size() == found) devices.push_back(s);
    }
    if (all) {
        list.clear();
        for (const auto& n : r.nodeNames) if (!n.empty()) list.push_back("v(" + n + ")");
        for (const auto& n : r.branchNames) list.push_back("i(" + n + ")");
    }
    for (const auto& s : devices) if (std::find(list.begin(), list.end(), s) == list.end()) list.push_back(s);
    const Selector sel(r);
    for (const auto& s : list) t.columns.push_back(sel.column(s));
    return t;
}

std::vector<SimulationResponseDTO> splitByOuter(const SimulationResponseDTO& r) {
    std::vector<SimulationResponseDTO> out;
    for (const auto& p : r.waveformPoints) {
        if (out.empty() || out.back().waveformPoints.back().outer != p.outer) {
            out.push_back(r);
            out.back().waveformPoints.clear();
        }
        out.back().waveformPoints.push_back(p);
    }
    if (out.empty()) out.push_back(r);
    return out;
}

std::vector<std::string> requestedSpecs(const SimulationResponseDTO& r, char kind) {
    std::vector<std::string> out;
    const std::string an = analysisName(r);
    for (const auto& q : r.outputRequests)
        if (q.kind == kind && (q.analysis.empty() || q.analysis == an)) out.insert(out.end(), q.specs.begin(), q.specs.end());
    return out;
}

void writeTable(std::ostream& os, const OutputTable& t, const std::string& title) {
    char b[96];
    const std::string rule(80, '-');
    os << "                                     " << title << "\n                                     " << t.plotName
       << "\n" << rule << "\nIndex   ";
    if (!t.scaleName.empty()) { std::snprintf(b, sizeof b, "%-16s", t.scaleName.c_str()); os << b; }
    for (const auto& c : t.columns) { std::snprintf(b, sizeof b, "%-16s", c.name.c_str()); os << b; }
    os << "\n" << rule << "\n";
    const size_t points = tablePoints(t);
    for (size_t k = 0; k < points; ++k) {
        os << k << "\t";
        if (!t.scaleName.empty()) { std::snprintf(b, sizeof b, "%.6e\t", t.scale[k]); os << b; }
        for (const auto& c : t.columns) {
            const cplx v = k < c.values.size() ? c.values[k] : cplx{};
            if (c.isComplex) std::snprintf(b, sizeof b, "%.6e,\t%.6e\t", v.real(), v.imag());
            else std::snprintf(b, sizeof b, "%.6e\t", v.real());
            os << b;
        }
        os << "\n";
    }
    os << "\n";
}

void writeCsv(std::ostream& os, const OutputTable& t) {
    bool first = true;
    auto sep = [&]() { if (!first) os << ','; first = false; };
    if (!t.scaleName.empty()) { sep(); writeCsvField(os, t.scaleName); }
    for (const auto& c : t.columns) {
        if (c.isComplex) {
            sep(); writeCsvField(os, c.name + "_re");
            sep(); writeCsvField(os, c.name + "_im");
        } else {
            sep(); writeCsvField(os, c.name);
        }
    }
    os << "\n";
    const size_t points = tablePoints(t);
    for (size_t k = 0; k < points; ++k) {
        first = true;
        if (!t.scaleName.empty()) { sep(); writeCsvDouble(os, t.scale[k]); }
        for (const auto& c : t.columns) {
            const cplx v = k < c.values.size() ? c.values[k] : cplx{};
            if (c.isComplex) {
                sep(); writeCsvDouble(os, v.real());
                sep(); writeCsvDouble(os, v.imag());
            } else {
                sep(); writeCsvDouble(os, v.real());
            }
        }
        os << "\n";
    }
}

void writeVcd(std::ostream& os, const OutputTable& t,
              const std::vector<std::string>& digitalNodes,
              const std::vector<VcdDigitalEvent>& digitalEvents,
              const VcdOptions& opts) {
    if (t.complexData) {
        throw std::runtime_error("VCD output does not support complex frequency-domain data (use -r or --csv)");
    }
    const bool useThreshold = std::isfinite(opts.threshold);
    const bool emitAnalog = opts.includeAnalog && !t.columns.empty();
    const bool emitXspice = opts.includeDigital && !digitalNodes.empty();
    const size_t points = tablePoints(t);
    const bool isTimeScale = t.scaleName == "time";

    // Determine timescale from positive time deltas across analog points and digital events.
    std::vector<VcdDigitalEvent> sortedEvents;
    if (emitXspice) {
        sortedEvents = digitalEvents;
        std::stable_sort(sortedEvents.begin(), sortedEvents.end(),
                         [](const VcdDigitalEvent& a, const VcdDigitalEvent& b) { return a.time < b.time; });
    }
    std::vector<double> allTimes;
    allTimes.reserve((isTimeScale ? points : 0) + sortedEvents.size());
    if (isTimeScale) {
        for (size_t k = 0; k < points; ++k) allTimes.push_back(t.scale[k]);
    }
    for (const auto& ev : sortedEvents) allTimes.push_back(ev.time);
    std::sort(allTimes.begin(), allTimes.end());
    double minDt = 0.0, maxT = 0.0;
    for (size_t i = 0; i < allTimes.size(); ++i) {
        if (std::isfinite(allTimes[i]) && allTimes[i] > maxT) maxT = allTimes[i];
        if (i > 0 && std::isfinite(allTimes[i]) && std::isfinite(allTimes[i - 1])) {
            const double dt = allTimes[i] - allTimes[i - 1];
            if (dt > 0.0 && (minDt == 0.0 || dt < minDt)) minDt = dt;
        }
    }
    const VcdTimescale ts = (!isTimeScale && !t.scaleName.empty() && sortedEvents.empty())
                                ? VcdTimescale{"1s", 1.0}
                                : chooseTimescale(minDt, maxT);

    // Header
    os << "$date\n  " << formatDate(opts.date) << "\n$end\n";
    os << "$version\n  " << opts.version << "\n$end\n";
    os << "$timescale " << ts.text << " $end\n";
    std::set<std::string> topUsed;
    const std::string rootScope = sanitizeVcdName(opts.scope.empty() ? "treespice" : opts.scope, topUsed);
    os << "$scope module " << rootScope << " $end\n";

    size_t nextId = 0;
    std::vector<std::string> analogIds;
    std::vector<std::string> threshIds;
    std::vector<size_t> threshCols;
    std::vector<std::string> xspiceIds;

    if (emitAnalog) {
        std::set<std::string> used;
        analogIds.reserve(t.columns.size());
        for (const auto& c : t.columns) {
            const std::string id = vcdId(nextId++);
            analogIds.push_back(id);
            os << "$var real 64 " << id << " " << sanitizeVcdName(c.name, used) << " $end\n";
        }
    }
    if (useThreshold && !t.columns.empty()) {
        std::set<std::string> used;
        bool opened = false;
        for (size_t i = 0; i < t.columns.size(); ++i) {
            if (t.columns[i].type == "current") continue;
            if (!opened) { os << "$scope module digital $end\n"; opened = true; }
            const std::string id = vcdId(nextId++);
            threshCols.push_back(i);
            threshIds.push_back(id);
            os << "$var wire 1 " << id << " " << sanitizeVcdName(t.columns[i].name, used) << " $end\n";
        }
        if (opened) os << "$upscope $end\n";
    }
    if (emitXspice) {
        std::set<std::string> used;
        os << "$scope module xspice $end\n";
        xspiceIds.reserve(digitalNodes.size());
        for (const auto& n : digitalNodes) {
            const std::string id = vcdId(nextId++);
            xspiceIds.push_back(id);
            os << "$var wire 1 " << id << " " << sanitizeVcdName(n, used) << " $end\n";
        }
        os << "$upscope $end\n";
    }

    os << "$upscope $end\n";
    os << "$enddefinitions $end\n";

    auto analogTick = [&](size_t k) -> uint64_t {
        if (isTimeScale) return toTick(t.scale[k], ts.sec);
        if (t.scaleName.empty()) return 0;
        return static_cast<uint64_t>(k);
    };

    // Track previous emitted values for change-only dumps.
    std::vector<double> prevReal(analogIds.size(), 0.0);
    std::vector<bool> hasPrevReal(analogIds.size(), false);
    std::vector<char> prevThresh(threshIds.size(), 'x');
    std::vector<char> xspiceState(xspiceIds.size(), 'x');
    std::vector<char> prevXspice(xspiceIds.size(), 'x');

    size_t aIdx = 0;
    size_t dIdx = 0;
    uint64_t prevTick = 0;

    // Initial $dumpvars at #0.
    os << "#0\n$dumpvars\n";
    if (points > 0 && analogTick(0) == 0) {
        for (size_t i = 0; i < analogIds.size(); ++i) {
            const double v = 0 < t.columns[i].values.size() ? t.columns[i].values[0].real() : 0.0;
            writeVcdReal(os, v, analogIds[i]);
            prevReal[i] = v;
            hasPrevReal[i] = true;
        }
        for (size_t j = 0; j < threshCols.size(); ++j) {
            const size_t ci = threshCols[j];
            const double v = 0 < t.columns[ci].values.size() ? t.columns[ci].values[0].real() : std::numeric_limits<double>::quiet_NaN();
            const char bit = thresholdBit(v, opts.threshold);
            os << bit << threshIds[j] << "\n";
            prevThresh[j] = bit;
        }
        aIdx = 1;
    } else {
        for (size_t j = 0; j < threshIds.size(); ++j) {
            os << 'x' << threshIds[j] << "\n";
            prevThresh[j] = 'x';
        }
    }
    while (dIdx < sortedEvents.size() && toTick(sortedEvents[dIdx].time, ts.sec) == 0) {
        const auto& ev = sortedEvents[dIdx++];
        if (ev.node >= 0 && static_cast<size_t>(ev.node) < xspiceState.size()) {
            xspiceState[static_cast<size_t>(ev.node)] = vcdLogicChar(ev.value);
        }
    }
    for (size_t i = 0; i < xspiceIds.size(); ++i) {
        os << xspiceState[i] << xspiceIds[i] << "\n";
        prevXspice[i] = xspiceState[i];
    }
    os << "$end\n";

    std::string tickBuf;
    while (aIdx < points || dIdx < sortedEvents.size()) {
        uint64_t nextTick = std::numeric_limits<uint64_t>::max();
        if (aIdx < points) nextTick = std::min(nextTick, std::max(prevTick, analogTick(aIdx)));
        if (dIdx < sortedEvents.size()) nextTick = std::min(nextTick, std::max(prevTick, toTick(sortedEvents[dIdx].time, ts.sec)));

        tickBuf.clear();
        std::ostringstream tsBuf;
        while (aIdx < points && std::max(prevTick, analogTick(aIdx)) == nextTick) {
            const size_t k = aIdx++;
            for (size_t i = 0; i < analogIds.size(); ++i) {
                const double v = k < t.columns[i].values.size() ? t.columns[i].values[k].real() : 0.0;
                if (!hasPrevReal[i] || !sameReal(v, prevReal[i])) {
                    writeVcdReal(tsBuf, v, analogIds[i]);
                    prevReal[i] = v;
                    hasPrevReal[i] = true;
                }
            }
            for (size_t j = 0; j < threshCols.size(); ++j) {
                const size_t ci = threshCols[j];
                const double v = k < t.columns[ci].values.size() ? t.columns[ci].values[k].real() : std::numeric_limits<double>::quiet_NaN();
                const char bit = thresholdBit(v, opts.threshold);
                if (bit != prevThresh[j]) {
                    tsBuf << bit << threshIds[j] << "\n";
                    prevThresh[j] = bit;
                }
            }
        }
        while (dIdx < sortedEvents.size() && std::max(prevTick, toTick(sortedEvents[dIdx].time, ts.sec)) == nextTick) {
            const auto& ev = sortedEvents[dIdx++];
            if (ev.node >= 0 && static_cast<size_t>(ev.node) < xspiceState.size()) {
                const size_t ni = static_cast<size_t>(ev.node);
                xspiceState[ni] = vcdLogicChar(ev.value);
            }
        }
        for (size_t i = 0; i < xspiceIds.size(); ++i) {
            if (xspiceState[i] != prevXspice[i]) {
                tsBuf << xspiceState[i] << xspiceIds[i] << "\n";
                prevXspice[i] = xspiceState[i];
            }
        }
        tickBuf = tsBuf.str();
        if (!tickBuf.empty()) {
            os << "#" << nextTick << "\n" << tickBuf;
            prevTick = nextTick;
        }
    }
}

std::string formatDiagnostics(const SimulationResponseDTO& r, const std::string& analysis) {
    const auto& c = r.convergence;
    const std::string& prov = r.solverProvenance;
    const bool hasStruct = !c.method.empty() || c.iterations > 0 || c.rankDeficient ||
                           c.gminSteppingUsed || c.sourceSteppingUsed || c.stagnationDetected ||
                           c.divergenceDetected || c.gminInjections > 0 || c.worstNodeIndex > 0;

    std::string method = c.method;
    bool gminStepping = c.gminSteppingUsed;
    bool sourceStepping = c.sourceSteppingUsed;
    bool stagnation = c.stagnationDetected;
    bool divergence = c.divergenceDetected;
    bool rankDeficient = c.rankDeficient;
    int singularRow = c.rankDeficientNode;
    std::string pivotStr;
    std::string failureStr;
    std::string gminAppliedStr;
    int gminInjections = c.gminInjections;

    std::smatch m;
    if (method.empty()) {
        static const std::regex reMethod(R"(using ([^.]+)\.)");
        if (std::regex_search(prov, m, reMethod)) method = m[1];
    }
    if (!gminStepping && (prov.find("GMIN stepping applied") != std::string::npos ||
                          r.errorDetail.find("gmin stepping") != std::string::npos)) {
        gminStepping = true;
    }
    if (!sourceStepping && (prov.find("Source stepping applied") != std::string::npos ||
                            r.errorDetail.find("source stepping") != std::string::npos)) {
        sourceStepping = true;
    }
    if (!stagnation && prov.find("Stagnation detected") != std::string::npos) stagnation = true;
    if (!divergence && prov.find("Divergence detected") != std::string::npos) divergence = true;
    {
        static const std::regex reFailure(R"(Failure: ([^.]+)\.)");
        if (std::regex_search(prov, m, reFailure)) failureStr = m[1];
    }
    if (!rankDeficient || singularRow < 0 || pivotStr.empty()) {
        static const std::regex reRank(R"(Rank deficiency at row (-?\d+) \(pivot=([^)]+)\)\.)");
        if (std::regex_search(prov, m, reRank)) {
            rankDeficient = true;
            if (singularRow < 0) singularRow = std::stoi(m[1].str());
            if (pivotStr.empty()) pivotStr = m[2].str();
        }
    }
    if (gminAppliedStr.empty() || gminInjections == 0) {
        static const std::regex reGmin(R"(GMIN=([^ ]+) applied to (\d+) nodes\.)");
        if (std::regex_search(prov, m, reGmin)) {
            if (gminAppliedStr.empty()) gminAppliedStr = m[1].str();
            if (gminInjections == 0) gminInjections = std::stoi(m[2].str());
        }
    }

    auto resolveRow = [&](int row) -> std::string {
        if (row < 0) return {};
        const size_t idx = static_cast<size_t>(row);
        if (idx < r.nodeNames.size()) {
            return r.nodeNames[idx].empty() ? ("unnamed_node_" + std::to_string(row)) : r.nodeNames[idx];
        }
        const size_t bIdx = idx - r.nodeNames.size();
        if (bIdx < r.branchNames.size()) return "i(" + r.branchNames[bIdx] + ")";
        return {};
    };

    const std::string an = analysis.empty() ? analysisName(r) : analysis;
    const int iters = (hasStruct && c.iterations > 0) ? c.iterations : r.iterations;
    const double resid = (hasStruct && c.maxResidual > 0.0) ? c.maxResidual : r.residual;

    std::ostringstream os;
    os.precision(6);
    os << "[diag] analysis=" << an << " converged=" << (r.converged ? 1 : 0);
    if (!r.backend.empty()) os << " backend=" << r.backend;
    os << " iterations=" << iters << " residual=" << resid;
    if (hasStruct && c.rmsResidual > 0.0) os << " rms_residual=" << c.rmsResidual;
    os << "\n";

    os << "[diag] method=" << (method.empty() ? "unknown" : method)
       << " gmin_stepping=" << (gminStepping ? 1 : 0)
       << " source_stepping=" << (sourceStepping ? 1 : 0) << "\n";

    if (!failureStr.empty() || stagnation || divergence) {
        os << "[diag]";
        if (!failureStr.empty()) os << " failure=" << failureStr;
        if (stagnation) os << " stagnation=1";
        if (divergence) os << " divergence=1";
        os << "\n";
    }
    if (rankDeficient) {
        os << "[diag] rank_deficient=1 singular_row=" << singularRow;
        const std::string name = resolveRow(singularRow);
        if (!name.empty()) os << " singular_node=" << name;
        if (!pivotStr.empty()) os << " pivot=" << pivotStr;
        else if (hasStruct) os << " pivot=" << c.smallestPivot;
        os << "\n";
    }
    if (hasStruct && c.worstNodeIndex > 0) {
        os << "[diag] worst_node_index=" << c.worstNodeIndex;
        const std::string wn = resolveRow(c.worstNodeIndex - 1);
        if (!wn.empty()) os << " worst_node=" << wn;
        os << " worst_voltage=" << c.worstNodeVoltage << "\n";
    }
    if (!gminAppliedStr.empty() || gminInjections > 0 || (hasStruct && c.gminApplied > 0.0)) {
        os << "[diag] gmin_applied=";
        if (!gminAppliedStr.empty()) os << gminAppliedStr;
        else os << c.gminApplied;
        os << " gmin_injections=" << gminInjections << "\n";
    }
    if (!r.errorDetail.empty()) os << "[diag] error=" << r.errorDetail << "\n";
    else if (!r.errorMessage.empty()) os << "[diag] error=" << r.errorMessage << "\n";
    if (!prov.empty()) {
        // simtrace.h prefixes provenance() with "Converged in " even on non-convergence.
        std::string cleaned = prov;
        if (!r.converged && cleaned.rfind("Converged in ", 0) == 0) {
            cleaned = "Stopped after " + cleaned.substr(13);
        }
        os << "[diag] provenance=" << cleaned << "\n";
    }
    return os.str();
}

void writeRawHeader(std::ostream& os, const OutputTable& t, size_t points, const std::string& title, bool ascii,
                    const std::optional<std::string>& date) {
    const bool scaled = !t.scaleName.empty();
    os << "Title: " << title << "\nDate: " << formatDate(date) << "\nCommand: treespice\nPlotname: " << t.plotName;
    for (const auto& o : t.options) os << "\nOption: " << o;
    os << "\nFlags: " << (t.complexData ? "complex" : "real") << "\nNo. Variables: " << t.columns.size() + scaled
       << "\nNo. Points: " << points << "\nVariables:\n";
    size_t idx = 0;
    if (scaled) {
        const bool freq = t.scaleName == "frequency";
        os << "\t" << idx++ << "\t" << t.scaleName << "\t" << (freq ? "frequency grid=3" : t.scaleName == "time" ? "time" : "voltage") << "\n";
    }
    for (const auto& c : t.columns) {  // ngspice writes a device's current as i(@m1[id]) and its voltage as v(@m1[vgs])
        const char* wrap = c.name[0] != '@' || c.name.back() != ']' ? "" : c.type == "current" ? "i(" : c.type == "voltage" ? "v(" : "";
        os << "\t" << idx++ << "\t" << wrap << c.name << (*wrap ? ")" : "") << "\t" << c.type << "\n";
    }
    os << (ascii ? "Values:\n" : "Binary:\n");
}

void writeRawRow(std::ostream& os, size_t k, const std::vector<cplx>& row, bool complexData, bool ascii) {
    if (ascii) {
        for (size_t j = 0; j < row.size(); ++j) {
            os << (j == 0 ? " " + std::to_string(k) : std::string()) << "\t";
            value(os, row[j], complexData);
            os << "\n";
        }
        os << "\n";
    } else {
        for (const cplx& v : row) {
            const double d[2] = {v.real(), v.imag()};
            os.write(reinterpret_cast<const char*>(d), static_cast<std::streamsize>(complexData ? 16 : 8));
        }
    }
}

void writeRaw(std::ostream& os, const OutputTable& t, const std::string& title, bool ascii,
              const std::optional<std::string>& date) {
    const size_t points = tablePoints(t);
    const bool scaled = !t.scaleName.empty();
    writeRawHeader(os, t, points, title, ascii, date);
    std::vector<cplx> row;
    std::ostringstream chunk;
    constexpr size_t kFlushBytes = 65536;
    for (size_t k = 0; k < points; ++k) {
        row.clear();
        if (scaled) row.push_back(t.scale[k]);
        for (const auto& c : t.columns) row.push_back(k < c.values.size() ? c.values[k] : cplx{});
        writeRawRow(chunk, k, row, t.complexData, ascii);
        if (static_cast<size_t>(chunk.tellp()) >= kFlushBytes) {
            const std::string s = chunk.str();
            os.write(s.data(), static_cast<std::streamsize>(s.size()));
            chunk.str("");
            chunk.clear();
        }
    }
    if (chunk.tellp() > 0) {
        const std::string s = chunk.str();
        os.write(s.data(), static_cast<std::streamsize>(s.size()));
    }
}

void writeDeviceTables(std::ostream& os, const SimulationResponseDTO& r, const std::string& title, bool ascii,
                       const std::optional<std::string>& date) {
    for (const auto& d : r.deviceTables) {
        OutputTable t;
        t.plotName = "Device Operating Points: " + d.kind + (d.own ? " (own)" : "");
        t.columns.push_back({"device", "notype", {}});
        for (const auto& c : d.columns) t.columns.push_back({c, deviceType(c), {}});
        for (size_t k = 0; k < d.devices.size(); ++k) t.options.push_back("device" + std::to_string(k) + " = " + d.devices[k]);
        writeRawHeader(os, t, d.devices.size(), title, ascii, date);
        std::vector<cplx> row;
        for (size_t k = 0; k < d.devices.size(); ++k) {
            row.assign(1, (double)k);
            for (size_t c = 0; c < d.columns.size(); ++c) row.push_back(d.values[k * d.columns.size() + c]);
            writeRawRow(os, k, row, false, ascii);
        }
    }
}

void printDeviceTables(std::ostream& os, const SimulationResponseDTO& r) {
    char b[96];
    for (const auto& d : r.deviceTables) {
        os << "\nDevice operating points: " << d.kind << (d.own ? " (own)" : "") << "\n";
        std::snprintf(b, sizeof b, "%-24s", "device");
        os << b;
        for (const auto& c : d.columns) { std::snprintf(b, sizeof b, " %12s", c.c_str()); os << b; }
        os << "\n";
        for (size_t k = 0; k < d.devices.size(); ++k) {
            std::snprintf(b, sizeof b, "%-24s", d.devices[k].c_str());
            os << b;
            for (size_t c = 0; c < d.columns.size(); ++c) { std::snprintf(b, sizeof b, " %12.5g", d.values[k * d.columns.size() + c]); os << b; }
            os << "\n";
        }
    }
}

}  // namespace acutesim
