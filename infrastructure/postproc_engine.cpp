#include "postproc_engine.h"
#include "engine_api/measure.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>

namespace acutesim::compute::postproc {

namespace {

constexpr double kPi = 3.14159265358979323846;

double quietNaN() { return std::numeric_limits<double>::quiet_NaN(); }

Operand makeError(const std::string& msg) {
    Operand r;
    r.type = OperandType::Scalar;
    r.scalarVal = quietNaN();
    r.complexVal = {quietNaN(), quietNaN()};
    r.valid = false;
    r.error = msg;
    return r;
}

double realPhase(double x) {
    if (std::isnan(x)) return quietNaN();
    return x < 0.0 ? kPi : 0.0;
}

}  // namespace

// ── String Helpers ────────────────────────────────────────────────────────────

static std::string trimStr(const std::string& s) {
    size_t start = s.find_first_not_of(" \t\r\n");
    if (start == std::string::npos) return {};
    size_t end = s.find_last_not_of(" \t\r\n");
    return s.substr(start, end - start + 1);
}

static bool strToDouble(const std::string& s, double& out) {
    if (s.empty()) return false;
    try {
        size_t pos = 0;
        out = std::stod(s, &pos);
        return pos == s.size(); // entire string consumed
    } catch (...) {
        return false;
    }
}

// ─────────────────────────────────────────────────────────────────────────────

PostProcEngine::PostProcEngine() {}

void PostProcEngine::setWaveforms(const std::unordered_map<std::string, Waveform>& waves) {
    waves_ = waves;
}

void PostProcEngine::setFamilies(const std::unordered_map<std::string, WaveFamily>& families) {
    families_ = families;
}

// ─── AST Parsing (Recursive Descent) ─────────────────────────────────────────
//   expr    := term (('+'|'-') term)*
//   term    := unary (('*'|'/') unary)*
//   unary   := '-' unary | primary
//   primary := number | "string" | name '(' expr {',' expr} ')' | '(' expr ')'
// v(...) / i(...) become Identifier nodes holding the canonical call text,
// which is the key waveforms are registered under (e.g. v("/out"), v(node1)).

namespace {
struct Parser {
    const std::string& s;
    size_t pos = 0;
    std::string error;

    void fail(const std::string& msg) {
        if (error.empty()) error = msg;
    }

    void ws() { while (pos < s.size() && std::isspace((unsigned char)s[pos])) ++pos; }
    bool eat(char c) { ws(); if (pos < s.size() && s[pos] == c) { ++pos; return true; } return false; }

    static std::shared_ptr<AstNode> make(AstNode::Type t, std::string v,
                                         std::vector<std::shared_ptr<AstNode>> kids = {}) {
        auto n = std::make_shared<AstNode>();
        n->type = t; n->value = std::move(v); n->children = std::move(kids);
        return n;
    }

    std::shared_ptr<AstNode> expr() {
        auto lhs = term();
        for (;;) {
            if (eat('+'))      lhs = make(AstNode::Operator, "+", {lhs, term()});
            else if (eat('-')) lhs = make(AstNode::Operator, "-", {lhs, term()});
            else return lhs;
        }
    }

    std::shared_ptr<AstNode> term() {
        auto lhs = unary();
        for (;;) {
            if (eat('*'))      lhs = make(AstNode::Operator, "*", {lhs, unary()});
            else if (eat('/')) lhs = make(AstNode::Operator, "/", {lhs, unary()});
            else return lhs;
        }
    }

    std::shared_ptr<AstNode> unary() {
        if (eat('-')) return make(AstNode::Operator, "*", {make(AstNode::Literal, "-1"), unary()});
        if (eat('+')) return unary();
        return primary();
    }

    std::shared_ptr<AstNode> primary() {
        ws();
        if (pos >= s.size()) {
            fail("unexpected end of expression");
            return make(AstNode::Literal, "");
        }
        if (eat('(')) {
            auto e = expr();
            if (!eat(')')) fail("unmatched '('");
            return e;
        }
        if (s[pos] == '"') {
            size_t close = s.find('"', pos + 1);
            if (close == std::string::npos) {
                fail("unterminated string literal");
                pos = s.size();
                return make(AstNode::Literal, "");
            }
            std::string str = s.substr(pos + 1, close - pos - 1);
            pos = close + 1;
            return make(AstNode::Literal, str);
        }
        if (std::isdigit((unsigned char)s[pos]) || s[pos] == '.') {
            const char* begin = s.c_str() + pos;
            char* stop = nullptr;
            std::strtod(begin, &stop);
            if (stop == begin) {
                fail("invalid numeric literal at position " + std::to_string(pos));
                ++pos;
                return make(AstNode::Literal, "");
            }
            size_t len = static_cast<size_t>(stop - begin);
            std::string num = s.substr(pos, len);
            pos += len;
            return make(AstNode::Literal, num);
        }
        size_t start = pos;
        while (pos < s.size() && (std::isalnum((unsigned char)s[pos]) || s[pos] == '_')) ++pos;
        std::string name = s.substr(start, pos - start);
        if (name.empty()) {
            fail(std::string("unexpected character '") + s[pos] + "' at position " + std::to_string(pos));
            ++pos;
            return make(AstNode::Literal, "");
        }
        if (!eat('(')) return make(AstNode::Identifier, name);

        if (name == "v" || name == "i") {
            size_t close = s.find(')', pos);
            if (close == std::string::npos) {
                fail("unterminated '" + name + "(' reference");
                pos = s.size();
                return make(AstNode::Literal, "");
            }
            std::string arg = trimStr(s.substr(pos, close - pos));
            pos = close + 1;
            if (arg.empty()) {
                fail("empty '" + name + "()' reference");
                return make(AstNode::Literal, "");
            }
            return make(AstNode::Identifier, name + "(" + arg + ")");
        }
        auto fn = make(AstNode::Function, name);
        if (!eat(')')) {
            do { fn->children.push_back(expr()); } while (eat(','));
            if (!eat(')')) fail("unterminated call to '" + name + "'");
        }
        return fn;
    }
};
} // namespace

Operand PostProcEngine::evaluate(const std::string& expr) {
    if (trimStr(expr).empty()) return makeError("empty expression");
    Parser p{expr};
    auto ast = p.expr();
    p.ws();
    if (!p.error.empty()) return makeError(p.error);
    if (p.pos != expr.size()) {
        return makeError("unexpected trailing token '" + expr.substr(p.pos) + "'");
    }
    return evaluate(ast);
}

Operand PostProcEngine::evaluate(const std::shared_ptr<AstNode>& node) {
    if (!node) return makeError("null AST node");

    if (node->type == AstNode::Literal) {
        double d = 0.0;
        if (!strToDouble(node->value, d)) {
            return makeError("invalid numeric literal '" + node->value + "'");
        }
        Operand res;
        res.type = OperandType::Scalar;
        res.scalarVal = d;
        return res;
    }
    if (node->type == AstNode::Identifier) {
        auto it = waves_.find(node->value);
        if (it == waves_.end()) {
            return makeError("unknown waveform '" + node->value + "'");
        }
        Operand res;
        res.type = OperandType::Waveform;
        res.wave = it->second;
        return res;
    }
    if (node->type == AstNode::Function) {
        std::vector<Operand> args;
        args.reserve(node->children.size());
        for (const auto& c : node->children) {
            Operand v = evaluate(c);
            if (!v.valid) return v;
            args.push_back(std::move(v));
        }
        return dispatchFunction(node->value, args);
    }
    if (node->type == AstNode::Operator) {
        if (node->children.size() != 2) {
            return makeError("operator '" + node->value + "' expects 2 operands");
        }
        Operand a = evaluate(node->children[0]);
        if (!a.valid) return a;
        Operand b = evaluate(node->children[1]);
        if (!b.valid) return b;
        return dispatchOperator(node->value, a, b);
    }

    return makeError("unknown AST node type");
}

// ─── Dispatch ────────────────────────────────────────────────────────────────

Operand PostProcEngine::dispatchFunction(const std::string& func, const std::vector<Operand>& args) {
    if (args.empty()) return makeError("function '" + func + "' requires at least 1 argument");
    for (const auto& a : args) {
        if (!a.valid) return a;
    }
    const auto& arg = args[0];

    Operand result;

    // Vectorized Math Dispatcher for real/complex -> real outputs
    auto applyRealOrComplex = [&](std::function<double(double)> realOp,
                                  std::function<double(const std::complex<double>&)> cplxOp) -> bool {
        if (arg.type == OperandType::Waveform) {
            result.type = OperandType::Waveform;
            if (arg.wave.isComplex && !arg.wave.complexValues.empty()) {
                result.wave.time = arg.wave.time;
                result.wave.unit = arg.wave.unit;
                result.wave.isComplex = false;
                result.wave.values.resize(arg.wave.complexValues.size());
                for (size_t i = 0; i < arg.wave.complexValues.size(); ++i) {
                    result.wave.values[i] = cplxOp(arg.wave.complexValues[i]);
                }
            } else {
                result.wave = mathFunc(arg.wave, realOp);
            }
            result.wave.name = func + "(" + arg.wave.name + ")";
            return true;
        }
        if (arg.type == OperandType::ComplexScalar) {
            result.type = OperandType::Scalar;
            result.scalarVal = cplxOp(arg.complexVal);
            return true;
        }
        if (arg.type == OperandType::Scalar) {
            result.type = OperandType::Scalar;
            result.scalarVal = realOp(arg.scalarVal);
            return true;
        }
        return false;
    };

    if (func == "dB20") {
        if (!applyRealOrComplex(
                [](double x) { return 20.0 * std::log10(std::abs(x) + 1e-12); },
                [](const std::complex<double>& z) { return 20.0 * std::log10(std::abs(z) + 1e-12); })) {
            return makeError("unsupported operand type for 'dB20'");
        }
        if (result.type == OperandType::Waveform) result.wave.unit = "dB";
        return result;
    }
    if (func == "mag") {
        if (!applyRealOrComplex(
                [](double x) { return std::abs(x); },
                [](const std::complex<double>& z) { return std::abs(z); })) {
            return makeError("unsupported operand type for 'mag'");
        }
        return result;
    }
    if (func == "phase") {
        // Radians [-pi, pi], matching output.cpp ph()/phase() and ngspice.
        if (!applyRealOrComplex(
                realPhase,
                [](const std::complex<double>& z) { return std::arg(z); })) {
            return makeError("unsupported operand type for 'phase'");
        }
        if (result.type == OperandType::Waveform) result.wave.unit = "rad";
        return result;
    }
    if (func == "average") {
        if (arg.type != OperandType::Waveform) {
            return makeError("'average' requires a waveform argument");
        }
        if (arg.wave.isComplex && !arg.wave.complexValues.empty()) {
            std::complex<double> sum = 0.0;
            for (const auto& v : arg.wave.complexValues) sum += v;
            result.type = OperandType::ComplexScalar;
            result.complexVal = sum / static_cast<double>(arg.wave.complexValues.size());
            return result;
        }
        if (arg.wave.values.empty()) {
            return makeError("'average' called on empty waveform '" + arg.wave.name + "'");
        }
        result.type = OperandType::Scalar;
        double sum = 0.0;
        for (double v : arg.wave.values) sum += v;
        result.scalarVal = sum / static_cast<double>(arg.wave.values.size());
        return result;
    }
    if (func == "rms" || func == "integ" || func == "avg_t" ||
        func == "rise_time" || func == "fall_time" || func == "slew_rate" ||
        func == "duty_cycle" || func == "bandwidth" ||
        func == "overshoot" || func == "settling_time") {
        if (arg.type != OperandType::Waveform || arg.wave.isComplex) {
            return makeError("'" + func + "' requires a real waveform argument");
        }
        if (arg.wave.time.size() != arg.wave.values.size() || arg.wave.values.size() < 2) {
            return makeError("'" + func + "' requires at least 2 (x, y) samples");
        }
        result.type = OperandType::Scalar;
        if (func == "rms") {
            const auto m = acutesim::measure::rms(arg.wave.time, arg.wave.values);
            if (!m.ok) return makeError(m.error);
            result.scalarVal = m.value;
            return result;
        }
        if (func == "integ") {
            const auto m = acutesim::measure::integ(arg.wave.time, arg.wave.values);
            if (!m.ok) return makeError(m.error);
            result.scalarVal = m.value;
            return result;
        }
        if (func == "avg_t") {
            const auto m = acutesim::measure::avg(arg.wave.time, arg.wave.values);
            if (!m.ok) return makeError(m.error);
            result.scalarVal = m.value;
            return result;
        }
        if (func == "rise_time") {
            const auto m = acutesim::measure::riseTime(arg.wave.time, arg.wave.values);
            if (!m.ok) return makeError(m.error);
            result.scalarVal = m.value;
            return result;
        }
        if (func == "fall_time") {
            const auto m = acutesim::measure::fallTime(arg.wave.time, arg.wave.values);
            if (!m.ok) return makeError(m.error);
            result.scalarVal = m.value;
            return result;
        }
        if (func == "slew_rate") {
            const auto m = acutesim::measure::slewRate(arg.wave.time, arg.wave.values);
            if (!m.ok) return makeError(m.error);
            result.scalarVal = m.value;
            return result;
        }
        if (func == "duty_cycle") {
            const auto m = acutesim::measure::dutyCycle(arg.wave.time, arg.wave.values);
            if (!m.ok) return makeError(m.error);
            result.scalarVal = m.value;
            return result;
        }
        if (func == "bandwidth") {
            const auto b = acutesim::measure::bandwidth(arg.wave.time, arg.wave.values);
            if (!b.ok) return makeError(b.error);
            result.scalarVal = b.bandwidthHz;
            return result;
        }
        if (func == "overshoot") {
            const double initV = arg.wave.values.front();
            const double finalV = arg.wave.values.back();
            const auto m = acutesim::measure::overshoot(arg.wave.time, arg.wave.values, initV, finalV);
            if (!m.ok) return makeError(m.error);
            result.scalarVal = m.value;
            return result;
        }
        if (func == "settling_time") {
            const double finalV = arg.wave.values.back();
            const auto m = acutesim::measure::settlingTime(arg.wave.time, arg.wave.values, finalV);
            if (!m.ok) return makeError(m.error);
            result.scalarVal = m.value;
            return result;
        }
    }

    return makeError("unknown function '" + func + "'");
}

Operand PostProcEngine::dispatchOperator(const std::string& op, const Operand& a, const Operand& b) {
    if (!a.valid) return a;
    if (!b.valid) return b;
    if (a.type == OperandType::Family || b.type == OperandType::Family) {
        return makeError("operator '" + op + "' is not supported on wave families");
    }

    std::function<double(double, double)> rf;
    std::function<std::complex<double>(std::complex<double>, std::complex<double>)> cf;
    if (op == "+") {
        rf = [](double x, double y) { return x + y; };
        cf = [](std::complex<double> x, std::complex<double> y) { return x + y; };
    } else if (op == "-") {
        rf = [](double x, double y) { return x - y; };
        cf = [](std::complex<double> x, std::complex<double> y) { return x - y; };
    } else if (op == "*") {
        rf = [](double x, double y) { return x * y; };
        cf = [](std::complex<double> x, std::complex<double> y) { return x * y; };
    } else if (op == "/") {
        rf = [](double x, double y) { return x / y; };
        cf = [](std::complex<double> x, std::complex<double> y) { return x / y; };
    } else {
        return makeError("unknown operator '" + op + "'");
    }

    const bool wa = a.type == OperandType::Waveform;
    const bool wb = b.type == OperandType::Waveform;
    const bool ca = (a.type == OperandType::ComplexScalar) || (wa && a.wave.isComplex);
    const bool cb = (b.type == OperandType::ComplexScalar) || (wb && b.wave.isComplex);

    if (ca || cb) {
        auto cplxAt = [](const Operand& x, size_t i) -> std::complex<double> {
            if (x.type == OperandType::Waveform) {
                if (x.wave.isComplex) return i < x.wave.complexValues.size() ? x.wave.complexValues[i] : std::complex<double>{quietNaN(), quietNaN()};
                return i < x.wave.values.size() ? std::complex<double>{x.wave.values[i], 0.0} : std::complex<double>{quietNaN(), quietNaN()};
            }
            if (x.type == OperandType::ComplexScalar) return x.complexVal;
            return {x.scalarVal, 0.0};
        };
        auto waveLen = [](const Waveform& w) { return w.isComplex ? w.complexValues.size() : w.values.size(); };
        Operand r;
        if (wa || wb) {
            r.type = OperandType::Waveform;
            r.wave.isComplex = true;
            const size_t n = (wa && wb) ? std::min(waveLen(a.wave), waveLen(b.wave)) : waveLen(wa ? a.wave : b.wave);
            const Waveform& src = wa ? a.wave : b.wave;
            r.wave.time.assign(src.time.begin(), src.time.begin() + std::min(n, src.time.size()));
            r.wave.unit = src.unit;
            r.wave.complexValues.resize(n);
            for (size_t i = 0; i < n; ++i) r.wave.complexValues[i] = cf(cplxAt(a, i), cplxAt(b, i));
            r.wave.name = (wa ? a.wave.name : "scalar") + op + (wb ? b.wave.name : "scalar");
        } else {
            r.type = OperandType::ComplexScalar;
            r.complexVal = cf(cplxAt(a, 0), cplxAt(b, 0));
        }
        return r;
    }

    Operand r;
    if (wa && wb) {
        r.type = OperandType::Waveform;
        r.wave = mathOp(a.wave, b.wave, rf);
    } else if (wa || wb) {
        const Waveform& w = wa ? a.wave : b.wave;
        const double k = wa ? b.scalarVal : a.scalarVal;
        r.type = OperandType::Waveform;
        r.wave = wa ? mathFunc(w, [&](double x) { return rf(x, k); })
                    : mathFunc(w, [&](double x) { return rf(k, x); });
    } else {
        r.scalarVal = rf(a.scalarVal, b.scalarVal);
    }
    if (r.type == OperandType::Waveform)
        r.wave.name = (wa ? a.wave.name : std::to_string(a.scalarVal)) + op +
                      (wb ? b.wave.name : std::to_string(b.scalarVal));
    return r;
}

// ─── Vector Ops ──────────────────────────────────────────────────────────────

Waveform PostProcEngine::mathFunc(const Waveform& a, std::function<double(double)> op) {
    Waveform out;
    out.time = a.time; // Preserve time base
    out.unit = a.unit;
    out.values.resize(a.values.size());

    const double* src = a.values.data();
    double* dst = out.values.data();
    int N = static_cast<int>(a.values.size());

    for (int i = 0; i < N; ++i) {
        dst[i] = op(src[i]);
    }

    return out;
}

// ponytail: pointwise by index, assumes a shared time base; truncates to the
// shorter wave. Upgrade path: interpolate b onto a.time when the bases differ.
Waveform PostProcEngine::mathOp(const Waveform& a, const Waveform& b, std::function<double(double,double)> op) {
    Waveform out;
    const size_t n = std::min(a.values.size(), b.values.size());
    out.time.assign(a.time.begin(), a.time.begin() + std::min(n, a.time.size()));
    out.unit = a.unit;
    out.values.resize(n);
    for (size_t i = 0; i < n; ++i) out.values[i] = op(a.values[i], b.values[i]);
    return out;
}

} // namespace acutesim::compute::postproc
