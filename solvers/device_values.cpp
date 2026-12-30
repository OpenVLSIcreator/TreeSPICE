#include "device_values.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace acutesim { namespace devices {

namespace {

using std::array;
using std::string;
using D = Dual<double>;
using Sim = CircuitSim;

string lower(string s) {
    for (auto &c : s) c = (char)std::tolower((unsigned char)c);
    return s;
}

// A device's behaviour at a point, seen from its T terminals: voltages, static currents into it, dI/dV and dQ/dV with its internal
// nodes following (their currents kept at 0; the capacitances' first order in frequency)
struct Terminals {
    int T = 0;
    std::vector<double> v, i, G, C;  // G, C: T x T by row
    double g(int a, int b) const { return G[a * T + b]; }
    double c(int a, int b) const { return C[a * T + b]; }
};

// From an L-unknown system whose first T unknowns are the terminals. No solution for the internal ones (one that floats): G, C are NaN.
void reduce(int L, int T, const std::vector<double> &G, const std::vector<double> &C, Terminals &t) {
    const int I = L - T;
    // X = dVi/dVt from Gii X = -Git, and Y from Gii' Y = -Gti'
    auto solve = [&](bool transposed) {
        std::vector<double> A(I * I), R(I * T);
        for (int a = 0; a < I; ++a) {
            for (int b = 0; b < I; ++b) A[a * I + b] = transposed ? G[(T + b) * L + T + a] : G[(T + a) * L + T + b];
            for (int b = 0; b < T; ++b) R[a * T + b] = -(transposed ? G[b * L + T + a] : G[(T + a) * L + b]);
        }
        for (int k = 0; k < I; ++k) {
            int p = k;
            for (int a = k + 1; a < I; ++a) if (std::abs(A[a * I + k]) > std::abs(A[p * I + k])) p = a;
            if (!(std::abs(A[p * I + k]) > 0.0)) return std::vector<double>(I * T, NAN);
            for (int b = 0; b < I; ++b) std::swap(A[k * I + b], A[p * I + b]);
            for (int b = 0; b < T; ++b) std::swap(R[k * T + b], R[p * T + b]);
            for (int a = 0; a < I; ++a) {
                if (a == k || A[a * I + k] == 0.0) continue;
                const double m = A[a * I + k] / A[k * I + k];
                for (int b = k; b < I; ++b) A[a * I + b] -= m * A[k * I + b];
                for (int b = 0; b < T; ++b) R[a * T + b] -= m * R[k * T + b];
            }
        }
        for (int k = 0; k < I; ++k) for (int b = 0; b < T; ++b) R[k * T + b] /= A[k * I + k];
        return R;
    };
    const auto X = solve(false), Y = solve(true);
    t.T = T;
    t.G.assign(T * T, 0.0);
    t.C.assign(T * T, 0.0);
    for (int a = 0; a < T; ++a)
        for (int b = 0; b < T; ++b) {
            double g = G[a * L + b], c = C[a * L + b];
            for (int k = 0; k < I; ++k) {
                g += G[a * L + T + k] * X[k * T + b];
                c += C[a * L + T + k] * X[k * T + b] + Y[k * T + a] * C[(T + k) * L + b];
                for (int m = 0; m < I; ++m) c += Y[k * T + a] * C[(T + k) * L + T + m] * X[m * T + b];
            }
            t.G[a * T + b] = g;
            t.C[a * T + b] = c;
        }
}

// The common values of a transistor with a gate. Voltages and currents are the terminals' (times type, so a conducting p device reads as
// an n one); conductances and capacitances are those of the terminals that act as drain and source.
void gated(const Terminals &t, int d, int g, int s, int b, double type, double vth, double vdsat, Values &out) {
    const auto V = [&](int k) { return type * (t.v[k] - t.v[s]); };
    const bool rev = V(d) < 0;
    const int dd = rev ? s : d, ss = rev ? d : s;
    const auto cc = [&](int a, int k) { return a < 0 || k < 0 ? NAN : (a == k ? 1.0 : -1.0) * t.c(a, k); };
    out = {{"type", type}, {"rev", rev}, {"id", type * t.i[d]}, {"ig", type * t.i[g]}, {"is", type * t.i[s]}, {"ib", b < 0 ? NAN : type * t.i[b]},
           {"vgs", V(g)}, {"vds", V(d)}, {"vbs", b < 0 ? NAN : V(b)}, {"vth", vth}, {"vdsat", vdsat},
           {"gm", t.g(dd, g)}, {"gds", t.g(dd, dd)}, {"gmb", b < 0 ? NAN : t.g(dd, b)},
           {"cgg", cc(g, g)}, {"cgs", cc(g, ss)}, {"cgd", cc(g, dd)}, {"cgb", cc(g, b)}, {"cdd", cc(dd, dd)}, {"css", cc(ss, ss)}, {"cdb", cc(dd, b)}, {"csb", cc(ss, b)}};
}
void bipolar(const Terminals &t, int c, int b, int e, int s, double type, Values &out) {
    const auto V = [&](int p, int n) { return type * (t.v[p] - t.v[n]); };
    out = {{"type", type}, {"ic", type * t.i[c]}, {"ib", type * t.i[b]}, {"ie", type * t.i[e]}, {"is", s < 0 ? NAN : type * t.i[s]},
           {"vbe", V(b, e)}, {"vbc", V(b, c)}, {"vce", V(c, e)}, {"gm", t.g(c, b)}, {"go", t.g(c, c)}, {"gpi", t.g(b, b)}, {"gmu", -t.g(b, c)},
           {"cbb", t.c(b, b)}, {"cbe", -t.c(b, e)}, {"cbc", -t.c(b, c)}, {"ccc", t.c(c, c)}};
}

double at(const std::vector<double> &x, int n) { return n > 0 && n <= (int)x.size() ? x[n - 1] : 0.0; }

// ---- MOS levels 1, 2, 3 and 6

using Charge = BlockState::DeviceCharge;

Terminals mosTerminals(const Sim &sim, const Mos1Params<double> &p, const array<double, 4> &v) {
    Terminals t;
    t.v.assign(v.begin(), v.end());
    t.i.resize(4);
    t.T = 4;
    t.G.assign(16, 0.0);
    t.C.assign(16, 0.0);
    const double zero[5] = {};
    const auto op = mos1_charges(v[0], v[1], v[2], v[3], p, zero, zero, zero);
    for (int u = 0; u < 4; ++u) {
        array<D, 4> x;
        for (int k = 0; k < 4; ++k) x[k] = D(v[k], k == u ? 1.0 : 0.0);
        const auto I = sim.mosCurrents(x, p, nullptr, 0.0);
        for (int k = 0; k < 4; ++k) { t.i[k] = I[k].val; t.G[k * 4 + u] = I[k].grad; }
        const auto c = mos1_charges(x[0], x[1], x[2], x[3], p, op.v, zero, op.half);
        for (int k = 0; k < 5; ++k) {
            t.C[Sim::mosFrom[k] * 4 + u] += p.polarity * c.q[k].grad;
            t.C[Sim::mosTo[k] * 4 + u] -= p.polarity * c.q[k].grad;
        }
    }
    return t;
}

// ngspice's mos1ask: voltages, currents in the type domain; von and vdsat with the type's sign (levels 1 to 6 alike)
void mosOwn(const Sim &sim, const Mos1Params<double> &p, const array<double, 4> &v, const Charge *st, Values &out) {
    const double t = p.polarity, vgs = t * (v[1] - v[2]), vds = t * (v[0] - v[2]), vbs = t * (v[3] - v[2]), vbd = vbs - vds;
    const bool normal = vds >= 0.0;
    const DiodeParams<double> jd = {p.isat, 1.0, p.vt, 0.0, p.gmin}, js = {p.isats < 0.0 ? p.isat : p.isats, 1.0, p.vt, 0.0, p.gmin};
    const auto bd = diode_model_pair(vbd, jd), bs = diode_model_pair(vbs, js);
    // the channel's current into the acting drain, and its slopes there
    const auto channel = [&](int u) {
        array<D, 4> x;
        for (int k = 0; k < 4; ++k) x[k] = D(v[k], k == u ? t : 0.0);
        const D i = t * mos1_currents(x[0], x[1], x[2], x[3], p).d + diode_model_pair(t * (x[3] - x[0]), jd).first;
        return normal ? i.grad : -i.grad;
    };
    array<double, 4> I = sim.mosCurrents(v, p, nullptr, 0.0);
    double iq[5] = {};
    if (st) for (int k = 0; k < 5; ++k) { iq[k] = st->i[k]; I[Sim::mosFrom[k]] += t * iq[k]; I[Sim::mosTo[k]] -= t * iq[k]; }
    const auto [von, vdsat] = mos_von_vdsat(vgs, vgs - vds, vbs, vbd, p);
    const double zero[5] = {};
    const auto c = mos1_charges(v[0], v[1], v[2], v[3], p, zero, zero, zero);
    const auto junction = [&](double vj, double cz, double csw) {
        return (depletion_charge(D(vj, 1.0), cz, p.mj, p.pb, p.fc) + depletion_charge(D(vj, 1.0), csw, p.mjsw, p.pb, p.fc)).grad;
    };
    double power = 0.0;
    for (int k = 0; k < 4; ++k) power += v[k] * I[k];
    out = {{"id", t * I[0]}, {"is", t * I[2]}, {"ig", t * I[1]}, {"ib", t * I[3]}, {"ibd", bd.first + iq[3]}, {"ibs", bs.first + iq[4]},
           {"vgs", vgs}, {"vds", vds}, {"vbs", vbs}, {"vbd", vbd}, {"von", t * von}, {"vdsat", t * vdsat},
           {"gm", channel(1)}, {"gds", channel(normal ? 0 : 2)}, {"gmb", channel(3)}, {"gmbs", channel(3)}, {"gbd", bd.second}, {"gbs", bs.second},
           {"cbd", junction(vbd, p.czbd, p.czbdsw)}, {"cbs", junction(vbs, p.czbs, p.czbssw)},
           {"cgs", 2 * c.half[0] + p.cgso}, {"cgd", 2 * c.half[1] + p.cgdo}, {"cgb", 2 * c.half[2] + p.cgbo}, {"p", power}};
}

// ---- diode, BJT, JFET

// alias[k]: the terminal an internal node is when its resistance is absent, else k. order: terminals first, then what is left of the internal ones
struct Shape { int T, L; array<int, Sim::kJT> slot; };
Shape shape(const Sim::Junction &j) {
    Shape s{};
    array<int, Sim::kJT> alias;
    for (int k = 0; k < Sim::kJT; ++k) alias[k] = k;
    s.T = j.d ? 2 : j.f ? 3 : 4;
    if (j.d) alias[2] = j.d->card.rs > 0.0 ? 2 : 0;
    if (j.q) {
        const auto &c = j.q->card;
        alias[7] = c.rc > 0.0 ? 7 : 0;
        alias[4] = c.rco > 0.0 ? 4 : alias[7];
        alias[5] = c.rb > 0.0 ? 5 : 1;
        alias[6] = c.re > 0.0 ? 6 : 2;
    }
    s.L = s.T;
    s.slot.fill(-1);
    for (int k = 0; k < j.terms; ++k) {
        if (j.d && ((k == 3 && !j.d->card.qp()) || (k == 4 && !j.d->card.rswGiven) || k == 5)) continue;  // no such node; tj held
        if (alias[k] == k) s.slot[k] = k < s.T ? k : s.L++;
    }
    for (int k = 0; k < j.terms; ++k) if (s.slot[k] < 0 && alias[k] != k) s.slot[k] = s.slot[alias[k]];
    return s;
}

Terminals junctionTerminals(const Sim &sim, const Sim::Junction &j, const array<double, Sim::kJT> &v) {
    const Shape s = shape(j);
    const int L = s.L;
    std::vector<double> G(L * L, 0.0), C(L * L, 0.0), I(L, 0.0);
    const int *from = j.d ? Sim::diodeFrom : j.f ? Sim::jfetFrom : Sim::bjtFrom, *to = j.d ? Sim::diodeTo : j.f ? Sim::jfetTo : Sim::bjtTo;
    const double type = j.q ? (j.q->isNPN ? 1.0 : -1.0) : j.f ? Sim::jfetType(*j.f) : 1.0;
    for (int u = 0; u < L; ++u) {
        array<D, Sim::kJT> x;
        for (int k = 0; k < Sim::kJT; ++k) x[k] = D(v[k], s.slot[k] == u ? 1.0 : 0.0);
        const auto i = sim.junctionCurrents(j, x, 0.0);
        if (!u) for (int k = 0; k < j.terms; ++k) if (s.slot[k] >= 0) I[s.slot[k]] += i[k].val;
        for (int k = 0; k < j.terms; ++k) if (s.slot[k] >= 0) G[s.slot[k] * L + u] += i[k].grad;
        D vj[5], q[5];
        const int K = sim.junctionCharges(j, x, vj, q, nullptr, false);
        const auto put = [&](int k, double c) { if (k < j.terms && s.slot[k] >= 0) C[s.slot[k] * L + u] += c; };
        for (int k = 0; k < K; ++k) {
            const double c = (j.q && k == 3 ? j.subSign : 1.0) * type * q[k].grad;
            put(from[k], c);
            put(j.q && k == 3 ? j.sub : to[k], -c);
            if (j.d && k == 1 && j.d->card.qp()) { const double g = (1.0 - j.d->card.vp) / j.d->card.tt * q[k].grad; put(2, g); put(1, -g); }
        }
    }
    Terminals t;
    reduce(L, s.T, G, C, t);
    t.v.assign(v.begin(), v.begin() + s.T);
    t.i.assign(I.begin(), I.begin() + s.T);
    return t;
}

// ngspice's dioask, bjtask, jfetask. tran: the charges' currents of the last accepted step are part of the terminals'
void junctionOwn(const Sim &sim, const Sim::Junction &j, const array<double, Sim::kJT> &v, Values &out) {
    const Shape s = shape(j);
    array<double, Sim::kJT> I = sim.junctionCurrents(j, v, 0.0);
    double iq[5] = {};
    const double t = j.q ? (j.q->isNPN ? 1.0 : -1.0) : j.f ? Sim::jfetType(*j.f) : 1.0;
    if (j.st) {
        const int *from = j.d ? Sim::diodeFrom : j.f ? Sim::jfetFrom : Sim::bjtFrom, *to = j.d ? Sim::diodeTo : j.f ? Sim::jfetTo : Sim::bjtTo;
        for (int k = 0; k < 5; ++k) {
            iq[k] = j.st->i[k];
            if (iq[k] == 0.0) continue;
            const double q = (j.q && k == 3 ? j.subSign : 1.0) * t * iq[k];
            I[from[k]] += q;
            I[j.q && k == 3 ? j.sub : to[k]] -= q;
        }
    }
    const auto into = [&](int terminal) {  // an internal node without its resistance is the terminal
        double i = 0.0;
        for (int k = 0; k < j.terms; ++k) if (s.slot[k] == terminal) i += I[k];
        return i;
    };
    if (j.d) {
        const double vd = v[2] - v[1];
        const auto [i, q] = sim.withDiodeModel(*j.d, j.d->heat ? v[5] : 0.0, [&](const auto &p) { return diode_iq(D(vd, 1.0), p); });
        out = {{"vd", vd}, {"id", i.val + iq[0]}, {"gd", i.grad}, {"cd", q.grad}, {"charge", q.val}, {"p", (i.val + iq[0]) * (v[0] - v[1])}};
        return;
    }
    if (j.f) {
        const auto p = jfetModel(*j.f, sim.gmin_);
        const double vgs = t * (v[1] - v[2]), vgd = t * (v[1] - v[0]);
        const auto g = jfet_eval(D(vgs, 1.0), D(vgd, 1.0), p), ds = jfet_eval(D(vgs), D(vgd, -1.0), p);  // d/dvgs with vds held; d/dvds with vgs held
        const auto gs = jfet_eval(D(vgs, 1.0), D(vgd), p), gd = jfet_eval(D(vgs), D(vgd, 1.0), p);
        out = {{"vgs", vgs}, {"vgd", vgd}, {"ig", t * into(1)}, {"id", t * into(0)}, {"is", t * into(2)}, {"igd", gd.igd.val + iq[1]},
               {"gm", g.id.grad}, {"gds", ds.id.grad}, {"ggs", gs.igs.grad}, {"ggd", gd.igd.grad}, {"p", v[0] * into(0) + v[1] * into(1) + v[2] * into(2)}};
        return;
    }
    const auto p = bjtModel(*j.q, sim.gmin_);
    const double vbe = t * (v[5] - v[6]), vbc = t * (v[5] - v[4]), vbx = t * (v[1] - v[4]), vsub = t * j.subSign * (v[3] - v[j.sub]);
    const auto e = bjt_gp(D(vbe, 1.0), D(vbc), D(vbx), D(vsub), p), c = bjt_gp(D(vbe), D(vbc, 1.0), D(vbx), D(vsub), p),
               x = bjt_gp(D(vbe), D(vbc), D(vbx, 1.0), D(vsub), p), u = bjt_gp(D(vbe), D(vbc), D(vbx), D(vsub, 1.0), p);
    const double gpi = e.cb.grad, gmu = c.cb.grad, go = -c.cc.grad - gmu;  // cc = (forward - reverse)/qb - the base-collector junction's
    double rb = p.rb;
    if (p.varRb) rb = bjt_rbb<double, double>(e.qb.val, e.cb.val, p);
    double power = 0.0;
    for (int k = 0; k < 4; ++k) power += v[k] * into(k);
    out = {{"ic", into(0)}, {"ib", into(1)}, {"ie", into(2)}, {"is", into(3)}, {"vbe", vbe}, {"vbc", vbc}, {"gm", e.cc.grad - go}, {"gpi", gpi}, {"gmu", gmu},
           {"gx", rb > 0.0 ? 1.0 / rb : 0.0}, {"go", go}, {"cpi", e.q[0].grad}, {"cmu", c.q[1].grad}, {"cbx", x.q[2].grad}, {"csub", u.q[3].grad}, {"p", power}};
}

// ---- compiled models

struct Pins { int d = -1, g = -1, s = -1, b = -1, c = -1, e = -1; bool gated() const { return d >= 0 && g >= 0 && s >= 0; } bool bipolar() const { return c >= 0 && b >= 0 && e >= 0; } };
Pins pins(const osdi::Instance &in) {
    Pins p;
    for (int k = 0; k < (int)in.terminals(); ++k) {
        const string n = lower(in.terminalName(k));
        if (n == "d") p.d = k; else if (n == "g") p.g = k; else if (n == "s") p.s = k; else if (n == "b") p.b = k; else if (n == "c") p.c = k; else if (n == "e") p.e = k;
    }
    if (p.gated() && p.e >= 0) { if (p.b < 0) p.b = p.e; p.e = -1; }  // BSIM-CMG and BSIM-SOI call the substrate e
    return p;
}
// +1 an n device, -1 a p one, by the model's card (p: TYPE -1, or 0 as BSIM-CMG has it); unknown: +1, so its voltages and currents are as they are
double polarity(const osdi::Instance &in) {
    double v;
    return (in.param("type", v) || in.param("devtype", v)) && !(v > 0.0) ? -1.0 : 1.0;
}

struct Compiled {
    std::vector<int> n;
    osdi::Instance *in;
    const CircuitSim *sim;
    void eval(osdi::Eval &ev, std::vector<double> &op, std::vector<double> &v) const {
        v.resize(n.size());
        for (size_t k = 0; k < n.size(); ++k) v[k] = at(sim->solution(), n[k]);
        in->gmin = sim->gmin_;
        if (!in->operating(v.data(), osdi::ANALYSIS_DC | osdi::ANALYSIS_STATIC, ev, op)) std::fill(op.begin(), op.end(), NAN);
    }
};

double named(const osdi::Instance &in, const std::vector<double> &op, std::initializer_list<const char *> names) {
    for (const char *n : names)
        for (size_t k = 0; k < op.size(); ++k) if (in.opNames()[k] == n) return op[k];
    return NAN;
}

void compiledCommon(const Compiled &d, Values &out) {
    osdi::Eval ev;
    std::vector<double> op, v;
    d.eval(ev, op, v);
    const int L = (int)v.size(), T = (int)d.in->terminals();
    for (int k = T; k < L; ++k) if (d.in->isFlow(k)) ev.G[k * L + k] += 1e-6;  // as osdiCurrents
    Terminals t;
    reduce(L, T, ev.G, ev.C, t);
    t.v.assign(v.begin(), v.begin() + T);
    t.i.assign(ev.f.begin(), ev.f.begin() + T);
    for (int k = 0; k < T; ++k) t.i[k] += d.in->iPrev()[k];  // 0 but in a transient: its charges' currents
    const Pins p = pins(*d.in);
    if (p.gated()) gated(t, p.d, p.g, p.s, p.b, polarity(*d.in), named(*d.in, op, {"vth", "von"}), named(*d.in, op, {"vdsat", "vdss", "vdssat"}), out);
    else bipolar(t, p.c, p.b, p.e, p.s, polarity(*d.in), out);
}

// The instance each device of a circuitsim.h walk is in: the walks go slot by slot, count(slot) devices each
struct Owner {
    const std::vector<Sim::BranchSlot> &slots;
    size_t (*count)(const TensorBlock &);
    size_t s = 0, k = 0;
    const BlockInstance *next() {
        while (k >= count(*slots[s].blk)) { ++s; k = 0; }
        ++k;
        return slots[s].inst;
    }
};

}  // namespace

void forEach(const CircuitSim &sim, const TensorNetlist &nl, const std::function<bool(const string &)> &want, const std::function<void(Device &&)> &f) {
    const std::vector<double> &x = sim.solution();
    // ngspice's name: m1 at the top, m.x1.m1 inside
    const auto name = [&](const BlockInstance *inst, const string &n) { return lower(inst && !n.empty() ? n.substr(0, 1) + "." + inst->name + "." + n : n); };
    const auto simple = [&](const BlockInstance *inst, const string &n, const char *model, std::function<void(Values &)> own) {
        string full = name(inst, n);
        if (!full.empty() && want(full)) f({std::move(full), model, "", std::move(own), {}});
    };
    int total = 0;
    const auto slots = sim.branchSlots(nl, total);
    for (const auto &sl : slots) {
        const auto V = [&x](int n) { return at(x, n); };
        const auto &b = *sl.blk;
        for (const auto &r : b.resistors)
            simple(sl.inst, r.name, "r", [V, r = &r, p = sl.map(r.nodeTerminal1), n = sl.map(r.nodeTerminal2)](Values &o) {
                const double v = V(p) - V(n), i = v / r->resistance_ohms;
                o = {{"i", i}, {"p", v * i}, {"resistance", r->resistance_ohms}, {"r", r->resistance_ohms}, {"g", 1.0 / r->resistance_ohms}};
            });
        for (size_t k = 0; k < b.capacitors.size(); ++k)
            simple(sl.inst, b.capacitors[k].name, "c", [V, c = &b.capacitors[k], st = sl.st, k, p = sl.map(b.capacitors[k].nodePlate1), n = sl.map(b.capacitors[k].nodePlate2)](Values &o) {
                const double i = k < st->capacitorState.size() && !st->capacitorState[k].i.empty() ? st->capacitorState[k].i[0] : 0.0;
                o = {{"i", i}, {"p", (V(p) - V(n)) * i}, {"capacitance", c->capacitance_farads}, {"c", c->capacitance_farads}};
            });
        const auto branch = [&](const string &n, const char *model, int row, int p, int q) {
            simple(sl.inst, n, model, [V, row, p, q](Values &o) { const double i = V(row + 1); o = {{"i", i}, {"p", i * (V(p) - V(q))}}; });
        };
        for (size_t k = 0; k < b.voltageSources.size(); ++k) branch(b.voltageSources[k].name, "v", sl.vs + (int)k, sl.map(b.voltageSources[k].nodePositive), sl.map(b.voltageSources[k].nodeNegative));
        for (size_t k = 0; k < b.inductors.size(); ++k) branch(b.inductors[k].name, "l", sl.ind + (int)k, sl.map(b.inductors[k].nodeCoil1), sl.map(b.inductors[k].nodeCoil2));
        for (size_t k = 0; k < b.voltageControlledVoltageSources.size(); ++k) { const auto &e = b.voltageControlledVoltageSources[k]; branch(e.name, "e", sl.e + (int)k, sl.map(e.outPos), sl.map(e.outNeg)); }
        for (size_t k = 0; k < b.currentControlledVoltageSources.size(); ++k) { const auto &e = b.currentControlledVoltageSources[k]; branch(e.name, "h", sl.h + (int)k, sl.map(e.outPos), sl.map(e.outNeg)); }
        for (const auto &s : b.currentSources)
            simple(sl.inst, s.name, "i", [V, &sim, s = &s, p = sl.map(s.nodePositive), n = sl.map(s.nodeNegative)](Values &o) {
                const double i = waveformValue(*s, s->current_A, sim.tran_.t), v = V(p) - V(n);
                o = {{"current", i}, {"i", i}, {"v", v}, {"p", i * v}};
            });
        const auto current = [&](const string &n, const char *model, double gain, int p, int q, int cp, int cn) {
            simple(sl.inst, n, model, [=](Values &o) { const double i = gain * (V(cp) - V(cn)), v = V(p) - V(q); o = {{"i", i}, {"v", v}, {"p", i * v}}; });
        };
        for (const auto &g : b.voltageControlledCurrentSources) current(g.name, "g", g.gm, sl.map(g.outPos), sl.map(g.outNeg), sl.map(g.ctrlPos), sl.map(g.ctrlNeg));
        for (const auto &g : b.currentControlledCurrentSources) current(g.name, "f", g.alpha, sl.map(g.outPos), sl.map(g.outNeg), sl.vs + g.ctrlSource + 1, 0);
        int row = sl.bv;
        for (const auto &s : b.behavioural) {
            const int at_ = s.voltage ? row++ : -1;
            simple(sl.inst, s.name, "b", [V, &sim, s = &s, sl, at_, p = sl.map(s.outPos), n = sl.map(s.outNeg)](Values &o) {
                const double i = at_ >= 0 ? V(at_ + 1) : sim.behavEval(*s, sl, sim.solution(), sim.tran_.t, false).f, v = V(p) - V(n);
                o = {{"i", i}, {"v", v}, {"p", i * v}};
            });
        }
    }
    Owner sw{slots, [](const TensorBlock &b) { return b.switches.size(); }}, mos{slots, [](const TensorBlock &b) { return b.mosfets.size(); }},
          jn{slots, [](const TensorBlock &b) { return b.diodes.size() + b.bjts.size() + b.jfets.size(); }}, os{slots, [](const TensorBlock &b) { return b.osdiDevices.size(); }};
    sim.forEachSwitch(nl, [&](const CircuitSim::SwitchRef &w, const array<int, 2> &) {
        simple(sw.next(), w.s->name, "sw", [V = [&x](int n) { return at(x, n); }, w](Values &o) {
            const double v = V(w.n[0]) - V(w.n[1]), i = v / (*w.on ? w.s->ron : w.s->roff);
            o = {{"i", i}, {"p", v * i}};
        });
    });
    sim.forEachMosfet(nl, [&](const Mosfet &m, const array<int, 4> &n, const Charge *st) {
        string full = name(mos.next(), m.instanceName);
        if (!want(full)) return;
        const auto v = [&x, n] { return array<double, 4>{at(x, n[0]), at(x, n[1]), at(x, n[2]), at(x, n[3])}; };
        f({std::move(full), "mos" + std::to_string(m.card.level), "mos", [&sim, &m, v, st](Values &o) { mosOwn(sim, mos1Params(m, sim.gmin_), v(), st, o); },
           [&sim, &m, v](Values &o) {
               const auto p = mos1Params(m, sim.gmin_);
               const auto t = mosTerminals(sim, p, v());
               const double y = p.polarity, vgs = y * (t.v[1] - t.v[2]), vds = y * (t.v[0] - t.v[2]), vbs = y * (t.v[3] - t.v[2]);
               const auto [von, vdsat] = mos_von_vdsat(vgs, vgs - vds, vbs, vbs - vds, p);
               gated(t, 0, 1, 2, 3, y, von, vdsat, o);
           }});
    });
    sim.forEachJunction(nl, [&](const CircuitSim::Junction &j) {
        string full = name(jn.next(), j.d ? j.d->instanceName : j.q ? j.q->instanceName : j.f->instanceName);
        if (!want(full)) return;
        const auto v = [&x, n = j.n] { array<double, CircuitSim::kJT> y{}; for (int k = 0; k < CircuitSim::kJT; ++k) y[k] = at(x, n[k]); return y; };
        f({std::move(full), j.d ? "diode" : j.q ? "bjt" : j.f->mes ? "mesfet" : "jfet", j.d ? "diode" : j.q ? "bjt" : "jfet",
           [&sim, j, v](Values &o) { junctionOwn(sim, j, v(), o); },
           [&sim, j, v](Values &o) {
               const auto t = junctionTerminals(sim, j, v());
               if (j.d) o = {{"id", t.i[0]}, {"vd", t.v[0] - t.v[1]}, {"gd", t.g(0, 0)}, {"cd", t.c(0, 0)}};
               else if (j.q) bipolar(t, 0, 1, 2, 3, j.q->isNPN ? 1.0 : -1.0, o);
               else {
                   const double y = CircuitSim::jfetType(*j.f), on = y * (t.v[1] - (y * (t.v[0] - t.v[2]) < 0 ? t.v[0] : t.v[2])) - j.f->Vto;
                   gated(t, 0, 1, 2, -1, y, j.f->Vto, j.f->mes ? 3.0 / j.f->card.alpha : std::max(on, 0.0), o);
               }
           }});
    });
    sim.forEachOsdi(nl, [&](const CircuitSim::OsdiRef &r) {
        string full = name(os.next(), r.dev->instanceName);
        if (!want(full)) return;
        Compiled c{{r.n.p, r.n.p + r.n.L}, r.in, &sim};
        const Pins p = pins(*r.in);
        Device d{std::move(full), lower(r.in->moduleName()), p.gated() ? "mos" : p.bipolar() ? "bjt" : "", {}, {}};
        d.own = [c](Values &o) {
            osdi::Eval ev;
            std::vector<double> op, v;
            c.eval(ev, op, v);
            o.clear();
            for (size_t k = 0; k < op.size(); ++k) o.push_back({c.in->opNames()[k], op[k]});
        };
        if (!d.kind.empty()) d.common = [c = std::move(c)](Values &o) { compiledCommon(c, o); };
        f(std::move(d));
    });
}

bool find(const Device &d, const string &name, double &value, string *has) {
    Values v;
    for (const auto *of : {&d.own, &d.common}) {
        if (!*of) continue;
        (*of)(v);
        for (const auto &[n, y] : v) {
            if (n == name && !std::isnan(y)) { value = y; return true; }
            if (has && !std::isnan(y)) *has += (has->empty() ? "" : " ") + string(n);
        }
    }
    return false;
}

}}  // namespace acutesim::devices
