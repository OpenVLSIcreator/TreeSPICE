// The fast transient (.options fast). The circuit is cut into blocks, the nodes joined through channels and resistors
// (a gate, a latch, a pass-transistor tree); each is solved by Newton with its surroundings as the last sweep left them,
// all at the same time, until no node moves (block Jacobi, the iterated timing analysis of the 1980s). A node's
// capacitance over a step of a picosecond outweighs what couples blocks, so a few sweeps settle it.
//
// Transistors are tables: every distinct one (model, size, bulk voltage) is sampled once with its own compiled model over
// the voltages the supplies allow, currents and charges. The step is second-order BDF with the error control SPICE uses,
// one step for the whole circuit.
//
// Two approximations separate its answer from the general path's: the samples' spacing and 32 bits. tests/fast_check.py
// measures both.
#include "fast_transient.h"

#include "../physics/circuitsim.h"

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <unordered_map>

namespace fast {
namespace {

// ---- the CPU ----------------------------------------------------------------------------------------------------------
// Each sweep has the list of its blocks, made as the one before finds what moved. A step is one region of the worker pool.
class Cpu final : public Backend {
public:
    explicit Cpu(const Plan& p, bool guest = false) : p_(p), n_(p.nodes + p.driven), blocks_(p.kindOf.size()) {  // guest: in another's memory (take)
        taken_.resize(blocks_); list_.resize(blocks_);
        if (!guest) {
            for (auto& v : volts_) v.resize(n_);
            for (auto& q : charges_) q.resize(p.nodes);
            for (auto& c : stamps_) c.resize(n_);
            slope_.resize(p.nodes); changed_.resize(blocks_);
            for (auto& x : slots_) x.resize(p.pins.size());
        }
        queued_ = std::vector<std::atomic<unsigned>>(blocks_);
        m_ = Mem{p.kinds.data(), p.kindOf.data(), p.elements.data(), p.tables.data(), p.cells.data(), p.values.data(), p.pins.data(), p.fanAt.data(), p.slotOf.data(),
                 volts_[0].data(), volts_[1].data(), volts_[2].data(), volts_[3].data(), volts_[4].data(), charges_[0].data(), charges_[1].data(), charges_[2].data(), volts_[5].data(), slope_.data(),
                 stamps_[0].data(), stamps_[1].data(), stamps_[2].data(), slots_[0].data(), slots_[1].data(), changed_.data()};
        owner_.resize(p.nodes); reader_.resize(p.fanAt[p.nodes]); driven_.resize(p.driven);
        for (unsigned b = 0; b < blocks_; ++b) {
            const Kind& k = p.kinds[p.kindOf[b]];
            const unsigned at = b - k.first;
            for (unsigned r = 0; r < k.n; ++r) owner_[k.nodes + at * k.n + r] = b;
            for (unsigned r = 0; r < k.p; ++r) {
                const unsigned i = k.pins + at * k.p + r, g = p.pins[i];
                if (g < p.nodes) reader_[p.slotOf[i]] = b; else driven_[g - p.nodes].push_back(b);
            }
        }
#ifdef ACUTESIM_THREADS_ENABLED
        mine_.resize(std::max(1, WorkerPool::get().numThreads()));
#else
        mine_.resize(1);
#endif
    }
    std::string name() const override { return "cpu"; }
    void begin(const std::vector<float>& v, const Step& s) override {
        for (auto& x : volts_) x = v;
        std::fill(volts_[5].begin(), volts_[5].end(), NAN);
        Step t = s;
        t.still = 1;
        for (auto& m : mine_) m.step.clear();
        for (unsigned b = 0; b < blocks_; ++b) list_[b] = b;
        count_ = blocks_;
        region([&](int tid, int T, auto&& wall) {
            if (tid == 0) solving_ = 0, committing_ = 0;
            wall();
            pass(t, sweep_ + 1, tid, T, wall);
            charged(tid, T, wall);
            each(p_.nodes, tid, T, [&](size_t g) { m_.q0[g] = m_.q1[g] = settled(m_, t, (unsigned)g); });
        });
        sweep_ += 2;
    }
    Result sweep(const Step& s, const float* driven, int sweeps) override {
        if (driven) {
            std::copy(driven, driven + p_.driven, m_.v + p_.nodes);
            ++sweep_;
            for (auto& m : mine_) m.step.clear();
        }
        const unsigned base = sweep_;
        std::atomic<int> done{0};
        region([&](int tid, int T, auto&& wall) {
            if (driven) {
                each(n_, tid, T, [&](size_t i) { start(m_, s, (unsigned)i, base); if (m_.moved[i] == base) tell(tid, (unsigned)i, base + 1); else if (m_.pulled[i] == base) wake(tid, owner_[i], base + 1); });
                merge(tid, T, wall);
            }
            int k = 0;
            for (; k < sweeps && count_; ++k) pass(s, base + 1 + k, tid, T, wall);
            if (tid == 0) done = k;
            float e = 0;
            each(p_.nodes, tid, T, [&](size_t i) { e = std::max(e, std::fabs(m_.v[i] - guess(m_, s, (unsigned)i))); });
            mine_[tid].worst = e;
        });
        sweep_ += done;
        float worst = 0;
        for (auto& m : mine_) { worst = std::max(worst, m.worst); m.worst = 0; solved += (double)m.solved; m.solved = 0; }
        return {(unsigned)count_, worst * s.errScale};
    }
    void accept(const Step& s) override {
        region([&](int tid, int T, auto&& wall) {
            charged(tid, T, wall);
            each(p_.nodes, tid, T, [&](size_t g) { m_.q1[g] = settled(m_, s, (unsigned)g); });
            wall();
            each(n_, tid, T, [&](size_t i) { m_.l2[i] = m_.v[i]; });
        });
        std::swap(m_.q0, m_.q1);
        float* old = m_.l2;
        m_.l2 = m_.l1; m_.l1 = m_.l0; m_.l0 = old;
    }
    const float* last() override { return m_.l0; }
    bool lend(Mem& m, unsigned& sweep) override { m = m_; sweep = sweep_; return true; }
    void take(const Mem& m, unsigned sweep) override { m_ = m; sweep_ = sweep; }

    // At rest, block after block as the inputs reach them, into `v`: each alone, once all it reads is settled. Where only loops are left
    // (the registers, and what they feed) one of them is taken with what it does not know at 0 V, and the order goes on from there: which
    // way a latch falls is anyone's guess, but the logic after it then starts as that guess has it. Blocks side by side never read each other.
    // How many were not settled by the sources alone: those still have to settle together, in time
    static size_t inOrder(const Plan& p, std::vector<float>& v, float gmin) {
        const size_t blocks = p.kindOf.size(), pins = p.pins.size();
        std::vector<float> zero(p.nodes, 0.0f), next(p.nodes), own(p.nodes);
        std::vector<F2> slope(p.nodes);
        std::vector<F4> none(pins, F4{}), told(pins);
        std::vector<unsigned> changed(blocks), waits(blocks, 0), reader(p.fanAt[p.nodes]), now, then;
        Mem m{};
        m.kinds = const_cast<Kind*>(p.kinds.data()); m.kindOf = const_cast<unsigned*>(p.kindOf.data()); m.elements = const_cast<Element*>(p.elements.data());
        m.tables = const_cast<Table*>(p.tables.data()); m.cells = const_cast<F4*>(p.cells.data()); m.values = const_cast<float*>(p.values.data());
        m.pins = const_cast<unsigned*>(p.pins.data()); m.fanAt = const_cast<unsigned*>(p.fanAt.data()); m.slotOf = const_cast<unsigned*>(p.slotOf.data());
        m.v = v.data(); m.next = next.data(); m.q0 = m.q1 = zero.data(); m.own = own.data(); m.slope = slope.data();
        m.slots = none.data(); m.nextSlots = told.data(); m.changed = changed.data();
        Step s{};
        s.gmin = gmin; s.limit = 0.3f; s.nodes = p.nodes; s.still = 1;
        std::vector<char> loops(p.kinds.size(), 0);
        for (size_t i = 0; i < loops.size(); ++i)
            for (unsigned e = 0; e < p.kinds[i].elements; ++e) {
                const Element& el = p.elements[p.kinds[i].at + e];
                if ((el.what == kFet && el.ref[1] < p.kinds[i].n) || (el.what == kGm && (el.ref[2] < p.kinds[i].n || el.ref[3] < p.kinds[i].n))) loops[i] = 1;
            }
        for (unsigned b = 0; b < blocks; ++b) {
            const Kind& k = p.kinds[p.kindOf[b]];
            for (unsigned r = 0; r < k.p; ++r)
                if (const unsigned i = k.pins + (b - k.first) * k.p + r; p.pins[i] < p.nodes) { ++waits[b]; reader[p.slotOf[i]] = b; }
            if (!waits[b] && !loops[p.kindOf[b]]) now.push_back(b);
        }
        // one block at rest, its inputs as they are; whether it came to rest
        auto settle = [&](unsigned b, bool clear) {
            const Kind& k = p.kinds[p.kindOf[b]];
            const unsigned base = k.nodes + (b - k.first) * k.n;
            float most = 1;
            for (int turn = 0; turn < 60 && most >= 1e-5f; ++turn) {
                dispatch(k.size, [&](auto N, auto P) { relax<N(), P()>(m, s, b); });
                most = 0;
                for (unsigned r = 0; r < k.n; ++r) { most = std::max(most, std::fabs(next[base + r] - v[base + r])); v[base + r] = next[base + r]; }
            }
            if (most >= 1e-5f && clear) std::fill_n(v.begin() + base, k.n, 0.0f);
            return most < 1e-5f;
        };
        std::vector<char> done(blocks, 0), rests;
        std::vector<std::vector<unsigned>> order;  // what is settled side by side
        size_t left = blocks, taken = 0;
        bool guessing = false;
        for (unsigned from = 0; taken < blocks;) {
            if (now.empty()) {
                guessing = true;
                while (done[from]) ++from;
                now.push_back(from);
            }
            rests.assign(now.size(), 0);
            parallelFor((int)now.size(), 2e3 * now.size(), [&](int i) { rests[i] = settle(now[i], true); });
            then.clear();
            for (size_t i = 0; i < now.size(); ++i) {
                const unsigned b0 = now[i];
                done[b0] = 1; ++taken;
                if (rests[i] && !guessing) --left;
                const Kind& k = p.kinds[p.kindOf[b0]];
                const unsigned base = k.nodes + (b0 - k.first) * k.n;
                for (unsigned j = p.fanAt[base]; j < p.fanAt[base + k.n]; ++j)
                    if (const unsigned b = reader[j]; --waits[b] == 0 && !done[b] && (guessing || !loops[p.kindOf[b]])) then.push_back(b);
            }
            if (guessing) order.push_back(now);
            now.swap(then);
        }
        // what was guessed first is set right by what came after it
        // ponytail: eight rounds at most; what they leave is settled in time with the rest
        for (int again = 0; again < 8 && !order.empty(); ++again) {
            const std::vector<float> was(v);
            for (const auto& o : order) parallelFor((int)o.size(), 2e3 * o.size(), [&](int i) { settle(o[i], false); });
            float most = 0;
            for (unsigned g = 0; g < p.nodes; ++g) most = std::max(most, std::fabs(v[g] - was[g]));
            if (most < 1e-3f) break;
        }
        return left;
    }

private:
    struct alignas(128) Mine { std::vector<unsigned> next, step; size_t at = 0, solved = 0; float worst = 0; };
    template <class F> void region(F&& f) {  // f(thread, threads, wall)
#ifdef ACUTESIM_THREADS_ENABLED
        if (p_.transistors >= 2000 && WorkerPool::get().tryRunBarrier(f)) return;
#endif
        f(0, 1, [] {});
    }
    template <class F> static void each(size_t n, int tid, int T, F&& f) { for (size_t i = n * tid / T, e = n * (tid + 1) / T; i < e; ++i) f(i); }
    template <class F> static void dispatch(unsigned size, F&& f) {
        using std::integral_constant;
        switch (size) {
            case 0: f(integral_constant<int, 1>{}, integral_constant<int, 4>{}); break;
            case 1: f(integral_constant<int, 2>{}, integral_constant<int, 8>{}); break;
            case 2: f(integral_constant<int, 4>{}, integral_constant<int, 16>{}); break;
            case 3: f(integral_constant<int, 8>{}, integral_constant<int, 16>{}); break;
            case 4: f(integral_constant<int, 16>{}, integral_constant<int, 32>{}); break;
            default: f(integral_constant<int, 32>{}, integral_constant<int, 32>{});
        }
    }
    void wake(int tid, unsigned block, unsigned sweep) {
        auto& q = queued_[block];
        if (q.load(std::memory_order_relaxed) != sweep && q.exchange(sweep, std::memory_order_relaxed) != sweep) mine_[tid].next.push_back(block);
    }
    void tell(int tid, unsigned node, unsigned sweep) {  // whoever reads a node that moved
        if (node >= p_.nodes) { for (unsigned b : driven_[node - p_.nodes]) wake(tid, b, sweep); return; }
        wake(tid, owner_[node], sweep);
        for (unsigned j = p_.fanAt[node]; j < p_.fanAt[node + 1]; ++j) wake(tid, reader_[j], sweep);
    }
    template <class W> void merge(int tid, int, W&& wall) {  // every thread's finds are the next list
        wall();
        if (tid == 0) {
            size_t n = 0;
            for (auto& m : mine_) { m.at = n; n += m.next.size(); }
            count_ = n; solving_ = 0; committing_ = 0;
        }
        wall();
        auto& m = mine_[tid];
        std::copy(m.next.begin(), m.next.end(), list_.begin() + m.at);
        m.next.clear();
        wall();
    }
    template <class F> void share(std::atomic<size_t>& at, F&& f) {
        constexpr size_t some = 16;
        for (size_t i; (i = at.fetch_add(some, std::memory_order_relaxed)) < count_;) for (size_t j = i, e = std::min(count_, i + some); j < e; ++j) f(list_[j]);
    }
    template <class W> void pass(const Step& s, unsigned sweep, int tid, int T, W&& wall) {
        auto& mine = mine_[tid];
        share(solving_, [&](unsigned b) {
            const Kind& k = p_.kinds[p_.kindOf[b]];
            dispatch(k.size, [&](auto N, auto P) { relax<N(), P()>(m_, s, b); });
            mine.solved += k.elements;
            if (k.n && taken_[b] != s.id + 1) { taken_[b] = s.id + 1; mine.step.push_back(b); }
        });
        wall();
        share(committing_, [&](unsigned b) {
            commit(m_, s, b, sweep);
            const Kind& k = p_.kinds[p_.kindOf[b]];
            const unsigned at = b - k.first;
            for (unsigned r = 0; r < k.n; ++r) if (const unsigned g = k.nodes + at * k.n + r; !s.still && m_.moved[g] == sweep) tell(tid, g, sweep + 1);
            unsigned bits = m_.changed[b];
            for (unsigned r = 0; bits; ++r, bits >>= 1) if (bits & 1u) wake(tid, owner_[p_.pins[k.pins + at * k.p + r]], sweep + 1);
        });
        merge(tid, T, wall);
    }
    template <class W> void charged(int tid, int T, W&& wall) {  // the charge of every block this step solved
        // (alone, for another run has the threads: all their lists, of the sweeps they still were here for)
        for (size_t i = tid; i < (T == 1 ? mine_.size() : tid + 1); ++i) for (unsigned b : mine_[i].step) dispatch(p_.kinds[p_.kindOf[b]].size, [&](auto N, auto P) { charge<N(), P()>(m_, b); });
        wall();
    }
    const Plan& p_;
    size_t n_, blocks_, count_ = 0;
    Mem m_;
    std::vector<float> volts_[6], charges_[3];
    std::vector<F2> slope_;
    std::vector<unsigned> stamps_[3], changed_, taken_, list_, owner_, reader_;
    std::vector<std::vector<unsigned>> driven_;
    std::vector<std::atomic<unsigned>> queued_;
    std::vector<F4> slots_[2];
    std::vector<Mine> mine_;
    std::atomic<size_t> solving_{0}, committing_{0};
    unsigned sweep_ = 1;
};

double env(const char* name, double or_) { const char* s = std::getenv(name); return s ? std::atof(s) : or_; }

// A GPU and the CPU in its memory. A sweep on the GPU costs some 0.2 ms however little is awake, and a chip rests mostly
class Either final : public Backend {
public:
    Either(const Plan& p, std::unique_ptr<Backend> gpu) : p_(p), gpu_(std::move(gpu)), cpu_(p, true), most_(env("TREESPICE_FAST_BUSY", 500000)) {}
    ~Either() override { if (std::getenv("TREESPICE_FAST_STATS")) std::fprintf(stderr, "changed %d times between the two\n", turns_); }
    std::string name() const override { return gpu_->name() + " and cpu"; }
    void begin(const std::vector<float>& v, const Step& s) override { to(true); gpu_->begin(v, s); }
    Result sweep(const Step& s, const float* driven, int sweeps) override {
        if (driven) {  // by what the step before took (not by the clock: the same run has the same answer)
            if (busy_ ? work_ < 0.7 * most_ : work_ > most_) to(!busy_), ++turns_;
            work_ = 0;
        }
        const double each = busy_ ? double(p_.transistors) / double(p_.kindOf.size()) : 1.0, was = on().solved;
        const Result r = on().sweep(s, driven, sweeps);
        const double did = (on().solved - was) * each;
        work_ += did; solved += did;
        return r;
    }
    void accept(const Step& s) override { on().accept(s); }
    const float* last() override { return on().last(); }

private:
    Backend& on() { return busy_ ? *gpu_ : (Backend&)cpu_; }
    void to(bool busy) {
        if (busy == busy_) return;
        Mem m; unsigned sweep;
        on().lend(m, sweep);
        busy_ = busy;
        on().take(m, sweep);
    }
    const Plan& p_;
    std::unique_ptr<Backend> gpu_;
    Cpu cpu_;
    bool busy_ = true;
    double work_ = 1e18, most_;  // evaluations a step: on an M4 Pro ten cores are as fast as its GPU at some 250,000 to 500,000
    int turns_ = 0;
};

}  // namespace
std::unique_ptr<Backend> cpuBackend(const Plan& p) { return std::make_unique<Cpu>(p); }
std::unique_ptr<Backend> eitherBackend(const Plan& p, std::unique_ptr<Backend> gpu) {
    Mem m; unsigned sweep;
    if (!gpu->lend(m, sweep)) return gpu;
    return std::make_unique<Either>(p, std::move(gpu));
}
#if !defined(TREESPICE_METAL) && !(defined(__EMSCRIPTEN__) && defined(ACUTESIM_THREADS_ENABLED))
std::unique_ptr<Backend> gpuBackend(const Plan&, std::string& why) { why = "this build has no GPU code"; return nullptr; }
#endif
}  // namespace fast

// ---- the circuit, cut into blocks ---------------------------------------------------------------------------------------
namespace {
using fast::Element;
using fast::F4;
using fast::Kind;
using fast::kCap;
using fast::kFet;
using fast::kFixed;
using fast::kGm;
using fast::kRes;

// A node held by sources: the value of the node its source stands on, plus or minus the source's
// (or, with `cur`, no node of the circuit but what a current source gives, over its largest: the voltage a kGm turns into the current)
struct Driven { int global; int on; const VoltageSource* src; double sign; size_t branch; bool moves; const CurrentSource* cur = nullptr; double most = 1.0; };

struct Circuit {
    fast::Plan plan;
    std::vector<unsigned> at;      // global node -> plan node
    std::vector<Driven> driven;    // [0]: ground
    struct Part { unsigned what, table; int n[4]; float value; };
    std::vector<Part> parts;
};

inline int terms(const Circuit::Part& e) { return e.what == kFet || e.what == kGm ? 4 : 2; }
int root(std::vector<int>& up, int i) {
    while (up[i] != i) i = up[i] = up[up[i]];
    return i;
}
}  // namespace

// Samples of one transistor's currents and charges: its terminals at every combination of d, g, s from the bulk, its
// internal nodes solved at each (their charge shared out to the terminals as their current is)
static std::string sample(const CircuitSim& sim, const CircuitSim::OsdiRef& dev, double vb, float lo, float spacing, unsigned n, F4* out) {
    const size_t L = dev.n.size(), I = L - 4;
    std::atomic<bool> bad{false};
    auto cell = [&](unsigned a, unsigned b, unsigned c) { return out + 2 * ((size_t)((size_t)a * n + b) * n + c); };
    auto row = [&](unsigned a, unsigned upTo) {  // drain at a, every gate, the source at 0 ... upTo - 1
        osdi::Instance in(dev.in->setup(), dev.dev->instanceName, false);
        std::vector<int> id(L);
        std::iota(id.begin(), id.end(), 1);
        const CircuitSim::OsdiRef r{dev.dev, &in, {id.data(), L}};
        std::vector<double> v(L, 0.0), f(L), J(L * L), q, m(I * (I + 4 + 1));
        for (unsigned b = 0; b < n && !bad; ++b)
            for (unsigned c = 0; c < upTo; ++c) {
                const double at[4] = {lo + a * (double)spacing + vb, lo + b * (double)spacing + vb, lo + c * (double)spacing + vb, vb};
                if (c == 0) {
                    for (size_t k = 4; k < L; ++k) v[k] = dev.in->isFlow((uint32_t)k) ? 0.0 : vb;
                }
                for (int t = 0; t < 4; ++t) v[t] = at[t];
                double back[4][32] = {};
                for (int it = 0;; ++it) {
                    sim.osdiCurrents(r, v, 0.0, f.data(), J.data(), false, nullptr, &q);
                    if (!std::isfinite(f[0])) { bad = true; return; }
                    if (I == 0) break;
                    // J_ii y = f_i and J_ii^T w_t = J_ti^T, by elimination on [J_ii | f_i] and its transpose
                    auto solve = [&](bool transpose, int t, double* y) {
                        const size_t w = I + 1;
                        for (size_t i = 0; i < I; ++i) {
                            for (size_t j = 0; j < I; ++j) m[i * w + j] = transpose ? J[(j + 4) * L + i + 4] : J[(i + 4) * L + j + 4];
                            m[i * w + I] = transpose ? J[t * L + i + 4] : f[i + 4];
                        }
                        for (size_t i = 0; i < I; ++i) {
                            size_t big = i;
                            for (size_t j = i + 1; j < I; ++j) if (std::fabs(m[j * w + i]) > std::fabs(m[big * w + i])) big = j;
                            if (m[big * w + i] == 0.0) { m[big * w + i] = 1e-15; }
                            if (big != i) for (size_t j = 0; j < w; ++j) std::swap(m[i * w + j], m[big * w + j]);
                            for (size_t j = 0; j < I; ++j)
                                if (j != i) { const double x = m[j * w + i] / m[i * w + i]; if (x != 0.0) for (size_t l = i; l < w; ++l) m[j * w + l] -= x * m[i * w + l]; }
                        }
                        for (size_t i = 0; i < I; ++i) y[i] = m[i * w + I] / m[i * w + i];
                    };
                    double y[32], most = 0;
                    solve(false, 0, y);
                    for (size_t i = 0; i < I; ++i) {
                        if (!dev.in->isFlow((uint32_t)(i + 4))) { y[i] = std::min(0.3, std::max(-0.3, y[i])); most = std::max(most, std::fabs(y[i])); }
                        v[i + 4] -= y[i];
                    }
                    if (most < 1e-9 || it == 200) {
                        if (most > 1e-6) { bad = true; return; }
                        for (int t = 0; t < 3; ++t) solve(true, t, back[t]);
                        break;
                    }
                }
                F4* o = cell(a, b, c);
                F4 cur = {}, chg = {};
                for (int t = 0; t < 3; ++t) {
                    double Q = q[t];
                    for (size_t i = 0; i < I; ++i) if (!dev.in->isFlow((uint32_t)(i + 4))) Q -= back[t][i] * q[i + 4];
                    cur[t] = (float)(f[t] * 1e3);   // mA
                    chg[t] = (float)(Q * 1e15);     // fC
                }
                o[0] = cur; o[1] = chg;
            }
    };
    // A transistor whose drain and source are alike gives at (d, g, s) what it gives at (s, g, d), the two exchanged: seen on four
    // rows where they cross, and then half of the samples are the other half
    const unsigned first[4] = {n / 8, 3 * n / 8, 5 * n / 8, 7 * n / 8};
    parallelFor(4, 1e12, [&](int k) { row(first[k], n); });
    auto turned = [](F4 x) { const float d = x[0]; x[0] = x[2]; x[2] = d; return x; };
    float most[2] = {0, 0};
    auto crossing = [&](auto&& f) {
        for (int k = 1; k < 4; ++k) for (int l = 0; l < k; ++l) for (unsigned b = 0; b < n; ++b) for (int w = 0; w < 2; ++w)
            f(w, cell(first[k], b, first[l])[w], turned(cell(first[l], b, first[k])[w]));
    };
    crossing([&](int w, const F4& x, const F4&) { for (int t = 0; t < 3; ++t) most[w] = std::max(most[w], std::fabs(x[t])); });
    bool alike = n > 8;
    crossing([&](int w, const F4& x, const F4& y) { for (int t = 0; t < 3; ++t) alike = alike && std::fabs(x[t] - y[t]) <= 1e-4f * std::max(std::fabs(x[t]), std::fabs(y[t])) + 1e-7f * most[w]; });
    parallelFor((int)n, 1e12, [&](int k) {
        const unsigned a = n - 1 - k;  // (the longest first)
        if (std::find(first, first + 4, a) == first + 4) row(a, alike ? a + 1 : n);
    });
    if (alike) parallelFor((int)n, 1e12, [&](int a) { for (unsigned b = 0; b < n; ++b) for (unsigned c = a + 1; c < n; ++c) for (int w = 0; w < 2; ++w) cell(a, b, c)[w] = turned(cell(c, b, a)[w]); });
    return bad ? dev.dev->instanceName + ": its model gives no value at some of the voltages sampled" : "";
}

static std::string sampleMos(const Mos1Params<double>& p, double vb, float lo, float spacing, unsigned n, F4* out) {
    for (unsigned a = 0; a < n; ++a)
        for (unsigned b = 0; b < n; ++b)
            for (unsigned c = 0; c < n; ++c) {
                const double d = lo + a * (double)spacing + vb, g = lo + b * (double)spacing + vb, s = lo + c * (double)spacing + vb, zero[5] = {};
                const auto I = mos1_currents(d, g, s, vb, p);
                double Q[4] = {};
                if (p.caps) {
                    const auto q = mos1_charges(d, g, s, vb, p, zero, zero, zero);
                    for (int k = 0; k < 5; ++k) { Q[CircuitSim::mosFrom[k]] += p.polarity * q.q[k]; Q[CircuitSim::mosTo[k]] -= p.polarity * q.q[k]; }
                }
                F4* o = out + 2 * ((size_t)((size_t)a * n + b) * n + c);
                F4 cur = {(float)(I.d * 1e3), 0.0f, (float)(I.s * 1e3), 0.0f}, chg = {(float)(Q[0] * 1e15), (float)(Q[1] * 1e15), (float)(Q[2] * 1e15), 0.0f};
                o[0] = cur; o[1] = chg;
            }
    return "";
}

// A diode as such a table: d is its anode, the other three its cathode. Its series resistance is solved in, its charge comes through it.
static std::string sampleDiode(const CircuitSim& sim, const Diode& d, float lo, float spacing, unsigned n, F4* out) {
    const double rs = d.card.rs > 0.0 ? d.card.rs : 0.0;
    for (unsigned a = 0; a < n; ++a) {
        const double v = lo + a * (double)spacing;
        double i = 0, q = 0;
        sim.withDiodeModel(d, 0.0, [&](const auto& p) {
            double x = std::min(v, 0.7);
            for (int it = 0; it < 200; ++it) {  // (v - x) / rs = i(x)
                const auto e = diode_iq(Dual<double>(x, 1.0), p);
                i = e.first.val; q = e.second.val;
                if (rs == 0.0) { if (x == v) break; x = v; continue; }
                const double move = std::max(-0.1, std::min(0.1, ((v - x) / rs - i) / (1.0 / rs + e.first.grad)));
                x += move;
                if (std::fabs(move) < 1e-10) break;
            }
            return 0;
        });
        i = std::max(-1e3, std::min(1e3, i));
        const F4 cur = {(float)(i * 1e3), 0.0f, 0.0f, 0.0f}, chg = {(float)(q * 1e15), 0.0f, 0.0f, 0.0f};
        for (size_t k = 0; k < (size_t)n * n; ++k) { F4* o = out + 2 * ((size_t)a * n * n + k); o[0] = cur; o[1] = chg; }
    }
    return "";
}

// Wires as their layout has them: a net is tens of resistors and capacitors. A node that settles at once through its resistors
// (its capacitance over their conductance under kQuick) is taken out, its resistors and capacitors shared between its neighbours
// (Sheehan's TICER: what is left has the same resistance between any two nodes, the same total capacitance and the same Elmore
// delays); one with a transistor on it is joined to its nearest neighbour. Either is `as` its nearest neighbour from then on.
// The nodes in `asked` stay.
static void reduceWires(std::vector<Circuit::Part>& parts, const std::vector<fast::Table>& tables, const std::vector<F4>& cells, const std::function<bool(int)>& free, const std::vector<char>& asked, std::vector<int>& as) {
    constexpr float kQuick = 0.25f, kNear = 0.1f;  // ps
    struct Link { int to; float g, c; };
    std::vector<std::vector<Link>> links(as.size());
    std::vector<float> load(as.size(), 0.0f);  // a node's transistors' capacitance; a wire's own node has none
    std::vector<char> device(as.size(), 0);
    std::vector<Circuit::Part> kept;
    auto join = [&](int a, int b, float g, float c) {
        if (!free(a) && !free(b)) {  // between two supplies: only their currents know of it
            if (a != b && g > 0) kept.push_back({kRes, 0, {a, b, 0, 0}, g});
            if (a != b && c > 0) kept.push_back({kCap, 0, {a, b, 0, 0}, c});
            return;
        }
        for (int k = 0; k < 2; ++k, std::swap(a, b)) {
            if (!free(a)) continue;  // (a held node needs no list)
            auto& l = links[a];
            const auto it = std::find_if(l.begin(), l.end(), [&](const Link& x) { return x.to == b; });
            if (it == l.end()) l.push_back({b, g, c}); else it->g += g, it->c += c;
        }
    };
    std::vector<std::array<float, 4>> typical(tables.size(), {-1, 0, 0, 0});
    for (const auto& e : parts) {
        if (e.what == kGm) { for (int n : e.n) device[n] = 1; kept.push_back(e); continue; }
        if (e.what != kFet) { join(e.n[0], e.n[1], e.what == kRes ? e.value : 0.0f, e.what == kCap ? e.value : 0.0f); continue; }
        auto& t = typical[e.table];
        if (t[0] < 0) {
            const auto& tb = tables[e.table];
            const float mid = tb.lo + 0.5f * (tb.n - 1) / tb.inv;
            const auto f = fast::fet(tb, cells.data(), mid, mid, mid);
            t = {std::fabs(f.qd[0]), std::fabs(f.qg[1]), std::fabs(f.qs[2]), 0.0f};
        }
        for (int k = 0; k < 4; ++k) load[e.n[k]] += t[k], device[e.n[k]] = 1;
        kept.push_back(e);
    }
    std::vector<int> todo;
    for (size_t n = 1; n < links.size(); ++n) if (free((int)n) && !links[n].empty()) todo.push_back((int)n);
    std::vector<char> waiting(links.size(), 0), gone(links.size(), 0);
    for (int n : todo) waiting[n] = 1;
    auto drop = [&](int a, int b) { auto& l = links[a]; l.erase(std::remove_if(l.begin(), l.end(), [&](const Link& x) { return x.to == b; }), l.end()); };
    while (!todo.empty()) {
        const int n = todo.back();
        todo.pop_back();
        waiting[n] = 0;
        if (gone[n] || asked[n]) continue;
        float G = 0, C = load[n], most = 0;
        int wires = 0, nearest = -1;
        for (const auto& l : links[n]) { C += l.c; G += l.g; if (l.g > 0) { ++wires; if (l.g > most) most = l.g, nearest = l.to; } }
        if (!wires) continue;
        const auto mine = links[n];
        if (!device[n] && wires <= 5 && C < kQuick * G) {
            for (size_t i = 0; i < mine.size(); ++i)
                for (size_t j = i + 1; j < mine.size(); ++j) {
                    const float g = mine[i].g * mine[j].g / G, c = (mine[i].g * mine[j].c + mine[j].g * mine[i].c) / G;
                    if (g > 0 || c > 0) join(mine[i].to, mine[j].to, g, c);
                }
        } else if (device[n] && C < kNear * most && free(nearest)) {
            for (const auto& l : mine) if (l.to != nearest) join(nearest, l.to, l.g, l.c);
            load[nearest] += load[n]; device[nearest] = 1;
        } else continue;
        as[n] = nearest;
        gone[n] = 1;
        for (const auto& l : mine) if (free(l.to)) { drop(l.to, n); if (!waiting[l.to] && !gone[l.to]) waiting[l.to] = 1, todo.push_back(l.to); }
        links[n].clear();
    }
    auto now = [&](int n) { while (as[n] != n) n = as[n]; return n; };
    for (auto& e : kept) for (int k = 0; k < terms(e); ++k) e.n[k] = now(e.n[k]);
    for (size_t a = 0; a < links.size(); ++a)
        for (const auto& l : links[a]) {
            if (free(l.to) && l.to < (int)a) continue;  // (the other end has it too)
            if (l.g > 0) kept.push_back({kRes, 0, {(int)a, l.to, 0, 0}, l.g});
            if (l.c > 0) kept.push_back({kCap, 0, {(int)a, l.to, 0, 0}, l.c});
        }
    for (size_t n = 0; n < as.size(); ++n) as[n] = now((int)n);
    parts = std::move(kept);
}

// The netlist as a plan, or why it has none
static std::string planOf(const CircuitSim& sim, const TensorNetlist& nl, double stop, const std::vector<int>* asked, const std::vector<int>* branches, Circuit& c) {
    if (nl.digital) return "the circuit has digital (XSPICE) devices";
    if (!nl.classSize.empty()) return "the circuit is solved hierarchically (.options hier)";
    int total = 0;
    const auto& slots = sim.branchSlots(nl, total);
    for (const auto& sl : slots) {
        const auto& b = *sl.blk;
        const char* what = !b.inductors.empty() ? "inductors" : !b.switches.empty() ? "switches"
                         : !b.bjts.empty() ? "bipolar transistors" : !b.jfets.empty() ? "JFETs" : !b.behavioural.empty() ? "behavioural sources"
                         : !b.transmissionLines.empty() || !b.lossyLines.empty() ? "transmission lines"
                         : !b.voltageControlledVoltageSources.empty() || !b.currentControlledVoltageSources.empty() || !b.currentControlledCurrentSources.empty() ? "E, F or H sources" : nullptr;
        if (what) return std::string("the circuit has ") + what;
    }
    // what the sources hold
    int currents = 0;
    for (const auto& sl : slots) currents += (int)sl.blk->currentSources.size();
    const int G = nl.numGlobalNodes + currents;  // (after the circuit's own nodes one for each current source)
    std::vector<int> held(G + 1, -1);
    c.driven.push_back({0, 0, nullptr, 1.0, 0, false});
    held[0] = 0;
    // a source of 0 V is a wire (a resistor of 0 ohm comes as one): its two nodes are one, unless its current is asked for
    std::vector<int> as(G + 1);
    std::iota(as.begin(), as.end(), 0);
    std::string meter;
    struct Src { int p, n; const VoltageSource* s; size_t branch; };
    std::vector<Src> src;
    for (const auto& sl : slots)
        for (size_t i = 0; i < sl.blk->voltageSources.size(); ++i) {
            const auto& s = sl.blk->voltageSources[i];
            const size_t branch = (size_t)(sl.vs + (int)i - nl.numGlobalNodes);
            const int p = sl.map(s.nodePositive), n = sl.map(s.nodeNegative);
            if (s.voltage_V != 0.0 || !(s.type.empty() || s.type == "DC")) { src.push_back({p, n, &s, branch}); continue; }
            if (!s.name.empty() && (!branches || std::find(branches->begin(), branches->end(), (int)branch) != branches->end())) { meter = s.name; src.push_back({p, n, &s, branch}); continue; }
            const int a = root(as, p), b = root(as, n);
            as[std::max(a, b)] = std::min(a, b);
        }
    for (int n = 0; n <= G; ++n) as[n] = root(as, n);
    for (auto& s : src) s.p = as[s.p], s.n = as[s.n];
    for (bool more = true; more;) {
        more = false;
        for (auto& s : src) {
            if (!s.s || (held[s.p] < 0) == (held[s.n] < 0)) continue;
            const bool up = held[s.p] < 0;  // + is the new one
            const int on = held[up ? s.n : s.p], node = up ? s.p : s.n;
            held[node] = (int)c.driven.size();
            c.driven.push_back({node, on, s.s, up ? 1.0 : -1.0, s.branch, c.driven[on].moves || !(s.s->type.empty() || s.s->type == "DC")});
            s.s = nullptr;
            more = true;
        }
    }
    for (const auto& s : src) if (s.s) return s.s->name == meter ? "the current of " + meter + ", a 0 V source inside the circuit, is saved" : "the source " + s.s->name + " does not lead to ground through sources alone";
    // the voltages to expect: every source's own range, from ground
    auto reach = [&](const auto& s, double dc) {
        double a = dc, b = a;
        if (s.type.empty() || s.type == "DC") return std::make_pair(a, b);
        a = b = waveformValue(s, dc, 0.0);
        for (int k = 0; k <= 2000; ++k) { const double x = waveformValue(s, dc, stop * k / 2000); a = std::min(a, x); b = std::max(b, x); }
        for (double x : s.pwl_v) { a = std::min(a, x); b = std::max(b, x); }
        if (s.type == "PULSE") { a = std::min({a, s.pulse_v1, s.pulse_v2}); b = std::max({b, s.pulse_v1, s.pulse_v2}); }
        return std::make_pair(a, b);
    };
    double lo = 0, hi = 0;
    std::vector<std::pair<double, double>> range(c.driven.size(), {0.0, 0.0});
    for (size_t i = 1; i < c.driven.size(); ++i) {
        const auto& d = c.driven[i];
        const auto [a, b] = reach(*d.src, d.src->voltage_V);
        range[i] = d.sign > 0 ? std::make_pair(range[d.on].first + a, range[d.on].second + b) : std::make_pair(range[d.on].first - b, range[d.on].second - a);
        lo = std::min(lo, range[i].first); hi = std::max(hi, range[i].second);
    }
    if (!(hi - lo > 1e-3)) return "no source holds a node away from ground";
    {
        int node = nl.numGlobalNodes;
        for (const auto& sl : slots)
            for (const auto& s : sl.blk->currentSources) {
                const auto [a, b] = reach(s, s.current_A);
                const double most = std::max({std::fabs(a), std::fabs(b), 1e-30});
                held[++node] = (int)c.driven.size();
                c.driven.push_back({node, 0, nullptr, 1.0, 0, !(s.type.empty() || s.type == "DC"), &s, most});
                range.push_back({0.0, 0.0});
                c.parts.push_back({kGm, 0, {as[sl.map(s.nodePositive)], as[sl.map(s.nodeNegative)], node, 0}, (float)(1e3 * most)});
            }
        for (const auto& sl : slots)
            for (const auto& g : sl.blk->voltageControlledCurrentSources) c.parts.push_back({kGm, 0, {as[sl.map(g.outPos)], as[sl.map(g.outNeg)], as[sl.map(g.ctrlPos)], as[sl.map(g.ctrlNeg)]}, (float)(1e3 * g.gm)});
    }
    const size_t before = c.parts.size();
    // the elements
    const int across = (int)fast::env("TREESPICE_FAST_GRID", 32), beyond = 3;
    const float spacing = (float)((hi - lo) / across);
    // past the supply the bulk sits on, where its junctions turn on and hold a node that is pushed there: 0.6 V of samples
    const int junction = std::max(beyond, (int)std::ceil(0.6 / spacing));
    std::map<std::vector<double>, unsigned> known;
    std::string why;
    auto table = [&](std::vector<double> key, int bulk, auto&& fill) -> unsigned {
        double vb = 0, from = lo, to = hi;
        if (const int d = held[bulk]; d >= 0 && !c.driven[d].moves) vb = range[d].first, from = lo - vb, to = hi - vb;
        else from = lo - hi, to = hi - lo;
        const bool fixed = held[bulk] >= 0 && !c.driven[held[bulk]].moves;
        const int below = fixed && vb - lo > 0.1 * (hi - lo) ? beyond : junction, above = fixed && hi - vb > 0.1 * (hi - lo) ? beyond : junction;
        key.push_back(vb); key.push_back(from);
        const auto [it, isNew] = known.emplace(key, (unsigned)c.plan.tables.size());
        if (isNew) {
            const unsigned n = (unsigned)std::lround((to - from) / spacing) + below + above + 1;
            const float start = (float)(from - below * (double)spacing);
            const size_t at = c.plan.cells.size();
            c.plan.cells.resize(at + 2ull * n * n * n);
            if (c.plan.cells.size() > (1ull << 31)) { why = "too many different transistors"; return 0; }
            c.plan.tables.push_back({start, 1.0f / spacing, n, (unsigned)at});
            if (std::string e = fill(vb, start, spacing, n, c.plan.cells.data() + at); !e.empty()) why = e;
        }
        return it->second;
    };
    sim.forEachOsdi(nl, [&](const CircuitSim::OsdiRef& r) {
        if (!why.empty()) return;
        if (r.in->terminals() != 4 || r.n.size() > 36) { why = r.dev->instanceName + " is not a four-terminal transistor"; return; }
        const std::vector<double> key{0.0, (double)(uintptr_t)r.in->setup().get()};
        const unsigned t = table(key, as[r.n[3]], [&](double vb, float a, float h, unsigned n, F4* o) { return sample(sim, r, vb, a, h, n, o); });
        c.parts.push_back({kFet, t, {as[r.n[0]], as[r.n[1]], as[r.n[2]], as[r.n[3]]}, 0});
    });
    sim.forEachMosfet(nl, [&](const Mosfet& m, const std::array<int, 4>& n, const BlockState::DeviceCharge*) {
        if (!why.empty()) return;
        const auto p = mos1Params(m, 1e-12);
        if (p.cox > 0.0) { why = m.instanceName + ": a LEVEL " + std::to_string(p.level) + " transistor with TOX has capacitances that depend on its past (Meyer)"; return; }
        std::vector<double> key{1.0, p.polarity, p.beta, p.vto, p.lambda, p.gamma, p.phi, p.isat, p.vt, p.cgso, p.cgdo, p.cgbo, p.czbd, p.czbdsw, p.czbs, p.czbssw, p.mj, p.mjsw, p.pb, p.fc, p.isats,
                                (double)p.level, p.vbi, p.leff, p.weff, p.coxf, p.mu, p.nfs, p.nsub, p.xd, p.xj, p.ld, p.delta, p.ucrit, p.uexp, p.vmax, p.neff, p.eta, p.theta, p.kappa, p.alpha, p.kv, p.nv, p.nc, p.gamma1, p.sigma, p.lambda1};
        const unsigned t = table(std::move(key), as[n[3]], [&](double vb, float a, float h, unsigned g, F4* o) { return sampleMos(p, vb, a, h, g, o); });
        c.parts.push_back({kFet, t, {as[n[0]], as[n[1]], as[n[2]], as[n[3]]}, 0});
    });
    if (!why.empty()) return why;
    c.plan.transistors = c.parts.size() - before;
    sim.forEachJunction(nl, [&](const CircuitSim::Junction& j) {
        if (!why.empty()) return;
        const auto& d = *j.d;
        if (d.heat || d.card.qp() || d.card.rswGiven) { why = d.instanceName + ": a diode with self-heating, soft recovery or its own sidewall resistance"; return; }
        std::vector<double> key{2.0, d.card.rs};  // (alike where its current and charge are)
        sim.withDiodeModel(d, 0.0, [&](const auto& m) { for (double v : {-0.5, 0.3, 0.55}) { const auto e = diode_iq(v, m); key.push_back(e.first); key.push_back(e.second); } return 0; });
        const unsigned t = table(std::move(key), as[j.n[1]], [&](double, float a, float h, unsigned n, F4* o) { return sampleDiode(sim, d, a, h, n, o); });
        c.parts.push_back({kFet, t, {as[j.n[0]], as[j.n[1]], as[j.n[1]], as[j.n[1]]}, 0});
    });
    if (!why.empty()) return why;
    for (const auto& sl : slots) {
        for (const auto& r : sl.blk->resistors) c.parts.push_back({kRes, 0, {as[sl.map(r.nodeTerminal1)], as[sl.map(r.nodeTerminal2)], 0, 0}, (float)(1e3 / r.resistance_ohms)});
        for (const auto& k : sl.blk->capacitors) c.parts.push_back({kCap, 0, {as[sl.map(k.nodePlate1)], as[sl.map(k.nodePlate2)], 0, 0}, (float)(k.capacitance_farads * 1e15)});
    }
    std::vector<int> up = as;
    auto free = [&](int n) { return held[n] < 0; };
    // two nodes with less than a tenth of an ohm between them are one (a wire's marker, a probe): a milliamp drops 0.1 mV there
    for (const auto& e : c.parts)
        if (e.what == kRes && e.value >= 1e4f) {
            const int a = root(up, e.n[0]), b = root(up, e.n[1]);
            if (a != b && (free(a) || free(b))) (free(a) ? up[a] : up[b]) = free(a) ? b : a;  // (the held one stands for both)
        }
    for (int n = 0; n <= G; ++n) as[n] = root(up, n);
    for (auto& e : c.parts) for (int k = 0; k < terms(e); ++k) e.n[k] = as[e.n[k]];
    c.parts.erase(std::remove_if(c.parts.begin(), c.parts.end(), [](const Circuit::Part& e) { return e.what != kFet && e.n[0] == e.n[1]; }), c.parts.end());
    if (std::any_of(c.parts.begin(), c.parts.end(), [](const Circuit::Part& e) { return e.what == kRes; })) {
        std::vector<char> keep(G + 1, 0);
        if (asked) for (int n : *asked) keep[as[n + 1]] = 1;
        reduceWires(c.parts, c.plan.tables, c.plan.cells, free, keep, as);
    }
    for (int n = 1; n <= G; ++n) if (as[n] != n) held[n] = 0;  // (not a node of its own)
    std::iota(up.begin(), up.end(), 0);
    // blocks: what a channel or a resistor joins
    for (const auto& e : c.parts) {
        const int a = e.n[0], b = e.what == kFet ? e.n[2] : e.n[1];
        if ((e.what == kFet || e.what == kRes) && free(a) && free(b)) up[root(up, a)] = root(up, b);
    }
    // A group too large to solve at once (the cells along a memory's bit line, a shared switched supply) is cut at the nodes
    // most channels meet: each such node is a block by itself, and sees the channels that meet there as currents and
    // conductances, as any block sees what lies outside it.
    std::vector<char> cut(G + 1, 0);
    {
        std::vector<int> size(G + 1, 0);
        for (int n = 1; n <= G; ++n) if (free(n)) ++size[root(up, n)];
        std::vector<std::vector<int>> next;
        std::vector<char> large(G + 1, 0);
        bool any = false;
        for (int n = 1; n <= G; ++n) if (free(n) && size[root(up, n)] > 16) large[n] = 1, any = true;
        if (any) {
            next.resize(G + 1);
            for (const auto& e : c.parts) {
                const int a = e.n[0], b = e.what == kFet ? e.n[2] : e.n[1];
                if ((e.what == kFet || e.what == kRes) && a != b && free(a) && free(b) && large[a]) next[a].push_back(b), next[b].push_back(a);
            }
            std::vector<std::vector<int>> todo;
            std::vector<char> seen(G + 1, 0);
            auto reach = [&](int from) {
                std::vector<int> g{from};
                seen[from] = 1;
                for (size_t i = 0; i < g.size(); ++i) for (int m : next[g[i]]) if (!seen[m] && !cut[m]) seen[m] = 1, g.push_back(m);
                return g;
            };
            for (int n = 1; n <= G; ++n) if (large[n] && !seen[n]) todo.push_back(reach(n));
            while (!todo.empty()) {
                const auto g = std::move(todo.back());
                todo.pop_back();
                size_t most = 0;
                auto degree = [&](int n) { size_t d = 0; for (int m : next[n]) d += !cut[m]; return d; };
                for (int n : g) most = std::max(most, degree(n));
                std::vector<int> out;
                if (most > 4) { for (int n : g) if (2 * degree(n) > most) out.push_back(n); }
                else for (size_t i = 15; i < g.size(); i += 16) out.push_back(g[i]);  // a long chain: every sixteenth, as met from its end
                for (int n : out) cut[n] = 1;
                for (int n : g) seen[n] = 0;
                for (int n : g) if (!cut[n] && !seen[n]) if (auto part = reach(n); part.size() > 16) todo.push_back(std::move(part));
            }
        }
    }
    std::vector<int> blockOf, where(c.parts.size());  // where: the block that works an element out; -1: all its nodes are held
    std::vector<unsigned> first, list;
    int blocks = 0;
    for (bool again = true; again;) {
    again = false;
    // nodes a resistor joins are cut together, and are one block: swept apart, a small resistor would take for ever
    for (bool more = true; more;) {
        more = false;
        for (const auto& e : c.parts) if (e.what == kRes && free(e.n[0]) && free(e.n[1]) && cut[e.n[0]] != cut[e.n[1]]) cut[e.n[0]] = cut[e.n[1]] = 1, more = true;
    }
    std::iota(up.begin(), up.end(), 0);
    for (const auto& e : c.parts) {
        const int a = e.n[0], b = e.what == kFet ? e.n[2] : e.n[1];
        if (free(a) && free(b) && (e.what == kRes || (e.what == kFet && !cut[a] && !cut[b]))) up[root(up, a)] = root(up, b);
    }
    blockOf.assign(G + 1, -1);
    std::fill(where.begin(), where.end(), -1);
    blocks = 0;
    for (int n = 1; n <= G; ++n) if (free(n)) { const int r = root(up, n); if (blockOf[r] < 0) blockOf[r] = blocks++; }
    for (int n = 1; n <= G; ++n) if (free(n)) blockOf[n] = blockOf[root(up, n)];
    for (size_t i = 0; i < c.parts.size(); ++i) {
        const auto& e = c.parts[i];
        const int ends[2] = {e.n[0], e.what == kFet ? e.n[2] : e.n[1]};
        int cuts = 0;
        // a capacitor between two blocks is one of its own: a long wire couples to too many others
        if ((e.what == kCap || e.what == kGm) && free(ends[0]) && free(ends[1]) && blockOf[ends[0]] != blockOf[ends[1]]) { where[i] = blocks++; continue; }
        for (int n : ends) {
            if (!free(n)) continue;
            if (!cut[n]) { where[i] = blockOf[n]; break; }
            ++cuts;
        }
        if (where[i] >= 0) continue;
        if (cuts && e.what != kFet) where[i] = blockOf[free(ends[0]) ? ends[0] : ends[1]];
        else if (cuts) where[i] = blocks++;  // by itself, a block with no node of its own: a cut node would read too many
        else if (e.what == kFet) for (int k : {1, 3}) if (free(e.n[k])) { where[i] = blockOf[e.n[k]]; break; }
    }
    first.assign(blocks + 1, 0);
    for (int b : where) if (b >= 0) ++first[b + 1];
    std::partial_sum(first.begin(), first.end(), first.begin());
    list.resize(first[blocks]);
    { auto next = first; for (size_t i = 0; i < c.parts.size(); ++i) if (where[i] >= 0) list[next[where[i]]++] = (unsigned)i; }
    // one that reads too many nodes outside it is cut up too: its channels then stand by themselves
    std::vector<int> outside;
    for (int b = 0; b < blocks; ++b) {
        if (first[b + 1] - first[b] < 12) continue;
        outside.clear();
        for (unsigned i = first[b]; i < first[b + 1]; ++i) {
            const auto& e = c.parts[list[i]];
            for (int k = 0; k < terms(e); ++k) if (e.n[k] && blockOf[e.n[k]] != b && (free(e.n[k]) || c.driven[held[e.n[k]]].moves)) outside.push_back(e.n[k]);
        }
        std::sort(outside.begin(), outside.end());
        if (std::unique(outside.begin(), outside.end()) - outside.begin() <= 32) continue;
        for (unsigned i = first[b]; i < first[b + 1]; ++i) for (int n : {c.parts[list[i]].n[0], c.parts[list[i]].n[2], c.parts[list[i]].n[1]}) if (free(n) && blockOf[n] == b && !cut[n]) cut[n] = 1, again = true;
    }
    }
    std::vector<unsigned> nodeFirst(blocks + 1, 0), nodeList;
    for (int n = 1; n <= G; ++n) if (free(n)) ++nodeFirst[blockOf[n] + 1];
    std::partial_sum(nodeFirst.begin(), nodeFirst.end(), nodeFirst.begin());
    nodeList.resize(nodeFirst[blocks]);
    { auto next = nodeFirst; for (int n = 1; n <= G; ++n) if (free(n)) nodeList[next[blockOf[n]]++] = (unsigned)n; }
    // kinds: the blocks whose elements are joined alike. A block's nodes and pins are numbered as its elements name them.
    struct Hash { size_t operator()(const std::vector<unsigned>& v) const { size_t h = 1469598103934665603ull; for (unsigned x : v) h = (h ^ x) * 1099511628211ull; return h; } };
    std::unordered_map<std::vector<unsigned>, unsigned, Hash> kinds;
    struct Found { unsigned kind; std::vector<unsigned> nodes, pins; std::vector<float> values; };
    std::vector<unsigned> kindOf(blocks), nodesAll, pinsAll;       // per block, in order: its nodes, its pins (global)
    std::vector<float> valuesAll;
    std::vector<size_t> nodesAt(blocks), pinsAt(blocks), valuesAt(blocks);
    std::vector<int> local(G + 1, -1);
    nodesAll.reserve(nodeList.size());
    auto nameOf = [&](int g) { return g < (int)nl.nodeNames.size() ? nl.nodeNames[g] : std::string("node ") + std::to_string(g); };
    for (int b = 0; b < blocks; ++b) {
        nodesAt[b] = nodesAll.size(); pinsAt[b] = pinsAll.size(); valuesAt[b] = valuesAll.size();
        const unsigned n = nodeFirst[b + 1] - nodeFirst[b];
        if (n > 32) return "a group of " + std::to_string(n) + " nodes is joined through resistors (at most 32), at " + nameOf((int)nodeList[nodeFirst[b]]);
        std::vector<unsigned> sig, pins;
        unsigned own = 0, value = 0;
        auto name = [&](int g) -> unsigned {
            if (!free(g) && !c.driven[held[g]].moves) return kFixed | (unsigned)held[g];
            if (local[g] >= 0) return (unsigned)local[g];
            if (free(g) && blockOf[g] == b) { local[g] = (int)own++; nodesAll.push_back((unsigned)g); }
            else { local[g] = (int)(n + pins.size()); pins.push_back((unsigned)g); }
            return (unsigned)local[g];
        };
        for (unsigned i = first[b]; i < first[b + 1]; ++i) {
            const auto& e = c.parts[list[i]];
            sig.push_back(e.what);
            if (e.what == kFet) sig.push_back(e.table);
            else { sig.push_back(value++); valuesAll.push_back(e.value); }
            for (int k = 0; k < terms(e); ++k) sig.push_back(name(e.n[k]));
        }
        for (unsigned i = nodeFirst[b]; i < nodeFirst[b + 1]; ++i) name((int)nodeList[i]);  // (those no element of its own names)
        for (size_t i = nodesAt[b]; i < nodesAll.size(); ++i) local[nodesAll[i]] = -1;
        for (unsigned g : pins) local[g] = -1;
        if (pins.size() > 32) return "a group of transistors reads " + std::to_string(pins.size()) + " nodes outside it (at most 32), at " + nameOf((int)(n ? nodeList[nodeFirst[b]] : pins[0]));
        pinsAll.insert(pinsAll.end(), pins.begin(), pins.end());
        sig.push_back(n); sig.push_back((unsigned)pins.size());
        const auto [it, isNew] = kinds.emplace(std::move(sig), (unsigned)c.plan.kinds.size());
        if (isNew) {
            Kind k{};
            k.n = n; k.p = (unsigned)pins.size(); k.at = (unsigned)c.plan.elements.size(); k.elements = first[b + 1] - first[b]; k.each = value;
            const auto& s = it->first;
            for (size_t i = 0, e = 0, all = k.elements; e < all; ++e) {
                Element el{s[i], s[i + 1], {0, 0, 0, 0}, 1.0f};
                const int terms = el.what == kFet || el.what == kGm ? 4 : 2;
                for (int t = 0; t < terms; ++t) el.ref[t] = s[i + 2 + t];
                i += 2 + terms;
                bool had = false;
                for (size_t o = k.at; el.what == kFet && !had && o < c.plan.elements.size(); ++o) {
                    auto& x = c.plan.elements[o];
                    if (x.what == kFet && x.table == el.table && std::equal(x.ref, x.ref + 4, el.ref)) x.times += 1, had = true;
                }
                if (!had) c.plan.elements.push_back(el);
            }
            k.elements = (unsigned)c.plan.elements.size() - k.at;
            c.plan.kinds.push_back(k);
        }
        kindOf[b] = it->second;
        ++c.plan.kinds[it->second].count;
    }
    // the kinds in order of their size, so that a size's blocks are numbered together
    {
        std::vector<unsigned> order(c.plan.kinds.size()), to(order.size());
        std::iota(order.begin(), order.end(), 0u);
        for (auto& k : c.plan.kinds) k.size = (unsigned)fast::sizeOf(k);
        std::stable_sort(order.begin(), order.end(), [&](unsigned a, unsigned b) { return c.plan.kinds[a].size < c.plan.kinds[b].size; });
        std::vector<Kind> sorted;
        for (unsigned i = 0; i < order.size(); ++i) { to[order[i]] = i; sorted.push_back(c.plan.kinds[order[i]]); }
        c.plan.kinds = std::move(sorted);
        for (auto& k : kindOf) k = to[k];
        unsigned first = 0;
        for (auto& k : c.plan.kinds) { k.first = first; first += k.count; }
        for (unsigned i = 0; i < c.plan.kinds.size(); ++i) c.plan.kindOf.insert(c.plan.kindOf.end(), c.plan.kinds[i].count, i);
    }
    // plan nodes: kind by kind, block by block
    c.at.assign(G + 1, 0);
    unsigned nodes = 0, pins = 0, values = 0;
    for (auto& k : c.plan.kinds) { k.nodes = nodes; k.pins = pins; k.values = values; nodes += k.n * k.count; pins += k.p * k.count; values += k.each * k.count; }
    c.plan.nodes = nodes; c.plan.driven = (unsigned)c.driven.size();
    for (size_t i = 0; i < c.driven.size(); ++i) c.at[c.driven[i].global] = nodes + (unsigned)i;
    for (auto& e : c.plan.elements) for (auto& r : e.ref) if (r & kFixed) r = kFixed | (nodes + (r & ~kFixed));
    std::vector<unsigned> seen(c.plan.kinds.size(), 0), index(blocks);
    for (int b = 0; b < blocks; ++b) {
        const Kind& k = c.plan.kinds[kindOf[b]];
        index[b] = seen[kindOf[b]]++;
        for (unsigned i = 0; i < k.n; ++i) c.at[nodesAll[nodesAt[b] + i]] = k.nodes + index[b] * k.n + i;
    }
    for (int n = 1; n <= G; ++n) if (as[n] != n) c.at[n] = c.at[as[n]];
    c.plan.pins.resize(pins); c.plan.values.resize(values);
    c.plan.fanAt.assign(nodes + 1, 0);
    for (int b = 0; b < blocks; ++b) {
        const Kind& k = c.plan.kinds[kindOf[b]];
        for (unsigned i = 0; i < k.p; ++i) c.plan.pins[k.pins + index[b] * k.p + i] = c.at[pinsAll[pinsAt[b] + i]];
        for (unsigned i = 0; i < k.each; ++i) c.plan.values[k.values + index[b] * k.each + i] = valuesAll[valuesAt[b] + i];
    }
    for (unsigned g : c.plan.pins) if (g < nodes) ++c.plan.fanAt[g + 1];
    std::partial_sum(c.plan.fanAt.begin(), c.plan.fanAt.end(), c.plan.fanAt.begin());
    c.plan.slotOf.assign(pins, 0);
    { auto next = c.plan.fanAt; for (unsigned i = 0; i < pins; ++i) if (c.plan.pins[i] < nodes) c.plan.slotOf[i] = next[c.plan.pins[i]]++; }
    return "";
}

std::string CircuitSim::fastTransient(TensorNetlist& netlist, double step, double stop, bool uic, bool gpu, const std::vector<int>* nodes, const std::vector<int>* branches,
                                      const std::function<bool(const SolverStep&)>& onPoint, std::string& backend, std::string& why) {
    const auto clock = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const double t0 = clock();
    why.clear();
    if (step == 0.0) step = stop / 50.0;
    if (!(step > 0.0) || !(stop > 0.0)) return "Transient needs step >= 0 and stop time > 0.";
    applyOptions(netlist.environment);
    osdiFatal_.clear();
    Circuit c;
    if (why = planOf(*this, netlist, stop, nodes, branches, c); !why.empty()) return "";
    std::unique_ptr<fast::Backend> on;
    std::string noGpu;
    // a GPU is worth its calls from some hundred thousand transistors on, in a browser, whose threads are fewer and slower, from
    // some ten thousand (TREESPICE_FAST_GPU: that number)
#ifdef __EMSCRIPTEN__
    constexpr double enough = 20000;
#else
    constexpr double enough = 150000;
#endif
    if (gpu && c.plan.transistors >= fast::env("TREESPICE_FAST_GPU", enough)) {
        if (nodes && branches && branches->empty()) for (int n : *nodes) c.plan.watch.push_back(c.at[n + 1]);
        else { c.plan.watch.resize(c.plan.nodes); std::iota(c.plan.watch.begin(), c.plan.watch.end(), 0u); }
        on = fast::gpuBackend(c.plan, noGpu);
        if (on && (!std::getenv("TREESPICE_FAST_GPU") || std::getenv("TREESPICE_FAST_BUSY"))) on = fast::eitherBackend(c.plan, std::move(on));
    }
    if (!on) on = fast::cpuBackend(c.plan);
    const double tPlan = clock();
    if (fast::env("TREESPICE_FAST_STATS", 0) > 2)
        for (const auto& k : c.plan.kinds) std::fprintf(stderr, "kind: size %u, %u nodes, %u pins, %u elements, %u blocks\n", k.size, k.n, k.p, k.elements, k.count);
    const size_t N = c.plan.nodes, D = c.driven.size();
    const int talk = (int)fast::env("TREESPICE_FAST_STATS", 0);

    std::vector<float> held(D), v(N + D, 0.0f);
    std::vector<double> value(D, 0.0);
    auto drive = [&](double t, bool op) {
        for (size_t i = 1; i < D; ++i) {
            const auto& d = c.driven[i];
            if (d.cur) { value[i] = (op ? tranOpValue(*d.cur, d.cur->current_A) : waveformValue(*d.cur, d.cur->current_A, t)) / d.most; held[i] = (float)value[i]; continue; }
            value[i] = value[d.on] + d.sign * (op ? tranOpValue(*d.src, d.src->voltage_V) : waveformValue(*d.src, d.src->voltage_V, t));
            held[i] = (float)value[i];
        }
    };
    drive(0.0, true);
    std::copy(held.begin(), held.end(), v.begin() + N);

    // the start: the nodes' given values, the general path's operating point where .ic forces some, or settled here
    const auto stopped = [] { if (acutesim::stopAll().load(std::memory_order_relaxed)) throw std::runtime_error("Cancelled."); };  // (as the general path's solves do)
    fast::Step s{};
    s.gmin = (float)(gmin_ * 1e3); s.limit = 0.3f; s.nodes = (unsigned)N; s.c0 = 1; s.eps = 1e-4f;
    int settled = 0;
    // (a small circuit's too: a latch nothing has set yet then starts as the general path's does)
    bool general = !uic && (!netlist.nodeICs.empty() || N <= (size_t)fast::env("TREESPICE_FAST_OP", 64));
    const bool forced = !netlist.nodeICs.empty();
    if (uic) { for (const auto& [n, x] : netlist.nodeICs) if (n > 0 && n <= netlist.numGlobalNodes && c.at[n] < N) v[c.at[n]] = (float)x; }
    auto fromGeneral = [&]() -> std::string {
        if (std::string e = beginTransient(netlist, step, false, stop); !e.empty()) return e;
        for (int n = 1; n <= netlist.numGlobalNodes; ++n) if (c.at[n] < N) v[c.at[n]] = (float)lastSolution_[n - 1];
        return "";
    };
    if (general) {
        if (std::string e = fromGeneral(); !e.empty()) { if (forced) return e; general = false; }
    }
    const bool fromRest = !uic && !general;
    const size_t left = fromRest ? fast::Cpu::inOrder(c.plan, v, s.gmin) : 0;
    if (talk && fromRest) std::fprintf(stderr, "start: %zu of %zu blocks left to settle together, %.3f s\n", left, c.plan.kindOf.size(), clock() - tPlan);
    on->begin(v, s);
    bool moving0 = false;
    std::vector<float> was;
    auto worstOf = [&] {  // which node moved most over the last ten points
        const float* x = on->last();
        size_t w = 0;
        if (was.size() == N) for (size_t i = 0; i < N; ++i) if (std::fabs(x[i] - was[i]) > std::fabs(x[w] - was[w])) w = i;
        if (was.size() == N) for (int n = 1; n <= netlist.numGlobalNodes; ++n) if (c.at[n] == w) std::fprintf(stderr, "    %s %.3f -> %.3f\n", n < (int)netlist.nodeNames.size() ? netlist.nodeNames[n].c_str() : "?", was[w], x[w]);
        was.assign(x, x + N);
    };
    if (fromRest) {
        // from nothing (or, all of it, from there) with the supplies on, in time, with steps as long as the sweeps bear: what a latch falls to is a state
        // it can hold, where sweeps without its charge would swing its two sides for ever
        double h = left ? 1.0 : 1e6;
        s.errScale = 1;
        s.all = 1;
        moving0 = true;
        for (int step0 = 0; step0 < 4000 && moving0; ++step0) {
            stopped();
            s.a0 = (float)(1 / h); s.a1 = (float)(-1 / h); ++s.id;
            auto r = on->sweep(s, held.data(), 6);
            int n = 6;
            for (; r.awake && n < 42; n += 4) r = on->sweep(s, nullptr, 4);
            settled += n;
            if (talk > 1 && step0 % 10 == 0) std::fprintf(stderr, "start %d: %.3g ps, %d sweeps, %u awake, moved %.3g, %.2f s\n", step0, h, n, r.awake, r.error, clock() - tPlan), worstOf();
            if (r.awake) { h *= 0.25; if (h < 1e-4) { why = "the circuit does not settle at its start"; return ""; } continue; }
            on->accept(s);
            moving0 = !((h >= 1e6 && r.error < 1e-5f) || (step0 > 200 && h >= 5e4 && r.error < 5e-3f));  // (or only leakage still moves some node, by 5 mV in 50 ns or more)
            h = std::min(1e6, h * (n <= 14 ? 4 : n <= 26 ? 1.5 : 1));
        }
        if (moving0) std::cerr << "Warning: .options fast: the circuit still moves with its sources at rest (an oscillator?); the transient starts from where it is\n";
    }
    const double tStart = clock(), before = on->solved;

    // what leaves each source: its nodes' currents, from the tables at the accepted points
    std::vector<double> railQ[3];
    for (auto& q : railQ) q.assign(D, 0.0);
    auto rails = [&](const float* x, std::vector<double>& I, std::vector<double>& Q) {
        constexpr int parts = 64;
        std::vector<std::vector<double>> sums(parts, std::vector<double>(2 * D, 0.0));
        const size_t n = c.parts.size();
        parallelFor(parts, 1e3 * n, [&](int w) {
            for (size_t i = n * w / parts; i < n * (w + 1) / parts; ++i) {
                const auto& e = c.parts[i];
                const int terms = ::terms(e);
                unsigned at[4];
                bool any = false;
                for (int t = 0; t < terms; ++t) { at[t] = c.at[e.n[t]]; any = any || at[t] >= N; }
                if (!any) continue;
                double f[4] = {}, q[4] = {};
                if (e.what == kFet) {
                    const float b = x[at[3]];
                    const auto m = fast::fet(c.plan.tables[e.table], c.plan.cells.data(), x[at[0]] - b, x[at[1]] - b, x[at[2]] - b);
                    for (int t = 0; t < 3; ++t) { f[t] = m.i[t]; q[t] = m.q[t]; f[3] -= f[t]; q[3] -= q[t]; }
                } else if (e.what == kGm) { f[0] = e.value * ((double)x[at[2]] - x[at[3]]); f[1] = -f[0]; }
                else { double* y = e.what == kRes ? f : q; y[0] = e.value * ((double)x[at[0]] - x[at[1]]); y[1] = -y[0]; }
                for (int t = 0; t < terms; ++t) if (at[t] >= N) { sums[w][at[t] - N] += f[t]; sums[w][D + at[t] - N] += q[t]; }
            }
        });
        I.assign(D, 0.0); Q.assign(D, 0.0);
        for (const auto& p : sums) for (size_t i = 0; i < D; ++i) { I[i] += p[i]; Q[i] += p[D + i]; }
    };

    SolverStep point;
    point.stats.converged = true;
    point.topologyHash = netlist.globalBlock.topologyHash;
    point.nodeVoltages.assign(netlist.numGlobalNodes, 0.0);
    point.branchCurrents.assign(branchCount(netlist), 0.0);
    std::vector<double> railI, railNow;
    auto give = [&](double t, double a0, double a1, double a2) {
        const float* x = on->last();
        point.time = t * 1e-12;
        if (nodes) for (int n : *nodes) point.nodeVoltages[n] = x[c.at[n + 1]];
        else for (int n = 1; n <= netlist.numGlobalNodes; ++n) point.nodeVoltages[n - 1] = x[c.at[n]];
        if (!branches || !branches->empty()) {
            rails(x, railI, railNow);
            for (size_t i = D; i-- > 1;) {
                const auto& d = c.driven[i];
                double out = railI[i] + a0 * railNow[i] + a1 * railQ[0][i] + a2 * railQ[1][i];  // mA from the node into the circuit
                railI[i] = d.cur ? 0.0 : out;
            }
            // a source standing on another's node carries what that one's nodes draw too
            std::vector<double> through(D, 0.0);
            for (size_t i = D; i-- > 1;) { if (c.driven[i].cur) continue; through[i] += railI[i]; through[c.driven[i].on] += through[i]; point.branchCurrents[c.driven[i].branch] = -c.driven[i].sign * through[i] * 1e-3; }
            std::swap(railQ[1], railQ[0]);
            railQ[0] = railNow;
        }
        return !onPoint || onPoint(point);
    };
    if (!give(0.0, 0, 0, 0)) return "Cancelled.";

    // the steps
    const double end = stop * 1e12, ps = 1e12, hMax = (tranMaxStep > 0.0 ? tranMaxStep : std::min(step, stop / 50.0)) * ps, hMin = step * ps * 1e-9;
    std::vector<const VoltageSource*> moving;
    std::vector<const CurrentSource*> pulsing;
    for (const auto& d : c.driven) if (d.cur && d.moves) pulsing.push_back(d.cur);
    for (const auto& d : c.driven) if (d.src && !(d.src->type.empty() || d.src->type == "DC")) moving.push_back(d.src);
    auto corner = [&](double t) {
        double best = std::numeric_limits<double>::infinity();
        for (const auto* m : pulsing) best = std::min(best, nextBreakpoint(*m, std::max(t, t + 5e-5 * hMax) / ps) * ps);
        for (const auto* m : moving) best = std::min(best, nextBreakpoint(*m, std::max(t, t + 5e-5 * hMax) / ps) * ps);
        return best;
    };
    const double span = [&] { double a = 0, b = 0; for (size_t i = 0; i < D; ++i) if (!c.driven[i].cur) a = std::min(a, value[i]), b = std::max(b, value[i]); return std::max(b - a, 0.1); }();
    const double tol = fast::env("TREESPICE_FAST_TOL", 2.0) * reltol_ * span, settle = fast::env("TREESPICE_FAST_SETTLE", 0.1) * tol;
    s.limit = (float)(0.25 * span);
    s.eps = (float)settle;
    double t = 0, h = std::min(step, stop / 100.0) * ps / 100.0, h1 = 0, h2 = 0;
    int past = 0, sweeps = 4;
    bool lost = false;
    long accepted = 0, swept = 0, redone = 0, unsettled = 0;
    while (end - t > hMin) {
        stopped();
        const double next = corner(t), target = std::min(end, next);
        const bool lands = t + h * 1.0001 >= target;
        const double want = h;
        if (lands) h = target - t;
        else if (t + 2 * h > target) h = (target - t) / 2;
        // BDF2 over uneven steps, BE after a corner
        double a0, a1, a2 = 0;
        if (past >= 2) {
            const double w = h / h1;
            a0 = (1 + 2 * w) / (1 + w) / h; a1 = -(1 + w) / h; a2 = w * w / (1 + w) / h;
            const double x = h, p = h1, q = h1 + h2;  // the parabola through the last three points
            s.c0 = (float)((x + p) * (x + q) / (p * q)); s.c1 = (float)(-x * (x + q) / (p * (q - p))); s.c2 = (float)(x * (x + p) / (q * (q - p)));
            s.errScale = (float)((1 + w) / (1 + 2 * w) * h / (h + h1 + h2));
        } else {
            a0 = 1 / h; a1 = -a0;
            const double w = h1 > 0 ? h / h1 : 0.0;
            s.c0 = (float)(1 + w); s.c1 = (float)-w; s.c2 = 0;
            s.errScale = past ? (float)(h / (h + h1)) : 0.0f;
        }
        s.line = h1 > 0 ? (float)(h / h1) : 0.0f;
        s.a0 = (float)a0; s.a1 = (float)a1; s.a2 = (float)a2;
        drive((t + h) / ps, false);
        ++s.id;
        s.all = accepted == 0 || lost;  // (what a step given up on left awake)
        lost = false;
        auto r = on->sweep(s, held.data(), sweeps);
        int n = sweeps;
        for (; r.awake && n < 60; n += 3) r = on->sweep(s, nullptr, 3);
        if (talk > 1 && (accepted + redone + unsettled) % 50 == 0) std::fprintf(stderr, "t %.4g ps: step %.3g, %d sweeps, %u awake, error %.3g, %.2f s\n", t, h, n, r.awake, r.error, clock() - tStart), worstOf();
        swept += n;
        sweeps = std::max(3, n > sweeps ? n : sweeps - 1);
        if (r.awake) { ++unsettled; lost = true; h *= 0.35; if (h < hMin) return "Transient step failed to converge at t=" + std::to_string(t) + " ps (fast)."; continue; }
        if (r.error > 2.0 * tol) { ++redone; h *= std::max(0.2, 0.8 * std::pow(tol / r.error, past >= 2 ? 1.0 / 3 : 0.5)); if (h < hMin) return "Transient timestep too small at t=" + std::to_string(t) + " ps (fast)."; continue; }
        on->accept(s);
        t = lands ? target : t + h;
        ++accepted;
        if (!give(t, a0, a1, a2)) return "Cancelled.";
        h2 = h1; h1 = h; past = std::min(past + 1, 2);
        const double grow = r.error > 0 ? 0.85 * std::pow(tol / r.error, past >= 2 ? 1.0 / 3 : 0.5) : 2.0;
        h = std::min(hMax, std::max(h * std::min(2.0, std::max(0.3, grow)), lands ? std::min(want, hMax) * 0.5 : 0.0));
        if (lands && next <= end) { past = 0; h = std::min({want, hMax, corner(t) - t}) * 0.1; }
    }
    backend = on->name() + " (fast: " + std::to_string(c.plan.transistors) + " transistors in " + std::to_string([&] { size_t b = 0; for (const auto& k : c.plan.kinds) b += k.count; return b; }()) + " blocks of " +
              std::to_string(c.plan.kinds.size()) + " kinds)" + (noGpu.empty() ? "" : ", no GPU: " + noGpu);
    if (talk)
        std::fprintf(stderr, "fast: %s; %zu nodes, %zu tables (%.0f MB); plan %.3f s, start %.3f s (%d sweeps%s), steps %.3f s: %ld steps, %ld sweeps, %ld redone, %ld unsettled; %.3g transistor-steps/s, %.2g evaluations a transistor a step\n", backend.c_str(), N,
                     c.plan.tables.size(), c.plan.cells.size() * 16e-6, tPlan - t0, tStart - tPlan, settled, general ? ", general" : moving0 ? ", still moving" : "", clock() - tStart, accepted, swept, redone, unsettled, c.plan.transistors * accepted / (clock() - tStart), (on->solved - before) / c.plan.transistors / std::max(1l, accepted));
    return "";
}
