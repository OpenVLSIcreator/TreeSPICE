// The fast transient's arithmetic (fast_transient.cpp), the same source on the CPU and in Metal (fast_metal.mm): one
// block of transistors a call, 32 bits. Units V, mA, mS, fF, ps, so that no number is near the ends of 32 bits.
//
// A block is the nodes joined through channels and resistors. Its own nodes are solved together by Newton; what lies
// outside (the gates it reads, the supplies) is taken as the last sweep left it, and what it draws from there it leaves
// in its slots, as a current and a charge and their slopes, for the block that owns the node. All blocks of a sweep are
// solved at the same time. A sweep takes only the blocks near which something moved since they were last solved: most of a
// chip rests most of the time.
#pragma once
#ifdef __METAL_VERSION__
#include <metal_stdlib>
#define FAST_BUF const device
#define FAST_OUT device
#define FAST_ONE constant
#define FAST_TMP thread
typedef metal::float4 F4;
typedef metal::float2 F2;
#else
#include <algorithm>
#include <cmath>
#define FAST_BUF const
#define FAST_OUT
#define FAST_ONE const
#define FAST_TMP
#if defined(__clang__) || defined(__GNUC__)
typedef float F4 __attribute__((vector_size(16)));
#else
struct F4 { float x[4]; float& operator[](int i) { return x[i]; } float operator[](int i) const { return x[i]; } };
inline F4 operator+(F4 a, F4 b) { for (int i = 0; i < 4; ++i) a.x[i] += b.x[i]; return a; }
inline F4 operator-(F4 a, F4 b) { for (int i = 0; i < 4; ++i) a.x[i] -= b.x[i]; return a; }
inline F4 operator*(F4 a, float s) { for (int i = 0; i < 4; ++i) a.x[i] *= s; return a; }
#endif
struct F2 { float x, y; };
#endif

namespace fast {
using ::F2;
using ::F4;

// A reference to a node's voltage: a block's own unknown [0, n), one of its pins [n, n + p), or kFixed | a node the same
// for every block of the kind (a supply)
constexpr FAST_ONE unsigned kFixed = 0x80000000u;
constexpr FAST_ONE unsigned kFet = 0, kRes = 1, kCap = 2, kGm = 3;  // (kGm: a current from the first node to the second, by the voltage from the fourth to the third)

struct Kind {             // blocks alike: the same elements joined the same way
    unsigned n, p;        // own nodes, pins
    unsigned count;       // blocks
    unsigned first;       // the first one among all blocks
    unsigned size;        // which of kSizes it is solved as
    unsigned at, elements;
    unsigned nodes;       // block i's own nodes: nodes + i * n ...
    unsigned pins;        // its pins and slots: pins + i * p ...
    unsigned values, each;  // its resistors' conductances and capacitors: values + i * each ...
};
struct Element { unsigned what, table; unsigned ref[4]; float times; };  // kFet: d g s b, `times` of them in parallel; kRes, kCap: two nodes, kGm: four, table: which of the block's values
struct Table { float lo, inv; unsigned n, at; };  // a transistor sampled over (vd, vg, vs) from its bulk: n points an axis, from lo, 1 / spacing
struct Step {
    float a0, a1, a2;     // dQ/dt = a0 Q + a1 Q(last) + a2 Q(the one before)
    float gmin, limit;    // leak of each node; the most a node moves in one Newton step
    float c0, c1, c2;     // the guess: c0 v(last) + c1 v(before) + c2 v(the one before that)
    float errScale;       // |solution - guess| * errScale is the step's error
    float eps;            // a node that moved less than this since its readers last looked has not moved
    unsigned nodes;       // unknown nodes
    unsigned all;         // wake every block at the guess
    unsigned id;          // of this step
    unsigned still;       // the sweep works out the slots only, and no node moves
    float line;           // the guess on a straight line: v(last) + line (v(last) - v(before))
};
struct Mem {  // everything, as a backend holds it
    // the plan
    FAST_BUF Kind* kinds; FAST_BUF unsigned* kindOf; FAST_BUF Element* elements; FAST_BUF Table* tables; FAST_BUF F4* cells; FAST_BUF float* values;
    FAST_BUF unsigned* pins; FAST_BUF unsigned* fanAt; FAST_BUF unsigned* slotOf;
    // by node: the voltage now, at the last three points, and as solved by the sweep under way; the charge at the last two points; the part of it
    // in the owner's elements; the voltage its readers know; the slopes of its current and charge to its own voltage
    FAST_OUT float* v; FAST_OUT float* l0; FAST_OUT float* l1; FAST_OUT float* l2; FAST_OUT float* next;
    FAST_OUT float* q0; FAST_OUT float* q1; FAST_OUT float* own; FAST_OUT float* seen; FAST_OUT F2* slope;
    FAST_OUT unsigned* moved; FAST_OUT unsigned* pulled; FAST_OUT unsigned* solved;  // the sweep in which it last moved, or another block's draw on it changed; the step its owner was last solved in
    // by slot, node g's at fanAt[g] ... fanAt[g + 1] - 1 and a pin's at slotOf: current, charge (at 0 V), and their slopes to the pin's voltage
    // (nextSlots: by pin)
    FAST_OUT F4* slots; FAST_OUT F4* nextSlots;
    FAST_OUT unsigned* changed;  // by block: which of its slots the sweep under way changes
};

// A transistor's currents and charges into d, g, s at vd, vg, vs from its bulk, and their slopes: the sample cell's eight corners
struct Fet { F4 i, q, id, ig, is, qd, qg, qs; };
inline Fet fet(FAST_BUF Table& t, FAST_BUF F4* cells, float vd, float vg, float vs) {
    const float top = float(t.n) - 1.001f;
    float x = (vd - t.lo) * t.inv, y = (vg - t.lo) * t.inv, z = (vs - t.lo) * t.inv;
    // outside the samples: the edge cell carried on
#ifdef __METAL_VERSION__
    const unsigned a = unsigned(metal::clamp(x, 0.0f, top)), b = unsigned(metal::clamp(y, 0.0f, top)), c = unsigned(metal::clamp(z, 0.0f, top));
#else
    const unsigned a = unsigned(std::min(std::max(x, 0.0f), top)), b = unsigned(std::min(std::max(y, 0.0f), top)), c = unsigned(std::min(std::max(z, 0.0f), top));
#endif
    x -= float(a); y -= float(b); z -= float(c);
    const unsigned n = t.n, o = t.at + 2u * ((a * n + b) * n + c), dy = 2u * n, dx = 2u * n * n;
    Fet f;
    for (unsigned k = 0; k < 2u; ++k) {
        const F4 p00 = cells[o + k], p01 = cells[o + 2u + k], p10 = cells[o + dy + k], p11 = cells[o + dy + 2u + k];
        const F4 q00 = cells[o + dx + k], q01 = cells[o + dx + 2u + k], q10 = cells[o + dx + dy + k], q11 = cells[o + dx + dy + 2u + k];
        const F4 s00 = p01 - p00, s01 = p11 - p10, s10 = q01 - q00, s11 = q11 - q10;  // along vs
        const F4 v00 = p00 + s00 * z, v01 = p10 + s01 * z, v10 = q00 + s10 * z, v11 = q10 + s11 * z;
        const F4 g0 = v01 - v00, g1 = v11 - v10;                                       // along vg
        const F4 w0 = v00 + g0 * y, w1 = v10 + g1 * y;
        const F4 d = w1 - w0, v = w0 + d * x, g = g0 + (g1 - g0) * x;
        const F4 e0 = s00 + (s01 - s00) * y, e1 = s10 + (s11 - s10) * y, s = e0 + (e1 - e0) * x;
        if (k == 0u) { f.i = v; f.id = d * t.inv; f.ig = g * t.inv; f.is = s * t.inv; }
        else { f.q = v; f.qd = d * t.inv; f.qg = g * t.inv; f.qs = s * t.inv; }
    }
    return f;
}

// Sums what every element of block `b` draws from each of its nodes: own[] (wi times the current and wq times the charge) and its slopes
// over the own nodes J (row by row, n + 1 wide, the last column left free), the charge's own slopes cap[], and the pins' currents and charges
template <int N, int P>
inline void draw(FAST_TMP const Mem& m, FAST_BUF Kind& k, unsigned b, FAST_TMP const float* x, float wi, float wq, FAST_TMP float* own, FAST_TMP float* J, FAST_TMP float* cap, FAST_TMP F4* pin) {
    const unsigned n = k.n, w = n + 1u;
    for (unsigned r = 0; r < n; ++r) own[r] = 0.0f;
    if (J) {
        for (unsigned r = 0; r < n * w; ++r) J[r] = 0.0f;
        for (unsigned r = 0; r < n; ++r) cap[r] = 0.0f;
        for (unsigned r = 0; r < k.p; ++r) for (int c = 0; c < 4; ++c) pin[r][c] = 0.0f;
    }
    for (unsigned e = 0; e < k.elements; ++e) {
        FAST_BUF Element& el = m.elements[k.at + e];
        const unsigned terms = el.what == kFet || el.what == kGm ? 4u : 2u;
        float u[4], fi[4], fq[4], gi[4][4], gq[4][4];
        for (unsigned t = 0; t < terms; ++t) u[t] = el.ref[t] & kFixed ? m.v[el.ref[t] & ~kFixed] : x[el.ref[t]];
        if (el.what == kFet) {
            Fet f = fet(m.tables[el.table], m.cells, u[0] - u[3], u[1] - u[3], u[2] - u[3]);
            if (el.times != 1.0f) { f.i = f.i * el.times; f.q = f.q * el.times; f.id = f.id * el.times; f.ig = f.ig * el.times; f.is = f.is * el.times; f.qd = f.qd * el.times; f.qg = f.qg * el.times; f.qs = f.qs * el.times; }
            fi[3] = -(f.i[0] + f.i[1] + f.i[2]); fq[3] = -(f.q[0] + f.q[1] + f.q[2]);
            for (int t = 0; t < 3; ++t) {
                fi[t] = f.i[t]; fq[t] = f.q[t];
                gi[t][0] = f.id[t]; gi[t][1] = f.ig[t]; gi[t][2] = f.is[t]; gi[t][3] = -(f.id[t] + f.ig[t] + f.is[t]);
                gq[t][0] = f.qd[t]; gq[t][1] = f.qg[t]; gq[t][2] = f.qs[t]; gq[t][3] = -(f.qd[t] + f.qg[t] + f.qs[t]);
            }
            for (int c = 0; c < 4; ++c) { gi[3][c] = -(gi[0][c] + gi[1][c] + gi[2][c]); gq[3][c] = -(gq[0][c] + gq[1][c] + gq[2][c]); }
        } else if (el.what == kGm) {
            const float c = m.values[k.values + b * k.each + el.table];
            for (int t = 0; t < 4; ++t) { fi[t] = fq[t] = 0.0f; for (int o = 0; o < 4; ++o) gi[t][o] = gq[t][o] = 0.0f; }
            fi[0] = c * (u[2] - u[3]); fi[1] = -fi[0];
            gi[0][2] = gi[1][3] = c; gi[0][3] = gi[1][2] = -c;
        } else {
            const float c = m.values[k.values + b * k.each + el.table], i = el.what == kRes ? c : 0.0f, q = c - i;
            fi[0] = i * (u[0] - u[1]); fi[1] = -fi[0]; fq[0] = q * (u[0] - u[1]); fq[1] = -fq[0];
            gi[0][0] = gi[1][1] = i; gi[0][1] = gi[1][0] = -i; gq[0][0] = gq[1][1] = q; gq[0][1] = gq[1][0] = -q;
        }
        for (unsigned t = 0; t < terms; ++t) {
            const unsigned r = el.ref[t];
            if (r & kFixed) continue;
            if (r < n) {
                own[r] += wi * fi[t] + wq * fq[t];
                if (J) for (unsigned c = 0; c < terms; ++c) if (el.ref[c] < n) { J[r * w + el.ref[c]] += wi * gi[t][c] + wq * gq[t][c]; if (el.ref[c] == r) cap[r] += gq[t][c]; }
            } else if (J) {
                pin[r - n][0] += fi[t]; pin[r - n][1] += fq[t];
                for (unsigned c = 0; c < terms; ++c) if (el.ref[c] == r) { pin[r - n][2] += gi[t][c]; pin[r - n][3] += gq[t][c]; }
            }
        }
    }
}

inline float size(float x) { return x < 0.0f ? -x : x; }

// Whether block `b` has something to do in sweep `sweep`: a node it reads moved, or what others draw from its own changed, in the one before
inline bool wakes(FAST_TMP const Mem& m, unsigned block, unsigned sweep) {
    FAST_BUF Kind& k = m.kinds[m.kindOf[block]];
    const unsigned b = block - k.first, was = sweep - 1u;
    for (unsigned r = 0; r < k.n; ++r) { const unsigned g = k.nodes + b * k.n + r; if (m.moved[g] == was || m.pulled[g] == was) return true; }
    for (unsigned r = 0; r < k.p; ++r) if (m.moved[m.pins[k.pins + b * k.p + r]] == was) return true;
    return false;
}

// Solve block `block` once (one Newton step): its nodes to `next`, its slots to `nextSlots`, and which of these matter
template <int N, int P>
inline void relax(FAST_TMP const Mem& m, FAST_ONE Step& s, unsigned block) {
    FAST_BUF Kind& k = m.kinds[m.kindOf[block]];
    const unsigned n = k.n, w = n + 1u, b = block - k.first, base = k.nodes + b * n, pins = k.pins + b * k.p;
    float x[N + P], own[N], J[N * (N + 1)], past[N], cap[N];
    F4 pin[P];
    for (unsigned r = 0; r < n; ++r) x[r] = m.v[base + r];
    for (unsigned r = 0; r < k.p; ++r) x[n + r] = m.v[m.pins[pins + r]];
    draw<N, P>(m, k, b, x, 1.0f, s.a0, own, J, cap, pin);
    for (unsigned r = 0; r < n; ++r) {
        const unsigned g = base + r;
        float load = own[r] + s.a1 * m.q0[g] + s.a2 * m.q1[g] + s.gmin * x[r], slope = s.gmin;
        for (unsigned j = m.fanAt[g]; j < m.fanAt[g + 1u]; ++j) {
            const F4 o = m.slots[j];
            const float d = o[2] + s.a0 * o[3];
            load += o[0] + s.a0 * o[1] + d * x[r]; slope += d; cap[r] += o[3];
        }
        past[r] = load;
        J[r * w + r] += slope;
        J[r * w + n] = -load;
        m.own[g] = J[r * w + r]; m.slope[g].y = cap[r];  // (slope.x is being read by other blocks: commit moves it there)
    }
    // no pivoting: each node's capacitance over the step is on the diagonal
    for (unsigned c = 0; c < n; ++c) {
        const float d = 1.0f / J[c * w + c];
        for (unsigned r = c + 1u; r < n; ++r) {
            const float f = J[r * w + c] * d;
            if (f != 0.0f) for (unsigned j = c + 1u; j <= n; ++j) J[r * w + j] -= f * J[c * w + j];
        }
    }
    for (unsigned c = n; c-- > 0u;) {
        float y = J[c * w + n];
        for (unsigned j = c + 1u; j < n; ++j) y -= J[c * w + j] * own[j];
        own[c] = y / J[c * w + c];  // the move
    }
    for (unsigned r = 0; r < n; ++r) {
        float d = own[r];
        if (!(d <= s.limit)) d = s.limit;  // (a NaN too)
        if (d < -s.limit) d = -s.limit;
        m.next[base + r] = x[r] + d;
    }
    unsigned bits = 0u;
    for (unsigned r = 0; r < k.p; ++r) {
        const unsigned g = m.pins[pins + r];
        if (g >= s.nodes) continue;
        F4 o = pin[r];
        const float v = x[n + r];
        o[0] -= o[2] * v; o[1] -= o[3] * v;
        const F4 d = o - m.slots[m.slotOf[pins + r]];
        const float share = float(m.fanAt[g + 1u] - m.fanAt[g]) + 1.0f;  // (what all the slots of a node may together leave untold)
        if (s.still || !(size(d[0] + s.a0 * d[1] + (d[2] + s.a0 * d[3]) * v) * share <= s.eps * m.slope[g].x)) { bits |= 1u << r; m.nextSlots[pins + r] = o; }
    }
    m.changed[block] = bits;
}

// After every block of the sweep is solved: its results become what the others see
inline void commit(FAST_TMP const Mem& m, FAST_ONE Step& s, unsigned block, unsigned sweep) {
    FAST_BUF Kind& k = m.kinds[m.kindOf[block]];
    const unsigned b = block - k.first;
    for (unsigned r = 0; r < k.n; ++r) {
        const unsigned g = k.nodes + b * k.n + r;
        m.solved[g] = s.id;
        m.slope[g].x = m.own[g];
        if (s.still) continue;
        const float x = m.next[g];
        m.v[g] = x;
        if (!(size(x - m.seen[g]) <= s.eps)) { m.seen[g] = x; m.moved[g] = sweep; }
    }
    unsigned bits = m.changed[block];
    for (unsigned r = 0; bits; ++r, bits >>= 1u) if (bits & 1u) { const unsigned i = k.pins + b * k.p + r; m.slots[m.slotOf[i]] = m.nextSlots[i]; m.pulled[m.pins[i]] = sweep; }
}

// The charge in block `block`'s elements on its own nodes, at the voltages now
template <int N, int P>
inline void charge(FAST_TMP const Mem& m, unsigned block) {
    FAST_BUF Kind& k = m.kinds[m.kindOf[block]];
    const unsigned b = block - k.first;
    float x[N + P], own[N];
    for (unsigned r = 0; r < k.n; ++r) x[r] = m.v[k.nodes + b * k.n + r];
    for (unsigned r = 0; r < k.p; ++r) x[k.n + r] = m.v[m.pins[k.pins + b * k.p + r]];
    draw<N, P>(m, k, b, x, 0.0f, 1.0f, own, (FAST_TMP float*)0, (FAST_TMP float*)0, (FAST_TMP F4*)0);
    for (unsigned r = 0; r < k.n; ++r) m.own[k.nodes + b * k.n + r] = own[r];
}

// by node
// (the parabola through three points makes seven times as much of what each of them is off, so a circuit at rest would keep waking itself:
// a line where the two are as good as the same)
inline float bend(FAST_TMP const Mem& m, FAST_ONE Step& s, unsigned i) { return s.c0 * m.l0[i] + s.c1 * m.l1[i] + s.c2 * m.l2[i] - (m.l0[i] + s.line * (m.l0[i] - m.l1[i])); }
inline float guess(FAST_TMP const Mem& m, FAST_ONE Step& s, unsigned i) {
    const float b = bend(m, s, i);
    return m.l0[i] + s.line * (m.l0[i] - m.l1[i]) + (size(b) > 2.0f * s.eps ? b : 0.0f);
}
inline void start(FAST_TMP const Mem& m, FAST_ONE Step& s, unsigned i, unsigned sweep) {  // a step's: to the guess (the driven ones are at their new values already)
    const float x = i < s.nodes ? guess(m, s, i) : m.v[i];
    m.v[i] = x;
    if (s.all || !(size(x - m.seen[i]) <= s.eps)) { m.seen[i] = x; m.moved[i] = sweep; }
    // charge that others drove into it through their capacitances in the last step: its block holds the current that was, and
    // has to be solved once more when they stop
    else if (i < s.nodes && size(m.q0[i] - m.q1[i] - m.slope[i].y * (m.l0[i] - m.l1[i])) > s.eps * m.slope[i].y) m.pulled[i] = sweep;
    // nor is a node left to drift before the way it drifts has settled: at a slope that was only its return to rest it would go past it, and back
    else if (i < s.nodes && m.solved[i] + 1u == s.id && size(bend(m, s, i)) > 0.004f * s.eps) m.pulled[i] = sweep;
}
// the charge of a node whose block was solved is summed anew; one that only drifted carries on along its slope
inline float settled(FAST_TMP const Mem& m, FAST_ONE Step& s, unsigned g) {
    const float v = m.v[g];
    if (m.solved[g] != s.id) return m.q0[g] + m.slope[g].y * (v - m.l0[g]);
    float q = m.own[g];
    for (unsigned j = m.fanAt[g]; j < m.fanAt[g + 1u]; ++j) { const F4 o = m.slots[j]; q += o[1] + o[3] * v; }
    return q;
}

}  // namespace fast
