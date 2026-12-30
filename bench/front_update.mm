// front_update -- the front update C -= A*B (A: n x k, B: k x n) in every arithmetic a front could use on Apple
// silicon: time, and error against a double-double reference. Decides which kernels the solver gets.
//
//   clang++ -std=c++17 -O3 -ffp-contract=off -frounding-math -fobjc-arc -DACUTESIM_THREADS_ENABLED -I. \
//       bench/front_update.mm -o build/front_update -framework Accelerate -framework Metal \
//       -framework MetalPerformanceShaders -framework Foundation
//   TREESPICE_THREADS=1 build/front_update <k, 0: square> <kernel,kernel,...|all> <n> [n ...]
//
// Matrices are row-major. "err" is max |C - Cexact| / ((|C0| + |A||B|) eps) over 64 sampled entries (1 = one FP64
// rounding); "err_bad" the same with entries spread over 1e-8..1e8, as conductances in a circuit are.
// "ms" includes every conversion; "core_ms" is the GPU kernel alone, or on one CPU thread the INT8 products alone.
#include "math/worker_pool.h"
#include <Accelerate/Accelerate.h>
#include <Foundation/Foundation.h>
#include <Metal/Metal.h>
#include <MetalPerformanceShaders/MetalPerformanceShaders.h>
#include <arm_neon.h>
#include <arm_sme.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

struct Job { int n, k; const double *A, *B; double* C; };
double g_products = 0.0;  // INT8 on one CPU thread: seconds in the products alone
bool oneThread() { static const bool b = !WorkerPool::get().parallel(); return b; }

template <class F> void par(int n, F&& f) {
    if (n > 1 && WorkerPool::get().parallel() && WorkerPool::get().tryRun(n, std::function<void(int)>(std::ref(f)))) return;
    for (int i = 0; i < n; ++i) f(i);
}

// ---- 1. today's loop: one rank-1 update per pivot -------------------------------------------------------------
void rank1(const Job& j) {
    const int slabs = j.n >= 128 ? 40 : 1;
    par(slabs, [&](int s) {
        const int r0 = (int)((long)j.n * s / slabs), r1 = (int)((long)j.n * (s + 1) / slabs);
        for (int p = 0; p < j.k; ++p)
            for (int r = r0; r < r1; ++r) {
                const double l = j.A[(size_t)r * j.k + p];
                if (l == 0.0) continue;
                const double* b = j.B + (size_t)p * j.n;
                double* c = j.C + (size_t)r * j.n;
                for (int x = 0; x < j.n; ++x) c[x] -= l * b[x];
            }
    });
}

// ---- packed kernels: C is updated in k order, so without FMA the bits are rank1's -----------------------------
template <int MR, int NR> void packA(const double* A, int lda, int m, int k, double* out) {
    for (int i = 0; i < m; i += MR)
        for (int p = 0; p < k; ++p)
            for (int q = 0; q < MR; ++q) *out++ = i + q < m ? A[(size_t)(i + q) * lda + p] : 0.0;
}
template <int NR> void packB(const double* B, int ldb, int n, int k, double* out) {
    for (int p = 0; p < k; ++p)
        for (int q = 0; q < NR; ++q) out[p * NR + q] = q < n ? B[(size_t)p * ldb + q] : 0.0;
}

template <bool FMA> void neon6x8(int k, const double* a, const double* b, double* c, size_t ldc) {
    float64x2_t v[6][4];
    for (int i = 0; i < 6; ++i) for (int q = 0; q < 4; ++q) v[i][q] = vld1q_f64(c + i * ldc + 2 * q);
    for (int p = 0; p < k; ++p, a += 6, b += 8) {
        const float64x2_t b0 = vld1q_f64(b), b1 = vld1q_f64(b + 2), b2 = vld1q_f64(b + 4), b3 = vld1q_f64(b + 6);
        const float64x2_t a0 = vld1q_f64(a), a1 = vld1q_f64(a + 2), a2 = vld1q_f64(a + 4);
#define ROW(i, av, l) \
        if (FMA) { v[i][0] = vfmsq_laneq_f64(v[i][0], b0, av, l); v[i][1] = vfmsq_laneq_f64(v[i][1], b1, av, l); \
                   v[i][2] = vfmsq_laneq_f64(v[i][2], b2, av, l); v[i][3] = vfmsq_laneq_f64(v[i][3], b3, av, l); } \
        else { v[i][0] = vsubq_f64(v[i][0], vmulq_laneq_f64(b0, av, l)); v[i][1] = vsubq_f64(v[i][1], vmulq_laneq_f64(b1, av, l)); \
               v[i][2] = vsubq_f64(v[i][2], vmulq_laneq_f64(b2, av, l)); v[i][3] = vsubq_f64(v[i][3], vmulq_laneq_f64(b3, av, l)); }
        ROW(0, a0, 0) ROW(1, a0, 1) ROW(2, a1, 0) ROW(3, a1, 1) ROW(4, a2, 0) ROW(5, a2, 1)
#undef ROW
    }
    for (int i = 0; i < 6; ++i) for (int q = 0; q < 4; ++q) vst1q_f64(c + i * ldc + 2 * q, v[i][q]);
}

// 16 x 16 in four ZA tiles, SVL 512
__arm_locally_streaming __arm_new("za") __attribute__((target("sme2,sme-f64f64")))
void sme16x16(int k, const double* a, const double* b, double* c, size_t ldc) {
    const svbool_t t = svptrue_b64();
    for (uint32_t i = 0; i < 8; ++i) {
        svld1_hor_za64(0, i, t, c + i * ldc);       svld1_hor_za64(1, i, t, c + i * ldc + 8);
        svld1_hor_za64(2, i, t, c + (i + 8) * ldc); svld1_hor_za64(3, i, t, c + (i + 8) * ldc + 8);
    }
    for (int p = 0; p < k; ++p, a += 16, b += 16) {
        const svfloat64_t a0 = svld1_f64(t, a), a1 = svld1_f64(t, a + 8), b0 = svld1_f64(t, b), b1 = svld1_f64(t, b + 8);
        svmops_za64_f64_m(0, t, t, a0, b0); svmops_za64_f64_m(1, t, t, a0, b1);
        svmops_za64_f64_m(2, t, t, a1, b0); svmops_za64_f64_m(3, t, t, a1, b1);
    }
    for (uint32_t i = 0; i < 8; ++i) {
        svst1_hor_za64(0, i, t, c + i * ldc);       svst1_hor_za64(1, i, t, c + i * ldc + 8);
        svst1_hor_za64(2, i, t, c + (i + 8) * ldc); svst1_hor_za64(3, i, t, c + (i + 8) * ldc + 8);
    }
}

template <int MR, int NR, class K> void packed(const Job& j, K&& kern) {
    constexpr int KC = 256;
    const int n = j.n, bp = (n + NR - 1) / NR;
    static std::vector<double> pb;
    for (int k0 = 0; k0 < j.k; k0 += KC) {
        const int kc = std::min(KC, j.k - k0);
        if (pb.size() < (size_t)bp * NR * kc) pb.resize((size_t)bp * NR * kc);
        double* const PB = pb.data();
        const int pt = n >= 128 ? std::min(bp, 40) : 1;
        par(pt, [&](int s) {
            for (int q = (int)((long)bp * s / pt); q < (int)((long)bp * (s + 1) / pt); ++q)
                packB<NR>(j.B + (size_t)k0 * n + q * NR, n, std::min(NR, n - q * NR), kc, PB + (size_t)q * NR * kc);
        });
        const int MC = std::max(MR, std::min(96 / MR * MR, n)), blocks = (n + MC - 1) / MC;
        auto body = [&](int s) {
            alignas(64) thread_local double pa[96 * KC];
            const int r0 = s * MC, m = std::min(MC, n - r0);
            packA<MR, NR>(j.A + (size_t)r0 * j.k + k0, j.k, m, kc, pa);
            for (int q = 0; q < bp; ++q)
                for (int i = 0; i < m; i += MR) {
                    double* c = j.C + (size_t)(r0 + i) * n + q * NR;
                    const int mr = std::min(MR, m - i), nr = std::min(NR, n - q * NR);
                    if (mr == MR && nr == NR) { kern(kc, pa + (size_t)i * kc, PB + (size_t)q * NR * kc, c, (size_t)n); continue; }
                    double t[MR * NR] = {};
                    for (int x = 0; x < mr; ++x) std::memcpy(t + x * NR, c + (size_t)x * n, nr * sizeof(double));
                    kern(kc, pa + (size_t)i * kc, PB + (size_t)q * NR * kc, t, (size_t)NR);
                    for (int x = 0; x < mr; ++x) std::memcpy(c + (size_t)x * n, t + x * NR, nr * sizeof(double));
                }
        };
        if (blocks > 1) par(blocks, body); else body(0);
    }
}

void accelerate(const Job& j) {
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans, j.n, j.n, j.k, -1.0, j.A, j.k, j.B, j.n, 1.0, j.C, j.n);
}

// ---- 2. FP64 from INT8 residues (Ozaki scheme II, arXiv 2609.37693): 16 coprime moduli, product ~ 2^124.6 -----
constexpr int kMod[16] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193};
struct Crt { unsigned __int128 Mi[16], M; int inv[16], pow15[16][4]; };  // pow15[i][l] = 2^(15 l) mod m_i
const Crt& crt() {
    static const Crt c = [] {
        Crt r{}; r.M = 1;
        for (int m : kMod) r.M *= (unsigned)m;
        for (int i = 0; i < 16; ++i) {
            const int m = kMod[i];
            r.Mi[i] = r.M / (unsigned)m;
            const int a = (int)(r.Mi[i] % (unsigned)m);
            for (int x = 1; x < m; ++x) if (a * x % m == 1) r.inv[i] = x;
            for (int l = 0, p = 1; l < 4; ++l, p = p * 32768 % m) r.pow15[i][l] = p;
        }
        return r;
    }();
    return c;
}
inline int alphaBits(int k) { return std::min(60, (123 - (int)std::ceil(std::log2((double)k))) / 2); }

// x (len values, |x| <= 2^alpha) -> signed residues of modulus i, stride 1
void residues(const int64_t* x, int len, int i, int8_t* out) {
    const Crt& c = crt();
    const int m = kMod[i];
    const float inv = 1.0f / m;
    const int p1 = c.pow15[i][1], p2 = c.pow15[i][2], p3 = c.pow15[i][3];
    for (int t = 0; t < len; ++t) {
        const int64_t v = x[t];
        // balanced so that the last limb keeps the sign
        const int s = (int)(v & 32767) + (int)((v >> 15) & 32767) * p1 + (int)((v >> 30) & 32767) * p2 + (int)(v >> 45) * p3;
        int r = s - m * (int)std::lrintf((float)s * inv);
        r -= r > 127 ? m : 0; r += r < -128 ? m : 0;
        out[t] = (int8_t)r;
    }
}

void i8mm8x8(int k8, const int8_t* a, const int8_t* b, int32_t* acc) __attribute__((target("i8mm")));
void i8mm8x8(int k8, const int8_t* a, const int8_t* b, int32_t* acc) {  // k8 groups of 8; acc 8 x 8
    int32x4_t v[4][4];
    for (auto& r : v) for (auto& x : r) x = vdupq_n_s32(0);
    for (int p = 0; p < k8; ++p, a += 64, b += 64) {
        const int8x16_t b0 = vld1q_s8(b), b1 = vld1q_s8(b + 16), b2 = vld1q_s8(b + 32), b3 = vld1q_s8(b + 48);
        for (int i = 0; i < 4; ++i) {
            const int8x16_t ai = vld1q_s8(a + 16 * i);
            v[i][0] = vmmlaq_s32(v[i][0], ai, b0); v[i][1] = vmmlaq_s32(v[i][1], ai, b1);
            v[i][2] = vmmlaq_s32(v[i][2], ai, b2); v[i][3] = vmmlaq_s32(v[i][3], ai, b3);
        }
    }
    for (int i = 0; i < 4; ++i)
        for (int q = 0; q < 4; ++q) {
            vst1_s32(acc + (2 * i) * 8 + 2 * q, vget_low_s32(v[i][q]));
            vst1_s32(acc + (2 * i + 1) * 8 + 2 * q, vget_high_s32(v[i][q]));
        }
}
__arm_locally_streaming __arm_new("za") __attribute__((target("sme2")))
void smopa32x32(int k4, const int8_t* a, const int8_t* b, int32_t* acc) {  // k4 groups of 4; acc 32 x 32
    const svbool_t t = svptrue_b8(), w = svptrue_b32();
    svzero_za();
    for (int p = 0; p < k4; ++p, a += 128, b += 128) {
        const svint8_t a0 = svld1_s8(t, a), a1 = svld1_s8(t, a + 64), b0 = svld1_s8(t, b), b1 = svld1_s8(t, b + 64);
        svmopa_za32_s8_m(0, t, t, a0, b0); svmopa_za32_s8_m(1, t, t, a0, b1);
        svmopa_za32_s8_m(2, t, t, a1, b0); svmopa_za32_s8_m(3, t, t, a1, b1);
    }
    for (uint32_t i = 0; i < 16; ++i) {
        svst1_hor_za32(0, i, w, acc + i * 32);        svst1_hor_za32(1, i, w, acc + i * 32 + 16);
        svst1_hor_za32(2, i, w, acc + (i + 16) * 32); svst1_hor_za32(3, i, w, acc + (i + 16) * 32 + 16);
    }
}

// Scaled integers of A (per row) and B (per column): |ai| <= 2^alpha
struct Scaled { std::vector<int64_t> a, b; std::vector<int> ea, eb; };  // a: n x k, b: n x k (B transposed)
void scale(const Job& j, Scaled& s) {
    const int n = j.n, k = j.k, al = alphaBits(k);
    s.a.resize((size_t)n * k); s.b.resize((size_t)n * k); s.ea.resize(n); s.eb.resize(n);
    const int parts = n >= 128 ? 40 : 1;
    par(parts, [&](int q) {
        std::vector<double> mx;
        const int r0 = (int)((long)n * q / parts), r1 = (int)((long)n * (q + 1) / parts);
        for (int r = r0; r < r1; ++r) {
            double m = 0.0;
            for (int p = 0; p < k; ++p) m = std::max(m, std::abs(j.A[(size_t)r * k + p]));
            s.ea[r] = m > 0.0 ? al - (std::ilogb(m) + 1) : 0;
            const double f = std::ldexp(1.0, s.ea[r]);
            for (int p = 0; p < k; ++p) s.a[(size_t)r * k + p] = std::llrint(j.A[(size_t)r * k + p] * f);
        }
        mx.assign(r1 - r0, 0.0);
        for (int p = 0; p < k; ++p) for (int c = r0; c < r1; ++c) mx[c - r0] = std::max(mx[c - r0], std::abs(j.B[(size_t)p * n + c]));
        for (int c = r0; c < r1; ++c) { s.eb[c] = mx[c - r0] > 0.0 ? al - (std::ilogb(mx[c - r0]) + 1) : 0; mx[c - r0] = std::ldexp(1.0, s.eb[c]); }
        for (int p = 0; p < k; ++p) for (int c = r0; c < r1; ++c) s.b[(size_t)c * k + p] = std::llrint(j.B[(size_t)p * n + c] * mx[c - r0]);
    });
}
inline double fromCrt(unsigned __int128 sum, double frac) {  // sum of y_i M_i, frac of y_i / m_i
    const __int128 x = (__int128)(sum - crt().M * (unsigned __int128)std::llrint(frac));
    return (double)x;
}

// MR x MR blocks, products grouped by G along k
template <int MR, int G, class K> void residueCpu(const Job& j, K&& kern) {
    const int n = j.n, k = j.k, kg = (k + G - 1) / G, blocks = (n + MR - 1) / MR;
    static Scaled s;
    scale(j, s);
    const Crt& c = crt();
    const size_t panel = (size_t)MR * kg * G;
    static std::vector<int8_t> ra, rb;  // [modulus][block][group][row][G]
    if (ra.size() < 16 * blocks * panel) { ra.resize(16 * blocks * panel); rb.resize(16 * blocks * panel); }
    auto pack = [&](const std::vector<int64_t>& x, std::vector<int8_t>& out) {
        par(blocks, [&](int q) {
            std::vector<int8_t> t(k);
            for (int i = 0; i < 16; ++i) {
                int8_t* o = out.data() + ((size_t)i * blocks + q) * panel;
                std::memset(o, 0, panel);
                for (int r = 0; r < MR && q * MR + r < n; ++r) {
                    residues(x.data() + (size_t)(q * MR + r) * k, k, i, t.data());
                    for (int p = 0; p < k; ++p) o[(size_t)(p / G) * MR * G + r * G + p % G] = t[p];
                }
            }
        });
    };
    pack(s.a, ra); pack(s.b, rb);
    par(blocks, [&](int q) {
        for (int z = 0; z < blocks; ++z) {
            alignas(64) unsigned __int128 sum[MR * MR];
            alignas(64) double frac[MR * MR];
            std::memset(sum, 0, sizeof sum); std::memset(frac, 0, sizeof frac);
            for (int i = 0; i < 16; ++i) {
                alignas(64) int32_t acc[MR * MR];
                const auto t0 = oneThread() ? Clock::now() : Clock::time_point();
                kern(kg, ra.data() + ((size_t)i * blocks + q) * panel, rb.data() + ((size_t)i * blocks + z) * panel, acc);
                if (oneThread()) g_products += since(t0);
                const int m = kMod[i];
                const double inv = 1.0 / m;
                alignas(64) int32_t y[MR * MR];
                for (int e = 0; e < MR * MR; ++e) {  // y = (acc mod m) * inv_i mod m, |y| <= m/2 + 1
                    const int r = acc[e] - m * (int)std::lrint(acc[e] * inv), v = r * c.inv[i];
                    y[e] = v - m * (int)std::lrint(v * inv);
                }
                for (int e = 0; e < MR * MR; ++e) { sum[e] += c.Mi[i] * (unsigned __int128)(__int128)y[e]; frac[e] += y[e] * inv; }
            }
            for (int r = 0; r < MR && q * MR + r < n; ++r)
                for (int x = 0; x < MR && z * MR + x < n; ++x)
                    j.C[(size_t)(q * MR + r) * n + z * MR + x] -=
                        std::ldexp(fromCrt(sum[r * MR + x], frac[r * MR + x]), -(s.ea[q * MR + r] + s.eb[z * MR + x]));
        }
    });
}

// ---- 3. GPU ---------------------------------------------------------------------------------------------------
// One threadgroup makes a 32 x 32 block of C: each of 64 threads a 4 x 4 tile; A and B stream through threadgroup
// memory 32 x 32 blocks at a time, so a value is read from a buffer once per block row / column.
const char* kMsl = R"(
#include <metal_stdlib>
using namespace metal;
struct P { uint n, k, m; };
#define TILE(T, LOADA, LOADB, ZERO, MAD, STORE) \
    threadgroup T ta[32][32]; threadgroup T tb[32][32]; T c[4][4]; \
    uint2 g0 = g * 32, o = uint2(t % 8, t / 8) * 4; \
    for (uint i = 0; i < 4; ++i) for (uint q = 0; q < 4; ++q) c[i][q] = ZERO; \
    for (uint k0 = 0; k0 < p.k; k0 += 32) { \
        for (uint e = t; e < 1024; e += 64) { uint i = e / 32, q = e % 32; \
            uint r = g0.y + i, kk = k0 + q; ta[i][q] = (r < p.n && kk < p.k) ? LOADA(r, kk) : ZERO; \
            uint k2 = k0 + i, x = g0.x + q; tb[i][q] = (k2 < p.k && x < p.n) ? LOADB(k2, x) : ZERO; } \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
        for (uint l = 0; l < 32; ++l) for (uint i = 0; i < 4; ++i) for (uint q = 0; q < 4; ++q) MAD(c[i][q], ta[o.y + i][l], tb[l][o.x + q]); \
        threadgroup_barrier(mem_flags::mem_threadgroup); \
    } \
    for (uint i = 0; i < 4; ++i) for (uint q = 0; q < 4; ++q) { uint r = g0.y + o.y + i, x = g0.x + o.x + q; if (r < p.n && x < p.n) STORE(r, x, c[i][q]); }
#define ARGS constant P& p [[buffer(3)]], uint2 g [[threadgroup_position_in_grid]], uint t [[thread_index_in_threadgroup]]

kernel void f32(device const float* A [[buffer(0)]], device const float* B [[buffer(1)]], device float* C [[buffer(2)]], ARGS) {
#define LA(r, q) A[(r) * p.k + (q)]
#define LB(r, q) B[(r) * p.n + (q)]
#define MADF(c, a, b) c = fma(a, b, c)
#define STF(r, x, v) C[(r) * p.n + (x)] -= v
    TILE(float, LA, LB, 0.0f, MADF, STF)
}
// (hi, lo) pairs: two-product by fma, then an accurate two-sum of the pairs
inline float2 dsadd(float2 a, float2 b) {
    float s = a.x + b.x, v = s - a.x, e = (a.x - (s - v)) + (b.x - v) + a.y + b.y;
    float h = s + e; return float2(h, e - (h - s));
}
inline float2 dsmad(float2 c, float2 a, float2 b) {
    float h = a.x * b.x, l = fma(a.x, b.x, -h) + (a.x * b.y + a.y * b.x);
    return dsadd(c, float2(h, l));
}
kernel void ds(device const float2* A [[buffer(0)]], device const float2* B [[buffer(1)]], device float2* C [[buffer(2)]], ARGS) {
#define MADD(c, a, b) c = dsmad(c, a, b)
#define STD(r, x, v) C[(r) * p.n + (x)] = dsadd(C[(r) * p.n + (x)], -v)
    TILE(float2, LA, LB, float2(0.0f), MADD, STD)
}
// One modulus per dispatch (p.m); residues are bytes, the sum is exact in int32
constant int kMod[16] = {256, 255, 253, 251, 247, 241, 239, 233, 229, 227, 223, 217, 211, 199, 197, 193};
kernel void i8(device const char* A [[buffer(0)]], device const char* B [[buffer(1)]], device short* C [[buffer(2)]],
               constant int* inv [[buffer(4)]], ARGS) {
#define LAI(r, q) short(A[(r) * p.k + (q)])
#define LBI(r, q) short(B[(r) * p.n + (q)])
    int m = kMod[p.m], iv = inv[p.m];
#define MADI(c, a, b) c += int(a) * int(b)
#define STI(r, x, v) { int y = ((v) % m) * iv % m; C[(r) * p.n + (x)] = short(y); }
    threadgroup short ta[32][32]; threadgroup short tb[32][32]; int c[4][4];
    uint2 g0 = g * 32, o = uint2(t % 8, t / 8) * 4;
    for (uint i = 0; i < 4; ++i) for (uint q = 0; q < 4; ++q) c[i][q] = 0;
    for (uint k0 = 0; k0 < p.k; k0 += 32) {
        for (uint e = t; e < 1024; e += 64) { uint i = e / 32, q = e % 32;
            uint r = g0.y + i, kk = k0 + q; ta[i][q] = (r < p.n && kk < p.k) ? LAI(r, kk) : short(0);
            uint k2 = k0 + i, x = g0.x + q; tb[i][q] = (k2 < p.k && x < p.n) ? LBI(k2, x) : short(0); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint l = 0; l < 32; ++l) for (uint i = 0; i < 4; ++i) for (uint q = 0; q < 4; ++q) MADI(c[i][q], ta[o.y + i][l], tb[l][o.x + q]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; ++i) for (uint q = 0; q < 4; ++q) { uint r = g0.y + o.y + i, x = g0.x + o.x + q; if (r < p.n && x < p.n) STI(r, x, c[i][q]); }
}
// The same products in FP32 arithmetic: |sum| <= 2^14 * 512 < 2^24 stays exact, reduced every 512 terms
kernel void i8f(device const char* A [[buffer(0)]], device const char* B [[buffer(1)]], device short* C [[buffer(2)]],
                constant int* inv [[buffer(4)]], ARGS) {
    int m = kMod[p.m], iv = inv[p.m];
    threadgroup float ta[32][32]; threadgroup float tb[32][32]; float c[4][4]; int s[4][4];
    uint2 g0 = g * 32, o = uint2(t % 8, t / 8) * 4;
    for (uint i = 0; i < 4; ++i) for (uint q = 0; q < 4; ++q) { c[i][q] = 0; s[i][q] = 0; }
    for (uint k0 = 0; k0 < p.k; k0 += 32) {
        for (uint e = t; e < 1024; e += 64) { uint i = e / 32, q = e % 32;
            uint r = g0.y + i, kk = k0 + q; ta[i][q] = (r < p.n && kk < p.k) ? float(A[r * p.k + kk]) : 0.0f;
            uint k2 = k0 + i, x = g0.x + q; tb[i][q] = (k2 < p.k && x < p.n) ? float(B[k2 * p.n + x]) : 0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint l = 0; l < 32; ++l) for (uint i = 0; i < 4; ++i) for (uint q = 0; q < 4; ++q) MADF(c[i][q], ta[o.y + i][l], tb[l][o.x + q]);
        if ((k0 & 511) == 480) for (uint i = 0; i < 4; ++i) for (uint q = 0; q < 4; ++q) { s[i][q] += int(c[i][q]); c[i][q] = 0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (uint i = 0; i < 4; ++i) for (uint q = 0; q < 4; ++q) { uint r = g0.y + o.y + i, x = g0.x + o.x + q; if (r < p.n && x < p.n) STI(r, x, s[i][q] + int(c[i][q])); }
}
// CRT: X = sum y_i M_i - round(sum y_i / m_i) M, mod 2^128, two's complement
kernel void rebuild(device const short* Y [[buffer(0)]], device ulong2* X [[buffer(1)]], constant ulong2* Mi [[buffer(2)]],
                    constant P& p [[buffer(3)]], uint e [[thread_position_in_grid]]) {
    ulong lo = 0, hi = 0; float f = 0;
    uint nn = p.n * p.n;
    for (uint i = 0; i < 17; ++i) {
        long y = i < 16 ? long(Y[i * nn + e]) : -long(rint(f));
        if (i < 16) f += float(y) / float(kMod[i]);
        ulong a = ulong(y), l = a * Mi[i].x, h = mulhi(a, Mi[i].x) + a * Mi[i].y - (y < 0 ? Mi[i].x : 0);
        lo += l; hi += h + (lo < l ? 1 : 0);
    }
    X[e] = ulong2(lo, hi);
}
)";

struct Gpu {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLComputePipelineState> f32, ds, i8, i8f, rebuild;
    id<MTLBuffer> buf[5];
    double kernelMs = 0;
    Gpu() {
        MTLCompileOptions* o = [MTLCompileOptions new];
        o.mathMode = MTLMathModeSafe;  // fast math would cancel the error terms of "ds"
        NSError* e = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kMsl] options:o error:&e];
        if (!lib) { std::fprintf(stderr, "%s\n", e.localizedDescription.UTF8String); std::exit(1); }
        auto pipe = [&](NSString* f) { return [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:f] error:nil]; };
        f32 = pipe(@"f32"); ds = pipe(@"ds"); i8 = pipe(@"i8"); i8f = pipe(@"i8f"); rebuild = pipe(@"rebuild");
    }
    id<MTLBuffer> need(int i, size_t bytes) {
        if (!buf[i] || buf[i].length < bytes) buf[i] = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        return buf[i];
    }
    void finish(id<MTLCommandBuffer> cb) {
        [cb commit]; [cb waitUntilCompleted];
        if (cb.error) { std::fprintf(stderr, "GPU: %s\n", cb.error.localizedDescription.UTF8String); std::exit(1); }
        kernelMs = (cb.GPUEndTime - cb.GPUStartTime) * 1e3;
    }
};
Gpu& gpu() { static Gpu g; return g; }
struct GP { uint32_t n, k, m; };

template <class F> void rows(int n, F&& f) {  // f(row0, row1) in parallel
    const int parts = n >= 128 ? 40 : 1;
    par(parts, [&](int s) { f((size_t)((long)n * s / parts), (size_t)((long)n * (s + 1) / parts)); });
}

void gpuF32(const Job& j, bool mps) {
    Gpu& g = gpu();
    const size_t n = j.n, k = j.k;
    float *a = (float*)g.need(0, n * k * 4).contents, *b = (float*)g.need(1, n * k * 4).contents, *c = (float*)g.need(2, n * n * 4).contents;
    rows(j.n, [&](size_t r0, size_t r1) {
        for (size_t i = r0 * k; i < r1 * k; ++i) { a[i] = (float)j.A[i]; b[i] = (float)j.B[i]; }
        for (size_t i = r0 * n; i < r1 * n; ++i) c[i] = (float)j.C[i];
    });
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    if (mps) {
        auto mat = [&](int i, size_t r, size_t cc) {
            return [[MPSMatrix alloc] initWithBuffer:g.buf[i] descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:r columns:cc rowBytes:cc * 4 dataType:MPSDataTypeFloat32]];
        };
        MPSMatrixMultiplication* mm = [[MPSMatrixMultiplication alloc] initWithDevice:g.dev transposeLeft:NO transposeRight:NO resultRows:n resultColumns:n interiorColumns:k alpha:-1.0 beta:1.0];
        [mm encodeToCommandBuffer:cb leftMatrix:mat(0, n, k) rightMatrix:mat(1, k, n) resultMatrix:mat(2, n, n)];
    } else {
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        GP p{(uint32_t)n, (uint32_t)k, 0};
        [e setComputePipelineState:g.f32];
        for (int i = 0; i < 3; ++i) [e setBuffer:g.buf[i] offset:0 atIndex:i];
        [e setBytes:&p length:sizeof p atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((n + 31) / 32, (n + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
    }
    g.finish(cb);
    rows(j.n, [&](size_t r0, size_t r1) { for (size_t i = r0 * n; i < r1 * n; ++i) j.C[i] = c[i]; });
}

void gpuDs(const Job& j) {
    Gpu& g = gpu();
    const size_t n = j.n, k = j.k;
    float *a = (float*)g.need(0, n * k * 8).contents, *b = (float*)g.need(1, n * k * 8).contents, *c = (float*)g.need(2, n * n * 8).contents;
    auto split = [](double v, float* o) { o[0] = (float)v; o[1] = (float)(v - o[0]); };
    rows(j.n, [&](size_t r0, size_t r1) {
        for (size_t i = r0 * k; i < r1 * k; ++i) { split(j.A[i], a + 2 * i); split(j.B[i], b + 2 * i); }
        for (size_t i = r0 * n; i < r1 * n; ++i) split(j.C[i], c + 2 * i);
    });
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    GP p{(uint32_t)n, (uint32_t)k, 0};
    [e setComputePipelineState:g.ds];
    for (int i = 0; i < 3; ++i) [e setBuffer:g.buf[i] offset:0 atIndex:i];
    [e setBytes:&p length:sizeof p atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake((n + 31) / 32, (n + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    [e endEncoding];
    g.finish(cb);
    rows(j.n, [&](size_t r0, size_t r1) { for (size_t i = r0 * n; i < r1 * n; ++i) j.C[i] = (double)c[2 * i] + c[2 * i + 1]; });
}

void gpuI8(const Job& j, bool viaFloat) {
    Gpu& g = gpu();
    const size_t n = j.n, k = j.k;
    static Scaled s;
    scale(j, s);
    int8_t *a = (int8_t*)g.need(0, 16 * n * k).contents, *b = (int8_t*)g.need(1, 16 * n * k).contents;
    g.need(2, 16 * n * n * 2); g.need(4, n * n * 16);
    rows(j.n, [&](size_t r0, size_t r1) {
        std::vector<int8_t> t(k);
        for (size_t r = r0; r < r1; ++r)
            for (int i = 0; i < 16; ++i) {
                residues(s.a.data() + r * k, (int)k, i, a + (i * n + r) * k);
                residues(s.b.data() + r * k, (int)k, i, t.data());
                for (size_t q = 0; q < k; ++q) b[(i * k + q) * n + r] = t[q];
            }
    });
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:viaFloat ? g.i8f : g.i8];
    int32_t inv[16];
    for (int i = 0; i < 16; ++i) inv[i] = crt().inv[i];
    [e setBytes:inv length:sizeof inv atIndex:4];
    for (int i = 0; i < 16; ++i) {
        GP p{(uint32_t)n, (uint32_t)k, (uint32_t)i};
        [e setBuffer:g.buf[0] offset:i * n * k atIndex:0];
        [e setBuffer:g.buf[1] offset:i * n * k atIndex:1];
        [e setBuffer:g.buf[2] offset:i * n * n * 2 atIndex:2];
        [e setBytes:&p length:sizeof p atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((n + 31) / 32, (n + 31) / 32, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    unsigned __int128 mi[17];
    for (int i = 0; i < 16; ++i) mi[i] = crt().Mi[i];
    mi[16] = crt().M;
    GP p{(uint32_t)n, (uint32_t)k, 0};
    [e setComputePipelineState:g.rebuild];
    [e setBuffer:g.buf[2] offset:0 atIndex:0];
    [e setBuffer:g.buf[4] offset:0 atIndex:1];
    [e setBytes:mi length:sizeof mi atIndex:2];
    [e setBytes:&p length:sizeof p atIndex:3];
    [e dispatchThreads:MTLSizeMake(n * n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    g.finish(cb);
    const __int128* X = (const __int128*)g.buf[4].contents;
    rows(j.n, [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r)
            for (size_t c = 0; c < n; ++c) j.C[r * n + c] -= std::ldexp((double)X[r * n + c], -(s.ea[r] + s.eb[c]));
    });
}

// ---- driver ---------------------------------------------------------------------------------------------------
struct Problem {
    int n, k; std::vector<double> A, B, C; std::vector<int> at; std::vector<double> hi, lo, scale;
    Problem(int n, int k, bool bad) : n(n), k(k), A((size_t)n * k), B((size_t)n * k), C((size_t)n * n) {
        std::mt19937_64 g(n * 31 + k + bad);
        std::uniform_real_distribution<double> u(-1, 1), e(-8, 8);
        for (auto* v : {&A, &B, &C}) for (double& x : *v) x = bad ? u(g) * std::pow(10.0, e(g)) : u(g);
        for (int s = 0; s < 64; ++s) {
            const int r = (int)(g() % n), c = (int)(g() % n);
            double h = C[(size_t)r * n + c], l = 0.0, w = std::abs(h);
            for (int p = 0; p < k; ++p) {
                const double a = -A[(size_t)r * k + p], b = B[(size_t)p * n + c], q = a * b, qe = std::fma(a, b, -q);
                const double t = h + q, z = t - h;
                l += ((h - (t - z)) + (q - z)) + qe;
                h = t; w += std::abs(q);
            }
            at.push_back(r * n + c); hi.push_back(h); lo.push_back(l); scale.push_back(w);
        }
    }
    double err(const std::vector<double>& R) const {
        double w = 0.0;
        for (size_t s = 0; s < at.size(); ++s) w = std::max(w, std::abs((R[at[s]] - hi[s]) - lo[s]) / (scale[s] * 0x1p-52));
        return w;
    }
};
}  // namespace

int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: front_update <k, 0: square> <kernels|all> <n> [n ...]\n"); return 2; }
    struct Kernel { const char* name; std::function<void(const Job&)> f; bool gpu; };
    const std::vector<Kernel> all = {
        {"rank1", rank1, false},
        {"neon", [](const Job& j) { packed<6, 8>(j, neon6x8<false>); }, false},
        {"neon_fma", [](const Job& j) { packed<6, 8>(j, neon6x8<true>); }, false},
        {"sme", [](const Job& j) { packed<16, 16>(j, sme16x16); }, false},
        {"dgemm", accelerate, false},
        {"i8mm", [](const Job& j) { residueCpu<8, 8>(j, i8mm8x8); }, false},
        {"sme_i8", [](const Job& j) { residueCpu<32, 4>(j, smopa32x32); }, false},
        {"gpu_f32", [](const Job& j) { gpuF32(j, false); }, true},
        {"gpu_mps", [](const Job& j) { gpuF32(j, true); }, true},
        {"gpu_ds", gpuDs, true},
        {"gpu_i8", [](const Job& j) { gpuI8(j, false); }, true},
        {"gpu_i8f", [](const Job& j) { gpuI8(j, true); }, true},
    };
    const char* th = std::getenv("TREESPICE_THREADS");
    if (th && std::atoi(th) == 1) BLASSetThreading(BLAS_THREADING_SINGLE_THREADED);
    const std::string want = std::string(",") + argv[2] + ",";
    std::printf("%-9s %5s %5s %10s %10s %9s %10s %10s %6s\n", "kernel", "n", "k", "ms", "core_ms", "GFlop/s", "err", "err_bad", "=rank1");
    for (int a = 3; a < argc; ++a) {
        const int n = std::atoi(argv[a]), k = std::atoi(argv[1]) ? std::min(n, std::atoi(argv[1])) : n;
        const Problem good(n, k, false), bad(n, k, true);
        std::vector<double> ref;
        if (n <= 512) { ref = good.C; rank1({n, k, good.A.data(), good.B.data(), ref.data()}); }
        for (const auto& K : all) {
            if (want != ",all," && want.find("," + std::string(K.name) + ",") == std::string::npos) continue;
            double best = 1e30, spent = 0.0, gms = 0.0;
            std::vector<double> C;
            for (int rep = 0; rep < 2 || (spent < 0.15 && rep < 2000); ++rep) {
                C = good.C;
                g_products = 0.0;
                const auto t = Clock::now();
                @autoreleasepool { K.f({n, k, good.A.data(), good.B.data(), C.data()}); }
                const double s = since(t);
                spent += s;
                if (s < best) { best = s; gms = K.gpu ? gpu().kernelMs : g_products * 1e3; }
                if (s > 1.0) break;
            }
            const double e = good.err(C);
            const char* same = ref.empty() ? "-" : std::memcmp(ref.data(), C.data(), C.size() * 8) == 0 ? "yes" : "no";
            C = bad.C;
            @autoreleasepool { K.f({n, k, bad.A.data(), bad.B.data(), C.data()}); }
            std::printf("%-9s %5d %5d %10.4f %10.4f %9.1f %10.3g %10.3g %6s\n", K.name, n, k, best * 1e3, gms, 2.0 * n * n * k / best * 1e-9, e, bad.err(C), same);
            std::fflush(stdout);
        }
    }
}
