// The fast transient's sweeps on an Apple GPU: fast_kernel.h compiled as Metal, one call a block. Memory is shared with the
// CPU, so nothing is copied; the CPU waits once a step, for how far the nodes still moved and the step's error.
#include "fast_transient.h"
#include "fast_kernel_text.h"  // fast_kernel.h as a string (CMakeLists.txt)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <cstring>
#include <stdexcept>

namespace fast {
namespace {
const char* kKernels = R"MSL(
using namespace metal;
using namespace ::fast;
#define MEM const device Kind* b0 [[buffer(0)]], const device unsigned* b1 [[buffer(1)]], const device Element* b2 [[buffer(2)]], const device Table* b3 [[buffer(3)]], const device F4* b4 [[buffer(4)]], const device float* b5 [[buffer(5)]], \
    const device unsigned* b6 [[buffer(6)]], const device unsigned* b7 [[buffer(7)]], const device unsigned* b8 [[buffer(8)]], device float* b9 [[buffer(9)]], device float* b10 [[buffer(10)]], device float* b11 [[buffer(11)]], device float* b12 [[buffer(12)]], \
    device float* b13 [[buffer(13)]], device float* b14 [[buffer(14)]], device float* b15 [[buffer(15)]], device float* b16 [[buffer(16)]], device float* b17 [[buffer(17)]], device F2* b18 [[buffer(18)]], device unsigned* b19 [[buffer(19)]], \
    device unsigned* b20 [[buffer(20)]], device unsigned* b21 [[buffer(21)]], device F4* b22 [[buffer(22)]], device F4* b23 [[buffer(23)]], device unsigned* b24 [[buffer(24)]], constant Step& s [[buffer(25)]], constant Pass& a [[buffer(26)]]
#define M const Mem m{b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11, b12, b13, b14, b15, b16, b17, b18, b19, b20, b21, b22, b23, b24};
struct Pass { uint sweep, from; };            // from: where this size's list starts
struct Lists { atomic_uint error; atomic_uint solved; atomic_uint count[6]; uint listed[6]; uint groups[18]; };  // groups: 32 threads each, by size

// the blocks with something to do in this sweep (or whose charge a finished step needs), listed by size
// (a SIMD group's 32 blocks go in together and in order: neighbours stay neighbours, and share one atomic)
inline void add(bool mine, uint size, uint block, device Lists& l, device uint* list, constant uint* firsts) {
    for (uint z = simd_min(size); z <= simd_max(size); ++z) {
        const uint one = mine && size == z ? 1 : 0, all = simd_sum(one), before = simd_prefix_exclusive_sum(one);
        if (!all) continue;
        uint at = 0;
        if (simd_is_first()) at = atomic_fetch_add_explicit(&l.count[z], all, memory_order_relaxed);
        at = simd_broadcast_first(at);
        if (one) list[firsts[z] + at + before] = block;
    }
}
kernel void wake(MEM, device Lists& l [[buffer(27)]], device uint* list [[buffer(28)]], constant uint* firsts [[buffer(29)]], uint block [[thread_position_in_grid]]) {
    M
    add(wakes(m, block, a.sweep), m.kinds[m.kindOf[block]].size, block, l, list, firsts);
}
kernel void solvedOnes(MEM, device Lists& l [[buffer(27)]], device uint* list [[buffer(28)]], constant uint* firsts [[buffer(29)]], uint block [[thread_position_in_grid]]) {
    M
    const device Kind& k = m.kinds[m.kindOf[block]];
    add(k.n && m.solved[k.nodes + (block - k.first) * k.n] == s.id, k.size, block, l, list, firsts);
}
kernel void share(device Lists& l [[buffer(27)]], uint z [[thread_position_in_grid]]) {
    const uint n = atomic_load_explicit(&l.count[z], memory_order_relaxed);
    atomic_store_explicit(&l.count[z], 0, memory_order_relaxed);
    atomic_fetch_add_explicit(&l.solved, n, memory_order_relaxed);
    l.listed[z] = n; l.groups[3 * z] = (n + 31) / 32; l.groups[3 * z + 1] = 1; l.groups[3 * z + 2] = 1;
}
template <int N, int P> kernel void solve(MEM, const device Lists& l [[buffer(27)]], const device uint* list [[buffer(28)]], uint i [[thread_position_in_grid]]) {
    M
    if (i < l.listed[a.from >> 28]) relax<N, P>(m, s, list[(a.from & 0xfffffffu) + i]);
}
template <int N, int P> kernel void charges(MEM, const device Lists& l [[buffer(27)]], const device uint* list [[buffer(28)]], uint i [[thread_position_in_grid]]) {
    M
    if (i < l.listed[a.from >> 28]) charge<N, P>(m, list[(a.from & 0xfffffffu) + i]);
}
kernel void commits(MEM, const device Lists& l [[buffer(27)]], const device uint* list [[buffer(28)]], uint i [[thread_position_in_grid]]) {
    M
    if (i < l.listed[a.from >> 28]) commit(m, s, list[(a.from & 0xfffffffu) + i], a.sweep);
}
#define SIZE(i, N, P) template [[host_name("solve" #i)]] kernel void solve<N, P>(MEM, const device Lists& l [[buffer(27)]], const device uint* list [[buffer(28)]], uint at [[thread_position_in_grid]]); \
    template [[host_name("charges" #i)]] kernel void charges<N, P>(MEM, const device Lists& l [[buffer(27)]], const device uint* list [[buffer(28)]], uint at [[thread_position_in_grid]]);
SIZE(0, 1, 4) SIZE(1, 2, 8) SIZE(2, 4, 16) SIZE(3, 8, 16) SIZE(4, 16, 32) SIZE(5, 32, 32)
kernel void starts(MEM, uint i [[thread_position_in_grid]]) { M start(m, s, i, a.sweep); }
kernel void errors(MEM, device Lists& l [[buffer(27)]], uint i [[thread_position_in_grid]]) {
    M
    const float e = simd_max(abs(m.v[i] - guess(m, s, i)));
    if (simd_is_first() && e > 0.0f) atomic_fetch_max_explicit(&l.error, as_type<uint>(e), memory_order_relaxed);
}
kernel void settles(MEM, uint g [[thread_position_in_grid]]) { M m.q1[g] = settled(m, s, g); }
kernel void keeps(MEM, uint g [[thread_position_in_grid]]) { M m.l2[g] = m.v[g]; }
)MSL";

struct Pass { uint32_t sweep, from; };
struct Lists { float error; uint32_t solved, count[6], listed[6], groups[18]; };

struct Gpu {
    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    id<MTLComputePipelineState> solve[6], charges[6], wake, solvedOnes, share, commits, starts, errors, settles, keeps;
    std::string why;
    Gpu() {
        device = MTLCreateSystemDefaultDevice();
        if (!device) { why = "this computer has none Metal can use"; return; }
        queue = [device newCommandQueue];
        MTLCompileOptions* o = [MTLCompileOptions new];
        if (@available(macOS 15.0, iOS 18.0, *)) o.mathMode = MTLMathModeRelaxed;  // (not fast: a NaN must stay one)
        else o.fastMathEnabled = NO;
        NSError* e = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:[NSString stringWithFormat:@"%s%s", kKernelText, kKernels] options:o error:&e];
        auto pipe = [&](NSString* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> f = lib ? [lib newFunctionWithName:name] : nil;
            id<MTLComputePipelineState> p = f ? [device newComputePipelineStateWithFunction:f error:&e] : nil;
            if (!p && why.empty()) why = e ? e.localizedDescription.UTF8String : "its program did not compile";
            why = why.substr(0, why.find('\n'));
            return p;
        };
        for (int i = 0; i < 6; ++i) { solve[i] = pipe([NSString stringWithFormat:@"solve%d", i]); charges[i] = pipe([NSString stringWithFormat:@"charges%d", i]); }
        wake = pipe(@"wake"); solvedOnes = pipe(@"solvedOnes"); share = pipe(@"share"); commits = pipe(@"commits");
        starts = pipe(@"starts"); errors = pipe(@"errors"); settles = pipe(@"settles"); keeps = pipe(@"keeps");
    }
};

class Metal final : public Backend {
public:
    Metal(const Plan& p, Gpu& g) : p_(p), g_(g), n_(p.nodes + p.driven), blocks_(p.kindOf.size()) {
        const size_t f = sizeof(float);
        b_[0] = copy(p.kinds); b_[1] = copy(p.kindOf); b_[2] = copy(p.elements); b_[3] = copy(p.tables); b_[4] = copy(p.cells); b_[5] = copy(p.values); b_[6] = copy(p.pins); b_[7] = copy(p.fanAt); b_[8] = copy(p.slotOf);
        for (int i : {9, 10, 11, 12, 13, 17, 19, 20, 21}) b_[i] = make(n_ * f);
        for (int i : {14, 15, 16}) b_[i] = make(p.nodes * f);
        b_[18] = make(p.nodes * sizeof(F2)); b_[22] = make(p.pins.size() * sizeof(F4)); b_[23] = make(p.pins.size() * sizeof(F4)); b_[24] = make(blocks_ * 4);
        lists_ = make(sizeof(Lists)); list_ = make(blocks_ * 4);
        for (const Kind& k : p.kinds) { counts_[k.size] += k.count; }
        for (int z = 1; z < 6; ++z) firsts_[z] = firsts_[z - 1] + counts_[z - 1];
    }
    bool ok = true;
    std::string name() const override { return "gpu (" + std::string(g_.device.name.UTF8String) + ")"; }
    void begin(const std::vector<float>& v, const Step& s) override {
        finish();
        for (int i : {9, 10, 11, 12, 13}) std::memcpy(b_[i].contents, v.data(), n_ * sizeof(float));
        for (size_t i = 0; i < n_; ++i) { floats(17)[i] = NAN; ((uint32_t*)b_[19].contents)[i] = sweep_; }
        Step t = s;
        t.still = 1;
        run(t, [&](id<MTLComputeCommandEncoder> e) { pass(e); charged(e); over(e, g_.settles, p_.nodes); });
        finish();
        std::memcpy(floats(14), floats(15), p_.nodes * sizeof(float));
    }
    Result sweep(const Step& s, const float* driven, int sweeps) override {
        done();
        if (driven) std::memcpy(floats(9) + p_.nodes, driven, p_.driven * sizeof(float));
        Lists& l = *(Lists*)lists_.contents;
        l.error = 0; l.solved = 0;
        run(s, [&](id<MTLComputeCommandEncoder> e) {
            if (driven) { at(e, ++sweep_); over(e, g_.starts, n_); wall(e); }
            for (int k = 0; k < sweeps; ++k) pass(e);
            at(e, sweep_ + 1);  // who would be awake in another one
            over(e, g_.wake, blocks_);
            over(e, g_.errors, p_.nodes);
        });
        done();
        unsigned awake = 0;
        for (auto& c : l.count) awake += c, c = 0;
        solved += l.solved;
        return {awake, l.error * s.errScale};
    }
    void accept(const Step& s) override {
        run(s, [&](id<MTLComputeCommandEncoder> e) { charged(e); over(e, g_.settles, p_.nodes); wall(e); over(e, g_.keeps, n_); });
        std::swap(b_[14], b_[15]);
        id<MTLBuffer> old = b_[12];
        b_[12] = b_[11]; b_[11] = b_[10]; b_[10] = old;
    }
    const float* last() override { done(); return floats(10); }
    bool lend(Mem& m, unsigned& sweep) override {
        done();
        const auto u = [&](int i) { return (unsigned*)b_[i].contents; };
        m = Mem{p_.kinds.data(), p_.kindOf.data(), p_.elements.data(), p_.tables.data(), (const F4*)b_[4].contents, p_.values.data(), p_.pins.data(), p_.fanAt.data(), p_.slotOf.data(),
                floats(9), floats(10), floats(11), floats(12), floats(13), floats(14), floats(15), floats(16), floats(17), (F2*)b_[18].contents, u(19), u(20), u(21), (F4*)b_[22].contents, (F4*)b_[23].contents, u(24)};
        sweep = sweep_;
        return true;
    }
    void take(const Mem& m, unsigned sweep) override {  // (the last points and charges have changed places)
        const auto put = [&](int i, const float* at, int from, int to) { for (int j = from; j <= to; ++j) if (floats(j) == at) { std::swap(b_[i], b_[j]); return; } };
        put(10, m.l0, 10, 12); put(11, m.l1, 11, 12); put(14, m.q0, 14, 15);
        sweep_ = sweep;
    }
    ~Metal() override { finish(); if (getenv("TREESPICE_FAST_STATS")) fprintf(stderr, "gpu busy %.3f s in %d runs\n", gpu_, runs_); }

private:
    float* floats(int i) { return (float*)b_[i].contents; }
    id<MTLBuffer> make(size_t bytes) { id<MTLBuffer> b = [g_.device newBufferWithLength:std::max<size_t>(bytes, 64) options:MTLResourceStorageModeShared]; ok = ok && b; return b; }
    template <class T> id<MTLBuffer> copy(const std::vector<T>& v) { id<MTLBuffer> b = make(v.size() * sizeof(T)); if (b && !v.empty()) std::memcpy(b.contents, v.data(), v.size() * sizeof(T)); return b; }
    void finish() {
        if (!busy_) return;
        [busy_ waitUntilCompleted];
        if (busy_.status == MTLCommandBufferStatusError) lost_ = busy_.error ? busy_.error.localizedDescription.UTF8String : "a call did not finish";
        gpu_ += busy_.GPUEndTime - busy_.GPUStartTime; ++runs_; busy_ = nil;
    }
    void done() { finish(); if (!lost_.empty()) throw std::runtime_error("the GPU: " + lost_); }  // (not where the memory is as it was before)
    std::string lost_;
    double gpu_ = 0; int runs_ = 0;
    template <class F> void run(const Step& s, F&& f) {
        @autoreleasepool {
            id<MTLCommandBuffer> c = [g_.queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [c computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            static const NSUInteger zero[25] = {};
            [e setBuffers:b_ offsets:zero withRange:NSMakeRange(0, 25)];
            [e setBytes:&s length:sizeof s atIndex:25];
            [e setBuffer:lists_ offset:0 atIndex:27]; [e setBuffer:list_ offset:0 atIndex:28];
            [e setBytes:firsts_ length:sizeof firsts_ atIndex:29];
            at(e, sweep_);
            f(e);
            [e endEncoding];
            [c commit];
            busy_ = c;
        }
    }
    static void wall(id<MTLComputeCommandEncoder> e) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
    static void at(id<MTLComputeCommandEncoder> e, unsigned sweep, unsigned from = 0) { const Pass a{sweep, from}; [e setBytes:&a length:sizeof a atIndex:26]; }
    static void over(id<MTLComputeCommandEncoder> e, id<MTLComputePipelineState> p, size_t n) {
        [e setComputePipelineState:p];
        if (n) [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(p.maxTotalThreadsPerThreadgroup, 256), 1, 1)];
    }
    template <class F> void listed(id<MTLComputeCommandEncoder> e, F&& pipe) {  // over the blocks listed, a size at a time
        for (unsigned z = 0; z < 6; ++z) {
            if (!counts_[z]) continue;
            at(e, sweep_, z << 28 | firsts_[z]);
            [e setComputePipelineState:pipe(z)];
            [e dispatchThreadgroupsWithIndirectBuffer:lists_ indirectBufferOffset:offsetof(Lists, groups) + 12 * z threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
    }
    void pass(id<MTLComputeCommandEncoder> e) {
        at(e, ++sweep_);
        over(e, g_.wake, blocks_); wall(e);
        over(e, g_.share, 6); wall(e);
        listed(e, [&](unsigned z) { return g_.solve[z]; }); wall(e);
        listed(e, [&](unsigned) { return g_.commits; }); wall(e);
    }
    void charged(id<MTLComputeCommandEncoder> e) {
        over(e, g_.solvedOnes, blocks_); wall(e);
        over(e, g_.share, 6); wall(e);
        listed(e, [&](unsigned z) { return g_.charges[z]; }); wall(e);
    }
    const Plan& p_;
    Gpu& g_;
    size_t n_, blocks_;
    id<MTLBuffer> b_[25], lists_, list_;
    unsigned counts_[6] = {}, firsts_[6] = {}, sweep_ = 1;
    id<MTLCommandBuffer> busy_;
};
}  // namespace

std::unique_ptr<Backend> gpuBackend(const Plan& plan, std::string& why) {
    static Gpu gpu;  // its programs compile once
    if (!gpu.why.empty()) { why = gpu.why; return nullptr; }
    auto m = std::make_unique<Metal>(plan, gpu);
    if (!m->ok) { why = "not enough GPU memory"; return nullptr; }
    return m;
}
}  // namespace fast
