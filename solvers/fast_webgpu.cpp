// The fast transient's sweeps on a browser's GPU. The shader and the worker that drives it are the page's (OpenVLSI: web/studio/gpu-worker.js, gpu.wgsl): this
// side writes what is wanted into a mailbox in the module's shared memory and sleeps until it is done. A page gives that worker ov_gpu_mailbox() and the memory.
#include "fast_transient.h"

#if defined(__EMSCRIPTEN__) && defined(ACUTESIM_THREADS_ENABLED)
#include <emscripten/emscripten.h>
#include <emscripten/threading.h>

#include <atomic>
#include <cstdint>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace fast {
namespace {
struct Mailbox {
    std::atomic<int> what;       // 1 a plan, 2 its start, 3 sweeps, 4 accept, 5 done with it; 0 when carried out
    std::atomic<int> alive;      // there is a GPU (the worker says so)
    int ok;
    uint32_t about[37];
    uint32_t awake; float error; uint32_t watched; uint32_t runs; uint32_t spare[4];  // runs: simulations it has had so far
    char why[304];
};
static_assert(offsetof(Mailbox, about) == 12 && offsetof(Mailbox, awake) == 160 && offsetof(Mailbox, why) == 192, "gpu-worker.js counts on these");
alignas(16) Mailbox box;
std::mutex taken;  // one simulation at a time has the GPU

class WebGpu final : public Backend {
public:
    WebGpu(const Plan& p, std::unique_lock<std::mutex> hold) : p_(p), hold_(std::move(hold)) {}
    ~WebGpu() override { ask(5); }
    bool load(std::string& why) {
        for (unsigned g : p_.watch) if (g < p_.nodes) watch_.push_back(g);
        seen_.resize(watch_.size());
        last_.resize(p_.nodes + p_.driven);
        now_.resize(last_.size());
        uint32_t* a = box.about;
        *a++ = p_.nodes; *a++ = p_.driven; *a++ = (uint32_t)p_.kindOf.size(); *a++ = (uint32_t)p_.pins.size(); *a++ = (uint32_t)watch_.size();
        const auto list = [&](const auto& v) { *a++ = (uint32_t)(uintptr_t)v.data(); *a++ = (uint32_t)(v.size() * sizeof(v[0]) / 4); };
        list(p_.kinds); list(p_.kindOf); list(p_.elements); list(p_.tables); list(p_.values); list(p_.pins); list(p_.fanAt); list(p_.slotOf); list(watch_);
        *a++ = (uint32_t)(uintptr_t)p_.cells.data(); *a++ = (uint32_t)p_.cells.size(); *a++ = p_.fanAt[p_.nodes];
        if (!ask(1)) { why = box.why; return false; }
        ++box.runs;
        return true;
    }
    std::string name() const override { return "gpu (WebGPU)"; }
    void begin(const std::vector<float>& v, const Step& s) override {
        last_ = now_ = v;
        Step t = s;
        t.still = 1;
        box.about[0] = (uint32_t)(uintptr_t)v.data(); box.about[1] = (uint32_t)(uintptr_t)&t;
        ask(2);
    }
    Result sweep(const Step& s, const float* driven, int sweeps) override {
        if (driven) std::copy(driven, driven + p_.driven, now_.begin() + p_.nodes);
        box.about[0] = (uint32_t)(uintptr_t)&s; box.about[1] = (uint32_t)(uintptr_t)driven; box.about[2] = (uint32_t)sweeps;
        box.watched = (uint32_t)(uintptr_t)seen_.data();
        if (!ask(3)) throw std::runtime_error(std::string("the GPU: ") + box.why);
        return {box.awake, box.error * s.errScale};
    }
    void accept(const Step& s) override {
        box.about[0] = (uint32_t)(uintptr_t)&s;
        ask(4);
        for (size_t i = 0; i < watch_.size(); ++i) now_[watch_[i]] = seen_[i];
        last_ = now_;
    }
    const float* last() override { return last_.data(); }

private:
    bool ask(int what) {
        box.what.store(what);
        emscripten_futex_wake(&box.what, 1);
        while (box.what.load() != 0) emscripten_futex_wait(&box.what, (uint32_t)what, 1000.0);
        return box.ok == 1;
    }
    const Plan& p_;
    std::unique_lock<std::mutex> hold_;
    std::vector<unsigned> watch_;
    std::vector<float> last_, now_, seen_;
};
}  // namespace

std::unique_ptr<Backend> gpuBackend(const Plan& plan, std::string& why) {
    if (!box.alive.load()) { why = box.why[0] ? box.why : "the page gives the simulator none"; return nullptr; }
    std::unique_lock<std::mutex> hold(taken, std::try_to_lock);
    if (!hold) { why = "another simulation has it"; return nullptr; }
    auto g = std::make_unique<WebGpu>(plan, std::move(hold));
    if (!g->load(why)) return nullptr;
    return g;
}
}  // namespace fast
extern "C" {
EMSCRIPTEN_KEEPALIVE void* ov_gpu_mailbox() { return &fast::box; }
EMSCRIPTEN_KEEPALIVE void ov_gpu_from(int transistors) { setenv("TREESPICE_FAST_GPU", std::to_string(transistors).c_str(), 1); }  // (a check sends small circuits there)
}
#endif
