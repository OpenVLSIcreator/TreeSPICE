#pragma once
// Persistent worker pool and parallelFor, shared by the contraction solver (fronts of
// one tree level), device evaluation (OSDI instances of one Newton iteration), and the
// graph-colored stamping barrier (stampOsdi).
// Without ACUTESIM_THREADS_ENABLED (set for the engine's own objects) everything runs
// serially in the caller.
#include <functional>

#ifdef ACUTESIM_THREADS_ENABLED
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <thread>
#include <vector>
#ifdef __APPLE__
#include <sys/sysctl.h>
#endif
#ifdef __EMSCRIPTEN__
#include <emscripten/threading.h>
#include <cstdint>
#endif
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <immintrin.h>
#elif defined(_MSC_VER) && defined(_M_ARM64)
#include <intrin.h>
#endif

inline void cpuPause() noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    _mm_pause();
#elif defined(_MSC_VER) && defined(_M_ARM64)
    __yield();
#elif defined(__aarch64__) || defined(__arm64__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#else
    std::this_thread::yield();
#endif
}

// Persistent workers for parallelFor and barrier-parallel regions, created on first use (spawning threads per
// level was ~15 % of a hcircuit solve). One level runs at a time; a caller that finds the pool busy (another
// solve on another thread, e.g. parallel Monte Carlo) runs its level serially instead of waiting. Every
// dispatcher shares this one team, so graph-colored stamping and the contraction solver never run two
// overlapping thread sets. TREESPICE_THREADS caps the size.
class WorkerPool {
public:
    // Apple Silicon: efficiency cores stall the level barrier; use the performance cores only.
    static int defaultThreads() {
        unsigned hw = std::max(1u, std::thread::hardware_concurrency());
#ifdef __APPLE__
        int perf = 0; size_t len = sizeof perf;
        if (sysctlbyname("hw.perflevel0.physicalcpu", &perf, &len, nullptr, 0) == 0 && perf > 0) hw = (unsigned)perf;
        else if (sysctlbyname("hw.physicalcpu", &perf, &len, nullptr, 0) == 0 && perf > 0) hw = (unsigned)perf;
#endif
#ifdef __EMSCRIPTEN__
        // a page cannot tell its slow cores and has threads of its own; and one pool serves every run of the module, whatever the first one asks for
        return (int)std::min(8u, (2 * hw + 2) / 3);
#endif
        if (const char* t = std::getenv("TREESPICE_THREADS"))  // e.g. 1 to compare with serial solvers
            hw = (unsigned)std::max(1, std::atoi(t));
        return (int)hw;
    }
    static WorkerPool& get() { static WorkerPool p; return p; }
    int numThreads() const { return numThreads_; }
    bool parallel() const { return !threads_.empty(); }

    // Chunked item-parallel job: fn(i) for i in [0, n), each item claimed in chunks from an atomic cursor.
    bool tryRun(int n, const std::function<void(int)>& fn) {
        std::unique_lock<std::mutex> busy(job_, std::try_to_lock);
        if (!busy) return false;
        {
            std::lock_guard<std::mutex> lk(m_);
            // Chunks of indices per claim: one atomic per device made 10 threads contend on its cache
            // line (2-3 ms an OSDI pass of 20k devices, about what the whole pass took)
            chunk_ = std::max(1, n / (16 * (numThreads_ + 1)));
            mode_ = 0;
            fn_ = &fn; n_ = n; next_ = 0;
            activeAtomic_.store((int)threads_.size(), std::memory_order_release);
            ++gen_;
        }
        wake_.notify_all();
        work();
        for (int spin = 0; spin < 1024; ++spin) {
            if (activeAtomic_.load(std::memory_order_acquire) == 0) return true;
            cpuPause();
        }
        std::unique_lock<std::mutex> lk(m_);
        done_.wait(lk, [&] { return activeAtomic_.load(std::memory_order_acquire) == 0; });
        return true;
    }

    // Thread-parallel job with barriers: fn(tid, actualT, barrier) runs on every thread of the team (tid 0 is
    // the caller). Each barrier() waits until all actualT threads have reached it (short spin, then yield).
    template <class Fn>
    bool tryRunBarrier(Fn&& fn) {
        std::unique_lock<std::mutex> busy(job_, std::try_to_lock);
        if (!busy) return false;
        if (numThreads_ <= 1) {
            fn(0, 1, [] {});
            return true;
        }
        barPhase_.store(0, std::memory_order_relaxed);
        jfn_ = [&](int tid) { fn(tid, numThreads_, [this] { barrierWait(); }); };
        {
            std::lock_guard<std::mutex> lk(m_);
            mode_ = 1;
            activeAtomic_.store((int)threads_.size(), std::memory_order_release);
            ++gen_;
        }
        wake_.notify_all();
        jfn_(0);
        for (int spin = 0; spin < 1024; ++spin) {
            if (activeAtomic_.load(std::memory_order_acquire) == 0) return true;
            cpuPause();
        }
        std::unique_lock<std::mutex> lk(m_);
        done_.wait(lk, [&] { return activeAtomic_.load(std::memory_order_acquire) == 0; });
        return true;
    }

private:
    WorkerPool() : numThreads_(defaultThreads()) {
        for (int t = 1; t < numThreads_; ++t) threads_.emplace_back([this, t] { loop(t); });
    }
    ~WorkerPool() {
        { std::lock_guard<std::mutex> lk(m_); stop_ = true; ++gen_; }
        wake_.notify_all();
        for (auto& t : threads_) t.join();
    }
    void work() {
        for (int b; (b = next_.fetch_add(chunk_)) < n_;)
            for (int i = b, e = std::min(n_, b + chunk_); i < e; ++i) (*fn_)(i);
    }
    void barrierWait() {
        const unsigned long phase = barPhase_.load(std::memory_order_relaxed);
        if (barArrived_.fetch_add(1, std::memory_order_acq_rel) + 1 == numThreads_) {
            barArrived_.store(0, std::memory_order_relaxed);
            barPhase_.store(phase + 1, std::memory_order_release);
#ifdef __EMSCRIPTEN__
            emscripten_futex_wake(&barPhase_, 1 << 30);
#endif
        } else {
            for (int spin = 0; barPhase_.load(std::memory_order_acquire) == phase; ++spin)
                if (spin >= 2000) {
#ifdef __EMSCRIPTEN__  // WebAssembly has no yield: sleep, or a busy machine gives each wait a whole time slice
                    emscripten_futex_wait(&barPhase_, (uint32_t)phase, 10.0);
#else
                    std::this_thread::yield();
#endif
                }
        }
    }
    void loop(int tid) {
        unsigned long seen = 0;
        for (;;) {
            int mode;
            {
                std::unique_lock<std::mutex> lk(m_);
                wake_.wait(lk, [&] { return stop_ || gen_ != seen; });
                if (stop_) return;
                seen = gen_;
                mode = mode_;
            }
            if (mode == 1) jfn_(tid);
            else work();
            if (activeAtomic_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lk(m_);
                done_.notify_one();
            }
        }
    }
    std::vector<std::thread> threads_;
    std::mutex job_, m_;
    std::condition_variable wake_, done_;
    const std::function<void(int)>* fn_ = nullptr;
    std::function<void(int)> jfn_;
    int numThreads_ = 1, chunk_ = 1, n_ = 0, mode_ = 0;
    std::atomic<int> activeAtomic_{0};
    std::atomic<int> next_{0};
    std::atomic<int> barArrived_{0};
    std::atomic<unsigned long> barPhase_{0};
    unsigned long gen_ = 0;
    bool stop_ = false;
};
#endif

// Run fn(i) for i in [0, n) on the worker pool when the level carries enough work
// (a few us to hand out); serial otherwise. Fronts in a level share no writes and
// the result is independent of scheduling.
template <class Fn>
inline void parallelFor(int n, double work, Fn&& fn) {
#ifdef ACUTESIM_THREADS_ENABLED
    constexpr double kMinParallelWork = 2e6;  // flops-ish
    if (n > 1 && work >= kMinParallelWork && WorkerPool::get().parallel() &&
        WorkerPool::get().tryRun(n, std::function<void(int)>(std::ref(fn))))
        return;
#endif
    for (int i = 0; i < n; ++i) fn(i);
}
