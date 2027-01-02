#include "hardware_capabilities.h"
#include <mutex>
#include <thread>

#ifdef _WIN32
#  include <intrin.h>
#  include <windows.h>
#elif defined(__APPLE__)
#  include <sys/sysctl.h>
#else
#  include <unistd.h>
#endif

// GPU adapter probing via Dawn (native builds only)
#if !defined(__EMSCRIPTEN__) && defined(ACUTESIM_HAS_DAWN_NATIVE)
#  include <webgpu/webgpu.h>
#  include <dawn/native/DawnNative.h>
#  include <dawn/dawn_proc.h>
#  define ACUTESIM_GPU_PROBE_AVAILABLE 1
#endif

namespace acutesim::compute {

// ============================================================================
// CPU core count
// ============================================================================

static int queryPhysicalCores() {
#if defined(__APPLE__)
    int cores = 1;
    size_t size = sizeof(cores);
    sysctlbyname("hw.physicalcpu", &cores, &size, nullptr, 0);
    return cores > 0 ? cores : 1;
#elif defined(_WIN32)
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return static_cast<int>(info.dwNumberOfProcessors);
#else
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    return n > 0 ? static_cast<int>(n) : 1;
#endif
}

// ============================================================================
// SIMD tier detection
// ============================================================================

static HardwareCapabilities::SIMDTier detectSIMDTier() {
#if defined(__x86_64__) || defined(_M_X64)
    auto cpuid = [](int leaf, int subleaf, int out[4]) {
#ifdef _MSC_VER
        __cpuidex(out, leaf, subleaf);
#else
        __asm__ volatile ("cpuid"
            : "=a"(out[0]), "=b"(out[1]), "=c"(out[2]), "=d"(out[3])
            : "a"(leaf), "c"(subleaf));
#endif
    };
    int regs[4] = {};
    cpuid(0, 0, regs);
    if (regs[0] < 7) return HardwareCapabilities::SIMDTier::SCALAR;

    cpuid(1, 0, regs);
    const bool hasOSXSAVE = (regs[2] & (1 << 27)) != 0;
    const bool hasAVX     = (regs[2] & (1 << 28)) != 0;
    if (!hasOSXSAVE || !hasAVX) return HardwareCapabilities::SIMDTier::SCALAR;

    unsigned long long xcr0 = 0;
#ifdef _MSC_VER
    xcr0 = _xgetbv(0);
#else
    unsigned int eax = 0, edx = 0;
    __asm__ volatile ("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    xcr0 = (static_cast<unsigned long long>(edx) << 32) | eax;
#endif
    const bool osAVX    = (xcr0 & 0x06) == 0x06;  // XMM + YMM
    const bool osAVX512 = (xcr0 & 0xE6) == 0xE6;  // + opmask, ZMM_Hi256, Hi16_ZMM
    if (!osAVX) return HardwareCapabilities::SIMDTier::SCALAR;

    cpuid(7, 0, regs);
    const bool hasAVX512F = (regs[1] & (1 << 16)) != 0;
    const bool hasAVX2    = (regs[1] & (1 <<  5)) != 0;

    if (hasAVX512F && osAVX512) return HardwareCapabilities::SIMDTier::AVX512;
    if (hasAVX2)                return HardwareCapabilities::SIMDTier::AVX2;
    return HardwareCapabilities::SIMDTier::SCALAR;

#elif defined(__aarch64__) || defined(_M_ARM64)
    return HardwareCapabilities::SIMDTier::NEON;

#else
    return HardwareCapabilities::SIMDTier::SCALAR;
#endif
}

// ============================================================================
// GPU probe
// ============================================================================

static void probeGPU(HardwareCapabilities& caps) {
#ifdef ACUTESIM_GPU_PROBE_AVAILABLE
    // The wgpu* C calls below dispatch through dawn_proc's table, which is null
    // until set. AcuteSim's main() probes before GPUContextManager::initialize()
    // installs it, so the first wgpuAdapterGetInfo jumped to address 0.
    dawnProcSetProcs(&dawn::native::GetProcs());
    dawn::native::Instance dawnInst;
    // EnumerateAdapters replaces DiscoverDefaultAdapters+GetAdapters (Dawn chromium/6943+)
    auto adapters = dawnInst.EnumerateAdapters(); // uses default wgpu::RequestAdapterOptions* = nullptr
    for (const auto& adapter : adapters) {
        WGPUAdapterInfo info{};
        wgpuAdapterGetInfo(adapter.Get(), &info);
        if (info.adapterType == WGPUAdapterType_DiscreteGPU ||
            info.adapterType == WGPUAdapterType_IntegratedGPU) {
            caps.hasGPU = true;
            if (info.device.length > 0)
                caps.gpuAdapterName = std::string(info.device.data, info.device.length);
            else
                caps.gpuAdapterName = "Unknown GPU";
            wgpuAdapterInfoFreeMembers(info);
            break; // Take the first usable adapter
        }
        wgpuAdapterInfoFreeMembers(info);
    }
#else
    (void)caps; // GPU probing unavailable without Dawn
#endif
}

// ============================================================================
// Public API
// ============================================================================

HardwareCapabilities detectCapabilities() {
    static std::once_flag  flag;
    static HardwareCapabilities result;

    std::call_once(flag, [&]() {
        result.simdTier        = detectSIMDTier();
        result.physicalCpuCores = queryPhysicalCores();
        probeGPU(result);
    });

    return result;
}

const char* simdTierName(HardwareCapabilities::SIMDTier tier) {
    switch (tier) {
        case HardwareCapabilities::SIMDTier::AVX512: return "AVX-512";
        case HardwareCapabilities::SIMDTier::AVX2:   return "AVX2";
        case HardwareCapabilities::SIMDTier::NEON:   return "NEON";
        default:                                     return "Scalar";
    }
}

} // namespace acutesim::compute
