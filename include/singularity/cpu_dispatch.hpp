#pragma once
// =============================================================================
// Sorting Singularity — Runtime CPUID Feature & Microarchitecture Dispatch
//
// Prevents SIGILL on legacy/non-BMI2 CPUs and explicitly detects AMD Zen 1/2
// (Family 0x17) where BMI2 PEXT/PDEP are microcoded (~18 cycles) so PextRadix
// routes cleanly to fast AVX2 / scalar paths instead of regressing.
// =============================================================================

#include <cstdint>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#define SINGULARITY_ARCH_X86 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#else
#define SINGULARITY_ARCH_X86 0
#endif

namespace singularity {

struct CpuFeatures {
    bool avx2 = false;
    bool bmi1 = false;
    bool bmi2 = false;
    bool popcnt = false;
    bool fast_bmi2 = false;   // True on Intel Haswell+ and AMD Zen 3+ (Family >= 0x19)
    bool avx512f = false;
    bool avx512bw = false;
    bool avx512dq = false;
    bool avx512vl = false;
    bool is_amd = false;
    bool is_intel = false;
    uint32_t family = 0;
    uint32_t model = 0;
};

namespace cpu_detail {

#if SINGULARITY_ARCH_X86
inline void cpuid_ex(uint32_t leaf, uint32_t subleaf, uint32_t out[4]) noexcept {
#if defined(_MSC_VER)
    int regs[4] = {0, 0, 0, 0};
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    for (int i = 0; i < 4; ++i) out[i] = static_cast<uint32_t>(regs[i]);
#else
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    __cpuid_count(leaf, subleaf, eax, ebx, ecx, edx);
    out[0] = eax; out[1] = ebx; out[2] = ecx; out[3] = edx;
#endif
}

inline uint64_t xgetbv0() noexcept {
#if defined(_MSC_VER)
    return _xgetbv(0);
#elif defined(__GNUC__) || defined(__clang__)
    uint32_t eax = 0, edx = 0;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32) | eax;
#else
    return 0;
#endif
}
#endif

inline CpuFeatures detect_cpu_features_uncached() noexcept {
    CpuFeatures f{};
#if SINGULARITY_ARCH_X86
    uint32_t regs[4] = {0, 0, 0, 0};
    cpuid_ex(0, 0, regs);
    const uint32_t max_leaf = regs[0];

    char vendor[13];
    std::memcpy(vendor + 0, &regs[1], 4);
    std::memcpy(vendor + 4, &regs[3], 4);
    std::memcpy(vendor + 8, &regs[2], 4);
    vendor[12] = '\0';

    f.is_intel = (std::memcmp(vendor, "GenuineIntel", 12) == 0);
    f.is_amd   = (std::memcmp(vendor, "AuthenticAMD", 12) == 0);

    if (max_leaf >= 1) {
        cpuid_ex(1, 0, regs);
        const uint32_t eax = regs[0];
        const uint32_t ecx = regs[2];

        const uint32_t base_family = (eax >> 8) & 0xFu;
        const uint32_t ext_family  = (eax >> 20) & 0xFFu;
        const uint32_t base_model  = (eax >> 4) & 0xFu;
        const uint32_t ext_model   = (eax >> 16) & 0xFu;

        f.family = (base_family == 0xFu) ? (base_family + ext_family) : base_family;
        f.model  = (base_family == 0x6u || base_family == 0xFu)
                       ? ((ext_model << 4) | base_model)
                       : base_model;

        f.popcnt = ((ecx & (1u << 23)) != 0);
        const bool osxsave = ((ecx & (1u << 27)) != 0);
        const bool avx_hw  = ((ecx & (1u << 28)) != 0);

        bool os_ymm = false;
        bool os_zmm = false;
        if (osxsave) {
            const uint64_t xcr0 = xgetbv0();
            os_ymm = ((xcr0 & 0x6ULL) == 0x6ULL);
            os_zmm = os_ymm && ((xcr0 & 0xE0ULL) == 0xE0ULL);
        }

        if (max_leaf >= 7) {
            uint32_t l7[4] = {0, 0, 0, 0};
            cpuid_ex(7, 0, l7);
            const uint32_t ebx7 = l7[1];
            f.bmi1 = ((ebx7 & (1u << 3)) != 0);
            f.bmi2 = ((ebx7 & (1u << 8)) != 0);
            f.avx2 = avx_hw && os_ymm && ((ebx7 & (1u << 5)) != 0);

            if (os_zmm) {
                f.avx512f  = ((ebx7 & (1u << 16)) != 0);
                f.avx512dq = ((ebx7 & (1u << 17)) != 0);
                f.avx512bw = ((ebx7 & (1u << 30)) != 0);
                f.avx512vl = ((ebx7 & (1u << 31)) != 0);
            }
        }

        // AMD Excavator (0x15) and Zen 1 / Zen+ / Zen 2 (0x17) implement PEXT/PDEP
        // in microcode (~18 cycles). AMD Zen 3+ (Family >= 0x19) and Intel Haswell+
        // execute PEXT/PDEP in 3-cycle latency / 1-cycle throughput hardware.
        if (f.bmi2) {
            if (f.is_amd) {
                f.fast_bmi2 = (f.family >= 0x19u);
            } else {
                f.fast_bmi2 = true;
            }
        }
    }
#endif
    return f;
}

} // namespace cpu_detail

inline const CpuFeatures& cpu_features() noexcept {
    static const CpuFeatures cached = cpu_detail::detect_cpu_features_uncached();
    return cached;
}

// Compile-time + runtime gate: guarantees zero SIGILL even on baseline x86-64 / ARM builds.
inline bool can_use_fast_pext_avx2() noexcept {
#if defined(__AVX2__) && (defined(__BMI2__) || defined(_MSC_VER))
    const auto& f = cpu_features();
    return f.avx2 && f.fast_bmi2 && f.popcnt;
#else
    return false;
#endif
}

inline bool can_use_avx2() noexcept {
#if defined(__AVX2__)
    return cpu_features().avx2;
#else
    return false;
#endif
}

inline bool can_use_avx512() noexcept {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const auto& f = cpu_features();
    return f.avx512f && f.avx512bw && f.avx512dq && f.avx512vl;
#else
    return false;
#endif
}

} // namespace singularity
