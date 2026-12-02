# CPU Feature Status (Intel Core Ultra 5 235U)

## Used in kernels / hot paths (concrete, measured)
- AVX2 + FMA3  : default gemv/gemm fp32 path (kernels/avx2.cpp)
- AVX-VNNI     : int8 GEMV via _mm256_dpbssd (opt-in ZEN_CPU_Q8_ACT=1)
- SSE VRSQRTSS+Newton-Raphson : RMSNorm fast rsqrt (kernels/avx2.cpp)
- BMI1 BEXTR   : Q4_K 6-bit scale unpacking (src/quant.cpp k_scale_min)
- AES-NI / VAES: counter-mode RNG for sampling (opt-in ZEN_AES_RNG=1)
                 upgraded to 256-bit VAES when available
- PCLMUL / VPCLMULQDQ : carryless hash for prefix-cache (256-bit)
- SHA-NI       : SHA-256 rounds for prefix-cache hashing

## Available but not applicable to transformer math hot paths
- AVX-IFMA    : 52-bit integer multiply-add; no int8/int4 dot-product use case.
- BMI2        : bit unpacking; shift+mask already 1-2 instructions per field.
- ADX         : multi-precision add; no hot path.

## Detection helpers
- cpu_has_avx2_fma(), cpu_has_avx_vnni(), cpu_has_bmi1(), cpu_has_aes()

## Measured evidence
- build-cpu: EXIT=0, all tests pass (15.17s)
- TinyLLama Q8_0 decode: ~1090 tok/s (fp32), ~573 tok/s (int8)
- AES-NI/VAES RNG: runtime_tests PASS with ZEN_AES_RNG=1
- SHA-NI + PCLMUL/VPCLMULQDQ: build verified, wired into prefix cache
