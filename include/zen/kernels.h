#pragma once
#include <cstddef>
#include <cstdint>

namespace zen {
using GemvFn = void (*)(const float*, const float*, float*, std::size_t, std::size_t);
using GemmFn = void (*)(const float*, const float*, float*, std::size_t, std::size_t, std::size_t);

struct KernelSet {
    const char* name;
    GemvFn gemv;
    GemmFn gemm;
};

void gemv_scalar(const float* a, const float* x, float* y,
                 std::size_t m, std::size_t k);
void gemm_scalar(const float* a, const float* b, float* c,
                 std::size_t m, std::size_t n, std::size_t k);

enum class NewQuantKind : std::uint8_t { q1_0, q2_0, q8_1, q8_1_f32, nvfp4, f8_e4m3, ptq1_0, iq4_nl, iq4_xs, iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq1_s, iq1_m };
#ifdef ZEN_HAS_AVX2_KERNELS
void gemv_avx2(const float* a, const float* x, float* y,
               std::size_t m, std::size_t k);
void gemm_avx2(const float* a, const float* b, float* c,
               std::size_t m, std::size_t n, std::size_t k);
// Fused GGML Q8_0 matrix-vector kernel. Rows must be block-aligned (K % 32 == 0).
bool gemv_q8_0_avx2(const std::uint8_t* weights, const float* x, float* y,
                    std::size_t rows, std::size_t columns);
// Explicit Q1_0/Q2_0, NVFP4 and current/legacy Q8_1 CPU kernels.
bool gemv_new_quant_avx2(const std::uint8_t*, const float*, float*, std::size_t, std::size_t, NewQuantKind);
bool gemm_q1_0_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_q2_0_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_q8_1_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_q8_1_f32_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_nvfp4_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_f8_e4m3_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_ptq1_0_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_iq4_nl_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_iq4_xs_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_iq2_xxs_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_iq2_xs_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_iq2_s_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_iq3_xxs_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_iq3_s_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_iq1_s_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);
bool gemm_iq1_m_kblk_avx2(const std::uint8_t*,const float*,float*,std::size_t,std::size_t,std::size_t,std::size_t);

// Fused GGML Q4_K/Q5_K decode dot product; K must be a multiple of 256.
bool gemv_q4k_q5k_avx2(const std::uint8_t* weights, const float* x, float* y,
                        std::size_t rows, std::size_t columns, bool q5);
// Fused Q6_K and IEEE binary16 decode GEMV.
bool gemv_q3k_avx2(const std::uint8_t* weights, const float* x, float* y,
                   std::size_t rows, std::size_t columns);
bool gemv_q6k_avx2(const std::uint8_t* weights, const float* x, float* y,
                   std::size_t rows, std::size_t columns);
bool gemv_tq2_avx2(const std::uint8_t* weights, const float* x, float* y,
                   std::size_t rows, std::size_t columns);
bool gemv_f16_avx2(const std::uint8_t* weights, const float* x, float* y,
                   std::size_t rows, std::size_t columns);
// Pre-quantized activation path for Q8_0 int8 GEMV: caller provides xq (int8)
// and xsc (scales) already quantized once. Used when activation quantization
// is hoisted out of the parallel row loop.
bool gemv_q8_0_avx2_int8_prequant(const std::uint8_t* weights,
                                  const std::int8_t* xq,
                                  const float* xsc,
                                  float* y,
                                  std::size_t rows, std::size_t columns);

// ZI-P5 batched Q8_0 kernel: dequantise one row, then feed each weight vector to
// up to 8 token accumulators. output points at the first row of this range and
// is advanced by output_row_stride per token, matching the row-major
// [tokens, rows] GEMM result layout.
bool gemm_q8_0_avx2(const std::uint8_t* weights, const float* input, float* output,
                    std::size_t tokens, std::size_t rows, std::size_t columns,
                    std::size_t output_row_stride);
// K-blocked variant: the activation panel [tokens, Kc] stays in L2 while the
// kernel sweeps all rows for that panel, instead of re-streaming the whole
// activation matrix per row pair. Partials are carried as __m256 vectors
// through the K loop and reduced once at the end, so the per-(row,token)
// FMA order matches gemm_q8_0_avx2 and results are bit-identical on the
// main block (see kernels/avx2.cpp). Kc is taken from ZEN_CPU_Q8_KC
// (64/128/256/512, default 512) and the row block from ZEN_CPU_Q8_RB
// (32/64/128/256, default 64). Same layout/stride contract as above.
bool gemm_q8_0_kblk_avx2(const std::uint8_t* weights, const float* input, float* output,
                    std::size_t tokens, std::size_t rows, std::size_t columns,
                    std::size_t output_row_stride);
// Repacked sequential variant: weights were rebuilt at load into the
// panel-major layout [rblock][kpanel][row][block] described in
// quant::repack_q8_0_kblk (Kc=512, RB=64), so the K-panel reads inside the
// K-blocked loop touch consecutive memory (panel_bytes=544 B apart) instead
// of row_bytes (up to 8.7 KiB for K=8192) apart. Row-panel traffic matches
// the hardware prefetcher and the 4-row panel tile is one contiguous
// 2176 B chunk. The activation tiling, __m256 partials and single-hsum
// reduction are unchanged from gemm_q8_0_kblk_avx2, so results are
// bit-identical on the main block. row_offset is the global (un-sliced)
// row index of the first row in this slice: parallel slices that do not
// start on an RB boundary still compute their repacked offset per row.
// Returns false on non-Q8 shapes (cols%32, missing pointers), mirroring the
// raw kernels; slice_rows is the number of output rows to write.
bool gemm_q8_0_kblk_repack_avx2(const std::uint8_t* repacked, std::size_t row_offset,
                    const float* input, float* output,
                    std::size_t tokens, std::size_t slice_rows, std::size_t columns,
                    std::size_t output_row_stride);
// ZI-P4 elementwise helpers. The scalar reference for each lives in the caller.
void silu_mul_avx2(const float* gate, const float* up, float* out, std::size_t n);
// All-finite predicate: false if any element is NaN or +/-Inf. 8 lanes per
// compare; the scalar reference is the isfinite() loop in the runtime and the
// decision is identical for every input.
bool all_finite_f32_avx2(const float* p, std::size_t n) noexcept;
// RMSNorm: y[i] = x[i] * inv * weight[i], inv = 1/sqrt(mean(x^2)+eps).
// The sum of squares is accumulated in double via __m256d accumulators
// (see kernels/avx2.cpp for the reduction-order note vs the scalar loop).
void rms_norm_avx2(const float* x, const float* weight, float* y, std::size_t n, float eps);

// Qwen3.5 GDN (gated delta net) recurrence AVX2 helpers. State layout is
// row-major S x S per head: sh[i*S + j]. All operate in-place where noted.
// gdn_decay_avx2: sh[p] *= g for p in [0, n).
// gdn_delta_avx2: delta[j] = (vh[j] - sum_i sh[i*S+j]*kh[i]) * beta, j in [0,S).
// gdn_update_avx2: sh[i*S+j] += kh[i]*delta[j].
// gdn_output_avx2: oh[j] = sum_i sh[i*S+j]*qh[i] * scale.
void gdn_decay_avx2(float* sh, float g, std::size_t n);
void gdn_delta_avx2(const float* sh, const float* kh, const float* vh,
                    float* delta, float beta, std::size_t S);
void gdn_update_avx2(float* sh, const float* kh, const float* delta, std::size_t S);
void gdn_output_avx2(const float* sh, const float* qh, float* oh,
                     float scale, std::size_t S);
float dot_f32_avx2(const float* a, const float* b, std::size_t n) noexcept;
void axpy_f32_avx2(float a, const float* x, float* y, std::size_t n) noexcept;
// Non-Q8 K-blocked batched GEMM. F16/Q4_K/BF16 are enabled unless the
// corresponding ZEN_CPU_FAST_* variable starts with 0; Q6_K is ungated and
// IQ/PTQ also have specialized paths. 4-row x 2-token micro-tile, K-panel Kc for
// F16 and Q4_K from ZEN_CPU_F16_KC /
// ZEN_CPU_Q4K_KC (64/128/256, default 128). The fp32 weight panel [4, Kc]
// is dequantised once per panel and reused across every token from L1;
// partials stay __m256 until a single hsum at the end (lane order 0..7), so
// per-element FMA order is c=0,8,16,... like gemm_q8_0_kblk_avx2. The
// dequantised weights are bit-identical to quant::dequantize (F16: exact
// integer half->float, scalar patch for exp 0/31 lanes; Q4_K: mul+sub, not
// FMA); only the dot-product accumulation grouping differs from the plain
// path, within FP reassociation tolerance. Same layout/stride contract as
// gemm_q8_0_kblk_avx2.
bool gemm_f16_kblk_avx2(const std::uint8_t* weights, const float* input, float* output,
                        std::size_t tokens, std::size_t rows, std::size_t columns,
                        std::size_t output_row_stride);
bool gemm_q3k_kblk_avx2(const std::uint8_t* weights, const float* input, float* output,
                        std::size_t tokens, std::size_t rows, std::size_t columns,
                        std::size_t output_row_stride);
bool gemm_tq2_kblk_avx2(const std::uint8_t* weights, const float* input, float* output,
                        std::size_t tokens, std::size_t rows, std::size_t columns,
                        std::size_t output_row_stride);
bool gemm_q5k_kblk_avx2(const std::uint8_t* weights, const float* input, float* output,
                         std::size_t tokens, std::size_t rows, std::size_t columns,
                         std::size_t output_row_stride);
bool gemm_q4k_kblk_avx2(const std::uint8_t* weights, const float* input, float* output,
                         std::size_t tokens, std::size_t rows, std::size_t columns,
                         std::size_t output_row_stride);
bool gemm_bf16_kblk_avx2(const std::uint8_t* weights, const float* input, float* output,
                          std::size_t tokens, std::size_t rows, std::size_t columns,
                          std::size_t output_row_stride);
bool gemm_q6k_kblk_avx2(const std::uint8_t* weights, const float* input, float* output,
                        std::size_t tokens, std::size_t rows, std::size_t columns,
                        std::size_t output_row_stride);
#endif

bool cpu_has_avx2_fma() noexcept;
bool cpu_has_avx_vnni() noexcept;
bool cpu_has_bmi1() noexcept;
bool cpu_has_bmi2() noexcept;
bool cpu_has_adx() noexcept;
bool cpu_has_aes() noexcept;
KernelSet select_kernels(bool force_scalar = false) noexcept;
}
